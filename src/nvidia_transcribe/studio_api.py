"""Local-only Nemovox Studio HTTP API and single-worker CLI orchestration.

This module is deliberately separate from the ASR/runtime dependencies. It imports
no GPU model and executes the existing CLI rather than reimplementing its pipeline.
Run with one uvicorn worker bound to 127.0.0.1.
"""
from __future__ import annotations

import fcntl
from nvidia_transcribe.studio_review import (EvidenceTooLarge, MAX_CHECKPOINT, SIGNS_NAME, signs_digest, owned_path,
    parse_document, read_owned, review_page, selected_snapshot, sha)
import ipaddress
import json
import yaml
import math
import os
import re
import signal
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote, urlsplit

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from starlette.datastructures import Headers, URL
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.formparsers import MultiPartException

from nvidia_transcribe.adaptive_admission import override_args, requested
from nvidia_transcribe import execution_provenance as provenance
from nvidia_transcribe.media import MediaInspectionError, inspect_audio_streams
from nvidia_transcribe.contract import normalize_language_code
from nvidia_transcribe.translation import is_english_source_to_english
from nvidia_transcribe.model_resources import ResourceConfigError, load_model_resources
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, ResourceLifecycleError
from nvidia_transcribe.refinement import load_glossary
from nvidia_transcribe.render_receipt import read_render_manifest, rendered_artifact_paths
from nvidia_transcribe.studio_exports import (browse_destinations, export_roots,
                                             export_selected, validate_destination)
from pydantic import BaseModel, Field, model_validator
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig

PROJECT = Path(__file__).resolve().parents[2]
VIDEO_EXTENSIONS = {".webm", ".mp4", ".mkv", ".mov", ".avi", ".flv", ".m4v"}
AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac"}
MEDIA_EXTENSIONS = VIDEO_EXTENSIONS | AUDIO_EXTENSIONS
JOB_ID = re.compile(r"^[a-f0-9]{32}$")
MAX_UPLOAD_BYTES = 4 * 1024 ** 3
MAX_UPLOAD_ENVELOPE_BYTES = MAX_UPLOAD_BYTES + 1024 ** 2  # bounded multipart overhead
STUDIO_DEV_ORIGINS = ("http://127.0.0.1:5173", "http://localhost:5173")
STUDIO_MUTATION_HEADER = "X-Nemovox-Request"


class StudioRequestGuard:
    """Reject browser-forgeable mutations before reading any request body.

    The header is a CSRF admission control, not a secret or authentication.
    A browser on another origin cannot send it without CORS permission.
    Explicit Origin validation also rejects foreign requests bearing the header.
    Native loopback clients may omit Origin but must send the header.
    """

    def __init__(self, app, upload_root=None, upload_budget=None):
        self.app = app
        self.upload_root = upload_root
        self.upload_budget = upload_budget
        self.upload_lock = threading.Lock()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] not in {"GET", "HEAD", "OPTIONS"}:
            headers = Headers(scope=scope)
            origins = headers.getlist("origin")
            url = URL(scope=scope)
            same_origin = f"{url.scheme}://{url.netloc}"
            allowed_origins = {same_origin, *STUDIO_DEV_ORIGINS}
            if (headers.getlist(STUDIO_MUTATION_HEADER) != ["1"]
                    or len(origins) > 1
                    or (origins and origins[0] not in allowed_origins)):
                response = JSONResponse(
                    {"detail": "Studio request rejected by local mutation policy."},
                    status_code=403,
                )
                await response(scope, receive, send)
                return
        if (scope["type"] == "http" and scope["method"] == "POST"
                and scope["path"] == "/api/media/upload"):
            lengths = Headers(scope=scope).getlist("content-length")
            if not lengths:
                await JSONResponse({"detail": "Upload requires Content-Length."}, status_code=411)(scope, receive, send)
                return
            if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdecimal():
                await JSONResponse({"detail": "Invalid upload length."}, status_code=400)(scope, receive, send)
                return
            if len(lengths[0]) > 20 or int(lengths[0]) > MAX_UPLOAD_ENVELOPE_BYTES:
                await JSONResponse({"detail": "Media upload envelope exceeds limit."}, status_code=413)(scope, receive, send)
                return
            declared = int(lengths[0])
            upstream_receive = receive
            consumed = 0

            async def bounded_receive():
                nonlocal consumed
                message = await upstream_receive()
                if message["type"] == "http.request":
                    consumed += len(message.get("body", b""))
                    if consumed > declared or consumed > MAX_UPLOAD_ENVELOPE_BYTES:
                        # The multipart parser handles this exception and closes
                        # its partially spooled files on parse failure.
                        raise MultiPartException("Upload body exceeds declared envelope.")
                    if not message.get("more_body", False) and consumed != declared:
                        raise MultiPartException("Upload body length differs from declared envelope.")
                return message
            receive = bounded_receive
            if not self.upload_lock.acquire(blocking=False):
                await JSONResponse({"detail": "Another upload is active."}, status_code=429)(scope, receive, send)
                return
            try:
                if self.upload_root is not None and self.upload_budget is not None:
                    try:
                        used = sum(p.stat().st_size for p in self.upload_root.iterdir()
                                   if p.is_file() and not p.is_symlink())
                        free = shutil.disk_usage(self.upload_root).free
                    except OSError:
                        await JSONResponse({"detail": "Upload storage unavailable."}, status_code=503)(scope, receive, send)
                        return
                    if used + declared > self.upload_budget or free < 2 * declared:
                        await JSONResponse({"detail": "Upload storage budget exceeded."}, status_code=413)(scope, receive, send)
                        return
                await self.app(scope, receive, send)
            finally:
                self.upload_lock.release()
            return
        await self.app(scope, receive, send)


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_bytes(path: Path, payload: bytes) -> None:
    """Atomically archive validated input without reserializing its bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        tmp.write_bytes(payload)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _within(path: Path, roots: tuple[Path, ...]) -> bool:
    real = path.resolve()
    return any(real.is_relative_to(root.resolve()) for root in roots)


def _remote_url(url: str) -> str:
    parsed = urlsplit(url)
    if parsed.scheme not in {"https", "http"} or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Use a public HTTP(S) media URL without embedded credentials.")
    host = parsed.hostname.lower()
    if host == "localhost" or host.endswith(".local") or host.endswith(".localhost"):
        raise ValueError("Local/private network URLs are not supported.")
    try:
        addresses = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
        if not addresses:
            raise ValueError("Could not resolve media host.")
        for entry in addresses:
            ip = ipaddress.ip_address(entry[4][0])
            if not ip.is_global:
                raise ValueError("Remote URL resolves to a non-public address.")
    except socket.gaierror as exc:
        raise ValueError("Could not resolve media host.") from exc
    return url


def _read_transcription_contract_snapshot(path: Path) -> tuple[dict, bytes]:
    """Validate and capture the same exact input bytes for job-owned archival."""
    try:
        raw = path.read_bytes()
        value = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("Recording contract is not readable JSON.") from exc
    if not isinstance(value, dict) or not isinstance(value.get("utterances"), list):
        raise ValueError("Recording contract must contain an utterances array.")
    if any(not isinstance(item, dict) or not isinstance(item.get("source_text"), str)
           for item in value["utterances"]):
        raise ValueError("Every contract utterance must contain source_text.")
    # A transcription import must not promote a supplementary hypothesis or
    # a downstream selected interpretation into a native recording archive.
    from nvidia_transcribe.moss_recording import is_moss_contract, validate_moss_contract
    from nvidia_transcribe.source_recovery_runtime import validate_interpretation
    if value.get("source_interpretation") is not None:
        raise ValueError("Import the original native recording, not its downstream interpretation.")
    if value.get("model_provenance") is not None and not isinstance(value["model_provenance"],dict):
        raise ValueError("Invalid recording model provenance.")
    for row in value["utterances"]:
        for key in ("source_lineage","timestamp_provenance"):
            if row.get(key) is not None and not isinstance(row[key],dict):
                raise ValueError(f"Invalid recording {key}.")
    validate_interpretation(value)
    if is_moss_contract(value):
        validate_moss_contract(value)
    return value, raw


def _read_transcription_contract(path: Path) -> dict:
    """Validate source utterances before importing a prior recording transcription."""
    value, _ = _read_transcription_contract_snapshot(path)
    return value


def _format_existing_transcript(value: dict) -> str:
    """Format existing source-language content without changing text or inventing times."""
    source = value.get("source")
    source_path = source.get("path", "existing contract") if isinstance(source, dict) else "existing contract"
    language = value.get("source_language") or "und"
    provenance = value.get("language_provenance") or "unspecified"
    utterances = value["utterances"]
    lines = [f"# Source: {source_path} | Language: {language} ({provenance}) | Utterances: {len(utterances)}", ""]
    if not utterances:
        lines.append("[No utterances in source contract]")
    for item in utterances:
        start, end = item.get("source_start"), item.get("source_end")
        if all(isinstance(t, (int, float)) and not isinstance(t, bool) and math.isfinite(t)
               for t in (start, end)):
            span = f"[{start:07.2f} -> {end:07.2f}]"
        else:
            span = "[untimed -> untimed]"
        speaker = item.get("speaker_id") or "unknown"
        status = item.get("alignment_status") or "unknown"
        lines.append(f"{span} {speaker} ({status}): {item['source_text']}")
    return "\n".join(lines) + "\n"


class Source(BaseModel):
    kind: Literal["path", "upload", "url", "contract", "plex"]
    value: str = Field(min_length=1, max_length=4096)


class RenderOptions(BaseModel):
    # Ordinary Options retains its prior additional-field handling; the
    # dedicated offline request forbids non-presentation controls.
    ass_layout: Literal["auto", "standard", "raised_main"] = "auto"
    ass_max_lanes: Literal[2, 3] = 3
    formats: list[Literal["srt", "ass"]] = Field(default_factory=lambda: ["srt", "ass"], min_length=1, max_length=2)
    max_chars: int = Field(default=42, ge=16, le=100)
    max_lines: int = Field(default=2, ge=1, le=4)
    min_display: float = Field(default=1.2, ge=0.2, le=10)
    max_display: float = Field(default=6.5, ge=0.2, le=20)
    target_cps: float = Field(default=18.0, ge=8, le=40)
    ass_margin_v: int = Field(default=150, ge=0, le=540)
    ass_opaque_box: bool = False
    schedule_aware_dwell: bool | None = None
    constituent_srt_lines: bool | None = None

    @model_validator(mode="after")
    def validate_render(self):
        if self.min_display > self.max_display or len(set(self.formats)) != len(self.formats):
            raise ValueError("Invalid display duration or format selection")
        return self

    def render_args(self):
        return ["--max-chars", str(self.max_chars), "--max-lines", str(self.max_lines),
                "--min-display", str(self.min_display), "--max-display", str(self.max_display),
                "--target-cps", str(self.target_cps), "--ass-margin-v", str(self.ass_margin_v),
                "--ass-layout", self.ass_layout, "--ass-max-lanes", str(self.ass_max_lanes),
                *(["--ass-opaque-box"] if self.ass_opaque_box else []),
                *override_args("--schedule-aware-dwell", self.schedule_aware_dwell),
                *override_args("--constituent-srt-lines", self.constituent_srt_lines)]


class OfflineRenderOptions(RenderOptions):
    model_config = {"extra": "forbid"}


class Options(RenderOptions):
    source_language: str = Field(default="auto", max_length=24)
    target_language: str = Field(default="en", max_length=24)
    audio_stream: int = Field(default=0, ge=0, le=15)
    translator: Literal["specialist", "none"] = "specialist"
    translation_review: Literal["off", "conservative", "balanced", "expressive"] = "balanced"
    semantic_processing: dict[str, Any] | None = None

    @model_validator(mode="after")
    def validate_semantic_processing(self):
        if self.semantic_processing is not None:
            semantic = SemanticProcessingConfig.from_mapping(self.semantic_processing)
            semantic.validate_route(translator=self.translator, review_profile=self.translation_review,
                                    context_mode=self.review_context,
                                    same_language=is_english_source_to_english(self.source_language, self.target_language))
            if semantic.primary_pressure_conditioning and (not requested(self.schedule_aware_dwell) or not {"srt","ass"}<=set(self.formats)):
                raise ValueError("Primary pressure conditioning requires schedule-aware dwell and both formats")
            self.semantic_processing = semantic.as_dict()
        return self

    @model_validator(mode="before")
    @classmethod
    def default_review_for_backend(cls, values):
        if isinstance(values, dict):
            retired = {"refinement", "text_url", "text_model", "refinement_resource",
                       "translation_resource", "translation_review_resource",
                       "visual_inspection_resource", "api_key"} & values.keys()
            if retired:
                raise ValueError(f"Retired reasoning options: {sorted(retired)}")
        if isinstance(values,dict) and values.get("condense_high_cps"):
            raise ValueError("Extra subtitle condensation has been removed")
        if isinstance(values,dict) and "translation_review" not in values:
            return {**values,"translation_review":"balanced" if values.get("translator","specialist") == "specialist" else "off"}
        return values
    style: Literal["natural", "literal", "expressive"] = "natural"
    glossary: str | None = Field(default=None, max_length=512)
    source_quality: Literal["auto", "on", "off"] = "auto"
    review_evidence: Literal["auto", "off"] = "auto"
    adaptive_semantics: Literal["auto", "off"] = "auto"
    review_context: Literal["english", "bilingual"] = "bilingual"
    review_evidence_per_batch: int = Field(default=3, ge=0, le=16)


class ExportPlan(BaseModel):
    destination: str | None = None
    artifacts: list[Literal[
        "source_transcript", "recording_contract", "refined_contract",
        "translated_contract", "raw_source_transcript", "refined_source_transcript",
        "final_english", "subtitle_metadata", "presentation_observations", "srt", "ass",
    ]] = Field(default_factory=list)
    save_remote_media: bool = False
    publish_to_plex: bool = False


class JobRequest(BaseModel):
    source: Source
    task: Literal["transcription", "translation", "subtitles"] = "subtitles"
    options: Options = Field(default_factory=Options)
    export: ExportPlan = Field(default_factory=ExportPlan)


class RerenderRequest(BaseModel):
    model_config = {"extra": "forbid"}
    contract_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    options: OfflineRenderOptions = Field(default_factory=OfflineRenderOptions)
    export: ExportPlan = Field(default_factory=ExportPlan)


DEFAULT_PLEX_LIBRARIES: tuple[str, ...] = ("Anime", "Movies", "TV Shows")


def _resolve_plex_library_roots() -> tuple[tuple[str, Path], ...]:
    """Resolve host-configured Plex library roots without hardcoding personal paths."""
    raw_root = os.environ.get("NEMOVOX_STUDIO_PLEX_ROOT", "").strip()
    if not raw_root:
        return ()
    base = Path(raw_root).expanduser()
    try:
        base_resolved = base.resolve()
    except OSError:
        return ()
    if not base_resolved.is_dir():
        return ()
    raw_libs = os.environ.get("NEMOVOX_STUDIO_PLEX_LIBRARIES", "")
    names = tuple(part.strip() for part in raw_libs.split(",") if part.strip()) if raw_libs.strip() else DEFAULT_PLEX_LIBRARIES
    found: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for name in names:
        if "/" in name or "\\" in name or name in (".", ".."):
            continue
        candidate = base_resolved / name
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if not resolved.is_dir() or not _within(resolved, (base_resolved,)) or resolved in seen:
            continue
        seen.add(resolved)
        found.append((name, resolved))
    return tuple(found)


@dataclass(frozen=True)
class StudioConfig:
    job_root: Path
    upload_root: Path
    media_roots: tuple[Path, ...]
    python: str = sys.executable
    export_roots: tuple[Path, ...] | None = None
    upload_budget: int = 32 * 1024 ** 3
    plex_library_roots: tuple[tuple[str, Path], ...] = ()

    @property
    def plex_root_paths(self) -> tuple[Path, ...]:
        return tuple(root for _, root in self.plex_library_roots)

    @classmethod
    def from_env(cls) -> "StudioConfig":
        roots = [
            PROJECT / "outputs",
            Path.home() / "Videos",
            Path("/opt/mcog"),
            Path("/workspace/pyannote/outputs/sources"),
        ]
        extra = os.environ.get("NEMOVOX_MEDIA_ROOTS", "")
        roots.extend(Path(s) for s in extra.split(os.pathsep) if s)
        existing = tuple(p.resolve() for p in roots if p.is_dir())
        return cls(
            job_root=Path(os.getenv("NEMOVOX_STUDIO_JOBS", PROJECT / "outputs/studio/jobs")).resolve(),
            upload_root=Path(os.getenv("NEMOVOX_STUDIO_UPLOADS", PROJECT / "outputs/studio/uploads")).resolve(),
            media_roots=existing,
            python=os.environ.get("NEMOVOX_CLI_PYTHON", str(PROJECT / ".venv/bin/python") if (PROJECT / ".venv/bin/python").is_file() else sys.executable),
            export_roots=export_roots(PROJECT),
            upload_budget=int(os.getenv("NEMOVOX_STUDIO_UPLOAD_BUDGET", str(32 * 1024 ** 3))),
            plex_library_roots=_resolve_plex_library_roots(),
        )


def publish_plex_subtitles(
    job_dir: Path,
    source_media: Path,
    plex_roots: tuple[Path, ...],
    *,
    formats: list[str] | tuple[str, ...] = ("srt", "ass"),
    target_language: str = "en",
) -> dict[str, Any]:
    """Atomically copy emitted .ass/.srt subtitles alongside a Plex library source media file.

    Uses Plex standard sidecar naming (<media_stem>.<lang>.<ext>) strictly inside
    configured Plex library roots without mutating source media or unrelated files.
    """
    if not plex_roots:
        raise ValueError("No Plex library roots are configured.")
    media_resolved = source_media.expanduser().resolve()
    dest_dir = media_resolved.parent.resolve()
    if not media_resolved.is_file() or not _within(media_resolved, plex_roots) or not _within(dest_dir, plex_roots):
        raise ValueError("Plex publish destination is outside configured Plex library roots.")
    output_dir = (job_dir / "output").resolve()
    if not output_dir.is_dir():
        raise ValueError("Job output directory is missing.")

    lang = re.sub(r"[^a-zA-Z0-9_-]+", "", (target_language or "en").strip().lower()) or "en"
    items: list[dict[str, Any]] = []
    any_ok = False
    any_fail = False
    for ext in formats:
        if ext not in ("srt", "ass"):
            continue
        candidates = sorted(
            p for p in output_dir.glob(f"*.{ext}")
            if p.is_file() and not p.is_symlink() and _within(p, (output_dir,))
        )
        if not candidates:
            any_fail = True
            items.append({"format": ext, "status": "missing", "error": f"No emitted .{ext} subtitle found."})
            continue
        artifact = candidates[0]
        if artifact.stat().st_nlink != 1:
            any_fail = True
            items.append({"format": ext, "status": "failed", "error": "Unsafe subtitle artifact link count."})
            continue
        dest_name = f"{media_resolved.stem}.{lang}.{ext}"
        dest_path = dest_dir / dest_name
        if dest_path.is_symlink():
            any_fail = True
            items.append({"format": ext, "filename": dest_name, "status": "failed",
                          "error": "Refusing to overwrite a symlink in Plex library."})
            continue
        if dest_path.resolve() == media_resolved or not _within(dest_path, plex_roots):
            any_fail = True
            items.append({"format": ext, "filename": dest_name, "status": "failed",
                          "error": "Unsafe Plex sidecar destination path."})
            continue
        data = artifact.read_bytes()
        digest_hex = sha(data)
        overwritten = dest_path.exists()
        tmp_path = dest_dir / f".nemovox-{uuid.uuid4().hex[:12]}.tmp"
        try:
            fd = os.open(tmp_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o644)
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise
            os.replace(tmp_path, dest_path)
        except OSError as exc:
            tmp_path.unlink(missing_ok=True)
            any_fail = True
            items.append({"format": ext, "filename": dest_name, "destination": str(dest_path),
                          "status": "failed", "error": str(exc)})
            continue
        any_ok = True
        items.append({
            "format": ext,
            "filename": dest_name,
            "source": str(artifact),
            "destination": str(dest_path),
            "sha256": digest_hex,
            "bytes": len(data),
            "overwritten": overwritten,
            "status": "published",
        })
    status = "published" if any_ok and not any_fail else "partial" if any_ok else "failed"
    return {
        "status": status,
        "directory": str(dest_dir),
        "items": items,
        "updated_at": time.time(),
    }


class JobRunner:
    def __init__(self, config: StudioConfig):
        self.config = config
        provenance.process_start()
        self.config.job_root.mkdir(parents=True, exist_ok=True)
        self.config.upload_root.mkdir(parents=True, exist_ok=True)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nemovox-studio")
        # Job metadata reads and atomic replacements share this lock. path()
        # is also called by already-locked cancel/finalization transitions.
        self._lock = threading.RLock()
        self._processes: dict[str, subprocess.Popen] = {}
        self._cancelled: set[str] = set()
        # Creating an app/importing this module must never rewrite jobs owned by
        # a running Studio instance. Reconciliation happens only after startup
        # acquires the exclusive job-root owner lock.

    @contextmanager
    def owned_job_root(self):
        """Prevent a second Studio process from adopting another live job queue."""
        lock_file = self.config.job_root / ".studio-owner.lock"
        with lock_file.open("a+b") as owner:
            try:
                fcntl.flock(owner.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(
                    "Studio job directory is already owned by another running server."
                ) from exc
            try:
                self._reconcile_previous_jobs()
                # Startup is an admitted ownership boundary, not a status read.
                self._reconcile_idle_models()
                yield
            finally:
                fcntl.flock(owner.fileno(), fcntl.LOCK_UN)

    def _reconcile_previous_jobs(self) -> None:
        """Only the admitted startup owner may classify previous incomplete jobs."""
        for path in self.config.job_root.glob("*/job.json"):
            try:
                record = self.get(path.parent.name)
                if record.get("state") in {"queued", "running"}:
                    record.update(
                        state="interrupted", stage="Previous Studio process stopped",
                        error="Prior subprocess cleanup cannot be verified after an unclean restart.",
                        updated_at=time.time(),
                    )
                    _atomic_json(path, record)
            except (OSError, ValueError, HTTPException):
                continue

    @staticmethod
    def _reconcile_idle_models() -> None:
        """Recover owned model units; never overwrite a completed job result."""
        try:
            result = ModelLifecycle().reconcile_idle_owned()
            if any(status in {"unit_changed", "active_clients", "unit_unavailable"}
                   for status in result.values()):
                print("[nemovox] model recovery skipped unsafe service state: "
                      + ",".join(sorted(set(result.values()))), file=sys.stderr)
        except (ResourceConfigError, ResourceLifecycleError, OSError) as exc:
            print("[nemovox] owned model recovery unavailable: "
                  + type(exc).__name__, file=sys.stderr)

    def path(self, job_id: str) -> Path:
        # A path-only caller must not inspect the old inode during a
        # runner-owned atomic metadata replacement.
        with self._lock:
            if not JOB_ID.fullmatch(job_id):
                raise HTTPException(404, "Job not found.")
            dest = self.config.job_root / job_id
            if (dest.is_symlink() or (dest / "job.json").is_symlink()
                    or not (dest / "job.json").is_file() or (dest / "job.json").stat().st_nlink != 1):
                raise HTTPException(404, "Job not found.")
            return dest

    def get(self, job_id: str) -> dict:
        # os.replace() can unlink an already-open job.json inode. read_owned()
        # correctly rejects unlinked/changed artifacts; serialize this read
        # against our own writers rather than weakening that security check.
        with self._lock:
            try:
                record = parse_document(read_owned(self.path(job_id), "job.json"))
                if record.get("id") != job_id:
                    raise ValueError("Job record identity mismatch")
                return record
            except (ValueError, OSError, TypeError, RecursionError) as exc:
                raise HTTPException(404, "Job not found.") from exc

    def update(self, job_id: str, **changes: object) -> None:
        with self._lock:
            path = self.config.job_root / job_id / "job.json"
            value = json.loads(path.read_text(encoding="utf-8"))
            value.update(changes, updated_at=time.time())
            _atomic_json(path, value)

    def submit(self, request: JobRequest, source_path: Path | None, *, snapshot=None,
               signs: bytes | None = None) -> dict:
        job_id = uuid.uuid4().hex
        dest = self.config.job_root / job_id
        dest.mkdir(parents=True)
        record = {
            "id": job_id,
            "state": "queued",
            "stage": "Queued",
            "progress": 0,
            "request": request.model_dump(),
            "source_path": str(source_path) if source_path else None,
            "created_at": time.time(),
            "updated_at": time.time(),
            "error": None,
            "export_report": {"status": "pending" if (
                request.export.destination and
                (request.export.artifacts or request.export.save_remote_media)
            ) else "disabled", "directory": None, "items": []},
            "stage_history": [],
        }
        admission = provenance.capture("studio_admission", JobRunner.submit, JobRunner._run,
            job_id=job_id, request_sha256=provenance.digest(record["request"]))
        record["execution_admission"] = {"producer": admission, "sha256": provenance.digest(admission)}
        try:
            if snapshot is not None:
                raw, observations, parent_id, checkpoint_sha = snapshot
                output = dest / "output"
                output.mkdir()
                _atomic_bytes(output / "translated.contract.json", raw)
                if observations is not None:
                    _atomic_bytes(output / "presentation.observations.json", observations)
                if signs is not None:
                    _atomic_bytes(output / SIGNS_NAME, signs)
                record["rerender"] = {"schema": "nemovox-studio-rerender/v1",
                                      "parent_job_id": parent_id, "contract_sha256": sha(raw),
                                      "observations_sha256": sha(observations) if observations is not None else None,
                                      **({"signs_sha256": sha(signs)} if signs is not None else {}),
                                      "parent_checkpoint_sha256": checkpoint_sha}
            _atomic_json(dest / "job.json", record)
        except OSError:
            # Roll back only this newly allocated unsubmitted job's known
            # files; never touch a parent, existing job or arbitrary tree.
            if snapshot is not None:
                for name in ("translated.contract.json", "presentation.observations.json", SIGNS_NAME):
                    (dest / "output" / name).unlink(missing_ok=True)
                if (dest / "output").is_dir():
                    (dest / "output").rmdir()
            dest.rmdir()
            raise
        if snapshot is not None:
            scope = provenance.Scope(output, "studio_snapshot", JobRunner.submit, _atomic_bytes,
                job_id=job_id, request_sha256=provenance.digest(record["request"]))
            parent_ref = provenance.retained_job_artifact(self.config.job_root, parent_id, "selected", sha(raw))
            scope.bind(output / "translated.contract.json", "selected", "retained_copy",
                       actual_sha=sha(raw), inputs=[parent_ref])
            if observations is not None:
                parent_obs = provenance.retained_job_artifact(self.config.job_root, parent_id,
                                                               "presentation", sha(observations))
                scope.bind(output / "presentation.observations.json", "presentation", "retained_copy",
                           actual_sha=sha(observations), inputs=[parent_obs])
        try:
            self.executor.submit(self._run, job_id)
        except RuntimeError:
            self.update(job_id, state="failed", stage="Failed", error="Studio queue unavailable.",
                        finished_at=time.time())
            return self.get(job_id)
        return record

    @staticmethod
    def _group_has_live_members(pgid: int) -> bool:
        """Inspect the owned session even after its Popen group leader has exited.

        Linux /proc distinguishes live descendants from unreaped zombies.
        """
        proc = Path("/proc")
        if proc.is_dir():
            for entry in proc.iterdir():
                if not entry.name.isdecimal():
                    continue
                try:
                    # /proc/PID/stat after comm: state, ppid, pgrp, session, ...
                    fields = (entry / "stat").read_text(encoding="utf-8").rsplit(") ", 1)[1].split()
                    if (fields[0] not in {"Z", "X"} and int(fields[2]) == pgid
                            and int(fields[3]) == pgid):
                        return True
                except (OSError, ValueError, IndexError):
                    continue
            return False
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return False
        return True

    @classmethod
    def _terminate_process_group(cls, process: subprocess.Popen) -> None:
        """Bounded TERM/KILL of owned session members, regardless of leader status."""
        pgid = process.pid  # start_new_session=True => PGID == SID == PID.
        for sig, grace_seconds in ((signal.SIGTERM, 2.0), (signal.SIGKILL, 2.0)):
            if not cls._group_has_live_members(pgid):
                break
            try:
                os.killpg(pgid, sig)
            except ProcessLookupError:
                break
            deadline = time.monotonic() + grace_seconds
            while cls._group_has_live_members(pgid) and time.monotonic() < deadline:
                time.sleep(0.05)
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("Owned subprocess leader did not terminate.") from exc
        if cls._group_has_live_members(pgid):
            raise RuntimeError("Owned subprocess descendants remain after SIGKILL.")

    def shutdown(self) -> None:
        """Stop active jobs on graceful Studio shutdown; do not claim crash cleanup."""
        for path in self.config.job_root.glob("*/job.json"):
            try:
                if self.get(path.parent.name)["state"] in {"queued", "running"}:
                    self.cancel(path.parent.name)
            except (OSError, ValueError, HTTPException):
                continue
        self.executor.shutdown(wait=True, cancel_futures=False)
        for path in self.config.job_root.glob("*/job.json"):
            try:
                if self.get(path.parent.name)["state"] in {"queued", "running"}:
                    self.update(
                        path.parent.name, state="interrupted", stage="Service stopped",
                        error="Job stopped before completion.", finished_at=time.time(),
                    )
            except (OSError, ValueError, HTTPException):
                continue

    def cancel(self, job_id: str) -> dict:
        # Cancellation and successful finalization must observe one serialized
        # terminal-state boundary. Otherwise a late cancel can be overwritten
        # by _run's unconditional complete update.
        with self._lock:
            path = self.path(job_id) / "job.json"
            value = json.loads(path.read_text(encoding="utf-8"))
            if value["state"] in {"complete", "failed", "cancelled", "interrupted"}:
                return value
            self._cancelled.add(job_id)
            process = self._processes.get(job_id)
            value.update(stage="Cancelling", updated_at=time.time())
            _atomic_json(path, value)
        if process is not None and self._group_has_live_members(process.pid):
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        return self.get(job_id)

    def _complete_if_not_cancelled(self, job_id: str) -> None:
        with self._lock:
            if job_id in self._cancelled:
                raise InterruptedError("Cancelled")
            path = self.path(job_id) / "job.json"
            value = json.loads(path.read_text(encoding="utf-8"))
            if value["state"] != "running":
                raise RuntimeError(f"Cannot complete Studio job from state {value['state']!r}.")
            value.update(
                state="complete", stage="Complete", progress=100,
                finished_at=time.time(), updated_at=time.time(),
            )
            _atomic_json(path, value)


    def _stage_event(self, job_id: str, name: str, status: str, detail: str = "") -> None:
        """Record only known typed CLI milestones, preserving arrival order."""
        if name not in {"download", "asr", "source_quality", "translation", "review", "render", "export"}:
            return
        if status not in {"running", "complete", "skipped", "failed", "cancelled"}:
            return
        with self._lock:
            path = self.config.job_root / job_id / "job.json"
            record = json.loads(path.read_text(encoding="utf-8"))
            stages = list(record.get("stage_history") or [])
            now = time.time()
            event = {"id": name, "status": status, "at": now, "detail": detail[:240]}
            for index, item in enumerate(stages):
                if item.get("id") == name:
                    if item.get("started_at") is not None:
                        event["started_at"] = item["started_at"]
                    if status in {"complete", "skipped", "failed", "cancelled"}:
                        event["finished_at"] = now
                    stages[index] = event
                    break
            else:
                if status == "running":
                    event["started_at"] = now
                elif status in {"complete", "skipped", "failed", "cancelled"}:
                    event["finished_at"] = now
                stages.append(event)
            record["stage_history"] = stages
            if status == "running":
                progress = {"download": 4, "asr": 8, "source_quality": 55, "translation": 60,
                            "review": 76, "render": 90, "export": 96}[name]
                record["stage"] = {"download": "Downloading remote media",
                                   "asr": "Transcribing audio and speakers",
                                   "source_quality": "Checking source dialogue and timing",
                                   "translation": "Translating to English",
                                   "review": "Reviewing English translation",
                                   "render": "Rendering subtitles",
                                   "export": "Saving selected files"}[name]
                record["progress"] = max(record.get("progress", 0), progress)
            record["updated_at"] = time.time()
            _atomic_json(path, record)

    def _finish_active_stage(self, job_id: str, status: str) -> None:
        record = self.get(job_id)
        active = next((item for item in reversed(record.get("stage_history") or [])
                       if item.get("status") == "running"), None)
        if active is not None:
            self._stage_event(job_id, active["id"], status, "Job " + status)

    def _read_stage_events(self, job_id: str, path: Path, offset: int) -> int:
        if not path.is_file():
            return offset
        with path.open("rb") as stream:
            stream.seek(offset)
            data = stream.read(256 * 1024)
        if not data:
            return offset
        complete_end = data.rfind(b"\n")
        if complete_end < 0:
            return offset
        for raw in data[:complete_end + 1].splitlines():
            if not raw.startswith(b"NEMOVOX_EVENT "):
                continue
            try:
                event = json.loads(raw[len(b"NEMOVOX_EVENT "):])
                if isinstance(event, dict) and event.get("schema") == "nemovox-progress/v1":
                    self._stage_event(job_id, str(event.get("stage")),
                                      str(event.get("status")), str(event.get("detail", "")))
            except (ValueError, UnicodeError):
                continue
        return offset + complete_end + 1

    def _drain_stage_events(self, job_id: str, path: Path, offset: int) -> int:
        """Consume all complete event lines, including large final log bursts.

        One live poll reads at most 256 KiB. A completed CLI can already have
        written several such chunks; a single final read would silently lose
        later translation/review/render milestones.
        """
        while True:
            next_offset = self._read_stage_events(job_id, path, offset)
            if next_offset <= offset:
                return offset
            offset = next_offset

    def _export(self, job_id: str, *, media_only: bool = False) -> dict:
        record = self.get(job_id)
        request = record["request"]
        plan = request.get("export") or {}
        if not plan.get("destination"):
            return {"status": "disabled", "directory": None, "items": []}
        source_path = Path(record["source_path"]) if record.get("source_path") and \
            request["source"]["kind"] == "url" else None
        try:
            report = export_selected(
                self.config.job_root / job_id, job_id, plan,
                self.config.export_roots or export_roots(PROJECT),
                remote_media=source_path, media_only=media_only,
            )
        except (OSError, ValueError) as exc:
            # An export failure is not a translation/ASR failure. Preserve job files.
            report = {"status": "failed", "directory": plan.get("destination"),
                      "items": [{"type": "export", "status": "failed", "error": str(exc)}],
                      "updated_at": time.time()}
        self.update(job_id, export_report=report)
        return report

    def _publish_plex(self, job_id: str) -> dict:
        record = self.get(job_id)
        request = record["request"]
        plan = request.get("export") or {}
        if (request["source"]["kind"] != "plex" or request.get("task") != "subtitles"
                or not plan.get("publish_to_plex")):
            return {"status": "disabled", "directory": None, "items": []}
        source_raw = record.get("source_path") or request["source"]["value"]
        opts = request.get("options") or {}
        try:
            report = publish_plex_subtitles(
                self.config.job_root / job_id,
                Path(source_raw),
                self.config.plex_root_paths,
                formats=opts.get("formats") or ("srt", "ass"),
                target_language=opts.get("target_language") or "en",
            )
        except (OSError, ValueError) as exc:
            # A Plex sidecar publish failure is non-fatal; preserve all job artifacts.
            report = {
                "status": "failed",
                "directory": str(Path(source_raw).parent),
                "items": [{"type": "plex_publish", "status": "failed", "error": str(exc)}],
                "updated_at": time.time(),
            }
        self.update(job_id, plex_publish_report=report)
        return report

    def _command(self, job_id: str, args: list[str], stage: str, progress: int) -> None:
        if job_id in self._cancelled:
            raise InterruptedError("Cancelled")
        self.update(job_id, stage=stage, progress=progress)
        path = self.config.job_root / job_id / "execution.log"
        command = [self.config.python, "-m", "nvidia_transcribe.cli", *args]
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        # Never inherit another invocation's provenance context.
        for key in tuple(env):
            if key.startswith("NEMOVOX_PROVENANCE_"):
                del env[key]
        launch = None
        record = self.get(job_id)
        if isinstance(record.get("request"), dict):
            try:
                launch = provenance.launch_record(job_id, record["request"], args, JobRunner._command)
                launches = [*record.get("execution_launches", []), launch]
                self.update(job_id, execution_launches=launches)
                env.update(provenance.launch_environment(job_id, record["request"], launch))
            except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
                launch = None
        with path.open("a", encoding="utf-8") as log:
            log.write("\nSTAGE: " + stage + "\n")
            log.flush()
            process = subprocess.Popen(
                command, cwd=PROJECT, env=env,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            with self._lock:
                self._processes[job_id] = process
                if launch is not None:
                    try:
                        launch["pid"] = process.pid
                        self.update(job_id, execution_launches=launches)
                    except (OSError, ValueError, TypeError, AttributeError):
                        # An unrecorded PID limits attribution, not actual CLI execution.
                        pass
            offset = 0
            try:
                while process.poll() is None:
                    offset = self._read_stage_events(job_id, path, offset)
                    if job_id in self._cancelled:
                        raise InterruptedError("Cancelled")
                    time.sleep(0.4)
                offset = self._drain_stage_events(job_id, path, offset)
                if job_id in self._cancelled:
                    raise InterruptedError("Cancelled")
                if process.returncode != 0:
                    tail = path.read_text(encoding="utf-8", errors="replace")[-8192:]
                    match = re.search(r'"status"\s*:\s*"RESOURCE_BLOCKED".*?"reason"\s*:\s*"([^"]+)"', tail, re.DOTALL)
                    if match:
                        raise RuntimeError(stage + " blocked by model resource (" + match.group(1) + "); see execution.log")
                    raise RuntimeError(stage + " failed (exit " + str(process.returncode) + "); see execution.log")
            finally:
                try:
                    self._terminate_process_group(process)
                finally:
                    try:
                        if "--re-render" not in args:
                            self._reconcile_idle_models()
                    finally:
                        with self._lock:
                            self._processes.pop(job_id, None)

    def _download(self, job_id: str, url: str) -> Path:
        if job_id in self._cancelled:
            raise InterruptedError("Cancelled")
        _remote_url(url)  # Revalidate; redirect and re-resolution residual remains.
        if shutil.which("yt-dlp") is None:
            raise RuntimeError("Install yt-dlp to process remote media URLs.")
        root = self.config.job_root / job_id / "remote"
        root.mkdir(exist_ok=True)
        self._stage_event(job_id, "download", "running")
        target = root / "source.%(ext)s"
        cmd = [
            "yt-dlp", "--ignore-config", "--no-playlist", "--no-progress", "--restrict-filenames",
            "--max-filesize", "4G", "-o", str(target), url,
        ]
        log_path = self.config.job_root / job_id / "execution.log"
        with log_path.open("a", encoding="utf-8") as log:
            process = subprocess.Popen(
                cmd, cwd=root, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
            with self._lock:
                self._processes[job_id] = process
            try:
                while process.poll() is None:
                    if job_id in self._cancelled:
                        raise InterruptedError("Cancelled")
                    time.sleep(0.4)
                if job_id in self._cancelled:
                    raise InterruptedError("Cancelled")
                if process.returncode:
                    raise RuntimeError("Remote download failed; see execution.log")
            finally:
                try:
                    self._terminate_process_group(process)
                finally:
                    with self._lock:
                        self._processes.pop(job_id, None)
        candidates = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS]
        if not candidates:
            raise RuntimeError("Downloader completed without a supported media file.")
        self._stage_event(job_id, "download", "complete")
        return max(candidates, key=lambda p: p.stat().st_size)

    def _run(self, job_id: str) -> None:
        try:
            if job_id in self._cancelled:
                raise InterruptedError("Cancelled")
            self.update(job_id, state="running", stage="Preparing media", progress=2)
            value = self.get(job_id)
            spec = JobRequest.model_validate(value["request"])
            opt = spec.options
            root = self.config.job_root / job_id
            if value.get("rerender") is not None:
                binding = value["rerender"]
                raw, _ = selected_snapshot(root)
                if sha(raw) != binding["contract_sha256"]:
                    raise ValueError("Queued selected-English snapshot changed")
                obs = owned_path(root, "output/presentation.observations.json")
                if (sha(read_owned(root, "output/presentation.observations.json")) if obs.exists() else None) != binding["observations_sha256"]:
                    raise ValueError("Queued presentation snapshot changed")
                if signs_digest(root) != binding.get("signs_sha256"):
                    raise ValueError("Queued sign snapshot changed")
                self._stage_event(job_id, "asr", "skipped", "Offline selected-English render")
                self._command(job_id, ["generate-subtitles", "--re-render",
                    "--output-dir", str(root / "output"), "--episode-stem", "subtitles",
                    "--translation-review", "off", "--formats", ",".join(opt.formats),
                    *opt.render_args()], "Rendering retained English", 90)
                from nvidia_transcribe.studio_review import verify_offline_delivery
                verify_offline_delivery(root, binding, opt.formats)
                if spec.export.destination and spec.export.artifacts:
                    if job_id in self._cancelled:
                        raise InterruptedError("Cancelled")
                    self._stage_event(job_id, "export", "running")
                    report = self._export(job_id)
                    self._stage_event(job_id, "export", "failed" if report["status"] in ("failed", "partial") else "complete", report["status"])
                self._complete_if_not_cancelled(job_id)
                return
            if spec.source.kind == "url":
                source = self._download(job_id, spec.source.value)
            else:
                source = Path(value["source_path"])
            self.update(job_id, source_path=str(source))
            if spec.source.kind == "url" and spec.export.save_remote_media:
                self._export(job_id, media_only=True)  # retained even if ASR later fails

            # The CLI resolves NEMOVOX_MODEL_RESOURCES and text/ASR env in its
            # child environment. Studio must not elevate env to CLI overrides.

            if spec.source.kind == "contract":
                self._stage_event(job_id, "asr", "skipped", "Using an existing recording contract")
                # Regardless of task, import the existing source once into
                # this job's retained archive so both default transcript and
                # optional recording-contract exports have real source files.
                value, source_contract_bytes = _read_transcription_contract_snapshot(source)
                imported = root / "asr"
                imported.mkdir(parents=True, exist_ok=True)
                contract = imported / "recording.contract.json"
                _atomic_bytes(contract, source_contract_bytes)
                (imported / "transcript.txt").write_text(
                    _format_existing_transcript(value), encoding="utf-8"
                )
                scope = provenance.Scope(imported, "studio_snapshot", JobRunner._run,
                    _read_transcription_contract_snapshot, job_id=job_id,
                    request_sha256=provenance.digest(spec.model_dump()))
                scope.bind(contract, "recording", "retained_copy", actual_sha=sha(source_contract_bytes),
                    inputs=[provenance.input_reference(source, "recording", expected_sha=sha(source_contract_bytes))])
                scope.bind(imported / "transcript.txt", "source_transcript", "projection",
                           inputs=[scope.retain(contract, "recording")])
                if spec.task != "transcription":
                    # Use the original admitted recording contract. The job-owned copy is exported.
                    contract = source
            else:
                args = [
                    "process-media", str(source), "--output-dir", str(root / "asr"),
                    "--audio-stream", str(opt.audio_stream),
                    "--source-language", opt.source_language,
                ]
                self._stage_event(job_id, "asr", "running")
                self._command(job_id, args, "Transcribing audio and speakers", 8)
                self._stage_event(job_id, "asr", "complete")
                contract = root / "asr" / "recording.contract.json"
            if spec.task != "transcription":
                args = [
                    "generate-subtitles", "--recording-contract", str(contract),
                    "--output-dir", str(root / "output"),
                    "--target-language", opt.target_language,
                    "--translator", opt.translator,
                    "--translation-review", opt.translation_review,
                    "--style", opt.style, *opt.render_args(),
                    "--source-quality", opt.source_quality, "--review-evidence", opt.review_evidence,
                    "--adaptive-semantics", opt.adaptive_semantics,
                    "--review-context", opt.review_context,
                    "--review-evidence-per-batch", str(opt.review_evidence_per_batch),
                    "--formats", ",".join(opt.formats if spec.task == "subtitles" else ["srt"]),
                ]
                if spec.source.kind != "contract":
                    # Admit the actual job media, not an arbitrary path embedded in an imported contract.
                    args.insert(1, str(source))
                if opt.source_language != "auto":
                    args.extend(["--source-language", opt.source_language])
                if opt.glossary:
                    args.extend(["--glossary", opt.glossary])
                if opt.semantic_processing is not None:
                    semantic_path = root / "semantic-processing.json"
                    _atomic_json(semantic_path, opt.semantic_processing)
                    semantic_path.chmod(0o600)
                    args.extend(["--semantic-config", str(semantic_path)])
                self._command(job_id, args, "Generating English outputs", 55)
            if spec.source.kind == "plex" and spec.task == "subtitles" and spec.export.publish_to_plex:
                self._publish_plex(job_id)
            if spec.export.destination and (spec.export.artifacts or spec.export.save_remote_media):
                self._stage_event(job_id, "export", "running")
                report = self._export(job_id)
                self._stage_event(job_id, "export",
                                  "failed" if report["status"] in ("failed", "partial") else "complete",
                                  report["status"])
            self._complete_if_not_cancelled(job_id)
        except InterruptedError:
            self._finish_active_stage(job_id, "cancelled")
            self.update(job_id, state="cancelled", stage="Cancelled", finished_at=time.time())
        except Exception as exc:
            self._finish_active_stage(job_id, "failed")
            self.update(job_id, state="failed", stage="Failed", error=str(exc), finished_at=time.time())
        finally:
            with self._lock:
                self._cancelled.discard(job_id)


def _srt_cues(text: str) -> list[dict]:
    stamp = re.compile(r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})")
    def seconds(match: re.Match) -> float:
        h, m, s, ms = map(int, match.groups())
        return h * 3600 + m * 60 + s + ms / 1000
    cues = []
    for item in re.split(r"\r?\n\s*\r?\n", text.strip()):
        lines = item.splitlines()
        for index, line in enumerate(lines):
            if "-->" not in line:
                continue
            start, end = line.split("-->", 1)
            a, b = stamp.search(start), stamp.search(end)
            if a and b:
                cues.append({"start": seconds(a), "end": seconds(b), "text": "\n".join(lines[index + 1:])})
            break
    return cues


def create_app(config: StudioConfig | None = None) -> FastAPI:
    settings = config or StudioConfig.from_env()
    runner = JobRunner(settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        with runner.owned_job_root():
            try:
                yield
            finally:
                runner.shutdown()

    app = FastAPI(title="Nemovox Studio", version="0.1.0", lifespan=lifespan)
    app.state.runner = runner
    if settings.upload_budget <= 0:
        raise ValueError("Studio upload budget must be positive")
    app.add_middleware(StudioRequestGuard, upload_root=settings.upload_root, upload_budget=settings.upload_budget)
    app.add_middleware(
        CORSMiddleware, allow_origins=list(STUDIO_DEV_ORIGINS),
        allow_credentials=False, allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", STUDIO_MUTATION_HEADER],
    )
    # Middleware is applied in reverse registration order. Host admission must
    # precede CORS (including preflights) and mutation admission.
    app.add_middleware(TrustedHostMiddleware,
                       allowed_hosts=["127.0.0.1", "localhost"], www_redirect=False)

    @app.get("/api/health")
    def health() -> dict:
        return {
            "status": "ok", "backend": "local",
            "ffmpeg": shutil.which("ffmpeg") is not None,
            "ytdlp": shutil.which("yt-dlp") is not None,
            "media_roots": [str(p) for p in settings.media_roots],
            "plex_libraries": [{"name": name, "path": str(root)} for name, root in settings.plex_library_roots],
        }

    @app.get("/api/export-directories")
    def export_directories(path: str | None = Query(default=None)) -> dict:
        try:
            return browse_destinations(settings.export_roots or export_roots(PROJECT), path)
        except (ValueError, OSError) as exc:
            raise HTTPException(403, str(exc)) from exc

    @app.get("/api/media")
    def media(path: str | None = Query(default=None)) -> dict:
        if not path:
            return {"directory": None, "items": [
                {"name": p.name or str(p), "path": str(p), "kind": "directory"}
                for p in settings.media_roots
            ]}
        candidate = Path(path).expanduser().resolve()
        if not _within(candidate, settings.media_roots) or not candidate.is_dir():
            raise HTTPException(403, "Directory is not inside an allowed media root.")
        items = []
        for item in sorted(candidate.iterdir(), key=lambda p: (p.is_file(), p.name.casefold()))[:250]:
            if item.is_symlink() and not _within(item, settings.media_roots):
                continue
            if item.is_dir() or item.suffix.lower() in MEDIA_EXTENSIONS or item.name == "recording.contract.json":
                items.append({
                    "name": item.name, "path": str(item),
                    "kind": "directory" if item.is_dir() else "file",
                })
        return {"directory": str(candidate), "parent": str(candidate.parent) if _within(candidate.parent, settings.media_roots) else None, "items": items}

    @app.get("/api/plex/media")
    def plex_media(path: str | None = Query(default=None)) -> dict:
        plex_roots = settings.plex_root_paths
        if not path:
            return {
                "directory": None,
                "parent": None,
                "library": None,
                "items": [
                    {"name": name, "path": str(root), "kind": "directory", "library": name}
                    for name, root in settings.plex_library_roots
                ],
            }
        candidate = Path(path).expanduser().resolve()
        if not plex_roots or not _within(candidate, plex_roots) or not candidate.is_dir():
            raise HTTPException(403, "Directory is not inside a configured Plex library.")
        matched_lib = next((name for name, root in settings.plex_library_roots if _within(candidate, (root,))), None)
        items = []
        for item in sorted(candidate.iterdir(), key=lambda p: (p.is_file(), p.name.casefold()))[:500]:
            if item.is_symlink() and not _within(item, plex_roots):
                continue
            if item.is_dir() or item.suffix.lower() in MEDIA_EXTENSIONS:
                items.append({
                    "name": item.name, "path": str(item),
                    "kind": "directory" if item.is_dir() else "file",
                    **({"library": matched_lib} if matched_lib else {}),
                })
        parent = str(candidate.parent) if _within(candidate.parent, plex_roots) else None
        return {"directory": str(candidate), "parent": parent, "library": matched_lib, "items": items}

    @app.post("/api/media/inspect")
    def inspect_media(source: Source) -> dict:
        if source.kind not in ("path", "upload", "plex"):
            raise HTTPException(422, "Only selected local, Plex, or uploaded media can be inspected before processing.")
        path = Path(source.value).expanduser().resolve()
        roots = (
            settings.plex_root_paths if source.kind == "plex"
            else settings.media_roots if source.kind == "path"
            else (settings.upload_root,)
        )
        if not roots or not _within(path, roots) or not path.is_file():
            raise HTTPException(403, "Selected media is outside allowed local roots.")
        if path.suffix.lower() not in MEDIA_EXTENSIONS:
            raise HTTPException(422, "Unsupported media format.")
        try:
            tracks = inspect_audio_streams(path)
        except MediaInspectionError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"audio_streams": tracks}

    @app.get("/api/glossaries")
    def glossaries() -> list[dict]:
        root = PROJECT / "configs" / "glossaries"
        records = []
        for p in sorted(root.glob("*")):
            if p.suffix.lower() not in {".yaml", ".yml", ".json"} or not p.is_file():
                continue
            try:
                glossary = load_glossary(p)
                if p.suffix.lower() in (".yaml", ".yml"):
                    metadata = yaml.safe_load(p.read_text(encoding="utf-8"))
                else:
                    metadata = json.loads(p.read_text(encoding="utf-8"))
                title = metadata.get("title") if isinstance(metadata, dict) else None
                records.append({
                    "name": str(title).strip()[:120] if title else p.stem.replace("_", " "),
                    "path": str(p),
                    "characters": list(glossary.characters)[:40],
                    "terms": list(glossary.terms)[:60],
                    "notes": (glossary.notes or "")[:1200],
                })
            except (OSError, TypeError, ValueError, yaml.YAMLError):
                # An invalid optional glossary must not disable valid neighbors.
                continue
        return records

    @app.get("/api/resource-status")
    def resource_status() -> dict:
        """Availability display only; job/CLI owns acquisition."""
        try:
            resources = load_model_resources()
            manager = ModelLifecycle()
            return {
                "asr": manager.inspect(resources.resolve("asr")),
                "translation_review": manager.inspect(resources.resolve("translation_review")),
            }
        except (ResourceConfigError, ResourceLifecycleError) as exc:
            return {"error": type(exc).__name__, "asr": {"state": "configuration_error", "ready": False, "startable": False},
                    "translation_review": {"state": "configuration_error", "ready": False, "startable": False}}

    @app.get("/api/translation-backends")
    def translation_backends() -> dict:
        # Static configuration availability, never a model load or GPU probe.
        out = {}
        for backend, roles in (("specialist", ("primary_translation", "fallback_translation")),):
            try:
                registry = load_model_resources()
                resources = [registry.resolve(role, require_local_paths=True) for role in roles]
                installed = all(Path(x.checkpoint_path).is_dir() and Path(x.worker_python).is_file()
                                and (not x.manifest_path or Path(x.manifest_path).is_file()) for x in resources)
                out[backend] = {"configured": installed, "device": resources[0].device,
                                "detail": ("Local translation files configured; runtime admission occurs at execution."
                                           if installed else "Required local translation files unavailable.")}
            except (ResourceConfigError, OSError):
                out[backend] = {"configured": False, "device": None, "detail": "Local translation configuration unavailable."}
        return out

    @app.post("/api/media/upload")
    async def upload(media_file: UploadFile = File(...)) -> dict:
        suffix = Path(media_file.filename or "").suffix.lower()
        if suffix not in MEDIA_EXTENSIONS:
            raise HTTPException(422, "Unsupported media extension.")
        settings.upload_root.mkdir(parents=True, exist_ok=True)
        path = settings.upload_root / (uuid.uuid4().hex + suffix)
        size = 0
        try:
            with path.open("wb") as fp:
                while chunk := await media_file.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise HTTPException(413, "Media upload exceeds 4 GiB.")
                    fp.write(chunk)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        finally:
            await media_file.close()
        return {"path": str(path), "size_bytes": size}

    @app.post("/api/jobs", status_code=202)
    def submit(request: JobRequest) -> dict:
        if request.task != "transcription" and request.options.translator == "none":
            raise HTTPException(422, "Select a translation backend for this task.")

        if (request.task != "transcription" and request.options.translation_review != "off"
                and request.options.translator != "specialist"):
            raise HTTPException(422, "English post-edit requires dedicated translation.")
        if request.options.glossary:
            glossary = Path(request.options.glossary).resolve()
            if not _within(glossary, (PROJECT / "configs" / "glossaries",)) or not glossary.is_file():
                raise HTTPException(422, "Glossary must exist in configs/glossaries.")
        if request.source.kind == "url":
            try:
                _remote_url(request.source.value)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            source = None
        else:
            source = Path(request.source.value).expanduser().resolve()
            roots = (
                settings.plex_root_paths if request.source.kind == "plex"
                else settings.media_roots + (settings.upload_root.resolve(),)
            )
            if not roots or not source.is_file() or not _within(source, roots):
                raise HTTPException(403, "Selected media is outside allowed local roots.")
            if request.source.kind == "contract":
                if source.name != "recording.contract.json":
                    raise HTTPException(422, "Select a recording.contract.json.")
                if request.task == "transcription":
                    try:
                        _read_transcription_contract(source)
                    except ValueError as exc:
                        raise HTTPException(422, str(exc)) from exc
            elif source.suffix.lower() not in MEDIA_EXTENSIONS:
                raise HTTPException(422, "Unsupported media format.")
            else:
                try:
                    tracks = inspect_audio_streams(source)
                except MediaInspectionError as exc:
                    raise HTTPException(422, str(exc)) from exc
                if request.options.audio_stream >= len(tracks):
                    raise HTTPException(422, "Selected audio track is not present in this file.")
        if request.source.kind == "contract" and request.options.source_quality == "on":
            raise HTTPException(422, "Explicit acoustic assessment requires admitted original media.")
        if request.source.kind == "url" and request.options.audio_stream != 0:
            raise HTTPException(422, "Remote audio tracks are unknown until download; use track 0.")
        plan = request.export
        if plan.publish_to_plex and (request.source.kind != "plex" or request.task != "subtitles"):
            raise HTTPException(422, "Plex sidecar publish requires a Plex library subtitle job.")
        if plan.destination:
            try:
                validate_destination(plan.destination, settings.export_roots or export_roots(PROJECT))
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
        elif plan.artifacts or plan.save_remote_media:
            raise HTTPException(422, "Select an output destination for requested exports.")
        if plan.save_remote_media and request.source.kind != "url":
            raise HTTPException(422, "Remote media export requires a URL source.")
        if "ass" in plan.artifacts and request.task != "subtitles":
            raise HTTPException(422, "ASS export requires a subtitles task.")
        if "srt" in plan.artifacts and request.task == "transcription":
            raise HTTPException(422, "SRT export requires translation or subtitles.")
        if request.source.kind != "contract" and normalize_language_code(request.options.source_language) is None:
            raise HTTPException(422, "Select the actual spoken language for recording recognition.")
        if request.task != "transcription" and request.options.translator == "specialist":
            spoken = request.options.source_language
            if request.source.kind == "contract" and normalize_language_code(spoken) is None:
                try:
                    spoken = json.loads(source.read_text(encoding="utf-8")).get("source_language")
                except (OSError, ValueError, AttributeError) as exc:
                    raise HTTPException(422, "Invalid recording contract.") from exc
            if not is_english_source_to_english(spoken, request.options.target_language):
                try:
                    registry = load_model_resources()
                    from nvidia_transcribe.specialist_translation import direction
                    direction(normalize_language_code(spoken) or spoken, request.options.target_language)
                    for role in ("primary_translation", "fallback_translation"):
                        registry.resolve(role, require_local_paths=True)
                    if request.options.translation_review != "off":
                        registry.resolve("translation_review", require_local_paths=True)
                except (ValueError, OSError) as exc:
                    raise HTTPException(422, f"Dedicated translation unavailable: {exc}") from exc
        return runner.submit(request, source)

    @app.get("/api/jobs/{job_id}/review")
    def review(job_id: str, offset: int = Query(0, ge=0, le=50000),
               limit: int = Query(10, ge=1, le=50), receipt: str | None = Query(None, max_length=64)) -> dict:
        root = runner.path(job_id)
        record = runner.get(job_id)
        if offset and receipt is None:
            raise HTTPException(409, "Pagination requires the first-page receipt.")
        result = {"state": "unavailable", "items": [], "total": None, "next_offset": None,
                  "contract_sha256": None, "receipt": None}
        if record.get("state") not in ("complete", "failed"):
            if receipt:
                raise HTTPException(409, "Job no longer terminal.")
            return {**result, "state": "not_terminal"}
        try:
            raw, contract = selected_snapshot(root)
            result["contract_sha256"] = sha(raw)
            checkpoint_root = root
            binding = record.get("rerender")
            if binding:
                if binding["contract_sha256"] != sha(raw):
                    raise ValueError("Rerender snapshot mismatch")
                parent = runner.get(binding["parent_job_id"])
                checkpoint_root = runner.path(binding["parent_job_id"])
                if parent.get("state") not in ("complete", "failed") or sha(selected_snapshot(checkpoint_root)[0]) != sha(raw):
                    raise ValueError("Stale parent evidence")
            checkpoint = read_owned(checkpoint_root, "output/translation-review.checkpoint.json", MAX_CHECKPOINT)
            if binding and binding.get("parent_checkpoint_sha256") != sha(checkpoint):
                raise ValueError("Stale parent checkpoint")
            identity = sha((sha(raw) + sha(checkpoint)).encode("ascii"))
            if receipt is not None and receipt != identity:
                raise HTTPException(409, "Review receipt changed; reload first page.")
            result.update(receipt=identity, **review_page(contract, parse_document(checkpoint), offset=offset, limit=limit))
            return result
        except FileNotFoundError:
            if receipt:
                raise HTTPException(409, "Review evidence no longer available.")
            return {**result, "state": "missing"}
        except EvidenceTooLarge:
            if receipt:
                raise HTTPException(409, "Review evidence no longer admitted.")
            return {**result, "state": "too_large"}
        except (ValueError, RuntimeError, OSError, KeyError, TypeError, IndexError, AttributeError, OverflowError, RecursionError):
            if receipt:
                raise HTTPException(409, "Review evidence no longer valid.")
            return {**result, "state": "invalid"}

    @app.post("/api/jobs/{job_id}/rerender", status_code=202)
    def rerender(job_id: str, request: RerenderRequest) -> dict:
        root = runner.path(job_id)
        parent = runner.get(job_id)
        if parent.get("state") != "complete":
            raise HTTPException(409, "Only completed selected-English jobs may be rerendered in Studio.")
        opt = request.options
        if request.export.save_remote_media:
            raise HTTPException(422, "Offline render does not export remote media.")
        plan = request.export
        if plan.publish_to_plex and (request.source.kind != "plex" or request.task != "subtitles"):
            raise HTTPException(422, "Plex sidecar publish requires a Plex library subtitle job.")
        if set(plan.artifacts) - {"srt", "ass", "translated_contract", "subtitle_metadata", "presentation_observations"}:
            raise HTTPException(422, "Unsupported offline export artifact.")
        if any(fmt in plan.artifacts and fmt not in opt.formats for fmt in ("srt", "ass")):
            raise HTTPException(422, "Export format must be rendered.")
        if plan.artifacts and not plan.destination:
            raise HTTPException(422, "Select an explicit export destination.")
        try:
            if plan.destination:
                validate_destination(plan.destination, settings.export_roots or export_roots(PROJECT))
            raw, contract = selected_snapshot(root)
            if (contract.get("translation_review") or {}).get("status") == "completed_with_errors":
                raise ValueError("Required review remains failed")
            if sha(raw) != request.contract_sha256:
                raise HTTPException(409, "Selected English changed; reload the job.")
            from nvidia_transcribe.studio_review import validate_physical_delivery, verify_offline_delivery
            if parent.get("rerender"):
                verify_offline_delivery(root, parent["rerender"], parent["request"]["options"]["formats"])
            else:
                validate_physical_delivery(root, raw, contract)
            observations = None
            if owned_path(root, "output/presentation.observations.json").exists():
                from nvidia_transcribe.presentation import admit_observations
                observations = read_owned(root, "output/presentation.observations.json")
                admit_observations(parse_document(observations), contract.get("source") or {})
            signs = (read_owned(root, "output/" + SIGNS_NAME)
                     if owned_path(root, "output/" + SIGNS_NAME).exists() else None)
            previous = parent.get("rerender")
            evidence_parent = previous["parent_job_id"] if previous else job_id
            checkpoint_sha = previous.get("parent_checkpoint_sha256") if previous else None
            if not previous and owned_path(root, "output/translation-review.checkpoint.json").exists():
                try:
                    checkpoint_raw = read_owned(root, "output/translation-review.checkpoint.json", MAX_CHECKPOINT)
                    checkpoint_sha = sha(checkpoint_raw)
                    # If compatible native evidence is present, reject a
                    # corrupted final comparator/selection binding as well.
                    review_page(contract, parse_document(checkpoint_raw), offset=0, limit=1)
                except EvidenceTooLarge:
                    # Rendering depends on selected English, not the review
                    # checkpoint. The inspection endpoint reports its own limit.
                    checkpoint_sha = None
            render_options = Options(translation_review="off", source_language="auto", **opt.model_dump())
            spec = JobRequest(source=Source(kind="contract", value=str(root / "output/translated.contract.json")),
                              options=render_options, export=plan)
            source_path = Path(parent["source_path"]) if parent.get("source_path") else None
            return runner.submit(spec, source_path, snapshot=(raw, observations, evidence_parent, checkpoint_sha),
                                 signs=signs)
        except (ValueError, OSError, RuntimeError, KeyError, TypeError, AttributeError, IndexError, RecursionError) as exc:
            raise HTTPException(422, "Selected-English render admission failed.") from exc

    @app.get("/api/jobs/{job_id}/provenance")
    def job_provenance(job_id: str) -> dict:
        root = runner.path(job_id)
        record = runner.get(job_id)
        if record.get("state") not in ("complete", "failed", "interrupted", "cancelled"):
            return {"schema": provenance.SCHEMA, "job_id": job_id, "state": "not_terminal"}
        try:
            # Keep the existing Studio owned-artifact security boundary.
            for directory in ("asr", "output"):
                owned_path(root, directory)
            return provenance.inspect_job(root, record)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
            return {"schema": provenance.SCHEMA, "job_id": job_id, "state": "unavailable"}

    @app.get("/api/jobs/{job_id}/retention")
    def retention(job_id: str) -> dict:
        root = runner.path(job_id)
        state = runner.get(job_id).get("state")
        items = []
        for item in artifacts(job_id):
            rel = item["path"]
            if not rel.startswith("output/") or Path(rel).suffix not in (".srt", ".ass"):
                continue
            path = owned_path(root, rel)
            if path.is_file() and path.stat().st_nlink == 1:
                items.append({"path": rel, "bytes": path.stat().st_size})
        terminal = state in ("complete", "failed", "cancelled", "interrupted")
        return {"state": state, "automatic_deletion": False, "deletion_authorized": False,
                "eligible_for_review": terminal, "items": items if terminal else [],
                "scope": "generated_subtitle_inventory_only"}

    @app.get("/api/job-history")
    def job_history(offset: int = Query(0, ge=0), limit: int = Query(20, ge=1, le=100)) -> dict:
        # Unlike the legacy /api/jobs, history covers all retained jobs.
        records = []
        for path in settings.job_root.glob("*/job.json"):
            try:
                records.append(runner.get(path.parent.name))
            except (OSError, ValueError, HTTPException):
                continue
        records.sort(key=lambda record: record.get("created_at", 0), reverse=True)
        return {"items": records[offset:offset + limit], "total": len(records),
                "next_offset": offset + limit if offset + limit < len(records) else None}

    @app.get("/api/jobs")
    def jobs() -> list[dict]:
        records = []
        for path in settings.job_root.glob("*/job.json"):
            try:
                records.append(runner.get(path.parent.name))
            except (OSError, ValueError, HTTPException):
                continue
        return sorted(records, key=lambda r: r["created_at"], reverse=True)[:50]

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str) -> dict:
        return runner.get(job_id)

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str) -> dict:
        return runner.cancel(job_id)

    @app.get("/api/jobs/{job_id}/logs")
    def logs(job_id: str) -> dict:
        path = runner.path(job_id) / "execution.log"
        if not path.exists():
            return {"lines": []}
        with path.open("rb") as fp:
            fp.seek(max(0, path.stat().st_size - 24000))
            value = fp.read().decode("utf-8", errors="replace")
        return {"lines": value.splitlines()[-100:]}

    @app.get("/api/jobs/{job_id}/log/chunk")
    def log_chunk(job_id: str, offset: int = Query(0, ge=0),
                  limit: int = Query(65536, ge=1, le=131072)) -> dict:
        path = runner.path(job_id) / "execution.log"
        if not path.is_file():
            return {"text": "", "next_offset": 0, "total": 0, "complete": True}
        total = path.stat().st_size
        if offset > total:
            raise HTTPException(416, "Log offset exceeds file length.")
        with path.open("rb") as handle:
            handle.seek(offset)
            data = handle.read(limit)
            # Include at most three continuation bytes for a split UTF-8 codepoint.
            for _ in range(3):
                try:
                    decoded = data.decode("utf-8")
                    break
                except UnicodeDecodeError as exc:
                    if exc.reason != "unexpected end of data":
                        decoded = data.decode("utf-8", errors="replace")
                        break
                    extra = handle.read(1)
                    if not extra:
                        decoded = data.decode("utf-8", errors="replace")
                        break
                    data += extra
            else:
                decoded = data.decode("utf-8", errors="replace")
        end = offset + len(data)
        return {"text": decoded, "next_offset": end,
                "total": total, "complete": end >= total}

    @app.get("/api/jobs/{job_id}/log/download")
    def log_download(job_id: str):
        path = runner.path(job_id) / "execution.log"
        if not path.is_file():
            raise HTTPException(404, "No job log found.")
        return FileResponse(path, filename="nemovox-" + job_id + ".log", media_type="text/plain")

    @app.get("/api/jobs/{job_id}/exports")
    def job_exports(job_id: str) -> dict:
        job_root = runner.path(job_id)
        path = job_root / "exports.json"
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        return runner.get(job_id).get("export_report") or {
            "status": "disabled", "directory": None, "items": []}

    @app.get("/api/jobs/{job_id}/preview")
    def preview(job_id: str) -> dict:
        root = runner.path(job_id)
        try:
            output = owned_path(root, "output")
            owned_path(root, "output/subtitles.metadata.json")
        except ValueError as exc:
            raise HTTPException(404, "Unsafe job output.") from exc
        meta = read_render_manifest(output)
        emitted = rendered_artifact_paths(output, meta)
        srt_path = emitted.get("srt")
        presentation = meta.get("presentation")
        # Only current render metadata identifies emitted ASS events. Older
        # retained jobs have occurrence lineage but no display_event_id; keep
        # their existing SRT/transcript fallback instead of inventing IDs or
        # breaking job preview. An incomplete current ledger is not an ASS timeline.
        ass_cues = None
        lineage = meta.get("cue_lineage")
        if ("ass" in emitted and isinstance(presentation, dict)
                and presentation.get("status") != "ass_not_requested"
                and isinstance(lineage, list)
                and all(isinstance(row, dict) and
                        (row.get("disposition") != "displayed"
                         or type(row.get("display_event_id")) is int)
                        for row in lineage)):
            unique = {}
            for row in lineage:
                interval = row.get("display_interval")
                if row.get("disposition") == "displayed" and interval:
                    unique.setdefault(row["display_event_id"], {
                        "start": interval[0], "end": interval[1], "text": row["text"],
                        "utterance_id": row["occurrence_id"], "lane": row.get("lane"),
                        **({"ass_bounds":row["ass_bounds"]} if row.get("ass_bounds") else {})})
            ass_cues = sorted(unique.values(), key=lambda r:r["start"])
        if srt_path is None and ass_cues is not None:
            return {"kind": "subtitles", "cues": ass_cues, "ass_cues": ass_cues,
                    "presentation": presentation, "display_stats": meta.get("subtitles"),
                    "adaptive_admission": meta.get("adaptive_admission")}
        if srt_path is not None:
            try:
                text = read_owned(root, str(srt_path.relative_to(root))).decode("utf-8")
            except (ValueError, OSError) as exc:
                raise HTTPException(422, "Invalid or unsafe subtitle preview.") from exc
            return {"kind": "subtitles", "cues": _srt_cues(text),
                    "ass_cues": ass_cues, "presentation": presentation, "display_stats": meta.get("subtitles"),
                    "adaptive_admission": meta.get("adaptive_admission")}
        try:
            relative = "output/translated.contract.json"
            if not owned_path(root, relative).is_file():
                relative = "asr/recording.contract.json"
            value = parse_document(read_owned(root, relative))
        except FileNotFoundError:
            return {"kind": "pending", "cues": []}
        except (ValueError, OSError, RecursionError) as exc:
            raise HTTPException(422, "Invalid or unsafe job preview.") from exc
        cues = [{
            "start": u.get("source_start"), "end": u.get("source_end"),
            "text": u.get("translated_text") or u.get("refined_text") or u.get("source_text") or "",
            "speaker": u.get("speaker_id") or u.get("global_speaker_id"),
            "utterance_id": u.get("utterance_id") or u.get("id"),
        } for u in value.get("utterances", [])]
        return {"kind": "transcript", "cues": cues}

    @app.get("/api/jobs/{job_id}/artifacts")
    def artifacts(job_id: str) -> list[dict]:
        root = runner.path(job_id)
        try:
            output = owned_path(root, "output")
            owned_path(root, "output/subtitles.metadata.json")
            owned_path(root, "asr")
            owned_path(root, "remote")
        except ValueError as exc:
            raise HTTPException(404, "Unsafe job output.") from exc
        emitted = rendered_artifact_paths(output, read_render_manifest(output))
        paths = [
            root / "asr/recording.contract.json",
            root / "asr/transcript.txt",
            root / "output/refined.contract.json",
            root / "output/translated.contract.json",
            root / "output/raw_source_transcript.txt",
            root / "output/refined_source_transcript.txt",
            root / "output/final_english_subtitles.txt",
            root / "output/subtitles.metadata.json",
            *emitted.values(),
            *(sorted(p for p in (root / "remote").glob("*")
                      if p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS)
              if (root / "remote").is_dir() else []),
        ]
        return [{
            "name": p.name, "path": str(p.relative_to(root)),
            "url": "/api/jobs/" + job_id + "/artifact/" + quote(p.relative_to(root).as_posix(), safe="/"),
        } for p in paths if p.is_file() and not p.is_symlink()
           and p.resolve().is_relative_to(root.resolve()) and p.stat().st_nlink == 1]

    @app.get("/api/jobs/{job_id}/artifact/{path:path}")
    def artifact(job_id: str, path: str):
        root = runner.path(job_id)
        try:
            candidate = owned_path(root, path)
            if path not in {item["path"] for item in artifacts(job_id)}:
                raise ValueError("Unlisted job artifact")
            if not candidate.is_file() or candidate.stat().st_nlink != 1:
                raise ValueError("Unsafe job artifact")
        except (ValueError, OSError):
            raise HTTPException(404, "Artifact not found.")
        return FileResponse(candidate, filename=candidate.name)

    @app.get("/api/jobs/{job_id}/media")
    def stream_media(job_id: str):
        value = runner.get(job_id)
        path_raw = value.get("source_path")
        if not path_raw:
            raise HTTPException(404, "Media not available yet.")
        path = Path(path_raw).resolve()
        allowed = settings.media_roots + settings.plex_root_paths + (settings.upload_root, settings.job_root)
        if path.suffix.lower() == ".json" and path.is_file() and _within(path, allowed):
            try:
                contract_doc = json.loads(path.read_text(encoding="utf-8"))
                embedded = (contract_doc.get("source") or {}).get("path")
                if embedded:
                    path = Path(str(embedded)).expanduser().resolve()
            except (OSError, ValueError):
                raise HTTPException(404, "Media not available for preview.")
        if not path.is_file() or not _within(path, allowed) or path.suffix.lower() not in MEDIA_EXTENSIONS:
            raise HTTPException(404, "Media not available for preview.")
        return FileResponse(path)

    frontend = PROJECT / "web" / "dist"
    if frontend.is_dir():
        from fastapi.staticfiles import StaticFiles
        app.mount("/", StaticFiles(directory=frontend, html=True), name="web")
    return app


app = create_app()

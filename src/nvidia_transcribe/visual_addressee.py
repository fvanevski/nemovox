"""Bounded, triggered, abstention-safe visual addressee gender check (Issue #155 O4).

Runs only on utterances containing a singular gender-ambiguous direct-address
honorific (or English draft honorific), deterministically excluding plural/group
address markers, capped per episode, and reusing the already-open Qwen4 review
session with zero extra model startup.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Sequence

from nvidia_transcribe import reasoning_uses
from nvidia_transcribe.media import still_jpegs
from nvidia_transcribe.ninfer_messages_client import RequestNotSent, VerifiedNativeError, image_content_block
from nvidia_transcribe.resource_lifecycle import ResourceLifecycleError

SCHEMA = "visual_addressee/v1"
DEFAULT_MAX_CHECKS = 12
DEFAULT_FRAME_FRACTIONS = (0.15, 0.50, 0.85)
EXTRACT_WORKERS = 4

# Deterministically exclude plural/group address markers before any visual call.
_PLURAL_GROUP_RE = re.compile(r"(诸位|各位|大家|你们|众人|所有人)")

# Singular gender-neutral or context-dependent Chinese direct-address honorifics.
_ZH_SINGULAR_HONORIFIC_RE = re.compile(
    r"(客官|客人|大人|阁下|先生|前辈|大师|陛下|殿下|老板|长官|老师|贵客|这位)"
)

# High-priority subset most likely to suffer Sir/Madam or gendered-pronoun ambiguity.
_ZH_HIGH_PRIORITY_RE = re.compile(r"(客官|客人|大人|阁下|先生|这位|贵客)")

# English MT draft honorifics that commit to a gender.
_EN_GENDERED_HONORIFIC_RE = re.compile(
    r"\b(Sir|Madam|Ma'am|My Lord|My Lady|Your Highness|Your Excellency|Master|Mistress)\b",
    re.IGNORECASE,
)

SYSTEM_PROMPT = (
    "You determine the visual gender of the SINGLE direct addressee of [TARGET LINE] in a video scene. "
    "Respond ONLY with a JSON object matching the schema. "
    "Step 1: inspect visible_people_gender across the provided frames. "
    "Step 2: set is_single_addressee_visually_grounded=true ONLY if a single specific person "
    "being directly addressed by [TARGET LINE] is visually grounded (either clearly on screen, or the sole non-speaker "
    "conversation partner shown in the shot/reverse-shot). Set is_single_addressee_visually_grounded=false if the speaker "
    "is addressing a group/multiple people, if the addressee is off-screen, or if mixed-gender people make it ambiguous "
    "who is addressed. "
    "Step 3: set addressee_gender to 'male' or 'female' ONLY when is_single_addressee_visually_grounded is true; "
    "otherwise set addressee_gender to 'unknown'."
)

RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "visible_people_gender": {
            "type": "string",
            "enum": [
                "single_male",
                "single_female",
                "multiple_same_male",
                "multiple_same_female",
                "multiple_mixed",
                "none_or_unclear",
            ],
        },
        "is_single_addressee_visually_grounded": {"type": "boolean"},
        "addressee_gender": {"type": "string", "enum": ["male", "female", "unknown"]},
    },
    "required": [
        "visible_people_gender",
        "is_single_addressee_visually_grounded",
        "addressee_gender",
    ],
    "additionalProperties": False,
}


def _uid(u: dict[str, Any], idx: int) -> str:
    return str(u.get("id") or u.get("utterance_id") or f"u{idx:04d}")


def _source_text(u: dict[str, Any]) -> str:
    return str(u.get("source_text") or u.get("text") or "").strip()


def _draft_text(u: dict[str, Any]) -> str:
    return str(u.get("translated_text") or u.get("machine_translation") or "").strip()


def _timing(u: dict[str, Any]) -> tuple[float, float] | None:
    s = u.get("source_start", u.get("start_s", u.get("start")))
    e = u.get("source_end", u.get("end_s", u.get("end")))
    if s is None or e is None:
        return None
    try:
        sf, ef = float(s), float(e)
    except (TypeError, ValueError):
        return None
    if sf < 0.0 or ef <= sf:
        return None
    return (sf, ef)


def select_addressee_candidates(
    utterances: Sequence[dict[str, Any]],
    *,
    max_checks: int = DEFAULT_MAX_CHECKS,
) -> list[dict[str, Any]]:
    """Select bounded singular direct-address candidates, excluding plural/group lines."""
    if max_checks <= 0:
        return []
    scored: list[tuple[int, int, dict[str, Any]]] = []
    for idx, u in enumerate(utterances):
        timing = _timing(u)
        if timing is None:
            continue
        zh = _source_text(u)
        en = _draft_text(u)
        if not zh and not en:
            continue
        if _PLURAL_GROUP_RE.search(zh):
            continue
        en_hit = bool(_EN_GENDERED_HONORIFIC_RE.search(en))
        zh_high = bool(_ZH_HIGH_PRIORITY_RE.search(zh))
        zh_hit = zh_high or bool(_ZH_SINGULAR_HONORIFIC_RE.search(zh))
        if not (zh_hit or en_hit):
            continue
        priority = (0 if en_hit else 1) + (0 if zh_high else 1)
        scored.append((
            priority,
            idx,
            {
                "index": idx,
                "utterance_id": _uid(u, idx),
                "speaker_id": str(u.get("speaker_id") or "?"),
                "start_s": timing[0],
                "end_s": timing[1],
                "trigger": (
                    "en_and_zh" if (en_hit and zh_hit) else
                    "en_honorific" if en_hit else "zh_honorific"
                ),
            },
        ))
    scored.sort(key=lambda item: (item[0], item[1]))
    chosen = [item[2] for item in scored[:max_checks]]
    chosen.sort(key=lambda item: item["index"])
    return chosen


def _has_video_stream(media_path: Path) -> bool:
    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(media_path),
            ],
            capture_output=True, text=True, timeout=15, check=False,
        )
        return proc.returncode == 0 and "video" in (proc.stdout or "").lower()
    except (OSError, subprocess.SubprocessError):
        return False


def extract_addressee_frames(
    media_path: Path,
    start_s: float,
    end_s: float,
    out_dir: Path,
    uid: str,
) -> list[bytes]:
    """Extract 3 JPEG frames (15%, 50%, 85%) across an utterance window."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dur = max(0.4, end_s - start_s)
    safe_uid = re.sub(r"[^A-Za-z0-9._-]+", "_", uid)
    return [frame for frame in still_jpegs(media_path, [
        (start_s + dur * frac, out_dir / f"{safe_uid}_f{k}.jpg")
        for k, frac in enumerate(DEFAULT_FRAME_FRACTIONS)]) if frame]


def _masked_dialogue_context(utterances: Sequence[dict[str, Any]], idx: int, radius: int = 3) -> str:
    lines: list[str] = []
    for j in range(max(0, idx - radius), min(len(utterances), idx + radius + 1)):
        uj = utterances[j]
        spk = str(uj.get("speaker_id") or "?")
        if j == idx:
            lines.append(f">>> {spk}: [TARGET LINE — speaker directly addresses someone]")
        else:
            lines.append(f"    {spk}: {_source_text(uj)}")
    return "\n".join(lines)


def _atomic_write(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def observe_visual_addressees(
    utterances: Sequence[dict[str, Any]],
    *,
    media_path: str | Path | None,
    client: Any,
    checkpoint_path: str | Path | None = None,
    resume: bool = True,
    max_checks: int = DEFAULT_MAX_CHECKS,
    frame_extractor: Callable[[Path, float, float, Path, str], list[bytes]] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Run bounded, abstention-safe visual addressee checks on triggered utterances."""
    t0 = time.monotonic()
    candidates = select_addressee_candidates(utterances, max_checks=max_checks)
    if not candidates:
        return {}, {
            "schema": SCHEMA,
            "status": "skipped_no_candidates",
            "candidates": 0,
            "checked": 0,
            "admitted": 0,
            "abstained": 0,
            "failed": 0,
            "reused": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "wall_s": round(time.monotonic() - t0, 2),
        }
    if client is None or media_path is None:
        return {}, {
            "schema": SCHEMA,
            "status": "skipped_unavailable",
            "candidates": len(candidates),
            "checked": 0,
            "admitted": 0,
            "abstained": 0,
            "failed": 0,
            "reused": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "wall_s": round(time.monotonic() - t0, 2),
        }

    media = Path(media_path)
    if frame_extractor is None and (not media.is_file() or not _has_video_stream(media)):
        return {}, {
            "schema": SCHEMA,
            "status": "skipped_no_video",
            "candidates": len(candidates),
            "checked": 0,
            "admitted": 0,
            "abstained": 0,
            "failed": 0,
            "reused": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "wall_s": round(time.monotonic() - t0, 2),
        }

    extract = frame_extractor or extract_addressee_frames
    ckpt = Path(checkpoint_path) if checkpoint_path is not None else None
    frames_dir = (ckpt.parent / "visual-addressee-frames") if ckpt is not None else Path("/tmp/nemovox-visual-addressee")

    controls = reasoning_uses.controls_for(client, "visual_addressee")
    client = reasoning_uses.for_use(client, "visual_addressee")
    model_fp = str(getattr(client, "execution_fingerprint", "") or "")
    binding = hashlib.sha256(
        json.dumps({
            "schema": SCHEMA,
            "media_name": media.name,
            "model_fp": model_fp,
            "controls": controls.wire(),
            "max_tokens": controls.max_tokens,
            "prompt": SYSTEM_PROMPT,
        }, sort_keys=True).encode("utf-8")
    ).hexdigest()

    prior: dict[str, dict[str, Any]] = {}
    if resume and ckpt is not None and ckpt.is_file():
        try:
            doc = json.loads(ckpt.read_text(encoding="utf-8"))
            if doc.get("schema") == SCHEMA and doc.get("binding") == binding and isinstance(doc.get("items"), dict):
                prior = dict(doc["items"])
        except (OSError, ValueError, TypeError):
            prior = {}

    complete_fn = getattr(client, "complete_without_recovery", None) or client.complete
    items: dict[str, dict[str, Any]] = dict(prior)
    admitted: dict[str, dict[str, Any]] = {}
    checked = reused = abstained = failed = 0
    prompt_tokens = completion_tokens = 0

    contexts = [_masked_dialogue_context(utterances, cand["index"]) for cand in candidates]
    item_keys = [hashlib.sha256(
        json.dumps({
            "uid": cand["utterance_id"],
            "start_s": round(cand["start_s"], 3),
            "end_s": round(cand["end_s"], 3),
            "context": ctx,
        }, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest() for cand, ctx in zip(candidates, contexts)]

    def reusable(uid: str, item_key: str) -> bool:
        cached = prior.get(uid)
        return (isinstance(cached, dict) and cached.get("item_key") == item_key
                and cached.get("status") in ("admitted", "abstained"))

    # Every frame is read before the first request, so the model is not held for it.
    unread = [cand for cand, key in zip(candidates, item_keys) if not reusable(cand["utterance_id"], key)]
    with ThreadPoolExecutor(EXTRACT_WORKERS) as pool:
        frames = dict(zip((cand["utterance_id"] for cand in unread), pool.map(
            lambda c: extract(media, c["start_s"], c["end_s"], frames_dir, c["utterance_id"]), unread)))

    for cand, ctx, item_key in zip(candidates, contexts, item_keys):
        uid = cand["utterance_id"]
        if reusable(uid, item_key):
            cached = prior[uid]
            reused += 1
            if cached["status"] == "admitted" and cached.get("addressee_gender") in ("male", "female"):
                admitted[uid] = {
                    "addressee_gender": cached["addressee_gender"],
                    "visible_people_gender": cached.get("visible_people_gender", "none_or_unclear"),
                    "grounded": True,
                }
            else:
                abstained += 1
            continue

        frame_bytes = frames[uid]
        if not frame_bytes:
            abstained += 1
            items[uid] = {"item_key": item_key, "status": "abstained", "reason": "no_frames"}
            if ckpt is not None:
                _atomic_write(ckpt, {"schema": SCHEMA, "binding": binding, "items": items})
            continue

        user_blocks: list[dict[str, Any]] = [
            image_content_block(fb, media_type="image/jpeg") for fb in frame_bytes
        ]
        user_blocks.append({
            "type": "text",
            "text": (
                f"Surrounding dialogue (target line masked):\n{ctx}\n\n"
                f"Determine whether the single direct addressee of [TARGET LINE] (spoken by {cand['speaker_id']}) "
                f"is visually grounded and their gender."
            ),
        })

        unavailable = False
        try:
            resp = complete_fn(
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_blocks},
                ],
                max_tokens=controls.max_tokens,
                temperature=0.0,
                **controls.wire(include_retry=False),
                response_format={"type": "json_schema", "schema": RESPONSE_SCHEMA},
            )
            checked += 1
            usage = resp.get("usage") or {}
            prompt_tokens += int(usage.get("prompt_tokens", 0))
            completion_tokens += int(usage.get("completion_tokens", 0))
            raw_text = resp["choices"][0]["message"]["content"]
            parsed = json.loads(raw_text)
            grounded = bool(parsed.get("is_single_addressee_visually_grounded"))
            gender = str(parsed.get("addressee_gender") or "unknown")
            visible = str(parsed.get("visible_people_gender") or "none_or_unclear")
            if grounded and gender in ("male", "female"):
                admitted[uid] = {
                    "addressee_gender": gender,
                    "visible_people_gender": visible,
                    "grounded": True,
                }
                items[uid] = {
                    "item_key": item_key,
                    "status": "admitted",
                    "addressee_gender": gender,
                    "visible_people_gender": visible,
                    "grounded": True,
                }
            else:
                abstained += 1
                items[uid] = {
                    "item_key": item_key,
                    "status": "abstained",
                    "addressee_gender": "unknown",
                    "visible_people_gender": visible,
                    "grounded": grounded,
                }
        except RequestNotSent:
            raise
        except Exception as exc:
            failed += 1
            items[uid] = {
                "item_key": item_key,
                "status": "failed",
                "error": type(exc).__name__,
            }
            # A settled failure of one request says nothing about the next line.
            unavailable = (isinstance(exc, ResourceLifecycleError)
                           and not isinstance(exc, VerifiedNativeError))
        if ckpt is not None:
            _atomic_write(ckpt, {"schema": SCHEMA, "binding": binding, "items": items})
        if unavailable:
            break  # the model cannot serve this stage: do not start it again per line

    return admitted, {
        "schema": SCHEMA,
        "status": "completed" if failed == 0 else "completed_with_errors",
        "candidates": len(candidates),
        "checked": checked,
        "reused": reused,
        "admitted": len(admitted),
        "abstained": abstained,
        "failed": failed,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "wall_s": round(time.monotonic() - t0, 2),
    }

"""Compact optional attribution; never a substitute for semantic receipt authority.

Only code objects of named producing callables and bounded installed Python
source observations are claimed. This is not a signed build or full memory
attestation. Readers never infer historical execution from the current checkout.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import fcntl
import hashlib
import json
import marshal
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import threading
import time
import types
import uuid

SCHEMA = "nemovox-execution-provenance/v1"
ROOT_SCHEMA = "nemovox-execution-root/v1"
PRODUCER_SCHEMA = "nemovox-execution-producer/v1"
MARKER = "execution-provenance-root.json"
MANIFEST = "execution-provenance.json"
MAX_DOCUMENT = 4 * 1024 * 1024
MAX_ARTIFACT = 128 * 1024 * 1024
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_ID = re.compile(r"[0-9a-f]{32}\Z")
_GIT = re.compile(r"[0-9a-f]{40}\Z")
ROLES = frozenset({"cli", "studio_admission", "studio_launch", "studio_snapshot", "recording", "source", "translation", "review", "selection", "render", "export", "source_assessment"})
OPERATIONS = frozenset({"generated", "checkpoint", "projection", "retained_copy", "offline_render", "export_observation"})
KINDS = frozenset({"recording", "recording_manifest", "native_observation", "source_transcript", "source_quality", "canonical_source", "refined", "mt_checkpoint", "review_checkpoint", "selected", "presentation", "render_metadata", "srt", "ass", "exports", "source_interpretation", "raw_source", "refined_source", "final_english"})
_CONTEXT = ContextVar("nemovox_execution_context", default=None)
_PROCESS = None
_PROCESS_LOCK = threading.Lock()
# Capture the native process interface, not model-worker mocks in the pipeline.
_POPEN = subprocess.Popen


def _matches(value, pattern):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _git(root, *args):
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    # Do not inherit an unrelated checkout/index from the caller.
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"):
        env.pop(name, None)
    try:
        with _POPEN(["git", "-c", "core.fsmonitor=false", "-C", str(root), *args],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env) as p:
            try:
                raw, _ = p.communicate(timeout=2)
            except subprocess.TimeoutExpired:
                p.kill()
                p.communicate()
                return None
            return raw if p.returncode == 0 and len(raw) <= MAX_DOCUMENT else None
    except OSError:
        return None


def _repo_ref(root):
    raw = _git(root, "rev-parse", "HEAD", "HEAD^{tree}")
    if raw is not None:
        fields = raw.decode("ascii", errors="replace").splitlines()
        if len(fields) == 2 and all(_matches(x, _GIT) for x in fields):
            return fields
    return [None, None]


def _package():
    package = Path(__file__).resolve().parent
    files = {}
    blobs = {}
    status = "observed"
    try:
        paths = sorted(package.glob("*.py"))
        if not paths or len(paths) > 256:
            raise ValueError("package inventory bound")
        for path in paths:
            if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_DOCUMENT:
                raise ValueError("package source unavailable")
            raw = path.read_bytes()
            files[path.name] = _sha(raw)
            blobs[path.name] = hashlib.sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw).hexdigest()
    except (OSError, ValueError):
        files, blobs, status = {}, {}, "unavailable"
    repo = {"status": "unavailable", "commit": None, "tree": None,
            "tracked_dirty": None, "package_tree_match": None, "untracked_source_count": None}
    root = package.parent.parent
    if package.parent.name == "src" and (root / ".git").exists():
        top = _git(root, "rev-parse", "--show-toplevel")
        if top is not None and Path(os.fsdecode(top.rstrip(b"\n"))).resolve() == root:
            commit, tree = _repo_ref(root)
            if commit is not None:
                repo.update(status="observed", commit=commit, tree=tree)
                dirty = _git(root, "status", "--porcelain=v1", "-z", "--untracked-files=no")
                repo["tracked_dirty"] = bool(dirty) if dirty is not None else None
                listing = _git(root, "ls-tree", "-rz", commit, "--", "src/nvidia_transcribe")
                if listing is not None and status == "observed":
                    tracked = {}
                    for row in listing.split(b"\0"):
                        if not row:
                            continue
                        meta, name = row.split(b"\t", 1)
                        mode, kind, blob = meta.decode("ascii").split()
                        rel = os.fsdecode(name).removeprefix("src/nvidia_transcribe/")
                        if "/" not in rel and rel.endswith(".py"):
                            tracked[rel] = blob if kind == "blob" and mode in {"100644", "100755"} else None
                    repo["package_tree_match"] = tracked == blobs
                    repo["untracked_source_count"] = len(set(blobs) - set(tracked))
                if _repo_ref(root) != [commit, tree]:
                    repo.update(status="moved_during_observation", package_tree_match=None, tracked_dirty=None)
            else:
                root = None
        else:
            root = None
    else:
        root = None
    return package, root, files, {"status": status, "scope": "top_level_python_files",
        "sha256": digest(files) if files else None, "file_count": len(files), "repository": repo}


def _process():
    global _PROCESS
    with _PROCESS_LOCK:
        if _PROCESS is None or _PROCESS[0]["pid"] != os.getpid():
            try:
                package, root, files, observation = _package()
            except (OSError, ValueError, TypeError, UnicodeError):
                package, root, files = Path(__file__).parent, None, {}
                observation = {"status": "unavailable", "scope": "top_level_python_files",
                    "sha256": None, "file_count": 0, "repository": {"status": "unavailable",
                    "commit": None, "tree": None, "tracked_dirty": None, "package_tree_match": None,
                    "untracked_source_count": None}}
            _PROCESS = ({"invocation_id": uuid.uuid4().hex, "pid": os.getpid(),
                         "first_observed_ns": time.time_ns(), "python": list(sys.version_info[:3]),
                         "package": observation}, package, root, files)
        return _PROCESS


def _normalize_code(code):
    return code.replace(co_filename="<source>", co_consts=tuple(
        _normalize_code(v) if isinstance(v, types.CodeType) else v for v in code.co_consts))


def _codes(code):
    yield code
    for value in code.co_consts:
        if isinstance(value, types.CodeType):
            yield from _codes(value)


def _callable_observation(fn, package, files):
    code = getattr(fn, "__code__", None)
    if not isinstance(code, types.CodeType):
        return {"state": "unavailable", "code_sha256": None, "disk_sha256": None, "source_moved": None}
    normalized = _normalize_code(code)
    name = getattr(fn, "__module__", "")
    module = "nvidia_transcribe.cli" if name == "__main__" else name
    expected_name = module.removeprefix("nvidia_transcribe.") + ".py"
    observed = {"state": "unavailable", "code_sha256": _sha(marshal.dumps(normalized)),
                "disk_sha256": None, "source_moved": None,
                "module": module if re.fullmatch(r"nvidia_transcribe\.[a-zA-Z0-9_]+", module) else None,
                "qualname": code.co_qualname if re.fullmatch(r"[a-zA-Z0-9_.<>]{1,128}", code.co_qualname) else None}
    try:
        path = Path(code.co_filename).resolve(strict=True)
        if path.parent != package or path.name != expected_name or observed["module"] is None:
            observed["state"] = "mismatch"
            return observed
        if path.stat().st_size > MAX_DOCUMENT:
            return observed
        raw = path.read_bytes()
        observed["disk_sha256"] = _sha(raw)
        observed["source_moved"] = files.get(path.name) != observed["disk_sha256"] if files else None
        compiled = compile(raw, "<source>", "exec", dont_inherit=True, optimize=sys.flags.optimize)
        observed["state"] = "matched_callable" if any(
            _normalize_code(c) == normalized for c in _codes(compiled)
            if c.co_qualname == code.co_qualname) else "mismatch"
    except (OSError, ValueError, SyntaxError, TypeError):
        pass
    return observed


def _context_from_env(argv_sha256, normalized_sha256):
    value = {"command_sha256": argv_sha256, "normalized_request_sha256": normalized_sha256}
    for key, regex in (("job_id", _ID), ("launch_id", _ID), ("studio_producer_sha256", _HEX),
                       ("job_request_sha256", _HEX), ("expected_command_sha256", _HEX)):
        raw = os.environ.get("NEMOVOX_PROVENANCE_" + key.upper())
        value[key] = raw if _matches(raw, regex) else None
    return value


@contextmanager
def cli_context(argv, normalized, *callables):
    # No raw argv, environment, secrets, user text or source paths are persisted.
    try:
        normalized_sha = digest(normalized)
    except (ValueError, TypeError, OverflowError, RecursionError):
        normalized_sha = None
    # Invalid user inputs must still reach the canonical CLI validator.
    context = _context_from_env(digest(list(argv)), normalized_sha)
    token = _CONTEXT.set(context)
    try:
        entry = capture("cli", *callables)
        context["entrypoint_sha256"] = entry["callable_set_sha256"]
        context["entrypoint_state"] = entry["callable_state"]
        yield
    finally:
        _CONTEXT.reset(token)


def capture(role, *callables, job_id=None, request_sha256=None, effective_config_sha256=None):
    """Observe the actual named callables, not a later reader's checkout."""
    process, package, root, files = _process()
    context = dict(_CONTEXT.get() or {})
    if job_id is not None:
        context["job_id"] = job_id if _matches(job_id, _ID) else None
    if request_sha256 is not None:
        context["job_request_sha256"] = request_sha256 if _matches(request_sha256, _HEX) else None
    if effective_config_sha256 is not None:
        context["effective_config_sha256"] = effective_config_sha256 if _matches(effective_config_sha256, _HEX) else None
    rows = []
    for fn in callables:
        try:
            rows.append(_callable_observation(fn, package, files))
        except (OSError, ValueError, TypeError, AttributeError, RecursionError):
            rows.append({"state": "unavailable", "code_sha256": None, "disk_sha256": None, "source_moved": None})
    states = {r["state"] for r in rows}
    state = "mismatch" if "mismatch" in states else "matched_callable_subset" if states == {"matched_callable"} else "unavailable"
    now = _repo_ref(root) if root is not None else [None, None]
    repo = process["package"]["repository"]
    moved = now != [repo["commit"], repo["tree"]] if repo["commit"] and now[0] else None
    return {"schema": PRODUCER_SCHEMA, "role": role, "observed_ns": time.time_ns(),
            "process": process, "context": context, "callable_state": state,
            "callable_count": len(rows), "callables": rows, "callable_set_sha256": digest(rows) if rows else None,
            "selected_source_moved": any(r["source_moved"] is True for r in rows) if rows else None,
            "repository_moved": moved, "current_commit": now[0], "current_tree": now[1]}


def _relative(root, path):
    root = Path(os.path.abspath(root))
    rel = Path(os.path.abspath(path)).relative_to(root)
    if not rel.parts or ".." in rel.parts:
        raise ValueError("invalid artifact location")
    return rel


def _safe_path(root, relative):
    path = Path(root)
    rel = Path(relative)
    if path.is_symlink() or rel.is_absolute() or not rel.parts or ".." in rel.parts:
        raise ValueError("unsafe provenance path")
    for part in rel.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError("unsafe provenance link")
    return path


def _read(root, relative, limit, *, hashed=False):
    path = _safe_path(root, relative)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        a = os.fstat(f.fileno())
        if not stat.S_ISREG(a.st_mode) or a.st_nlink != 1 or a.st_size > limit:
            raise ValueError("unavailable provenance input")
        if hashed:
            result = hashlib.file_digest(f, "sha256").hexdigest()
        else:
            result = f.read(limit + 1)
            if len(result) != a.st_size:
                raise ValueError("unstable provenance input")
        b = os.fstat(f.fileno())
        c = path.stat(follow_symlinks=False)
        key = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_nlink)
        if key(a) != key(b) or key(b) != key(c):
            raise ValueError("unstable provenance input")
        return result


def _unique(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("duplicate provenance field")
        out[k] = v
    return out


def _document(root, name):
    value = json.loads(_read(root, name, MAX_DOCUMENT), object_pairs_hook=_unique)
    if not isinstance(value, dict):
        raise ValueError("invalid provenance document")
    return value


def _atomic(root, name, value, *, create=False):
    raw = canonical(value)
    if len(raw) > MAX_DOCUMENT:
        raise ValueError("provenance size bound")
    path = _safe_path(root, name)
    fd, tmp = tempfile.mkstemp(prefix=".execution-provenance-", dir=root)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(raw)
            out.flush()
            os.fsync(out.fileno())
        if create:
            os.link(tmp, path)
        else:
            os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _load(root, expected_job=None):
    marker = _document(root, MARKER)
    if (marker.get("schema") != ROOT_SCHEMA or not _matches(marker.get("id"), _ID)
            or marker.get("job_id") is not None and not _matches(marker["job_id"], _ID)
            or expected_job is not None and marker.get("job_id") != expected_job):
        raise ValueError("detached provenance root")
    doc = _document(root, MANIFEST)
    if (doc.get("schema") != SCHEMA or doc.get("root_id") != marker["id"]
            or not all(isinstance(doc.get(k), dict) for k in ("producers", "artifacts", "retained"))):
        raise ValueError("invalid provenance manifest")
    return marker, doc


def _safe_producer(value, expected):
    if not isinstance(value, dict) or digest(value) != expected or value.get("schema") != PRODUCER_SCHEMA or value.get("role") not in ROLES:
        raise ValueError("producer digest mismatch")
    process = value["process"]
    package = process["package"]
    repo = package["repository"]
    ctx = value["context"]
    def hex_or_none(v, regex):
        return v if _matches(v, regex) else None
    def bool_or_none(v):
        return v if type(v) is bool else None
    def int_or_none(v):
        return v if type(v) is int and 0 <= v < 2**64 else None
    if not _matches(process.get("invocation_id"), _ID):
        raise ValueError("invalid producer invocation")
    def enum(v, allowed):
        return v if isinstance(v, str) and v in allowed else "unavailable"
    return {"producer_sha256": expected, "role": value["role"],
            "invocation_id": process["invocation_id"], "pid": int_or_none(process.get("pid")),
            "first_observed_ns": int_or_none(process.get("first_observed_ns")),
            "observed_ns": int_or_none(value.get("observed_ns")),
            "package_sha256": hex_or_none(package.get("sha256"), _HEX),
            "package_file_count": int_or_none(package.get("file_count")),
            "repository_status": enum(repo.get("status"), {"observed", "moved_during_observation", "unavailable"}),
            "commit": hex_or_none(repo.get("commit"), _GIT), "tree": hex_or_none(repo.get("tree"), _GIT),
            "current_commit": hex_or_none(value.get("current_commit"), _GIT),
            "current_tree": hex_or_none(value.get("current_tree"), _GIT),
            "tracked_dirty": bool_or_none(repo.get("tracked_dirty")),
            "package_tree_match": bool_or_none(repo.get("package_tree_match")),
            "untracked_source_count": int_or_none(repo.get("untracked_source_count")),
            "repository_moved": bool_or_none(value.get("repository_moved")),
            "selected_source_moved": bool_or_none(value.get("selected_source_moved")),
            "callable_state": enum(value.get("callable_state"), {"matched_callable_subset", "mismatch", "unavailable"}),
            "callable_set_sha256": hex_or_none(value.get("callable_set_sha256"), _HEX),
            "callable_count": int_or_none(value.get("callable_count")),
            "entrypoint_state": enum(ctx.get("entrypoint_state"), {"matched_callable_subset", "mismatch", "unavailable"}),
            **{k: hex_or_none(ctx.get(k), _ID if k in ("job_id", "launch_id") else _HEX)
               for k in ("job_id", "launch_id", "studio_producer_sha256", "job_request_sha256",
                         "command_sha256", "expected_command_sha256", "normalized_request_sha256", "entrypoint_sha256", "effective_config_sha256")}}


def producer_summary(value):
    return _safe_producer(value, digest(value))


def _key(relative):
    return _sha(os.fsencode(relative.as_posix()))


def _ref(value):
    """Only safe, typed scalar commitments; no foreign free-form metadata."""
    return {"state": value.get("state") if value.get("state") in ("verified", "missing", "mismatch", "unavailable", "detached") else "unavailable",
            **{k: value[k] for k in ("artifact_sha256", "expected_artifact_sha256", "receipt_sha256", "producer_sha256", "root_id")
               if _matches(value.get(k), _ID if k == "root_id" else _HEX)}}


def _retained_lineage(marker, doc, inputs):
    """Resolve a bounded, deduplicated same-root history, never foreign paths."""
    pending = list(inputs)
    seen = set()
    result = []
    while pending:
        ref = pending.pop(0)
        if not isinstance(ref, dict):
            raise ValueError("invalid retained input")
        if ref.get("state") != "verified" or ref.get("root_id") != marker["id"]:
            continue
        rid = ref.get("receipt_sha256")
        if not _matches(rid, _HEX):
            raise ValueError("invalid retained receipt")
        prior = doc["retained"].get(rid)
        if (not isinstance(prior, dict) or digest(prior) != rid
                or prior.get("root_id") != marker["id"]
                or prior.get("producer_sha256") != ref.get("producer_sha256")
                or prior.get("artifact_sha256") != ref.get("artifact_sha256")
                or prior.get("kind") not in KINDS or prior.get("operation") not in OPERATIONS):
            raise ValueError("retained receipt mismatch")
        if rid in seen:
            continue
        producer = _safe_producer(doc["producers"][prior["producer_sha256"]], prior["producer_sha256"])
        if producer["job_id"] != marker["job_id"]:
            raise ValueError("retained producer job mismatch")
        children = prior.get("inputs")
        if not isinstance(children, list) or len(children) > 16 or not all(isinstance(v, dict) for v in children):
            raise ValueError("invalid retained dependency")
        if len(result) >= 64:
            return result, "bounded"
        seen.add(rid)
        result.append({"receipt_sha256": rid, "artifact_sha256": prior["artifact_sha256"],
                       "kind": prior["kind"], "operation": prior["operation"],
                       "producer": producer, "inputs": [_ref(v) for v in children]})
        pending.extend(children)
    return result, "verified"


def resolve(root, path, kind, *, expected_job=None, expected_sha=None):
    """Read-only attribution of exact current bytes. Never executes Git/model code."""
    result = {"state": "missing"}
    if _matches(expected_sha, _HEX):
        result["expected_artifact_sha256"] = expected_sha
    try:
        rel = _relative(root, path)
        actual = _read(root, rel, MAX_ARTIFACT, hashed=True)
        result["artifact_sha256"] = actual
        if expected_sha is not None and actual != expected_sha:
            return {**result, "state": "mismatch"}
        try:
            marker, doc = _load(root, expected_job)
        except ValueError:
            return {**result, "state": "detached"}
        except FileNotFoundError:
            if (Path(root) / MANIFEST).exists():
                return {**result, "state": "detached"}
            return result
        receipt = doc["artifacts"].get(_key(rel))
        if receipt is None:
            return result
        if not isinstance(receipt, dict) or set(receipt) != {"record", "sha256"} or digest(receipt["record"]) != receipt["sha256"]:
            return {**result, "state": "mismatch"}
        body = receipt["record"]
        if (body["root_id"] != marker["id"] or body["artifact_key"] != _key(rel)
                or body["kind"] != kind or body["operation"] not in OPERATIONS or body["artifact_sha256"] != actual):
            return {**result, "state": "mismatch"}
        producer_id = body["producer_sha256"]
        if not _matches(producer_id, _HEX) or producer_id not in doc["producers"]:
            return {**result, "state": "mismatch"}
        try:
            producer = _safe_producer(doc["producers"][producer_id], producer_id)
        except (ValueError, KeyError, TypeError, AttributeError):
            return {**result, "state": "mismatch"}
        if producer["job_id"] != marker["job_id"]:
            return {**result, "state": "detached"}
        inputs = body["inputs"]
        if not isinstance(inputs, list) or len(inputs) > 16 or not all(isinstance(v, dict) for v in inputs):
            return {**result, "state": "mismatch"}
        # Any same-root retained receipt is an immutable observed preimage;
        # it is not a claim that overwritten prior artifact bytes still exist.
        try:
            lineage, lineage_state = _retained_lineage(marker, doc, inputs)
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            return {**result, "state": "mismatch", "retained_lineage_state": "mismatch"}
        return {**result, "state": "verified", "root_id": marker["id"], "receipt_sha256": receipt["sha256"],
                "producer_sha256": producer_id, "producer": producer, "operation": body["operation"],
                "inputs": [_ref(v) for v in inputs], "retained_lineage": lineage,
                "retained_lineage_state": lineage_state,
                "recorded_ns": body.get("recorded_ns") if type(body.get("recorded_ns")) is int else None}
    except FileNotFoundError:
        return result
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError, OverflowError):
        return {**result, "state": "unavailable"}


class Scope:
    """One producing boundary. Existing artifacts are never stamped on inspection."""
    def __init__(self, root, role, *callables, job_id=None, request_sha256=None, effective_config_sha256=None):
        self.root = Path(root)
        self.producer = capture(role, *callables, job_id=job_id, request_sha256=request_sha256, effective_config_sha256=effective_config_sha256)
        self.id = digest(self.producer)
        self.job_id = self.producer["context"].get("job_id")

    def retain(self, path, kind, *, root=None, expected_sha=None):
        return resolve(self.root if root is None else root, path, kind,
                       expected_job=self.job_id if root is None else None, expected_sha=expected_sha)

    def bind(self, path, kind, operation, *, actual_sha=None, inputs=()):
        """Bind a successfully published artifact. Failure limits attribution only."""
        try:
            if kind not in KINDS or operation not in OPERATIONS:
                raise ValueError("invalid provenance kind")
            rel = _relative(self.root, path)
            actual_sha = actual_sha or _read(self.root, rel, MAX_ARTIFACT, hashed=True)
            if not _matches(actual_sha, _HEX):
                raise ValueError("invalid artifact digest")
            lock = _safe_path(self.root, ".execution-provenance.lock")
            fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
            with os.fdopen(fd, "rb+") as f:
                s = os.fstat(f.fileno())
                if not stat.S_ISREG(s.st_mode) or s.st_nlink != 1:
                    raise ValueError("unsafe provenance lock")
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    marker = _document(self.root, MARKER)
                except FileNotFoundError:
                    if (self.root / MANIFEST).exists():
                        raise ValueError("detached provenance manifest")
                    marker = {"schema": ROOT_SCHEMA, "id": uuid.uuid4().hex, "job_id": self.job_id}
                    _atomic(self.root, MARKER, marker, create=True)
                if marker.get("schema") != ROOT_SCHEMA or not _matches(marker.get("id"), _ID) or marker.get("job_id") != self.job_id:
                    raise ValueError("provenance root identity mismatch")
                try:
                    _, doc = _load(self.root, self.job_id)
                except FileNotFoundError:
                    doc = {"schema": SCHEMA, "root_id": marker["id"], "producers": {}, "artifacts": {}, "retained": {}}
                refs = [_ref(v) for v in inputs]
                if len(refs) > 16:
                    raise ValueError("provenance dependency bound")
                for ref in refs:
                    if ref["state"] == "verified" and ref.get("root_id") == marker["id"]:
                        rid = ref.get("receipt_sha256")
                        prior = doc["retained"].get(rid)
                        if prior is None:
                            prior = next((x["record"] for x in doc["artifacts"].values()
                                          if x["sha256"] == rid and digest(x["record"]) == rid), None)
                        if prior is None or digest(prior) != rid or prior.get("producer_sha256") != ref.get("producer_sha256") or prior.get("artifact_sha256") != ref.get("artifact_sha256"):
                            ref.clear(); ref.update(state="unavailable")
                        else:
                            doc["retained"][rid] = prior
                doc["producers"][self.id] = self.producer
                body = {"root_id": marker["id"], "artifact_key": _key(rel), "kind": kind,
                        "operation": operation, "artifact_sha256": actual_sha, "recorded_ns": time.time_ns(),
                        "producer_sha256": self.id, "inputs": refs}
                doc["artifacts"][_key(rel)] = {"record": body, "sha256": digest(body)}
                _atomic(self.root, MANIFEST, doc)
            return True
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError, OverflowError):
            return False


FIXED_ARTIFACTS = {"recording": "recording.contract.json", "recording_manifest": "manifest.json",
    "native_observation": "native-dialogue.raw.json", "source_transcript": "transcript.txt",
    "source_quality": "source-quality.json", "canonical_source": "canonical-source.contract.json",
    "refined": "refined.contract.json", "mt_checkpoint": "translation.checkpoint.json",
    "review_checkpoint": "translation-review.checkpoint.json", "selected": "translated.contract.json",
    "presentation": "presentation.observations.json", "render_metadata": "subtitles.metadata.json",
    "raw_source": "raw_source_transcript.txt", "refined_source": "refined_source_transcript.txt",
    "final_english": "final_english_subtitles.txt"}


def inspect_output(root, *, expected_job=None):
    root = Path(root)
    items = {kind: resolve(root, root / name, kind, expected_job=expected_job)
             for kind, name in FIXED_ARTIFACTS.items()}
    try:
        metadata = json.loads(_read(root, FIXED_ARTIFACTS["render_metadata"], MAX_ARTIFACT), object_pairs_hook=_unique)
        from nvidia_transcribe.render_receipt import rendered_artifact_paths
        for kind, path in rendered_artifact_paths(root, metadata).items():
            if kind in ("srt", "ass"):
                items[kind] = resolve(root, path, kind, expected_job=expected_job)
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return {"schema": SCHEMA, "artifacts": items}


def launch_record(job_id, request, argv, *callables):
    producer = capture("studio_launch", *callables, job_id=job_id, request_sha256=digest(request))
    return {"id": uuid.uuid4().hex, "producer": producer, "producer_sha256": digest(producer),
            "command_sha256": digest(argv), "operation": argv[0], "pid": None}


def launch_environment(job_id, request, launch):
    return {"NEMOVOX_PROVENANCE_JOB_ID": job_id,
            "NEMOVOX_PROVENANCE_LAUNCH_ID": launch["id"],
            "NEMOVOX_PROVENANCE_STUDIO_PRODUCER_SHA256": launch["producer_sha256"],
            "NEMOVOX_PROVENANCE_JOB_REQUEST_SHA256": digest(request),
            "NEMOVOX_PROVENANCE_EXPECTED_COMMAND_SHA256": launch["command_sha256"]}


def _launches(record):
    result = {}
    for launch in record.get("execution_launches", []):
        try:
            identity = launch["id"]
            if not _matches(identity, _ID) or identity in result or launch["operation"] not in ("process-media", "generate-subtitles"):
                raise ValueError("invalid launch")
            parent = _safe_producer(launch["producer"], launch["producer_sha256"])
            if (parent["role"] != "studio_launch" or parent["job_id"] != record["id"]
                    or parent["job_request_sha256"] != digest(record["request"])
                    or not _matches(launch["command_sha256"], _HEX)):
                raise ValueError("launch binding mismatch")
            result[identity] = {"producer": parent, "command_sha256": launch["command_sha256"],
                                "operation": launch["operation"],
                                "pid": launch["pid"] if type(launch.get("pid")) is int else None}
        except (ValueError, TypeError, AttributeError, KeyError, RecursionError):
            return {}, "mismatch"
    return result, "verified" if result else "missing"


def _join(artifact, launches, record):
    p = artifact.get("producer")
    if artifact["state"] != "verified" or not p:
        return artifact
    if p["role"] in ("studio_snapshot", "export") and p["launch_id"] is None:
        return {**artifact, "studio_launch_binding": "not_applicable"}
    launch = launches.get(p["launch_id"])
    if launch is None:
        return {**artifact, "studio_launch_binding": "missing"}
    parent = launch["producer"]
    matches = (p["job_id"] == record["id"] and p["job_request_sha256"] == digest(record["request"])
               and p["studio_producer_sha256"] == parent["producer_sha256"]
               and launch["command_sha256"] == p["expected_command_sha256"] == p["command_sha256"]
               and launch["pid"] is not None and p["pid"] == launch["pid"])
    package_match = (p["package_sha256"] == parent["package_sha256"]
                     if p["package_sha256"] and parent["package_sha256"] else None)
    # Source bytes are an observation, never proof of a complete loaded tree.
    source_mismatch = (package_match is False or p["callable_state"] == "mismatch"
                       or p["entrypoint_state"] == "mismatch" or parent["callable_state"] == "mismatch"
                       or p["selected_source_moved"] is True or parent["selected_source_moved"] is True
                       or p["repository_moved"] is True or parent["repository_moved"] is True
                       or (p["current_commit"] and parent["current_commit"] and p["current_commit"] != parent["current_commit"]))
    source_state = "mismatch" if source_mismatch else "matched_observed_package" if package_match is True else "unavailable"
    return {**artifact, "studio_launch_binding": "verified" if matches else "mismatch",
            "studio_child_source": source_state}


def inspect_job(root, record=None):
    """Public-safe job projection. No raw argv, paths, checkpoints or config."""
    root = Path(root)
    if record is None:
        record = _document(root, "job.json")
    job_id = record.get("id")
    if not _matches(job_id, _ID) or not isinstance(record.get("request"), dict):
        raise ValueError("invalid job provenance identity")
    launches, launch_state = _launches(record)
    admission = {"state": "missing"}
    if "execution_admission" in record:
        try:
            item = record["execution_admission"]
            p = _safe_producer(item["producer"], item["sha256"])
            if p["role"] != "studio_admission" or p["job_id"] != job_id or p["job_request_sha256"] != digest(record["request"]):
                raise ValueError("admission mismatch")
            admission = {"state": "verified", "producer": p}
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
            admission = {"state": "mismatch"}
    items = {directory: {kind: _join(item, launches, record) for kind, item in inspect_output(root / directory, expected_job=job_id)["artifacts"].items()}
             for directory in ("asr", "output")}
    parent = {"state": "not_applicable"}
    binding = record.get("rerender")
    if isinstance(binding, dict):
        parent_id = binding.get("parent_job_id")
        expected = binding.get("contract_sha256")
        if _matches(parent_id, _ID) and _matches(expected, _HEX):
            parent = retained_job_artifact(root.parent, parent_id, "selected", expected)
            parent = {"parent_job_id": parent_id, **_ref(parent)}
        else:
            parent = {"state": "mismatch"}
    return {"schema": SCHEMA, "job_id": job_id, "admission": admission, "launch_state": launch_state,
            "launches": launches, "artifacts": items, "parent_selected": parent,
            "exports": inspect_exports(root, job_id)}

def process_start():
    """Cache the bounded package observation during Studio construction."""
    _process()


def effective_digest(config, resources=None):
    """Commit effective configuration, not raw credentials or host paths."""
    from dataclasses import asdict, is_dataclass

    def sanitize(value):
        if is_dataclass(value):
            value = asdict(value)
        if isinstance(value, dict):
            return {k: sanitize(v) for k, v in value.items()
                    if k not in {"api_key", "base_url", "sidecar_dir", "validation_overlay_path",
                                 "episode_stem", "checkpoint_path", "worker_python"}}
        if isinstance(value, (list, tuple)):
            return [sanitize(v) for v in value]
        if type(value) in (str, int, float, bool) or value is None:
            return value
        return None

    try:
        return digest({"config": sanitize(config), "resources": {
            role: item.fingerprint() for role, item in (resources or {}).items()
            if item is not None and callable(getattr(item, "fingerprint", None))}})
    except (ValueError, TypeError, OSError, AttributeError, OverflowError, RecursionError):
        return None


def input_reference(path, kind, *, expected_sha=None, expected_job=None):
    """Observe an admitted external input without creating or modifying evidence."""
    path = Path(path)
    return resolve(path.parent, path, kind, expected_job=expected_job, expected_sha=expected_sha)


def recording_input_references(out_dir, path, expected_sha):
    """Join actual consumed bytes to Studio's owned archival copy if applicable."""
    original = input_reference(path, "recording", expected_sha=expected_sha)
    ctx = _CONTEXT.get() or {}
    job_id = ctx.get("job_id")
    root = Path(out_dir)
    if not _matches(job_id, _ID) or root.name != "output" or root.parent.name != job_id:
        return [original]
    try:
        archive = _safe_path(root.parent, "asr/recording.contract.json")
        if Path(os.path.abspath(archive)) == Path(os.path.abspath(path)):
            return [input_reference(path, "recording", expected_sha=expected_sha, expected_job=job_id)]
        owned = input_reference(archive, "recording", expected_sha=expected_sha, expected_job=job_id)
        # Both are observations of the exact actual input; do not assume the
        # copied bytes still match the external source consumed by the CLI.
        return [original, owned]
    except (OSError, ValueError, TypeError):
        return [original, {"state": "unavailable", "expected_artifact_sha256": expected_sha}]


def retained_job_artifact(jobs_root, job_id, kind, expected_sha):
    if not _matches(job_id, _ID) or not _matches(expected_sha, _HEX) or kind not in FIXED_ARTIFACTS:
        return {"state": "unavailable"}
    try:
        directory = _safe_path(jobs_root, Path(job_id) / "output")
        return resolve(directory, directory / FIXED_ARTIFACTS[kind], kind,
                       expected_job=job_id, expected_sha=expected_sha)
    except (OSError, ValueError, TypeError):
        return {"state": "unavailable", "artifact_sha256": expected_sha}


@contextmanager
def observe_checkpoint(path, role, kind, *callables, resume=True, config_sha=None):
    """Attribute a changed checkpoint to the actual enclosing stage invocation.

    Existing checkpoint validators remain authoritative for whether individual
    retained records were admitted. An input reference denotes the observed
    preimage, not a claim that every old item was reused. Interrupted process
    death before this boundary leaves missing or mismatched attribution.
    """
    path = Path(path)
    scope = Scope(path.parent, role, *callables, effective_config_sha256=config_sha)
    prior = scope.retain(path, kind)
    try:
        yield
    finally:
        try:
            actual = _read(path.parent, path.name, MAX_ARTIFACT, hashed=True)
            if actual != prior.get("artifact_sha256"):
                scope.bind(path, kind, "checkpoint", actual_sha=actual,
                           inputs=[prior] if resume else [])
        except (OSError, ValueError, TypeError, AttributeError, RecursionError):
            pass


def recording_call(fn, *args, **kwargs):
    """Bind the ordinary MOSS adapter without changing its receipt code identity."""
    root = Path(kwargs["output_dir"])
    scope = Scope(root, "recording", fn, effective_config_sha256=effective_digest(
        {"source_language": kwargs.get("source_language"), "audio_stream": kwargs.get("audio_stream_index", 0),
         "supplementary": kwargs.get("supplementary", False),
         **({"hotwords": list(kwargs["hotwords"])} if kwargs.get("hotwords") else {})},
        {"asr": kwargs.get("resource"),
         **({"speech_activity": kwargs["activity_resource"]} if kwargs.get("activity_resource") else {})}))
    raw_path = root / "native-dialogue.raw.json"
    prior_raw = scope.retain(raw_path, "native_observation")
    try:
        result = fn(*args, **kwargs)
    except BaseException:
        # The native adapter intentionally retains rejected generations.
        try:
            actual = _read(root, raw_path.name, MAX_ARTIFACT, hashed=True)
            if actual != prior_raw.get("artifact_sha256"):
                if (root / "manifest.json").is_file():
                    # The recording completed; a later step of the same call failed.
                    _bind_recording(scope, "computed")
                else:
                    scope.bind(raw_path, "native_observation", "generated", actual_sha=actual)
        except (OSError, ValueError, TypeError):
            pass
        raise
    _bind_recording(scope, result.get("resume"))
    return result


def _bind_recording(scope, resume):
    root = scope.root
    raw_path = root / "native-dialogue.raw.json"
    if resume == "computed":
        scope.bind(raw_path, "native_observation", "generated")
        scope.bind(root / "recording.contract.json", "recording", "generated",
                   inputs=[scope.retain(raw_path, "native_observation")])
        scope.bind(root / "manifest.json", "recording_manifest", "generated",
                   inputs=[scope.retain(root / "recording.contract.json", "recording"),
                           scope.retain(raw_path, "native_observation")])
    if resume in ("computed", "reused"):
        # A transcript is a projection; never reattribute a reused recording.
        scope.bind(root / "transcript.txt", "source_transcript", "projection",
                   inputs=[scope.retain(root / "recording.contract.json", "recording")])


def recording_clips_call(fn, media, windows, **kwargs):
    """Bind each recognized clip as its own recording."""
    config = effective_digest(
        {"source_language": kwargs["language"], "audio_stream": kwargs["audio_stream_index"],
         "supplementary": True, "hotwords": list(kwargs["hotwords"])}, {"asr": kwargs["resource"]})
    scopes = {w["id"]: Scope(Path(kwargs["output_dir"]) / w["id"] / "recognition", "recording", fn,
                             effective_config_sha256=config) for w in windows}
    clips = fn(media, windows, **kwargs)
    for clip in clips:
        if clip["contract"] is not None:
            _bind_recording(scopes[clip["id"]], clip["resume"])
    return clips


_EXPORT_KINDS = {"source_transcript": "source_transcript", "recording_contract": "recording",
    "refined_contract": "refined", "translated_contract": "selected",
    "raw_source_transcript": "raw_source", "refined_source_transcript": "refined_source",
    "final_english": "final_english", "subtitle_metadata": "render_metadata",
    "presentation_observations": "presentation", "srt": "srt", "ass": "ass"}


def export_items(root, entries, job_id):
    """Join existing copy receipts to admitted job source bytes, not external destinations."""
    result = []
    if not isinstance(entries, list):
        return result
    for item in entries[:16]:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        if kind not in _EXPORT_KINDS and kind != "remote_media":
            continue
        state = item.get("status")
        row = {"type": kind, "status": state if state in ("saved", "already_saved", "failed") else "unavailable"}
        expected = item.get("sha256")
        if not _matches(expected, _HEX) or state not in ("saved", "already_saved"):
            row["source_attribution"] = {"state": "unavailable"}
        elif kind == "remote_media":
            # Existing export receipt already hashes the media; do not rehash it.
            row.update(exported_content_sha256=expected, source_attribution={"state": "unavailable"})
        else:
            row["exported_content_sha256"] = expected
            try:
                path = _safe_path(root, item["source"])
                if path.parent not in (Path(root) / "asr", Path(root) / "output"):
                    raise ValueError("unexpected export root")
                artifact_kind = _EXPORT_KINDS[kind]
                if kind == "source_transcript" and path.name == "raw_source_transcript.txt":
                    artifact_kind = "raw_source"
                if artifact_kind in FIXED_ARTIFACTS and path.name != FIXED_ARTIFACTS[artifact_kind]:
                    raise ValueError("unexpected export artifact")
                if artifact_kind in ("srt", "ass") and path.suffix != "." + artifact_kind:
                    raise ValueError("unexpected export format")
                row["source_attribution"] = _ref(input_reference(path, artifact_kind,
                    expected_sha=expected, expected_job=job_id))
            except (OSError, ValueError, KeyError, TypeError):
                row["source_attribution"] = {"state": "unavailable"}
        result.append(row)
    return result


def inspect_exports(root, job_id):
    root = Path(root)
    result = resolve(root, root / "exports.json", "exports", expected_job=job_id)
    if result["state"] == "verified":
        try:
            raw = _read(root, "exports.json", MAX_DOCUMENT)
            if _sha(raw) != result["artifact_sha256"]:
                return {"state": "mismatch"}
            report = json.loads(raw, object_pairs_hook=_unique)
            result["items"] = export_items(root, report.get("items"), job_id)
        except (OSError, ValueError, TypeError, AttributeError, RecursionError):
            return {"state": "unavailable"}
    return result

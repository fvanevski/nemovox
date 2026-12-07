"""Owned Basalt native Messages transport for canonical semantic review.

Adapted from the accepted #62 research transport. No research imports,
fallback endpoint, implicit inference retries, or wire-only completion.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
from typing import Any


# Bound request size before decoding; media decoding and vision memory
# admission remain the admitted engine's responsibility. Only inline still images are
# supported: no URLs, remote fetching, implicit file reads or video.
_MAX_IMAGE_BYTES = 8 * 1024 * 1024
# Generous but bounded production quality-call completion allowances.
QUALITY_COMPLETION_TOKENS = 8192
QUALITY_RETRY_TOKENS = 16384
QUALITY_TIMEOUT_S = 600.0
_RUNAWAY_WHITESPACE_CHARS = 1024


def runaway_whitespace(text: str) -> bool:
    """Recognize an exhausted completion that is only appending whitespace."""
    return len(text) - len(text.rstrip()) >= _RUNAWAY_WHITESPACE_CHARS

_MAX_IMAGES = 12
_MAX_TOTAL_IMAGE_BYTES = 24 * 1024 * 1024
_IMAGE_SIGNATURES = {"image/png": b"\x89PNG\r\n\x1a\n", "image/jpeg": b"\xff\xd8\xff"}


def image_content_block(data: bytes, *, media_type: str = "image/png") -> dict[str, Any]:
    """Encode explicit caller-supplied image bytes as native Messages content."""
    if not isinstance(data, bytes) or not 0 < len(data) <= _MAX_IMAGE_BYTES:
        raise ValueError("Invalid inline image byte length")
    if media_type not in _IMAGE_SIGNATURES or not data.startswith(_IMAGE_SIGNATURES[media_type]):
        raise ValueError("Unsupported or mismatched inline image format")
    return {"type": "image", "source": {"type": "base64", "media_type": media_type,
                                       "data": base64.b64encode(data).decode("ascii")}}


def _normalize_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not isinstance(messages, list) or not messages:
        raise ValueError("Messages must be a nonempty list")
    normalized = []
    images = []
    total = 0
    for message_index, message in enumerate(messages):
        if (not isinstance(message, dict)
                or message.get("role") not in ("system", "user", "assistant")
                or set(message) != {"role", "content"}):
            raise ValueError("Invalid Messages role/content pair")
        role, content = message["role"], message["content"]
        if isinstance(content, str):
            normalized.append(dict(message))
            continue
        if role != "user" or not isinstance(content, list) or not content:
            raise ValueError("Content blocks require a nonempty user message; system and assistant content must be text")
        parts = []
        for block_index, block in enumerate(content):
            if not isinstance(block, dict):
                raise ValueError("Invalid Messages content block")
            if (block.get("type") == "text" and set(block) == {"type", "text"}
                    and isinstance(block.get("text"), str)):
                parts.append(dict(block))
                continue
            if block.get("type") != "image" or set(block) != {"type", "source"}:
                raise ValueError("Only text and inline image content blocks are supported")
            source = block["source"]
            if (not isinstance(source, dict)
                    or set(source) != {"type", "media_type", "data"}
                    or source.get("type") != "base64"
                    or not isinstance(source.get("media_type"), str)
                    or source["media_type"] not in _IMAGE_SIGNATURES
                    or not isinstance(source.get("data"), str)):
                raise ValueError("Only inline base64 PNG or JPEG image sources are supported")
            encoded = source["data"]
            if not encoded or len(encoded) > 4 * ((_MAX_IMAGE_BYTES + 2) // 3):
                raise ValueError("Invalid inline image byte length")
            try:
                data = base64.b64decode(encoded, validate=True)
            except (ValueError, binascii.Error) as exc:
                raise ValueError("Invalid inline image base64") from exc
            canonical = image_content_block(data, media_type=source["media_type"])
            total += len(data)
            if len(images) >= _MAX_IMAGES or total > _MAX_TOTAL_IMAGE_BYTES:
                raise ValueError("Inline image request exceeds bounded media budget")
            images.append({"message_index": message_index, "block_index": block_index,
                           "media_type": source["media_type"], "size_bytes": len(data),
                           "sha256": hashlib.sha256(data).hexdigest()})
            parts.append(canonical)
        normalized.append({"role": role, "content": parts})
    return normalized, images



import os
from pathlib import Path
import re
import stat
import tempfile
import threading
import time
import uuid

import httpx

from nvidia_transcribe.resource_lifecycle import ResourceLifecycleError
from nvidia_transcribe.semantic_processing import unique_object

MAX_RESPONSE = 4 * 1024 * 1024
ENDPOINT = "http://127.0.0.1:18081/v1"


def require(ok, reason):
    if not ok:
        raise ResourceLifecycleError("basalt_native_contract", reason)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def private_write(path, data):
    if not isinstance(data, bytes):
        data = canonical(data) + b"\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)


def _sync_parent(path):
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class NativeAttemptJournal:
    """Durable per-job uncertainty boundary, not a second semantic cache.

    An exclusive intent exists before POST and survives worker/process death.
    Clear it only after positively correlated terminal metadata is durable.
    A restart, changed engine, or fresh-translation flag does not authorize
    silently replaying an unresolved attempt in the same output directory.
    Files contain only bounded identities/terminal metadata, never dialogue.
    """
    def __init__(self, checkpoint):
        checkpoint = Path(checkpoint)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        root = checkpoint.parent.resolve(strict=True)
        self.pending = root / ("." + checkpoint.name + ".basalt-inflight")
        self.terminal = root / ("." + checkpoint.name + ".basalt-terminal")

    def check_clear(self):
        try:
            self.pending.lstat()
        except FileNotFoundError:
            return
        raise ResourceLifecycleError("basalt_unresolved_attempt",
            "Unresolved native attempt retained; use a separately authorized new output directory")

    def begin(self, intent):
        body = canonical({"schema": "basalt-native-intent/v1", **intent}) + b"\n"
        try:
            fd = os.open(self.pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        except FileExistsError as exc:
            raise ResourceLifecycleError("basalt_unresolved_attempt") from exc
        with os.fdopen(fd, "wb") as handle:
            handle.write(body)
            handle.flush()
            os.fsync(handle.fileno())
            st = os.fstat(handle.fileno())
        _sync_parent(self.pending)
        return (st.st_dev, st.st_ino, body)

    def finish(self, token, receipt):
        dev, ino, body = token
        fd = os.open(self.pending, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as handle:
            st = os.fstat(handle.fileno())
            require((st.st_dev, st.st_ino) == (dev, ino)
                    and stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid()
                    and not st.st_mode & 0o077 and st.st_nlink == 1
                    and handle.read(len(body) + 1) == body, "native attempt intent drift")
        intent = json.loads(body)
        require(all(receipt[k] == intent[k] for k in ("request_sha256", "client_request_id", "native_session", "max_tokens"))
                and receipt["stop_reason"] in ("end_turn", "max_tokens")
                and isinstance(receipt["response_sha256"], str)
                and re.fullmatch(r"[0-9a-f]{64}", receipt["response_sha256"]) is not None,
                "native terminal receipt intent mismatch")
        # Preserve the last verified terminal outcome independently of transient
        # scratch. No raw response or text-bearing native log is copied here.
        terminal = {"schema": "basalt-native-terminal/v1",
                    "intent": intent, "receipt": {k: receipt[k] for k in
                    ("client_request_id", "request_sha256", "response_sha256",
                     "native_session", "stop_reason", "response_id", "max_tokens")}}
        try:
            old = self.terminal.lstat()
        except FileNotFoundError:
            pass
        else:
            require(stat.S_ISREG(old.st_mode) and old.st_uid == os.getuid()
                    and not old.st_mode & 0o077 and old.st_nlink == 1,
                    "unsafe prior terminal receipt")
        fd, name = tempfile.mkstemp(dir=self.terminal.parent, prefix=".basalt-terminal-")
        tmp = Path(name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(canonical(terminal) + b"\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.terminal)
            _sync_parent(self.terminal)
            st = self.pending.lstat()
            require((st.st_dev, st.st_ino) == (dev, ino), "native attempt intent replaced")
            self.pending.unlink()
            _sync_parent(self.pending)
        finally:
            tmp.unlink(missing_ok=True)


def read_response(client, method, path, *, limit=MAX_RESPONSE, **kwargs):
    """Never follow redirects or buffer an unbounded native reply."""
    data = bytearray()
    with client.stream(method, path, **kwargs) as res:
        status = res.status_code
        for chunk in res.iter_bytes():
            require(len(data) + len(chunk) <= limit, "native response size")
            data.extend(chunk)
    return status, bytes(data)


def engine_projection(doc, context_limit):
    engine = doc["engine"]
    require(engine["model"] == "chat" and engine["max_context"] == context_limit
            and engine["spec"] == 8 and engine["kv"] == "int8"
            and engine["quant"] == "NVFP4" and engine["conversation_cache_mib"] == 0
            and isinstance(engine["version"], str) and engine["version"],
            "engine telemetry identity")
    # Actual native version and commit claim, not source/binary provenance.
    return {key: engine.get(key) for key in ("model", "max_context", "version",
            "commit", "quant", "spec", "kv", "gpus", "conversation_cache_mib")}


def metrics_shape(doc, context_limit=262144):
    engine_projection(doc, context_limit)
    live = doc["live"]
    slots = live["slots"]
    totals = doc["totals"]
    require(live["state"] == "idle" and live["queued"] == 0 and slots["total"] == 1
            and slots["active"] == 0 and slots["queue_depth"] == 0 and live["queue"] == [],
            "endpoint not single-flight idle")
    require(all(type(totals[k]) is int and totals[k] >= 0 for k in
                ("requests", "prompt", "reused", "written", "since")),
            "native counters invalid")
    require(isinstance(doc["requests"], list), "native history missing")
    if totals["requests"]:
        require(doc["requests"] and doc["requests"][0]["id"] == f"r_{totals['requests']:04d}",
                "native latest counter identity")
    else:
        require(not doc["requests"], "zero count with history")
    return totals


def normalize(reply):
    require(isinstance(reply, dict) and reply.get("type") == "message"
            and reply.get("role") == "assistant" and reply.get("model") == "chat"
            and isinstance(reply.get("id"), str) and reply["id"], "Messages identity")
    parts = reply["content"]
    require(isinstance(parts, list) and all(isinstance(b, dict) and
            b.get("type") in ("text", "thinking") for b in parts), "unexpected Messages blocks")
    text = "".join(b["text"] for b in parts if b["type"] == "text")
    thought = "".join(b["thinking"] for b in parts if b["type"] == "thinking")
    usage = reply["usage"]
    uncached, cached, output = (usage["input_tokens"], usage["cache_read_input_tokens"],
                                usage["output_tokens"])
    require(all(type(v) is int and v >= 0 for v in (uncached, cached, output))
            and uncached + cached > 0, "native usage invalid")
    reasoning = (usage.get("output_tokens_details") or {}).get("thinking_tokens")
    require(reasoning is None or type(reasoning) is int and 0 <= reasoning <= output,
            "native thinking usage invalid")
    stop = reply["stop_reason"]
    require(stop in ("end_turn", "max_tokens"), "unexpected wire stop")
    return {"stop": stop, "prompt_tokens": uncached + cached,
            "cached_tokens": cached, "completion_tokens": output,
            "reported_thinking_tokens": reasoning}, text, thought


def correlate(before, after, wire, cap, start, end, context_limit=262144):
    """Bind one physical request to a new native terminal record and usage."""
    b = metrics_shape(before, context_limit)
    a = metrics_shape(after, context_limit)
    require(engine_projection(before, context_limit) == engine_projection(after, context_limit)
            and a["since"] == b["since"] and a["requests"] == b["requests"] + 1,
            "unexpected native request or engine delta")
    row = after["requests"][0]
    if b["requests"]:
        require(len(after["requests"]) >= 2 and after["requests"][1] == before["requests"][0],
                "native history discontinuity")
    require(row["path"] == "/v1/messages" and row["slot"] == 0 and
            type(row["time"]) in (int, float) and start-2 <= row["time"] <= end+2,
            "native request route/time")
    summary, text, thought = normalize(wire)
    for key, native, wire_count in (
        ("prompt", row["prompt_tokens"], summary["prompt_tokens"]),
        ("reused", row["reused"], summary["cached_tokens"]),
        ("written", row["output_tokens"], summary["completion_tokens"])):
        require(type(native) is int and native >= 0 and native == wire_count == a[key]-b[key],
                "native/HTTP token mismatch: " + key)
    require(summary["prompt_tokens"] + cap + 8 <= context_limit and
            summary["completion_tokens"] <= cap, "native capacity exceeded")
    require(row["finish"] == {"end_turn": "stop", "max_tokens": "length"}[summary["stop"]],
            "native terminal contradicts wire stop")
    return summary, text, thought, row


def log_projection(data, native, cap, budget):
    """Native log terminal must agree with the API and the metrics history."""
    text = data.decode("utf-8", errors="strict")
    terminal = re.findall(r"(?m)^\[server\] s\d+ done\s+pp=(\d+)/(\d+)c.*?\btg=(\d+).*?\bend=(\w+)(?:\s+(?:hit|pcie|ssd)=\d+(?:\.\d+)?%)*[ \t]*$", text)
    require(len(terminal) == 1 and terminal[0] == (str(native["prompt_tokens"]),
            str(native["reused"]), str(native["output_tokens"]), native["finish"]),
            "missing/ambiguous native terminal log")
    clamp = re.findall(r"\[server\] thinking budget (\d+) tokens, output cap (\d+) \(answer-room auto\)", text)
    reached = re.findall(r"\[server\] thinking budget reached \((\d+) tokens\), wrapping up", text)
    require(not clamp and len(reached) <= 1, "unexpected reasoning clamp or ambiguous budget event")
    if reached:
        require(0 < int(reached[0]) <= budget, "native reasoning budget overflow")
    return {"requested_thinking_budget": budget, "effective_thinking_cap": budget,
            "effective_cap_basis": "explicit_request_no_clamp_observed",
            "budget_reached_tokens": int(reached[0]) if reached else None,
            "native_thinking_tokens": None}


def answer_reserve(cap):
    return min(max(512, cap // 4), cap // 2)


def wire_body(messages, cap, budget, effort, format_, temperature):
    # Refuse unapproved automatic clamp before dispatch. Preserve stage
    # budget authority rather than silently changing the requested policy.
    if (type(cap) is not int or not 256 <= cap <= 262144
            or type(budget) is not int or budget < 0 or temperature != 0.0):
        raise ValueError("Explicit bounded greedy Messages controls required")
    if not ((budget == 0 and effort in (None, "none")) or
            (1024 <= budget <= cap - answer_reserve(cap) - 16
             and effort in ("low", "medium", "high", "xhigh"))):
        raise ValueError("Thinking envelope incompatible with Basalt automatic answer reservation")
    if (not isinstance(format_, dict) or set(format_) != {"type", "schema"}
            or format_["type"] != "json_schema" or not isinstance(format_["schema"], dict)):
        raise ValueError("Explicit native JSON Schema required")
    norm, images = _normalize_messages(messages)
    end = 0
    while end < len(norm) and norm[end]["role"] == "system":
        end += 1
    if end == len(norm) or any(m["role"] == "system" for m in norm[end:]):
        raise ValueError("System messages must precede user/assistant messages")
    body = {"model": "chat", "messages": norm[end:], "temperature": 0.0,
            "max_tokens": cap, "stream": False,
            "thinking": {"type": "disabled"} if not budget else
                        {"type": "enabled", "budget_tokens": budget},
            "output_config": {**({"effort": effort} if budget else {}),
                              "format": {"type": "json_schema", "schema": format_["schema"]}}}
    if end:
        body["system"] = "\n\n".join(m["content"] for m in norm[:end])
    return body, images


class BasaltMessagesTextClient:
    """One owned session, one request at a time, private failure evidence.

    The managed outer client owns lifetime/lease and closes this session before
    acoustic work. A native uncertainty is a hard blocker, never an implicit
    regeneration. A known length stop retains the existing one-retry policy.
    """
    def __init__(self, *, base_url, model, timeout_s=600., reasoning_effort=None,
                 owner_guard, context_limit, api_key=None, owned_local_model=True,
                 attempt_journal=None):
        if (base_url.rstrip("/") != ENDPOINT or model != "chat" or api_key
                or not owned_local_model or not callable(owner_guard)
                or type(context_limit) is not int or not 256 < context_limit <= 262144):
            raise ValueError("Basalt requires the dedicated owned Messages binding")
        self.timeout_s = timeout_s
        self.reasoning_effort = reasoning_effort
        self.owner_guard = owner_guard
        self.context_limit = context_limit
        self.root = Path(owner_guard.root)
        self._busy = threading.Lock()
        self._last = None
        self._serial = 0
        self._poisoned = False
        self.attempt_journal = attempt_journal

    def _metrics(self, http):
        self.owner_guard()
        status, raw = read_response(http, "GET", "/metrics", timeout=10.)
        require(status == 200, "native metrics unavailable")
        doc = json.loads(raw, object_pairs_hook=unique_object)
        metrics_shape(doc, self.context_limit)
        require(engine_projection(doc, self.context_limit) == self.owner_guard.engine,
                "native loaded identity drift")
        self.owner_guard()
        return doc

    def _attempt(self, http, body):
        before = self._metrics(http)
        if self._last is None:
            require(metrics_shape(before, self.context_limit)["requests"] == 0,
                    "nonfresh session history")
        else:
            require(metrics_shape(before, self.context_limit) ==
                    metrics_shape(self._last, self.context_limit)
                    and before["requests"] == self._last["requests"],
                    "unexpected inter-request activity")
        self._serial += 1
        root = self.root / f"request-{self._serial:06d}"
        root.mkdir(mode=0o700)
        log = self.root / "worker-private.log"
        st = log.lstat()
        require(stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid()
                and not st.st_mode & 0o077 and st.st_nlink == 1,
                "unsafe native log")
        cap, budget = body["max_tokens"], body["thinking"].get("budget_tokens", 0)
        raw = canonical(body)
        request_id = "nemovox-" + uuid.uuid4().hex
        started, mono = time.time(), time.monotonic()
        private_write(root / "attempt.json", {"client_request_id": request_id,
                      "request_sha256": sha(raw), "cap": cap, "thinking": budget,
                      "started_epoch": started})
        # No automatic transport retry. Retain only private failed raw
        # evidence; successful canonical checkpoints own logical requests.
        reply = None
        token = None
        if self.attempt_journal is not None:
            token = self.attempt_journal.begin({
                "client_request_id": request_id, "request_sha256": sha(raw),
                "native_session": self.owner_guard.session_id,
                "max_tokens": cap, "started_epoch": started,
                "diagnostic_directory": str(root),
            })
        try:
            status, reply = read_response(http, "POST", "/v1/messages", content=raw,
                headers={"Content-Type": "application/json", "x-client-request-id": request_id},
                timeout=self.timeout_s)
            self.owner_guard()
            require(status == 200, "native HTTP request failed")
            wire = json.loads(reply, object_pairs_hook=unique_object)
            after = self._metrics(http)
            summary, text, thought, native = correlate(before, after, wire, cap,
                                                       started, time.time(), self.context_limit)
            later = log.lstat()
            require((st.st_dev, st.st_ino) == (later.st_dev, later.st_ino)
                    and later.st_nlink == 1 and later.st_uid == os.getuid()
                    and not later.st_mode & 0o077
                    and st.st_size <= later.st_size <= st.st_size + MAX_RESPONSE,
                    "native log identity/size")
            fd = os.open(log, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as f:
                current = os.fstat(f.fileno())
                require((current.st_dev, current.st_ino) == (st.st_dev, st.st_ino)
                        and current.st_size == later.st_size, "native log changed")
                f.seek(st.st_size)
                segment = f.read(later.st_size - st.st_size)
            controls = log_projection(segment, native, cap, budget)
            if not budget:
                require(not thought and summary["reported_thinking_tokens"] in (0, None),
                        "disabled thinking emitted reasoning")
            if summary["reported_thinking_tokens"] is not None:
                controls["native_thinking_tokens"] = summary["reported_thinking_tokens"]
            result = {"max_tokens": cap, "stop_reason": summary["stop"],
                      "response_id": wire["id"], "usage": wire["usage"],
                      "native_history": native, "response_sha256": sha(reply),
                      "request_sha256": sha(raw), "controls": controls,
                      "client_request_id": request_id, "native_session": self.owner_guard.session_id,
                      "thinking_budget_sent": budget,
                      "reasoning_effort_sent": body["output_config"].get("effort", "none"),
                      "response_format_sent": True, "wall_s": time.monotonic() - mono}
            private_write(root / "receipt.json", result)
            if token is not None:
                self.attempt_journal.finish(token, result)
            self._last = after
            return summary, text, thought, result
        except BaseException as exc:
            # Evidence retention is owner-private; do not copy raw content
            # into user-visible exceptions or the shared service logs.
            private_write(root / "failed-request.json", raw)
            if reply is not None:
                private_write(root / "failed-response.json", reply)
            private_write(root / "failure.json", {"error_type": type(exc).__name__,
                           "outcome": "UNVERIFIED_NO_REPLAY"})
            raise

    def complete(self, *, messages, max_tokens=2048, temperature=0.,
                 response_format=None, reasoning_effort=None, thinking_budget=None,
                 strict_reasoning_effort=False, retry_max_tokens=None,
                 stop_on_whitespace_loop=False):
        require(self._busy.acquire(blocking=False), "concurrent native review request")
        try:
            require(not self._poisoned, "previous native attempt unverified")
            if self.attempt_journal is not None:
                self.attempt_journal.check_clear()
            effort = self.reasoning_effort if reasoning_effort is None else reasoning_effort
            if retry_max_tokens is not None and (type(retry_max_tokens) is not int
                    or not max_tokens < retry_max_tokens <= 32768):
                raise ValueError("Invalid bounded completion retry limit")
            limits = [max_tokens] if retry_max_tokens is None else [max_tokens, retry_max_tokens]
            bodies = [wire_body(messages, cap, thinking_budget, effort, response_format,
                                temperature) for cap in limits]
            attempts = []
            with httpx.Client(base_url=ENDPOINT.removesuffix("/v1"), timeout=self.timeout_s,
                              trust_env=False, follow_redirects=False) as http:
                for body, images in bodies:
                    cap = body["max_tokens"]
                    proxy = None if images else len(canonical(body)) + 8192
                    if cap + 8 >= self.context_limit or (proxy is not None and proxy + cap > self.context_limit):
                        if attempts:
                            attempts[-1]["retry_suppressed_reason"] = "context_capacity"
                            break
                        raise ValueError("Declared context capacity admission failed")
                    try:
                        summary, text, thought, receipt = self._attempt(http, body)
                    except BaseException as exc:
                        self._poisoned = True
                        self.owner_guard.mark_failed()
                        if isinstance(exc, (KeyboardInterrupt, SystemExit, ResourceLifecycleError)):
                            raise
                        raise ResourceLifecycleError("basalt_native_attempt_unverified",
                                                     type(exc).__name__) from exc
                    receipt.update(declared_context_limit=self.context_limit, text_wire_proxy=proxy)
                    attempts.append(receipt)
                    if summary["stop"] != "max_tokens":
                        break
                    if stop_on_whitespace_loop and runaway_whitespace(text):
                        receipt["retry_suppressed_reason"] = "runaway_output_whitespace"
                        break
            return {"model": "chat", "choices": [{"finish_reason":
                        "stop" if summary["stop"] == "end_turn" else "length",
                        "message": {"role": "assistant", "content": text,
                                    "reasoning_content": thought}}],
                    "usage": {"prompt_tokens": summary["prompt_tokens"],
                              "prompt_tokens_details": {"cached_tokens": summary["cached_tokens"]},
                              "completion_tokens": summary["completion_tokens"],
                              "completion_tokens_details": {
                                  "reasoning_tokens": summary["reported_thinking_tokens"]}},
                    "_client_request_diagnostics": {"protocol": "basalt_anthropic_messages",
                        "native_stop_reason": summary["stop"], "completion_attempts": attempts,
                        "input_image_count": len(images), "input_images": images,
                        "reasoning_effort_requested": effort,
                        "reasoning_effort_sent": effort if thinking_budget else "none",
                        "reasoning_effort_fallback": False, "thinking_budget_sent": thinking_budget,
                        "thinking_mode": body["thinking"]["type"], "response_format_sent": True,
                        "json_validation_required": True,
                        "strict_reasoning_effort": strict_reasoning_effort}}
        finally:
            self._busy.release()

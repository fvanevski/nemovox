"""Current owned NInfer native Messages client.

One fresh owned session, no endpoint fallback or unverified replay. Exact
HTTP bytes and current native log evidence are correlated before admission.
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
# Generous but bounded production quality-call allowances. One review call owns
# many decisions, so thinking is sized for the batch and the answer keeps its own
# 8,192 tokens. "high" is Qwen4's native default effort (#189).
QUALITY_EFFORT = "high"
QUALITY_THINKING_TOKENS = 16384
QUALITY_COMPLETION_TOKENS = QUALITY_THINKING_TOKENS + 8192
QUALITY_RETRY_TOKENS = 32768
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
import re
from pathlib import Path
import threading
import time
import uuid

import httpx

from nvidia_transcribe.resource_lifecycle import ResourceLifecycleError
from nvidia_transcribe.ninfer_native_contract import (correlate_native, sha, canonical,
                                                     require, NInferAttemptJournal)
from nvidia_transcribe.ninfer_request_log import NativeLogCursor, parse

from nvidia_transcribe.selected_models import QWEN4_ENDPOINT as ENDPOINT
MAX_RESPONSE = 4 * 1024 * 1024


def private_write(path,data):
    if not isinstance(data,bytes):
        data=canonical(data)+b"\n"
    fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,"wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def read_response(client,method,path,*,limit=MAX_RESPONSE,**kwargs):
    data=bytearray()
    with client.stream(method,path,**kwargs) as response:
        status=response.status_code
        for chunk in response.iter_bytes():
            require(len(data)+len(chunk)<=limit,"ninfer_native_response_size")
            data.extend(chunk)
    return status,bytes(data)


def answer_reserve(cap):
    # Application policy: retain the existing conservative stage envelope.
    # This is not a claim that NInfer has Basalt's server-side automatic clamp.
    return min(max(512,cap//4),cap//2)+16


_STATIC_PREFIX_KEYS = frozenset({
    "recording_context",
    "source_language",
    "glossary_characters",
    "glossary_terms",
    "series_notes",
})
_MIN_CACHE_PREFIX_CHARS = 1024


def _split_cacheable_user_prefix(text: str) -> list[dict[str, Any]] | None:
    """Split a review user JSON payload at the end of its leading episode-static keys
    so NInfer can save an explicit ephemeral prefix-cache checkpoint there."""
    if not text.startswith('{"recording_context":'):
        return None
    decoder = json.JSONDecoder()
    pos = 1
    n = len(text)
    split_at = 0
    try:
        while pos < n:
            while pos < n and text[pos] in " \t\r\n":
                pos += 1
            if pos >= n or text[pos] != '"':
                break
            key, end_key = decoder.raw_decode(text, pos)
            if key not in _STATIC_PREFIX_KEYS:
                break
            pos = end_key
            while pos < n and text[pos] in " \t\r\n":
                pos += 1
            if pos >= n or text[pos] != ":":
                return None
            pos += 1
            while pos < n and text[pos] in " \t\r\n":
                pos += 1
            _, end_val = decoder.raw_decode(text, pos)
            split_at = end_val
            pos = end_val
            while pos < n and text[pos] in " \t\r\n":
                pos += 1
            if pos < n and text[pos] == ",":
                pos += 1
                continue
            break
    except ValueError:
        return None
    if split_at < _MIN_CACHE_PREFIX_CHARS or split_at >= n - 1:
        return None
    return [
        {"type": "text", "text": text[:split_at], "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": text[split_at:]},
    ]


def wire_body(messages,cap,budget,effort,format_,temperature):
    if (type(cap) is not int or not 256<=cap<=262144
            or type(budget) is not int or type(temperature) not in (int,float) or temperature!=0.):
        raise ValueError("Explicit bounded greedy Messages controls required")
    if not ((budget==0 and effort in (None,"none")) or
            (1024<=budget<=cap-answer_reserve(cap) and effort in ("low","medium","high","xhigh"))):
        raise ValueError("Thinking envelope exceeds application answer reserve")
    if (not isinstance(format_,dict) or set(format_)!={"type","schema"}
            or format_["type"]!="json_schema" or not isinstance(format_["schema"],dict)):
        raise ValueError("Explicit native JSON Schema required")
    norm,images=_normalize_messages(messages)
    end=0
    while end<len(norm) and norm[end]["role"]=="system":
        end+=1
    if end==len(norm) or any(m["role"]=="system" for m in norm[end:]):
        raise ValueError("System messages must precede user/assistant messages")
    # Match the observed current NInfer Messages wire projection. Preserve
    # schema property order rather than using sorted canonical digest JSON.
    wire_messages = []
    for m in norm[end:]:
        if m["role"] == "user" and isinstance(m["content"], str):
            blocks = _split_cacheable_user_prefix(m["content"])
            if blocks is not None:
                wire_messages.append({"role": "user", "content": blocks})
                continue
        wire_messages.append(m)
    body={"model":"chat","max_tokens":cap,"temperature":0.0,"messages":wire_messages}
    if end:
        body["system"]="\n\n".join(m["content"] for m in norm[:end])
    body["thinking"]={"type":"disabled"} if not budget else {"type":"enabled","budget_tokens":budget}
    body["output_config"]={**({"effort":effort} if budget else {}),
                           "format":{"type":"json_schema","schema":format_["schema"]}}
    return body,images


def wire_bytes(body):
    return json.dumps(body,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()


def normalize(answer):
    require(isinstance(answer,dict) and answer.get("role")=="assistant","ninfer_native_assistant_identity")
    blocks=answer["content"]
    require(isinstance(blocks,list),"ninfer_native_content")
    text=[];thought=[]
    for b in blocks:
        require(isinstance(b,dict),"ninfer_native_content")
        if b.get("type")=="text" and isinstance(b.get("text"),str):
            text.append(b["text"])
        elif b.get("type")=="thinking" and isinstance(b.get("thinking"),str):
            thought.append(b["thinking"])
        else:
            require(False,"ninfer_native_content")
    return "".join(text),"".join(thought)


class RequestNotSent(ResourceLifecycleError):
    """Refused before dispatch, with nothing journaled: there is no attempt to remember."""


class VerifiedNativeError(ResourceLifecycleError):
    """A positively settled execution failure; never an assistant response."""

    def __init__(self, receipt):
        self.receipt = receipt
        self.recovery_eligible = False
        super().__init__("ninfer_native_verified_error", receipt["error_code"])


class NInferMessagesTextClient:
    runtime="ninfer"

    def __init__(self,*,base_url,model,timeout_s=600.,reasoning_effort=None,
                 owner_guard,context_limit,api_key=None,owned_local_model=True,attempt_journal=None,
                 recovery_receipt=None):
        if (base_url.rstrip("/")!=ENDPOINT or model!="chat" or api_key or not owned_local_model
                or not callable(owner_guard) or type(context_limit) is not int
                or not 256<context_limit<=262144):
            raise ValueError("NInfer requires the dedicated owned Messages binding")
        if not isinstance(attempt_journal,NInferAttemptJournal):
            raise ValueError("Owned NInfer requires a durable job attempt journal")
        session_key=getattr(owner_guard,"_api_key",None)
        if (getattr(owner_guard,"endpoint",None)!=ENDPOINT or not isinstance(session_key,str)
                or not re.fullmatch(r"[0-9a-f]{64}",session_key)):
            raise ValueError("NInfer requires an authenticated owned session")
        self._api_key=session_key
        self.owner_guard=owner_guard
        self.root=Path(owner_guard.root)
        self.timeout_s=timeout_s
        self.reasoning_effort=reasoning_effort
        self.context_limit=context_limit
        self.attempt_journal=attempt_journal
        self._recovery_receipt=recovery_receipt
        self._busy=threading.Lock()
        self._poisoned=False
        self._serial=0
        self.cursor=None

    def _attempt(self,http,body):
        if self.cursor is None:
            self.cursor=NativeLogCursor(self.root/"requests-private.jsonl",self.owner_guard)
        self.cursor.assert_idle()
        self._serial+=1
        dest=self.root/f"request-{self._serial:06d}"
        dest.mkdir(mode=0o700)
        raw=wire_bytes(body)
        cap=body["max_tokens"]
        if self._recovery_receipt is not None:
            prior=self._recovery_receipt
            require(sha(raw)==prior["request_sha256"] and cap==prior["max_tokens"]
                    and self.owner_guard.runtime_identity==prior["runtime_identity"]
                    and self.owner_guard.session_id!=prior["session_id"],
                    "ninfer_error_recovery_identity")
            self._recovery_receipt=None
        budget=body["thinking"].get("budget_tokens",0)
        effort=body["output_config"].get("effort","none")
        local_id="nemovox-"+uuid.uuid4().hex
        intent={"session_id":self.owner_guard.session_id,"client_request_id":local_id,
                "request_sha256":sha(raw),"cap":cap}
        self.owner_guard()
        token=self.attempt_journal.begin(**intent)
        reply=None
        started=time.monotonic()
        try:
            status,reply=read_response(http,"POST","/v1/messages",content=raw,
                           headers={"Content-Type":"application/json","Authorization":"Bearer "+self._api_key},timeout=self.timeout_s)
            wall=time.monotonic()-started
            self.owner_guard()
            if status == 500:
                projected, log_receipt = self.cursor.error_terminal(parse(reply), body)
                error_receipt = {**projected, **log_receipt, **{
                    "session_id": intent["session_id"], "client_request_id": local_id,
                    "request_sha256": sha(raw), "response_sha256": sha(reply),
                    "runtime_identity": self.owner_guard.runtime_identity, "wall_s": wall}}
                private_write(dest/"failed-request.json", raw)
                private_write(dest/"failed-response.json", reply)
                private_write(dest/"error-terminal.json", error_receipt)
                # The candidate receipt alone does not settle the intent.
                self.owner_guard()
                self.attempt_journal.finish_error(token, error_receipt)
                raise VerifiedNativeError(error_receipt)
            require(status==200,"ninfer_native_http_failure")
            answer=parse(reply)
            text,thought=normalize(answer)
            projected,log_receipt=self.cursor.terminal(answer["id"])
            receipt=correlate_native(answer=answer,log=projected,cap=cap,budget=budget,
                                     effort=effort,context_limit=self.context_limit)
            if not budget:
                require(not thought,"ninfer_disabled_thinking_content")
            self.owner_guard()
            receipt.update(log_receipt,session_id=intent["session_id"],client_request_id=local_id,
                           request_sha256=sha(raw),response_sha256=sha(reply),usage=answer["usage"],
                           response_format_sent=True,wall_s=wall)
            private_write(dest/"receipt.json",receipt)
            self.attempt_journal.finish(token,receipt)
            return text,thought,receipt
        except VerifiedNativeError:
            raise
        except BaseException as exc:
            # An error during settlement may follow partial diagnostic writes.
            # Keep the original evidence and never retry an ambiguous outcome.
            if not (dest/"failed-request.json").exists():
                private_write(dest/"failed-request.json",raw)
            if reply is not None and not (dest/"failed-response.json").exists():
                private_write(dest/"failed-response.json",reply)
            private_write(dest/"failure.json",{"error_type":type(exc).__name__,
                          "outcome":"UNVERIFIED_NO_REPLAY"})
            raise

    def complete(self,*,messages,max_tokens=2048,temperature=0.,response_format=None,
                 reasoning_effort=None,thinking_budget=None,strict_reasoning_effort=False,
                 retry_max_tokens=None,stop_on_whitespace_loop=False):
        if not self._busy.acquire(blocking=False):
            raise ResourceLifecycleError("ninfer_concurrent_native_request")
        try:
            if self._poisoned:
                raise ResourceLifecycleError(self.runtime+"_native_attempt_unverified")
            try:
                self.attempt_journal.check_clear()
            except (OSError,ValueError) as exc:
                raise ResourceLifecycleError("ninfer_unresolved_attempt") from exc
            effort=self.reasoning_effort if reasoning_effort is None else reasoning_effort
            if retry_max_tokens is not None and (type(retry_max_tokens) is not int
                    or not max_tokens<retry_max_tokens<=32768):
                raise ValueError("Invalid bounded completion retry limit")
            limits=[max_tokens] if retry_max_tokens is None else [max_tokens,retry_max_tokens]
            bodies=[wire_body(messages,cap,thinking_budget,effort,response_format,temperature) for cap in limits]
            attempts=[]
            with httpx.Client(base_url=ENDPOINT.removesuffix("/v1"),timeout=self.timeout_s,
                              trust_env=False,follow_redirects=False) as http:
                for body,images in bodies:
                    cap=body["max_tokens"]
                    proxy=None if images else len(wire_bytes(body))+8192
                    if cap+8>=self.context_limit or (proxy is not None and proxy+cap>self.context_limit):
                        if attempts:
                            attempts[-1]["retry_suppressed_reason"]="context_capacity"
                            break
                        raise ValueError("Declared context capacity admission failed")
                    try:
                        text,thought,receipt=self._attempt(http,body)
                    except VerifiedNativeError as exc:
                        self._poisoned = True
                        self.owner_guard.mark_failed()
                        # Never repeat a logical call that already consumed a
                        # correlated completion (including a length retry).
                        exc.recovery_eligible = not attempts and exc.receipt["error_code"] == "grammar_rejected"
                        raise
                    except BaseException as exc:
                        self._poisoned=True
                        self.owner_guard.mark_failed()
                        if isinstance(exc,(KeyboardInterrupt,SystemExit,ResourceLifecycleError)):
                            raise
                        raise ResourceLifecycleError(self.runtime+"_native_attempt_unverified",type(exc).__name__) from exc
                    receipt.update(declared_context_limit=self.context_limit,text_wire_proxy=proxy)
                    attempts.append(receipt)
                    if receipt["stop_reason"]!="max_tokens":
                        break
                    if stop_on_whitespace_loop and runaway_whitespace(text):
                        receipt["retry_suppressed_reason"]="runaway_output_whitespace"
                        break
            stop=receipt["stop_reason"]
            return {"model":"chat","choices":[{"finish_reason":"stop" if stop in ("end_turn","stop_sequence") else "length",
                       "message":{"role":"assistant","content":text,"reasoning_content":thought}}],
                    "usage":{"prompt_tokens":receipt["prompt_tokens"],
                             "prompt_tokens_details":{"cached_tokens":receipt["cached_prompt_tokens"]},
                             "completion_tokens":receipt["output_tokens"],
                             "completion_tokens_details":{"reasoning_tokens":receipt["reported_thinking_tokens"]}},
                    "_client_request_diagnostics":{"protocol":self.runtime+"_anthropic_messages",
                        "native_stop_reason":stop,"completion_attempts":attempts,
                        "input_image_count":len(images),"input_images":images,
                        "reasoning_effort_requested":effort,
                        "reasoning_effort_sent":effort if thinking_budget else "none",
                        "reasoning_effort_fallback":False,"thinking_budget_sent":thinking_budget,
                        "thinking_mode":"enabled" if thinking_budget else "disabled",
                        "response_format_sent":True,"json_validation_required":True,
                        "strict_reasoning_effort":strict_reasoning_effort}}
        finally:
            self._busy.release()

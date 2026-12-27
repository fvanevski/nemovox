"""Current NInfer native receipt and durable uncertainty boundary.

This is the successor's transport-independent contract, staged before routing
the production client to NInfer. Positive bounded thinking receipts are based
on the observed current request_done projection. Actual raw-log extraction,
vision/disabled-thinking admission and lifecycle integration must be qualified
before this becomes the selected production transport.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile


SCHEMA = "ninfer-native-terminal/v1"
INTENT_SCHEMA = "ninfer-native-intent/v1"
ERROR_SCHEMA = "ninfer-native-error-terminal/v1"
RECOVERY_SCHEMA = "ninfer-native-error-recovery/v1"
GRAMMAR_ERROR = "selected token violates the request grammar"
ERROR_CODES = ("grammar_rejected", "native_api_error")
EFFORTS = ("low", "medium", "high", "xhigh")
STOPS = ("end_turn", "max_tokens", "stop_sequence", "model_context_window_exceeded")
HEX = re.compile(r"[0-9a-f]{64}")
IDENTITY = re.compile(r"[A-Za-z0-9_-]{1,128}")


def require(condition, code):
    if not condition:
        raise ValueError(code)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",",":"),
                      allow_nan=False).encode("utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def identity(value):
    return isinstance(value,str) and IDENTITY.fullmatch(value) is not None


def hash_identity(value):
    return isinstance(value,str) and HEX.fullmatch(value) is not None


def integer(value):
    return type(value) is int and value>=0


def correlate_native(*, answer, log, cap, budget, effort, context_limit):
    """Correlate actual native response with one already-authenticated log row.

    The caller owns exact HTTP byte capture, owned-unit/log-file identity,
    freshness, uniqueness, and the extraction of this fixed allowlisted
    request_done projection. This function does not claim those proofs.
    Preserve native counter definitions. Never treat grammar completion as
    application validity or a positive budget request as proof of consumption.
    """
    require(type(cap) is int and 256<=cap<=262144 and type(budget) is int
            and ((budget==0 and effort in (None,"none")) or (1024<=budget<=cap-256 and effort in EFFORTS))
            and type(context_limit) is int and cap<context_limit,
            "ninfer_invalid_requested_envelope")
    require(isinstance(answer,dict) and answer.get("type")=="message"
            and answer.get("model")=="chat" and identity(answer.get("id"))
            and answer.get("stop_reason") in STOPS,
            "ninfer_native_response_identity")
    require(isinstance(log,dict) and log.get("response_id")==answer["id"]
            and identity(log.get("http_request_id")),
            "ninfer_native_log_response_identity")
    require(log.get("requested_output_tokens")==cap
            and type(log.get("requested_output_tokens")) is int
            and log.get("requested_output_tokens_source")=="client"
            and log.get("enable_thinking") is bool(budget),
            "ninfer_native_effective_controls")
    if budget:
        require(all(type(log.get(k)) is int and log[k]==budget for k in
                    ("thinking_budget_request","thinking_budget_result"))
                and log.get("requested_reasoning_effort")==effort,
                "ninfer_native_effective_controls")
    else:
        require(all(log.get(k) is None or type(log[k]) is int and log[k]==0 for k in
                    ("thinking_budget_request","thinking_budget_result"))
                and log.get("requested_reasoning_effort") in (None,"none"),
                "ninfer_native_disabled_thinking")
    sampling=log.get("sampling")
    require(isinstance(sampling,dict) and type(sampling.get("temperature")) in (int,float)
            and sampling["temperature"]==0.0,"ninfer_native_sampling")
    usage=answer.get("usage")
    require(isinstance(usage,dict),"ninfer_native_usage")
    uncached=usage.get("input_tokens")
    cached=usage.get("cache_read_input_tokens")
    output=usage.get("output_tokens")
    details=usage.get("output_tokens_details")
    require(details is None or isinstance(details,dict),"ninfer_native_usage")
    reported=(details or {}).get("thinking_tokens")
    require(all(integer(v) for v in (uncached,cached,output)) and output<=cap
            and uncached+cached>0 and
            (integer(reported) or (not budget and reported is None)),
            "ninfer_native_usage")
    total=uncached+cached
    require(log.get("prompt_tokens")==total and type(log.get("prompt_tokens")) is int
            and log.get("prefix_cache_hit_tokens")==cached and type(log.get("prefix_cache_hit_tokens")) is int
            and log.get("completion_tokens")==output and type(log.get("completion_tokens")) is int,
            "ninfer_native_usage_correlation")
    require(answer["stop_reason"]=="model_context_window_exceeded" or total+cap<=context_limit,
            "ninfer_native_capacity")
    model=log.get("model_thinking_tokens")
    control=log.get("thinking_control_tokens")
    require(integer(model) and integer(control) and model<=budget
            and model+control<=output
            and (reported is None or model+control==reported)
            and type(log.get("thinking_control_applied")) is bool,
            "ninfer_native_thinking_correlation")
    if not budget:
        require(model==control==0 and reported in (None,0)
                and log["thinking_control_applied"] is False,
                "ninfer_native_disabled_thinking")
    computed=log.get("computed_prefill_tokens")
    require(integer(computed),"ninfer_native_prefill_accounting")
    finish=log.get("finish_reason")
    allowed={"end_turn":("stop_token","stop_string"),
             "stop_sequence":("stop_string",),"max_tokens":("output_limit",),
             "model_context_window_exceeded":("context_capacity",)}
    require(finish in allowed[answer["stop_reason"]],"ninfer_native_log_terminal")
    constraint=log.get("constraint")
    require(isinstance(constraint,dict) and type(constraint.get("complete")) is bool
            and type(constraint.get("terminated")) is bool,
            "ninfer_native_constraint_observation")
    # All output values come from known fields or bounded identities. No
    # generated text, prompts, raw logs, or fabricated Basalt history.
    return {
        "response_id":answer["id"],"http_request_id":log["http_request_id"],
        "stop_reason":answer["stop_reason"],"native_finish_reason":finish,
        "max_tokens":cap,"thinking_budget_sent":budget,"reasoning_effort_sent":effort if budget else "none",
        "prompt_tokens":total,"uncached_prompt_tokens":uncached,"cached_prompt_tokens":cached,
        "output_tokens":output,"computed_prefill_tokens":computed,
        "model_thinking_tokens":model,"thinking_control_tokens":control,
        "reported_thinking_tokens":reported,
        "thinking_control_applied":log["thinking_control_applied"],
        "constraint_complete":constraint["complete"],"constraint_terminated":constraint["terminated"],
        "application_validity_assessed":False,
    }


def correlate_positive(*, answer, log, cap, budget, effort, context_limit):
    require(type(budget) is int and budget>=1024,"ninfer_invalid_requested_envelope")
    return correlate_native(answer=answer,log=log,cap=cap,budget=budget,
                            effort=effort,context_limit=context_limit)


def sync_parent(path):
    fd=os.open(Path(path).parent,os.O_DIRECTORY|os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def private_stat(st):
    return (stat.S_ISREG(st.st_mode) and st.st_uid==os.getuid()
            and not st.st_mode&0o077 and st.st_nlink==1)


class NInferAttemptJournal:
    """One durable intent per job; no replay after ambiguous request.

    Every owned reasoning runtime writes this same journal, so an unresolved
    request on one of them blocks the job whichever one is selected next.

    Keep old Basalt uncertainty blocking even after an incompatible review
    checkpoint is invalidated. No compatibility execution path or cleanup.
    The caller must bind the actual owned session and exact request bytes,
    correlate the actual native terminal, and call finish only on that proof.
    """
    def __init__(self, checkpoint):
        checkpoint=Path(checkpoint)
        checkpoint.parent.mkdir(parents=True,exist_ok=True)
        root=checkpoint.parent.resolve(strict=True)
        self.pending=root/("."+checkpoint.name+".ninfer-inflight")
        self.terminal=root/("."+checkpoint.name+".ninfer-terminal")
        self.retired_pending=root/("."+checkpoint.name+".basalt-inflight")
        self.error_prefix="."+checkpoint.name+".ninfer-error-"
        self.recovery=root/("."+checkpoint.name+".ninfer-recovery")

    def check_clear(self):
        for path in (self.retired_pending,self.pending):
            try:
                path.lstat()
            except FileNotFoundError:
                continue
            raise ValueError("unresolved_native_attempt")

    def begin(self, *, session_id, client_request_id, request_sha256, cap):
        require(identity(session_id) and identity(client_request_id) and hash_identity(request_sha256)
                and type(cap) is int and 256<=cap<=262144,"native_intent_identity")
        self.check_clear()
        intent={"schema":INTENT_SCHEMA,"session_id":session_id,
                "client_request_id":client_request_id,"request_sha256":request_sha256,"max_tokens":cap}
        body=canonical(intent)+b"\n"
        fd=os.open(self.pending,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,"wb") as f:
            f.write(body)
            f.flush()
            os.fsync(f.fileno())
            st=os.fstat(f.fileno())
            require(private_stat(st),"unsafe_native_intent")
        sync_parent(self.pending)
        return (st.st_dev,st.st_ino,body)

    def finish(self,token,receipt):
        dev,ino,body=token
        fd=os.open(self.pending,os.O_RDONLY|os.O_NOFOLLOW)
        with os.fdopen(fd,"rb") as f:
            st=os.fstat(f.fileno())
            require(private_stat(st) and (st.st_dev,st.st_ino)==(dev,ino)
                    and f.read(len(body)+1)==body,"native_intent_drift")
        intent=json.loads(body)
        keys=("session_id","client_request_id","request_sha256","max_tokens")
        require(all(receipt.get(k)==intent[k] for k in keys)
                and type(receipt.get("max_tokens")) is int
                and receipt.get("stop_reason") in STOPS
                and identity(receipt.get("response_id")) and identity(receipt.get("http_request_id"))
                and hash_identity(receipt.get("response_sha256"))
                and hash_identity(receipt.get("native_log_sha256")),
                "native_terminal_intent_mismatch")
        terminal={"schema":SCHEMA,"intent":intent,"receipt":{
            k:receipt[k] for k in (*keys,"stop_reason","response_id","http_request_id",
                                  "response_sha256","native_log_sha256")}}
        try:
            old=self.terminal.lstat()
        except FileNotFoundError:
            pass
        else:
            require(private_stat(old),"unsafe_prior_native_terminal")
        fd,name=tempfile.mkstemp(dir=self.terminal.parent,prefix=".ninfer-terminal-")
        tmp=Path(name)
        try:
            with os.fdopen(fd,"wb") as f:
                f.write(canonical(terminal)+b"\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp,self.terminal)
            sync_parent(self.terminal)
            st=self.pending.lstat()
            require(private_stat(st) and (st.st_dev,st.st_ino)==(dev,ino),"native_intent_replaced")
            self.pending.unlink()
            sync_parent(self.pending)
        finally:
            tmp.unlink(missing_ok=True)

    def _error_path(self, client_request_id):
        require(identity(client_request_id), "native_error_client_identity")
        return self.pending.parent/(self.error_prefix+client_request_id+".json")

    def _pending_intent(self, token):
        dev, ino, body = token
        fd = os.open(self.pending, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as handle:
            st = os.fstat(handle.fileno())
            require(private_stat(st) and (st.st_dev, st.st_ino) == (dev, ino)
                    and handle.read(len(body)+1) == body, "native_intent_drift")
        return json.loads(body)

    @staticmethod
    def _write_new(path, document):
        # Exclusive durable receipt: a subsequent success must not erase an
        # actual failed execution, and a collision cannot authorize recovery.
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(canonical(document)+b"\n")
            handle.flush()
            os.fsync(handle.fileno())
            require(private_stat(os.fstat(handle.fileno())), "unsafe_native_error_receipt")
        sync_parent(path)

    def finish_error(self, token, receipt):
        """Settle a correlated failed execution, not an application result.

        Caller must have authenticated the live owner and fresh start/error
        pair, and persisted the actual wire bytes. An HTTP status alone is
        never sufficient. Pending remains blocking on an interrupted write.
        """
        intent = self._pending_intent(token)
        keys = ("session_id", "client_request_id", "request_sha256", "max_tokens")
        require(all(receipt.get(k) == intent[k] for k in keys)
                and type(receipt.get("max_tokens")) is int
                and receipt.get("outcome") == "verified_error"
                and type(receipt.get("http_status")) is int and receipt["http_status"] == 500
                and receipt.get("error_type") == "api_error"
                and receipt.get("error_code") in ERROR_CODES
                and (receipt["error_code"] != "grammar_rejected"
                     or receipt.get("error_message_sha256") == sha(GRAMMAR_ERROR.encode()))
                and all(identity(receipt.get(k)) for k in
                        ("server_instance_id", "http_request_id", "reserved_response_id"))
                and all(integer(receipt.get(k)) for k in ("native_request_id", "engine_request_id"))
                and all(hash_identity(receipt.get(k)) for k in
                        ("response_sha256", "native_start_sha256", "native_log_sha256",
                         "error_message_sha256", "runtime_identity"))
                and receipt.get("application_validity_assessed") is False
                and receipt.get("usage") is None,
                "native_error_terminal_intent_mismatch")
        path = self._error_path(intent["client_request_id"])
        self._write_new(path, {"schema": ERROR_SCHEMA, "intent": intent, "receipt": receipt})
        # Do not alter the last successful terminal; the error has its own
        # immutable identity. Recheck exact pending preimage before removal.
        self._pending_intent(token)
        self.pending.unlink()
        sync_parent(self.pending)

    def reserve_error_recovery(self, receipt):
        """One additional fresh-session attempt per bound checkpoint.

        Reserve before release/reacquisition. A crash or failed recovery
        consumes the reservation; it is never silently reset on restart.
        """
        self.check_clear()
        require(receipt.get("error_code") == "grammar_rejected", "native_error_not_recoverable")
        path = self._error_path(receipt.get("client_request_id"))
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as handle:
            require(private_stat(os.fstat(handle.fileno())), "unsafe_native_error_receipt")
            raw = handle.read(65537)
        require(len(raw) <= 65536, "native_error_receipt_size")
        document = json.loads(raw)
        require(document.get("schema") == ERROR_SCHEMA and document.get("receipt") == receipt
                and all(document["intent"].get(k) == receipt.get(k) for k in
                        ("session_id", "client_request_id", "request_sha256", "max_tokens")),
                "native_error_recovery_receipt_mismatch")
        try:
            self._write_new(self.recovery, {"schema": RECOVERY_SCHEMA,
                "failed_terminal_sha256": sha(raw), "intent": document["intent"],
                "runtime_identity": receipt["runtime_identity"]})
        except FileExistsError:
            return False
        self.check_clear()
        return True

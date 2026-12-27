"""Owned Basalt session behind the same bounded Messages client.

The request bytes, admission limits, length retry and durable attempt journal
are the NInfer client's. Only the proof that a request actually ran differs:
Basalt keeps a request history and running totals at ``/metrics`` and one
terminal line per request in its log, and all three must agree with the reply.
Figures that Basalt does not report stay null; none is estimated.
"""
from __future__ import annotations

import json
import re
import time
import uuid

from nvidia_transcribe.ninfer_messages_client import (NInferMessagesTextClient, RequestNotSent, normalize, private_write,
                                                     read_response, wire_bytes)
from nvidia_transcribe.ninfer_native_contract import identity, integer, require, sha
from nvidia_transcribe.semantic_processing import unique_object

_STOPS = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length"}
_DONE = re.compile(r"(?m)^\[server\] s\d+ done\s+pp=(\d+)/(\d+)c\b.*?\btg=(\d+)\b.*?\bend=(\w+)")
_REACHED = re.compile(r"\[server\] thinking budget reached \((\d+) tokens\)")
_CLAMPED = re.compile(r"\[server\] thinking budget (\d+) tokens, output cap (\d+)")


def idle(doc):
    live, totals = doc["live"], doc["totals"]
    return (live["queued"] == 0 and live["slots"]["active"] == 0 and live["slots"]["queue_depth"] == 0
            and (not totals["requests"]
                 or bool(doc["requests"]) and doc["requests"][0]["id"] == f"r_{totals['requests']:04d}"))


def correlate(*, before, after, answer, log, cap, budget, effort, context_limit):
    """Bind one reply to exactly one new terminal request of this server."""
    b, a = before["totals"], after["totals"]
    require(before["engine"].get("model") == after["engine"].get("model") == "chat"
            and before["engine"].get("commit") == after["engine"].get("commit")
            and a["since"] == b["since"] and a["requests"] == b["requests"] + 1, "basalt_native_request_delta")
    row = after["requests"][0]
    require(row["path"] == "/v1/messages" and identity(row["id"])
            and (not b["requests"] or after["requests"][1] == before["requests"][0]), "basalt_native_history")
    require(isinstance(answer, dict) and answer.get("type") == "message" and answer.get("model") == "chat"
            and identity(answer.get("id")) and answer.get("stop_reason") in _STOPS, "basalt_native_response_identity")
    usage = answer["usage"]
    uncached, cached, output = (usage.get(k) for k in
                                ("input_tokens", "cache_read_input_tokens", "output_tokens"))
    require(all(integer(v) for v in (uncached, cached, output)) and uncached + cached > 0 and output <= cap
            and uncached + cached + cap <= context_limit, "basalt_native_usage")
    for total, native, reported in (("prompt", row["prompt_tokens"], uncached + cached),
                                    ("reused", row["reused"], cached), ("written", row["output_tokens"], output)):
        require(integer(native) and native == reported == a[total] - b[total], "basalt_native_usage_correlation")
    finish = _STOPS[answer["stop_reason"]]
    require(row["finish"] == finish, "basalt_native_terminal")
    done = _DONE.findall(log)
    require(done == [(str(uncached + cached), str(cached), str(output), finish)], "basalt_native_log_terminal")
    reached, clamped = _REACHED.findall(log), _CLAMPED.findall(log)
    require(len(reached) <= 1 and len(clamped) <= 1, "basalt_native_thinking_log")
    return {"native_runtime": "basalt", "response_id": answer["id"], "http_request_id": row["id"],
            "server_instance_id": f"since-{int(a['since'])}", "native_request_id": a["requests"],
            "engine_request_id": None, "stop_reason": answer["stop_reason"], "native_finish_reason": finish,
            "max_tokens": cap, "thinking_budget_sent": budget, "reasoning_effort_sent": effort if budget else "none",
            "effective_thinking_budget": int(clamped[0][0]) if clamped else budget,
            "thinking_budget_reached": bool(reached),
            "prompt_tokens": uncached + cached, "uncached_prompt_tokens": uncached, "cached_prompt_tokens": cached,
            "output_tokens": output, "computed_prefill_tokens": uncached,
            "model_thinking_tokens": None, "thinking_control_tokens": None, "reported_thinking_tokens": None,
            "application_validity_assessed": False}


class BasaltMessagesTextClient(NInferMessagesTextClient):
    runtime = "basalt"
    settle_s = 5.0

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._last = None

    def _metrics(self, http):
        status, raw = read_response(http, "GET", "/metrics", timeout=10.,
                                    headers={"Authorization": "Bearer " + self._api_key})
        require(status == 200, "basalt_metrics_unavailable")
        return json.loads(raw, object_pairs_hook=unique_object)

    def _log(self, offset):
        with (self.root / "worker-private.log").open("rb") as handle:
            handle.seek(offset)
            return handle.read()

    def _settled(self, http, before, offset):
        """The finished request's own history row and log line, which can trail the reply."""
        deadline = time.monotonic() + self.settle_s
        while True:
            after, log = self._metrics(http), self._log(offset)
            ready = idle(after) and after["totals"]["requests"] > before["totals"]["requests"]
            if ready and _DONE.search(log.decode("utf-8", errors="replace")):
                return after, log
            require(time.monotonic() < deadline, "basalt_native_terminal_missing")
            time.sleep(.05)

    def complete(self, *, reasoning_effort=None, **kwargs):
        effort = self.reasoning_effort if reasoning_effort is None else reasoning_effort
        supported = getattr(self.owner_guard, "supported_efforts", None)
        if kwargs.get("thinking_budget") and supported and effort not in supported:
            # Refused before dispatch; another effort is never substituted.
            raise RequestNotSent("reasoning_effort_unsupported",
                                 f"The selected Basalt model does not support effort {effort!r}")
        return super().complete(reasoning_effort=reasoning_effort, **kwargs)

    def _attempt(self, http, body):
        self.owner_guard()
        before = self._metrics(http)
        require(idle(before), "basalt_not_idle")
        if self._last is None:
            require(before["totals"]["requests"] == 0, "basalt_session_not_fresh")
        else:
            require(before["totals"] == self._last["totals"], "basalt_unexpected_request")
        offset = (self.root / "worker-private.log").stat().st_size
        self._serial += 1
        dest = self.root / f"request-{self._serial:06d}"
        dest.mkdir(mode=0o700)
        raw = wire_bytes(body)
        cap, budget = body["max_tokens"], body["thinking"].get("budget_tokens", 0)
        effort = body["output_config"].get("effort", "none")
        intent = {"session_id": self.owner_guard.session_id, "client_request_id": "nemovox-" + uuid.uuid4().hex,
                  "request_sha256": sha(raw), "cap": cap}
        token = self.attempt_journal.begin(**intent)
        reply, started = None, time.monotonic()
        try:
            status, reply = read_response(http, "POST", "/v1/messages", content=raw, timeout=self.timeout_s,
                headers={"Content-Type": "application/json", "Authorization": "Bearer " + self._api_key})
            wall = time.monotonic() - started
            self.owner_guard()
            require(status == 200, "basalt_native_http_failure")
            answer = json.loads(reply, object_pairs_hook=unique_object)
            text, thought = normalize(answer)
            require(budget or not thought, "basalt_disabled_thinking_content")
            after, log = self._settled(http, before, offset)
            receipt = correlate(before=before, after=after, answer=answer,
                                log=log.decode("utf-8", errors="replace"), cap=cap, budget=budget, effort=effort,
                                context_limit=self.context_limit)
            self.owner_guard()
            receipt.update({k: intent[k] for k in ("session_id", "client_request_id", "request_sha256")},
                           response_sha256=sha(reply), native_log_sha256=sha(log), usage=answer["usage"],
                           response_format_sent=True, wall_s=wall)
            private_write(dest / "receipt.json", receipt)
            self.attempt_journal.finish(token, receipt)
            self._last = after
            return text, thought, receipt
        except BaseException as exc:
            private_write(dest / "failed-request.json", raw)
            if reply is not None:
                private_write(dest / "failed-response.json", reply)
            private_write(dest / "failure.json", {"error_type": type(exc).__name__,
                                                  "outcome": "UNVERIFIED_NO_REPLAY"})
            raise

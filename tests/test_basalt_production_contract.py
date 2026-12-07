"""Deterministic production Basalt contract tests (no GPU or HTTP)."""
import copy
import json

import pytest

from nvidia_transcribe import basalt_messages_client as b
from nvidia_transcribe import basalt_runtime as runtime
from nvidia_transcribe.resource_lifecycle import ResourceLifecycleError


def metrics(n, prompt=0, reused=0, output=0, rows=None):
    return {"engine": {"model": "chat", "max_context": 262144, "version": "0.7.0",
                       "quant": "NVFP4", "spec": 8, "kv": "int8", "conversation_cache_mib": 0},
            "live": {"state": "idle", "queued": 0, "queue": [],
                     "slots": {"total": 1, "active": 0, "queue_depth": 0}},
            "totals": {"since": 123, "requests": n, "prompt": prompt,
                       "reused": reused, "written": output}, "requests": rows or []}


def pair(finish="stop", stop="end_turn"):
    row = {"id": "r_0001", "path": "/v1/messages", "slot": 0, "time": 100.5,
           "finish": finish, "prompt_tokens": 25000, "reused": 20000, "output_tokens": 400}
    wire = {"type": "message", "role": "assistant", "model": "chat", "id": "msg_1",
            "stop_reason": stop, "content": [{"type": "text", "text": '{"label":"ok"}'}],
            "usage": {"input_tokens": 5000, "cache_read_input_tokens": 20000, "output_tokens": 400}}
    return metrics(0), metrics(1, 25000, 20000, 400, [row]), wire


def test_cached_prompt_and_native_terminal():
    before, after, wire = pair()
    summary, text, thought, row = b.correlate(before, after, wire, 8192, 100, 101)
    assert summary["prompt_tokens"] == 25000
    assert summary["cached_tokens"] == 20000
    assert summary["reported_thinking_tokens"] is None
    assert text == '{"label":"ok"}' and thought == "" and row["id"] == "r_0001"


@pytest.mark.parametrize("finish", ["error", "cancel", "disconnect", "length"])
def test_wire_end_turn_cannot_conceal_native_failure(finish):
    with pytest.raises(ResourceLifecycleError):
        b.correlate(*pair(finish), 8192, 100, 101)


def test_known_length_and_bad_native_log():
    before, after, wire = pair("length", "max_tokens")
    summary, _, _, row = b.correlate(before, after, wire, 8192, 100, 101)
    assert summary["stop"] == "max_tokens"
    line = b"[server] s1 done  pp=25000/20000c 0.1s tg=400 550t/s end=length  hit=99.1%  pcie=0.4%  ssd=0.5%\n"
    assert b.log_projection(line, row, 8192, 2048)["effective_thinking_cap"] == 2048
    with pytest.raises(ResourceLifecycleError):
        b.log_projection(line + line, row, 8192, 2048)
    with pytest.raises(ResourceLifecycleError):
        b.log_projection(b"[server] thinking budget 240 tokens, output cap 512 (answer-room auto)\n"+line,
                         row, 8192, 2048)


@pytest.mark.parametrize("change", ["history", "extra", "cache", "slot", "epoch", "engine", "capacity"])
def test_native_correlation_fail_closed(change):
    before, after, wire = pair()
    cap = 8192
    if change == "history":
        before = copy.deepcopy(after)
        after["totals"].update(requests=2, prompt=50000, reused=40000, written=800)
        after["requests"][0]["id"] = "r_0002"
    elif change == "extra":
        after["totals"]["requests"] = 2
        after["requests"][0]["id"] = "r_0002"
    elif change == "cache":
        del wire["usage"]["cache_read_input_tokens"]
    elif change == "slot":
        after["requests"][0]["slot"] = 1
    elif change == "epoch":
        after["totals"]["since"] = 124
    elif change == "engine":
        after["engine"]["version"] = "0.8.0"
    else:
        cap = 250000
    with pytest.raises((ResourceLifecycleError, KeyError)):
        b.correlate(before, after, wire, cap, 100, 101)


def test_auto_answer_reserve_no_unapproved_clamp():
    messages = [{"role": "system", "content": "rules"}, {"role": "user", "content": "data"}]
    fmt = {"type": "json_schema", "schema": {"type": "object"}}
    body, _ = b.wire_body(messages, 8192, 2048, "xhigh", fmt, 0.)
    assert body["system"] == "rules" and body["thinking"]["budget_tokens"] == 2048
    assert b.wire_body(messages, 512, 0, "none", fmt, 0.)[0]["thinking"] == {"type": "disabled"}
    with pytest.raises(ValueError):
        b.wire_body(messages, 4096, 3584, "xhigh", fmt, 0.)


def config(tmp_path):
    pack = tmp_path/"pack.basalt"
    pack.write_bytes(b"synthetic")
    return pack, {"version": 2, "engine": dict(runtime.ENGINE),
                  "models": [{**runtime.MODEL, "model": str(pack)}],
                  "server": dict(runtime.SERVER)}


def test_explicit_config_policy(tmp_path):
    pack, cfg = config(tmp_path)
    assert runtime.validate_config(json.dumps(cfg), pack) == cfg
    cfg["engine"]["prompt-cache"] = 2
    assert runtime.validate_config(json.dumps(cfg), pack) == cfg
    cfg["engine"]["prompt-cache"] = 5
    with pytest.raises(ValueError):
        runtime.validate_config(json.dumps(cfg), pack)


@pytest.mark.parametrize("section,key,value", [
    ("engine", "conversation-cache-disk-mib", 1), ("engine", "ple-io", "ram"),
    ("engine", "spec", 4), ("engine", "drafter", "none"),
    ("server", "host", "0.0.0.0"), ("server", "port", 8001),
    ("server", "debug", True), ("server", "totals-file", "shared.json"),
    ("model", "fit-max-tokens", True), ("model", "max-running", 2),
    ("model", "vision", "off"), ("model", "grammar", False)])
def test_config_rejects_unadmitted_settings(tmp_path, section, key, value):
    pack, cfg = config(tmp_path)
    dest = cfg["models"][0] if section == "model" else cfg[section]
    dest[key] = value
    with pytest.raises(ValueError):
        runtime.validate_config(json.dumps(cfg), pack)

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

def test_real_client_correlates_each_attempt_and_never_replays_unknown(tmp_path, monkeypatch):
    import time
    from pathlib import Path
    log=tmp_path/"worker-private.log"
    log.touch(mode=0o600)
    class Guard:
        root=tmp_path
        session_id="session"
        engine=b.engine_projection(metrics(0),262144)
        failed=False
        def __call__(self): pass
        def mark_failed(self): self.failed=True
    guard=Guard()
    state=metrics(0);posts=[]
    def response(http,method,path,**kwargs):
        if method=="GET":
            return 200,b.canonical(state)
        body=json.loads(kwargs["content"]);posts.append(body)
        n=len(posts)
        if n==3:
            return 503,b"{}"
        finish="length" if n==1 else "stop"
        row={"id":f"r_{n:04d}","path":"/v1/messages","slot":0,"time":time.time(),
             "finish":finish,"prompt_tokens":100,"reused":20,"output_tokens":50}
        state["requests"].insert(0,row)
        state["totals"].update(requests=n,prompt=n*100,reused=n*20,written=n*50)
        with log.open("a") as f:
            f.write(f"[server] s1 done  pp=100/20c 0.1s tg=50 500t/s end={finish}\\n".replace("\\n","\n"))
        wire={"id":f"msg_{n}","type":"message","role":"assistant","model":"chat",
              "stop_reason":"max_tokens" if n==1 else "end_turn",
              "content":[{"type":"text","text":'{"label":"ok"}'}],
              "usage":{"input_tokens":80,"cache_read_input_tokens":20,"output_tokens":50}}
        return 200,b.canonical(wire)
    monkeypatch.setattr(b,"read_response",response)
    client=b.BasaltMessagesTextClient(base_url=b.ENDPOINT,model="chat",owner_guard=guard,context_limit=262144)
    kw=dict(messages=[{"role":"user","content":"data"}],max_tokens=8192,
            thinking_budget=2048,reasoning_effort="xhigh",
            response_format={"type":"json_schema","schema":{"type":"object"}},retry_max_tokens=16384)
    result=client.complete(**kw)
    assert [p["max_tokens"] for p in posts]==[8192,16384]
    assert result["choices"][0]["finish_reason"]=="stop"
    assert result["usage"]["prompt_tokens"]==100
    assert len(result["_client_request_diagnostics"]["completion_attempts"])==2
    assert not guard.failed
    with pytest.raises(ResourceLifecycleError):client.complete(**kw)
    assert guard.failed and len(posts)==3
    assert (tmp_path/"request-000003/failure.json").is_file()
    with pytest.raises(ResourceLifecycleError):client.complete(**kw)
    assert len(posts)==3

def test_image_input_and_system_order_are_checked():
    fmt={"type":"json_schema","schema":{"type":"object"}}
    for bad in ([{"role":"user","content":"q"},{"role":"system","content":"late"}],
                [{"role":"user","content":[{"type":"image","source":{"type":"url","url":"https://example.invalid"}}]}]):
        with pytest.raises(ValueError):b.wire_body(bad,8192,2048,"xhigh",fmt,0.)

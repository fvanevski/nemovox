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
        assert journal.pending.is_file()
        assert json.loads(journal.pending.read_text())["request_sha256"]==b.sha(kwargs["content"])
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
    journal=b.NativeAttemptJournal(tmp_path/"translation-review.checkpoint.json")
    client=b.BasaltMessagesTextClient(base_url=b.ENDPOINT,model="chat",owner_guard=guard,context_limit=262144,attempt_journal=journal)
    kw=dict(messages=[{"role":"user","content":"data"}],max_tokens=8192,
            thinking_budget=2048,reasoning_effort="xhigh",
            response_format={"type":"json_schema","schema":{"type":"object"}},retry_max_tokens=16384)
    result=client.complete(**kw)
    assert [p["max_tokens"] for p in posts]==[8192,16384]
    assert result["choices"][0]["finish_reason"]=="stop"
    assert result["usage"]["prompt_tokens"]==100
    assert len(result["_client_request_diagnostics"]["completion_attempts"])==2
    assert not guard.failed and not journal.pending.exists()
    assert json.loads(journal.terminal.read_text())["receipt"]["stop_reason"]=="end_turn"
    with pytest.raises(ResourceLifecycleError):client.complete(**kw)
    assert guard.failed and len(posts)==3
    assert (tmp_path/"request-000003/failure.json").is_file()
    with pytest.raises(ResourceLifecycleError):client.complete(**kw)
    assert len(posts)==3
    # A fresh native client has no old in-memory poison flag. The durable
    # unresolved dispatch still blocks it before any HTTP request.
    new=b.BasaltMessagesTextClient(base_url=b.ENDPOINT,model="chat",owner_guard=Guard(),
        context_limit=262144,attempt_journal=b.NativeAttemptJournal(tmp_path/"translation-review.checkpoint.json"))
    original=journal.pending.read_bytes()
    with pytest.raises(ResourceLifecycleError,match="Unresolved native attempt"):
        new.complete(**kw)
    assert len(posts)==3 and journal.pending.read_bytes()==original
    assert journal.pending.stat().st_mode & 0o777 == 0o600

def test_native_journal_exclusive_and_retains_interrupted_intent(tmp_path):
    checkpoint=tmp_path/"review.json"
    journal=b.NativeAttemptJournal(checkpoint)
    intent={"client_request_id":"one","request_sha256":"a"*64,"native_session":"s","max_tokens":8192}
    token=journal.begin(intent)
    before=journal.pending.read_bytes()
    with pytest.raises(ResourceLifecycleError):journal.begin({**intent,"client_request_id":"two"})
    wrong={**intent,"response_sha256":"b"*64,"stop_reason":"end_turn","response_id":"reply",
           "client_request_id":"two"}
    with pytest.raises(ResourceLifecycleError):journal.finish(token,wrong)
    assert journal.pending.read_bytes()==before
    with pytest.raises(ResourceLifecycleError):b.NativeAttemptJournal(checkpoint).check_clear()
    journal.finish(token,{**wrong,"client_request_id":"one"})
    assert not journal.pending.exists()
    assert json.loads(journal.terminal.read_text())["receipt"]["request_sha256"]=="a"*64
    b.NativeAttemptJournal(checkpoint).check_clear()

def test_image_input_and_system_order_are_checked():
    fmt={"type":"json_schema","schema":{"type":"object"}}
    for bad in ([{"role":"user","content":"q"},{"role":"system","content":"late"}],
                [{"role":"user","content":[{"type":"image","source":{"type":"url","url":"https://example.invalid"}}]}]):
        with pytest.raises(ValueError):b.wire_body(bad,8192,2048,"xhigh",fmt,0.)

def _png(rgb):
    import struct
    import zlib
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff))
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\0" + bytes(rgb)))
            + chunk(b"IEND", b""))



def test_image_order_digest_and_schema_are_preserved():
    import hashlib
    red,blue=_png((255,0,0)),_png((0,0,255))
    parts=[{"type":"text","text":"Frame A"},b.image_content_block(red),
           {"type":"text","text":"Frame B"},b.image_content_block(blue)]
    msgs=[{"role":"system","content":"Inspect pixels"},{"role":"system","content":"Only evidence"},
          {"role":"user","content":parts}]
    prior=copy.deepcopy(msgs)
    fmt={"type":"json_schema","schema":{"type":"object"}}
    body,images=b.wire_body(msgs,8192,2048,"xhigh",fmt,0.)
    assert body["system"]=="Inspect pixels\n\nOnly evidence"
    assert body["messages"]==[msgs[2]] and msgs==prior
    assert body["thinking"]=={"type":"enabled","budget_tokens":2048}
    assert body["output_config"]["format"]==fmt
    assert [x["sha256"] for x in images]==[hashlib.sha256(red).hexdigest(),hashlib.sha256(blue).hexdigest()]
    assert [x["block_index"] for x in images]==[1,3]
    assert "data" not in json.dumps(images)

@pytest.mark.parametrize("role,content",[
    ("user",[]),("system",[{"type":"text","text":"system block"}]),
    ("assistant",[{"type":"text","text":"assistant block"}]),
    ("user",[{"type":"image","source":{"type":"url","url":"https://example.invalid"}}]),
    ("user",[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"!!!"}}]),
    ("user",[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"YWJj"}}]),
    ("user",[{"type":"text","text":123}]),("user",[{"type":"tool_use","name":"unknown"}])])
def test_image_inputs_reject_unsupported_blocks(role,content):
    fmt={"type":"json_schema","schema":{"type":"object"}}
    with pytest.raises(ValueError):b.wire_body([{"role":role,"content":content}],512,0,"none",fmt,0.)

def test_image_count_and_system_only_and_schema_admission(monkeypatch):
    fmt={"type":"json_schema","schema":{"type":"object"}}
    monkeypatch.setattr(b,"_MAX_IMAGES",1)
    img=b.image_content_block(_png((1,2,3)))
    with pytest.raises(ValueError,match="bounded media budget"):
        b.wire_body([{"role":"user","content":[img,img]}],512,0,"none",fmt,0.)
    with pytest.raises(ValueError):
        b.wire_body([{"role":"system","content":"rules"}],512,0,"none",fmt,0.)
    for bad in (None,{"type":"json_object"},{"type":"json_schema","schema":"not a schema"}):
        with pytest.raises(ValueError):
            b.wire_body([{"role":"user","content":"data"}],512,0,"none",bad,0.)

@pytest.mark.parametrize("mode",["length_twice","whitespace","retry_capacity","disabled"])
def test_bounded_retry_and_disabled_thinking(tmp_path,monkeypatch,mode):
    class Guard:
        root=tmp_path
        session_id="session"
        def __call__(self):pass
        def mark_failed(self):raise AssertionError("unexpected failure")
    ctx=24000 if mode=="retry_capacity" else 262144
    client=b.BasaltMessagesTextClient(base_url=b.ENDPOINT,model="chat",owner_guard=Guard(),context_limit=ctx)
    bodies=[]
    def attempt(http,body):
        bodies.append(body)
        stop="end_turn" if mode=="disabled" else "max_tokens"
        summary={"stop":stop,"prompt_tokens":100,"cached_tokens":0,"completion_tokens":20,"reported_thinking_tokens":None}
        return summary,("x"+" "*1024 if mode=="whitespace" else "{}"),"",{"max_tokens":body["max_tokens"],"stop_reason":stop}
    monkeypatch.setattr(client,"_attempt",attempt)
    result=client.complete(messages=[{"role":"user","content":"data"}],max_tokens=8192,
        retry_max_tokens=16384,thinking_budget=0 if mode=="disabled" else 2048,
        reasoning_effort="none" if mode=="disabled" else "xhigh",
        response_format={"type":"json_schema","schema":{"type":"object"}},stop_on_whitespace_loop=True)
    assert len(bodies)==(2 if mode=="length_twice" else 1)
    assert result["choices"][0]["finish_reason"]==("stop" if mode=="disabled" else "length")
    if mode=="disabled":assert bodies[0]["thinking"]=={"type":"disabled"}
    if mode in ("whitespace","retry_capacity"):
        assert result["_client_request_diagnostics"]["completion_attempts"][-1]["retry_suppressed_reason"]==(
            "runaway_output_whitespace" if mode=="whitespace" else "context_capacity")

def test_selected_route_requires_owned_client(tmp_path):
    from nvidia_transcribe.resource_lifecycle import _DeferredTextClient
    from nvidia_transcribe.model_resources import load_model_resources
    registry=load_model_resources(environ={})
    with pytest.raises(ValueError,match="requires native Messages"):
        _DeferredTextClient(object(),registry.resolve("translation_review"),wire_protocol="openai_chat")
    with pytest.raises(ValueError,match="Unsupported managed"):
        _DeferredTextClient(object(),registry.resolve("source_refinement"),wire_protocol="basalt_messages")
    with pytest.raises(ValueError,match="dedicated owned"):
        b.BasaltMessagesTextClient(base_url="http://127.0.0.1:8001/v1",model="chat",
                                    owner_guard=lambda:None,context_limit=262144)

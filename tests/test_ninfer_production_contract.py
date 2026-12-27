"""CPU-only successor transport tests; no actual GPU or network acquisition."""
import copy
import json
import pytest

from nvidia_transcribe import ninfer_messages_client as b
from nvidia_transcribe.ninfer_native_contract import NInferAttemptJournal
from nvidia_transcribe.resource_lifecycle import ResourceLifecycleError

FORMAT={"type":"json_schema","schema":{"type":"object"}}
MESSAGES=[{"role":"user","content":"synthetic"}]


class Guard:
    session_id="owned-session"
    endpoint=b.ENDPOINT
    _api_key="a"*64
    runtime_identity="f"*64
    def __init__(self,root):
        self.root=root
        self.failed=False
    def __call__(self):
        assert not self.failed
    def mark_failed(self):
        self.failed=True


def row(event,**fields):
    return {"event":event,"artifact_type":"ninfer_serve_request_log",
            "schema_version":33,"server_instance_id":"server-one",
            "timestamp_unix_ms":100,**fields}


def install(tmp_path,monkeypatch,mode):
    guard=Guard(tmp_path)
    log=tmp_path/"requests-private.jsonl"
    def append(*rows):
        with log.open("a") as f:
            for item in rows:
                f.write(json.dumps(item)+"\n")
    append(row("startup_config"),row("server_start"))
    log.chmod(0o600)
    journal=NInferAttemptJournal(tmp_path/"review.checkpoint.json")
    posts=[]
    def send(http,method,path,**kwargs):
        assert method=="POST" and path=="/v1/messages"
        assert kwargs["headers"]["Authorization"]=="Bearer "+guard._api_key
        raw=kwargs["content"]
        body=json.loads(raw)
        intent=json.loads(journal.pending.read_text())
        assert intent["request_sha256"]==b.sha(raw)
        assert guard._api_key.encode() not in raw and guard._api_key not in repr(intent)
        posts.append(body)
        n=len(posts)
        cap=body["max_tokens"]
        budget=body["thinking"].get("budget_tokens",0)
        control=23 if budget else 0
        limit=mode=="length_twice" or (mode in ("retry","whitespace","retry_capacity") and n==1)
        out=cap if limit else 1100 if budget else 20
        stop="max_tokens" if limit else "end_turn"
        req={"request_id":n,"engine_request_id":n,"response_id":f"msg_{n}",
             "http_request_id":f"req_{n}","requested_output_tokens":cap,
             "requested_output_tokens_source":"client","thinking_budget":budget,
             "requested_reasoning_effort":body["output_config"].get("effort"),
             "enable_thinking":bool(budget),"sampling":{"temperature":0.0}}
        result={"thinking_budget":budget,"prompt_tokens":500,"prefix_cache_hit_tokens":300,
                "completion_tokens":out,"computed_prefill_tokens":200,
                "model_thinking_tokens":budget,"thinking_control_tokens":control,
                "thinking_control_applied":bool(budget),
                "finish_reason":"output_limit" if limit else "stop_token"}
        answer={"type":"message","role":"assistant","model":"chat","id":f"msg_{n}",
                "stop_reason":stop,"content":[{"type":"text","text":"{}"}],
                "usage":{"input_tokens":200,"cache_read_input_tokens":300,"output_tokens":out,
                         "output_tokens_details":{"thinking_tokens":budget+control}}}
        if mode=="whitespace":answer["content"][0]["text"]="{}"+" "*1024
        if mode.startswith("terminal_"):result["finish_reason"]=mode.removeprefix("terminal_")
        if mode=="wrong_response":req["response_id"]="msg_wrong"
        if mode=="wrong_usage":result["prompt_tokens"]=501
        if mode=="duplicate_start":append(row("request_start",request=req))
        if mode=="unknown_http":raise OSError("interrupted")
        if mode.startswith("error_"):
            req.update(protocol="anthropic_messages",model="chat",stream=False)
            message = "other native failure" if mode=="error_other" else "selected token violates the request grammar"
            err=row("request_error", request=copy.deepcopy(req), error={"message":message})
            body={"type":"error","request_id":req["http_request_id"],"error":{"type":"api_error","message":message}}
            if mode=="error_id": body["request_id"]="wrong"
            if mode=="error_message": body["error"]["message"]="different"
            if mode=="error_epoch": err["server_instance_id"]="wrong"
            if mode=="error_schema": err["schema_version"]=34
            if mode=="error_controls": err["request"]["requested_output_tokens"]=cap+1
            if mode!="error_no_start": append(row("request_start",request=req))
            if mode!="error_no_terminal": append(err)
            if mode=="error_duplicate": append(err)
            if mode=="error_mixed": append(row("request_done",request=req))
            if mode=="error_malformed": return 500,b"{bad"
            if mode=="error_wrong_status": return 503,json.dumps(body).encode()
            if mode=="error_no_terminal": client.cursor.wait_s=0
            return 500,json.dumps(body).encode()
        done=row("request_done",request=req,generation={"engine_request_id":n},
                 result=result,constraint={"complete":not limit,"terminated":True})
        if mode=="wrong_epoch":done["server_instance_id"]="server-other"
        if mode=="wrong_schema":done["schema_version"]=34
        if mode=="wrong_generation":done["generation"]["engine_request_id"]=n+1
        append(row("request_start",request=req),done)
        if mode=="duplicate_done":
            append(row("request_done",request=req,generation={"engine_request_id":n},
                   result=result,constraint={"complete":True,"terminated":True}))
        return 200,json.dumps(answer).encode()
    monkeypatch.setattr(b,"read_response",send)
    client=b.NInferMessagesTextClient(base_url=b.ENDPOINT,model="chat",owner_guard=guard,
                  context_limit=262144,attempt_journal=journal)
    return client,guard,journal,posts


def request(client,disabled=False):
    return client.complete(messages=MESSAGES,max_tokens=8192,
        response_format=FORMAT,thinking_budget=0 if disabled else 1024,
        reasoning_effort="none" if disabled else "xhigh",retry_max_tokens=16384)


@pytest.mark.parametrize("mode",["normal","retry","disabled"])
def test_real_transport_correlates_and_journals_every_physical_attempt(tmp_path,monkeypatch,mode):
    client,guard,journal,posts=install(tmp_path,monkeypatch,mode)
    reply=request(client,mode=="disabled")
    diag=reply["_client_request_diagnostics"]
    assert diag["protocol"]=="ninfer_anthropic_messages"
    assert len(posts)==len(diag["completion_attempts"])==(2 if mode=="retry" else 1)
    assert reply["usage"]["prompt_tokens"]==500
    assert reply["usage"]["prompt_tokens_details"]["cached_tokens"]==300
    assert not guard.failed and not journal.pending.exists()
    assert json.loads(journal.terminal.read_text())["receipt"]["stop_reason"]=="end_turn"
    if mode=="retry":
        assert [p["max_tokens"] for p in posts]==[8192,16384]
        assert posts[0]["thinking"]==posts[1]["thinking"]
    if mode=="disabled":
        assert posts[0]["thinking"]=={"type":"disabled"}
        assert "effort" not in posts[0]["output_config"]
        assert reply["usage"]["completion_tokens_details"]["reasoning_tokens"]==0


@pytest.mark.parametrize("mode",["wrong_response","wrong_usage","duplicate_start","duplicate_done","unknown_http",
    "terminal_error","terminal_cancel","terminal_disconnect","terminal_output_limit",
    "wrong_epoch","wrong_schema","wrong_generation"])
def test_unknown_terminal_retains_original_intent_and_never_replays(tmp_path,monkeypatch,mode):
    client,guard,journal,posts=install(tmp_path,monkeypatch,mode)
    with pytest.raises(ResourceLifecycleError):request(client)
    assert guard.failed and journal.pending.is_file() and not journal.terminal.exists()
    prior=journal.pending.read_bytes()
    with pytest.raises(ResourceLifecycleError):request(client)
    replacement=b.NInferMessagesTextClient(base_url=b.ENDPOINT,model="chat",owner_guard=guard,
                 context_limit=262144,attempt_journal=NInferAttemptJournal(tmp_path/"review.checkpoint.json"))
    with pytest.raises(ResourceLifecycleError):request(replacement)
    assert len(posts)==1 and journal.pending.read_bytes()==prior


def test_owned_binding_and_application_answer_reserve(tmp_path):
    journal=NInferAttemptJournal(tmp_path/"review.checkpoint.json")
    for url in ("http://localhost:18082/v1","http://127.0.0.1:18081/v1","http://127.0.0.1:8001/v1"):
        with pytest.raises(ValueError):
            b.NInferMessagesTextClient(base_url=url,model="chat",owner_guard=Guard(tmp_path),
                                       context_limit=262144,attempt_journal=journal)
    with pytest.raises(ValueError):
        b.NInferMessagesTextClient(base_url=b.ENDPOINT,model="chat",owner_guard=Guard(tmp_path),
                                   context_limit=262144)
    with pytest.raises(ValueError,match="answer reserve"):
        b.wire_body(MESSAGES,2048,1536,"xhigh",FORMAT,0.)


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


@pytest.mark.parametrize("mode,expected_posts,suppressed",[
    ("length_twice",2,None),
    ("whitespace",1,"runaway_output_whitespace"),
    ("retry_capacity",1,"context_capacity"),
])
def test_verified_length_retry_stays_bounded(tmp_path,monkeypatch,mode,expected_posts,suppressed):
    client,guard,journal,posts=install(tmp_path,monkeypatch,mode)
    if mode=="retry_capacity":
        # The original 8192-token cap fits the conservative text wire proxy;
        # the larger 16384-token retry does not.
        client.context_limit=20000
    reply=client.complete(messages=MESSAGES,max_tokens=8192,
        response_format=FORMAT,thinking_budget=1024,reasoning_effort="xhigh",
        retry_max_tokens=16384,stop_on_whitespace_loop=True)
    attempts=reply["_client_request_diagnostics"]["completion_attempts"]
    assert len(posts)==len(attempts)==expected_posts
    assert [p["max_tokens"] for p in posts]==[8192,16384][:expected_posts]
    assert reply["choices"][0]["finish_reason"]=="length"
    if suppressed is None:
        assert "retry_suppressed_reason" not in attempts[-1]
    else:
        assert attempts[-1]["retry_suppressed_reason"]==suppressed
    assert not guard.failed and not journal.pending.exists()
    assert json.loads(journal.terminal.read_text())["receipt"]["stop_reason"]=="max_tokens"


def test_transport_rejects_unbound_and_caller_supplied_credentials(tmp_path):
    journal=NInferAttemptJournal(tmp_path/"checkpoint.json")
    guard=Guard(tmp_path)
    args=dict(base_url=b.ENDPOINT,model="chat",owner_guard=guard,
              context_limit=262144,attempt_journal=journal)
    with pytest.raises(ValueError):
        b.NInferMessagesTextClient(**args,api_key=guard._api_key)
    guard._api_key=None
    with pytest.raises(ValueError,match="authenticated owned session"):
        b.NInferMessagesTextClient(**args)
    guard._api_key="b"*64
    guard.endpoint="http://127.0.0.1:8001/v1"
    with pytest.raises(ValueError,match="authenticated owned session"):
        b.NInferMessagesTextClient(**args)
    assert not journal.pending.exists()

@pytest.mark.parametrize("mode,code", [("error_matched","grammar_rejected"),("error_other","native_api_error")])
def test_verified_error_is_distinct_durable_terminal_not_success(tmp_path,monkeypatch,mode,code):
    client,guard,journal,posts=install(tmp_path,monkeypatch,mode)
    with pytest.raises(b.VerifiedNativeError) as exc:
        request(client)
    receipt=exc.value.receipt
    assert receipt["error_code"]==code and receipt["usage"] is None
    assert receipt["application_validity_assessed"] is False
    assert exc.value.recovery_eligible is (code=="grammar_rejected")
    assert guard.failed and not journal.pending.exists() and not journal.terminal.exists()
    errors=list(tmp_path.glob(".*.ninfer-error-*.json"))
    assert len(errors)==1
    document=json.loads(errors[0].read_bytes())
    assert document["receipt"]==receipt
    assert document["schema"]=="ninfer-native-error-terminal/v1"
    assert document["intent"]["request_sha256"]==receipt["request_sha256"]
    assert b.sha((tmp_path/"request-000001"/"failed-response.json").read_bytes())==receipt["response_sha256"]
    journal.check_clear()
    with pytest.raises(ResourceLifecycleError):request(client)
    assert len(posts)==1

@pytest.mark.parametrize("mode",["error_id","error_message","error_epoch","error_schema","error_controls",
    "error_no_start","error_no_terminal","error_duplicate","error_mixed","error_malformed","error_wrong_status"])
def test_error_without_exact_fresh_correlation_remains_unknown(tmp_path,monkeypatch,mode):
    client,guard,journal,posts=install(tmp_path,monkeypatch,mode)
    with pytest.raises(ResourceLifecycleError) as exc:request(client)
    assert not isinstance(exc.value,b.VerifiedNativeError)
    assert guard.failed and journal.pending.exists() and not journal.terminal.exists()
    assert not list(tmp_path.glob(".*.ninfer-error-*.json"))
    before=journal.pending.read_bytes()
    with pytest.raises(ResourceLifecycleError):request(client)
    assert len(posts)==1 and journal.pending.read_bytes()==before

def test_error_settlement_failure_preserves_pending(tmp_path,monkeypatch):
    client,guard,journal,posts=install(tmp_path,monkeypatch,"error_matched")
    def fail(*args): raise OSError("synthetic persistence failure")
    monkeypatch.setattr(journal,"_write_new",fail)
    with pytest.raises(ResourceLifecycleError) as exc:request(client)
    assert not isinstance(exc.value,b.VerifiedNativeError)
    assert journal.pending.exists() and guard.failed and len(posts)==1
    assert (tmp_path/"request-000001"/"failed-response.json").is_file()

@pytest.mark.parametrize("mode,posts_expected,success", [
    ("recover",2,True), ("disabled",1,False), ("repeat_error",2,False),
    ("corrective_no_redispatch",1,False),
    ("unknown_retry",2,False), ("release_failure",1,False), ("same_session",1,False),
    ("prior_completion",2,False), ("changed_request",1,False)])
def test_managed_verified_error_recovery_uses_fresh_owned_scope_and_durable_budget(
        tmp_path,monkeypatch,mode,posts_expected,success):
    from contextlib import contextmanager
    from types import SimpleNamespace
    from nvidia_transcribe.resource_lifecycle import managed_text_client
    from nvidia_transcribe.qwen4_runtime import Qwen4Snapshot
    snapshot=SimpleNamespace(identity="f"*64,context_limit=262144,
                             check=lambda **kw: None)
    monkeypatch.setattr(Qwen4Snapshot,"observe",lambda resource:snapshot)
    resource=SimpleNamespace(adapter="ninfer_qwen4",endpoint=b.ENDPOINT,model="chat")
    events=[];posts=[];guards=[];messages=copy.deepcopy(MESSAGES)
    checkpoint=tmp_path/"review.json"
    journal=NInferAttemptJournal(checkpoint)
    class Manager:
        @contextmanager
        def endpoint(self,resource,**kwargs):
            assert kwargs["qwen_snapshot"] is snapshot
            n=len(guards)
            root=tmp_path/f"session-{n}"
            root.mkdir(mode=0o700)
            guard=Guard(root);guard.session_id="session-0" if mode=="same_session" else f"session-{n}"
            guards.append(guard)
            log=root/"requests-private.jsonl"
            log.write_text("".join(json.dumps(row(e))+"\n" for e in ("startup_config","server_start")))
            log.chmod(0o600)
            events.append(("start",n))
            try: yield guard
            finally:
                events.append(("release",n))
                if n==0 and mode=="release_failure":
                    raise ResourceLifecycleError("selected_release_unverified")
                if n==0 and mode=="changed_request":
                    messages[0]["content"]="changed during release"
    def send(http,method,path,**kw):
        raw=kw["content"];body=json.loads(raw);n=len(posts)
        posts.append(raw)
        assert journal.pending.exists()
        assert json.loads(journal.pending.read_bytes())["request_sha256"]==b.sha(raw)
        if n==1 and mode=="unknown_retry":raise OSError("ambiguous dispatch")
        if len(guards)>1:
            assert journal.recovery.exists() and events[:3]==[("start",0),("release",0),("start",1)]
        req={"request_id":n+1,"engine_request_id":n+2,"response_id":f"msg_{n}",
            "http_request_id":f"req_{n}","requested_output_tokens":body["max_tokens"],
            "requested_output_tokens_source":"client","thinking_budget":1024,
            "requested_reasoning_effort":"xhigh","enable_thinking":True,"sampling":{"temperature":0.0},
            "protocol":"anthropic_messages","stream":False,"model":"chat"}
        failed=(n==0 or mode=="repeat_error") and mode!="prior_completion" or (mode=="prior_completion" and n==1)
        if failed:
            message="selected token violates the request grammar"
            end=row("request_error",request=req,error={"message":message})
            status,reply=500,{"type":"error","request_id":req["http_request_id"],
                                "error":{"type":"api_error","message":message}}
        else:
            limited=mode=="prior_completion"
            count=body["max_tokens"] if limited else 1100
            end=row("request_done",request=req,generation={"engine_request_id":req["engine_request_id"]},
                result={"thinking_budget":1024,"prompt_tokens":500,"prefix_cache_hit_tokens":300,
                    "completion_tokens":count,"computed_prefill_tokens":200,
                    "model_thinking_tokens":1024,"thinking_control_tokens":23,
                    "thinking_control_applied":True,"finish_reason":"output_limit" if limited else "stop_token"},
                constraint={"complete":not limited,"terminated":True})
            status,reply=200,{"type":"message","role":"assistant","model":"chat","id":req["response_id"],
                "stop_reason":"max_tokens" if limited else "end_turn","content":[{"type":"text","text":"{}"}],
                "usage":{"input_tokens":200,"cache_read_input_tokens":300,"output_tokens":count,
                    "output_tokens_details":{"thinking_tokens":1047}}}
        with (guards[-1].root/"requests-private.jsonl").open("a") as log:
            for x in (row("request_start",request=req),end):log.write(json.dumps(x)+"\n")
        return status,json.dumps(reply).encode()
    monkeypatch.setattr(b,"read_response",send)
    manager=Manager()
    def execute():
        with managed_text_client(manager,resource,recover_verified_errors=mode!="disabled") as client:
            client.bind_native_attempt_journal(checkpoint)
            complete=client.complete_without_recovery if mode=="corrective_no_redispatch" else client.complete
            reply=complete(messages=messages,max_tokens=8192,thinking_budget=1024,
                reasoning_effort="xhigh",response_format=FORMAT,
                retry_max_tokens=16384 if mode=="prior_completion" else None)
            assert len(client.verified_errors)==1
            assert client.verified_errors[0]["recovery"]=="response_verified"
            return reply
    if success:
        reply=execute()
        diag=reply["_client_request_diagnostics"]
        failed=diag["verified_error_recovery"]
        assert failed["request_sha256"]==diag["completion_attempts"][0]["request_sha256"]
        assert failed["session_id"]!=diag["completion_attempts"][0]["session_id"]
        assert posts[0]==posts[1] and not journal.pending.exists()
        assert journal.terminal.exists() and journal.recovery.exists()
    else:
        with pytest.raises(ResourceLifecycleError):execute()
    assert len(posts)==posts_expected
    assert bool(journal.recovery.exists())==(mode not in ("disabled","prior_completion","corrective_no_redispatch"))
    assert journal.pending.exists()==(mode=="unknown_retry")
    assert len(list(tmp_path.glob(".*.ninfer-error-*.json")))==(2 if mode=="repeat_error" else 1)
    if mode=="prior_completion":
        assert json.loads(journal.terminal.read_bytes())["receipt"]["stop_reason"]=="max_tokens"


@pytest.mark.parametrize("mode",["normal","error_matched"])
def test_lost_ownership_at_any_check_settles_nothing(tmp_path,monkeypatch,mode):
    """Before sending, on receipt and before settling; no caller repeats these checks."""
    def attempt(position):
        root=tmp_path/str(position)
        root.mkdir()
        checks=[]
        def check(self):
            checks.append(len(posts))
            if len(checks)==position:
                raise ResourceLifecycleError("ninfer_ownership_or_identity_changed")
        posts=[]
        with monkeypatch.context() as patch:
            client,_,journal,posts=install(root,patch,mode)
            patch.setattr(Guard,"__call__",check)
            try:
                request(client)
                raised=None
            except Exception as exc:
                raised=exc
        return checks,posts,journal,raised
    def settled(position):
        root=tmp_path/str(position)
        return (root/".review.checkpoint.json.ninfer-terminal").exists() or any(root.glob(".*.ninfer-error-*.json"))
    checks,_,journal,raised=attempt(0)
    assert settled(0) and not journal.pending.exists()
    assert (raised is None)==(mode=="normal")
    sent=[n for n in checks if n]
    # At least one check before the request, and two after it.
    assert len(checks)>len(sent) and len(sent)>=2
    for position,after in enumerate(checks,1):
        _,posts,journal,raised=attempt(position)
        assert isinstance(raised,ResourceLifecycleError)
        assert len(posts)==after and journal.pending.exists() is bool(after)
        assert not settled(position)

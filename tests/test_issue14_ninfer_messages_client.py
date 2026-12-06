"""NInfer Messages protocol and owned lifecycle tests, no live models."""
from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
import copy
import json

import pytest

from nvidia_transcribe.ninfer_messages_client import NInferMessagesTextClient
from nvidia_transcribe.model_resources import ModelResource
from nvidia_transcribe.resource_lifecycle import managed_text_client

JSON_OBJECT_SCHEMA = {"type": "json_schema", "schema": {
    "type": "object", "properties": {"decision": {"type": "string"}},
    "required": ["decision"], "additionalProperties": False,
}}


class Reply:
    def __init__(self, status=200, body=None):
        self.status_code = status
        self.body = body if body is not None else _finished_response()
    def json(self):
        return copy.deepcopy(self.body)
    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}: {self.body}")


def _finished_response(*, thinking=True, reason="end_turn"):
    blocks = []
    if thinking:
        blocks.append({"type": "thinking", "thinking": "Consider the contrary evidence."})
    blocks.append({"type": "text", "text": json.dumps({
        "schema": "nemovox-semantic-review-decision/v1",
        "decision": "unresolved",
        "rationale": "No independent review of the audio occurrence",
        "supporting_evidence": [], "contrary_evidence": [],
    })})
    return {"type": "message", "role": "assistant", "model": "chat",
            "content": blocks, "stop_reason": reason,
            "usage": {"output_tokens": 390 if thinking else 90,
                      "output_tokens_details": {"thinking_tokens": 240 if thinking else 0}}}


def _client_transport(monkeypatch, *, responses=None):
    import httpx
    requests = []
    supplied = list(responses or [])
    class Transport:
        def __init__(self, **kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def post(self, url, json):
            requests.append((url, copy.deepcopy(json)))
            return supplied.pop(0) if supplied else Reply()
    monkeypatch.setattr(httpx, "Client", Transport)
    return requests


def _messages():
    return [{"role": "system", "content": "Be precise"},
            {"role": "user", "content": "Assess source ambiguity"}]


def test_t2_sends_real_anthropic_thinking_budget_and_normalizes_content(monkeypatch):
    requests = _client_transport(monkeypatch)
    client = NInferMessagesTextClient(base_url="http://127.0.0.1:8001/v1", model="chat")
    result = client.complete(messages=_messages(), max_tokens=1792,
        thinking_budget=1024, reasoning_effort="xhigh",
        response_format=JSON_OBJECT_SCHEMA, strict_reasoning_effort=True)
    url, body = requests[0]
    assert url == "http://127.0.0.1:8001/v1/messages"
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 1024}
    assert body["output_config"] == {
        "effort":"xhigh",
        "format":{"type":"json_schema", "schema":JSON_OBJECT_SCHEMA["schema"]},
    }
    assert body["max_tokens"] == 1792
    assert body["system"] == "Be precise"
    assert body["messages"] == [{"role":"user","content":"Assess source ambiguity"}]
    assert result["choices"][0]["finish_reason"] == "stop"
    assert json.loads(result["choices"][0]["message"]["content"])["decision"] == "unresolved"
    assert "contrary" in result["choices"][0]["message"]["reasoning_content"]
    assert result["usage"]["completion_tokens_details"]["reasoning_tokens"] == 240
    diag = result["_client_request_diagnostics"]
    assert diag["protocol"] == "ninfer_anthropic_messages"
    assert diag["thinking_budget_sent"] == 1024
    assert diag["json_validation_required"] is True
    assert diag["reasoning_effort_fallback"] is False
    assert len(requests) == 1


def test_t1_disables_hidden_thinking_instead_of_inheriting_server_default(monkeypatch):
    requests = _client_transport(monkeypatch, responses=[Reply(body=_finished_response(thinking=False))])
    result = NInferMessagesTextClient(base_url="http://localhost:8001/v1", model="chat").complete(
        messages=_messages(), max_tokens=512, thinking_budget=0, reasoning_effort="none",
        response_format=JSON_OBJECT_SCHEMA, strict_reasoning_effort=True)
    assert requests[0][1]["thinking"] == {"type": "disabled"}
    assert requests[0][1]["system"] == "Be precise"
    assert requests[0][1]["messages"][0]["role"] == "user"
    assert requests[0][1]["output_config"] == {
        "format":{"type":"json_schema", "schema":JSON_OBJECT_SCHEMA["schema"]},
    }
    assert result["_client_request_diagnostics"]["thinking_mode"] == "disabled"
    assert result["usage"]["completion_tokens_details"]["reasoning_tokens"] == 0


def test_messages_unsupported_or_invalid_thinking_is_not_silently_relaxed(monkeypatch):
    requests = _client_transport(monkeypatch, responses=[Reply(400, {"error":{"message":"invalid thinking budget"}})])
    client = NInferMessagesTextClient(base_url="http://localhost:8001/v1", model="chat")
    with pytest.raises(RuntimeError, match="invalid thinking budget"):
        client.complete(messages=_messages(), max_tokens=1792, thinking_budget=1024,
                        reasoning_effort="xhigh", strict_reasoning_effort=True)
    assert len(requests) == 1
    for budget,tokens,effort in ((512,1792,"xhigh"),(1024,1152,"xhigh"),
                                 (0,512,"low"),(None,512,"none")):
        with pytest.raises(ValueError):
            client.complete(messages=_messages(), max_tokens=tokens,
                            thinking_budget=budget, reasoning_effort=effort)
    assert len(requests) == 1


def test_malformed_anthropic_response_or_truncation_preserves_failure(monkeypatch):
    requests = _client_transport(monkeypatch, responses=[
        Reply(body={**_finished_response(), "content":[{"type":"tool_use","name":"unexpected"}]}),
        Reply(body=_finished_response(reason="max_tokens"))])
    client = NInferMessagesTextClient(base_url="http://localhost:8001/v1", model="chat")
    kw = {"messages":_messages(),"max_tokens":1792,"thinking_budget":1024,"reasoning_effort":"xhigh"}
    with pytest.raises(ValueError, match="Unexpected Anthropic Messages content block"):
        client.complete(**kw)
    result=client.complete(**kw)
    assert result["choices"][0]["finish_reason"]=="length"
    assert len(requests)==2


def test_lifecycle_selects_messages_only_when_explicitly_requested(monkeypatch):
    import nvidia_transcribe.ninfer_messages_client as mod
    calls=[]
    class Fake:
        def __init__(self,**kw):
            calls.append(("init",kw))
        def complete(self,**kw):
            calls.append(("complete",kw))
            return {"choices":[{"message":{"content":"{}"}}]}
    monkeypatch.setattr(mod, "NInferMessagesTextClient", Fake)
    class Mgr:
        @contextmanager
        def endpoint(self,resource):
            calls.append(("enter",resource.name))
            try: yield
            finally: calls.append(("exit",resource.name))
    # The managed client consumes the typed registry resource, including its
    # explicit adapter. Do not omit that field or default unknown resources.
    resource=ModelResource(name="text_local",adapter="openai_chat",
            endpoint="http://localhost:8001/v1",model="chat")
    with managed_text_client(Mgr(),resource,wire_protocol="ninfer_messages") as c:
        assert calls == []
        c.complete(messages=_messages(),max_tokens=1792,thinking_budget=1024)
    assert [x[0] for x in calls]==["enter","init","complete","exit"]
    assert "owned_local_model" not in calls[1][1]
    assert "owner_guard" not in calls[1][1]
    with pytest.raises(ValueError,match="Unsupported managed"):
        with managed_text_client(Mgr(),resource,wire_protocol="invalid"):
            pass


def test_anthropic_system_prefix_is_preserved_in_top_level_without_reordering_history(monkeypatch):
    requests = _client_transport(monkeypatch, responses=[
        Reply(body=_finished_response(thinking=False)),
        Reply(body=_finished_response(thinking=False)),
    ])
    client = NInferMessagesTextClient(base_url="http://localhost:8001/v1", model="chat")
    client.complete(messages=[
        {"role":"system","content":"Preserve intended meaning."},
        {"role":"system","content":"Never invent dialogue."},
        {"role":"user","content":"First turn."},
        {"role":"assistant","content":"Acknowledged."},
        {"role":"user","content":"Second turn."},
    ],max_tokens=512,thinking_budget=0,reasoning_effort="none")
    body=requests[0][1]
    assert body["system"]=="Preserve intended meaning.\n\nNever invent dialogue."
    assert [m["role"] for m in body["messages"]]==["user","assistant","user"]
    assert [m["content"] for m in body["messages"]]==["First turn.","Acknowledged.","Second turn."]
    # Only the initial system prefix is hoisted: legitimate later system
    # turns stay at their original position in the message history.
    client.complete(messages=[
        {"role":"system","content":"Top-level instruction."},
        {"role":"user","content":"A question."},
        {"role":"system","content":"Scoped context."},
        {"role":"assistant","content":"A response."},
    ],max_tokens=512,thinking_budget=0,reasoning_effort="none")
    second=requests[1][1]
    assert second["system"]=="Top-level instruction."
    assert [m["role"] for m in second["messages"]]==["user","system","assistant"]


def test_system_only_messages_fail_before_wire_request(monkeypatch):
    requests=_client_transport(monkeypatch)
    client=NInferMessagesTextClient(base_url="http://localhost:8001/v1",model="chat")
    with pytest.raises(ValueError,match="at least one non-system"):
        client.complete(messages=[
            {"role":"system","content":"No user turn."}
        ],max_tokens=512,thinking_budget=0,reasoning_effort="none")
    assert requests==[]


def test_messages_json_schema_is_required_and_never_downgraded(monkeypatch):
    requests = _client_transport(monkeypatch)
    client = NInferMessagesTextClient(base_url="http://localhost:8001/v1",model="chat")
    bad = [{"type":"json_object"}, {"type":"json_schema","schema":"not a schema"},
           {"type":"json_schema","schema":{"type":"object"},"unexpected":True}]
    for fmt in bad:
        with pytest.raises(ValueError,match="explicit JSON Schema"):
            client.complete(messages=_messages(),max_tokens=512,thinking_budget=0,
                            reasoning_effort="none",response_format=fmt)
    assert requests==[]
    # With no response format explicitly requested, prior relaxed transport
    # retains its behavior; it must not CLAIM to have constrained the output.
    out=client.complete(messages=_messages(),max_tokens=512,thinking_budget=0,
                        reasoning_effort="none")
    assert "output_config" not in requests[-1][1]
    assert out["_client_request_diagnostics"]["response_format_sent"] is False



# Actual valid tiny PNGs generated with the standard library, not fixture
# filenames or arbitrary encoded text.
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


def test_messages_native_images_preserve_order_budget_schema_and_digest(monkeypatch):
    import hashlib
    from nvidia_transcribe.ninfer_messages_client import image_content_block
    requests = _client_transport(monkeypatch)
    red, blue = _png((255, 0, 0)), _png((0, 0, 255))
    parts = [{"type": "text", "text": "Frame A"}, image_content_block(red),
             {"type": "text", "text": "Frame B"}, image_content_block(blue)]
    messages = [{"role": "system", "content": "Inspect actual pixels"},
                {"role": "user", "content": parts}]
    prior = copy.deepcopy(messages)
    client = NInferMessagesTextClient(base_url="http://localhost:8001/v1", model="chat")
    result = client.complete(messages=messages, max_tokens=4096,
                             thinking_budget=2048, reasoning_effort="xhigh",
                             response_format=JSON_OBJECT_SCHEMA)
    url, body = requests[0]
    assert url.endswith("/v1/messages")
    assert body["system"] == "Inspect actual pixels"
    assert body["messages"] == [messages[1]]
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 2048}
    assert body["output_config"]["format"] == JSON_OBJECT_SCHEMA
    assert messages == prior
    diag = result["_client_request_diagnostics"]
    assert diag["input_image_count"] == 2
    assert [x["sha256"] for x in diag["input_images"]] == [
        hashlib.sha256(red).hexdigest(), hashlib.sha256(blue).hexdigest()]
    assert [x["block_index"] for x in diag["input_images"]] == [1, 3]
    assert "data" not in json.dumps(diag)
    assert len(requests) == 1


@pytest.mark.parametrize("role,content", [
    ("user", []),
    ("system", [{"type":"text","text":"system block"}]),
    ("assistant", [{"type":"text","text":"assistant block"}]),
    ("user", [{"type":"image","source":{"type":"url","url":"https://example.org/a.png"}}]),
    ("user", [{"type":"image","source":{"type":"base64","media_type":"image/png","data":"!!!"}}]),
    ("user", [{"type":"image","source":{"type":"base64","media_type":"image/png","data":"YWJj"}}]),
    ("user", [{"type":"text","text":123}]),
    ("user", [{"type":"tool_use","name":"unknown"}]),
])
def test_messages_reject_unsupported_image_inputs_before_network(monkeypatch, role, content):
    requests = _client_transport(monkeypatch)
    client = NInferMessagesTextClient(base_url="http://localhost:8001/v1", model="chat")
    with pytest.raises(ValueError):
        client.complete(messages=[{"role":role,"content":content}],
                        max_tokens=512, thinking_budget=0, reasoning_effort="none")
    assert requests == []


def test_messages_image_budget_and_http_failure_have_no_fallback(monkeypatch):
    from nvidia_transcribe.ninfer_messages_client import image_content_block
    import nvidia_transcribe.ninfer_messages_client as mod
    requests = _client_transport(monkeypatch, responses=[Reply(400, {"error":"vision_disabled"})])
    client = NInferMessagesTextClient(base_url="http://localhost:8001/v1", model="chat")
    block = image_content_block(_png((5, 20, 60)))
    kw = {"max_tokens":512,"thinking_budget":0,"reasoning_effort":"none"}
    monkeypatch.setattr(mod, "_MAX_IMAGES", 1)
    with pytest.raises(ValueError, match="bounded media budget"):
        client.complete(messages=[{"role":"user","content":[block,block]}], **kw)
    assert requests == []
    with pytest.raises(RuntimeError, match="vision_disabled"):
        client.complete(messages=[{"role":"user","content":[block]}], **kw)
    assert len(requests) == 1
    assert requests[0][1]["messages"][0]["content"] == [block]



def test_explicit_output_exhaustion_retries_once_with_more_completion_headroom(monkeypatch):
    requests=_client_transport(monkeypatch,responses=[
        Reply(body=_finished_response(reason="max_tokens")),
        Reply(body=_finished_response())])
    client=NInferMessagesTextClient(base_url="http://localhost:8001/v1",model="chat")
    reply=client.complete(messages=_messages(),max_tokens=8192,retry_max_tokens=16384,
                          thinking_budget=2048,reasoning_effort="xhigh",
                          response_format=JSON_OBJECT_SCHEMA,strict_reasoning_effort=True)
    first,second=[body for _,body in requests]
    assert first["max_tokens"]==8192 and second["max_tokens"]==16384
    assert {k:v for k,v in first.items() if k!="max_tokens"}=={
            k:v for k,v in second.items() if k!="max_tokens"}
    assert reply["choices"][0]["finish_reason"]=="stop"
    attempts=reply["_client_request_diagnostics"]["completion_attempts"]
    assert [a["stop_reason"] for a in attempts]==["max_tokens","end_turn"]
    assert [a["max_tokens"] for a in attempts]==[8192,16384]


def test_retry_exhaustion_and_context_overflow_do_not_claim_completion(monkeypatch):
    requests=_client_transport(monkeypatch,responses=[
        Reply(body=_finished_response(reason="max_tokens")),
        Reply(body=_finished_response(reason="max_tokens")),
        Reply(body=_finished_response(reason="model_context_window_exceeded"))])
    client=NInferMessagesTextClient(base_url="http://localhost:8001/v1",model="chat")
    kw=dict(messages=_messages(),max_tokens=8192,retry_max_tokens=16384,
            thinking_budget=2048,reasoning_effort="xhigh")
    out=client.complete(**kw)
    assert out["choices"][0]["finish_reason"]=="length"
    assert len(out["_client_request_diagnostics"]["completion_attempts"])==2
    out=client.complete(**kw)
    assert out["choices"][0]["finish_reason"]=="length"
    assert out["_client_request_diagnostics"]["native_stop_reason"]=="model_context_window_exceeded"
    assert len(requests)==3


def test_retry_never_repeats_http_error(monkeypatch):
    requests=_client_transport(monkeypatch,responses=[Reply(400,{"error":"invalid schema"})])
    client=NInferMessagesTextClient(base_url="http://localhost:8001/v1",model="chat")
    with pytest.raises(RuntimeError,match="HTTP 400"):
        client.complete(messages=_messages(),max_tokens=8192,retry_max_tokens=16384,
                        thinking_budget=2048,reasoning_effort="xhigh")
    assert len(requests)==1



def test_comparator_whitespace_loop_suppresses_identical_larger_retry(monkeypatch):
    answer = _finished_response(reason="max_tokens")
    answer["content"][-1]["text"] = '{"decision":"proposal"' + "\n " * 4096
    requests = _client_transport(monkeypatch, responses=[Reply(body=answer)])
    client = NInferMessagesTextClient(base_url="http://localhost:8001/v1", model="chat")
    reply = client.complete(messages=_messages(), max_tokens=8192, retry_max_tokens=16384,
                            thinking_budget=1024, reasoning_effort="xhigh",
                            response_format=JSON_OBJECT_SCHEMA, stop_on_whitespace_loop=True)
    assert len(requests) == 1
    assert reply["choices"][0]["finish_reason"] == "length"
    assert reply["_client_request_diagnostics"]["native_stop_reason"] == "max_tokens"
    assert reply["_client_request_diagnostics"]["completion_attempts"][0]["retry_suppressed_reason"] == "runaway_output_whitespace"



def test_messages_preserves_native_input_token_usage(monkeypatch):
    response = _finished_response()
    response["usage"]["input_tokens"] = 1234
    _client_transport(monkeypatch, responses=[Reply(body=response)])
    result = NInferMessagesTextClient(base_url="http://localhost:8001/v1", model="chat").complete(
        messages=_messages(), max_tokens=1792, thinking_budget=1024, reasoning_effort="xhigh")
    assert result["usage"]["prompt_tokens"] == 1234
    attempt, = result["_client_request_diagnostics"]["completion_attempts"]
    assert attempt["usage"] == response["usage"]


def test_selected_qwen4_lifecycle_requires_messages_and_owned_guard(tmp_path, monkeypatch):
    """The selected adapter must not acquire or use a generic chat endpoint."""
    import nvidia_transcribe.ninfer_messages_client as mod
    events = []

    def guard():
        events.append("guard")

    class Fake:
        def __init__(self, **kwargs):
            assert kwargs["owned_local_model"] is True
            assert kwargs["owner_guard"] is guard
            assert kwargs["base_url"] == "http://127.0.0.1:8001/v1"
            events.append("init")

        def complete(self, **kwargs):
            events.append("complete")
            return {"choices": [{"message": {"content": "{}"}}]}

    class Manager:
        @contextmanager
        def endpoint(self, resource, *, qwen_snapshot):
            assert qwen_snapshot.context_limit == 262144
            assert qwen_snapshot.binding == resource.fingerprint()
            events.append("enter")
            try:
                yield guard
            finally:
                events.append("exit")

    monkeypatch.setattr(mod, "NInferMessagesTextClient", Fake)
    from test_qwen4_rolling import installation
    resource, _, _, _ = installation(tmp_path)
    with pytest.raises(ValueError, match="requires native Messages"):
        with managed_text_client(Manager(), resource, wire_protocol="openai_chat"):
            pytest.fail("Selected Qwen4 cannot use generic chat")
    assert events == []
    with managed_text_client(Manager(), resource, wire_protocol="ninfer_messages") as client:
        assert events == []
        client.complete(messages=_messages(), max_tokens=1792, thinking_budget=1024)
    assert events == ["enter", "init", "guard", "complete", "guard", "exit"]


def test_selected_context_admission_and_native_usage(monkeypatch):
    answer = _finished_response()
    answer["usage"]["input_tokens"] = 1234
    requests = _client_transport(monkeypatch, responses=[Reply(body=answer)])
    client = NInferMessagesTextClient(base_url="http://127.0.0.1:8001/v1",
        model="chat", owned_local_model=True, owner_guard=lambda: None, context_limit=16384)
    with pytest.raises(ValueError, match="capacity admission"):
        client.complete(messages=_messages(), max_tokens=16384,
                        thinking_budget=1024, reasoning_effort="low")
    assert requests == []
    result = client.complete(messages=_messages(), max_tokens=2048,
                             thinking_budget=1024, reasoning_effort="low")
    attempt, = result["_client_request_diagnostics"]["completion_attempts"]
    assert attempt["declared_context_limit"] == 16384
    assert attempt["text_wire_proxy"] + attempt["max_tokens"] <= 16384
    assert attempt["usage"]["input_tokens"] == 1234
    assert requests[0][1]["output_config"]["effort"] == "low"


def test_selected_context_rejects_native_envelope_violation(monkeypatch):
    answer = _finished_response()
    answer["usage"]["input_tokens"] = 15000
    requests = _client_transport(monkeypatch, responses=[Reply(body=answer)])
    client = NInferMessagesTextClient(base_url="http://127.0.0.1:8001/v1",
        model="chat", context_limit=16384)
    with pytest.raises(ValueError, match="Native usage violates"):
        client.complete(messages=_messages(), max_tokens=2048,
                        thinking_budget=1024, reasoning_effort="low")
    assert len(requests) == 1

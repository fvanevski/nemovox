"""CPU-only regression tests for the Phase A evidence producer."""
import json
from pathlib import Path
import pytest
from scripts import qualify_basalt_protocol as p


def test_template_preserves_host_reference(tmp_path):
    pack=tmp_path/"existing.basalt"
    pack.write_bytes(b"synthetic")
    cfg=p.config_for(pack,18081)
    assert cfg["engine"]["ple-io"]=="direct"
    assert cfg["engine"]["spec"]==8
    assert cfg["engine"]["conversation-cache-disk-mib"]==0
    assert cfg["models"][0]["model"]==str(pack)
    assert cfg["models"][0]["fit-max-tokens"] is False
    assert cfg["models"][0]["temperature"]==0
    assert cfg["server"]["host"]=="127.0.0.1"
    assert cfg["server"]["totals-file"]=="off"
    with pytest.raises(ValueError):p.config_for(pack,8001)


def test_nested_schema_and_duplicate_field_fail_closed():
    schema=p.proposal_schema()
    good={"reviews":[{"utterance_id":p.OWNER,"corrected_text":"The book is on the table.",
                     "reason":"synthetic","discourse_terms":[],
                     "evidence_request":{"kind":"none","reference_id":"","question":"",
                                         "reason":"none","focus":"none"}}]}
    p.check_schema(good,schema)
    good["reviews"][0]["evidence_request"]["focus"]="scene"
    with pytest.raises(ValueError):p.check_schema(good,schema)
    with pytest.raises(ValueError):json.loads('{"x":1,"x":2}',object_pairs_hook=p.unique)


def test_budget_and_wire_schema_are_explicit():
    for api in ("messages","chat"):
        for name,schema,prompt,budget,cap,_ in p.cases():
            r=p.build_request(api,name,schema,prompt,budget,cap)
            assert r["max_tokens"]==cap and r["temperature"]==0 and r["stream"] is False
            if api=="messages":
                assert r["output_config"]["format"]["schema"]==schema
                assert r["thinking"]==({"type":"disabled"} if budget is None else
                                      {"type":"enabled","budget_tokens":budget})
            else:
                assert r["response_format"]["json_schema"]["schema"]==schema
                if budget is None:assert r["enable_thinking"] is False
                else:assert r["reasoning_budget_tokens"]==budget


def messages_reply(stop="end_turn"):
    return {"id":"msg_test","type":"message","role":"assistant","model":"chat",
            "stop_reason":stop,"content":[{"type":"text","text":'{"label":"ok"}'}],
            "usage":{"input_tokens":10,"cache_read_input_tokens":90,"output_tokens":20}}


def test_messages_cached_prompt_and_missing_thinking():
    summary,_=p.normalize("messages",messages_reply())
    assert summary["prompt_tokens"]==100
    assert summary["cached_tokens"]==90
    assert summary["reported_thinking_tokens"] is None


def test_wire_stop_not_native_completion_and_truncation():
    schema=p.cases()[0][1]
    r=p.classify("messages","grammar",schema,"complete",200,messages_reply(),8192)
    assert r["result"]=="WIRE_AND_FIXTURE_VALID"
    assert r["native_terminal_proof"]=="REQUIRES_LOG_CORRELATION"
    with pytest.raises(ValueError):
        p.classify("messages","grammar",schema,"complete",200,messages_reply("max_tokens"),8192)
    r=p.classify("messages","truncation",schema,"incomplete",200,messages_reply("max_tokens"),256)
    assert r["result"]=="EXPECTED_TRUNCATION"


def test_context_failure_is_not_any_http_error():
    assert p.classify("messages","context-overflow",{},"reject",400,
                      {"error":"request exceeds context window"},262144)["result"]=="EXPECTED_CONTEXT_REJECTION"
    with pytest.raises(ValueError):
        p.classify("messages","context-overflow",{},"reject",400,{"error":"invalid field"},262144)


def test_prompt_reserve_capacity_is_checked():
    reply=messages_reply()
    reply["usage"]["input_tokens"]=262130
    reply["usage"]["cache_read_input_tokens"]=0
    reply["usage"]["output_tokens"]=1
    with pytest.raises(ValueError):
        p.classify("messages","grammar",p.cases()[0][1],"complete",200,reply,8192)

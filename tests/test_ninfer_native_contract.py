"""Successor native receipt contract; actual log extraction remains separate."""
from copy import deepcopy
import json

import pytest

from nvidia_transcribe.ninfer_native_contract import correlate_positive,NInferAttemptJournal


def fixture():
    answer={"type":"message","model":"chat","id":"msg_fixture","stop_reason":"end_turn",
            "usage":{"input_tokens":4077,"cache_read_input_tokens":1308,"output_tokens":4525,
                     "output_tokens_details":{"thinking_tokens":1047}}}
    log={"response_id":"msg_fixture","http_request_id":"req_fixture","requested_output_tokens":8192,
         "requested_output_tokens_source":"client","thinking_budget_request":1024,"thinking_budget_result":1024,
         "requested_reasoning_effort":"xhigh","enable_thinking":True,"sampling":{"temperature":0.0},
         "prompt_tokens":5385,"prefix_cache_hit_tokens":1308,"completion_tokens":4525,
         "model_thinking_tokens":1024,"thinking_control_tokens":23,"thinking_control_applied":True,
         "computed_prefill_tokens":4077,"finish_reason":"stop_token",
         "constraint":{"complete":True,"terminated":True}}
    return answer,log


def correlate(a,b,**kwargs):
    return correlate_positive(answer=a,log=b,cap=8192,budget=1024,effort="xhigh",
                              context_limit=262144,**kwargs)


def test_cached_input_additive_and_reasoning_accounting_not_quality():
    a,b=fixture()
    r=correlate(a,b)
    assert r["prompt_tokens"]==5385
    assert r["cached_prompt_tokens"]==1308 and r["uncached_prompt_tokens"]==4077
    assert r["model_thinking_tokens"]==1024 and r["reported_thinking_tokens"]==1047
    assert r["application_validity_assessed"] is False


@pytest.mark.parametrize("key,value,code",[
    ("response_id","different","response_identity"),("thinking_budget_result",16384,"effective_controls"),
    ("requested_output_tokens_source","default","effective_controls"),
    ("prefix_cache_hit_tokens",0,"usage_correlation"),("model_thinking_tokens",1025,"thinking_correlation"),
    ("thinking_control_tokens",0,"thinking_correlation"),("completion_tokens",4000,"usage_correlation"),
    ("requested_reasoning_effort","high","effective_controls"),
])
def test_native_log_mismatch_fails_closed(key,value,code):
    a,b=fixture()
    b[key]=value
    with pytest.raises(ValueError,match=code):
        correlate(a,b)


def test_budget_request_is_not_observed_consumption():
    a,b=fixture()
    a["usage"]["output_tokens_details"]["thinking_tokens"]=83
    b.update(model_thinking_tokens=60,thinking_control_tokens=23,thinking_control_applied=False)
    assert correlate(a,b)["model_thinking_tokens"]==60


def test_known_terminal_can_be_structurally_invalid():
    a,b=fixture()
    b["constraint"]["complete"]=False
    r=correlate(a,b)
    assert not r["constraint_complete"] and not r["application_validity_assessed"]


def test_missing_cache_count_not_silently_filled():
    a,b=fixture()
    del a["usage"]["cache_read_input_tokens"]
    with pytest.raises(ValueError,match="native_usage"):
        correlate(a,b)


def intent():
    return dict(session_id="owned_unit",client_request_id="local_request",request_sha256="a"*64,cap=8192)


def terminal():
    return dict(session_id="owned_unit",client_request_id="local_request",request_sha256="a"*64,max_tokens=8192,
                response_id="msg_fixture",http_request_id="req_fixture",response_sha256="b"*64,
                native_log_sha256="c"*64,stop_reason="end_turn")


def test_durable_intent_survives_restart_and_only_correlated_terminal_clears(tmp_path):
    j=NInferAttemptJournal(tmp_path/"review.json")
    token=j.begin(**intent())
    with pytest.raises(ValueError,match="unresolved"):
        NInferAttemptJournal(tmp_path/"review.json").check_clear()
    with pytest.raises(ValueError,match="terminal_intent"):
        j.finish(token,{**terminal(),"response_sha256":"wrong"})
    assert j.pending.is_file() and not j.terminal.exists()
    j.finish(token,terminal())
    assert not j.pending.exists()
    assert json.loads(j.terminal.read_text())["receipt"]["native_log_sha256"]=="c"*64
    j.check_clear()


def test_retired_basalt_pending_blocks_transition(tmp_path):
    j=NInferAttemptJournal(tmp_path/"review.json")
    j.retired_pending.write_text("unresolved original")
    with pytest.raises(ValueError,match="unresolved"):
        j.begin(**intent())
    assert j.retired_pending.read_text()=="unresolved original" and not j.pending.exists()


def test_intent_replacement_or_content_drift_blocks(tmp_path):
    j=NInferAttemptJournal(tmp_path/"review.json")
    token=j.begin(**intent())
    j.pending.write_text("changed")
    with pytest.raises(ValueError,match="intent_drift"):
        j.finish(token,terminal())
    assert j.pending.exists() and not j.terminal.exists()

def error_terminal():
    return {k:v for k,v in terminal().items() if k not in ("stop_reason","response_id")} | {
        "outcome":"verified_error", "http_status":500,"error_type":"api_error",
        "error_code":"grammar_rejected","reserved_response_id":"msg_fixture",
        "server_instance_id":"server_fixture","native_request_id":1,"engine_request_id":2,
        "native_start_sha256":"d"*64,"error_message_sha256":__import__("hashlib").sha256(
            b"selected token violates the request grammar").hexdigest(),"runtime_identity":"f"*64,
        "application_validity_assessed":False,"usage":None}

def test_error_journal_preserves_prior_success_and_recovery_budget_across_restart(tmp_path):
    j=NInferAttemptJournal(tmp_path/"review.json")
    first=j.begin(**intent());j.finish(first,terminal())
    before=j.terminal.read_bytes()
    second_intent={**intent(),"client_request_id":"local_error"}
    second=j.begin(**second_intent)
    receipt={**error_terminal(),"client_request_id":"local_error"}
    with pytest.raises(ValueError,match="terminal_intent"):
        j.finish_error(second,{**receipt,"request_sha256":"0"*64})
    assert j.pending.exists()
    j.finish_error(second,receipt)
    assert not j.pending.exists() and j.terminal.read_bytes()==before
    restarted=NInferAttemptJournal(tmp_path/"review.json")
    assert restarted.reserve_error_recovery(receipt)
    assert not NInferAttemptJournal(tmp_path/"review.json").reserve_error_recovery(receipt)
    assert restarted.recovery.exists()
    assert json.loads(restarted._error_path("local_error").read_bytes())["receipt"]==receipt
    with pytest.raises(ValueError,match="receipt_mismatch"):
        restarted.reserve_error_recovery({**receipt,"response_sha256":"9"*64})

def test_error_journal_interrupted_receipt_write_never_clears_pending(tmp_path,monkeypatch):
    j=NInferAttemptJournal(tmp_path/"review.json")
    token=j.begin(**intent())
    original=j._write_new
    def fail_after_write(path,document):
        original(path,document)
        raise OSError("simulated failure after durable error write")
    monkeypatch.setattr(j,"_write_new",fail_after_write)
    with pytest.raises(OSError):j.finish_error(token,error_terminal())
    assert j.pending.exists()
    with pytest.raises(ValueError,match="unresolved"):
        NInferAttemptJournal(tmp_path/"review.json").reserve_error_recovery(error_terminal())

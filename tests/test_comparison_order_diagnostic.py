"""Deterministic contracts for the exposed-only comparator diagnostic."""
from copy import deepcopy
import json

import pytest

from nvidia_transcribe import basalt_messages_client as native
from scripts.comparison_order_diagnostic import (
    CAP, BUDGET, EFFORT, build_schedule, historical_wire_identity,
    wire_bytes, evaluate_response, same_json,
)
from scripts.semantic_evidence import comparison_order_arms
from test_comparison_order_preparation import mixed_request
from test_comparator_ownership_experiment import reply
from review_fakes import assessment


def arms():
    request = mixed_request()
    _, a, b, _ = comparison_order_arms(request)
    request["diagnostics"] = {"protocol":"basalt_anthropic_messages",
        "completion_attempts":[{"max_tokens":CAP,"thinking_budget_sent":BUDGET,
        "reasoning_effort_sent":EFFORT,"stop_reason":"end_turn","response_format_sent":True,
        "request_sha256":native.sha(wire_bytes(a))}]}
    return request, a, b


def test_reconstructs_actual_wire_digest_not_sorted_checkpoint_identity():
    request, a, b = arms()
    assert historical_wire_identity(a, request) == native.sha(wire_bytes(a))
    assert wire_bytes(a) != wire_bytes(b)
    with pytest.raises(ValueError, match="HTTP request digest mismatch"):
        historical_wire_identity(b, request)


@pytest.mark.parametrize("field,value", [("max_tokens",4096),("thinking_budget_sent",2048),
                                         ("stop_reason","max_tokens"),("response_format_sent",False)])
def test_historical_controls_fail_closed(field,value):
    request,a,_=arms()
    request["diagnostics"]["completion_attempts"][0][field]=value
    with pytest.raises(ValueError,match="controls mismatch"):
        historical_wire_identity(a,request)


def test_schedule_counterbalances_pairs_and_does_not_change_payloads():
    _,a,b=arms()
    item={"language":"fr","request_sha256":"fixture","state":"matched_order_contrast",
          "control":a,"candidate":b,"A_wire_sha256":native.sha(wire_bytes(a)),
          "B_wire_sha256":native.sha(wire_bytes(b)),"owners":3}
    other={**item,"language":"ja","request_sha256":"other"}
    schedule=build_schedule([item,other])
    assert [s["arm"] for s in schedule]==["A","B","B","A"]
    assert [s["sequence"] for s in schedule]==[1,2,3,4]
    assert all(native.sha(wire_bytes(s["input"]))==s["wire_sha256"] for s in schedule)
    assert not same_json({"a":1,"b":2},{"b":2,"a":1})


def response_fixture(arm):
    from nvidia_transcribe.review_execution import comparison_ownership
    aliases,_,_=comparison_ownership(json.loads(arm["messages"][-1]["content"]),arm["schema"])
    body=b"test-native-body"
    r=reply(json.dumps({"decisions":{key:assessment("proposal","A fixture reason") for key in aliases}}))
    r["_client_request_diagnostics"]={"protocol":"basalt_anthropic_messages","completion_attempts":[
        {"max_tokens":CAP,"thinking_budget_sent":BUDGET,"reasoning_effort_sent":EFFORT,
         "response_format_sent":True,"request_sha256":native.sha(wire_bytes(arm)),
         "response_sha256":native.sha(body)}]}
    return r,body,{"input":arm,"wire_sha256":native.sha(wire_bytes(arm))}


def test_response_is_mapped_using_actual_treatment_keys():
    _,_,b=arms()
    r,body,task=response_fixture(b)
    result=evaluate_response(r,task,body)
    assert result["state"]=="complete"
    assert result["aliases"]["d01"].startswith("passage:")
    assert result["decoded"][result["aliases"]["d01"]]["choice"]=="proposal"
    with pytest.raises(ValueError,match="identity or controls"):
        evaluate_response(r,task,b"altered")
    invalid=deepcopy(r)
    invalid["choices"][0]["finish_reason"]="length"
    terminal=evaluate_response(invalid,task,body)
    assert terminal["state"]=="invalid_terminal" and terminal["decoded"]=={}
    duplicate=deepcopy(r)
    duplicate["_client_request_diagnostics"]["completion_attempts"]*=2
    with pytest.raises(ValueError,match="one positively"):
        evaluate_response(duplicate,task,body)

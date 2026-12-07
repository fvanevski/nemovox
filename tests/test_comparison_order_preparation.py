"""Offline matched-order treatment; never a model-quality assertion."""
from copy import deepcopy
import json

import pytest

from nvidia_transcribe import review_execution as execution
from nvidia_transcribe.recording_context import digest
from scripts.semantic_evidence import comparison_order_arms, prepare_comparison_order
from test_semantic_evaluation import comparison_fixture
from test_comparator_ownership_experiment import fixture, reply
from review_fakes import assessment


def mixed_request(*, aligned=False):
    messages, raw, ids = fixture()
    # Move the atomic block before the singleton owners while retaining its
    # complete constituent order and the original read-only context row.
    raw["complete_target_passage"] = raw["complete_target_passage"][3:] + raw["complete_target_passage"][:3]
    messages[-1]["content"] = json.dumps(raw)
    ordered_ids = [ids[2], *ids[:2]] if aligned else ids
    projected, aliases, schema = execution.comparison_messages(messages, ordered_ids)
    response = reply(json.dumps({"decisions": {k: assessment("proposal", "For " + k)
                                               for k in reversed(aliases)}}))["choices"]
    return {"stage": "comparison", "messages": projected, "schema": schema,
            "response": response, "diagnostics": {}, "transport_error": None}


def test_order_only_arm_preserves_schema_and_every_non_key_value():
    request = mixed_request()
    snapshot = deepcopy(request)
    order, control, candidate, old = comparison_order_arms(request)
    assert request == snapshot
    assert order["schema_property_keys"] == ["d01", "d02", "d03"]
    assert order["passage_keys"] == ["d03", "d01", "d02"]
    assert order["response_keys"] == ["d03", "d02", "d01"]
    assert not order["schema_passage_agree"]
    assert candidate["schema"] == control["schema"] == request["schema"]
    assert candidate["messages"][:-1] == control["messages"][:-1]
    cp = json.loads(control["messages"][-1]["content"])
    bp = json.loads(candidate["messages"][-1]["content"])
    a, rows, members = execution.comparison_ownership(cp, control["schema"])
    b, new_rows, new_members = execution.comparison_ownership(bp, candidate["schema"])
    assert list(b) == list(control["schema"]["properties"]["decisions"]["required"])
    assert list(b.values()) == order["passage_owners"]
    assert new_rows == rows and new_members == members
    assert a["d03"] == b["d01"]
    assert old[a["d03"]]["reason"] == "For d03"
    for original, changed in zip(cp["ordered_passage"], bp["ordered_passage"]):
        if "key" in original:
            changed["key"] = original["key"]
    assert cp == bp


def test_aligned_negative_geometry_control_is_byte_identical():
    order, a, b, _ = comparison_order_arms(mixed_request(aligned=True))
    assert order["schema_passage_agree"]
    assert a == b


def test_schema_property_order_not_authenticated_by_canonical_digest():
    request = mixed_request()
    changed = deepcopy(request)
    decisions = changed["schema"]["properties"]["decisions"]
    decisions["properties"] = dict(reversed(list(decisions["properties"].items())))
    assert digest(request) == digest(changed)
    order, _, b, _ = comparison_order_arms(changed)
    assert not order["schema_property_required_agree"]
    assert b is None


@pytest.mark.parametrize("defect", ["transport", "bad_stage", "duplicate_response", "bad_owner"])
def test_invalid_retained_request_is_not_an_arm(defect):
    request = mixed_request()
    if defect == "transport":
        request["transport_error"] = {"reason": "unavailable"}
    elif defect == "bad_stage":
        request["stage"] = "proposal"
    elif defect == "duplicate_response":
        request["response"][0]["message"]["content"] = '{"decisions":{"d01":{},"d01":{}}}'
    else:
        data = json.loads(request["messages"][-1]["content"])
        data["ordered_passage"][0]["key"] = "d99"
        request["messages"][-1]["content"] = json.dumps(data)
    with pytest.raises(ValueError):
        comparison_order_arms(request)


def test_prepare_uses_final_binding_and_separates_reference_material():
    contract, checkpoint = comparison_fixture(True)
    contract.update(source_language="zh", translation_review={"review_policy":{"wire_protocol":"basalt_messages"}})
    ref, = checkpoint["records"]["batch"]["record"]["requests"]
    audit, arms, cases = prepare_comparison_order(contract, checkpoint, [ref])
    assert audit["requests"][0]["state"] == "aligned_control"
    assert not arms["execution_authorized"] and not arms["production_admission"]
    assert len(cases["cases"]) == 1
    assert "historical_decisions" not in json.dumps(arms)
    assert "findings" not in cases["cases"][0]
    assert "case_mapping" not in cases
    with pytest.raises(ValueError, match="distinct"):
        prepare_comparison_order(contract, checkpoint, [ref, ref])
    wrong = deepcopy(checkpoint)
    wrong["records"]["batch"]["record"]["requests"][ref]["response"] = []
    with pytest.raises(ValueError, match="digest mismatch"):
        prepare_comparison_order(contract, wrong, [ref])
    changed = deepcopy(contract)
    changed["utterances"][0]["source_start"] = 99
    with pytest.raises(ValueError, match="speaker/timing binding"):
        prepare_comparison_order(changed, checkpoint, [ref])

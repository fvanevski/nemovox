"""#120 B2/B3: comparative contrast guidance and receipt-bound adequate-proposal preference."""
import json

import pytest

from nvidia_transcribe import review_execution as execution
from nvidia_transcribe.corrective_realization import ADMISSION_GUIDANCE, reduce_candidate_assessment
from nvidia_transcribe.physical_authority import reduce_assessment


def owned(o, p):
    return {"original": {"status": o, "basis": "source event-00001"},
            "proposal": {"status": p, "basis": "source event-00001"}}


def finding(o, p, materiality="consequential", dimension="meaning", criterion="roles"):
    return {"dimension": dimension, "criterion": criterion, "source_basis": "event-00001 source",
            "original": o, "proposal": p, "materiality": materiality}


def candidate(o, p, findings):
    return {"owned_meaning": owned(o, p), "findings": findings, "reason": "Specific contrast."}


def test_tie_prefers_adequate_proposal_only_when_declared():
    item = candidate("supported", "supported", [finding("supported", "supported")])
    assert reduce_candidate_assessment(item, None)["choice"] == "original"
    tied = reduce_candidate_assessment(item, None, prefer_adequate_proposal=True)
    assert (tied["choice"], tied["selection_authority"]) == ("proposal", "adequate_proposal")
    empty = reduce_candidate_assessment(candidate("supported", "supported", []), None, prefer_adequate_proposal=True)
    assert empty["choice"] == "proposal"


@pytest.mark.parametrize("item", [
    candidate("supported", "supported", [finding("supported", "deficient", "minor", "readability", "grammar")]),
    candidate("supported", "supported", [finding("supported", "uncertain", "minor")]),
    candidate("supported", "deficient", []),
    candidate("supported", "uncertain", []),
    candidate("deficient", "deficient", []),
    candidate("uncertain", "supported", [finding("uncertain", "supported", "minor")]),
])
def test_tie_never_admits_any_worsening_or_unestablished_adequacy(item):
    decision = reduce_candidate_assessment(item, None, prefer_adequate_proposal=True)
    assert decision["selection_authority"] != "adequate_proposal"


def test_tie_never_overrides_measured_scope():
    item = candidate("supported", "supported", [])
    measurement = {"schema": "allocation-physical-unavailable/v1"}
    with pytest.raises(Exception):
        reduce_candidate_assessment(item, measurement, prefer_adequate_proposal=True)


def test_ordinary_reducer_shares_the_rule():
    item = {"allocation_adequacy": owned("supported", "supported"),
            "findings": [finding("supported", "supported")], "reason": "Specific contrast."}
    assert reduce_assessment(item, None)["choice"] == "original"
    tied = reduce_assessment(item, None, prefer_adequate_proposal=True)
    assert (tied["choice"], tied["selection_authority"]) == ("proposal", "adequate_proposal")
    worse = {**item, "findings": [finding("supported", "deficient", "minor", "readability", "flow")]}
    assert reduce_assessment(worse, None, prefer_adequate_proposal=True)["choice"] == "original"


def test_contrast_guidance_reaches_both_comparison_prompts():
    assert execution.CONTRAST_GUIDANCE in ADMISSION_GUIDANCE
    assert execution.CONTRAST_GUIDANCE in execution.CURRENT_FINDINGS_BINDING
    for term in ("addressee", "in-world", "rank", "technique", "wording a viewer would understand"):
        assert term in execution.CONTRAST_GUIDANCE


def test_preference_is_bound_to_the_request_receipt():
    from test_comparator_ownership_experiment import fixture
    messages, raw, ids = fixture()
    projected, aliases, schema = execution.comparison_messages(messages, ids, candidate_admission=True)
    payload = json.loads(projected[-1]["content"])
    assert payload["selection_policy"] == execution.SELECTION_POLICY
    assert ADMISSION_GUIDANCE in projected[0]["content"]
    body = {"decisions": {k: {"owned_meaning": owned("supported", "supported"), "findings": [],
                              "reason": "Equivalent meaning."} for k in aliases}}
    reply = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(body)}}]}
    current = execution.keyed_decisions(reply, aliases, schema=schema, payload=payload)
    assert {d["choice"] for d in current.values()} == {"proposal"}
    legacy = dict(payload); legacy.pop("selection_policy")
    historical = execution.keyed_decisions(reply, aliases, schema=schema, payload=legacy)
    assert {d["choice"] for d in historical.values()} == {"original"}

"""#120 R: receipt-bound selection of a less deficient proposal over deficient primary MT."""
import json

import pytest

from nvidia_transcribe import review_execution as execution
from nvidia_transcribe.corrective_realization import reduce_candidate_assessment
from test_issue120_adequate_tie import candidate, finding, owned


def test_less_deficient_proposal_selected_only_when_declared():
    item = candidate("deficient", "uncertain", [finding("deficient", "uncertain")])
    assert reduce_candidate_assessment(item, None)["choice"] == "original"
    assert reduce_candidate_assessment(item, None, prefer_adequate_proposal=True)["choice"] == "original"
    selected = reduce_candidate_assessment(item, None, less_deficient_proposal=True)
    assert (selected["choice"], selected["selection_authority"]) == ("proposal", "less_deficient_proposal")
    # The residual uncertainty of the selected proposal stays explicit.
    assert selected["meaning_dispositions"] == {"original": "deficient", "proposal": "uncertain"}


@pytest.mark.parametrize("item", [
    # no consequential defect of primary
    candidate("deficient", "uncertain", []),
    candidate("deficient", "uncertain", [finding("deficient", "uncertain", "minor")]),
    # any finding where the proposal is worse, of any materiality
    candidate("deficient", "uncertain", [finding("deficient", "uncertain"),
                                         finding("supported", "uncertain", "minor", "readability", "flow")]),
    candidate("deficient", "uncertain", [finding("deficient", "uncertain"),
                                         finding("uncertain", "deficient", "minor", criterion="tone")]),
    # other disposition pairs keep their existing rules
    candidate("deficient", "deficient", [finding("deficient", "deficient")]),
    candidate("uncertain", "uncertain", [finding("uncertain", "uncertain")]),
    candidate("uncertain", "deficient", [finding("uncertain", "deficient")]),
])
def test_rule_needs_exact_dispositions_a_primary_defect_and_no_worsening(item):
    decision = reduce_candidate_assessment(item, None, less_deficient_proposal=True)
    assert decision["selection_authority"] != "less_deficient_proposal"


def test_existing_gain_authority_is_unchanged():
    item = candidate("deficient", "supported", [finding("deficient", "supported")])
    decision = reduce_candidate_assessment(item, None, less_deficient_proposal=True)
    assert decision["selection_authority"] == "independent_meaning"


def test_rule_never_applies_in_measured_scope():
    item = candidate("deficient", "uncertain", [finding("deficient", "uncertain")])
    with pytest.raises(Exception):
        reduce_candidate_assessment(item, {"schema": "allocation-physical-unavailable/v1"},
                                    less_deficient_proposal=True)


def test_rule_is_bound_to_the_request_policy():
    from test_comparator_ownership_experiment import fixture
    messages, raw, ids = fixture()
    projected, aliases, schema = execution.comparison_messages(messages, ids, candidate_admission=True)
    payload = json.loads(projected[-1]["content"])
    assert execution.policy_features(payload) == {"adequate_tie", "consistent_incumbent", "less_deficient"}
    body = {"decisions": {k: {"owned_meaning": owned("deficient", "uncertain"),
                              "findings": [finding("deficient", "uncertain")],
                              "reason": "Primary misstates the event; proposal is closer."} for k in aliases}}
    reply = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(body)}}]}
    current = execution.keyed_decisions(reply, aliases, schema=schema, payload=payload)
    assert {d["selection_authority"] for d in current.values()} == {"less_deficient_proposal"}
    # A request produced under v1 replays under v1: B3/B4 without R.
    v1 = {**payload, "selection_policy": "adequate-proposal-consistent-incumbent/v1"}
    assert execution.policy_features(v1) == {"adequate_tie", "consistent_incumbent"}
    historical = execution.keyed_decisions(reply, aliases, schema=schema, payload=v1)
    assert {d["choice"] for d in historical.values()} == {"original"}
    # An alternate corrective assessment pair keeps its own rules.
    assert execution.policy_features(None) == frozenset()

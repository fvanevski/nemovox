"""An internally contradictory comparison is unresolved, never a promotion (#137 G5)."""
from nvidia_transcribe.corrective_realization import reduce_candidate_assessment
from nvidia_transcribe.physical_authority import reduce_assessment
from nvidia_transcribe.review_execution import consistency_conflicts


def adequacy(original, proposal):
    return {"original": {"status": original, "basis": "whole line"},
            "proposal": {"status": proposal, "basis": "whole line"}}


def finding(original, proposal, *, dimension="meaning", materiality="consequential", criterion="referent"):
    return {"dimension": dimension, "criterion": criterion, "source_basis": "event source",
            "original": original, "proposal": proposal, "materiality": materiality}


def typed(o, p, findings):
    return {"allocation_adequacy": adequacy(o, p), "findings": findings, "reason": "Diagnostic."}


def candidate(o, p, findings):
    return {"owned_meaning": adequacy(o, p), "findings": findings, "reason": "Diagnostic."}


def test_consistent_promotion_is_unchanged():
    d = reduce_assessment(typed("deficient", "supported", [finding("deficient", "supported")]), None)
    assert d["choice"] == "proposal" and "decision_consistency" not in d
    d = reduce_candidate_assessment(candidate("deficient", "supported", [finding("deficient", "supported")]), None)
    assert d["choice"] == "proposal" and "decision_consistency" not in d


def test_promotion_contradicting_declared_original_adequacy_is_withheld():
    # Findings say the original is deficient; its declared adequacy says supported.
    d = reduce_assessment(typed("supported", "supported", [finding("deficient", "supported")]), None)
    assert d["choice"] == "original" and d["selection_authority"] == "primary"
    assert d["decision_consistency"] == {"policy": "comparative-decision-consistency/v1", "status": "unresolved",
                                         "conflicts": ["original_adequacy_contradicts_findings"],
                                         "withheld_promotion": True}


def test_reversed_typed_order_is_unresolved():
    # Inverted roles: findings favour the proposal, typed adequacy favours the original.
    d = reduce_assessment(typed("supported", "deficient", [finding("deficient", "supported")]), None)
    assert d["choice"] == "original"
    assert "typed_order_contradicts_findings" in d["decision_consistency"]["conflicts"]


def test_retained_primary_records_the_contradiction_as_a_fallback():
    d = reduce_candidate_assessment(candidate("supported", "supported", [finding("supported", "deficient")]), None)
    assert d["choice"] == "original"
    assert d["decision_consistency"]["conflicts"] == ["proposal_adequacy_contradicts_findings"]
    assert d["decision_consistency"]["withheld_promotion"] is False


def test_minor_findings_readability_and_incomplete_findings_are_not_contradictions():
    assert consistency_conflicts(typed("supported", "supported",
        [finding("deficient", "supported", materiality="minor")])) == []
    assert consistency_conflicts(typed("supported", "supported",
        [finding("deficient", "supported", dimension="readability")])) == []
    # Declared deficient without a matching finding is incomplete coverage, not a contradiction.
    assert consistency_conflicts(typed("deficient", "supported", [])) == []
    # Mixed findings do not reverse a typed order.
    assert consistency_conflicts(typed("uncertain", "deficient", [
        finding("deficient", "supported", criterion="a"),
        finding("supported", "deficient", criterion="b", dimension="readability")])) == []


def test_adequate_tie_promotion_is_unaffected_by_reason_text():
    item = typed("supported", "supported", [finding("supported", "supported", materiality="minor")])
    item["reason"] = "Original is the more faithful of two adequate renderings."
    d = reduce_assessment(item, None, prefer_adequate_proposal=True)
    assert d["choice"] == "proposal" and d["selection_authority"] == "adequate_proposal"
    assert "decision_consistency" not in d

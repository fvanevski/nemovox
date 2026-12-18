"""Deferred native evidence and comparative decisions retain complete primary MT."""
import pytest

from nvidia_transcribe.subtitle_pipeline import validate_deferred_review


def test_mixed_deferred_stages_are_explicit_and_complete():
    rows=[
        {"id":"a","machine_translated_text":"A","translated_text":"A",
         "translation_review_status":"review_deferred_evidence_preserved_machine_translation"},
        {"id":"b","machine_translated_text":"B","translated_text":"B",
         "translation_review_status":"review_deferred_comparative_preserved_machine_translation"},
        {"id":"c","machine_translated_text":"C","translated_text":"Correct C",
         "translation_review_status":"corrected"}]
    report={"status":"completed_with_deferred_comparisons","reviewed":1,
            "deferred_comparison_ids":["b"],"supplementary_proposal_errors":[{"target_id":"a","reason":"incomplete"}]}
    validate_deferred_review(rows,report,{})
    with pytest.raises(RuntimeError):
        validate_deferred_review(rows,{**report,"supplementary_proposal_errors":[]},{})
    with pytest.raises(RuntimeError):
        validate_deferred_review([{**rows[0],"translated_text":"invented"},*rows[1:]],report,{})
    with pytest.raises(RuntimeError):
        validate_deferred_review(rows,report,{"errors":["translation failure"]})
    validate_deferred_review([rows[0],rows[2]],{**report,"status":"completed_with_deferred_evidence",
        "deferred_comparison_ids":[]},{})


def _budget_limited_row(uid, limit, comparison, *, nominated=True):
    request = {"kind": "visual", "reference_id": uid, "question": "Check caption", "focus": "caption"}
    row = {
        "id": uid,
        "source_text": "原文。",
        "machine_translated_text": "Original.",
        "translated_text": "Improved.",
        "translation_reviewed_text": "Improved.",
        "translation_review_status": "corrected",
        "translation_review_budget_limited": limit,
        "translation_review_comparison_request_sha256": "a" * 64,
        "translation_comparative_review": {**comparison, "utterance_id": uid},
        "translation_review_evidence_assessment": (
            {"target_id": uid, **request, "reason": "Need literal"}
            if nominated else
            {"target_id": uid, "kind": "none", "reference_id": "", "question": "", "focus": "none", "reason": "Ok"}
        ),
    }
    if nominated:
        row["translation_review_evidence"] = {
            "target_id": uid, "request": request, "provider": {"policy": "test"}, "status": "batch_budget_exhausted",
        }
    return row


@pytest.mark.parametrize("findings", [
    [{"dimension": "readability", "criterion": "Local smoothness", "source_basis": "Complete English",
      "materiality": "minor", "original": "deficient", "proposal": "supported"}],
    [],
])
def test_budget_limited_candidate_admission_receipt_validation(findings):
    from copy import deepcopy
    from nvidia_transcribe.corrective_realization import reduce_candidate_assessment

    limit = {"policy": "compare_initial_under_budget_limit", "target_ids": ["u1"], "exhausted_ids": ["u1"]}
    item = {
        "owned_meaning": {
            "original": {"status": "deficient", "basis": "Missing relation"},
            "proposal": {"status": "supported", "basis": "Complete supported relation"},
        },
        "findings": findings,
        "reason": "Proposal restores supported source relation.",
    }
    decision = reduce_candidate_assessment(item, None)
    assert decision["choice"] == "proposal" and decision["selection_authority"] == "independent_meaning"
    row = _budget_limited_row("u1", limit, decision)
    report = {"status": "completed", "budget_limited_groups": [limit]}
    validate_deferred_review([row], report, {})

    for mutator in (
        lambda r: r["translation_comparative_review"].update(selection_authority="measured_physical"),
        lambda r: r["translation_comparative_review"].update(physical_assessment={"protected_gain": True}),
        lambda r: r["translation_comparative_review"]["meaning_dispositions"].update(original="supported"),
        lambda r: r["translation_comparative_review"].update(assessment_pair={"original": {}, "proposal": {}}),
        lambda r: r.update(translation_review_corrective_realization={"status": "repair_admitted"}),
        lambda r: r["translation_comparative_review"]["findings"].append(
            {"dimension": "meaning", "criterion": "Material loss", "source_basis": "Source",
             "materiality": "consequential", "original": "supported", "proposal": "deficient"}
        ),
        lambda r: r["translation_comparative_review"].update(
            choice="original",
            selection_authority="primary",
            allocation_adequacy={
                "original": {"status": "supported", "basis": "Adequate"},
                "proposal": {"status": "supported", "basis": "Adequate"},
            },
            meaning_dispositions={"original": "supported", "proposal": "supported"},
            findings=[],
        ),
    ):
        bad = deepcopy(row)
        mutator(bad)
        with pytest.raises(RuntimeError, match="Invalid budget-limited review"):
            validate_deferred_review([bad], report, {})


def test_budget_limited_typed_adequacy_and_unknown_policy_validation():
    from copy import deepcopy
    from nvidia_transcribe.physical_authority import reduce_assessment

    limit = {"policy": "compare_initial_under_budget_limit", "target_ids": ["u1"], "exhausted_ids": ["u1"]}
    item = {
        "allocation_adequacy": {
            "original": {"status": "deficient", "basis": "Incomplete"},
            "proposal": {"status": "supported", "basis": "Complete"},
        },
        "findings": [{
            "dimension": "meaning", "criterion": "Relation", "source_basis": "Source",
            "materiality": "consequential", "original": "deficient", "proposal": "supported",
        }],
        "reason": "Restores relation.",
    }
    decision = reduce_assessment(item, None)
    row = _budget_limited_row("u1", limit, decision)
    report = {"status": "completed", "budget_limited_groups": [limit]}
    validate_deferred_review([row], report, {})

    tampered = deepcopy(row)
    tampered["translation_comparative_review"]["selection_authority"] = "measured_physical"
    with pytest.raises(RuntimeError, match="Invalid budget-limited review findings"):
        validate_deferred_review([tampered], report, {})

    unknown_policy = deepcopy(row)
    unknown_policy["translation_comparative_review"] = {
        "utterance_id": "u1", "selection_policy": "unknown_policy",
        "choice": "proposal", "findings": item["findings"], "reason": item["reason"],
    }
    with pytest.raises(RuntimeError, match="Invalid budget-limited review findings"):
        validate_deferred_review([unknown_policy], report, {})

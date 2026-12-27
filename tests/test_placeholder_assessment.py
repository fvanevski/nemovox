from __future__ import annotations

import json

import pytest

from nvidia_transcribe.review_execution import (
    MAX_REASON_TEXT,
    is_placeholder_assessment,
    is_placeholder_text,
    keyed_decisions,
    keyed_schema,
    settled_reason,
)
from nvidia_transcribe.translation_review import _native_proposals


def test_is_placeholder_assessment_catches_template_words_and_repeated_filler() -> None:
    assert is_placeholder_text("PLACEHOLDER")
    assert is_placeholder_text("  todo  ")
    assert is_placeholder_text("???")
    assert not is_placeholder_text("Uses 'terrestrial immortal' consistent with source.")

    # Exact S3 audit shape: PLACEHOLDER in both reason and evidence reason
    assert is_placeholder_assessment("PLACEHOLDER", "PLACEHOLDER")
    # Template word in primary reason alone
    assert is_placeholder_assessment("TBD", "Some basis")
    # Same short filler across every field
    assert is_placeholder_assessment("filler", "filler", "filler")
    # All fields are empty/n/a fillers
    assert is_placeholder_assessment("n/a", "N/A", "none")

    # Empirically verified valid shape: substantive reason + 'n/a' on one secondary basis MUST PASS
    assert not is_placeholder_assessment(
        "Original renders the spoken name exactly; proposal adds an unsupported title.",
        "Renders the spoken name exactly.",
        "n/a",
    )
    # Normal short reason with distinct substantive basis MUST PASS
    assert not is_placeholder_assessment("Fixes proper name.", "Matches source spelling.")


def test_native_proposals_withdraws_only_placeholder_line() -> None:
    targets = [
        {"utterance_id": "u1", "source_text": "剑强如陆地神仙", "machine_translation": "Strong as a terrestrial immortal."},
        {"utterance_id": "u2", "source_text": "你好", "machine_translation": "Hello there."},
    ]
    reply = {
        "choices": [{
            "finish_reason": "stop",
            "message": {
                "content": json.dumps({
                    "reviews": [
                        {
                            "utterance_id": "u1",
                            "corrected_text": "Strong as a 陆地神仙.",
                            "reason": "PLACEHOLDER",
                            "evidence_request": {
                                "kind": "none",
                                "reference_id": "",
                                "question": "",
                                "reason": "PLACEHOLDER",
                                "focus": "none",
                            },
                        },
                        {
                            "utterance_id": "u2",
                            "corrected_text": "Hello.",
                            "reason": "Concise greeting matching source.",
                        },
                    ]
                })
            },
        }]
    }
    entries = _native_proposals(reply, targets)
    # u1 withdrawn due to placeholder_assessment, preserving primary MT
    assert entries["u1"]["changed"] is False
    assert entries["u1"]["corrected_text"] == "Strong as a terrestrial immortal."
    assert entries["u1"]["withdrawn_proposal"]["reason"] == "placeholder_assessment"
    # u2 in the same batch stays completely admissible
    assert entries["u2"]["changed"] is True
    assert entries["u2"]["corrected_text"] == "Hello."
    assert "withdrawn_proposal" not in entries["u2"]


def test_keyed_decisions_drops_only_placeholder_line_in_partial_mode() -> None:
    from nvidia_transcribe.corrective_realization import POLICY
    aliases, schema = keyed_schema(
        ["u1", "u2"],
        explicit_materiality=True,
        typed_adequacy=True,
        candidate_admission=True,
    )
    k1, k2 = list(aliases.keys())
    payload = {
        "candidate_admission_policy": POLICY,
        "ordered_passage": [
            {"key": k1, "atomic": False, "constituents": [{"utterance_id": "u1", "source_text": "甲", "machine_translation": "A", "proposed_translation": "A1"}]},
            {"key": k2, "atomic": False, "constituents": [{"utterance_id": "u2", "source_text": "乙", "machine_translation": "B", "proposed_translation": "B1"}]},
        ],
    }
    reply = {
        "choices": [{
            "finish_reason": "stop",
            "message": {
                "content": json.dumps({
                    "decisions": {
                        k1: {
                            "owned_meaning": {
                                "original": {"status": "supported", "basis": "PLACEHOLDER"},
                                "proposal": {"status": "supported", "basis": "PLACEHOLDER"},
                            },
                            "findings": [],
                            "reason": "PLACEHOLDER",
                        },
                        k2: {
                            "owned_meaning": {
                                "original": {"status": "deficient", "basis": "Drops the negation."},
                                "proposal": {"status": "supported", "basis": "Restores the negation faithfully."},
                            },
                            "findings": [],
                            "reason": "Proposal restores the missing negation.",
                        },
                    }
                })
            },
        }]
    }
    res = keyed_decisions(reply, aliases, schema=schema, payload=payload)
    # k1 (u1) dropped as failed for that line only; k2 (u2) admitted cleanly!
    assert "u1" not in res
    assert "u2" in res
    assert res["u2"]["choice"] == "proposal"


def _assessment(reason, original="Drops the negation.", proposal="Restores the negation."):
    return {"owned_meaning": {"original": {"status": "deficient", "basis": original},
                              "proposal": {"status": "supported", "basis": proposal}},
            "findings": [{"dimension": "meaning", "criterion": "polarity", "source_basis": "不",
                          "materiality": "consequential", "original": "deficient", "proposal": "supported"}],
            "reason": reason}


def _decide(item):
    from nvidia_transcribe.corrective_realization import POLICY
    aliases, schema = keyed_schema(["u1"], explicit_materiality=True, typed_adequacy=True,
                                   candidate_admission=True)
    key, = aliases
    payload = {"candidate_admission_policy": POLICY, "ordered_passage": [
        {"key": key, "atomic": False, "constituents": [
            {"utterance_id": "u1", "source_text": "甲", "machine_translation": "A", "proposed_translation": "A1"}]}]}
    errors = {}
    reply = {"choices": [{"finish_reason": "stop", "message": {
        "content": json.dumps({"decisions": {key: item}})}}]}
    return keyed_decisions(reply, aliases, schema=schema, payload=payload, rejected_errors=errors), errors


@pytest.mark.parametrize("reason", ["", "  ", "placeholder", "TBD", "...", "n/a"])
def test_hollow_summary_is_derived_from_both_substantive_bases(reason):
    decided, errors = _decide(_assessment(reason))
    assert not errors and decided["u1"]["choice"] == "proposal"
    assert decided["u1"]["reason"] == "Original: Drops the negation. Proposal: Restores the negation."
    # Only the summary changes: verdict, findings and bases equal a fully written answer.
    written, _ = _decide(_assessment("Restores the missing negation."))
    assert {k: v for k, v in decided["u1"].items() if k != "reason"} == {
        k: v for k, v in written["u1"].items() if k != "reason"}


@pytest.mark.parametrize("original,proposal", [
    ("PLACEHOLDER", "Restores the negation."), ("Drops the negation.", ""),
    ("n/a", "Restores the negation."), ("same", "same")])
def test_hollow_summary_without_two_real_bases_is_rejected(original, proposal):
    decided, errors = _decide(_assessment("placeholder", original, proposal))
    assert not decided and set(errors) == {"u1"}


@pytest.mark.parametrize("reason", [None, 5, "word " * MAX_REASON_TEXT])
def test_malformed_summary_is_not_repaired(reason):
    item = _assessment(reason)
    assert settled_reason(item) == (item, False)
    decided, errors = _decide(item)
    assert not decided and set(errors) == {"u1"}


def test_longest_derived_summary_stays_within_the_reason_bound():
    item, derived = settled_reason(_assessment("", "a " * 500, "b " * 500))
    assert derived and len(item["reason"]) <= MAX_REASON_TEXT

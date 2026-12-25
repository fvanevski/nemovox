from __future__ import annotations

from nvidia_transcribe.corrective_realization import reduce_candidate_assessment


def test_both_uncertain_with_readability_gain_selects_proposal_marked_unresolved() -> None:
    item = {
        "owned_meaning": {
            "original": {"status": "uncertain", "basis": "Noisy source; literal MT is garbled."},
            "proposal": {"status": "uncertain", "basis": "Noisy source; coherent spoken dialogue."},
        },
        "findings": [{
            "dimension": "readability",
            "criterion": "coherence",
            "source_basis": "Original is garbled literal nonsense; proposal is coherent in the scene.",
            "materiality": "consequential",
            "original": "deficient",
            "proposal": "supported",
        }],
        "reason": "Both uncertain against noisy ASR, but proposal is coherent while original is garbled.",
    }
    decision = reduce_candidate_assessment(item, measurement=None)
    assert decision["choice"] == "proposal"
    assert decision["selection_authority"] == "uncertain_coherent_proposal"
    assert decision["selection_status"] == "unresolved_coherent_proposal"


def test_both_uncertain_with_meaning_veto_still_preserves_original() -> None:
    item = {
        "owned_meaning": {
            "original": {"status": "uncertain", "basis": "Plain literal rendering."},
            "proposal": {"status": "uncertain", "basis": "Invents unsupported title."},
        },
        "findings": [
            {
                "dimension": "readability",
                "criterion": "coherence",
                "source_basis": "Proposal reads smoother.",
                "materiality": "consequential",
                "original": "uncertain",
                "proposal": "supported",
            },
            {
                "dimension": "meaning",
                "criterion": "unsupported_detail",
                "source_basis": "Proposal invents 'City Lord' not in source.",
                "materiality": "consequential",
                "original": "uncertain",
                "proposal": "deficient",
            },
        ],
        "reason": "Proposal invents unsupported detail.",
    }
    decision = reduce_candidate_assessment(item, measurement=None)
    assert decision["choice"] == "original"
    assert decision["selection_authority"] == "primary"


def test_both_uncertain_without_readability_gain_preserves_original() -> None:
    item = {
        "owned_meaning": {
            "original": {"status": "uncertain", "basis": "Ambiguous source."},
            "proposal": {"status": "uncertain", "basis": "Ambiguous source."},
        },
        "findings": [],
        "reason": "Neither candidate is demonstrably better.",
    }
    decision = reduce_candidate_assessment(item, measurement=None)
    assert decision["choice"] == "original"
    assert decision["selection_authority"] == "primary"

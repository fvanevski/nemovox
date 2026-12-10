"""CPU unit tests for experimental refinement proposal contract (Phase C)."""

from __future__ import annotations

import json
from pathlib import Path

from nvidia_transcribe.refinement import (
    PatchProposal,
    build_c2_text_probe_messages,
    evaluate_refinement_against_reference,
    parse_c2_probe_response,
    select_suspicious_utterances,
)


def test_select_suspicious_utterances_flags_oov_mixed_script_and_glossary_near_miss() -> None:
    utts = [
        {
            "utterance_id": "u0",
            "source_text": "Tout va bien dans cette longue phrase parfaitement normale.",
            "timestamp_provenance": {"timing_status": "full"},
        },
        {
            "utterance_id": "u1",
            "source_text": "Estebane doit retrouver Mendoza bientôt.",
            "timestamp_provenance": {"timing_status": "full"},
        },
        {
            "utterance_id": "u2",
            "source_text": "Sintra 路在罗卡角。",
            "timestamp_provenance": {"timing_status": "failed"},
        },
    ]
    flagged = select_suspicious_utterances(utts, glossary_terms=["Esteban", "Mendoza"])
    ids = [f["utterance_id"] for f in flagged]
    assert ids == ["u1", "u2"]
    assert any("glossary_near_miss" in r for r in flagged[0]["reasons"])
    assert "timing_failed" in flagged[1]["reasons"]
    assert "mixed_cjk_latin" in flagged[1]["reasons"]


def test_parse_c2_probe_response_handles_reasoning_and_invalid_json() -> None:
    msgs = build_c2_text_probe_messages(
        target_text="Estebane part demain",
        language="fr",
        glossary_terms=["Esteban"],
    )
    assert msgs[0]["role"] == "system"
    assert "Esteban" in msgs[1]["content"]

    ok_raw = {
        "choices": [
            {
                "message": {
                    "reasoning_content": "Glossary says Esteban, not Estebane.",
                    "content": json.dumps(
                        {
                            "changed": True,
                            "proposed_text": "Esteban part demain",
                            "confidence": 0.92,
                            "rationale": "proper noun spelling",
                        }
                    ),
                }
            }
        ]
    }
    parsed = parse_c2_probe_response(ok_raw, fallback_text="Estebane part demain")
    assert parsed["status"] == "ok"
    assert parsed["changed"] is True
    assert parsed["proposed_text"] == "Esteban part demain"
    assert "Glossary says Esteban" in (parsed["reasoning_content"] or "")

    bad_raw = {"choices": [{"message": {"content": "not json at all"}}]}
    parsed_bad = parse_c2_probe_response(bad_raw, fallback_text="Estebane part demain")
    assert parsed_bad["status"] == "parse_error"
    assert parsed_bad["changed"] is False
    assert parsed_bad["proposed_text"] == "Estebane part demain"

    dup_raw = {
        "choices": [
            {
                "message": {
                    "reasoning": "trace",
                    "content": '{"changed": false, "proposed_text": "Esteban part demain", "rationale": "fix"}\n\n{"changed": false, "proposed_text": "Esteban part demain", "rationale": "fix"}',
                }
            }
        ]
    }
    parsed_dup = parse_c2_probe_response(dup_raw, fallback_text="Estebane part demain")
    assert parsed_dup["status"] == "ok"
    assert parsed_dup["degenerate_repetition"] is True
    assert parsed_dup["flag_contradiction"] is True
    assert parsed_dup["changed"] is False


def test_evaluate_refinement_measures_fix_and_false_correction() -> None:
    # Real error repaired
    ev_fix = evaluate_refinement_against_reference(
        before_text="Scotturbe 403 路公共汽车",
        proposed_text="Scotturb 403 路公共汽车",
        reference_text="Scotturb 403 路公共汽车",
        language="zh",
    )
    assert ev_fix["outcome"] == "improved"
    assert ev_fix["net_edits_reduced"] > 0
    assert ev_fix["false_correction"] is False

    # False correction on initially correct transcript
    ev_fc = evaluate_refinement_against_reference(
        before_text="Bonjour Esteban",
        proposed_text="Bonjour Estéban",
        reference_text="Bonjour Esteban",
        language="fr",
    )
    # Normalization removes accent differences OR if changed materially: check non-accent corruption
    ev_fc2 = evaluate_refinement_against_reference(
        before_text="Bonjour Esteban",
        proposed_text="Bonjour Tao",
        reference_text="Bonjour Esteban",
        language="fr",
    )
    assert ev_fc["false_correction"] is False or ev_fc2["false_correction"] is True
    assert ev_fc2["outcome"] == "false_correction"

    prop = PatchProposal(
        proposal_id="p1",
        case_id="case_1",
        language="fr",
        method="C1_contextual_audio",
        source_unit_ids=["c0_u0"],
        utterance_id="utt_0",
        source_start_s=1.0,
        source_end_s=2.5,
        before_text="Estebane",
        proposed_text="Esteban",
        changed=True,
        audio_verified=True,
        reasoning_content=None,
        rationale="test",
    )
    assert prop.status == "proposed_only"


def test_preservation_is_inference_free_and_keeps_source_identity():
    from nvidia_transcribe.refinement import preserve_source_utterances
    rows = [{"id": "u1", "source_text": "Bonjour", "raw_source_text": "Bonjour",
             "refined_text": "ancienne hypothèse", "speaker_id": "A", "source_start": 1.0,
             "source_end": 2.0, "source_unit_ids": ["a"]}]
    out, report = preserve_source_utterances(rows)
    assert out[0]["refined_text"] == "Bonjour"
    assert out[0]["refinement_applied"] is False
    assert out[0]["source_unit_ids"] == ["a"]
    assert out[0]["speaker_id"] == "A"
    assert (out[0]["source_start"], out[0]["source_end"]) == (1.0, 2.0)
    assert rows[0]["refined_text"] == "ancienne hypothèse"
    assert report == {"backend": "off", "profile": "off", "total_utterances": 1, "changed_count": 0}

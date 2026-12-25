"""End-to-end U3 tests for #168: source-advisory handoff, veto retention, and delivery."""
from __future__ import annotations

import json
from pathlib import Path
import pytest

from nvidia_transcribe import (
    review_execution as rx,
    series_glossary,
    source_recovery as policy,
    source_track,
    term_consistency,
    translation_review as tr,
)
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig
from nvidia_transcribe.subtitles import render_subtitles


def _make_contract_with_advisory():
    """Build a minimal contract with one unresolved source-track difference and one clean row."""
    rows = [
        {
            "id": "event-00001",
            "speaker_id": "S01",
            "source_start": 1.0,
            "source_end": 3.0,
            "source_text": "印性很烈",
            "translated_text": "The seal nature is fierce.",
            "machine_translated_text": "The seal nature is fierce.",
            "source_unit_ids": ["event-00001"],
            "recognized_turn_ids": ["event-00001"],
            "occurrence_span_ids": ["event-00001"],
            "alignment_status": "native_moss_event",
            "timestamp_provenance": {"backend": "moss_events", "native_event_index": 0},
        },
        {
            "id": "event-00002",
            "speaker_id": "S01",
            "source_start": 3.5,
            "source_end": 5.5,
            "source_text": "快走吧",
            "translated_text": "Let's go quickly.",
            "machine_translated_text": "Let's go quickly.",
            "source_unit_ids": ["event-00002"],
            "recognized_turn_ids": ["event-00002"],
            "occurrence_span_ids": ["event-00002"],
            "alignment_status": "native_moss_event",
            "timestamp_provenance": {"backend": "moss_events", "native_event_index": 1},
        },
        {
            "id": "event-00003",
            "speaker_id": "S02",
            "source_start": 6.0,
            "source_end": 8.0,
            "source_text": "小心点",
            "translated_text": "Be careful.",
            "machine_translated_text": "Be careful.",
            "source_unit_ids": ["event-00003"],
            "recognized_turn_ids": ["event-00003"],
            "occurrence_span_ids": ["event-00003"],
            "alignment_status": "native_moss_event",
            "timestamp_provenance": {"backend": "moss_events", "native_event_index": 2},
        },
    ]
    cues = [
        {"id": "cue-00001", "start": 1.0, "end": 3.0, "text": "阴险狠毒", "card": False},
        {"id": "cue-00002", "start": 3.5, "end": 5.5, "text": "快走吧", "card": False},
        {"id": "cue-00003", "start": 6.0, "end": 8.0, "text": "小心点", "card": False},
    ]
    alignment = source_track.align(rows, cues, "zh")
    align_sha = source_track.digest(alignment)
    block = {
        "alignment_sha256": align_sha,
        "track": {"origin": "burned_in_caption"},
        "nominations": [
            {
                "event_id": "event-00001",
                "class": "lexical_difference",
                "native_text": "印性很烈",
                "track_text": "阴险狠毒",
                "cue_ids": ["cue-00001"],
                "differences": [{"op": "replace", "native": "印性很烈", "track": "阴险狠毒"}],
            }
        ],
    }
    admitted_rows, _, dispositions = source_track.admit(
        rows, block, language="zh", independent=None, lineage_policy=policy.POLICY,
    )
    block["dispositions"] = dispositions
    contract = {
        "schema_version": "nemovox-recording-contract/v1",
        "source_language": "zh",
        "target_language": "en",
        "source": {"path": "episode.mkv", "duration_s": 10.0},
        "utterances": admitted_rows,
        "source_quality": {"source_track": block},
    }
    advisories = source_track.review_advisories(contract)
    assert "event-00001" in advisories
    assert "event-00002" not in advisories
    return contract, advisories


class _ScriptedReviewClient:
    """Deterministic NInfer Messages stub that records every proposal & comparison request."""
    execution_fingerprint = "fp-u3-test"
    execution_receipt = {"provider": "test", "model": "qwen4-test"}

    def __init__(self, *, proposal_fn, comparison_fn):
        self.proposal_fn = proposal_fn
        self.comparison_fn = comparison_fn
        self.calls: list[dict] = []

    def complete(self, *, messages, max_tokens, temperature, response_format, **kwargs):
        schema = response_format["schema"]
        payload = json.loads(messages[-1]["content"])
        system = messages[0]["content"]
        is_comparison = "ordered_passage" in payload
        self.calls.append({
            "kind": "comparison" if is_comparison else "proposal",
            "system": system,
            "payload": payload,
            "schema": schema,
        })
        if is_comparison:
            body = self.comparison_fn(payload, schema, system)
        else:
            body = self.proposal_fn(payload, schema, system)
        return {
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(body, ensure_ascii=False)}}],
            "_client_request_diagnostics": {
                "completion_attempts": [{
                    "stop_reason": "end_turn",
                    "native_finish_reason": "stop_token",
                    "prompt_tokens": 100,
                    "output_tokens": 80,
                    "max_tokens": max_tokens,
                    "constraint_complete": True,
                }]
            },
        }


def _review_cfg():
    return tr.TranslationReviewConfig(
        profile="balanced",
        wire_protocol="ninfer_messages",
        use_json_schema=True,
        thinking_budget=0,
        reasoning_effort="none",
        semantic_processing=SemanticProcessingConfig(
            batch_size=8,
            corrective_realization_limit=0,
        ),
    )


def test_u3_advisory_traces_through_proposal_comparison_glossary_delivery_and_resume(tmp_path):
    contract, advisories = _make_contract_with_advisory()

    def proposal_fn(payload, schema, system):
        # Verify advisory reached proposal payload and system prompt carries _TRACK_GUIDANCE.
        assert tr._TRACK_GUIDANCE.strip() in system
        targets = {t["utterance_id"]: t for t in payload["target_utterances"]}
        assert targets["event-00001"]["source_track_literal"]["track_text"] == "阴险狠毒"
        assert "source_track_literal" not in targets["event-00002"]
        return {
            "reviews": [
                {
                    "utterance_id": "event-00001",
                    "corrected_text": "Insidious and vicious.",
                    "reason": "Weighed unresolved editorial caption against garbled ASR.",
                    "discourse_terms": [
                        {
                            "source": "印性",
                            "english": "Insidious",
                            "reference_ids": ["event-00001"],
                            "interpretation": {
                                "kind": "term",
                                "confidence": "supported",
                                "sense": "insidious",
                                "referent": "",
                                "basis": "dialogue",
                                "source_alternative": "",
                                "mentions": [],
                            },
                        }
                    ],
                    "evidence_request": {"kind": "none", "reference_id": "", "question": "", "reason": "Sufficient context.", "focus": "none"},
                },
                {
                    "utterance_id": "event-00002",
                    "corrected_text": "Let's hurry up.",
                    "reason": "Natural phrasing.",
                    "discourse_terms": [],
                    "evidence_request": {"kind": "none", "reference_id": "", "question": "", "reason": "Sufficient context.", "focus": "none"},
                },
                {
                    "utterance_id": "event-00003",
                    "corrected_text": "Be careful.",
                    "reason": "Keep primary.",
                    "discourse_terms": [],
                    "evidence_request": {"kind": "none", "reference_id": "", "question": "", "reason": "Sufficient context.", "focus": "none"},
                },
            ]
        }

    def comparison_fn(payload, schema, system):
        # Verify advisory ALSO reached comparison ordered_passage and system prompt.
        assert tr._TRACK_GUIDANCE.strip() in system
        req_keys = schema["properties"]["decisions"]["required"]
        by_key = {b["key"]: b for b in payload["ordered_passage"] if "key" in b}
        e1_block = next(b for b in by_key.values() if any(c["utterance_id"] == "event-00001" for c in b["constituents"]))
        e1_row = next(c for c in e1_block["constituents"] if c["utterance_id"] == "event-00001")
        assert e1_row["source_track_literal"]["track_text"] == "阴险狠毒"
        decs = {}
        for k in req_keys:
            decs[k] = {
                "findings": [{
                    "dimension": "meaning",
                    "materiality": "consequential",
                    "criterion": "lexical_accuracy",
                    "source_basis": "source line",
                    "original": "deficient",
                    "proposal": "supported",
                }],
                "reason": "Proposal improves accuracy.",
            }
        return {"decisions": decs}

    client = _ScriptedReviewClient(proposal_fn=proposal_fn, comparison_fn=comparison_fn)
    ckpt = tmp_path / "review.checkpoint.json"
    reviewed, report = tr.review_translated_utterances(
        contract["utterances"],
        config=_review_cfg(),
        text_client=client,
        source_language="zh",
        checkpoint_path=ckpt,
        resume=True,
        source_track_literals=advisories,
    )
    assert report["status"] == "completed"
    by_id = {r["id"]: r for r in reviewed}
    assert by_id["event-00001"]["translated_text"] == "Insidious and vicious."
    assert by_id["event-00001"]["source_track_literal"]["track_text"] == "阴险狠毒"
    # Contradicted term ("印性" omitted from track_text "阴险狠毒") must NOT be harvested to series glossary!
    harvested = series_glossary.harvestable({**contract, "utterances": reviewed, "translation_review": report})
    assert all(h["source"] != "印性" for h in harvested)
    # Term consistency also sees bound advisory literal for event-00001 and blocks contradicted terms.
    assert term_consistency.caption_literals_for_row(by_id["event-00001"]) == ["阴险狠毒"]

    # Delivered ASS/SRT export preserves reviewed English and zero source-script leaks.
    delivered = render_subtitles(
        {**contract, "utterances": reviewed, "translation_review": report},
        output_dir=tmp_path / "export",
        episode_stem="u3-ep",
    )
    srt_files = list((tmp_path / "export").glob("*.srt"))
    assert srt_files
    srt_text = srt_files[0].read_text(encoding="utf-8")
    assert "Insidious and vicious." in srt_text
    assert "阴险狠毒" not in srt_text and "印性" not in srt_text

    # Resume with identical advisories preserves receipt-bound selection with 0 extra API calls!
    calls_before = len(client.calls)
    reviewed2, report2 = tr.review_translated_utterances(
        contract["utterances"],
        config=_review_cfg(),
        text_client=client,
        source_language="zh",
        checkpoint_path=ckpt,
        resume=True,
        source_track_literals=advisories,
    )
    assert len(client.calls) == calls_before
    assert [r["translated_text"] for r in reviewed2] == [r["translated_text"] for r in reviewed]
    assert report2["status"] == "completed"


def test_u3_rejects_unbound_advisory_and_enforces_source_script_safeguard_and_veto(tmp_path):
    contract, advisories = _make_contract_with_advisory()

    # 1. Missing/tampered owner binding in advisory must fail closed before any API call.
    bad_advisories = {"event-00001": {**advisories["event-00001"], "canonical_source_sha256": "0" * 64}}
    with pytest.raises(ValueError, match="Unbound source-track review advisory"):
        tr.review_translated_utterances(
            contract["utterances"],
            config=_review_cfg(),
            text_client=_ScriptedReviewClient(
                proposal_fn=lambda *a: pytest.fail("must not call"),
                comparison_fn=lambda *a: pytest.fail("must not call"),
            ),
            source_language="zh",
                source_track_literals=bad_advisories,
        )

    # 2. Source-script leak (CJK copied from advisory into English) is blocked; consequential
    #    veto keeps primary MT intact (never promotes a vetoed proposal).
    def proposal_fn(payload, schema, system):
        return {
            "reviews": [
                {
                    "utterance_id": "event-00001",
                    "corrected_text": "Insidious 阴险狠毒.",  # CJK leak -> must be rejected by S1 guard!
                    "reason": "Leaked source script.",
                    "discourse_terms": [],
                    "evidence_request": {"kind": "none", "reference_id": "", "question": "", "reason": "Sufficient context.", "focus": "none"},
                },
                {
                    "utterance_id": "event-00002",
                    "corrected_text": "Stop right now.",  # Reversed meaning -> vetoed in comparison!
                    "reason": "Wrong reversal.",
                    "discourse_terms": [],
                    "evidence_request": {"kind": "none", "reference_id": "", "question": "", "reason": "Sufficient context.", "focus": "none"},
                },
                {
                    "utterance_id": "event-00003",
                    "corrected_text": "Be careful.",
                    "reason": "Keep.",
                    "discourse_terms": [],
                    "evidence_request": {"kind": "none", "reference_id": "", "question": "", "reason": "Sufficient context.", "focus": "none"},
                },
            ]
        }

    def comparison_fn(payload, schema, system):
        req_keys = schema["properties"]["decisions"]["required"]
        decs = {}
        for k in req_keys:
            decs[k] = {
                "findings": [{
                    "dimension": "meaning",
                    "materiality": "consequential",
                    "criterion": "polarity_reversal",
                    "source_basis": "source verb",
                    "original": "supported",
                    "proposal": "deficient",  # Consequential veto!
                }],
                "reason": "Proposal reverses the meaning.",
            }
        return {"decisions": decs}

    client = _ScriptedReviewClient(proposal_fn=proposal_fn, comparison_fn=comparison_fn)
    reviewed, report = tr.review_translated_utterances(
        contract["utterances"],
        config=_review_cfg(),
        text_client=client,
        source_language="zh",
        source_track_literals=advisories,
    )
    by_id = {r["id"]: r for r in reviewed}
    # S1 guard prevented CJK leak from being delivered; primary MT preserved.
    assert by_id["event-00001"]["translated_text"] == "The seal nature is fierce."
    # Consequential veto kept primary MT for event-00002.
    assert by_id["event-00002"]["translated_text"] == "Let's go quickly."


def test_u3_deferred_comparison_falls_back_to_primary_and_atomic_passage_is_never_split(tmp_path):
    contract, advisories = _make_contract_with_advisory()
    # Connect event-00001 and event-00002 (same speaker, 0.5s gap, unfinished clause) into
    # a real multi-utterance atomic passage via connected_units.request_record.
    from nvidia_transcribe import connected_units as cu
    utts = [dict(r) for r in contract["utterances"]]
    utts[0]["source_text"] = "印性很烈，"
    utts[0]["machine_translated_text"] = "The seal nature is fierce,"
    utts[0]["translated_text"] = "The seal nature is fierce,"
    utts[1]["source_start"] = 3.1
    candidate = {
        **cu.request_record(utts[:2], []),
        "joint_mt": "The seal nature is fierce, let's go quickly.",
        "joint_input_tokens": 12,
    }
    utts[0]["translation_unit_candidate"] = candidate
    utts[1]["translation_unit_candidate"] = candidate
    # Rebind advisory hash to the updated canonical source text.
    advisories_atomic = {
        "event-00001": {**advisories["event-00001"], "canonical_source_sha256": source_track.digest(utts[0]["source_text"])}
    }

    def proposal_fn(payload, schema, system):
        return {
            "reviews": [
                {"utterance_id": "event-00001", "corrected_text": "Insidious and vicious,", "reason": "Fix.",
                 "discourse_terms": [], "evidence_request": {"kind": "none", "reference_id": "", "question": "", "reason": "Sufficient context.", "focus": "none"}},
                {"utterance_id": "event-00002", "corrected_text": "let's hurry up.", "reason": "Fix.",
                 "discourse_terms": [], "evidence_request": {"kind": "none", "reference_id": "", "question": "", "reason": "Sufficient context.", "focus": "none"}},
                {"utterance_id": "event-00003", "corrected_text": "Watch out.", "reason": "Fix.",
                 "discourse_terms": [], "evidence_request": {"kind": "none", "reference_id": "", "question": "", "reason": "Sufficient context.", "focus": "none"}},
            ]
        }

    # In candidate_admission (partial=True) mode: return contradictory same-basis findings for the
    # atomic passage (d01) and a valid improvement for the standalone row (d02).
    saw_atomic = False
    def comparison_fn(payload, schema, system):
        nonlocal saw_atomic
        req_keys = schema["properties"]["decisions"]["required"]
        by_key = {b["key"]: b for b in payload["ordered_passage"] if "key" in b}
        decs = {}
        for k in req_keys:
            if by_key[k]["atomic"]:
                saw_atomic = True
                decs[k] = {
                    "owned_meaning": {
                        "original": {"status": "deficient", "basis": "draft"},
                        "proposal": {"status": "supported", "basis": "proposal"},
                    },
                    "findings": [
                        {"dimension": "meaning", "materiality": "consequential", "criterion": "acc",
                         "source_basis": "same", "original": "deficient", "proposal": "supported"},
                        {"dimension": "meaning", "materiality": "consequential", "criterion": "acc",
                         "source_basis": "same", "original": "supported", "proposal": "deficient"},
                    ],
                    "reason": "Contradictory.",
                }
            else:
                decs[k] = {
                    "owned_meaning": {
                        "original": {"status": "deficient", "basis": "draft"},
                        "proposal": {"status": "supported", "basis": "proposal"},
                    },
                    "findings": [
                        {"dimension": "meaning", "materiality": "consequential", "criterion": "clarity",
                         "source_basis": "standalone", "original": "deficient", "proposal": "supported"},
                    ],
                    "reason": "Clearer warning.",
                }
        return {"decisions": decs}

    cfg_partial = tr.TranslationReviewConfig(
        profile="balanced",
        wire_protocol="ninfer_messages",
        use_json_schema=True,
        thinking_budget=0,
        reasoning_effort="none",
        semantic_processing=SemanticProcessingConfig(
            context_mode="bilingual",
            batch_size=8,
            corrective_realization_limit=1,
        ),
    )
    client = _ScriptedReviewClient(proposal_fn=proposal_fn, comparison_fn=comparison_fn)
    reviewed, report = tr.review_translated_utterances(
        utts,
        config=cfg_partial,
        text_client=client,
        source_language="zh",
        checkpoint_path=tmp_path / "atomic.checkpoint.json",
        resume=False,
        source_track_literals=advisories_atomic,
    )
    assert saw_atomic is True
    assert report["status"] == "completed_with_deferred_comparisons"
    by_id = {r["id"]: r for r in reviewed}
    # Entire atomic passage (both event-00001 and event-00002) fell back to primary; never split.
    assert by_id["event-00001"]["translated_text"] == "The seal nature is fierce,"
    assert by_id["event-00002"]["translated_text"] == "Let's go quickly."
    # Independently valid sibling (event-00003) was admitted!
    assert by_id["event-00003"]["translated_text"] == "Watch out."
    assert set(report["deferred_comparison_ids"]) == {"event-00001", "event-00002"}
    # Partial recovery receipt explicitly records invalid_verdict_errors with the exact reason.
    assert any(
        "duplicate_keyed_comparison_criterion" in (r.get("invalid_verdict_errors") or {}).values()
        for r in report["comparison_recoveries"]
    )

"""Issue #179 (Y2): static system prompts and leading episode-prefix stability for KV cache reuse."""
from __future__ import annotations

import json

from nvidia_transcribe import practical_context, source_track
from nvidia_transcribe.recording_context import RecordingContext
from nvidia_transcribe.review_projection import replay_comparisons
from nvidia_transcribe.translation_review import GlossaryConfig
from test_recording_review import Model, config, row, run


def test_multibatch_proposal_and_comparison_prefixes_stay_byte_identical(tmp_path):
    """Across heterogeneous batches, system prompts and leading user prefixes must stay identical."""
    rows = [
        # Batch 1: severe nominal pressure + source_track_literal
        row(0, "快把这扇门关上！", "Please make absolutely certain that you close this heavy door right now!",
            start=1.0, end=2.0),
        row(1, "好。", "Okay.", start=3.0, end=4.5),
        # Batch 2: calm, no track literal, no severe pressure
        row(2, "今天天气不错。", "The weather is nice today.", start=6.0, end=9.0),
        row(3, "我们走吧。", "Let's go.", start=10.0, end=12.0),
        # Batch 3: different severe pressure + track literal
        row(4, "小心后面的陷阱！", "Watch out immediately for the hidden trap right behind your back!",
            start=14.0, end=15.0),
        row(5, "知道了。", "Got it.", start=16.0, end=18.0),
    ]
    def _advisory(r, track_text, cue_id):
        return {
            "event_id": r["id"],
            "authority": source_track.ADVISORY_AUTHORITY,
            "canonical_source_sha256": source_track.digest(r["source_text"]),
            "cue_ids": [cue_id],
            "alignment_sha256": "a" * 64,
            "track_text": track_text,
        }

    source_track_literals = {
        rows[0]["id"]: _advisory(rows[0], "快把大门关上！", "cue-00001"),
        rows[4]["id"]: _advisory(rows[4], "小心身后的陷阱！", "cue-00005"),
    }
    glossary = GlossaryConfig(
        characters=("Chen", "Lin"),
        terms=("Elder", "Gate"),
        notes="Keep honorifics concise.",
    )

    by_id = {r["id"]: r["machine_translated_text"] for r in rows}

    class Capture(Model):
        def __init__(self):
            super().__init__(lambda t, p: {
                "corrected_text": (
                    "Close the door!" if t["utterance_id"] == rows[0]["id"]
                    else "Watch out for the trap!" if t["utterance_id"] == rows[4]["id"]
                    else "The weather is lovely today." if t["utterance_id"] == rows[2]["id"]
                    else by_id[t["utterance_id"]]
                ),
            })
            self.captured: list[tuple[str, str, str]] = []

        def complete(self, *, messages, **kwargs):
            user_text = messages[-1]["content"]
            payload = json.loads(user_text)
            stage = "comparison" if "ordered_passage" in payload else "proposal"
            self.captured.append((stage, messages[0]["content"], user_text))
            return super().complete(messages=messages, **kwargs)

    model = Capture()
    checkpoint = tmp_path / "review-prefix.json"
    selected, report = run(
        rows,
        model,
        cfg=config(batch_size=2, max_evidence_requests_per_batch=0),
        checkpoint_path=checkpoint,
        glossary=glossary,
        adaptive_semantics=True,
        source_track_literals=source_track_literals,
    )
    assert report["status"] == "completed", report["errors"]

    proposals = [(s, u) for st, s, u in model.captured if st == "proposal"]
    comparisons = [(s, u) for st, s, u in model.captured if st == "comparison"]
    assert len(proposals) == 3
    assert len(comparisons) == 3

    # 1. System prompts are 100% byte-identical across all batches in each stage.
    assert len({s for s, _ in proposals}) == 1
    assert len({s for s, _ in comparisons}) == 1

    # 2. Leading episode-static keys come first and serialize to a byte-identical prefix.
    proposal_prefixes = []
    for _, user_text in proposals:
        parsed = json.loads(user_text)
        keys = list(parsed.keys())
        assert keys[:4] == [
            "recording_context",
            "glossary_characters",
            "glossary_terms",
            "series_notes",
        ]
        marker = '"advisory_discourse_terms":'
        assert marker in user_text
        proposal_prefixes.append(user_text[:user_text.index(marker)])
    assert len(set(proposal_prefixes)) == 1
    assert len(proposal_prefixes[0]) > 200

    comparison_prefixes = []
    pressure_flags = []
    for _, user_text in comparisons:
        parsed = json.loads(user_text)
        keys = list(parsed.keys())
        assert keys[:5] == [
            "recording_context",
            "source_language",
            "glossary_characters",
            "glossary_terms",
            "series_notes",
        ]
        marker = '"advisory_discourse_terms":'
        assert marker in user_text
        comparison_prefixes.append(user_text[:user_text.index(marker)])
        has_pressure = "nominal_pressure_opportunities" in parsed
        pressure_flags.append(has_pressure)
        if has_pressure:
            assert keys.index("nominal_pressure_opportunities") > keys.index("ordered_passage")
    assert len(set(comparison_prefixes)) == 1
    assert len(comparison_prefixes[0]) > 200
    # Batches 1 and 3 had severe pressure; batch 2 did not — yet comparison system prompts matched!
    assert pressure_flags == [True, False, True]

    # 3. Checkpoint replay and resume remain byte-exact.
    before = checkpoint.read_bytes()
    replay = replay_comparisons(
        {"utterances": selected, "source_language": "zh", "translation_review": report},
        json.loads(before),
    )
    assert replay["decision_count"] >= 3
    again = Capture()
    resumed, _ = run(
        rows,
        again,
        cfg=config(batch_size=2, max_evidence_requests_per_batch=0),
        checkpoint_path=checkpoint,
        glossary=glossary,
        adaptive_semantics=True,
        source_track_literals=source_track_literals,
    )
    assert resumed == selected and not again.calls and checkpoint.read_bytes() == before


def test_practical_context_apply_keeps_recording_context_first():
    rows = [
        row(i, f"句子{i}", f"Sentence {i}.", start=float(i * 2), end=float(i * 2 + 1.5))
        for i in range(6)
    ]
    rec = RecordingContext(rows, "bilingual", 65536)
    proj = practical_context.plan(rec, 1, 2, 1, 1)
    assert proj["initial_context"] is not None
    messages = [
        {"role": "system", "content": "Compare."},
        {"role": "user", "content": json.dumps({
            "recording_context": {"stale": True},
            "source_language": "zh",
            "ordered_passage": [],
        }, ensure_ascii=False, separators=(",", ":"))},
    ]
    applied = practical_context.apply(messages, proj, expanded=False, preferred=False)
    keys = list(json.loads(applied[-1]["content"]).keys())
    assert keys[0] == "recording_context"
    assert keys[-1] == "practical_context"


def test_evidence_proposal_and_comparison_omit_routing_caption_context(tmp_path):
    """caption_context is routing-only for initial proposal; omit it from evidence_proposal and comparison."""
    from test_issue114_literal_context import BoundProvider, evidence_request, fixtures

    rows, texts = fixtures()
    a, b, c = [r["id"] for r in rows]

    class ProviderWithCaptionContext(BoundProvider):
        def caption_context(self, targets, receipts):
            return {
                "video_status": "sampled",
                "sample_count": 3,
                "occurrences": [{"id": t["utterance_id"], "status": "unknown"} for t in targets],
                "caption_query_guidance": "inspect_if_material",
            }

    provider = ProviderWithCaptionContext(rows, texts)
    captured: list[tuple[str, str, dict]] = []

    def propose(t, p):
        uid = t["utterance_id"]
        if "supplementary_observations" not in p:
            if uid == a:
                return {"corrected_text": "First.", "evidence_request": evidence_request(uid)}
            return {"corrected_text": t["source_text"]}
        return {"corrected_text": "Refined " + uid}

    class Capture(Model):
        def complete(self, *, messages, **kwargs):
            payload = json.loads(messages[-1]["content"])
            stage = (
                "comparison" if "ordered_passage" in payload
                else "evidence_proposal" if "supplementary_observations" in payload
                else "proposal"
            )
            captured.append((stage, messages[0]["content"], payload))
            return super().complete(messages=messages, **kwargs)

    client = Capture(propose)
    _, report = run(
        rows,
        client,
        cfg=config(max_evidence_requests_per_batch=1),
        evidence_provider=provider,
        checkpoint_path=tmp_path / "ev-prefix.json",
    )
    assert report["status"] == "completed", report["errors"]

    proposals = [(s, p) for st, s, p in captured if st == "proposal"]
    ev_props = [(s, p) for st, s, p in captured if st == "evidence_proposal"]
    comparisons = [(s, p) for st, s, p in captured if st == "comparison"]
    assert len(proposals) == 1
    # One call decides both the observed owner a and the contextual owner b.
    (_, evidence), = ev_props
    assert evidence["decision_groups"] == [[a], [b]]
    assert len(comparisons) == 1

    # caption_context present on proposal, omitted on evidence_proposal and comparison.
    assert "caption_context" in proposals[0][1]
    assert all("caption_context" not in p for _, p in ev_props)
    assert "caption_context" not in comparisons[0][1]

    # Static keys still lead the user payload, so the cached prefix is unchanged.
    assert next(iter(evidence)) == next(iter(proposals[0][1])) == "recording_context"


def test_batch_literal_contexts_deduplicates_and_filters_cleanly():
    """Shared observations across multiple groups are serialized once and re-indexed when filtered."""
    from nvidia_transcribe import review_literal_context as lc
    import pytest

    obs1 = {"receipt_sha256": "1" * 64, "literal_observation": {"caption_id": "c1", "literal_text": "甲"}}
    obs2 = {"receipt_sha256": "2" * 64, "literal_observation": {"caption_id": "c2", "literal_text": "乙"}}
    record = {
        "literal_supplement_contexts": {
            "u1": {"target_ids": ["u1"], "observations": [obs1, obs2]},
            "u2": {"target_ids": ["u2"], "observations": [obs1, obs2]},
            "u3": {"target_ids": ["u3", "u4"], "observations": [obs2]},
        }
    }
    deduped = lc.comparison_contexts(record)
    assert len(deduped["observations"]) == 2
    assert len(deduped["groups"]) == 3
    assert deduped["groups"][0] == {"target_ids": ["u1"], "observation_indices": [0, 1]}
    assert deduped["groups"][1] == {"target_ids": ["u2"], "observation_indices": [0, 1]}
    assert deduped["groups"][2] == {"target_ids": ["u3", "u4"], "observation_indices": [1]}

    # Filtering to {u3, u4} drops unused obs1 and re-indexes obs2 to 0.
    filtered = lc.filter_comparison_contexts(deduped, {"u3", "u4"})
    assert filtered["observations"] == [obs2]
    assert filtered["groups"] == [{"target_ids": ["u3", "u4"], "observation_indices": [0]}]
    assert list(lc.iter_comparison_groups(filtered)) == [(["u3", "u4"], [obs2])]

    # Partial ownership of a multi-target group still fails closed.
    with pytest.raises(ValueError, match="Partial visible literal allocation context"):
        lc.filter_comparison_contexts(deduped, {"u3"})


def test_ninfer_wire_body_marks_ephemeral_breakpoint_after_static_prefix():
    """wire_body splits large review payloads after leading static keys with ephemeral cache_control."""
    from nvidia_transcribe.ninfer_messages_client import wire_body

    static_context = {"representation": "bilingual", "dialogue": [["u1", "S01", 0.0, 1.0, "x" * 1200, "y" * 100]]}
    payload = {
        "recording_context": static_context,
        "source_language": "zh",
        "glossary_characters": ["Chen"],
        "glossary_terms": ["Gate"],
        "series_notes": "Concise.",
        "advisory_discourse_terms": [],
        "ordered_passage": [{"key": "d01"}],
    }
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False}
    body, _ = wire_body(
        [{"role": "system", "content": "Review."}, {"role": "user", "content": raw}],
        4096, 0, "none", {"type": "json_schema", "schema": schema}, 0.0,
    )
    content = body["messages"][0]["content"]
    assert isinstance(content, list) and len(content) == 2
    assert content[0]["type"] == "text" and content[0]["cache_control"] == {"type": "ephemeral"}
    assert content[1]["type"] == "text" and "cache_control" not in content[1]
    # Lossless byte-exact concatenation and exact boundary right before dynamic keys.
    assert content[0]["text"] + content[1]["text"] == raw
    assert content[0]["text"].endswith('"series_notes":"Concise."')
    assert content[1]["text"].startswith(',"advisory_discourse_terms":')
    # Non-review, short, static-only, and malformed payloads fall back to plain strings.
    from nvidia_transcribe.ninfer_messages_client import _split_cacheable_user_prefix

    plain_body, _ = wire_body(
        [{"role": "system", "content": "Rules."}, {"role": "user", "content": '{"other": 1}'}],
        4096, 0, "none", {"type": "json_schema", "schema": schema}, 0.0,
    )
    assert plain_body["messages"][0]["content"] == '{"other": 1}'
    assert _split_cacheable_user_prefix('{"recording_context":{"a":1},"ordered_passage":[]}') is None
    static_only = json.dumps({"recording_context": static_context, "series_notes": ""}, separators=(",", ":"))
    assert _split_cacheable_user_prefix(static_only) is None
    assert _split_cacheable_user_prefix('{"recording_context":' + "x" * 1200) is None


def test_corrective_owner_payload_drops_stale_nominal_pressure_opportunities():
    """Re-keying a secondary owner to d01 in corrective realization must not leak base d01/d02 CPS."""
    from nvidia_transcribe import corrective_realization as cr
    from nvidia_transcribe.review_execution import keyed_schema

    u1, u2 = "event-00001", "event-00002"
    base_payload = {
        "source_language": "zh",
        "ordered_passage": [
            {"key": "d01", "atomic": False, "constituents": [{
                "utterance_id": u1, "speaker": "S01", "start": 1.0, "end": 2.0,
                "native_dialogue": True, "source_text": "快关门。",
                "machine_translation": "Please close that heavy door immediately right now!",
                "proposed_translation": "Close the door!",
            }]},
            {"key": "d02", "atomic": False, "constituents": [{
                "utterance_id": u2, "speaker": "S02", "start": 3.0, "end": 4.0,
                "native_dialogue": True, "source_text": "小心后面的陷阱！",
                "machine_translation": "Watch out for the trap right behind you!",
                "proposed_translation": "Watch out for the trap!",
            }]},
        ],
        "caption_interpretations": [],
        "caption_alternatives": [],
        "candidate_discourse_terms": [],
        "supplementary_observations": [],
        "nominal_pressure_opportunities": {
            "note": "Nominal peak constituent characters per SOURCE-interval second (not emitted CPS, not selection authority).",
            "opportunities": [
                {"key": "d01", "constituents": 1, "original_peak_cps": 50.0, "proposal_peak_cps": 15.0},
                {"key": "d02", "constituents": 1, "original_peak_cps": 40.0, "proposal_peak_cps": 23.0},
            ],
        },
        "selection_policy": "native-comparison-findings/v2",
        "candidate_admission_policy": cr.POLICY,
    }
    _, base_schema = keyed_schema([u1, u2], explicit_materiality=True, typed_adequacy=True, candidate_admission=True)
    record = {
        "requests": {
            "base": {
                "stage": "comparison",
                "messages": [
                    {"role": "system", "content": "Compare."},
                    {"role": "user", "content": json.dumps(base_payload, ensure_ascii=False, separators=(",", ":"))},
                ],
                "schema": base_schema,
            }
        }
    }
    plan = {
        "policy": cr.POLICY,
        "owner": u2,
        "members": [u2],
        "base_ref": "base",
        "primary": {"allocation": [{"id": u2, "english": "Watch out for the trap right behind you!"}]},
        "proposal": {"allocation": [{"id": u2, "english": "Watch out for the trap!"}]},
        "incumbent": {"kind": "primary", "allocation": [{"id": u2, "english": "Watch out for the trap right behind you!"}]},
        "earlier": [],
        "base_decision": {"choice": "original", "reason": "Test."},
        "dispositions": [],
        "physical_repair": False,
    }
    owner_payload, _, _ = cr._owner_payload(record, plan)
    assert "nominal_pressure_opportunities" not in owner_payload
    assert [b["key"] for b in owner_payload["ordered_passage"] if "key" in b] == ["d01"]

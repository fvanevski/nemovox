"""Issue #97: protect the existing authority, scope and actual wire identity."""
from copy import deepcopy
from dataclasses import replace
import json

import pytest

from nvidia_transcribe import allocation_contrast as ac, pressure_conditioning as pc
from nvidia_transcribe.review_execution import evaluate_findings
from nvidia_transcribe.review_projection import replay_comparisons
from nvidia_transcribe.subtitles import SubtitleConfig
from test_pressure_delivery import inputs
from test_recording_review import Model, config, row, run


def wire_row(primary, proposal, *, start=1., end=2.):
    return {"native_dialogue": True, "start": start, "end": end,
            "machine_translation": primary, "proposed_translation": proposal}


def block(key, rows):
    return {"key": key, "atomic": len(rows) > 1, "constituents": rows}


def test_atomic_peak_not_average_and_proposal_expansion():
    data = {"ordered_passage": [
        block("d01", [wire_row("Short.", "A very long unsupported explanatory expansion."),
                      wire_row("A long but unpressured constituent.", "Still fine.", start=2., end=12.)]),
        {"context_only": True, "row": wire_row("x"*500, "y"*500)},
        block("d02", [wire_row("Long original wording with a short interval.", "Concise.")]),
        block("d03", [wire_row("Short", "Short")])]}
    before = deepcopy(data)
    results = {r["key"]: r for r in ac.pressure_opportunities(data)}
    assert set(results) == {"d01", "d02"}
    assert results["d01"]["members"] == 2
    assert results["d01"]["proposal_peak"] > results["d01"]["primary_peak"]
    assert results["d02"]["primary_peak"] > results["d02"]["proposal_peak"]
    assert data == before
    guidance = ac.comparison_guidance(data, accessibility=True)
    assert "not emitted CPS" in guidance
    assert "nominal_pressure_opportunities" in guidance
    entry = ac.pressure_payload_entry(data, accessibility=True)
    assert entry is not None and "not emitted CPS" in entry["note"]
    assert {o["key"] for o in entry["opportunities"]} == {"d01", "d02"}
    assert ac.comparison_guidance(data) == ""
    assert ac.pressure_payload_entry(data) is None


@pytest.mark.parametrize("invalid", [None, float("nan"), float("inf"), True, 1., 0.])
def test_invalid_constituent_timing_abstains_whole_allocation(invalid):
    data = {"ordered_passage": [block("d01", [
        wire_row("a"*70, "short"),
        wire_row("b"*60, "short", end=invalid)])]}
    assert ac.pressure_opportunities(data) == []


def test_bound_and_stable_order():
    data = {"ordered_passage": [block(f"d{i:02}", [wire_row("a"*40, "short")])
                               for i in range(1, 12)]}
    assert [x["key"] for x in ac.pressure_opportunities(data)] == [
        f"d{i:02}" for i in range(1, 9)]


def test_unqualified_placement_extension_is_not_automatic():
    r, rendered, budget, _ = inputs()
    assert pc.from_render([r], rendered, SubtitleConfig(), permit_next_clamp=True) == {"u": budget}
    rendered["cue_lineage"][0]["conflicts"].append("placement_active_picture_used")
    assert pc.from_render([r], rendered, SubtitleConfig(), permit_next_clamp=True) == {}
    assert not pc.qualification_eligible(r, {**budget, "interval_s": [1., 1.8]})


def test_material_veto_and_supported_tie_unchanged():
    def finding(criterion, original, proposal, dimension="meaning"):
        return {"criterion": criterion, "source_basis": "Actual contextual evidence",
                "dimension": dimension, "materiality": "consequential",
                "original": original, "proposal": proposal}
    repair = finding("role", "deficient", "supported")
    harm = finding("participant count", "supported", "deficient")
    uncertain = finding("modality", "supported", "uncertain")
    readability = finding("material reading burden", "deficient", "supported", "readability")
    for defect in (harm, uncertain):
        assert evaluate_findings({"findings": [repair, readability, defect],
                                  "reason": "Separate contrasts"})["choice"] == "original"
    tie = finding("adequacy", "supported", "supported")
    assert evaluate_findings({"findings": [tie], "reason": "Both adequate"})["choice"] == "original"
    assert evaluate_findings({"findings": [tie, readability],
                              "reason": "Material readability difference"})["choice"] == "proposal"


def test_real_native_wire_and_resume(tmp_path):
    rows = [row(0, "关门。", "Please make absolutely certain that you close the door.",
                start=1., end=2.)]
    class Capture(Model):
        def __init__(self):
            super().__init__(lambda t, p: {"corrected_text": "Close the door."})
            self.systems = []
            self.users = []
        def complete(self, *, messages, **kwargs):
            self.systems.append(messages[0]["content"])
            self.users.append(json.loads(messages[-1]["content"]))
            return super().complete(messages=messages, **kwargs)
    model = Capture()
    checkpoint = tmp_path / "review.json"
    selected, report = run(rows, model, cfg=config(max_evidence_requests_per_batch=0),
                           checkpoint_path=checkpoint, adaptive_semantics=True)
    assert report["status"] == "completed", report["errors"]
    assert len(model.calls) == 2
    assert ac.PROPOSAL_GROUNDING in model.systems[0]
    assert ac.PROPOSAL_ACCESSIBILITY in model.systems[0]
    assert ac.COMPARISON_GROUNDING in model.systems[1]
    assert ac.COMPARISON_ACCESSIBILITY in model.systems[1]
    assert "nominal_pressure_opportunities" in model.users[1]
    assert "not emitted CPS" in model.users[1]["nominal_pressure_opportunities"]["note"]
    assert [o["key"] for o in model.users[1]["nominal_pressure_opportunities"]["opportunities"]] == ["d01"]
    assert report["native_semantic_policy"] == "mt_postedit_native_material_narrative_review_v11"
    for name in ("source_text", "source_start", "source_end", "speaker_id", "machine_translated_text"):
        assert selected[0][name] == rows[0][name]
    before = checkpoint.read_bytes()
    replay = replay_comparisons({"utterances": selected, "source_language": "zh",
                                 "translation_review": report}, json.loads(before))
    assert replay["decision_count"] == 1
    again = Capture()
    result, _ = run(rows, again, cfg=config(max_evidence_requests_per_batch=0),
                    checkpoint_path=checkpoint, adaptive_semantics=True)
    assert result == selected and not again.calls and checkpoint.read_bytes() == before


def test_literal_and_disabled_pressure_scope():
    assert not ac.accessibility_enabled(config(style="literal"))
    assert not ac.accessibility_enabled(config(profile="off"))
    assert not ac.accessibility_enabled(config(profile="conservative"))
    assert not ac.accessibility_enabled(config(target_language="fr"))


def test_pressure_payload_only_for_actual_nominal_opportunity():
    mild = {"ordered_passage": [block("d01", [wire_row("Short.", "Brief.")])]}
    severe = {"ordered_passage": [block("d01", [wire_row("a"*70, "Brief.")])]}
    # System guidance is static when accessibility is enabled (for KV prefix caching).
    assert ac.comparison_guidance(mild, accessibility=True) == ac.comparison_guidance(severe, accessibility=True)
    assert ac.COMPARISON_ACCESSIBILITY in ac.comparison_guidance(mild, accessibility=True)
    assert ac.COMPARISON_ACCESSIBILITY not in ac.comparison_guidance(severe, accessibility=False)
    # Per-batch nominal pressure data is emitted only in the trailing user payload when present.
    assert ac.pressure_payload_entry(mild, accessibility=True) is None
    entry = ac.pressure_payload_entry(severe, accessibility=True)
    assert entry is not None and [o["key"] for o in entry["opportunities"]] == ["d01"]
    assert ac.pressure_payload_entry(severe, accessibility=False) is None


def test_unqualified_profile_keeps_prior_guidance():
    assert ac.proposal_guidance(accessibility=False) == ""
    assert ac.comparison_guidance({"ordered_passage":[]}, accessibility=False) == ""

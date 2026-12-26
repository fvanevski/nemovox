from copy import deepcopy
import pytest
from nvidia_transcribe import connected_units,pressure_conditioning as pc,pressure_delivery as pd
from nvidia_transcribe.subtitles import SubtitleConfig
from nvidia_transcribe.recording_context import digest


def inputs():
    row={"id":"u","source_text":"封門。","source_start":1.,"source_end":2.,
         "timestamp_provenance":{"backend":"moss_events","native_event_index":0},
         "speaker_id":"A","translated_text":"Make sure that you close the door.",
         "machine_translated_text":"Make sure that you close the door.",
         "translation_reviewed_text":"Close the door.",
         "translation_review_status":"review_rejected_comparative_preserved_machine_translation",
         "translation_review_comparison_request_sha256":"a"*64}
    row["translation_unit"]=connected_units.selected_unit([row],jointly_adjudicated=False)
    l={"occurrence_id":"u","display_occurrence_ids":["u"],"unit_occurrence_ids":["u"],
       "translation_unit_id":row["translation_unit"]["unit_id"],"display_interval":[1.,2.],
       "disposition":"displayed","text":row["machine_translated_text"],
       "conflicts":["display_clamped_before_next_cue","high_reading_speed:34.0cps"]}
    render={"srt_cue_lineage":[l],"cue_lineage":[deepcopy(l)]}
    b=pc.from_render([row],render,SubtitleConfig(),permit_next_clamp=True)["u"]
    d={"owner":"u","atomic":False,"request_sha256":"a"*64,"response_sha256":"b"*64,
       "replayed_choice":"original","reason":"Both require closing the door.",
       "findings":[{"criterion":"complete_material_meaning","dimension":"meaning","materiality":"consequential",
                   "source_basis":"Closing the door is required.","original":"supported","proposal":"supported"}],
       "allocation":[{"id":"u","primary":row["machine_translated_text"],"proposal":row["translation_reviewed_text"],
                      "selected":row["translated_text"]}]}
    return row,render,b,d


def test_clamp_only_change_preserves_other_guards():
    row,render,b,d=inputs()
    assert not pc.from_render([row],render,SubtitleConfig())
    assert pc.from_render([row],render,SubtitleConfig(),permit_next_clamp=True)=={"u":b}
    render["cue_lineage"][0]["conflicts"].append("placement_caption_region_conflict")
    assert not pc.from_render([row],render,SubtitleConfig(),permit_next_clamp=True)


def test_supported_tie_only_and_provenance():
    row,render,b,d=inputs()
    out=pd.trial_allocation(row,d,b)
    assert out["translated_text"]=="Close the door."
    assert row["translated_text"]==row["machine_translated_text"]
    assert out["pressure_preference_trial"]["ordinary_choice"]=="original"
    connected_units.validate_selected_units([out],require_complete=True)
    for status in ("deficient","uncertain"):
        bad=deepcopy(d);bad["findings"][0]["proposal"]=status
        assert pd.trial_allocation(row,bad,b) is None
        bad["findings"][0]["original"]=status
        assert pd.trial_allocation(row,bad,b) is None
    bad=deepcopy(d);bad["findings"][0]["criterion"]="some supported detail"
    assert pd.trial_allocation(row,bad,b) is None
    bad=deepcopy(d);bad["request_sha256"]="c"*64
    assert pd.trial_allocation(row,bad,b) is None


def snapshots():
    def event(uid,txt,cps,start,end):
        return {"ids":[uid],"unit_ids":[uid],"event":[start,end,0,"Main","A",None,txt],
                "characters":len(txt),"cps":cps,"seconds":1.,"conflicts":[]}
    a={"events":[event("u","A very long translation.",25.,"0:00:01.00","0:00:02.00"),
                 event("v","Next.",5.,"0:00:02.00","0:00:03.00")],"nondisplay":[]}
    b=deepcopy(a)
    b["events"][0].update(characters=12,cps=12.)
    b["events"][0]["event"][-1]="Short phrase"
    return {"ass":deepcopy(a),"srt":deepcopy(a)},{"ass":deepcopy(b),"srt":deepcopy(b)}


def test_physical_preference_protects_other_events_both_formats():
    a,b=snapshots()
    assert pd.physical_gain(a,b,"u",18.)
    b["srt"]["events"][1]["event"][-1]="Altered."
    assert pd.physical_gain(a,b,"u",18.) is None
    a,b=snapshots();b["ass"]["events"][0]["conflicts"].append("sequential_display_overlap")
    assert pd.physical_gain(a,b,"u",18.) is None


def test_clamp_opportunity_must_preserve_native_interval():
    row,render,budget,decision=inputs()
    assert pc.qualification_eligible(row,budget)
    clipped={**budget,"interval_s":[1.,1.8]}
    assert not pc.qualification_eligible(row,clipped)
    assert pd.trial_allocation(row,decision,clipped) is None


def test_c2r_side_trial_preserves_ordinary_authority_and_requires_positive_compact():
    from scripts.qualify_pressure_delivery import side_trial
    row,render,budget,decision=inputs()
    candidate={"ordinary":row["translation_reviewed_text"],"compact":"Shut the door."}
    shared={"coverage":{"primary":"supported","ordinary":"supported","compact":"supported"},
            "findings":[{"criterion":"complete_material_meaning","source_basis":"Closing the door is required.",
                         "primary":"supported","ordinary":"supported","compact":"supported"}],
            "basis":"All convey the command."}
    side={"language":"zh","candidate":candidate,
          "assessment":{"value":shared,"target":{"source_text":row["source_text"],
              "primary":row["machine_translated_text"],**candidate}}}
    actual=side_trial(row,decision,budget,side,"compact")
    assert actual["translated_text"]=="Shut the door."
    assert row["translated_text"]==row["machine_translated_text"]
    assert actual["translation_review_status"]==row["translation_review_status"]
    assert actual["pressure_preference_trial"]["ordinary_request_sha256"]==decision["request_sha256"]
    connected_units.validate_selected_units([actual],require_complete=True)
    bad=deepcopy(side);bad["assessment"]["value"]["findings"][0]["compact"]="deficient"
    assert side_trial(row,decision,budget,bad,"compact") is None
    bad=deepcopy(side);bad["assessment"]["value"]["findings"][0]["ordinary"]="deficient"
    assert side_trial(row,decision,budget,bad,"compact") is None
    bad=deepcopy(side);bad["assessment"]["target"]["source_text"]="unbound"
    assert side_trial(row,decision,budget,bad,"compact") is None


def test_format_lead_in_divergence_keeps_owner_and_measures_shorter_interval():
    row,render,b,d=inputs()
    srt=render["srt_cue_lineage"][0]
    srt["display_interval"]=[.8,2.]
    srt["conflicts"]=["display_lead_in:0.20s","display_clamped_before_next_cue","high_reading_speed:28.3cps"]
    got=pc.from_render([row],render,SubtitleConfig(),permit_next_clamp=True)["u"]
    assert got["interval_s"]==[1.,2.] and got==b          # ASS (no lead-in) is the shorter one
    srt["display_interval"]=[.8,1.9]                       # different anchored end: not the same owner schedule
    assert not pc.from_render([row],render,SubtitleConfig(),permit_next_clamp=True)
    srt["display_interval"]=[.8,2.]
    srt["conflicts"]=["display_lead_in:0.10s"]             # anchors disagree
    assert not pc.from_render([row],render,SubtitleConfig(),permit_next_clamp=True)


def test_from_render_prioritizes_highest_cps_outliers_across_full_episode():
    """Issue #176 (Z2): when pressured cues exceed MAX_TARGETS, keep the worst CPS outliers in row order."""
    from nvidia_transcribe import allocation_contrast as ac

    rows = []
    srt_lineage = []
    ass_lineage = []
    total = pc.MAX_TARGETS + 4
    for i in range(total):
        uid = f"u{i:02d}"
        # Early cues are mildly pressured (23 chars / 1s = 23 cps); the last 4 are severe (40+ cps).
        text = ("x" * (40 + i - pc.MAX_TARGETS)) if i >= pc.MAX_TARGETS else ("m" * 23)
        start, end = float(i * 3 + 1), float(i * 3 + 2)
        r = {
            "id": uid, "speaker_id": "S01", "source_start": start, "source_end": end,
            "source_text": "快。", "machine_translated_text": text, "translated_text": text,
            "alignment_status": "native_moss_event",
            "timestamp_provenance": {"backend": "moss_events", "native_event_index": i},
        }
        r["translation_unit"] = connected_units.selected_unit([r], jointly_adjudicated=False)
        rows.append(r)
        entry = {
            "occurrence_id": uid, "display_occurrence_ids": [uid], "unit_occurrence_ids": [uid],
            "translation_unit_id": r["translation_unit"]["unit_id"],
            "display_interval": [start, end], "disposition": "displayed", "text": text,
            "conflicts": ["display_clamped_before_next_cue", f"high_reading_speed:{len(text):.1f}cps"],
        }
        srt_lineage.append(entry)
        ass_lineage.append(deepcopy(entry))

    render = {"srt_cue_lineage": srt_lineage, "cue_lineage": ass_lineage}
    budgets = pc.from_render(rows, render, SubtitleConfig(), permit_next_clamp=True)
    assert len(budgets) == pc.MAX_TARGETS
    # All 4 late severe outliers MUST be selected over early 23-CPS cues.
    for i in range(pc.MAX_TARGETS, total):
        assert f"u{i:02d}" in budgets
    # Output preserves deterministic row order and passes validate().
    assert list(budgets) == sorted(budgets)
    assert pc.validate(rows, budgets) == budgets

    # allocation_contrast aligns SEVERE_NOMINAL_CPS = 22.0 with the target+4 warning threshold.
    assert ac.SEVERE_NOMINAL_CPS == 22.0
    mild_row = {"native_dialogue": True, "start": 1.0, "end": 2.0,
                "machine_translation": "a" * 22, "proposed_translation": "a" * 20}
    over_row = {"native_dialogue": True, "start": 1.0, "end": 2.0,
                "machine_translation": "a" * 23, "proposed_translation": "a" * 20}
    assert ac.pressure_opportunities({"ordered_passage": [
        {"key": "d01", "atomic": False, "constituents": [mild_row]},
    ]}) == []
    assert [x["key"] for x in ac.pressure_opportunities({"ordered_passage": [
        {"key": "d01", "atomic": False, "constituents": [over_row]},
    ]})] == ["d01"]

"""Protect the preview's JSON metadata boundary without weakening delivery validation."""
import copy

import pytest

from nvidia_transcribe.delivery_validation import render_inventory
from nvidia_transcribe.subtitles import SubtitleConfig, SubtitleCue, format_ass
from scripts.qualify_pressure_applicability import validate_preview_delivery


def fixture():
    row={"id":"one","source_start":1.0,"source_end":2.0,
         "speaker_id":"A","translated_text":"Keep the meaning."}
    cue=SubtitleCue("one",1.0,2.0,row["translated_text"],"A",ass_position=(960,800))
    contract={"utterances":[row]}
    line={"occurrence_id":"one","display_occurrence_ids":["one"],"display_event_id":0,
          "effective_event_interval":[1.0,2.0],"actual_event_interval":[1.0,2.0],
          "unit_occurrence_ids":["one"],"translation_unit_id":None,
          "disposition":"displayed","display_interval":[1.0,2.0],"lane":0,
          "text":row["translated_text"],"ass_position":(960,800)}
    render={"outputs":{"ass":"preview.ass"},
            "stats":{"total_input_utterances":1,"ass_displayed_cues":1},
            "cue_lineage":[line],"srt_cue_lineage":[]}
    files={"ass":format_ass([cue],config=SubtitleConfig()).encode()}
    return contract,render,files


def test_in_memory_coordinate_type_vs_persisted_boundary():
    c,r,f=fixture()
    raw={"files":r["outputs"],"subtitles":r["stats"],
         "cue_lineage":r["cue_lineage"],"srt_cue_lineage":[]}
    with pytest.raises(ValueError,match="Physical subtitle text/timing/style mismatch"):
        render_inventory(c,raw,f)
    result=validate_preview_delivery(c,r,f)
    assert result["formats"]["ass"]["state"]=="physical_events_reconciled"
    assert result["formats"]["ass"]["event_count"]==1
    assert r["cue_lineage"][0]["ass_position"]==(960,800)


@pytest.mark.parametrize("alter",["text","position","timing","owner"])
def test_serialization_does_not_weaken_physical_admission(alter):
    c,r,f=fixture()
    r=copy.deepcopy(r)
    if alter=="text":
        f["ass"]=f["ass"].replace(b"Keep the meaning.",b"Invent the meaning.")
    elif alter=="position":
        r["cue_lineage"][0]["ass_position"]=(960,801)
    elif alter=="timing":
        r["cue_lineage"][0]["display_interval"]=[1.0,2.1]
    else:
        r["cue_lineage"][0]["display_occurrence_ids"]=["other"]
    with pytest.raises(ValueError):
        validate_preview_delivery(c,r,f)

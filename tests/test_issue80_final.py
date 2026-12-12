"""Independent guards for final #80 compact and physical opportunities."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import pytest

from nvidia_transcribe import evidence_projection as ep, pressure_conditioning as pc
from nvidia_transcribe.caption_context import CAPTION_QUESTION
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_execution import visual_digest
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig
from nvidia_transcribe.subtitles import SubtitleConfig, SubtitleCue, format_srt, format_ass, constituent_srt_wrap, wrap_subtitle_lines


def fixture():
    uid="a"
    t={"utterance_id":uid,"native_dialogue":True,"source_text":"他把小狗放在桌子上。",
       "machine_translation":"He put the dog on the table.","start":1.0,"end":2.0}
    frame={"id":"f","sha256":"1"*64,"requested_seek_s":1.5}
    cap={"frame_ids":["f"],"frame_sha256":["1"*64],"literal_text":"他把小猫放在桌子上。",
         "text_kind":"dialogue_caption","language":"zh","uncertainty":"",
         "reference_occurrence_id":uid,"related_occurrence_ids":[uid],
         "association_basis":"requested_seek_intersects_observed_event","source_language_match":True,
         "independently_confirmed":False}
    cap["caption_id"]="visible-"+digest({"media":"2"*64,"record":cap})
    obs={"target_id":uid,"request":{"kind":"visual","focus":"caption","reference_id":uid,"question":CAPTION_QUESTION},
         "kind":"visual","focus":"caption","status":"observed","provider":{"media_sha256":"2"*64},
         "frames":[frame],"visible_text":[cap],"observations":[]}
    obs["observation_sha256"]=visual_digest(obs)
    initial={"target_utterances":[{k:v for k,v in t.items() if k!="machine_translation"}],
             "context_before":[],"context_after":[],
             "recording_context":{"columns":["id","provisional_english"],"dialogue":[[uid,t["machine_translation"]]]}}
    payload={**initial,"caption_literal_alternatives":{uid:[{"caption_id":cap["caption_id"],"literal_text":cap["literal_text"]}]},
             "supplementary_observations":[{k:v for k,v in obs.items() if k!="provider"}],
             "initial_affected_proposals":[{"id":uid,"english":t["machine_translation"]}]}
    messages=[{"role":"system","content":"prefix Reconsider ONLY these targets using actual visual and acoustic observations. duplicate suffix"},
              {"role":"user","content":json.dumps(payload)}]
    return t,obs,initial,messages


def rehash(obs):
    for cap in obs["visible_text"]:
        cap["caption_id"]="visible-"+digest({"media":obs["provider"]["media_sha256"],
                         "record":{k:v for k,v in cap.items() if k!="caption_id"}})
    obs["observation_sha256"]=visual_digest(obs)


def test_compact_replaces_duplicate_and_isolates_mask():
    t,o,i,m=fixture()
    entry={"corrected_text":t["machine_translation"],"supplementary_observation":o}
    assert ep.apply(m,"off",t,entry,i) is m
    linked=ep.apply(m,"compact",t,entry,i)
    masked=ep.apply(m,"compact_source_first",t,entry,i)
    assert linked[0]==masked[0] and "duplicate suffix" not in linked[0]["content"]
    l=json.loads(linked[-1]["content"]); h=json.loads(masked[-1]["content"])
    assert "caption_literal_alternatives" not in l
    assert l["compact_evidence"]["local_conflicts"]==[{"caption_id":o["visible_text"][0]["caption_id"],
         "source_span":[3,4],"caption_span":[3,4]}]
    assert l["supplementary_observations"]==h["supplementary_observations"]
    assert h["initial_affected_proposals"]==[] and h["recording_context"]["dialogue"][0][-1] is None
    ep.validate("compact",t,entry,i,l); ep.validate("compact_source_first",t,entry,i,h)
    bad=deepcopy(h); bad["compact_evidence"]["reference_id"]="other"
    with pytest.raises(ValueError): ep.validate("compact_source_first",t,entry,i,bad)
    assert not ep.plan("compact_source_first",t,{**entry,"corrected_text":"different"},i)[1]


@pytest.mark.parametrize("alter",["uncertain","other_owner","no_frames","contradicted","connected"])
def test_local_admission_abstains(alter):
    t,o,i,_=fixture()
    if alter=="uncertain": o["visible_text"][0]["uncertainty"]="unreadable"
    elif alter=="other_owner": o["visible_text"][0]["related_occurrence_ids"]=["other"]
    elif alter=="no_frames": o["frames"]=[]
    elif alter=="contradicted": o["caption_absent_frame_ids"]=["f"]
    else: t["connected_hypothesis"]={"candidate":"atomic"}
    rehash(o)
    assert ep.descriptor(t,o,i) is None


def test_remote_nomination_is_not_identity_and_not_masked():
    t,o,i,_=fixture()
    i["context_before"]=[{"utterance_id":"b","source_text":"之前的船。","start":0.0,"end":.9}]
    o["request"].update(reference_id="b",focus="scene",question="Read the visible label.")
    o["focus"]="scene"; o["frames"][0]["requested_seek_s"]=.5
    o["visible_text"][0].update(reference_occurrence_id="b",related_occurrence_ids=["b"],text_kind="other_text")
    rehash(o)
    d,masked=ep.plan("compact_source_first",t,{"corrected_text":t["machine_translation"],"supplementary_observation":o},i)
    assert d["relation"]=="nominated_context_only" and d["reference_id"]=="b"
    assert d["local_conflicts"]==[] and not masked
    i["context_before"]=[]
    assert ep.descriptor(t,o,i) is None


def test_gap_advisory_only_uncovered_known_coverage():
    _,o,_,_=fixture()
    o["visible_text"][0]["related_occurrence_ids"]=[]
    o["frames"][0]["requested_seek_s"]=4.0; rehash(o)
    rows=[{"source_start":1.0,"source_end":2.0},{"source_start":6.0,"source_end":7.0}]
    result=ep.gap_advisories(rows,[o,o])
    assert len(result)==1 and result[0]["speech_status"]=="unverified"
    assert not result[0]["canonical_source_changed"]
    assert ep.gap_advisories(rows+[{"source_start":3.0,"source_end":5.0}],[o])==[]
    assert ep.gap_advisories(rows+[{}],[o])==[]
    o["visible_text"][0]["text_kind"]="other_text"; rehash(o)
    assert ep.gap_advisories(rows,[o])==[]


def test_constituent_wrap_preserves_physical_events():
    text="We need to speak to Dr. Carter before leaving."
    cfg=SubtitleConfig(max_chars=27)
    ordinary=wrap_subtitle_lines(text,27,2)
    assert ordinary[0].endswith("Dr.")
    better=constituent_srt_wrap(text,cfg)
    assert better!=ordinary and "Dr. Carter" in " ".join(better).strip()
    assert any("Dr. Carter" in x for x in better)
    assert " ".join(better)==text and len(better)==len(ordinary)==2
    assert all(len(x)<=27 for x in better)
    cue=SubtitleCue("a",1.,3.,text,"S")
    on=replace(cfg,constituent_srt_lines=True)
    assert format_srt([cue],config=on).splitlines()[:2]==format_srt([cue],config=cfg).splitlines()[:2]
    assert format_ass([cue],config=on)==format_ass([cue],config=cfg)
    assert constituent_srt_wrap(text,replace(cfg,max_chars=23))==wrap_subtitle_lines(text,23,2)


def test_pressure_requires_physical_common_owner_and_fails_closed():
    t,_,_,_=fixture()
    text="I told the guard not to release the prisoner before noon."
    row={"id":"a","source_text":t["source_text"],"machine_translated_text":text,"translated_text":text,
         "timestamp_provenance":{"backend":"moss_events"},"source_start":1.,"source_end":3.}
    line={"occurrence_id":"a","display_occurrence_ids":["a"],"unit_occurrence_ids":["a"],
          "disposition":"displayed","display_interval":[1.,3.],"conflicts":["high_reading_speed:28cps"],"text":text}
    render={"cue_lineage":[line],"srt_cue_lineage":[deepcopy(line)]}
    cfg=SubtitleConfig(schedule_aware_dwell=True)
    result=pc.from_render([row],render,cfg)
    assert result["a"]["max_characters"]==36
    assert pc.validate([row],result)==result
    altered=deepcopy(result); altered["a"]["max_characters"]=37
    with pytest.raises(ValueError): pc.validate([row],altered)
    render["cue_lineage"][0]["display_interval"]=[1.,3.1]
    assert pc.from_render([row],render,cfg)=={}
    assert pc.from_render([row],render,replace(cfg,schedule_aware_dwell=False))=={}


def test_defaults_and_route():
    baseline=SemanticProcessingConfig().as_dict()
    assert "evidence_projection" not in baseline and "primary_pressure_conditioning" not in baseline
    with pytest.raises(ValueError): SemanticProcessingConfig(primary_pressure_conditioning=True)
    with pytest.raises(ValueError): SemanticProcessingConfig(evidence_projection="compact",context_mode="english")
    cfg=SemanticProcessingConfig(staged_selection=True,comparison_context="practical",
                                  primary_pressure_conditioning=True,evidence_projection="compact")
    assert SemanticProcessingConfig.from_mapping(cfg.as_dict())==cfg


def test_primary_preview_actual_render_and_singleton_binding():
    from scripts.issue80_final_cases import pressure
    from scripts.qualify_practical_review import primary_rows
    case=pressure(0)
    rows=primary_rows(case["contract"])
    budgets=pc.preview(case["contract"],rows,case["config"])
    assert set(budgets)=={rows[0]["id"]}
    assert pc.validate(rows,budgets)==budgets
    assert pc.preview(case["contract"],rows,replace(case["config"],schedule_aware_dwell=False))=={}


def test_gap_advisory_abstains_on_cross_receipt_contradiction():
    _,o,_,_=fixture()
    o["visible_text"][0]["related_occurrence_ids"]=[]
    o["frames"][0]["requested_seek_s"]=4.0
    rehash(o)
    other=deepcopy(o)
    other["visible_text"][0]["literal_text"]="Different visible literal"
    rehash(other)
    rows=[{"source_start":1.0,"source_end":2.0}]
    assert len(ep.gap_advisories(rows,[o]))==1
    assert ep.gap_advisories(rows,[o,other])==[]

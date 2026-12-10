"""Deterministic probe tests; no inference or fabricated acceptance."""
import copy
import pytest
from nvidia_transcribe.review_execution import visual_digest
from scripts.probe_source_captions import project_candidates, sample_plan

def row(uid, text, a, b, speaker="S0"):
    return {"id":uid,"source_text":text,"source_start":a,"source_end":b,"speaker_id":speaker}

def recording():
    return {"source":{"content_sha256":"a"*64},"native_dialogue":{"decoded_duration_s":20},
            "utterances":[row("one","好的",4,5),row("two","不要去",8,10)]}

def observation(text, t, *, kind="dialogue_caption", uncertainty="", language=True, absent=False):
    frame={"id":"frame-1","requested_seek_s":t,"sha256":"b"*64}
    lit={"caption_id":"visible-"+str(t),"literal_text":text,"frame_ids":["frame-1"],
         "frame_sha256":["b"*64],"text_kind":kind,"source_language_match":language,
         "uncertainty":uncertainty}
    result={"status":"observed","kind":"visual","provider":{"media_sha256":"a"*64},
            "frames":[frame],"visible_text":[lit],"observations":[],"focus":"caption",
            "visual_stream":{"selector":"0:V:0","container_index":0}}
    if absent: result["caption_absent_frame_ids"]=["frame-1"]
    result["observation_sha256"]=visual_digest(result)
    return result

def test_nomination_dedup_and_native_immutability():
    native=recording(); original=copy.deepcopy(native)
    receipts=[observation("好的",3.5),observation("好的",4.2),
              observation("嗯",15),observation("嗯",15.5),observation("嗯",19),
              observation("要去",9)]
    result=project_candidates(native,receipts,0)
    assert native==original
    dispositions=[x["disposition"] for x in result["candidates"]]
    assert dispositions.count("already_expressed_or_lead_in")==1
    assert dispositions.count("lexical_alternative")==1
    assert dispositions.count("uncovered_candidate")==2
    assert all(not x["source_admitted"] and not x["speech_verified"] for x in result["candidates"])

def test_alternative_not_accepted_and_conflicts():
    result=project_candidates(recording(),[observation("不能走",9)],0)
    assert result["candidates"][0]["disposition"]=="lexical_alternative"
    result=project_candidates(recording(),[observation("不能走",9),observation("快走",9)],0)
    assert all(x["disposition"]=="ambiguous_same_frame_literals" for x in result["candidates"])

def test_graphic_uncertain_wrong_language_conflict_unknown():
    receipts=[observation("logo",2,kind="other_text"),observation("music",3,language=False),
              observation("words",6,uncertainty="obscured"),observation("嗯",12,absent=True),
              {"status":"acquisition_failed"}]
    result=project_candidates(recording(),receipts,0)
    assert not result["candidates"]
    assert len(result["rejected"])==5

def test_wrong_source_or_tampered_literal_rejected():
    r=observation("好的",4)
    r["provider"]["media_sha256"]="c"*64
    with pytest.raises(ValueError):project_candidates(recording(),[r],0)
    r=observation("好的",4);r["visible_text"][0]["literal_text"]="不"
    with pytest.raises(ValueError):project_candidates(recording(),[r],0)

def test_sample_plan_is_bounded_deterministic_and_gap_aware():
    r=recording()
    a=sample_plan(r["utterances"],20)
    assert a==sample_plan(r["utterances"],20)
    assert 1<=len(a)<=4
    assert all(0<=s<e<=20 for s,e in a)
    assert sample_plan(r["utterances"],20,[[1,3]])==[[1,3]]
    with pytest.raises(ValueError):sample_plan(r["utterances"],20,[[0,13]])


def test_polarity_substring_is_not_a_native_match():
    result=project_candidates(recording(),[observation("要去",9)],0)
    candidate=result["candidates"][0]
    assert candidate["disposition"]=="lexical_alternative"
    assert candidate["matching_native_ids"]==[]
    assert candidate["source_admitted"] is False

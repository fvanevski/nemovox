"""A4 diagnostic regressions: ownership, actual marker rendering and reference-only alignment."""
from copy import deepcopy

import pytest

from nvidia_transcribe import connected_units, subtitles
from scripts import passage_delivery as p, passage_reference as r
from scripts import evaluate_delivery_disposition as a


def row(uid,start,end,text="Words here",**kw):
    return {"id":uid,"source_start":start,"source_end":end,"source_text":text,
            "translated_text":"Selected "+uid,"speaker_id":"S0",**kw}


def tracks(speech=(),singing=(),music=()):
    return {"speech":list(speech),"singing":list(singing),"music":list(music)}


def fixture_pair():
    rows=[row("a",2,4),row("b",4.05,6)]
    receipt={"atomic_connected_allocation":True,"proposal_allocation":[
        {"id":x["id"],"english":x["translated_text"]} for x in rows],
        "target_ids":["a","b"],"verdict":{"choice":"proposal"}}
    for x in rows:
        x.update(translation_unit_candidate={"candidate_id":"test"},
                 translation_review_status="corrected",translation_review_passage=deepcopy(receipt))
    unit=connected_units.selected_unit(rows,jointly_adjudicated=True)
    for x in rows:
        x["translation_unit"]=deepcopy(unit)
    return rows


def test_complete_unit_closure_and_no_partial_mark():
    rows=fixture_pair()
    native=[{k:v for k,v in x.items() if not k.startswith("translation_")} for x in rows]
    data={"source":{"duration_s":20},"utterances":rows}
    result=p.proposals(data,native,tracks(singing=[(1,7)]),20)
    assert result["marks"]["unit_mark"]==["a","b"]
    assert not any(x["arms"]["local"] for x in result["legacy_decisions"])
    with pytest.raises(ValueError,match="Partial"):
        p.render_mark(data,subtitles.SubtitleConfig(ass_layout="standard"),None,{"a"},"not-created")
    blocked=p.proposals(data,native,tracks(speech=[(4.01,4.04)],singing=[(1,7)]),20)
    assert blocked["marks"]["unit_mark"]==[]
    assert "speech_in_complete_unit_context" in blocked["units"][0]["vetoes"]


def test_passage_aggregation_distinct_from_complete_unit():
    rows=[row("a",2,4),row("b",4.1,6.1),row("c",6.2,8.2)]
    t=tracks(singing=[(2,4),(4.1,5.7),(6.2,8.2)],music=[(1,9)])
    result=p.proposals({"utterances":rows},rows,t,20)
    assert result["marks"]["unit_mark"]==["a","c"]
    assert result["marks"]["passage_mark"]==["a","b","c"]
    veto=p.proposals({"utterances":rows},rows,tracks(speech=[(4.01,4.05)],
                     singing=t["singing"],music=t["music"]),20)
    assert "a" not in veto["marks"]["unit_mark"] and "b" not in veto["marks"]["passage_mark"]
    assert not any(p.proposals({"utterances":rows},rows,None,20)["marks"].values())


def test_actual_complete_unit_marker_preserves_contract_and_serialized_meaning(tmp_path):
    rows=fixture_pair()+[row("c",12,14)]
    contract={"source":{"duration_s":20},"utterances":rows}
    before=deepcopy(contract)
    cfg=subtitles.SubtitleConfig(ass_layout="standard")
    baseline=a.render_arm(contract,cfg,None,set(),tmp_path/"base","a3")
    arm=p.render_mark(contract,cfg,None,{"a","b"},tmp_path/"mark")
    repeat=p.render_mark(contract,cfg,None,{"a","b"},tmp_path/"repeat")
    assert contract==before
    assert arm["output_sha256"]==repeat["output_sha256"]
    for fmt,d in p.compare_mark(baseline,arm,{"a","b"},cfg).items():
        assert d["structural_pass"],d
        assert d["marked_owners"]==["a","b"]
        raw=(tmp_path/"mark"/f"a3.en.{fmt}").read_text()
        assert raw.count("♪")==4 and "Selected c" in raw


def test_reference_fragment_group_not_individual_authority():
    def cue(i,start,end,txt,mode):
        return {"id":i,"start":start,"end":end,"normalized":txt,"mode":mode}
    rows=[row("a",2,4,"走马"),row("b",4,6,"狼烟")]
    cues=[cue("r",2,6,"走马狼烟","song")]
    result=r.groups(rows,cues,True)
    assert result[0]["owners"]==["a","b"]
    assert result[0]["exact_complete_passage"]
    assert result[0]["character_edits"]==0
    duplicate=r.groups(rows,cues+[cue("duplicate",2,6,"走马狼烟","song")],True)
    assert duplicate[0]["cue_ids"]==["duplicate","r"] and duplicate[0]["reference_text"]=="走马狼烟"
    conflict=r.groups(rows,cues+[cue("d",3,5,"说话","dialogue")],True)
    assert not conflict[0]["exact_complete_passage"]
    assert not r.groups(rows,cues,False)[0]["exact_complete_passage"]


def test_reference_edit_distance_and_unmatched_inventory():
    rows=[row("a",2,4,"山河"),row("b",4,6,"零落"),row("x",10,12,"speech")]
    cues=[{"id":"r","start":2,"end":6,"normalized":"山河皆零落","mode":"song"},
          {"id":"unseen","start":15,"end":16,"normalized":"歌唱","mode":"song"}]
    result=r.groups(rows,cues,True)
    linked=next(x for x in result if x["owners"]==["a","b"])
    assert linked["character_edits"]==1 and not linked["exact_complete_passage"]
    assert any(x["owners"]==["x"] and not x["cue_ids"] for x in result)
    assert any(not x["owners"] and x["cue_ids"]==["unseen"] for x in result)


def test_partial_unit_closure_and_reference_independent_policy():
    rows=[row("a",2,4,grouped_utterance_ids=["a","b"]),row("b",4.1,6)]
    assert p.ownership(rows)==[["a","b"]]
    rows[0]["grouped_utterance_ids"].append("missing")
    with pytest.raises(ValueError,match="Unbound"):
        p.ownership(rows)

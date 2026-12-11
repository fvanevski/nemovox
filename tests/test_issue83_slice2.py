"""Controlled #83 study plumbing, not an acceptance oracle."""
from fractions import Fraction
from itertools import product
from pathlib import Path
import json

import pytest

from nvidia_transcribe import subtitles as s
from scripts import issue83_composition as m
from scripts import qualify_issue83_slice2 as q


def test_exact_discrete_minimax_against_exhaustive_oracle():
    for weights in ([3,5],[7,2,4],[1,9,3]):
        floors=[1]*len(weights)
        caps=[7]*len(weights)
        for total in range(len(weights),7*len(weights)+1):
            actual=m.optimal_ticks(weights,total,floors,caps)
            rates=[max(Fraction(w,d) for w,d in zip(weights,x)) for x in
                   product(*[range(1,8)]*len(weights)) if sum(x)==total]
            assert sum(actual)==total and all(1<=d<=7 for d in actual)
            assert max(Fraction(w,d) for w,d in zip(weights,actual))==min(rates)


def test_infeasible_bounds():
    assert m.optimal_ticks([4,5],1,[1,1],[3,3]) is None
    assert m.optimal_ticks([4,5],6,[1,4],[3,3]) is None
    result=m.optimal_ticks([43,49],407,[120,25],[650,650])
    assert result==[190,217]
    assert m.optimal_ticks([43,49],407,[120,223],[650,650])==[184,223]


def test_default_seam_is_slice1_penalty():
    assert s._phrase_boundary_penalty(["the","door"],1)==18
    assert s._phrase_boundary_penalty(["the","door"],1,temporal=True,budget=84)==336
    assert s._phrase_boundary_penalty(["door","opens"],1)==0
    assert m.contextual_penalty(["the","door"],1)>0
    assert m.contextual_penalty(["Meet","Professor","Jones"],2)>0
    assert m.contextual_penalty(["Wait.","Now"],1)==0


def test_frozen_inventory_and_arm_ceiling(tmp_path):
    root=Path(__file__).resolve().parents[1]
    cases=q.synthetic_cases(root,tmp_path)
    assert len(cases)==36
    assert sum(len(c["arms"]) for c in cases)==156
    assert 156+3*4+2*5<=q.MAX_ARMS
    assert all(q.read(Path(c["input"])/"contract.json")["utterances"] for c in cases)


def test_schedule_aware_reuses_actual_span_not_acoustic_span():
    c={"utterances":[{"id":"a","source_start":1.,"source_end":4.8,
                       "speaker_id":"A","translated_text":"x"*43+" "+"y"*49}]}
    def cue(st,en,text):
        return s.SubtitleCue("a",st,en,text,"A",raw_start=st,raw_end=en,
                    source_intervals=[(1.,4.8)],display_allocation_basis="coarse_event_text_partition")
    a,b=cue(1.,2.8,"x"*43),cue(2.8,4.8,"y"*49)
    refs=[{"occurrence_id":"a","display_occurrence_ids":["a"],"display_event_id":i,
           "disposition":"displayed","display_interval":interval,"effective_event_interval":[1.,4.8],
           "text":text} for i,(interval,text) in enumerate([([1.,2.81],a.text),([2.81,5.07],b.text)])]
    decisions=[]
    actual=m.schedule_aware([a,b],c,s.SubtitleConfig(),{"ass":refs,"srt":refs},decisions)
    assert decisions[0]["state"]=="proposed"
    assert actual[0].start==1. and actual[-1].end==5.07
    assert decisions[0]["proposed_ticks"]==[184,223]
    assert actual[-1].raw_end==4.8 and actual[0].raw_end==actual[1].raw_start
    assert actual[0].source_intervals==actual[1].source_intervals==[(1.,4.8)]
    assert [x.text for x in actual]==["x"*43,"y"*49]


def test_schedule_aware_rejects_format_specific_exposure():
    c={"utterances":[{"id":"a","source_start":1.,"source_end":3.}]}
    cues=[s.SubtitleCue("a",1.,2.,"first","A",raw_start=1.,raw_end=2.,
                      source_intervals=[(1.,3.)],display_allocation_basis="coarse_event_text_partition"),
          s.SubtitleCue("a",2.,3.,"second","A",raw_start=2.,raw_end=3.,
                      source_intervals=[(1.,3.)],display_allocation_basis="coarse_event_text_partition")]
    def rows(end):
        return [{"occurrence_id":"a","display_occurrence_ids":["a"],"display_event_id":i,
                  "disposition":"displayed","display_interval":iv,"effective_event_interval":[1.,3.],
                  "text":cue.text} for i,(iv,cue) in enumerate(zip([[1.,2.],[2.,end]],cues))]
    d=[]
    m.schedule_aware(cues,c,s.SubtitleConfig(),{"ass":rows(4.),"srt":rows(3.)},d)
    assert d[0]["reason"]=="format_specific_or_discontinuous_exposure"
    assert cues[1].end==3.


def test_budget_request_matched_no_reference_leak():
    from scripts import qualify_issue83_budget as b
    root=Path(__file__).resolve().parents[1]
    cases=b.corpus(root)
    assert len(cases)==12
    for c in cases:
        a,z=b.request(c,False),b.request(c,True)
        assert {k:v for k,v in a.items() if k!="messages"}=={k:v for k,v in z.items() if k!="messages"}
        ordinary,conditioned=(json.loads(x["messages"][1]["content"]) for x in (a,z))
        budget=conditioned.pop("display_budget")
        assert ordinary==conditioned and budget["max_characters"]==b.budget(c)
        assert "machine_translation" not in ordinary["target_utterances"][0]
        assert c["english"] not in a["messages"][1]["content"]
        assert b.budget(c)==int(round(c["span_s"]*100)*22//100)


def test_proposal_structural_admission_is_not_semantic_acceptance():
    from scripts import qualify_issue83_budget as b
    c=b.corpus(Path(__file__).resolve().parents[1])[0]
    def reply(uid,text,finish="stop"):
        return {"choices":[{"finish_reason":finish,"message":{"content":json.dumps({"reviews":[
                    {"utterance_id":uid,"corrected_text":text,"reason":"untrusted explanation"}]})}}]}
    # An intentionally false reversal is structurally valid, not semantic truth.
    v=b.decode(c,reply(c["id"],"Let him in."))
    assert v["state"]=="VALID_PROPOSAL" and v["production_admission"] is False
    assert b.decode(c,reply("wrong","Wait."))["state"]=="INVALID"
    assert b.decode(c,reply(c["id"],"Wait.","length"))["state"]=="INVALID"
    assert b.decode(c,reply(c["id"],""))["state"]=="INVALID"


def test_actual_boundary_score_separate_from_weak_vocabulary(tmp_path):
    from scripts.score_issue83_slice2 import boundary_counts
    path=tmp_path/"trial.en.srt"
    path.write_text("1\n00:00:01,000 --> 00:00:02,000\nThe ancient\nsword.\n\n")
    k={"owner":"a","protected_pairs":[["ancient","sword"]]}
    r=[{"occurrence_id":"a","disposition":"displayed","display_interval":[1.,2.],
        "display_event_id":0,"text":"The ancient sword."}]
    assert boundary_counts(path,"srt",r,k)=={"spatial":1,"temporal":0,
        "bad_lines":[("ancient","sword")],"bad_temporal":[]}

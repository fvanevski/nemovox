"""Deterministic contextual comparison tests; no model or private media."""
from copy import deepcopy
import json

import pytest

from scripts.evaluate_issue56_contextual import (
    select_owner, contextualize, windows, uid,
)
from scripts.evaluate_issue56_contrast import payload
from nvidia_transcribe import review_execution as execution


def fixture():
    rows=[{"utterance_id":uid(i),"source_text":f"source{i}",
           "machine_translation":f"primary{i}","proposed_translation":f"proposal{i}"}
          for i in range(7)]
    owner="passage:"+execution.text_digest(json.dumps([uid(2),uid(3)]))
    _,schema=execution.keyed_schema([uid(1),owner,uid(4)])
    data={"recording_context":{"coverage":"complete","representation":"bilingual",
           "columns":["id","speaker","start","end","source","provisional_english"],
           "total_occurrences":7,"included_occurrences":7,
           "dialogue":[[uid(i),"speaker",i,i+1,r["source_text"],r["machine_translation"]]
                       for i,r in enumerate(rows)]},
          "ordered_passage":[{"context_only":True,"row":rows[0]},
             {"key":"d01","atomic":False,"constituents":[rows[1]]},
             {"key":"d02","atomic":True,"constituents":rows[2:4]},
             {"key":"d03","atomic":False,"constituents":[rows[4]]},
             {"context_only":True,"row":rows[5]},
             {"context_only":True,"row":rows[6]}],"advisory_discourse_terms":[]}
    return {"messages":[{"role":"system","content":"v24"},
                        {"role":"user","content":json.dumps(data)}],"schema":schema,"budget":1024}


def test_owner_projection_and_exact_padding():
    req=fixture()
    before=deepcopy(req)
    direct,owner,members=select_owner(req,"d02")
    assert req==before and members==[uid(2),uid(3)]
    aliases,rows,owners=execution.comparison_ownership(payload(direct),direct["schema"])
    assert aliases=={"d01":owner} and owners=={owner:members} and len(rows)==7
    enriched=contextualize(direct,members,[0,5])
    assert enriched["schema"]==direct["schema"] and enriched["messages"][0]==direct["messages"][0]
    data=payload(enriched)
    pair=data.pop("read_only_contextualized_alternatives")
    assert data==payload(direct)
    assert [r["id"] for r in pair["source_passage"]]==[uid(i) for i in range(6)]
    assert [r["id"] for r in pair["original_passage"] if r["target"]]==members
    for i,(a,b) in enumerate(zip(pair["original_passage"],pair["proposal_passage"])):
        assert a["english"]==f"primary{i}"
        assert b["english"]==(f"proposal{i}" if i in (2,3) else f"primary{i}")
    assert "anchors" not in pair and "confidence" not in pair
    with pytest.raises(ValueError):
        contextualize(direct,members,[3,5])


def test_nearest_applicable_anchors_and_shift():
    spec={"target":[3],"bounds":[0,6],"anchors":[1,5],"shifted":[0,4]}
    got=windows(spec,7)
    assert got["immediate"]==[2,4] and got["adaptive"]==[1,5]
    assert got["shifted"]==[0,4] and got["anchor_status"]=="both"
    spec["anchors"]=[1,2,4,5]
    spec.pop("shifted")
    assert windows(spec,7)["adaptive"]==[2,4]


@pytest.mark.parametrize("anchors,status", [([1],"one_sided"),([],"none")])
def test_unanchored_bound_not_promoted_to_confidence(anchors,status):
    got=windows({"target":[3],"bounds":[0,6],"anchors":anchors},7)
    assert got["anchor_status"]==status and got["right_anchor"] is None
    assert got["adaptive"][1]==6


def test_context_mismatch_rejected():
    direct,_,members=select_owner(fixture(),"d02")
    data=payload(direct)
    data["recording_context"]["dialogue"][2][-1]="wrong primary"
    direct["messages"][1]["content"]=json.dumps(data)
    with pytest.raises(ValueError,match="owned source/primary mismatch"):
        contextualize(direct,members,[1,4])


def test_duplicate_immediate_adaptive_projection():
    direct,_,members=select_owner(fixture(),"d02")
    w=windows({"target":[2,3],"bounds":[0,6],"anchors":[1,4]},7)
    assert contextualize(direct,members,w["immediate"])==contextualize(direct,members,w["adaptive"])

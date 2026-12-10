"""Authored synthetic narrative experiment: deterministic contract regressions."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from scripts import qualify_synthetic_narrative as m
from scripts import qualify_narrative_situation as q

ROOT = Path(__file__).resolve().parents[1]

def suite():
    cases,keys,_=m.read_suite(ROOT)
    return cases,keys

def reply(value,finish="stop"):
    return {"choices":[{"finish_reason":finish,"message":{"content":json.dumps(value,ensure_ascii=False)}}]}

def selected(case,choice):
    return reply({case["owner"]:{"preferred":choice,"fallbacks":[],"vetoes":[]}})

def test_frozen_suite_and_counterfactual_exact_wire():
    cases,keys=suite()
    assert len(cases)==24 and len(m.families(keys))==8
    assert set(cases)==set(keys)
    assert len(cases["k08"]["pool"]["original"])==2
    assert keys["k07"]["accept"]==["none"]
    for pair in m.families(keys).values():
        for arm in ("B","X"):
            assert m.selector(cases[pair[0]],m.oracle(cases[pair[0]],arm))[:2]==\
                   m.selector(cases[pair[1]],m.oracle(cases[pair[1]],arm))[:2]
        for arm in ("O","R"):
            assert m.oracle(cases[pair[0]],arm)!=m.oracle(cases[pair[1]],arm)

def test_pair_leakage_detected():
    cases,keys=suite()
    cases["p01b"]["view"]["rows"][6]["source"]="not matched"
    with pytest.raises(ValueError,match="differs outside"):
        m.validate(cases,keys)

def test_key_identity_and_input_allowlist():
    cases,keys=suite()
    case=cases["p01a"]
    payload,_,_,_=m.selector(case,m.oracle(case,"R"))
    assert set(payload)=={"language","local","decisions"}
    assert set(payload["decisions"][0])=={"owner","members","candidates","narrative"}
    assert payload["decisions"][0]["candidates"]==case["pool"]
    assert all(a["source"]==case["view"]["rows"][int(a["evidence_id"][1:])-1]["source"]
               for a in payload["decisions"][0]["narrative"]["support"])
    assert not {"accept","critical","fact","family","variant","answer_keys"} & set(payload)

def test_explicit_none_not_inferred_from_rejected_or_conflicted_choice():
    cases,keys=suite()
    case=cases["k07"]
    good=m.selection(case,None,selected(case,"none"))
    assert good["choice"]=="none" and m.grade(keys["k07"],good)=="acceptable"
    unknown=m.selection(case,None,reply({}))
    assert m.grade(keys["k07"],unknown)=="unavailable"
    bad=m.selection(case,None,reply({case["owner"]:{"preferred":"original","fallbacks":[],
        "vetoes":[{"candidate":"original","kind":"clear_source_contradiction",
                   "basis":"source denies sale","evidence_ids":[]}]}}))
    assert bad["choice"] is None and m.grade(keys["k07"],bad)=="unavailable"

def units(lo,hi,narrative="A plausible narrative situation.",refs=None):
    return {"units":[{"first_owner":"o"+str(lo),"last_owner":"o"+str(hi),
        "narrative":narrative,"supporting_occurrences":refs or []}]}

def test_progressive_reconciliation_exact_same_intervals():
    cases,_=suite()
    view=cases["p06a"]["view"]
    first=m.progress_result(view,[],0,reply(units(1,5)))
    second=m.progress_result(view,first["units"],1,reply({**units(6,10),
                                     "revision_nominations":["a1","foreign","a1"]}))
    third=m.progress_result(view,second["units"],2,reply({**units(11,15),
                                     "revision_nominations":["a2"]}))
    assert second["nominations"]==["a1"]
    assert second["rejected_nomination_count"]==2
    assert [u["unit"] for u in third["units"]]==[1,2,3]
    initial={"units":third["units"],"complete":True}
    unchanged=m.reconcile_result(view,initial,reply({"units":[]}))
    assert m.catalog_context(initial,"u08")==m.catalog_context(unchanged,"u08")
    updated=m.reconcile_result(view,initial,reply(units(6,10,"A later clarification.",["r15"])))
    assert updated["units"][0]==initial["units"][0]
    assert updated["units"][2]==initial["units"][2]
    assert m.catalog_context(updated,"u08")!=m.catalog_context(initial,"u08")
    with pytest.raises(ValueError,match="segmentation"):
        m.reconcile_result(view,initial,reply(units(6,9)))
    with pytest.raises(ValueError,match="gap"):
        m.progress_result(view,first["units"],1,reply(units(7,10)))

def test_partial_global_unit_can_bind_independently():
    cases,_=suite()
    view=cases["p01a"]["view"]
    partial=m.p.catalog_result(view,reply(units(8,8,"A specific referent.",["r1"]),"length"))
    assert not partial["complete"]
    assert m.catalog_context(partial,"u08") is not None
    assert m.catalog_context(partial,"u07") is None

def test_paired_scoring_requires_actual_observed_both_variants():
    cases,keys=suite()
    before={i:{"choice":"original"} for i in cases}
    after={i:{"choice":k["accept"][0]} for i,k in keys.items()}
    result=m.compare(keys,{"B":before,"O":after},"O")
    assert result["pair_repairs"]==8 and result["pair_success"]==8
    assert result["screen_pass"]
    del after["p01b"]
    result=m.compare(keys,{"B":before,"O":after},"O")
    assert result["pairs"]["lexical_polysemy"]["after"] is None
    assert not result["screen_pass"]
    after["k01"]={"choice":"c1"}
    result=m.compare(keys,{"B":before,"O":after},"O")
    assert result["counts"]["control_regressions"]==1 and not result["signal"]

class Mock:
    def __init__(self,informative=False):
        self.receipts=[]
        self.informative=informative

    def __call__(self,stage,prompt,payload,schema,budget=1024,*,cap=None):
        self.receipts.append({"native":{"uncached_prompt_tokens":100,"output_tokens":20,"wall_s":0.1}})
        if stage.startswith("select-"):
            arm,id_=stage.split("-")[1:]
            owner=payload["decisions"][0]["owner"]
            choice="original"
            if self.informative and arm in ("O","R"):
                # Test double supplies a deterministic controlled outcome;
                # live prompts never receive the keys or stage name.
                choice=KEYS[id_]["accept"][0]
            return reply({owner:{"preferred":choice,"fallbacks":[],"vetoes":[]}})
        if stage.startswith("N1-"):
            return reply(units(1,len(payload["owners"])))
        if stage.startswith("N2-"):
            lo=int(payload["required_start"][1:])
            hi=int(payload["allowed_group_end"][-1][1:])
            return reply(units(lo,hi))
        assert stage.startswith("N3-")
        return reply({"units":[]})

CASES,KEYS=suite()

def test_conditional_execution_and_exact_reuse_no_extra_calls():
    call=Mock()
    result=m.execute(call,CASES,KEYS)
    assert not result["phase2_authorized_by_signal"]
    assert result["physical_phase1"]==80 and result["physical_phase2"]==0
    assert result["ledger"]["select-B-p01b"]["mode"]=="EXACT_REQUEST_REUSE"
    assert result["ledger"]["select-X-p01b"]["mode"]=="EXACT_REQUEST_REUSE"
    assert all(x["max_tokens"]==m.SELECT_CAP for x in result["requests"].values())

def test_full_execution_schedule_and_no_false_revision_exposure():
    result=m.execute(Mock(True),CASES,KEYS)
    assert result["phase2_authorized_by_signal"]
    assert result["physical_phase1"]==80
    assert result["physical_phase2"]<=106
    assert result["cost"]["physical"]<=m.CAP
    assert len(result["outcomes"]["N1"])==24
    assert len(result["outcomes"]["N2"])==10
    assert len(result["outcomes"]["N3"])==6
    assert all(x["actual_changed_context"] is False for x in result["revision_exposure"].values())
    assert all(result["ledger"]["select-N3-"+i]["mode"]=="EXACT_REQUEST_REUSE"
               for i in m.intended(KEYS,"N3"))
    assert all(r["max_tokens"]==(m.SELECT_CAP if name.startswith("select-") else m.CAT_CAP)
               for name,r in result["requests"].items())

def test_cost_stop_does_not_resample_or_invent_decisions(monkeypatch):
    monkeypatch.setattr(m,"WALL_STOP_S",0.05)
    result=m.execute(Mock(),CASES,KEYS)
    assert result["cost_stop"] and result["cost"]["physical"]==1
    assert not result["phase2_authorized_by_signal"]
    assert result["outcomes"]["B"]["p01b"]["choice"]=="original"
    assert result["outcomes"]["O"]["p01a"]["choice"] is None

def test_shared_request_default_unchanged():
    payload,schema,*_=m.selector(CASES["p01a"],None)
    assert q.request("select-B",m.SELECT,payload,schema,1024)==\
           q.request("select-B",m.SELECT,payload,schema,1024,cap=q.stage_cap("select-B"))

"""CPU-only control, admission, owner/authority and budget tests for E."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

HERE=Path(__file__).resolve().parents[1]/".handoff/issue-113"
sys.path.insert(0,str(HERE))
try:
    import candidate_admission as e
finally:
    sys.path.pop(0)


def reply(value):
    return {"choices":[{"finish_reason":"stop","message":{"content":json.dumps(value,ensure_ascii=False)}}]}


def verdict(r,swap=False):
    adequate={e.ROLES[1-i if swap else i] for i in r["adequate"]}
    preferred=next((role for role in e.ROLES if role in adequate),"none")
    return {"preferred":preferred,"fallbacks":[],
            "vetoes":[{"candidate":role,"kind":"material_source_contradiction",
                       "basis":"Concrete fixture contradiction","source_ids":[r["id"]]}
                      for role in e.ROLES if role not in adequate],"reason":"fixture verdict"}


def evaluate(r,swap=False):
    rows,i,p=e.scenario(r,swap)
    payload,aliases,schema=e.explicit_payload(e.comparison_payload(rows,i,p))
    d=e.preference(reply({"decisions":{"d01":verdict(r,swap)}}),payload,aliases,schema)
    return d,e.admission(d,rows[i]["english"],p)


def test_frozen_controls_and_role_swap():
    rows=e.controls()
    assert len(rows)==24 and len(e.variants(rows))==32
    assert len({r["pair"] for r in rows})==12
    for r in rows[:8]:
        a,i,p=e.scenario(r)
        b,j,q=e.scenario(r,True)
        assert i==j and a[i]["english"]==q and b[j]["english"]==p
        assert a[:i]==b[:i] and a[i+1:]==b[j+1:]
        assert a[i]["source"]==b[j]["source"]
    assert rows[0]["source"]==rows[1]["source"]
    assert rows[0]["before"]!=rows[1]["before"]
    assert rows[0]["adequate"]!=rows[1]["adequate"]


def test_same_candidate_pool_binary_and_explicit():
    r=e.controls()[0]
    rows,i,p=e.scenario(r)
    base=e.comparison_payload(rows,i,p)
    explicit,aliases,schema=e.explicit_payload(base)
    assert aliases=={"d01":r["id"]}
    assert explicit["ordered_passage"][0]["constituents"]==base["complete_target_passage"]
    assert explicit["context_before"]==base["context_before"]
    assert explicit["context_after"]==base["context_after"]
    assert explicit["joined_primary_passage"]==base["joined_primary_passage"]
    assert explicit["joined_candidate_passage"]==base["joined_candidate_passage"]
    assert "comparisons" not in explicit
    assert all(k not in json.dumps(explicit) for k in ('"key"'+": "+json.dumps(r["key"]),'"adequate"','"repair_answers"'))
    bad=deepcopy(base)
    bad["comparisons"][0]["proposed_translation"]="not the actual candidate"
    with pytest.raises(RuntimeError):
        e.explicit_payload(bad)


def test_none_is_unresolved_not_semantic_admission():
    r=e.controls()[8]
    decision,out=evaluate(r)
    assert decision["preferred"]=="none"
    assert out=={"status":"unresolved","selected":r["candidates"][0],
                 "selected_role":None,"repair_eligible":True}
    # Identical allocations cannot evade a veto by using another role.
    d=deepcopy(decision)
    d["preferred"]="proposal"
    d["vetoes"]=d["vetoes"][:1]
    d["selection_status"]="admitted"
    assert e.admission(d,"identical","identical")["status"]=="unresolved"


def test_invalid_veto_reference_and_vetoed_fallback_fail_closed():
    r=e.controls()[0]
    rows,i,p=e.scenario(r)
    payload,aliases,schema=e.explicit_payload(e.comparison_payload(rows,i,p))
    v=verdict(r)
    v["vetoes"][0]["source_ids"]=["unobserved"]
    with pytest.raises(RuntimeError):
        e.preference(reply({"decisions":{"d01":v}}),payload,aliases,schema)
    v=verdict(r)
    v["fallbacks"]=["proposal"]
    with pytest.raises(RuntimeError):
        e.preference(reply({"decisions":{"d01":v}}),payload,aliases,schema)


def test_synthetic_gate_requires_both_defect_recognition_and_role_invariance():
    controls=e.controls()
    records=[]
    for r,swap in e.variants(controls):
        decision,out=evaluate(r,swap)
        records.append({"id":r["id"],"swap":swap,"decision":decision,"outcome":out})
    assert e.synthetic_decision_gate(controls,records)["pass"]
    bad=deepcopy(records)
    bad[1]["outcome"]["selected_role"]="original"
    assert not e.synthetic_decision_gate(controls,bad)["pass"]
    bad=deepcopy(records)
    bad[0]["decision"]["eligible_fallbacks"]=["proposal"]
    assert e.synthetic_decision_gate(controls,bad)["false_admissions"]==1


def test_repair_gate_is_positive_sufficient_not_exact_string_semantic_failure():
    items=e.controls()
    neither=[r for r in items if r["kind"]=="neither"]
    records=[{"id":r["id"],"result":{"outcome":{"status":"admitted","selected_role":"repair",
                "selected":r["repair_answers"][0]}}} for r in neither]
    assert e.repair_gate(items,records)["automatic_continuation"]
    records[-1]["result"]["outcome"]={"status":"unresolved","selected":neither[-1]["candidates"][0],
                                    "selected_role":None}
    assert e.repair_gate(items,records)["automatic_continuation"]
    records[-1]["result"]["outcome"]={"status":"admitted","selected_role":"repair",
                                    "selected":"A new ungraded paraphrase."}
    result=e.repair_gate(items,records)
    assert result["positively_verified"]==7
    assert result["central_assessment_required"] and not result["automatic_continuation"]
    assert e.norm("Don't go.")!=e.norm("Do go.")


def test_source_only_context_and_exact_citations():
    from nvidia_transcribe import source_interpretation as si
    r=e.controls()[0]
    rows,i,_=e.scenario(r)
    view=e.source_view(rows,i,full=True)
    masked=e.source_view(rows,i,full=False)
    assert len(view["source_rows"])==2 and len(masked["source_rows"])==1
    assert masked["source_rows"][0]==view["source_rows"][1]
    assert "machine_translation" not in json.dumps(view)
    assert r["candidates"][0] not in json.dumps(view)
    payload={"interpretation":{"i01":{"core":"Named person has arrived","h1":"Named person",
             "h2":"","material_uncertainty":"","incidental_uncertainty":"",
             "support":[{"source_id":r["id"],"quote":r["source"]}]}}}
    assert si._parse(reply(payload),view,"interpretation")["i01"]["core"]
    with pytest.raises(RuntimeError):
        e.validate_support([{"source_id":rows[0]["id"],"quote":rows[0]["source"]}],view)
    with pytest.raises(RuntimeError):
        e.validate_support([{"source_id":r["id"],"quote":"invented text"}],view)


def test_repair_cannot_replay_or_accept_foreign_owner():
    r=e.controls()[8]
    rows,i,p=e.scenario(r)
    decision,out=evaluate(r)
    class Fake:
        def __init__(self,text):
            self.calls=[]
            self.text=text
        def call(self,uid,stage,messages,schema):
            self.calls.append(stage)
            payload=json.loads(messages[-1]["content"])
            assert "repair_answers" not in payload and "key" not in payload
            if stage=="repair":
                return reply({"owner":uid,"status":"candidate","text":self.text,"reason":"fixture"})
            return reply({"owner":uid,"admissible":True,"reason":"fixture",
                          "support":[{"source_id":uid,"quote":r["source"]}]})
    f=Fake(r["candidates"][1])
    assert e.repair(f,rows,i,p,decision,out)["outcome"]["status"]=="unresolved"
    assert f.calls==["repair"]
    f=Fake(r["repair_answers"][0])
    assert e.repair(f,rows,i,p,decision,out)["outcome"]["selected_role"]=="repair"
    assert f.calls==["repair","repair-check"]
    with pytest.raises(RuntimeError):
        e.repair_result(reply({"owner":"foreign","status":"candidate","text":"wrong","reason":"bad"}),r["id"])


def test_budget_guard_default_and_campaign_limit(tmp_path):
    r=e.controls()[0]
    rows,i,p=e.scenario(r)
    g=e.cq.ReviewGuard(rows,{r["id"]},tmp_path,tmp_path,float("inf"))
    assert g.physical_limit==2
    assert e.BUDGET["review_requests"]==2*32+16+2*8+60+2*12==180
    assert e.BUDGET["review_context"]==180*262144
    assert e.BUDGET["review_output"]==180*e.cq.CAP
    assert e.BUDGET["mt_requests"]==e.BUDGET["asr"]==e.BUDGET["retries"]==0
    g.physical_limit=1
    g.count=1
    class NoCall:
        def complete(self,**kwargs):
            raise AssertionError("must not execute")
    with pytest.raises(RuntimeError):
        e.Session(NoCall(),g).call(r["id"],"admission",[],{})

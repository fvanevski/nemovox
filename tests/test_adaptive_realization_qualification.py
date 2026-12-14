from copy import deepcopy
from pathlib import Path
import pytest
from scripts import qualify_adaptive_realization as q

def test_frozen_synthetic_geometry():
    groups=list(q.authored(Path(__file__).resolve().parents[1]))
    assert len(groups)==12
    assert sum(len(labels) for _,_,_,_,labels in groups)==35
    assert {family for _,family,_,_,_ in groups}==set(q.ar.CLASSES)
    for gid,family,c,idx,labels in groups:
        assert len(idx)==3
        assert all(x["gradable"] and x["checks"] for x in labels.values())

def value(checks,other=None):
    return {"checks":checks,"critical_material_defects":[],"other_material_defects":other or [],"basis":"Fixture adjudication"}

def test_propositional_scoring_and_directional_defects():
    criteria={"gradable":True,"protected":True,"checks":["retain role","retain quantity"]}
    assert q.grade(value(["pass","pass"]),criteria)=="adequate"
    assert q.transition(value(["fail","pass"]),value(["pass","pass"]),criteria)["repair"]==1
    assert q.transition(value(["fail","pass"]),value(["pass","fail"]),criteria)["new_material_defect"]==1
    assert q.transition(value(["pass","pass"]),value(["uncertain","pass"]),criteria)["new_material_defect"]==1
    assert q.transition(value(["fail","pass"],["wrong name"]),value(["fail","pass"],["wrong actor"]),criteria)["new_material_defect"]==1
    assert q.transition(value(["uncertain","pass"]),value(["pass","pass"]),criteria)["repair"]==0

def test_synthetic_only_class_may_qualify_and_prefers_B():
    groups=[{"id":f"s{i}","cohort":"synthetic","family":"roles"} for i in range(3)]
    plan={"groups":groups};labels={"owners":{}};blind={"owners":{}};mapping={};grades={"schema":q.SCHEMA,
        "assessed_without_mapping":True,"assessor":"fixture","owners":{}}
    results={}
    for i,g in enumerate(groups):
        gid=g["id"];key=gid+":u"
        c={"gradable":True,"protected":True,"checks":["meaning"]}
        labels["owners"][key]=c
        blind["owners"][key]={"criteria":c,"alternatives":{"v0":["a"],"v1":["b"]}}
        mapping[key]={arm:"v0" if arm in ("A0","A") else "v1" for arm in q.ARMS}
        grades["owners"][key]={"v0":value(["fail"] if i<2 else ["pass"]),
                                "v1":value(["pass"])}
        n=[{"ids":["u"],"class":"roles"}] if i<2 else []
        cost={arm:{"cost":{"physical":2 if arm=="B" else 3,"work_tokens":100,"native_wall_s":1.}}
              for arm in ("B","C")}
        results[gid]={"nominations":n,"treatments":{"u":cost} if n else {},
            "baseline_costs":{arm:{"physical":2,"work_tokens":1000,"native_wall_s":10.} for arm in ("A0","A")}}
    summary={"status":"complete","preservation":True}
    out=q.evaluate(plan,labels,blind,mapping,grades,results,summary)
    assert out["screen_pass"] and out["qualified_policy"]=={"roles":"B"}
    assert out["natural_families"]==0
    # An ordinary nomination-only deterioration on a no-signal protected
    # owner is a real confound and blocks the prospective combined route.
    key="s2:u"
    grades["owners"][key]["v0"]=value(["pass"])
    grades["owners"][key]["v1"]=value(["fail"])
    mapping[key]={"A0":"v0","A":"v1","B":"v1","C":"v1"}
    out=q.evaluate(plan,labels,blind,mapping,grades,results,summary)
    assert not out["screen_pass"] and out["qualified_policy"]=={}


def test_proportionate_new_noncritical_defect_only_on_already_defective_unprotected_owner():
    c={"gradable":True,"protected":False,"checks":["supported core"]}
    a=value(["fail"],["old ancillary defect"])
    b=value(["fail"],["different ancillary defect"])
    delta=q.transition(a,b,c)
    assert delta["new_material_defect"]==1 and delta["hard_regression"]==0
    assert delta["tolerable_other_regression"]==1
    assert q.transition(a,b,{**c,"protected":True})["hard_regression"]==1
    b["critical_material_defects"]=["invented precise identity"]
    assert q.transition(a,b,c)["hard_regression"]==1

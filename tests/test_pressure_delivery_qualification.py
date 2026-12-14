from copy import deepcopy
from pathlib import Path
from scripts import qualify_pressure_delivery as q


def test_authored_complete_owners_and_frozen_keys():
    groups=list(q.authored(Path(__file__).resolve().parents[1]))
    assert len(groups)==12
    assert sum(len(x[2]["utterances"]) for x in groups)==36
    assert sum(len(x[5]) for x in groups)==35
    for gid,family,c,obs,indices,labels in groups:
        assert set(labels)=={gid+":"+":".join(q.connected_units.uid(c["utterances"][i]) for i in block)
                            for block in q.connected_units.groups(c["utterances"])}
        assert q.presentation.admit_observations(obs,c["source"])==obs


def test_pressure_grade_preserves_consequential_meaning():
    c={"gradable":True,"protected":True,"checks":["agency","quantity"]}
    a={"checks":["pass","pass"],"other_material_defects":[],"basis":"supported"}
    b=deepcopy(a);b["checks"][1]="fail"
    assert q.grade(a,c)=="adequate" and q.new_defect(a,b,c)
    b["checks"][1]="uncertain"
    assert q.new_defect(a,b,c)
    assert not q.new_defect(a,a,c)


def geometry(cps):
    def event(uid,rate):
        return {"ids":[uid],"unit_ids":[uid],"event":["0:00:01.00","0:00:02.00",0,"Main","A",None,"Text"],
                "characters":len("Text"),"cps":rate,"seconds":1.,"conflicts":[]}
    x={"events":[event("u",cps),event("v",28.89)],"nondisplay":[]}
    return {"ass":deepcopy(x),"srt":deepcopy(x)}


def test_protected_pressure_regression_and_actual_paired_gain():
    a=geometry(35.);b=geometry(24.)
    assert q.paired_gain(a,b,"u",{"target_cps":18.})
    assert not q.delivery_regressions(a,b,{"u":{}})
    b["ass"]["events"][1]["cps"]=30.56
    assert any(x["owner"]=="v" for x in q.delivery_regressions(a,b,{"u":{}}))
    b=geometry(24.);b["srt"]["events"][0]["cps"]=34.
    assert q.paired_gain(a,b,"u",{"target_cps":18.}) is None


def test_preference_has_no_automatic_credit_for_semantic_tie():
    a=geometry(30.);b=geometry(24.)
    b["ass"]["events"][1]["conflicts"].append("placement_caption_region_conflict")
    assert q.delivery_regressions(a,b,{"u":{}})


def test_natural_window_is_geometry_only_and_complete():
    rows=[{"id":str(i),"source_start":float(i),"source_end":i+.9} for i in range(20)]
    selected=q.natural_window(rows,{"18":{}})
    assert 18 in selected and 6<=len(selected)<=12


def test_runtime_mismatch_observed_then_exact_restored(tmp_path,monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace
    expected={"identity":"frozen","files":{"engine":{"sha256":"a"}}}
    rejected={"identity":"other","files":{"engine":{"sha256":"b"}}}
    seen=[]
    @contextmanager
    def managed(*a,**kw):
        obs=[rejected,expected][len(seen)]
        seen.append(obs)
        yield SimpleNamespace(qwen_snapshot=obs)
    monkeypatch.setattr(q,"managed_text_client",managed)
    monkeypatch.setattr(q,"runtime_projection",lambda snapshot:snapshot)
    monkeypatch.setattr(q,"require_campaign_runtime",lambda client,runtime:None)
    ledger=q.Ledger();life=SimpleNamespace(selected_stages=[])
    with q.admitted_runtime(life,None,expected,tmp_path,ledger):
        assert len(seen)==2 and ledger.calls==0
    assert q.read(tmp_path/"runtime-admission-1.json")["changed_components"]==["identity","files"]
    assert q.read(tmp_path/"runtime-admission-2.json")["changed_components"]==[]


def test_runtime_persistent_mismatch_never_yields(tmp_path,monkeypatch):
    import pytest
    from contextlib import contextmanager
    from types import SimpleNamespace
    @contextmanager
    def managed(*a,**kw):
        yield SimpleNamespace(qwen_snapshot={"identity":"wrong"})
    monkeypatch.setattr(q,"managed_text_client",managed)
    monkeypatch.setattr(q,"runtime_projection",lambda x:x)
    ledger=q.Ledger();life=SimpleNamespace(selected_stages=[])
    with pytest.raises(ValueError,match="Frozen campaign runtime drift"):
        with q.admitted_runtime(life,None,{"identity":"frozen"},tmp_path,ledger):
            pytest.fail("Runtime drift admitted")
    assert ledger.stopped and ledger.calls==0

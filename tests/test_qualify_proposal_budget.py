"""CPU regressions for #69 integrated proposal-budget research driver."""
from copy import deepcopy
import json
from types import SimpleNamespace
import pytest
from scripts import qualify_proposal_budget as q
from scripts.qualify_ninfer_successor import fixture
from nvidia_transcribe.semantic_processing import StageInference

class Snapshot:
    identity="fixture_identity"
    def receipt(self):
        return {"identity":self.identity}

class Resource:
    endpoint="http://127.0.0.1:8001/v1"
    model="chat"
    def fingerprint(self): return "fixture"

def test_real_initial_capture_only_changes_budget(monkeypatch):
    rows=fixture()
    item={"language":"fr","selected_ids":q.target_ids(rows)}
    def forbidden(*args,**kwargs):
        pytest.fail("offline capture dispatched native HTTP")
    monkeypatch.setattr(q.native,"read_response",forbidden)
    a=q.initial_wire(rows,item,Resource(),Snapshot(),"A")
    b=q.initial_wire(rows,item,Resource(),Snapshot(),"B")
    q.pair_wires(a,b)
    assert a["thinking"]["budget_tokens"]==2048
    assert b["thinking"]["budget_tokens"]==1024
    assert q.config(Resource(),"A").semantic_processing.comparison==StageInference("xhigh",1024,8192)
    assert q.config(Resource(),"B").semantic_processing.comparison==StageInference("xhigh",1024,8192)
    assert "Acquisition is disabled: return kind none" in a["system"]
    bad=deepcopy(b)
    bad["messages"][-1]["content"]+=" "
    with pytest.raises(ValueError): q.pair_wires(a,bad)

def test_fixed_schedule_and_no_fr_only_replay():
    s=q.schedule_for({k:{} for k in q.LANGS})
    assert len(s)==12
    assert [(r["arm"],r["rep"]) for r in s[4:8]]==[("B",1),("A",1),("A",2),("B",2)]
    assert len(q.schedule_for({"zh":{}}))==4
    with pytest.raises(ValueError): q.schedule_for({"fr":{}})

def test_no_partial_atomic_group():
    rows=fixture()
    assert q.target_ids(rows)==[q.cu.uid(r) for r in rows]
    assert len(q.cu.groups(rows)[0])==2

def test_strict_call_controls():
    a=q.initial_wire(fixture(),{"language":"fr","selected_ids":q.target_ids(fixture())},
                     Resource(),Snapshot(),"A")
    kw=q.prior.body_kwargs(a)
    kw["strict_reasoning_effort"]=True
    assert q.wire_for(kw,"A")[1]==a
    for change in ({"retry_max_tokens":16384},{"thinking_budget":1024},{"temperature":0.1},
                   {"max_tokens":4096}):
        with pytest.raises(ValueError): q.wire_for({**kw,**change},"A")

def test_transfer_never_copies_raw_native_token_arrays():
    for obj in ({"result":{"generated_token_ids":[1,2]}},
                {"message":{"reasoning_content":"private"}},
                {"arbitrary":[1]*100}):
        with pytest.raises(ValueError): q.safe_projection(obj)
    assert q.safe_projection({"projection":{"model_thinking_tokens":1024}})

def test_cost_incomplete_and_real_recovery_penalty():
    plan={"cohorts":{"fr":{}}}
    def job(arm,rep,n=1,good=True):
        r={"wall_s":10 if arm=="A" else 6,"output_tokens":1000 if arm=="A" else 600,
           "prompt_tokens":100,"cached_prompt_tokens":0,"computed_prefill_tokens":100,
           "model_thinking_tokens":100,"thinking_control_tokens":0}
        return {"language":"fr","arm":arm,"rep":rep,"status":"COMPLETE" if good else "CAPPED",
                "attempts":[{"stage":"proposal","receipt":r} for _ in range(n)],
                "release":{"wall_s":20 if arm=="A" else 15,"sampled_owned_peak_mib":27000}}
    jobs=[job(a,r) for a in ("A","B") for r in (1,2)]
    assert q.cost_screens(jobs,plan)[0]["screen"]=="PASS"
    assert q.cost_screens(jobs[:-1],plan)[0]["screen"]=="INCOMPLETE"
    # Additional actual required comparison is an endogenous treatment outcome;
    # its measured total cost counts. Additional recovery burden is a gate.
    jobs[-1]=job("B",2)
    jobs[-1]["proposal_recovery_count"]=1
    assert q.cost_screens(jobs,plan)[0]["screen"]=="FAIL"
    jobs[-1]=job("B",2)
    jobs[-1]["attempts"].append({"stage":"comparison","receipt":{
        **jobs[-1]["attempts"][0]["receipt"],"wall_s":1,"output_tokens":100}})
    assert q.cost_screens(jobs,plan)[0]["screen"]=="PASS"
    jobs[-1]=job("B",2,good=False)
    assert q.cost_screens(jobs,plan)[0]["screen"]=="FAIL"

def test_blind_mapping_separate_and_missing_result_explicit():
    rows=fixture()
    item={"selected_ids":q.target_ids(rows),"groups":[[q.cu.uid(r) for r in rows]]}
    plan={"commit":"a"*40,"cohorts":{"fr":item}}
    blind,mapping=q.blinded([],plan,{"fr":rows})
    assert len(mapping)==4
    assert all(o["rows"] is None for c in blind["cases"] for o in c["outputs"])
    assert all("arm" not in o for c in blind["cases"] for o in c["outputs"])

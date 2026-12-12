"""Host-independent guards for the frozen slice-3 continuation."""
import pytest
from scripts import qualify_issue80_continuation as c


def test_task_inventory_disjoint_and_priority():
    assert len(c.PRIOR_COMPLETED)==26
    assert len(c.TASKS)==40
    assert len(set(c.TASKS))==len(c.TASKS)
    assert not set(c.PRIOR_COMPLETED)&set(c.TASKS)
    assert c.TASKS[0]=="p01/pressure_off"
    assert c.TASKS[-1]=="c12/compact"
    assert c.frozen.LIMITS["reserved"]-c.PRIOR_COST["reserved"]==72


def test_reconciled_wire_fail_closed():
    first={"messages":[{"role":"user","content":"fixture"}]}
    second={"messages":[{"role":"user","content":"original supplement"}]}
    expected=[c.frozen.digest(first),c.frozen.digest(second)]
    c.retry_wire(0,first,expected)
    c.retry_wire(1,second,expected)
    with pytest.raises(ValueError,match="different frozen request"):
        c.retry_wire(1,first,expected)


def test_cumulative_ceiling(monkeypatch):
    monkeypatch.setattr(c.time,"monotonic",lambda: 2000.)
    c.bounds(dict(c.PRIOR_COST),2000.-c.PRIOR_ELAPSED,before=True)
    with pytest.raises(ValueError,match="ceiling"):
        c.bounds(dict(c.PRIOR_COST),2000.-3601.)
    bad={**c.PRIOR_COST,"reserved":121}
    with pytest.raises(ValueError,match="ceiling"):
        c.bounds(bad,2000.-c.PRIOR_ELAPSED)
    reset={**c.PRIOR_COST,"reserved":0}
    with pytest.raises(ValueError,match="ceiling"):
        c.bounds(reset,2000.-c.PRIOR_ELAPSED)


def test_reconciled_arm_preserves_original_budget(monkeypatch):
    def invoke(*args,**kw):
        assert c.frozen.ARM_LIMITS["reserved"]==17
        raise ValueError("simulated admission failure")
    before=dict(c.frozen.ARM_LIMITS)
    monkeypatch.setattr(c.frozen,"run_arm",invoke)
    with pytest.raises(ValueError,match="simulated"):
        c.run_reconciled_arm(expected_wire=[])
    assert c.frozen.ARM_LIMITS==before


def test_original_regular_path_and_startup_reconciliation(tmp_path):
    import json
    from pathlib import Path

    prior=tmp_path/"prior"
    arm=prior/"c10/off"
    arm.mkdir(parents=True)
    owned=tmp_path/"owned"
    owned.mkdir()
    output=tmp_path/"output"
    output.mkdir(mode=0o700)

    def put(path, value):
        path.write_text(json.dumps(value),encoding="utf-8")
        return path
    first={"messages":[{"role":"user","content":"initial"}]}
    second={"messages":[{"role":"user","content":"supplement"}]}
    files={
        "cost.json":{"terminal":False,"attempts":[],"cost":{"reserved":1,"work_tokens":0,"native_wall_s":0.0}},
        "lifecycle.json":[{"ready":False,"stage_completed":False,"gpu_restored":True}],
        "report.json":{"native_attempts":[],"status":"completed_with_errors"},
        "checkpoint.json":{},"runtime.json":{},"provider.json":{},
        "call-001.fixture.json":{"request_sha256":c.frozen.digest(first)},
        "call-001.request.json":first,
        "call-002.intent.json":{"reservation":1,"request_sha256":c.frozen.digest(second)},
        "call-002.request.json":second,
    }
    commitments={}
    for name,value in files.items():
        commitments[name]=c.sha_file(put(arm/name,value))
    request=put(owned/"requests-private.jsonl",{"event":"startup_config"})
    worker=owned/"worker-private.log"
    worker.write_text("FATAL server failed during startup | Device budget cannot hold model weights and required execution resources\n")
    config=owned/"selected.toml"
    config.write_text("test = true\n")
    receipt={"owned_scratch":str(owned),
             "request_log":{"bytes":request.stat().st_size,"sha256":c.sha_file(request)},
             "startup_log":{"original_bytes":worker.stat().st_size,"original_sha256":c.sha_file(worker)},
             "verified_private_config_sha256":c.sha_file(config)}

    class Archive:
        def original(self,root,relative):
            path=c.regular(root/relative)
            c.require(c.sha_file(path)==commitments[Path(relative).name],"test original mismatch")
            return path
        def json(self,name):
            assert name=="failed-owned-startup.json"
            return receipt
    a=Archive()
    for i,name in enumerate((".checkpoint.json.ninfer-inflight",".checkpoint.json.ninfer-terminal",
                             ".checkpoint.json.basalt-inflight","call-002.response.json")):
        (arm/name).write_text("unexpected")
        with pytest.raises(ValueError,match="Native attempt"):
            c.reconcile_startup(prior,a,output)
        (arm/name).unlink()
    original=request.read_bytes()
    request.write_bytes(original+b'\n{"event":"request_start"}\n')
    with pytest.raises(ValueError,match="commitment mismatch"):
        c.reconcile_startup(prior,a,output)
    request.write_bytes(original)
    reconciled=c.reconcile_startup(prior,a,output)
    assert reconciled["original_wrapper_terminal"] is False
    assert reconciled["original_reservation_retained"]==1
    assert reconciled["expected_wire"]==[c.frozen.digest(first),c.frozen.digest(second)]
    assert c.read(arm/"cost.json")["terminal"] is False
    link=tmp_path/"link"
    link.symlink_to(request)
    with pytest.raises(ValueError,match="regular file"):
        c.regular(link)

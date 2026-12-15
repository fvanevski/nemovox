"""Qualification procedure tests; no media, models or live host calls."""
from types import SimpleNamespace
import time

import pytest
from scripts import qualify_practical_review as q


@pytest.mark.parametrize("length,missing,expected", [
    # Ten occurrences can be exactly centered; twelve cannot. Distance
    # precedes length under the frozen protocol.
    (18, None, list(range(4,14))),
    # Equal-center windows of lengths 8 and 12: prefer the larger.
    (16, None, list(range(2,14))),
    # The invalid group excludes the center. Equal-distance six-row
    # windows on either side: prefer the earlier one.
    (18, 8, list(range(2,8))),
])
def test_window_uses_center_complete_groups(monkeypatch, length, missing, expected):
    rows=[{"source_start":i,"source_end":i+0.5} for i in range(length)]
    groups=[[i,i+1] for i in range(0,length,2)]
    monkeypatch.setattr(q.connected_units,"groups",lambda _:groups)
    if missing is not None:
        rows[missing]["source_start"]=None
    selected=q.window(rows)
    assert selected==expected
    assert 6<=len(selected)<=12 and missing not in selected
    assert all(not set(g).intersection(selected) or set(g)<=set(selected) for g in groups)


def test_budget_reserves_before_dispatch_and_latches_failure(tmp_path):
    tmp_path.chmod(0o700)
    seen=[]
    class Client:
        def complete(self,**kwargs):
            seen.append((tmp_path/"call-001.intent.json").exists())
            raise RuntimeError("test unknown outcome")
    b=q.Budget(Client(),tmp_path,{"reserved":0,"native_wall_s":0.0,"work_tokens":0},time.monotonic())
    with pytest.raises(RuntimeError):
        b.complete(retry_max_tokens=16384)
    assert seen==[True] and b.cost["reserved"]==2 and b.stop
    assert (tmp_path/"call-001.failure.json").exists()
    with pytest.raises(ValueError,match="budget exhausted"):
        b.complete()
    assert seen==[True]


def test_exposure_inventory_fails_closed_before_admission(monkeypatch):
    monkeypatch.setattr(q,"admitted",lambda _:pytest.fail("must not admit exposed input"))
    exposed="a"*64
    inv={"schema":q.SCHEMA,"exposure_inventory_complete":True,"scope":"test",
         "exposed":[{"parent_media_sha256":exposed,"evidence_sha256":"b"*64}],
         "inputs":[{"language":"ja","parent_media_sha256":exposed}]}
    with pytest.raises(ValueError,match="independent ja"):
        q.select(inv)
    inv["exposure_inventory_complete"]=False
    with pytest.raises(ValueError,match="Unestablished"):
        q.select(inv)

def test_runtime_rolling_admission_and_frozen_comparison(tmp_path):
    from test_qwen4_rolling import installation
    resource,binary,checkpoint,config=installation(tmp_path)
    old=q.Qwen4Snapshot.observe(resource)
    binary.write_bytes(b"new-engine")
    current=q.observe_runtime(resource,tmp_path/"runtime-observation.json")
    assert current["identity"]!=old.identity
    assert q.read(tmp_path/"runtime-observation.json")["changed_components"]==[]
    actual=q.Qwen4Snapshot.observe(resource)
    client=SimpleNamespace(execution_fingerprint=actual.identity,execution_receipt=actual.receipt())
    q.require_campaign_runtime(client,current)
    checkpoint.write_bytes(b"new-checkpoint")
    changed=q.Qwen4Snapshot.observe(resource)
    client=SimpleNamespace(execution_fingerprint=changed.identity,execution_receipt=changed.receipt())
    with pytest.raises(ValueError,match="Frozen campaign runtime drift"):
        q.require_campaign_runtime(client,current)


def test_runtime_observations_reject_intra_admission_change(tmp_path,monkeypatch):
    from test_qwen4_rolling import installation
    resource,binary,checkpoint,config=installation(tmp_path)
    original=q.Qwen4Snapshot.observe
    calls=[]
    def observe(resource):
        if calls:
            binary.write_bytes(b"new-engine")
        calls.append(True)
        return original(resource)
    monkeypatch.setattr(q.Qwen4Snapshot,"observe",observe)
    with pytest.raises(ValueError,match="Installation changed during campaign admission"):
        q.observe_runtime(resource,tmp_path/"runtime-observation.json")
    evidence=q.read(tmp_path/"runtime-observation.json")
    assert evidence["changed_components"]==["identity","files"]
    assert evidence["selected_identity"] is None
    assert evidence["status"]=="blocked_installation_drift"
    assert evidence["observations"][0]["identity"]!=evidence["observations"][1]["identity"]



def test_campaign_rejects_old_content_bound_policy_even_with_matching_other_fields(tmp_path):
    from test_qwen4_rolling import installation
    resource, _, _, _ = installation(tmp_path)
    expected=q.observe_runtime(resource,tmp_path/"runtime-observation.json")
    actual=q.Qwen4Snapshot.observe(resource)
    client=SimpleNamespace(execution_fingerprint=actual.identity,execution_receipt=actual.receipt())
    q.require_campaign_runtime(client,expected)
    with pytest.raises(ValueError,match="Frozen campaign runtime drift"):
        q.require_campaign_runtime(client,{**expected,"policy":"ninfer_qwen4_rolling/v3"})
    assert "sha256" not in expected["files"]["checkpoint"]

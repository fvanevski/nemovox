"""Qualification procedure tests; no media, models or live host calls."""
from types import SimpleNamespace
import time

import pytest
from scripts import qualify_practical_review as q


def test_window_uses_center_complete_groups(monkeypatch):
    rows=[{"source_start":i,"source_end":i+0.5} for i in range(18)]
    groups=[[i,i+1] for i in range(0,18,2)]
    monkeypatch.setattr(q.connected_units,"groups",lambda _:groups)
    selected=q.window(rows)
    assert len(selected)==12 and selected==list(range(2,14))
    assert all(not set(g).intersection(selected) or set(g)<=set(selected) for g in groups)
    rows[8]["source_start"]=None
    selected=q.window(rows)
    assert 8 not in selected and len(selected)>=6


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

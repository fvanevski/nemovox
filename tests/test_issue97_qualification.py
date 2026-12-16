"""Offline qualification harness checks; no provider or private corpus required."""
from copy import deepcopy
from pathlib import Path

from scripts.issue97_physical import allocation_gain
from scripts.qualify_issue97 import authored_pairs, authored_rows, CONTRAST_SHA
from scripts.qualify_practical_review import stable_read
from test_pressure_delivery import snapshots


def test_frozen_authored_wire_pairs_are_exact_and_bounded():
    root=Path(__file__).resolve().parents[1]
    cases=stable_read(root/".handoff/issue-97/a1-contrasts.json",CONTRAST_SHA)["cases"]
    pairs=authored_pairs(cases)
    assert len(pairs)==7
    assert all(1<=len(p["owners"])<=4 for p in pairs)
    for p in pairs:
        a,b=p["control"],p["candidate"]
        assert a["messages"][1:]==b["messages"][1:]
        assert a["messages"][0]["content"]!=b["messages"][0]["content"]
        assert {k:v for k,v in a.items() if k!="messages"}=={k:v for k,v in b.items() if k!="messages"}
    assert any(any(len(ids)==2 for ids in p["owners"].values()) for p in pairs)
    assert all("A16" not in p["label"] for p in pairs)
    rows,_,targets=authored_rows([c for c in cases if c["id"] in ("A08","A14")])
    assert len(rows)==4 and len(targets)==2 and all("context" not in i for i in targets)


def test_actual_physical_gain_protects_other_owners_and_no_feasible_gain():
    before,after=snapshots()
    for fmt in ("ass","srt"):
        before[fmt]["events"][0]["cps"]=30.
    assert allocation_gain(before,after,["u"])["physical_gain"]
    assert not allocation_gain(before,before,["u"])["physical_gain"]
    bad=deepcopy(after)
    bad["ass"]["events"][1]["event"][-1]="Changed neighbor."
    assert not allocation_gain(before,bad,["u"])["physical_gain"]
    bad=deepcopy(after)
    bad["srt"]["events"][0]["conflicts"].append("placement_caption_region_conflict")
    assert not allocation_gain(before,bad,["u"])["physical_gain"]
    bad=deepcopy(after)
    bad["srt"]["events"][0]["ids"]=["u","v"]
    assert not allocation_gain(before,bad,["u"])["physical_gain"]


def test_pre_dispatch_failure_latches_campaign_stop(tmp_path):
    import pytest
    from scripts.qualify_issue97 import Bounded, Ledger
    ledger=Ledger()
    class Never:
        def complete(self, **kwargs):
            raise AssertionError("must not dispatch")
    bounded=Bounded(Never(),tmp_path,ledger,"matched")
    with pytest.raises(ValueError):
        bounded.complete(retry_max_tokens=8192)
    assert ledger.stopped and not bounded.calls and not ledger.unknown
    with pytest.raises(ValueError):
        bounded.complete()

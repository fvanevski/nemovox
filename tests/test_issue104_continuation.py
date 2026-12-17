"""Regression for the actual qualification delivery and residual admission."""
from pathlib import Path
import pytest
from scripts import qualify_issue104 as q
from scripts import continue_issue104 as c

CASES={r["id"]:r for r in q.benchmark(Path(".handoff/issue-104/benchmark.json"))["cases"]}


@pytest.mark.parametrize("cid",[x for x in CASES if not x.startswith("B") and x!="D06"])
def test_full_cpu_review_to_dual_format(cid,tmp_path):
    for arm in ("control","treatment"):
        q.review_case(CASES[cid],arm,capture_directory=tmp_path/arm)
        for fmt in ("ass","srt"):
            assert len(list((tmp_path/arm).glob("*."+fmt)))==1


def test_residual_has_no_mt_or_replenishment(tmp_path):
    ledger=c.ResidualLedger(tmp_path,create=True)
    ledger.state["text_attempts"]=70
    ledger.save()
    with pytest.raises(q.Blocked,match="residual_inventory"):
        ledger.reserve(100,1,text=1)
    assert ledger.state["text_attempts"]==70


def test_residual_rejects_new_specialist_batch(tmp_path):
    ledger=c.ResidualLedger(tmp_path,create=True)
    with pytest.raises(q.Blocked,match="residual_inventory"):
        ledger.reserve(100,1,mt_rows=1)
    assert ledger.state["mt_rows"]==0


def test_missing_receipt_does_not_allow_unbound_render(tmp_path):
    co,_=q.cohort(CASES["B01"],"control")
    with pytest.raises(q.Blocked,match="unexpected_embedded_render_binding"):
        q.render_bound_case(tmp_path,co,co["rows"],{"embedded_source_review":{"route":"supplement"}})

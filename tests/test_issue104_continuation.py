"""Regression for the actual qualification delivery and residual admission."""
from pathlib import Path
import pytest
from scripts import continue_issue104 as c

q=c.q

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


def test_replay_refuses_altered_intent(tmp_path):
    case=CASES["B01"]
    capture=q.review_case(case,"control")
    wire=capture["wires"]["proposal"]
    path="b/text/B01-treatment/proposal"
    raw={path+".intent.json":q.json.dumps({"wire":wire,"native":q.wire_info(wire),
        "canonical_wire_sha256":"expected"}).encode(),
         path+".terminal.json":b"{}"}
    replay=c.ReplayLedger(tmp_path,raw)
    with pytest.raises(q.Blocked,match="replay_wire_drift"):
        replay.dispatch(None,wire,Path("proposal"),canonical_sha="different")
    assert replay.used==[]

"""CPU-only admission tests. No native inference or grading."""
from pathlib import Path

import pytest

from scripts import qualify_issue104 as q
from nvidia_transcribe import review_execution as re

DOC = q.benchmark(Path(".handoff/issue-104/benchmark.json"))
CASES = {c["id"]: c for c in DOC["cases"]}


def test_inventory_and_caps():
    assert len(CASES) == 20
    assert 4 * 2 * 2 + 4 * 2 * 2 + 6 * 2 + 6 * 2 * 2 + 4 == q.MAX_TEXT
    assert q.MAX_MT_ROWS == 8 and q.MAX_MT_BATCHES == 2
    assert q.MAX_WORK == 600000
    for case in CASES.values():
        co, _ = q.cohort(case, "control")
        assert q.complete_groups(co) == [[r["id"] for r in case["rows"]]]


@pytest.mark.parametrize("cid", [f"A{i:02d}" for i in range(1, 5)] +
                         [f"E{i:02d}" for i in range(1, 7)])
def test_controlled_wire_pairs(cid):
    c = CASES[cid]
    plans = {arm: q.review_case(c, arm) for arm in ("control", "treatment")}
    assert q.pair_check(c, plans)
    assert plans["control"]["geometry"] == plans["treatment"]["geometry"]
    if cid.startswith("E"):
        assert plans["control"]["provider_receipts"] == plans["treatment"]["provider_receipts"] == 1
        assert plans["control"]["fixture_initial_sha256"] == plans["treatment"]["fixture_initial_sha256"]


@pytest.mark.parametrize("cid", [f"D{i:02d}" for i in range(1, 7)] +
                         [f"B{i:02d}" for i in range(1, 5)])
def test_canonical_control_capture(cid):
    c = CASES[cid]
    p = q.review_case(c, "control")
    for w in p["wires"].values():
        q.owner_check(c, w)
        assert q.wire_info(w)["reserve"] <= q.MAX_RESERVE
    if cid.startswith("D"):
        assert p["live_stages"] == ["comparison"]


def test_actual_status_transition_boundary():
    def f(criterion, a, b):
        return {"dimension": "meaning", "criterion": criterion,
                "source_basis": "authored structural counterexample",
                "original": a, "proposal": b, "materiality": "consequential"}
    for a in ("deficient", "uncertain"):
        for b in ("deficient", "uncertain"):
            item = {"findings": [f("repair", "deficient", "supported"), f("residual", a, b)],
                    "reason": "Structural status transition only."}
            assert re.evaluate_findings(item)["choice"] == ("proposal" if a == b else "original")


def test_no_second_stage_dispatch():
    c = CASES["A01"]
    _, props = q.cohort(c, "control")
    w = q.review_case(c, "control")["wires"]["proposal"]
    adapter = q.Adapter(c, "control", props)
    adapter.complete(**w)
    with pytest.raises(q.CaseStop, match="unplanned_recovery"):
        adapter.complete(**w)


def test_unknown_work_and_budget(tmp_path):
    ledger = q.Ledger(tmp_path, create=True)
    ledger.reserve(100, 1, text=1)
    with pytest.raises(q.Blocked, match="prior_unsettled"):
        q.Ledger(tmp_path)
    ledger.fail()
    assert ledger.state["unknown_charge"] == 100
    assert ledger.state["stopped"]
    with pytest.raises(q.Blocked, match="prior_unsettled"):
        q.Ledger(tmp_path)


def test_cost_cap_fails_before_attempt(tmp_path):
    ledger = q.Ledger(tmp_path, create=True)
    ledger.state["known_work"] = q.MAX_WORK - 100
    ledger.save()
    with pytest.raises(q.Blocked, match="prospective_budget"):
        ledger.reserve(101, 1, text=1)
    assert ledger.state["text_attempts"] == 0
    assert ledger.state["stopped"]


def test_observed_overrun_is_not_erased(tmp_path):
    ledger = q.Ledger(tmp_path, create=True)
    ledger.reserve(100, 1, text=1)
    with pytest.raises(q.Blocked, match="actual_budget_exceeded"):
        ledger.settle(101, 1)
    assert ledger.state["known_work"] == 101
    assert ledger.state["inflight"] is None
    assert ledger.state["stopped"]

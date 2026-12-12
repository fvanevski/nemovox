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

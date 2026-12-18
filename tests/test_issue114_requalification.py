"""CPU-only #114 changed-boundary requalification contract."""
from importlib.util import spec_from_file_location,module_from_spec
from pathlib import Path
import sys
from copy import deepcopy

import pytest

ROOT=Path(__file__).resolve().parents[1]
DIRECTORY=ROOT/".handoff/issue-114"
sys.path.insert(0,str(DIRECTORY))
try:
    SPEC=spec_from_file_location("issue114_requalification",DIRECTORY/"requalification.py")
    R=module_from_spec(SPEC); SPEC.loader.exec_module(R)
finally:
    sys.path.remove(str(DIRECTORY))


def test_fresh_population_and_explicit_owned_context():
    controls=R.q.read(DIRECTORY/"requalification-controls.json")
    keys=R.q.read(DIRECTORY/"requalification-keys.json")
    pool,contexts=R.q.synthetic_inputs(controls,pool_count=8,context_count=4)
    assert len(R.q.connected_units.groups(pool["rows"]))==8
    assert keys["pools"]==[c["id"] for c in controls["pools"]]
    assert keys["contexts"]==[c["id"] for c in controls["contexts"]]
    assert contexts[0]["targets"]==contexts[1]["targets"]==["target"]
    assert contexts[0]["rows"][1]["source_text"]==contexts[1]["rows"][1]["source_text"]
    assert contexts[0]["rows"][2]["id"]==contexts[1]["rows"][2]["id"]=="after"
    assert contexts[2]["rows"][0]["source_text"]==contexts[3]["rows"][0]["source_text"]


def test_exact_retained_cache_no_conflicting_replacement():
    rows=[R.q.authored_row("a","原文","Text.",0,1,2,"S0")]
    obs={"status":"observed","target_id":"a","request":{"reference_id":"a"},
         "provider":{"fixture":True},"literal":"observed"}
    selected=[{**rows[0],"translation_review_evidence":deepcopy(obs)}]
    assert R.retained_union([obs],selected,rows)==[obs]
    selected[0]["translation_review_evidence"]["literal"]="different"
    with pytest.raises(ValueError,match="Conflicting retained"):
        R.retained_union([obs],selected,rows)


def test_budget_has_no_natural_spend_and_prior_control_not_replayed():
    controls=R.q.read(DIRECTORY/"qualification-controls.json")
    ep,ec=R.q.synthetic_inputs(controls)
    fp,fc=R.q.synthetic_inputs(R.q.read(DIRECTORY/"requalification-controls.json"),
                             pool_count=8,context_count=4)
    items=R.jobs({"original":{},"exposed_pools":ep,"exposed_contexts":ec,
                  "fresh_pools":fp,"fresh_contexts":fc})
    assert len(items)==16 and items[0][2]==32
    assert not any(label=="exposed-pools-control" or group=="natural" for label,_,_,group in items)
    assert R.LIMITS["context"]==262144*R.LIMITS["calls"]
    assert R.LIMITS["output"]==8192*R.LIMITS["calls"]
    assert R.LIMITS["original"]+R.LIMITS["synthetic"]==R.LIMITS["calls"]
    ledger=R.q.Ledger(R.LIMITS)
    assert ledger.limits==R.LIMITS and R.q.LIMITS["calls"]==300

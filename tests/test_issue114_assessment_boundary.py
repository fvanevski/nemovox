"""CPU-only qualification and changed-rule diagnostics for #114 slice 6."""
from importlib.util import spec_from_file_location,module_from_spec
from pathlib import Path
import sys
from copy import deepcopy
import json

ROOT=Path(__file__).resolve().parents[1]
DIRECTORY=ROOT/".handoff/issue-114"
sys.path.insert(0,str(DIRECTORY))
try:
    SPEC=spec_from_file_location("issue114_assessment_boundary",DIRECTORY/"assessment-boundary.py")
    A=module_from_spec(SPEC); SPEC.loader.exec_module(A)
finally:
    sys.path.remove(str(DIRECTORY))


def test_frozen_assessment_cohorts_and_limits():
    fresh,keys=A.inputs()
    assert len(A.q.connected_units.groups(fresh["rows"]))==9
    assert len(fresh["rows"])==10
    assert len(keys["exposed"])==8 and len(keys["fresh"])==9
    assert fresh["media"] is None and not fresh["literals"]
    exposed,_=A.q.synthetic_inputs(A.q.read(DIRECTORY/"repair-boundary-controls.json"),
                                   pool_count=8,context_count=2)
    assert [(label,limit) for label,_,limit in A.jobs({"fresh":fresh,"exposed":exposed})]==[
        ("exposed-pools-candidate",None),("fresh-pools-control",0),("fresh-pools-candidate",None)]
    assert A.LIMITS["context"]==262144*A.LIMITS["calls"]
    assert A.LIMITS["output"]==8192*A.LIMITS["calls"]
    assert A.LIMITS["original"]==A.LIMITS["natural"]==A.LIMITS["visual_original"]==0


def test_offline_rule_diagnostic_never_relabels_a_native_receipt():
    item={"material_meaning_adequacy":{
        "original":{"status":"deficient","basis":"Source states a prohibition."},
        "proposal":{"status":"supported","basis":"Actual challenger preserves the prohibition."}},
        "findings":[{"dimension":"readability","criterion":"Fluency","source_basis":"Both fluent.",
                     "materiality":"minor","original":"supported","proposal":"supported"}],
        "reason":"The actual material repair is supported."}
    before=deepcopy(item)
    result=A.diagnostic_assessment(item,None)
    assert item==before
    assert result["scope"]=="OFFLINE_RULE_DIAGNOSTIC_NOT_ADMITTED"
    assert result["v3_reducer_choice"]=="original" and result["v4_counterfactual_choice"]=="proposal"
    item["findings"].append({"dimension":"meaning","criterion":"Actual introduced loss",
        "source_basis":"Actual source contrast","materiality":"consequential",
        "original":"supported","proposal":"deficient"})
    assert A.diagnostic_assessment(item,None)["v4_counterfactual_choice"]=="original"


def test_cohort_identity_survives_persisted_json_without_weakening_comparison():
    fresh,_=A.inputs()
    exposed,_=A.q.synthetic_inputs(A.q.read(DIRECTORY/"repair-boundary-controls.json"),
                                   pool_count=8,context_count=2)
    assert A.wire_cohort(exposed)==json.loads(json.dumps(exposed))
    assert fresh==json.loads(json.dumps(fresh))
    changed=deepcopy(fresh)
    changed["render_config"]["play_res"]=[1280,720]
    assert A.wire_cohort(changed)!=fresh


def test_candidate_uses_ordinary_auto_and_control_is_explicit_zero():
    from nvidia_transcribe import adaptive_semantics as adaptive, corrective_realization as cr
    fresh,_=A.inputs()
    candidate=A.q.config(None,fresh["batch"],False)
    control=A.q.config(0,fresh["batch"],False)
    assert adaptive.ordinary(candidate,fresh["rows"]) and adaptive.ordinary(control,fresh["rows"])
    assert candidate.semantic_processing.corrective_realization_limit is None
    assert adaptive.corrective_allowance(candidate,automatic=True,checkpoint=Path("review.json"))==(cr.MAX_OWNERS,"automatic")
    assert adaptive.corrective_allowance(control,automatic=True,checkpoint=Path("review.json"))==(0,"disabled")

"""CPU tests of the narrow #114 representation-qualification producer."""
from importlib.util import spec_from_file_location,module_from_spec
from pathlib import Path
import json
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]
DIRECTORY=ROOT/".handoff/issue-114"
sys.path.insert(0,str(DIRECTORY))
try:
    SPEC=spec_from_file_location("issue114_repair_boundary",DIRECTORY/"repair-boundary.py")
    R=module_from_spec(SPEC); SPEC.loader.exec_module(R)
finally:
    sys.path.remove(str(DIRECTORY))


def test_fresh_fixed_pool_and_actual_admitted_authored_writing_projection():
    controls=R.q.read(DIRECTORY/"repair-boundary-controls.json")
    pool,probes=R.fresh_inputs(controls)
    assert len(R.q.connected_units.groups(pool["rows"]))==8
    assert len(probes)==2
    for p in probes:
        data=json.loads(p["messages"][-1]["content"])
        assert len(data["writing_references"])==1
        assert data["writing_references"]["w01"]["bindings"][0]["scope"]=="context_only"
        assert len(data["owned_source_binding"])==1
        assert p["scope"]=="AUTHORED_WRITING_NOT_NATIVE_ACQUISITION"


def test_retained_projection_never_reuses_previous_response():
    payload={"candidate_admission_policy":"bounded-corrective-realization/v2",
        "corrective_context":{"policy":"bounded-corrective-realization/v2","members":["a"]},
        "allocation_keys":{"r01":"a"},
        "ordered_passage":[{"key":"d01","constituents":[{"utterance_id":"a","source_text":"原文"}]}]}
    request={"messages":[{"role":"system","content":"Old support prompt"},
                       {"role":"user","content":json.dumps(payload)}],
             "response":[{"message":{"content":"SECRET_PREVIOUS_MODEL_RESPONSE"}}]}
    messages,schema=R.project_retained(request,["a"])
    data=json.loads(messages[-1]["content"])
    assert {k:v for k,v in data.items() if k not in
            ("writing_references","owned_source_binding")}==payload
    assert "SECRET_PREVIOUS_MODEL_RESPONSE" not in json.dumps(messages)
    assert schema["properties"]["result"]["anyOf"][1]=={"type":"null"}
    with pytest.raises(ValueError):
        R.project_retained(request,["foreign"])


def test_direct_candidate_is_never_admitted_and_unknown_ref_is_invalid():
    _,probes=R.fresh_inputs(R.q.read(DIRECTORY/"repair-boundary-controls.json"))
    class Client:
        calls=0
        def __init__(self,ref):
            self.ref=ref
        def complete_without_recovery(self,**kwargs):
            self.calls+=1
            assert kwargs["max_tokens"]==12288 and kwargs["thinking_budget"]==8192
            return R.q.fixture_reply({"result":{"allocation":{"r01":"Send the dispatch to Changning."},
                                                    "writing_refs":[self.ref]}})
    good=R.direct_case(Client("w01"),probes[0])
    assert good["state"]=="candidate" and good["semantic_disposition"].endswith("NOT_ADMITTED")
    assert good["support"]["writing"][0]["authority"]=="observed_writing_not_speech"
    assert R.direct_case(Client("r01"),probes[0])["state"]=="settled_invalid"
    assert R.LIMITS["context"]==262144*R.LIMITS["calls"]
    assert R.LIMITS["output"]==8192*R.LIMITS["calls"]
    assert R.LIMITS["visual_original"]==R.LIMITS["visual_natural"]==0


def test_frozen_rubric_commitment_matches_cohorts():
    controls=R.q.read(DIRECTORY/"repair-boundary-controls.json")
    exposed=[{"id":f"exposed-{i:02d}"} for i in range(1,11)]
    keys=R.key_commitment(controls,exposed)
    assert R.q.is_sha(keys["sha256"])
    assert keys["bytes"]>0
    with pytest.raises(ValueError,match="rubric commitment"):
        R.key_commitment(controls,list(reversed(exposed)))

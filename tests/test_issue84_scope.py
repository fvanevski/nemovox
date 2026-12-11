from copy import deepcopy
import json

import pytest

from scripts.issue84_scope import ARMS, cohort, decode, freeze, project, request, validate


def test_frozen_cohort_and_one_variable():
    plan=freeze()
    assert plan==freeze()
    assert len(plan["jobs"])==27
    for case in cohort():
        original=deepcopy(case)
        wires=[]
        for arm in ARMS:
            req,_=request(case,arm)
            body=json.loads(req["messages"][-1]["content"])
            body.pop("advisory_observations_by_target")
            req["messages"][-1]["content"]=body
            wires.append(req)
        assert wires[0]==wires[1]==wires[2]
        assert case==original


@pytest.mark.parametrize("index,expected",[
    (0,"distinct_scope"),(3,"no_positive_association"),
    (5,"unestablished_scope"),(6,"uncertain_or_ineligible_observation")])
def test_adverse_context_withheld(index,expected):
    case=cohort()[index]
    assert project(case,"unscoped")["u3"]["included"]
    v=project(case,"scoped")["u3"]
    assert v["included"]==[]
    assert v["excluded"]==[{"id":"h1","reason":expected}]


@pytest.mark.parametrize("index",[1,2,4,7,8])
def test_positive_advisory_not_source_authority(index):
    case=cohort()[index]
    assert project(case,"localized")["u3"]["included"]==[]
    assert project(case,"scoped")["u3"]["included"][0]["permitted_use"]=="contextual_advice_only"


def test_ambiguous_and_conflicting_boundary():
    case=cohort()[4]
    case["hints"][0]["readability"]="uncertain"
    assert project(case,"scoped")["u3"]["included"]==[]
    case["hints"][0]["readability"]="clear"
    case["sections"]["u3"]={"scope":None,"status":"conflicting","basis":"inconsistent evidence"}
    assert project(case,"scoped")["u3"]["excluded"][0]["reason"]=="unestablished_scope"


def test_mixed_speech_and_unknown_speaker():
    case=cohort()[6]
    case["rows"][2]["start"]=4.0
    assert len(request(case,"scoped")[0]["response_format"]["schema"]["properties"]
               ["allocations"]["required"])==2
    case=cohort()[8]
    assert validate(case)["u3"]["speaker"] is None
    assert project(case,"scoped")["u3"]["included"][0]["modality"]=="scene_label"


def test_unknown_reference_and_duplicate_owner():
    case=cohort()[0]
    case["hints"][0]["associations"]["unbound"]="bad"
    with pytest.raises(ValueError):
        project(case,"scoped")
    case=cohort()[0]
    case["targets"].append("u3")
    with pytest.raises(ValueError):
        request(case,"scoped")


def reply(content,stop="end_turn"):
    return {"_client_request_diagnostics":{"native_stop_reason":stop},
            "choices":[{"finish_reason":"stop","message":{"content":content}}]}


def test_terminal_owner_atomicity():
    good='{"allocations":{"u3":{"english":"Do not shoot.","speaker_referent":"","addressed_referent":""}}}'
    assert decode(reply(good),["u3"])["status"]=="diagnostic_candidate"
    assert decode(reply(good),["u2","u3"])["status"]=="invalid_terminal"
    assert decode(reply(good,"max_tokens"),["u3"])["status"]=="invalid_terminal"
    assert decode(reply(good.replace('"u3":','"u3":{},"u3":')),["u3"])["status"]=="invalid_terminal"

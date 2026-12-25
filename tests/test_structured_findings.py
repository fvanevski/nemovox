import json
from copy import deepcopy

import pytest

from scripts.structured_findings import KINDS,schema_v2,decode_v2
from nvidia_transcribe.review_execution import keyed_schema,evaluate_findings


def fixture(kind):
    f={"criterion":"Specific proposition","source_basis":"Observed source",
       "original":"deficient","proposal":"supported","criterion_type":kind,
       "materiality":"material","original_basis":"Missing","proposal_basis":"Present"}
    item={"findings":[f],"reason":"Supported change"}
    a,s=keyed_schema(["event-1"])
    return a,schema_v2(s),{"decisions":{"d01":item}}


def decode(a,s,p):
    return decode_v2({"choices":[{"finish_reason":"stop","message":{"content":json.dumps(p)}}]},a,s)


@pytest.mark.parametrize("kind",KINDS)
def test_dimension_is_derived_and_strict_policy_unchanged(kind):
    a,s,p=fixture(kind)
    item=s["properties"]["decisions"]["properties"]["d01"]["properties"]["findings"]["items"]
    assert "dimension" not in item["properties"] and "dimension" not in item["required"]
    result,extended=decode(a,s,p)
    f=result["event-1"]["findings"][0]
    assert f["dimension"]==("readability" if kind=="readability" else "meaning")
    assert result["event-1"]["choice"]=="proposal"
    assert extended["event-1"]==p["decisions"]["d01"]


@pytest.mark.parametrize("defect",["redundant_dimension","duplicate","blank","invalid_kind","new_defect"])
def test_no_relaxation_or_partial_admission(defect):
    a,s,p=fixture("predicate")
    item=p["decisions"]["d01"]
    f=item["findings"][0]
    if defect=="redundant_dimension":f["dimension"]="readability"
    elif defect=="duplicate":
        contradictory=deepcopy(f)
        contradictory["proposal"]="deficient" if contradictory["proposal"]=="supported" else "supported"
        item["findings"].append(contradictory)
    elif defect=="blank":f["original_basis"]=" "
    elif defect=="invalid_kind":f["criterion_type"]="unknown"
    else:
        item["findings"].append({**f,"criterion":"New distinct defect","criterion_type":"readability",
                                 "original":"supported","proposal":"deficient"})
        result,_=decode(a,s,p)
        assert result["event-1"]["choice"]=="original"
        return
    with pytest.raises(ValueError):decode(a,s,p)


def test_representation_changes_instruction_and_schema_together():
    from scripts.structured_findings import representation_v2
    from nvidia_transcribe.review_execution import FINDINGS_BINDING
    _,base=keyed_schema(["event-1"])
    messages=[{"role":"system","content":FINDINGS_BINDING},{"role":"user","content":"unchanged"}]
    out,schema=representation_v2(messages,base)
    assert out[1]==messages[1]
    assert "dimension (meaning or readability)" not in out[0]["content"]
    assert "Return no dimension field" in out[0]["content"]
    assert schema==schema_v2(base)

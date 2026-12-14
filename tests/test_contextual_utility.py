import json
import pytest
from scripts import contextual_utility as c


def test_contextual_assessment_and_numerical_ablation():
    context={"source":["same source"],"english_before":["known referent"]}
    a=c.generation_request(context,"Incumbent")
    b=c.generation_request(context,"Incumbent",{"cps":42,"soft_characters":25})
    assert a["response_format"]==b["response_format"]
    ap=json.loads(a["messages"][-1]["content"]);bp=json.loads(b["messages"][-1]["content"])
    assert bp.pop("physical_preference")=={"cps":42,"soft_characters":25} and ap==bp
    assert "expected" not in json.dumps(a)
    assert c.generation_request(context,"Incumbent",interpret=True)["response_format"]==a["response_format"]


def test_no_cps_credit_for_untranslated_source_and_material_veto():
    assert not c.comparable_english("Call 山科.","Call Yamashina.")
    assert c.comparable_english("Wait for the signal.","Wait for it.")
    good={"essential":"adequate","english":"accessible","naturalness":"natural","basis":"Context supplies it.","tradeoff":"Less explicit."}
    bad={**good,"essential":"misleading"}
    assert c.candidate_class("a","b",{"a":good,"b":good})=="equivalent"
    assert c.candidate_class("a","b",{"a":good,"b":bad}) is None
    assert c.candidate_class("a","b",{"a":bad,"b":good})=="repair"
    assert c.score_grade(good,{"answer":0,"basis":"understood"},0)=="adequate"
    assert c.score_grade(good,{"answer":3,"basis":"not recoverable"},0)=="defective"


def test_strict_binding_and_no_invented_grade():
    pool=c.aliases(["a","b","a"])
    assert len(pool)==2
    with pytest.raises(ValueError,match="ownership"):
        c.validate_assessment({"assessments":{}},pool)
    with pytest.raises(ValueError):
        c.validate_generation({"text":"x","interpretation":"unsupported extra"},False)

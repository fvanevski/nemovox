from copy import deepcopy
import json
from scripts.pressure_alternatives import (extend,project,positively_supported,valid_assessment,exact_object)


def proposal():
    return {"messages":[{"role":"system","content":"Ordinary."},{"role":"user","content":
        json.dumps({"target_utterances":[{"utterance_id":"u"},{"utterance_id":"v"}]})}],
        "response_format":{"type":"json_schema","schema":exact_object({"reviews":{"type":"array"}})}}


def test_compact_extension_preserves_ordinary_and_no_need():
    original=proposal()
    same,key,_=extend(original,{}, {})
    assert same==original and key is None
    actual,key,owners=extend(original,{"u":{"max_characters":20}}, {})
    assert set(owners)=={"u"} and "compact_alternatives" in actual["response_format"]["schema"]["required"]
    assert "compact_alternatives" not in original["response_format"]["schema"]["required"]
    raw={"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":
        json.dumps({"reviews":[{"utterance_id":"u","corrected_text":"Ordinary text"}],
                    key:{"u":"Compact text"}})}}]}
    projected,extra,ok=project(raw,key)
    assert ok and extra=={"u":"Compact text"}
    assert json.loads(projected["choices"][0]["message"]["content"])=={"reviews":[{"utterance_id":"u","corrected_text":"Ordinary text"}]}
    assert key in json.loads(raw["choices"][0]["message"]["content"])
    bad=deepcopy(raw);bad["choices"][0]["finish_reason"]="length"
    assert project(bad,key)==(bad,{},False)


def test_complete_positive_coverage_and_shared_material_findings():
    value={"coverage":{"primary":"supported","ordinary":"supported","compact":"supported"},
        "findings":[{"criterion":"agency","source_basis":"Source identifies speaker.",
                     "primary":"supported","ordinary":"supported","compact":"supported"}],
        "basis":"All preserve actor."}
    assert valid_assessment(value) and positively_supported(value,"compact")
    value["findings"][0]["compact"]="deficient"
    assert valid_assessment(value) and not positively_supported(value,"compact")
    value["coverage"]["compact"]="uncertain"
    assert not positively_supported(value,"compact")
    value["findings"]=[]
    assert not valid_assessment(value)


def test_optional_invalid_side_never_discards_independent_ordinary():
    raw={"choices":[{"finish_reason":"stop","message":{"content":
        '{"reviews":[],"compact_alternatives":42}'}}]}
    projected,extra,ok=project(raw,"compact_alternatives")
    assert ok and extra=={} and json.loads(projected["choices"][0]["message"]["content"])=={"reviews":[]}

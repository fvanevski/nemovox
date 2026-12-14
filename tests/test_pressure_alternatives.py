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


def test_exact_raw_wire_replay_and_changed_terminal_rejection():
    import pytest
    from scripts.pressure_alternatives import replay_projection
    from nvidia_transcribe.recording_context import digest
    base=proposal();budgets={"u":{"max_characters":20}}
    actual,key,targets=extend(base,budgets,{})
    raw={"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":
        json.dumps({"reviews":[{"utterance_id":"u","corrected_text":"Ordinary"}],
                    key:{"u":"Compact"}})}}]}
    projected,extra,ok=project(raw,key)
    proof={"extension":key,"targets":targets,"actual_request_sha256":digest(actual),
           "actual_response_sha256":digest(raw["choices"]),"projected_choices":projected["choices"],
           "projected_response_sha256":digest(projected["choices"]),"projection_applied":ok}
    assert replay_projection(base,actual,raw,proof,budgets,{})==(projected,extra)
    bad=deepcopy(raw);bad["choices"][0]["message"]["content"]+=" "
    with pytest.raises(ValueError,match="extended physical request/response mismatch"):
        replay_projection(base,actual,bad,proof,budgets,{})
    bad=deepcopy(proof);bad["projected_choices"][0]["message"]["content"]="{}"
    with pytest.raises(ValueError,match="ordinary projection mismatch"):
        replay_projection(base,actual,raw,bad,budgets,{})


def test_same_criterion_cannot_have_conflicting_shared_assessment():
    from scripts.pressure_alternatives import compatible_shared_findings
    value={"coverage":{"primary":"supported","ordinary":"supported","compact":"supported"},
        "findings":[{"criterion":"Actor identity","source_basis":"Source identifies actor.",
                     "primary":"supported","ordinary":"supported","compact":"supported"}],
        "basis":"All preserve actor."}
    ordinary=[{"dimension":"meaning","criterion":" actor  identity ",
               "original":"supported","proposal":"supported","source_basis":"Source identifies actor."}]
    assert compatible_shared_findings(value,ordinary)
    ordinary[0]["proposal"]="deficient"
    assert not compatible_shared_findings(value,ordinary)

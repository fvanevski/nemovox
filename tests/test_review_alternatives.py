"""Issue #101 admission/grounding invariants; no native requests."""
from copy import deepcopy
import pytest

from nvidia_transcribe import review_alternatives as alternatives
from nvidia_transcribe.recording_context import digest


def candidate(uid, text, primary, **extra):
    return {"utterance_id": uid, "corrected_text": text, "changed": text.strip() != primary.strip(),
            "discourse_terms": [], **extra}


def set_fixture():
    targets = [
        {"utterance_id": "u1", "machine_translation": "He told her", "source_text": "source-1",
         "speaker": "S0", "start": 1, "end": 2},
        {"utterance_id": "u2", "machine_translation": "to go.", "source_text": "source-2",
         "speaker": "S0", "start": 2, "end": 3},
    ]
    initial = {"u1": candidate("u1", "She told him", "He told her"),
               "u2": candidate("u2", "to go.", "to go.")}
    supplementary = {"u1": candidate("u1", "They told him", "He told her", caption_evidence_ids=["c1"]),
                     "u2": candidate("u2", "to go.", "to go.", caption_evidence_ids=[])}
    observations = [{"target_id": "u1", "status": "observed", "observation_sha256": "c"*64}]
    kwargs = {"initial_ref": "a"*64, "supplementary_ref": "b"*64, "observations": observations}
    return targets, initial, supplementary, kwargs


def built():
    targets, initial, supplementary, kwargs = set_fixture()
    return alternatives.build(targets, initial, supplementary, **kwargs)


def test_complete_ordered_set_preserves_exact_authority():
    value = built()
    assert value["owner_ids"] == ["u1", "u2"]
    assert alternatives.exact_english_count(value) == 3
    primary, initial, supplement = value["alternatives"]
    assert initial["allocation"][0]["english"] == "She told him"
    assert supplement["allocation"][0]["english"] == "They told him"
    assert initial["observed_receipt_sha256s"] == []
    assert supplement["observed_receipt_sha256s"] == [digest(set_fixture()[3]["observations"][0])]
    assert initial["support"] == []
    assert supplement["support"][0]["caption_evidence_ids"] == ["c1"]
    assert primary["origins"] == [{"role": "primary", "request_sha256": None}]
    assert initial["origins"] == [{"role": "initial", "request_sha256": "a"*64}]
    assert value["set_sha256"] == digest({k:v for k,v in value.items() if k != "set_sha256"})
    assert alternatives.seal(value)["set_sha256"] == value["set_sha256"]
    assert "allocation" not in alternatives.seal(value)["alternatives"][0]


def test_equal_english_does_not_collapse_different_evidence():
    targets, initial, supplemental, kwargs = set_fixture()
    supplemental["u1"]["corrected_text"] = initial["u1"]["corrected_text"]
    value = alternatives.build(targets, initial, supplemental, **kwargs)
    assert alternatives.exact_english_count(value) == 2
    assert len(value["alternatives"]) == 3


def test_true_duplicate_primary_initial_collapses_and_preserves_origins():
    targets, initial, supplemental, kwargs = set_fixture()
    initial["u1"] = candidate("u1", "He told her", "He told her")
    value = alternatives.build(targets, initial, supplemental, **kwargs)
    assert len(value["alternatives"]) == 2
    assert [o["role"] for o in value["alternatives"][0]["origins"]] == ["primary", "initial"]


@pytest.mark.parametrize("mutation", ["missing", "wrong-owner", "bad-change", "foreign-observation", "initial-caption"])
def test_reject_incomplete_or_conflicting_admission(mutation):
    targets, initial, supplemental, kwargs = set_fixture()
    if mutation == "missing":
        supplemental.pop("u2")
    elif mutation == "wrong-owner":
        supplemental["u1"]["utterance_id"] = "u2"
    elif mutation == "bad-change":
        initial["u1"]["changed"] = False
    elif mutation == "foreign-observation":
        kwargs["observations"][0]["target_id"] = "other"
    elif mutation == "initial-caption":
        initial["u1"]["caption_evidence_ids"] = ["c1"]
    with pytest.raises(ValueError):
        alternatives.build(targets, initial, supplemental, **kwargs)


def verdict(value, statuses, *, criterion="agent and addressee", materiality="consequential"):
    return {"dimension": "meaning", "criterion": criterion, "source_basis": "Source relationship",
            "materiality": materiality, "assessments": {
        alt["id"]: {"status": status, "basis": "Actual English roles", "anchor_kind": "literal",
                    "spans": [{"id": "u1", "quote": alt["allocation"][0]["english"]}]}
        for alt, status in zip(value["alternatives"], statuses, strict=True)}}


@pytest.mark.parametrize("statuses,selected", [
    (("deficient", "supported", "deficient"), "a1"),
    (("deficient", "deficient", "supported"), "a2"),
    (("supported", "supported", "supported"), "a0"),
    (("deficient", "supported", "supported"), "a1"),
    (("supported", "uncertain", "deficient"), "a0"),
])
def test_common_criterion_reducer_not_latest_or_free_text(statuses, selected):
    value = built()
    decision = alternatives.reduce_assessment(value, {
        "findings": [verdict(value, statuses)], "reason": "Always prefer the latest."})
    assert decision["selected_alternative_id"] == selected
    assert decision["set_sha256"] == value["set_sha256"]


def test_incomparable_material_repairs_abstain():
    value = built()
    response = {"findings": [
        verdict(value, ("deficient", "supported", "deficient")),
        verdict(value, ("deficient", "deficient", "supported"), criterion="condition")],
        "reason": "Different consequential improvements."}
    result = alternatives.reduce_assessment(value, response)
    assert result["eligible_alternative_ids"] == ["a1", "a2"]
    assert result["selected_alternative_id"] == "a0"
    assert result["disposition"] == "unresolved_preserved_primary"


@pytest.mark.parametrize("mutation", ["invented-quote", "other-candidate", "other-member", "missing", "invalid-absence"])
def test_grounding_cannot_borrow_english_or_omit_a_candidate(mutation):
    value = built()
    response = {"findings": [verdict(value, ("deficient", "supported", "deficient"))], "reason": "Contrast"}
    assessments = response["findings"][0]["assessments"]
    if mutation == "invented-quote":
        assessments["a1"]["spans"][0]["quote"] = "She told them"
    elif mutation == "other-candidate":
        assessments["a1"]["spans"][0]["quote"] = "They told him"
    elif mutation == "other-member":
        assessments["a1"]["spans"][0]["id"] = "u2"
    elif mutation == "missing":
        del assessments["a1"]
    elif mutation == "invalid-absence":
        assessments["a1"]["anchor_kind"] = "absence"
    with pytest.raises(ValueError):
        alternatives.reduce_assessment(value, response)


def test_mixed_set_and_binary_physical_schema_preserves_separate_authorities():
    import json
    from nvidia_transcribe.review_execution import comparison_messages, keyed_decisions, comparison_ownership
    from nvidia_transcribe.physical_authority import unavailable_contrast
    from nvidia_transcribe.semantic_context import text_digest
    targets,initial,supplement,kwargs=set_fixture()
    value=alternatives.build(targets,initial,supplement,**kwargs)
    members=value["owner_ids"]
    owner="passage:"+text_digest(json.dumps(members))
    rows=[{**row,"proposed_translation":supplement[row["utterance_id"]]["corrected_text"]} for row in targets]
    binary={"utterance_id":"u3","source_text":"source-3","speaker":"S1","start":4,"end":5,
            "machine_translation":"A long imperative.","proposed_translation":"Go."}
    payload={"comparisons":[{"utterance_id":"u3"}],
             "passage_checks":[{"utterance_id":owner,"target_ids":members}],
             "complete_target_passage":[*rows,binary],"caption_interpretations":[],
             "supplementary_observations":[]}
    messages=[{"role":"system","content":"Assess."},{"role":"user","content":json.dumps(payload)}]
    wire,aliases,schema=comparison_messages(messages,[owner,"u3"],accessibility=True,
        measurements={"u3":unavailable_contrast("e"*64,[binary])},
        alternative_sets={owner:value})
    actual=json.loads(wire[-1]["content"])
    assert comparison_ownership(actual,schema)[0]==aliases
    a,b=list(aliases)
    assert "alternative_set" in actual["ordered_passage"][0]
    assert "physical_contrast" not in actual["ordered_passage"][0]
    assert "physical_contrast" in actual["ordered_passage"][1]
    assert "allocation_adequacy" not in schema["properties"]["decisions"]["properties"][a]["properties"]
    assert "allocation_adequacy" in schema["properties"]["decisions"]["properties"][b]["properties"]
    response={"decisions":{
        a:{"findings":[verdict(value,("deficient","supported","deficient"))],"reason":"First proposal better."},
        b:{"reason":"Source supports command.", "findings":[{"dimension":"meaning","criterion":"command",
            "source_basis":"Source command","materiality":"consequential","original":"deficient","proposal":"supported"}],
           "allocation_adequacy":{"original":{"status":"deficient","basis":"Missing command."},
                                  "proposal":{"status":"supported","basis":"Complete command."}}}}}
    reply={"choices":[{"finish_reason":"stop","message":{"content":json.dumps(response)}}]}
    selected=keyed_decisions(reply,aliases,schema=schema,payload=actual)
    assert selected[owner]["alternative_selection"]["selected_alternative_id"]=="a1"
    assert selected["u3"]["choice"]=="proposal"
    assert selected["u3"]["selection_authority"]=="independent_meaning"
    assert selected["u3"]["physical_assessment"]["protected_gain"] is False
    corrupt=deepcopy(actual)
    corrupt["ordered_passage"][0].pop("alternative_set")
    with pytest.raises(ValueError):
        comparison_ownership(corrupt,schema)


def test_issue101_generation_schema_and_validator_share_advisory_bounds():
    from nvidia_transcribe.recording_context import INTERPRETATION_SCHEMA, structured_term_shape
    from nvidia_transcribe.translation_review import _ADVISORY_PROPERTIES
    schema=INTERPRETATION_SCHEMA["properties"]
    assert schema["sense"]["maxLength"]==120
    assert schema["basis"]["maxLength"]==300
    term={"source":"title","english":"Title","reference_ids":["u"],
          "interpretation":{"kind":"term","sense":"x"*120,"referent":"",
             "confidence":"tentative","basis":"basis","source_alternative":"","mentions":[]}}
    assert structured_term_shape(term)
    term["interpretation"]["sense"]+="x"
    assert not structured_term_shape(term)
    props=_ADVISORY_PROPERTIES["discourse_terms"]["items"]["properties"]
    assert props["source"]["maxLength"]==80 and props["english"]["maxLength"]==100


def test_private_status_ablation_shares_decision_not_anchor_authority():
    from nvidia_transcribe.review_alternatives import reduce_statuses, reduce_assessment
    value=built()
    full=verdict(value,("deficient","supported","deficient"))
    bare={**full,"assessments":{k:v["status"] for k,v in full["assessments"].items()}}
    actual=reduce_assessment(value,{"findings":[full],"reason":"Reason"})
    control=reduce_statuses(value,[bare],"Reason")
    assert actual["selected_alternative_id"]==control["selected_alternative_id"]=="a1"
    assert "assessment_sha256" not in control
    with pytest.raises(ValueError):
        reduce_assessment(value,{"findings":[bare],"reason":"Reason"})

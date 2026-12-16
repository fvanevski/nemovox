"""Prospective synthetic mechanism controls; authored evidence, no model inference."""
import json
from copy import deepcopy

import pytest

from nvidia_transcribe import review_alternatives as al
from nvidia_transcribe.review_execution import evaluate_findings
from scripts import qualify_issue101_novel as trial


# Exact source meaning authored independently of candidate wording. These
# controlled contrasts prove selection algebra given correct assessments,
# not the model's ability to generate or assess the text.
CASES = (
    ("role", "Mara thanked Theo, not the reverse.",
     ("Theo thanked Mara.", "Mara thanked Theo.", "Mara thanked herself."),
     ("deficient","supported","deficient"), "a1","a0"),
    ("polarity", "The gate must remain closed.",
     ("Open the gate.", "Keep the gate closed.", "The gate can open."),
     ("deficient","supported","deficient"), "a1","a0"),
    ("condition", "Depart only if the beacon turns green.",
     ("Depart now.", "Depart only if the beacon turns green.", "Depart before it turns green."),
     ("deficient","supported","deficient"), "a1","a0"),
    ("chronology", "Call after the train stops.",
     ("Call before the train stops.", "Call after the train stops.", "Call while the train is moving."),
     ("deficient","supported","deficient"), "a1","a0"),
    ("quantity", "Visible dialogue caption establishes three tickets.",
     ("Bring two tickets.", "Bring four tickets.", "Bring three tickets."),
     ("deficient","deficient","supported"), "a2","a2"),
    ("adequate", "The meeting is tomorrow.",
     ("The meeting is tomorrow.", "Tomorrow is the meeting.", "We meet tomorrow."),
     ("supported","supported","supported"), "a0","a0"),
    ("uncertain", "The pronoun has no independently established referent.",
     ("They left.", "The captain left.", "The doctor left."),
     ("uncertain","uncertain","uncertain"), "a0","a0"),
    ("both_defective", "Wait outside until noon.",
     ("Wait inside until noon.", "Wait inside until evening.", "Wait outside until evening."),
     ("deficient","deficient","deficient"), "a0","a0"),
)


def row(uid,english,primary,**extra):
    return {"utterance_id":uid,"corrected_text":english,"changed":english!=primary,
            "discourse_terms":[],**extra}


@pytest.mark.parametrize("name,meaning,texts,statuses,expected,binary",CASES,ids=[r[0] for r in CASES])
def test_synthetic_counterfactual_selection(name,meaning,texts,statuses,expected,binary):
    p,i,s=texts
    value=al.build([{"utterance_id":"u","machine_translation":p,"source_text":meaning}],
        {"u":row("u",i,p)},{"u":row("u",s,p,caption_evidence_ids=["caption"] if name=="quantity" else [])},
        initial_ref="a"*64,supplementary_ref="b"*64,
        observations=[{"target_id":"u","status":"observed","kind":"visual"}])
    assert al.requires_set(value)
    f={"dimension":"meaning","criterion":name,"source_basis":meaning,"materiality":"consequential",
        "assessments":{a["id"]:{"status":st,"basis":meaning,"anchor_kind":"literal",
            "spans":[{"id":"u","quote":a["allocation"][0]["english"]}]}
            for a,st in zip(value["alternatives"],statuses,strict=True)}}
    result=al.reduce_assessment(value,{"findings":[f],"reason":"Authored source-relative assessment"})
    assert result["selected_alternative_id"]==expected
    binary_result=evaluate_findings({"findings":[{**{k:f[k] for k in
        ("dimension","criterion","source_basis","materiality")},"original":statuses[0],"proposal":statuses[2]}],
        "reason":"Same authored material criterion"})
    assert ("a2" if binary_result["choice"]=="proposal" else "a0")==binary


def test_pool_selection_is_order_invariant_and_never_counts_related_families_twice():
    def case(family,parent,media,connected=False):
        return {"family_sha256":family,"spec":{"parent_media_sha256":parent,"media_sha256":media},
                "pair":{"connected":connected}}
    pool=[case("f1","p1","m1"),case("f1","p1","m2",True),
          case("f2","p2","m3"),case("f3","p3","m4"),case("f4","p2","m5")]
    chosen=trial.select_pool(pool)
    assert len(chosen)==3 and len({c["family_sha256"] for c in chosen})==3
    assert len({c["spec"]["parent_media_sha256"] for c in chosen})==3
    assert chosen[0]["pair"]["connected"]
    assert trial.select_pool(list(reversed(pool)))==chosen


def test_binary_control_still_calls_actual_admission_and_does_not_swallow_invalid():
    observed=[]
    def admit(value):
        observed.append(value)
        if not value:
            raise ValueError("Rejected admission")
        return {"owner":"set"}
    control=trial.binary_only(admit)
    assert control(True)=={} and observed==[True]
    with pytest.raises(ValueError,match="Rejected admission"):
        control(False)


def test_budget_reserves_before_dispatch_and_unknown_cannot_be_replayed():
    ledger=trial.Ledger()
    ledger.reserve(False,1000)
    with pytest.raises(ValueError):
        ledger.reserve(False,1000)
    assert ledger.report()["unknown_attempts"]==1
    assert ledger.report()["unsettled_reservation_charge"]==1000
    ledger.settle({"session_id":"s","native_request_id":1,"request_sha256":"wire",
        "uncached_prompt_tokens":500,"output_tokens":200,"wall_s":1},"wire")
    assert ledger.report()["known_work_tokens"]==700
    assert ledger.report()["unknown_attempts"]==0
    ledger.stopped=True
    with pytest.raises(ValueError):
        ledger.reserve(False,1000)


def test_source_advisory_is_a_shared_noncomparison_stage():
    payload={"schema":trial.SOURCE_INTERPRETATION_SCHEMA,"owned_keys":{"i01":"u"}}
    assert trial.stage({"messages":[{"content":json.dumps(payload)}]})=="source_advisory"
    with pytest.raises(ValueError):
        trial.stage({"messages":[{"content":json.dumps({"unknown":"stage"})}]})


def test_shared_terminal_cost_is_not_double_counted_as_physical():
    receipt={"uncached_prompt_tokens":80,"prompt_tokens":100,"cached_prompt_tokens":20,
             "output_tokens":10,"wall_s":1.5}
    record={"receipt":receipt,"stage":"proposal","reused":True}
    assert trial.cost_projection([record])=={"logical":{"calls":1,"known_work":90,
        "prompt_output":110,"output":10,"cached":20,"wall_s":1.5},
        "comparisons":[],"physical_calls":0}

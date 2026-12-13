import json

import pytest

from nvidia_transcribe import practical_context, preferred_selection, selection_contrast as contrast
from nvidia_transcribe.recording_context import RecordingContext
from nvidia_transcribe.review_execution import FINDINGS_BINDING, keyed_schema, comparison_ownership
from nvidia_transcribe.semantic_context import text_digest


def specimen(atomic=False, same=False):
    ids = ["u1", "u2"] if atomic else ["u1"]
    rows = [{"utterance_id": uid, "source_text": "原文", "speaker": "s",
             "start": float(i), "end": float(i+1), "machine_translation": "Old",
             "proposed_translation": "Old" if same else "New"}
            for i, uid in enumerate(ids)]
    owner = "passage:" + text_digest(json.dumps(ids)) if atomic else ids[0]
    aliases, schema = keyed_schema([owner])
    recording = RecordingContext([
        {"id": r["utterance_id"], "source_text": r["source_text"],
         "speaker_id": r["speaker"], "source_start": r["start"], "source_end": r["end"],
         "machine_translated_text": r["machine_translation"]} for r in rows], "bilingual", 1024)
    payload = {"ordered_passage": [{"key": "d01", "atomic": atomic, "constituents": rows}],
               "context_before": [], "context_after": [], "recording_context": recording.for_targets(0,len(rows)),
               "caption_interpretations": [], "supplementary_observations": []}
    messages = [{"role": "system", "content": "Core RESPONSE CONTRACT: " + FINDINGS_BINDING},
                {"role": "user", "content": json.dumps(payload)}]
    return messages, schema, owner, practical_context.plan(recording, 0, len(rows), 0, 0)


def reply(values, finish="stop"):
    return {"choices": [{"finish_reason": finish, "message": {"content": json.dumps({"decisions": values})}}]}


def preference(which="proposal", fallbacks=(), vetoes=()):
    return {"preferred": which, "fallbacks": list(fallbacks), "vetoes": list(vetoes)}


def test_fixed_pool_and_actual_preferred_projection():
    m,s,owner,p = specimen(atomic=True)
    ordinary, _, os = contrast.wire(m,s,"ordinary")
    assert ordinary == m and os == s
    b, ba, bs = contrast.wire(m,s,"contrast")
    c, ca, cs = contrast.wire(m,s,"practical",p)
    d, da, ds = contrast.wire(m,s,"contrast_practical",p)
    assert b[-1] == m[-1] and c[-1] == d[-1]
    assert ba == ca == da == {"d01": owner} and bs == cs == ds
    assert contrast.GUIDANCE not in c[0]["content"]
    assert contrast.GUIDANCE in b[0]["content"] and contrast.GUIDANCE in d[0]["content"]
    assert FINDINGS_BINDING not in b[0]["content"]
    assert json.loads(c[-1]["content"])["practical_context"]["route"] == "local_complete"
    assert comparison_ownership(json.loads(d[-1]["content"]),ds)[2] == {owner:["u1","u2"]}


@pytest.mark.parametrize("value,admitted,choice",[
    (preference("proposal", vetoes=[{"candidate":"original","kind":"unsupported_specificity",
                                     "basis":"Unjustified specific claim","source_ids":["u1"]}]),True,"proposal"),
    (preference("original"),True,"original"),
    (preference("none"),False,"original"),
    ({"preferred":"proposal"},False,"original"),
    (preference("proposal", fallbacks=["original","original"]),False,"original"),
    (preference("proposal", vetoes=[{"candidate":"proposal","kind":"material_source_contradiction",
                                     "basis":"Conflict","source_ids":["u1"]}]),False,"original"),
    (preference("proposal", vetoes=[{"candidate":"original","kind":"material_source_contradiction",
                                     "basis":"Conflict","source_ids":["foreign"]}]),False,"original"),
])
def test_candidate_admission(value, admitted, choice):
    m,s,o,p = specimen()
    b, _, bs = contrast.wire(m,s,"contrast")
    result=contrast.decisions(reply({"d01":value}),b,bs,"contrast")
    assert result["screened"][o]["admitted"] is admitted
    assert result["screened"][o]["choice"] == choice


def test_missing_foreign_duplicate_and_atomic_owner():
    m,s,o,p=specimen(atomic=True)
    b,_,bs=contrast.wire(m,s,"contrast")
    for value in ({}, {"foreign":preference()}, {"d01":preference(),"foreign":preference()}):
        result=contrast.decisions(reply(value),b,bs,"contrast")
        assert result["invalid_owners"] == [o]
        assert not result["screened"][o]["admitted"]
    duplicate={"choices":[{"finish_reason":"stop","message":{"content":
        '{"decisions":{"d01":{"preferred":"proposal","fallbacks":[],"vetoes":[]},'
        '"d01":{"preferred":"original","fallbacks":[],"vetoes":[]}}}'}}]}
    assert contrast.decisions(duplicate,b,bs,"contrast")["invalid_owners"] == [o]


def test_expansion_only_for_clean_abstention():
    m,s,o,p=specimen()
    b,_,bs=contrast.wire(m,s,"contrast_practical",p)
    clean=contrast.decisions(reply({"d01":preference("none")}),b,bs,"contrast_practical")
    assert contrast.expansion_owners(clean) == [o]
    for value in (preference("proposal"), preference("none",fallbacks=["original"]),
                  preference("none",vetoes=[{"candidate":"proposal","kind":"unsupported_specificity",
                                            "basis":"unsupported","source_ids":[]}])):
        assert contrast.expansion_owners(contrast.decisions(reply({"d01":value}),b,bs,"contrast_practical")) == []
    with pytest.raises(ValueError):
        contrast.wire(m,s,"contrast_practical",p,owners=[o],expanded=True)


def test_prospective_route_protected_bypass_and_noop():
    m,s,o,p=specimen()
    assert contrast.prospective_route(m,s,p,enabled=False)["arm"] is None
    assert contrast.prospective_route(m,s,p,force_off=True)["arm"] == "ordinary"
    assert contrast.prospective_route(m,s,p,catalog_active=True)["arm"] == "ordinary"
    assert contrast.prospective_route(m,s,p,bilingual_native=False)["arm"] == "ordinary"
    m,s,o,p=specimen(same=True)
    assert contrast.prospective_route(m,s,p)["reason"] == "no_candidate_disagreement"


def test_post_guard_is_not_unassessed_primary_admission():
    m,s,o,p=specimen()
    b,_,bs=contrast.wire(m,s,"contrast")
    result=contrast.decisions(reply({"d01":preference("proposal")}),b,bs,"contrast")
    assert preferred_selection.unresolved_guard_reason(result["canonical"][o],preferred_selection.POST_GUARDS[0])
    result=contrast.decisions(reply({"d01":preference("proposal",fallbacks=["original"])}),b,bs,"contrast")
    assert preferred_selection.unresolved_guard_reason(result["canonical"][o],preferred_selection.POST_GUARDS[0]) is None


def test_authored_keys_never_enter_model_request_and_capacity_is_real():
    from pathlib import Path
    from scripts.qualify_uncertainty_selection import authored_groups
    root=Path(__file__).resolve().parents[1]
    m,_,_,_=specimen()
    groups=authored_groups(root,m[0]["content"])
    assert len(groups)==4 and sum(len(g["owners"]) for g in groups)==16
    for g in groups:
        p=json.loads(g["messages"][-1]["content"])
        assert not {"gold","grades","expected","protected"} & set(p)
        for block in p["ordered_passage"]:
            assert set(block)=={"key","atomic","constituents"}
        assert contrast.wire(g["messages"],g["schema"],"contrast_practical",g["projection"])
    stress=next(g for g in groups if g["capacity_stress"])
    p=stress["projection"]
    assert p["initial"]["route"]=="local_first" and p["initial"]["coverage"]=="bounded"
    assert p["expanded"]["route"]=="source_expanded"
    m,a,s=contrast.wire(stress["messages"],stress["schema"],"contrast_practical",p,
                        owners=stress["owners"],expanded=True)
    assert set(a.values())==set(stress["owners"])
    assert json.loads(m[-1]["content"])["practical_context"]==p["expanded"]
    assert contrast.prospective_route(stress["messages"],stress["schema"],p)["arm"]=="ordinary"


def test_natural_admission_binds_distinct_mt_and_review_checkpoints(monkeypatch):
    from scripts import qualify_uncertainty_selection as q
    seen=[]
    def admit(item):
        seen.append(("mt",item["checkpoint"],item["checkpoint_sha256"]))
        return {}, {}
    def stable(path,sha):
        seen.append(("review",path,sha))
        return {"review":True}
    monkeypatch.setattr(q,"admitted",admit)
    monkeypatch.setattr(q,"stable_read",stable)
    monkeypatch.setattr(q,"candidate_requests",lambda c,p:[
        {"start":1,"end":4,"total_occurrences":8,"owners":["u1"],"historical_request_sha256":"q"}])
    item={"language":"zh","parent_media_sha256":"c"*64,"family_sha256":"d"*64,
          "lineage_evidence_sha256":"e"*64,"reference_conditioned":False,
          "candidate_exposed":False,"reference_exposed":False,
          "checkpoint":"review","checkpoint_sha256":"1"*64,
          "mt_checkpoint":"mt","mt_checkpoint_sha256":"2"*64,"contract_sha256":"3"*64}
    inventory={"scope":"fixture","exposure_inventory_complete":True,
               "exposed":[{"parent_media_sha256":"a"*64,"family_sha256":"b"*64,
                           "evidence_sha256":"f"*64}],"inputs":[item]}
    chosen,selected,rejected=q.natural_groups(inventory,"a"*64)
    assert len(chosen)==1 and selected==[item] and not rejected
    assert seen==[("mt","mt","2"*64),("review","review","1"*64)]

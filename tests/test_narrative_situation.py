"""Source-bound prose segmentation, progressive revision and exact campaign regressions."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from nvidia_transcribe.recording_context import digest
from scripts import narrative_situation as n,qualify_narrative_situation as q
from scripts import staged_narrative_review as s,reference_qc as qc


def reply(value):
    return {"choices":[{"finish_reason":"stop","message":{"content":json.dumps(value)}}]}


def fixture(count=18):
    rows=[{"id":f"u{i}","source_text":f"Dialogue numéro {i}.",
           "machine_translated_text":f"Primary {i}.","translated_text":f"Primary {i}.",
           "speaker_id":f"S{i%2}","source_start":float(i*3),"source_end":float(i*3+2),
           "timestamp_provenance":{"backend":"moss_events","native_event_index":i},
           "reference":"PRIVATE_REFERENCE"} for i in range(count)]
    v=s.project(rows,"fr","a"*64)
    return rows,v


def unit(end,text="A defensible narrative interpretation.",refs=None):
    return {"end_owner":end,"narrative":text,"supporting_occurrences":refs or [1]}


def test_source_only_prose_full_membership_and_remote_support():
    _,v=fixture()
    source=n.ledger(v)
    assert "Primary" not in json.dumps(source) and "PRIVATE_REFERENCE" not in json.dumps(source)
    cat=n.global_catalog(v,reply({"units":[unit(6),unit(12),unit(18,refs=[1,18])]}))
    assert [u["first_owner"] for u in cat["units"]]==[1,7,13]
    assert [x for u in cat["units"] for x in u["owners"]]==list(s.ownermap(v))
    last=cat["units"][-1]
    assert last["anchors"][0]["id"]=="u0" and last["anchors"][0]["ordinal"]==1
    assert last["anchors"][0]["quote"]==v["rows"][0]["source"]
    assert last["anchors"][0]["row_sha256"]==digest(s.source_view(v)["rows"][0])
    assert n.applicable(cat,"u17")["support"][0]["evidence_id"]=="r1"
    assert "member_ids" not in n.applicable(cat,"u17")


@pytest.mark.parametrize("ends",[[6,6,18],[0,18],[6,17],[6,19],[True,18]])
def test_global_requires_complete_ordered_atomic_partition(ends):
    _,v=fixture()
    with pytest.raises(s.ModelResponseError):
        n.global_catalog(v,reply({"units":[unit(e) for e in ends]}))


@pytest.mark.parametrize("refs",[[0],[19],[1,1],[True],["1"]])
def test_invalid_support_marks_only_affected_unit_unavailable(refs):
    _,v=fixture()
    cat=n.global_catalog(v,reply({"units":[unit(6,refs=refs),unit(18)]}))
    assert n.applicable(cat,"u0") is None
    assert n.applicable(cat,"u17") is not None
    assert len(cat["units"][0]["owners"])==6


def test_connected_owner_never_split_by_source_ordinal():
    rows,_=fixture()
    rows[0]["source_text"]="Si tu viens"
    rows[1]["source_text"]="nous partirons."
    rows[1]["speaker_id"]=rows[0]["speaker_id"]
    rows[1]["source_start"]=2.1
    joint=__import__("nvidia_transcribe.connected_units",fromlist=["request_record"]).request_record(rows[:2],[])
    joint.update(joint_mt="If you come, we will leave.",joint_input_tokens=12)
    for row in rows[:2]:
        row["translation_unit_candidate"]=deepcopy(joint)
    v=s.project(rows,"fr","a"*64)
    assert s.ownermap(v)["u0"]==["u0","u1"]
    cat=n.global_catalog(v,reply({"units":[unit(1),unit(len(v["owners"]))]}))
    assert cat["units"][0]["member_ids"]==["u0","u1"]


def test_progressive_full_source_prior_prefix_and_later_nominations():
    _,v=fixture()
    prefix=[];noms=[]
    for step,end in enumerate((6,12,18)):
        payload,schema=n.progressive_request(v,prefix,step,noms)
        assert payload["source"]==n.ledger(v)
        assert payload["prior_units"]==[n.compact_unit(u) for u in prefix]
        new=[{"unit":1,"reason":"Later source warrants reconsideration.",
              "supporting_occurrences":[1,18]}] if step else []
        prior=deepcopy(prefix)
        prefix,found=n.progressive_batch(v,prefix,step,reply(
            {"units":[unit(end,refs=[1,end])],"revision_nominations":new}))
        assert prefix[:len(prior)]==prior
        noms.extend(found)
    cat=n.catalog(v,prefix)
    assert len(cat["units"])==3 and len(noms)==2
    data={"units":[unit(18)],"revision_nominations":[]}
    with pytest.raises(s.ModelResponseError):
        n.progressive_batch(v,[],0,reply(data))
    data={"units":[unit(6)],"revision_nominations":[
        {"unit":1,"reason":"Cannot nominate a nonexistent earlier unit.","supporting_occurrences":[1]}]}
    with pytest.raises(s.ModelResponseError):
        n.progressive_batch(v,[],0,reply(data))


def test_reconciliation_selective_same_segmentation_and_no_recency_rule():
    _,v=fixture()
    initial=n.global_catalog(v,reply({"units":[unit(6),unit(12),unit(18)]}))
    original=deepcopy(initial)
    nominations=[{"unit":1,"reason":"Later ambiguity","supporting_occurrences":[1,18]},
                 {"unit":3,"reason":"Earlier evidence","supporting_occurrences":[1,18]}]
    revisions=[{"unit":1,"disposition":"qualify","reason":"Two plausible motives remain.",
                "narrative":"The objective is plausible but not established.",
                "supporting_occurrences":[1,18]},
               {"unit":3,"disposition":"retain","reason":"Later account is already calibrated.",
                "narrative":"","supporting_occurrences":[18]}]
    result,receipts=n.reconcile(v,initial,nominations,reply({"revisions":revisions}))
    assert initial==original and result["units"][1:]==initial["units"][1:]
    assert result["units"][0]["owners"]==initial["units"][0]["owners"]
    assert receipts[0]["before"]!=receipts[0]["after"]
    assert receipts[1]["before"]==receipts[1]["after"]
    with pytest.raises(s.ModelResponseError,match="Unaddressed"):
        n.reconcile(v,initial,nominations,reply({"revisions":revisions[:1]}))
    with pytest.raises(s.ModelResponseError,match="Retain"):
        n.reconcile(v,initial,nominations,reply({"revisions":[
            revisions[0],{**revisions[1],"narrative":"Silent rewrite"}]}))
    with pytest.raises(s.ModelResponseError):
        n.reconcile(v,initial,nominations,reply({"revisions":[revisions[0],revisions[0]]}))


def test_matched_per_owner_selector_context_and_evidence_binding():
    _,v=fixture()
    cat=n.global_catalog(v,reply({"units":[unit(6,refs=[1]),unit(18,refs=[18])]}))
    pools={"u5":{"original":["A"],"c1":["B"]},"u6":{"original":["C"],"c1":["D"]}}
    local,ls,_=n.selection_request(v,pools)
    treated,ts,contexts=n.selection_request(v,pools,cat)
    assert ls==ts
    assert contexts["u5"]["arc_id"]!=contexts["u6"]["arc_id"]
    for x in treated["decisions"]:
        x["narrative"]=None
    assert treated==local
    item={"ranking":["c1","original"],"vetoes":[],"reason":"Plausible",
          "narrative_use":"used","evidence_ids":["r1"]}
    wrong={"u5":item,"u6":item}
    with pytest.raises(s.ModelResponseError,match="Unbound"):
        n.selection_results(pools,reply(wrong),contexts)
    good={"u5":item,"u6":{**item,"evidence_ids":["r18"]}}
    assert n.selection_results(pools,reply(good),contexts)["u6"]["choice"]=="c1"
    veto={**item,"ranking":["original"],"narrative_use":"irrelevant","evidence_ids":[],
          "vetoes":[{"candidate":"c1","kind":"clear_narrative_contradiction","basis":"Unbound"}]}
    with pytest.raises(s.ModelResponseError,match="Narrative veto"):
        n.selection_results(pools,reply({"u5":veto,"u6":good["u6"]}),contexts)


class Fake:
    def __init__(self,fail=None):
        self.receipts=[]
        self.fail=fail
        self.requests=[]
    def __call__(self,stage,prompt,payload,schema,budget=1024):
        self.requests.append((stage,deepcopy(payload),deepcopy(schema)))
        self.receipts.append({"stage":stage,"native":{"response_id":stage}})
        if self.fail==stage:
            return {"choices":[{"finish_reason":"length","message":{"content":"{"}}]}
        if stage=="N1-global":
            return reply({"units":[unit(6),unit(12),unit(18)]})
        if stage.startswith("N2-"):
            step=int(stage[-1])
            return reply({"units":[unit(step*6,refs=[1,step*6])],"revision_nominations":
                [{"unit":step-1,"reason":"Reconsider prior inference","supporting_occurrences":[1,18]}]
                if step>1 else []})
        if stage=="N3-reconcile":
            return reply({"revisions":[{"unit":i,"disposition":"qualify",
                "reason":"Uncertainty remains","narrative":"Plausible circumstances, not certain.",
                "supporting_occurrences":[1,18]} for i in (1,2)]})
        if stage.startswith("generate-"):
            return reply({o["owner"]:[{"allocation":["Alternative "+m for m in o["members"]],
                          "interpretation":"Plausible alternative"}] for o in payload["targets"]})
        if "-select-" in stage:
            return reply({o["owner"]:{"ranking":["original","c1"] if stage.startswith("B-") else
                       ["c1","original"],"vetoes":[],"reason":"Plausible",
                       "narrative_use":"used" if o["narrative"] else "not_supplied",
                       "evidence_ids":[o["narrative"]["support"][0]["evidence_id"]] if o["narrative"] else []}
                       for o in payload["decisions"]})
        assert "-smooth-" in stage
        return reply({o["owner"]:{"rejected_prefix":[],"mismatch":"none","neighbor_id":"",
                       "basis":"No material mismatch","unresolved":False} for o in payload["decisions"]})


def campaign(fake):
    rows,v=fixture()
    w=[[f"u{i}" for i in range(6)],[f"u{i}" for i in range(12,18)]]
    a={r["id"]:r["primary"] for r in v["rows"]}
    return v,q.execute(fake,v,rows,w,a)


def test_complete_campaign_exact_maximum_and_independent_fixed_candidate_pools():
    fake=Fake()
    v,result=campaign(fake)
    assert result["status"]=="COMPLETE"
    assert set(result["tracks"])=={"A",*q.ARMS}
    assert len(fake.receipts)==q.RECORDING_CAP==37
    assert q.HISTORICAL_CALLS+2*q.RECORDING_CAP+q.CONTROL_CAP==92<=q.CAMPAIGN_CAP
    assert sum(x[0].startswith("generate-") for x in fake.requests)==2
    for i in range(6):
        batch=[x for x in fake.requests if x[0].endswith(f"-select-{i}")]
        assert len(batch)==4 and all(x[2]==batch[0][2] for x in batch)
        normalized=[]
        for _,payload,_ in batch:
            x=deepcopy(payload)
            for d in x["decisions"]:
                d["narrative"]=None
            normalized.append(x)
        assert all(x==normalized[0] for x in normalized)
    assert result["tracks"]["D3"]==result["tracks"]["C3"]
    assert result["tracks"]["D3"]["u8"]==v["rows"][8]["primary"]


@pytest.mark.parametrize("failed,missing",[("N1-global",("C1","D1")),
    ("N2-progress-2",("C2","C3","D2","D3")),("N3-reconcile",("C3","D3")),
    ("C2-select-0",("C2","D2")),("D3-smooth-0",("D3",))])
def test_terminal_model_failure_preserves_independent_work(failed,missing):
    fake=Fake(failed)
    _,result=campaign(fake)
    assert result["status"]=="PARTIAL" and failed in result["failures"]
    assert {"A","B"}<=set(result["tracks"])
    assert not set(missing)&set(result["tracks"])
    assert len([r for r in fake.receipts if r["stage"]==failed])==1


def test_no_substituted_treated_track_when_catalog_fails_and_no_candidate():
    class NoCandidates(Fake):
        def __call__(self,stage,prompt,payload,schema,budget=1024):
            if stage.startswith("generate-"):
                self.receipts.append({"stage":stage,"native":{}})
                return reply({o["owner"]:[] for o in payload["targets"]})
            return super().__call__(stage,prompt,payload,schema,budget)
    _,r=campaign(NoCandidates("N1-global"))
    assert "B" in r["tracks"] and "C1" not in r["tracks"]


def test_stage_caps_and_pre_request_capacity_admission():
    assert q.stage_cap("N1-global")==q.stage_cap("N2-progress-1")==32768
    assert q.stage_cap("C1-select-0")==q.stage_cap("D3-smooth-1")==16384
    req=q.request("N1-global","source",{"source":"x"*200},n.global_schema(fixture()[1]),2048)
    proxy=len(q.wire(req))+8192
    q.admit_capacity(req,proxy+32768)
    with pytest.raises(q.CapacityAdmissionError) as err:
        q.admit_capacity(req,proxy+32767)
    assert err.value.proof["status"]=="CONTEXT_CAPACITY_BLOCKED"


def test_blinded_packages_and_independent_rating_contract():
    v,r=campaign(Fake())
    plan={"view":v}
    seal={"schema":n.SCHEMA,"plan_sha256":digest(plan),"result":r}
    packs=q.packages_for(v,r,digest(seal))
    mapping=packs["assessment-mapping.json"]
    questions=packs["assessment-questions.json"]
    assert len(mapping["tracks"])==8 and len(questions["variants"])==8
    assert not any("C1"==x["id"] for x in questions["variants"])
    ratings={"questions_sha256":digest(questions),"assessor_kind":"independent_human",
             "source_and_english_competence":True,"blinded_to_arm_and_model_reasons":True,
             "assessor_id":"synthetic-test-only",
             "tracks":{k:{o:{d:"adequate" for d in (*q.DIMENSIONS,"overall")} for o in r["pools"]}
                       for k in mapping["tracks"]},
             "candidates":{k:"adequate" for k in mapping["candidates"]}}
    scored=q.score_observation(seal,plan,packs,ratings)
    assert scored["comparisons"]["C2_to_C3"]["dimensions"]["overall"]["equivalent"]==12
    bad=deepcopy(ratings);bad["assessor_kind"]="model"
    with pytest.raises(ValueError,match="attestation"):
        q.score_observation(seal,plan,packs,bad)


def test_no_private_text_in_natural_projection():
    v,r=campaign(Fake())
    plan={"view":v}
    native={"uncached_prompt_tokens":1,"output_tokens":1,"wall_s":1.}
    proof={"baseline_receipts":[native]}
    seal={"schema":n.SCHEMA,"plan_sha256":digest(plan),"result":r}
    packs=q.packages_for(v,r,digest(seal))
    projection=q.screened(v,r,proof,[],digest(seal),packs)
    body=json.dumps(projection)
    assert "Dialogue numéro" not in body and "Primary " not in body
    assert "A defensible narrative interpretation." not in body
    assert "Alternative u" not in body and "No material mismatch" not in body


def test_historical_archive_wrong_bytes_fail_closed(tmp_path):
    path=tmp_path/"wrong.tar.gz"
    path.write_bytes(b"not the authenticated archive")
    with pytest.raises(ValueError,match="identity mismatch"):
        q.historical_archive(path)


def test_exact_receipt_binding_rejects_wrong_wire_and_finish_reason():
    req=q.request("N1-global","test",{"source":"authored"},s.obj({"units":s.arr(s.STR)}),2048)
    from scripts.qualify_narrative_context import cost_receipt
    keys=("session_id","client_request_id","response_id","http_request_id","response_sha256",
          "native_log_sha256","native_start_sha256","native_request_id","engine_request_id")
    native={k:"identity" for k in keys}
    native.update(request_sha256=q.sha(q.wire(req)),max_tokens=32768,thinking_budget_sent=2048,
                  reasoning_effort_sent="xhigh",stop_reason="end_turn",prompt_tokens=10,
                  uncached_prompt_tokens=10,cached_prompt_tokens=0,output_tokens=50,
                  computed_prefill_tokens=10,model_thinking_tokens=20,thinking_control_tokens=1,
                  reported_thinking_tokens=21,wall_s=1.)
    response=reply({"units":["x"]})
    response["_client_request_diagnostics"]={"completion_attempts":[native]}
    receipt={"stage":"N1-global","intent_sha256":digest(req),"response_sha256":digest(response),
             "wall_s":1.,"native":cost_receipt(native)}
    q.verify_receipt(req,response,receipt,req,"N1-global")
    changed=deepcopy(response)
    changed["choices"][0]["finish_reason"]="length"
    with pytest.raises(ValueError,match="finish reason"):
        q.verify_receipt(req,changed,{**receipt,"response_sha256":digest(changed)},req,"N1-global")
    changed_req={**req,"max_tokens":16384}
    with pytest.raises(ValueError,match="wire/controls"):
        q.verify_receipt(changed_req,response,{**receipt,"intent_sha256":digest(changed_req)},
                         changed_req,"N1-global")


def test_synthetic_controls_are_four_distinct_frozen_inputs():
    cases=list(q.control_cases())
    assert len(cases)==q.CONTROL_CAP==4
    assert len({name for name,_,_,_ in cases})==4
    for _,v,cat,noms in cases:
        payload,schema=n.reconciliation_request(v,cat,noms)
        assert payload["source"]==n.ledger(v)
        assert len(cat["units"])==3
        assert all(u["available"] for u in cat["units"])
        assert "expected" not in payload and "labels" not in payload

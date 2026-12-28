"""Exact production corrective-realization regressions, no native model spend."""
from copy import deepcopy
import json

import pytest

from nvidia_transcribe import corrective_realization as cr, connected_units
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_projection import replay_comparisons
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig
from nvidia_transcribe.resource_lifecycle import ResourceLifecycleError
from test_recording_review import row, config, Model, NominationModel, Provider, run, reply, evidence_request, owned_blocks


def cfg(limit=2,**kwargs):
    return config(semantic_processing=SemanticProcessingConfig(corrective_realization_limit=limit),**kwargs)


def assessment(*, original="deficient", proposal="deficient", readability=True):
    findings=[{"dimension":"meaning","criterion":"Affiliation relation","source_basis":"Actual source role relation",
               "materiality":"consequential","original":original,"proposal":"supported"}]
    if readability:
        findings.append({"dimension":"readability","criterion":"Complete joined clause",
                         "source_basis":"Actual complete English syntax","materiality":"consequential",
                         "original":"supported","proposal":"deficient"})
    # The defective proposal may preserve the meaning but lose readability.
    return {"findings":findings,"reason":"Compare actual relation and complete syntax.",
            "owned_meaning":{"original":{"status":original,"basis":"Actual source relation"},
                                   "proposal":{"status":"supported","basis":"Actual source relation"}}}


def positive(*, original="deficient"):
    return assessment(original=original,proposal="supported",readability=False)


class CorrectiveModel(Model):
    def __init__(self, propose=None, *, invalid_first=False, unknown=False, prior=False, incumbent=False):
        super().__init__(propose or (lambda t,p:{"corrected_text":"A malformed conditional"}))
        self.invalid_first=invalid_first
        self.unknown=unknown
        self.prior=prior
        self.incumbent=incumbent
        self.bound=None
        self.generations=0
    def bind_native_attempt_journal(self,path):
        self.bound=path
    def complete_without_recovery(self,**kwargs):
        assert self.bound is not None and "retry_max_tokens" not in kwargs
        assert (kwargs["thinking_budget"],kwargs["max_tokens"])==(8192,12288)
        p=json.loads(kwargs["messages"][-1]["content"])
        self.calls.append(p)
        if "allocation_keys" in p:
            self.generations+=1
            if self.unknown:
                raise ResourceLifecycleError("ninfer_native_attempt_unverified")
            if self.invalid_first and self.generations==1:
                return reply({"result":{"status":"unresolved","allocation":{"r01":"Inconsistent text"}}})
            assert [r["id"] for r in p["owned_source_binding"]]==list(p["allocation_keys"].values())
            return reply({"result":{
                "allocation":{k:"Faithful complete "+str(i) for i,k in enumerate(p["allocation_keys"])},
                **({"writing_refs":[]} if p["writing_references"] else {})}})
        pair=p["assessment_pair"]
        assert pair["original"]["kind"] in ("primary","proposal")
        assert pair["proposal"]["kind"] in ("repair","earlier")
        assert "base_decision" not in p["corrective_context"]
        assert all(t["machine_translation"]=="Original incomplete."
                   for b in owned_blocks(p) for t in b["constituents"])
        assert all("proposed_translation" not in b["row"] for b in p["ordered_passage"]
                   if b.get("context_only"))
        if pair["proposal"]["kind"]=="repair":
            assert p["repair_evidence_binding"]["authority"]=="input_binding_not_semantic_entailment"
            assert p["repair_evidence_binding"]["owned_source"]
        return reply({"decisions":{"d01":positive()}})
    def complete(self,*,messages,**kwargs):
        p=json.loads(messages[-1]["content"])
        if "target_utterances" in p:
            return super().complete(messages=messages,**kwargs)
        self.calls.append(p)
        assert p["candidate_admission_policy"]==cr.POLICY
        value=assessment()
        if self.incumbent:
            # Independent meaning repair selected even though a shared
            # consequential readability defect remains.
            value["findings"][1]["original"]="deficient"
        return reply({"decisions":{b["key"]:value for b in owned_blocks(p)}})


def fixture_rows(n=2):
    return [row(i,"若失信则不得赏。","Original incomplete.",speaker=f"S{i}") for i in range(n)]


def test_repair_actual_selected_delivery_replay_and_owner_local_invalid(tmp_path):
    rows=fixture_rows()
    cp=tmp_path/"review.json"
    model=CorrectiveModel(invalid_first=True)
    out,report=run(rows,model,cfg=cfg(),checkpoint_path=cp)
    assert report["status"]=="completed" and model.generations==2
    assert out[0]["translated_text"]==rows[0]["machine_translated_text"]
    assert out[0]["translation_review_status"]=="review_unresolved_corrective_preserved_machine_translation"
    assert out[1]["translated_text"]=="Faithful complete 0"
    assert out[1]["translation_review_status"]=="corrected"
    assert report["corrective_realization"]["calls_this_invocation"]==3
    a,b=report["corrective_realization"]["receipts"]
    assert a["continuity_fallback"] and b["status"]=="repair_admitted"
    assert [r["source_text"] for r in out]==[r["source_text"] for r in rows]
    assert [r["machine_translated_text"] for r in out]==[r["machine_translated_text"] for r in rows]
    doc=json.loads(cp.read_text())
    replayed=replay_comparisons({"utterances":out,"translation_review":report,"source_language":"zh"},doc)
    assert replayed["decision_count"]==2
    assert replayed["decisions"][1]["corrective_realization"]==b
    again=CorrectiveModel()
    same,summary=run(rows,again,cfg=cfg(),checkpoint_path=cp)
    assert same==out and not again.calls and summary["api_calls"]==0
    assert summary["corrective_realization"]["receipts"]==[a,b]


def test_prior_complete_candidate_is_assessed_without_regeneration(tmp_path):
    rows=fixture_rows(1)
    uid=rows[0]["id"]
    def propose(t,p):
        if "supplementary_observations" in p:
            return {"corrected_text":"A malformed conditional"}
        return {"corrected_text":"Prior complete candidate.","evidence_request":evidence_request(uid)}
    model=CorrectiveModel(propose,prior=True)
    cp=tmp_path/"review.json"
    out,report=run(rows,model,cfg=cfg(),evidence_provider=Provider(),checkpoint_path=cp)
    assert report["status"]=="completed" and model.generations==0
    assert out[0]["translated_text"]=="Prior complete candidate."
    assert out[0]["translation_review_initial_proposal"]["corrected_text"]=="Prior complete candidate."
    assert out[0]["translation_review_corrective_realization"]["status"]=="earlier_admitted"
    assert out[0]["translation_review_supplement_request_sha256"]
    assert report["corrective_realization"]["calls_this_invocation"]==1
    replay_comparisons({"utterances":out,"translation_review":report,"source_language":"zh"},json.loads(cp.read_text()))


def test_selected_incumbent_is_not_relabelled_primary(tmp_path):
    rows=fixture_rows(1)
    model=CorrectiveModel(incumbent=True)
    # Current selected candidate has a shared readability defect, so its
    # whole-allocation disposition is deficient despite material gain.
    cp=tmp_path/"review.json"
    out,report=run(rows,model,cfg=cfg(),checkpoint_path=cp)
    assert report["status"]=="completed"
    assert out[0]["translated_text"]=="Faithful complete 0"
    assert report["corrective_realization"]["calls_this_invocation"]==2
    assert set(out[0]["translation_review_corrective_realization"]["attempt_refs"])=={"generation","repair"}
    assert out[0]["translation_comparative_review"]["assessment_pair"]["original"]["kind"]=="proposal"
    assert out[0]["machine_translated_text"]=="Original incomplete."


def test_budget_and_unknown_attempt_no_replay_even_fresh(tmp_path):
    rows=fixture_rows()
    model=CorrectiveModel()
    cp=tmp_path/"review.json"
    out,report=run(rows,model,cfg=cfg(limit=1),checkpoint_path=cp)
    assert report["corrective_realization"]["admitted_owners"]==1 and model.generations==1
    assert out[1]["translation_review_corrective_realization"]["status"]=="budget_exhausted"
    unknown=CorrectiveModel(unknown=True)
    other=tmp_path/"unknown.json"
    _,failed=run(rows,unknown,cfg=cfg(),checkpoint_path=other)
    assert failed["status"]=="completed_with_errors" and unknown.generations==1
    for resume in (True,False):
        fresh=CorrectiveModel()
        with pytest.raises(ResourceLifecycleError,match="corrective_unresolved_attempt"):
            run(rows,fresh,cfg=cfg(),checkpoint_path=other,resume=resume)
        assert not fresh.calls


def repair_payload(*,writing=False):
    base={"ordered_passage":[{"key":"d01","constituents":[
        {"utterance_id":"a","source_text":"若失信则不得赏。"}]}]}
    if writing:
        base["prior_literal_observations"]=[{
            "context_only":True,"authority":"observed_writing_not_speech",
            "receipt_sha256":"a"*64,"observation_sha256":"b"*64,
            "literal_observation":{"caption_id":"observed","literal_text":"令牌"}}]
    messages,schema=cr._repair_projection(base,["a"])
    return json.loads(messages[-1]["content"]),schema


@pytest.mark.parametrize("defect",["wrong_owner","missing_owner","duplicate_key","old_status",
                                  "old_quote","foreign_ref","alias_ref","unresolved_with_text","empty_text"])
def test_repair_strict_discrimination_and_source_binding(defect):
    payload,schema=repair_payload(writing=defect in ("foreign_ref","alias_ref"))
    item={"allocation":{"r01":"No reward if faith is broken."}}
    if defect=="wrong_owner":
        item["allocation"]={"r02":"Wrong"}
    elif defect=="missing_owner":
        item["allocation"]={}
    elif defect=="duplicate_key":
        raw='{"result":{"allocation":{"r01":"A","r01":"B"}}}'
        with pytest.raises(ValueError):
            cr._parse_repair({"choices":[{"finish_reason":"stop","message":{"content":raw}}]},payload)
        return
    elif defect=="old_status":
        item["status"]="candidate"
    elif defect=="old_quote":
        item["support"]=[{"id":"a","quote":"not present"}]
    elif defect in ("foreign_ref","alias_ref"):
        item["writing_refs"]=["foreign" if defect=="foreign_ref" else "r01"]
    elif defect=="unresolved_with_text":
        item["status"]="unresolved"
    else:
        item["allocation"]["r01"]=" "
    with pytest.raises(ValueError):
        cr._parse_repair(reply({"result":item}),payload)
    assert cr._parse_repair(reply({"result":None}),payload) is None


def test_source_bound_without_copied_quotes_and_exact_writing_aliases():
    payload,schema=repair_payload()
    assert schema["properties"]["result"]["anyOf"][1]=={"type":"null"}
    assert set(schema["properties"]["result"]["anyOf"][0]["properties"])=={"allocation"}
    texts,support=cr._parse_repair(reply({"result":{"allocation":{"r01":"No reward for breaking faith."}}}),payload)
    assert texts==["No reward for breaking faith."]
    assert support=={"owned_source":[{"id":"a","span":[0,len("若失信则不得赏。")],
        "source_sha256":digest("若失信则不得赏。"),"authority":"native_source"}],
        "writing":[],"authority":"input_binding_not_semantic_entailment"}
    payload,schema=repair_payload(writing=True)
    assert schema["properties"]["result"]["anyOf"][0]["properties"]["writing_refs"]["items"]["enum"]==["w01"]
    texts,support=cr._parse_repair(reply({"result":{"allocation":{"r01":"English."},
                                                    "writing_refs":["w01","w01"]}}),payload)
    assert len(support["writing"])==1
    assert support["writing"][0]["bindings"][0]["scope"]=="context_only"
    assert support["writing"][0]["bindings"][0]["receipt_sha256"]=="a"*64
    forged=deepcopy(payload)
    forged["writing_references"]["w01"]["literal_text"]="Fabricated."
    with pytest.raises(ValueError,match="Repair evidence binding mismatch"):
        cr._parse_repair(reply({"result":{"allocation":{"r01":"English."},"writing_refs":["w01"]}}),forged)
    with pytest.raises(ValueError,match="Repair source ownership mismatch"):
        cr._repair_projection(payload,["foreign"])


def test_writing_read_for_the_same_batch_is_context_only_and_never_another_owners():
    seen={"context_only":True,"authority":"observed_writing_not_speech",
          "receipt_sha256":"a"*64,"observation_sha256":"b"*64,
          "literal_observation":{"caption_id":"observed","literal_text":"令牌"}}
    def project(target):
        return cr._repair_projection({"ordered_passage":[{"key":"d01","constituents":[
            {"utterance_id":"a","source_text":"若失信则不得赏。"}]}],
            "batch_literal_contexts":{"observations":[seen],
                                      "groups":[{"target_ids":[target],"observation_indices":[0]}]}},["a"])
    writing=json.loads(project("a")[0][-1]["content"])["writing_references"]
    assert [(w["literal_text"],w["bindings"][0]["scope"]) for w in writing.values()]==[("令牌","context_only")]
    with pytest.raises(ValueError,match="Foreign supplementary repair context"):
        project("b")



def test_adequate_incumbent_and_disabled_route_do_not_dispatch_correction(tmp_path):
    rows=fixture_rows(1)
    class Adequate(CorrectiveModel):
        def complete(self,*,messages,**kwargs):
            p=json.loads(messages[-1]["content"])
            if "target_utterances" in p:
                return super().complete(messages=messages,**kwargs)
            self.calls.append(p)
            return reply({"decisions":{b["key"]:positive() for b in owned_blocks(p)}})
    client=Adequate()
    _,report=run(rows,client,cfg=cfg(),checkpoint_path=tmp_path/"review.json")
    assert report["status"]=="completed" and len(client.calls)==2
    assert report["corrective_realization"]["receipts"]==[]
    base=Model(lambda t,p:{"corrected_text":"Ordinary."})
    _,report=run(rows,base,checkpoint_path=tmp_path/"ordinary.json")
    assert "corrective_realization" not in report and len(base.calls)==2
    assert "corrective_realization_limit" not in SemanticProcessingConfig().as_dict()


def test_rehashed_corrective_wire_rejected_on_resume_and_replay(tmp_path):
    rows=fixture_rows(1)
    cp=tmp_path/"review.json"
    out,report=run(rows,CorrectiveModel(),cfg=cfg(),checkpoint_path=cp)
    assert report["status"]=="completed"
    doc=json.loads(cp.read_text())
    wrapped,=doc["records"].values()
    record=wrapped["record"]
    slot=record["corrective_realization"][rows[0]["id"]]["attempts"]["generation"]
    req=record["requests"].pop(slot["request_sha256"])
    payload=json.loads(req["messages"][-1]["content"])
    payload["corrective_context"]["incumbent"]["allocation"][0]["english"]="Fabricated incumbent"
    req["messages"][-1]["content"]=json.dumps(payload)
    ref=digest(req)
    record["requests"][ref]=req
    slot["request_sha256"]=ref
    wrapped["sha256"]=digest(record)
    cp.write_text(json.dumps(doc),encoding="utf-8")
    with pytest.raises(ValueError,match="Corrective request projection mismatch"):
        replay_comparisons({"utterances":out,"translation_review":report,"source_language":"zh"},doc)
    model=CorrectiveModel()
    _,failed=run(rows,model,cfg=cfg(),checkpoint_path=cp)
    assert failed["status"]=="completed_with_errors" and not model.calls


def test_connected_allocation_is_atomic(tmp_path):
    rows=[row(0,"若失信","Original incomplete.",start=1,end=2),
          row(1,"则不得赏。","Original incomplete.",start=2.1,end=3)]
    for group in connected_units.nominate(rows):
        candidate={**connected_units.request_record(group,[]),"joint_mt":"Original incomplete.","joint_input_tokens":8}
        for r in group:
            r["translation_unit_candidate"]=deepcopy(candidate)
    assert connected_units.groups(rows)==[[0,1]]
    cp=tmp_path/"review.json"
    out,report=run(rows,CorrectiveModel(),cfg=cfg(),checkpoint_path=cp)
    assert report["status"]=="completed"
    assert [r["translated_text"] for r in out]==["Faithful complete 0","Faithful complete 1"]
    assert out[0]["translation_unit"]==out[1]["translation_unit"]
    assert out[0]["translation_review_corrective_realization"]==out[1]["translation_review_corrective_realization"]
    replay_comparisons({"utterances":out,"translation_review":report,"source_language":"zh"},json.loads(cp.read_text()))


class RetryingModel(CorrectiveModel,NominationModel):
    """Corrective stages plus the keyed one-line proposal retry."""


def _retried_row_record(path):
    record,=[w["record"] for w in json.loads(path.read_text())["records"].values()]
    ref=record["proposal_row_recovery"]["request_sha256"]
    assert ref!=record["proposal_request_sha256"]
    return record,ref


def test_a_retried_line_kept_as_incumbent_names_the_request_that_wrote_it(tmp_path):
    rows=fixture_rows(2)
    first=rows[0]["id"]
    def propose(t,p):
        blank=t["utterance_id"]==first and "response_keys" not in p
        return {"corrected_text":"" if blank else "A malformed conditional"}
    cp=tmp_path/"review.json"
    out,report=run(rows,RetryingModel(propose,incumbent=True),cfg=cfg(),checkpoint_path=cp)
    assert report["status"]=="completed"
    record,ref=_retried_row_record(cp)
    pairs=[r["translation_comparative_review"]["assessment_pair"]["original"] for r in out]
    assert [p["kind"] for p in pairs]==["proposal","proposal"]
    assert [p["request_sha256"] for p in pairs]==[ref,record["proposal_request_sha256"]]
    replay_comparisons({"utterances":out,"translation_review":report,"source_language":"zh"},json.loads(cp.read_text()))
    again=CorrectiveModel()
    same,summary=run(rows,again,cfg=cfg(),checkpoint_path=cp)
    assert same==out and not again.calls and summary["api_calls"]==0


def test_a_retried_line_reassessed_as_earlier_names_the_request_that_wrote_it(tmp_path):
    rows=fixture_rows(2)
    first=rows[0]["id"]
    def propose(t,p):
        if "supplementary_observations" in p:
            return {"corrected_text":"A malformed conditional"}
        if t["utterance_id"]!=first:
            return {"corrected_text":"A malformed conditional"}
        if "response_keys" not in p:
            return {"corrected_text":""}
        return {"corrected_text":"Prior complete candidate.","evidence_request":evidence_request(first)}
    cp=tmp_path/"review.json"
    out,report=run(rows,RetryingModel(propose,prior=True),cfg=cfg(),evidence_provider=Provider(),checkpoint_path=cp)
    assert report["status"]=="completed" and out[0]["translated_text"]=="Prior complete candidate."
    record,ref=_retried_row_record(cp)
    earlier=out[0]["translation_comparative_review"]["assessment_pair"]["proposal"]
    assert earlier["kind"]=="earlier" and earlier["request_sha256"]==ref
    replay_comparisons({"utterances":out,"translation_review":report,"source_language":"zh"},json.loads(cp.read_text()))


def test_corrective_repair_rejects_a_row_retry_that_failed_in_transport(tmp_path):
    rows=fixture_rows(2)
    first=rows[0]["id"]
    def propose(t,p):
        blank=t["utterance_id"]==first and "response_keys" not in p
        return {"corrected_text":"" if blank else "Better."}
    cp=tmp_path/"review.json"
    run(rows,RetryingModel(propose),cfg=cfg(),checkpoint_path=cp)
    from nvidia_transcribe.translation_review import _entry
    record,ref=_retried_row_record(cp)
    targets=[_entry(r,i) for i,r in enumerate(rows)]
    assert cr._initial_entries(record,targets)[first]["corrected_text"]=="Better."
    failed=deepcopy(record["requests"].pop(ref))
    failed["transport_error"]="connection lost"
    record["requests"][digest(failed)]=failed
    record["proposal_row_recovery"]["request_sha256"]=digest(failed)
    with pytest.raises(ValueError,match="source request identity"):
        cr._initial_entries(record,targets)


@pytest.fixture
def unmarked_selection_policy(monkeypatch):
    """Produce receipts without the current selection-policy marker, as jobs
    reviewed before #120 B3/B4 did, so their adequate-incumbent lane still
    executes and replays under the rule it was produced with."""
    from nvidia_transcribe import review_execution
    original=review_execution.strengthen_comparison
    def unmarked(*args,**kwargs):
        messages,schema=original(*args,**kwargs)
        data=json.loads(messages[-1]["content"])
        data.pop("selection_policy",None)
        messages[-1]["content"]=json.dumps(data,ensure_ascii=False,separators=(",",":"))
        return messages,schema
    monkeypatch.setattr(review_execution,"strengthen_comparison",unmarked)


def test_supported_supplemental_incumbent_does_not_discard_earlier_candidate(tmp_path, unmarked_selection_policy):
    rows=fixture_rows(1)
    uid=rows[0]["id"]
    def propose(t,p):
        if "supplementary_observations" in p:
            return {"corrected_text":"Later candidate."}
        return {"corrected_text":"Earlier candidate.","evidence_request":evidence_request(uid)}
    class Earlier(CorrectiveModel):
        def complete(self,*,messages,**kwargs):
            p=json.loads(messages[-1]["content"])
            if "target_utterances" in p:
                return super().complete(messages=messages,**kwargs)
            self.calls.append(p)
            return reply({"decisions":{b["key"]:positive() for b in owned_blocks(p)}})
    model=Earlier(propose)
    out,report=run(rows,model,cfg=cfg(),evidence_provider=Provider(),checkpoint_path=tmp_path/"review.json")
    assert report["status"]=="completed" and model.generations==0
    assert out[0]["translated_text"]=="Earlier candidate."
    receipt=out[0]["translation_review_corrective_realization"]
    assert receipt["status"]=="earlier_admitted" and set(receipt["attempt_refs"])=={"earlier"}


def test_separate_uncertain_specificity_does_not_erase_known_repair(tmp_path):
    class Competing(CorrectiveModel):
        def complete(self,*,messages,**kwargs):
            p=json.loads(messages[-1]["content"])
            if "target_utterances" in p:
                return super().complete(messages=messages,**kwargs)
            self.calls.append(p)
            value=positive()
            value["owned_meaning"]["proposal"]["status"]="uncertain"
            value["findings"].append({"dimension":"meaning","criterion":"Specific participant",
                "source_basis":"Source does not determine the extra specificity.",
                "materiality":"consequential","original":"supported","proposal":"uncertain"})
            return reply({"decisions":{b["key"]:value for b in owned_blocks(p)}})
    model=Competing()
    out,report=run(fixture_rows(1),model,cfg=cfg(),checkpoint_path=tmp_path/"review.json")
    assert report["status"]=="completed" and model.generations==1
    assert out[0]["translation_review_corrective_realization"]["status"]=="repair_admitted"


def test_only_ambiguity_never_authorizes_repair(tmp_path):
    class Ambiguous(CorrectiveModel):
        def complete(self,*,messages,**kwargs):
            p=json.loads(messages[-1]["content"])
            if "target_utterances" in p:
                return super().complete(messages=messages,**kwargs)
            self.calls.append(p)
            value=positive(original="uncertain")
            value["findings"][0]["proposal"]="uncertain"
            value["owned_meaning"]["proposal"]["status"]="uncertain"
            return reply({"decisions":{b["key"]:value for b in owned_blocks(p)}})
    model=Ambiguous()
    _,report=run(fixture_rows(1),model,cfg=cfg(),checkpoint_path=tmp_path/"review.json")
    assert report["status"]=="completed" and model.generations==0 and len(model.calls)==2


def test_unadmitted_raw_visual_literal_is_not_eligible_repair_support():
    payload,_=repair_payload()
    receipt={"status":"observed","kind":"visual","target_id":"a","visible_text":[{
        "caption_id":"raw","source_language_match":True,"literal_text":"未经准入",
        "text_kind":"dialogue_caption","related_occurrence_ids":["a"]}]}
    payload["supplementary_observations"]=[receipt]
    messages,_=cr._repair_projection(payload,["a"])
    data=json.loads(messages[-1]["content"])
    assert not data["writing_references"]
    with pytest.raises(ValueError,match="Invalid repair candidate"):
        cr._parse_repair(reply({"result":{"allocation":{"r01":"English."},"writing_refs":["raw"]}}),data)
    payload["caption_alternatives"]=[{"id":"a","alternatives":[{"caption_id":"raw","literal_text":"未经准入"}]}]
    messages,_=cr._repair_projection(payload,["a"])
    data=json.loads(messages[-1]["content"])
    _,support=cr._parse_repair(reply({"result":{"allocation":{"r01":"English."},"writing_refs":["w01"]}}),data)
    assert support["writing"][0]["bindings"]==[{"scope":"direct_admitted","owner":"a",
                                                   "receipt_sha256s":[digest(receipt)]}]
    payload["supplementary_observations"]=[{**receipt,"target_id":"foreign"}]
    with pytest.raises(ValueError,match="Missing admitted repair caption receipt"):
        cr._repair_projection(payload,["a"])
    payload["supplementary_observations"]=[]
    with pytest.raises(ValueError,match="Missing admitted repair caption receipt"):
        cr._repair_projection(payload,["a"])



def test_post_response_checkpoint_failure_stops_remaining_batches(tmp_path,monkeypatch):
    from nvidia_transcribe.review_execution import ReviewProgress
    original=ReviewProgress.save
    failed=False
    def save(self):
        nonlocal failed
        if not failed and any(slot.get("status")=="received"
                for record in self.records.values()
                for owner in record.get("corrective_realization",{}).values()
                for slot in owner["attempts"].values()):
            failed=True
            raise OSError("Fixture: disk write failed after physical response")
        return original(self)
    monkeypatch.setattr(ReviewProgress,"save",save)
    model=CorrectiveModel()
    cp=tmp_path/"review.json"
    _,report=run(fixture_rows(),model,cfg=cfg(batch_size=1),checkpoint_path=cp)
    assert failed and report["status"]=="completed_with_errors" and model.generations==1
    assert report["resource_blocked_reason"]=="corrective_receipt_unverified"
    assert report["corrective_realization"]["incomplete_batches"]
    with pytest.raises(ResourceLifecycleError,match="corrective_unresolved_attempt"):
        run(fixture_rows(),CorrectiveModel(),cfg=cfg(batch_size=1),checkpoint_path=cp,resume=False)


def test_studio_config_and_actual_dual_delivery(tmp_path):
    from nvidia_transcribe.studio_api import Options
    from nvidia_transcribe.subtitles import render_subtitles,SubtitleConfig
    from pathlib import Path
    opt=Options(source_language="zh")
    assert opt.adaptive_semantics=="auto" and opt.semantic_processing is None
    rows=fixture_rows(1)
    cp=tmp_path/"review.json"
    out,report=run(rows,CorrectiveModel(),checkpoint_path=cp,adaptive_semantics=True)
    assert report["corrective_realization"]["routing"]=="automatic"
    contract={"utterances":out,"translation_review":report,"source_language":"zh","target_language":"en"}
    result=render_subtitles(contract,output_dir=tmp_path/"render",episode_stem="fixture",
                            config=SubtitleConfig(ass_layout="standard"))
    assert set(result["outputs"])=={"srt","ass"}
    for path in result["outputs"].values():
        assert "Faithful complete 0" in Path(path).read_text()
        assert "Original incomplete." not in Path(path).read_text()


def test_candidate_semantic_axis_preserves_measured_physical_authority():
    raw=positive(original="supported")
    raw["findings"][0]["original"]="supported"
    raw["findings"].append({"dimension":"readability","criterion":"Reading burden",
          "source_basis":"Actual reading burden","materiality":"consequential",
          "original":"deficient","proposal":"supported"})
    m={"protected_gain":True,"formats":{"srt":{"before_peak":36.,"after_peak":17.},
                                        "ass":{"before_peak":36.,"after_peak":17.}}}
    decision=cr.reduce_candidate_assessment(raw,m)
    assert decision["selection_authority"]=="measured_physical"
    assert decision["choice"]=="proposal"
    assert cr.reduce_candidate_assessment(raw,{**m,"protected_gain":False})["choice"]=="original"
    bad=deepcopy(raw)
    bad["findings"][0]["proposal"]="deficient"
    assert cr.reduce_candidate_assessment(bad,m)["choice"]=="original"
    bad=deepcopy(raw)
    bad["owned_meaning"]["proposal"]["status"]="uncertain"
    assert cr.reduce_candidate_assessment(bad,m)["choice"]=="original"
    with pytest.raises(ValueError,match="Invalid material meaning assessment"):
        cr.canonical_assessment({"allocation_adequacy":raw["owned_meaning"],
                                 "findings":raw["findings"],"reason":raw["reason"]})


def test_support_annotation_rejected_not_cleaned():
    payload,_=repair_payload()
    value={"allocation":{"r01":"Enter with the pass. [凭券]"}}
    with pytest.raises(ValueError,match="Source-script annotation"):
        cr._parse_repair(reply({"result":value}),payload)
    value["allocation"]["r01"]="Enter with the pass."
    assert cr._parse_repair(reply({"result":value}),payload)[0]==["Enter with the pass."]


def test_quality_budget_reserves_material_lane_across_batches(tmp_path, unmarked_selection_policy):
    rows=fixture_rows(4)
    early={rows[0]["id"],rows[1]["id"]}
    def propose(t,p):
        uid=t["utterance_id"]
        if uid in early:
            if "supplementary_observations" in p:
                return {"corrected_text":"Later candidate."}
            return {"corrected_text":"Earlier candidate.","evidence_request":evidence_request(uid)}
        return {"corrected_text":"A malformed conditional"}
    class Prioritize(CorrectiveModel):
        def complete(self,*,messages,**kwargs):
            p=json.loads(messages[-1]["content"])
            if "target_utterances" in p:
                return super().complete(messages=messages,**kwargs)
            self.calls.append(p)
            return reply({"decisions":{b["key"]:(positive() if b["constituents"][0]["utterance_id"] in early
                else assessment()) for b in owned_blocks(p)}})
    model=Prioritize(propose)
    cp=tmp_path/"review.json"
    out,report=run(rows,model,cfg=cfg(limit=2,batch_size=1),evidence_provider=Provider(),checkpoint_path=cp)
    assert report["status"]=="completed"
    assert report["corrective_realization"]["adequate_incumbents_examined"]==1
    assert model.generations==1
    assert out[1]["translation_review_corrective_realization"]["status"]=="earlier_assessment_budget_exhausted"
    assert out[2]["translation_review_corrective_realization"]["status"]=="repair_admitted"
    assert out[3]["translation_review_corrective_realization"]["status"]=="budget_exhausted"
    replay_comparisons({"utterances":out,"translation_review":report,"source_language":"zh"},json.loads(cp.read_text()))
    assert SemanticProcessingConfig(corrective_realization_limit=32).corrective_realization_limit==32
    with pytest.raises(ValueError):
        SemanticProcessingConfig(corrective_realization_limit=33)


def test_candidate_policy_cannot_be_rebound_to_legacy_semantic_schema(tmp_path):
    from nvidia_transcribe.review_execution import comparison_ownership, keyed_schema
    cp=tmp_path/"review.json"
    out,report=run(fixture_rows(1),CorrectiveModel(),cfg=cfg(),checkpoint_path=cp)
    assert report["status"]=="completed"
    record=next(iter(json.loads(cp.read_text())["records"].values()))["record"]
    request=next(r for r in record["requests"].values() if r["stage"]=="comparison")
    payload=json.loads(request["messages"][-1]["content"])
    aliases,_,_=comparison_ownership(payload,request["schema"])
    _,legacy=keyed_schema(list(aliases.values()),explicit_materiality=True,typed_adequacy=True)
    with pytest.raises(ValueError,match="Candidate admission policy/schema mismatch"):
        comparison_ownership(payload,legacy)
    wrong=deepcopy(payload)
    wrong.pop("candidate_admission_policy")
    with pytest.raises(ValueError,match="Candidate admission policy/schema mismatch"):
        comparison_ownership(wrong,request["schema"])


def test_whole_meaning_is_positive_authority_without_redundant_finding(tmp_path):
    class SummaryOnly(CorrectiveModel):
        def complete_without_recovery(self,**kwargs):
            data=json.loads(kwargs["messages"][-1]["content"])
            response=super().complete_without_recovery(**kwargs)
            if "assessment_pair" in data:
                value=positive()
                value["findings"]=[]
                return reply({"decisions":{"d01":value}})
            return response
    model=SummaryOnly(incumbent=True)
    cp=tmp_path/"review.json"
    rows=fixture_rows(1)
    out,report=run(rows,model,cfg=cfg(),checkpoint_path=cp)
    assert report["status"]=="completed"
    assert out[0]["translated_text"]=="Faithful complete 0"
    decision=out[0]["translation_comparative_review"]
    assert decision["findings"]==[] and decision["selection_authority"]=="independent_meaning"
    assert decision["assessment_pair"]["original"]["kind"]=="proposal"
    assert report["corrective_realization"]["calls_this_invocation"]==2
    replay=replay_comparisons({"utterances":out,"translation_review":report,"source_language":"zh"},
                              json.loads(cp.read_text()))
    assert replay["decisions"][0]["assessment_pair"]==decision["assessment_pair"]
    fresh=SummaryOnly(incumbent=True)
    same,summary=run(rows,fresh,cfg=cfg(),checkpoint_path=cp)
    assert same==out and not fresh.calls and summary["api_calls"]==0


def test_conflicting_positive_is_not_source_ambiguity_or_a_new_veto_on_repair(tmp_path):
    class Conflict(CorrectiveModel):
        def complete(self,*,messages,**kwargs):
            data=json.loads(messages[-1]["content"])
            if "target_utterances" in data:
                return super().complete(messages=messages,**kwargs)
            self.calls.append(data)
            value=positive()
            value["findings"].append({"dimension":"meaning","criterion":"Consequence",
                "source_basis":"Actual consequence","materiality":"consequential",
                "original":"deficient","proposal":"deficient"})
            return reply({"decisions":{b["key"]:value for b in owned_blocks(data)}})
    model=Conflict()
    cp=tmp_path/"review.json"
    out,report=run(fixture_rows(1),model,cfg=cfg(),checkpoint_path=cp)
    assert report["status"]=="completed" and model.generations==1
    record=next(iter(json.loads(cp.read_text())["records"].values()))["record"]
    plan=next(iter(record["corrective_realization"].values()))["plan"]
    assert plan["dispositions"]["proposal"]=="conflicted" and plan["repairable"]
    assert out[0]["translation_review_corrective_realization"]["status"]=="repair_admitted"


def test_specific_shared_residual_allows_partial_material_improvement():
    value=positive()
    value["owned_meaning"]["proposal"]["status"]="deficient"
    value["findings"].append({"dimension":"meaning","criterion":"Shared unresolved relation",
        "source_basis":"An actual material proposition remains absent","materiality":"consequential",
        "original":"deficient","proposal":"deficient"})
    decision=cr.reduce_candidate_assessment(value,None)
    assert decision["choice"]=="proposal" and cr.disposition(decision,"proposal")=="deficient"
    bad=deepcopy(value)
    bad["findings"][-1]["original"]="supported"
    assert cr.reduce_candidate_assessment(bad,None)["choice"]=="original"
    # Unaccounted deficiency does not establish that the residual is shared.
    value["findings"].pop()
    assert cr.reduce_candidate_assessment(value,None)["choice"]=="original"


def test_material_veto_overrides_positive_summary_and_empty_is_not_preference():
    bad=positive(original="supported")
    bad["findings"][0].update(original="supported",proposal="deficient")
    decision=cr.reduce_candidate_assessment(bad,None)
    assert decision["choice"]=="original"
    assert decision["meaning_dispositions"]["proposal"]=="conflicted"
    same=positive(original="supported")
    same["findings"]=[]
    assert cr.reduce_candidate_assessment(same,None)["choice"]=="original"
    from nvidia_transcribe.review_execution import evaluate_findings
    with pytest.raises(ValueError):
        evaluate_findings({"findings":[],"reason":"No contrast"})


def test_old_candidate_schema_not_reinterpreted_as_new_policy(tmp_path):
    from nvidia_transcribe.review_execution import comparison_ownership
    cp=tmp_path/"review.json"
    run(fixture_rows(1),CorrectiveModel(),cfg=cfg(),checkpoint_path=cp)
    record=next(iter(json.loads(cp.read_text())["records"].values()))["record"]
    request=next(r for r in record["requests"].values() if r["stage"]=="comparison")
    payload=json.loads(request["messages"][-1]["content"])
    schema=deepcopy(request["schema"])
    for value in schema["properties"]["decisions"]["properties"].values():
        value["properties"]["material_meaning_adequacy"]=value["properties"].pop("owned_meaning")
        value["required"]=[("material_meaning_adequacy" if k=="owned_meaning" else k) for k in value["required"]]
        value["properties"]["findings"]["minItems"]=1
    with pytest.raises(ValueError,match="Candidate admission policy/schema mismatch"):
        comparison_ownership(payload,schema)


def test_ordinary_automatic_repair_and_zero_call_replay(tmp_path):
    from nvidia_transcribe.adaptive_semantics import ordinary, corrective_allowance
    rows=fixture_rows(2)
    cp=tmp_path/"review.json"
    default=config()
    assert ordinary(default,rows)
    assert corrective_allowance(default,automatic=True,checkpoint=cp)==(cr.MAX_OWNERS,"automatic")
    assert corrective_allowance(default,automatic=False,checkpoint=cp)==(0,"inapplicable")
    assert corrective_allowance(default,automatic=True,checkpoint=None)==(0,"inapplicable")
    model=CorrectiveModel()
    out,report=run(rows,model,checkpoint_path=cp,adaptive_semantics=True)
    assert report["status"]=="completed" and model.generations==2
    assert report["corrective_realization"]["routing"]=="automatic"
    assert report["corrective_realization"]["owner_limit"]==cr.MAX_OWNERS
    assert report["corrective_realization"]["admitted_owners"]==2
    assert all(r["translated_text"]=="Faithful complete 0" for r in out)
    before=cp.read_bytes()
    contract={"utterances":out,"source_language":"zh","translation_review":report}
    replay_comparisons(contract,json.loads(before))
    other=CorrectiveModel()
    again,summary=run(rows,other,checkpoint_path=cp,adaptive_semantics=True)
    assert again==out and not other.calls and summary["api_calls"]==0 and cp.read_bytes()==before
    bad=deepcopy(contract)
    bad["translation_review"]["corrective_realization"]["routing"]="explicit_limit"
    with pytest.raises(ValueError,match="Retained corrective routing mismatch"):
        replay_comparisons(bad,json.loads(before))


def test_automatic_exact_noop_and_explicit_control_are_inexpensive(tmp_path):
    rows=fixture_rows(1)
    model=CorrectiveModel(lambda t,p:{"corrected_text":rows[0]["machine_translated_text"]})
    cp=tmp_path/"noop.json"
    out,report=run(rows,model,checkpoint_path=cp,adaptive_semantics=True)
    assert report["status"]=="completed" and len(model.calls)==1 and not model.generations,report["errors"]
    assert report["corrective_realization"]["receipts"]==[]
    assert report["corrective_realization"]["calls_this_invocation"]==0
    again=CorrectiveModel()
    same,summary=run(rows,again,checkpoint_path=cp,adaptive_semantics=True)
    assert same==out and not again.calls and summary["api_calls"]==0
    control=Model(lambda t,p:{"corrected_text":"Ordinary proposal."})
    off=config(semantic_processing=SemanticProcessingConfig(corrective_realization_limit=0))
    _,report=run(rows,control,cfg=off,checkpoint_path=tmp_path/"control.json",adaptive_semantics=True)
    assert report["status"]=="completed" and len(control.calls)==2
    assert "corrective_realization" not in report
    assert "candidate_admission_policy" not in control.calls[-1]
    assert SemanticProcessingConfig.from_mapping({"corrective_realization_limit":0}).as_dict()["corrective_realization_limit"]==0


def test_automatic_single_known_defect_is_enough_for_opportunity(tmp_path):
    class OneDefect(CorrectiveModel):
        def complete(self,*,messages,**kwargs):
            p=json.loads(messages[-1]["content"])
            if "target_utterances" in p:
                return super().complete(messages=messages,**kwargs)
            self.calls.append(p)
            value={"owned_meaning":{"original":{"status":"uncertain","basis":"Material relation unresolved"},
                       "proposal":{"status":"deficient","basis":"Actual introduced wrong consequence"}},
                   "findings":[{"dimension":"meaning","criterion":"Consequence","source_basis":"Actual source consequence",
                       "materiality":"consequential","original":"uncertain","proposal":"deficient"}],
                   "reason":"No adequate allocation yet; specific defect in proposal"}
            return reply({"decisions":{b["key"]:value for b in owned_blocks(p)}})
    model=OneDefect()
    out,report=run(fixture_rows(1),model,checkpoint_path=tmp_path/"review.json",adaptive_semantics=True)
    assert report["status"]=="completed" and model.generations==1
    assert out[0]["translated_text"]=="Faithful complete 0"
    assert out[0]["translation_review_corrective_realization"]["status"]=="repair_admitted"


def test_settled_invalid_earlier_does_not_cancel_independent_repair(tmp_path):
    rows=fixture_rows(1)
    uid=rows[0]["id"]
    def propose(t,p):
        if "supplementary_observations" in p:
            return {"corrected_text":"A malformed conditional"}
        return {"corrected_text":"Earlier candidate.","evidence_request":evidence_request(uid)}
    class EarlierInvalid(CorrectiveModel):
        def complete_without_recovery(self,**kwargs):
            p=json.loads(kwargs["messages"][-1]["content"])
            if p.get("assessment_pair",{}).get("proposal",{}).get("kind")=="earlier":
                self.calls.append(p)
                return reply({"decisions":{"d01":{"invalid":"settled invalid fixture"}}})
            return super().complete_without_recovery(**kwargs)
    model=EarlierInvalid(propose)
    out,report=run(rows,model,evidence_provider=Provider(),checkpoint_path=tmp_path/"review.json",
                   adaptive_semantics=True)
    assert report["status"]=="completed" and model.generations==1
    receipt=out[0]["translation_review_corrective_realization"]
    assert receipt["status"]=="repair_admitted" and set(receipt["attempt_refs"])=={"earlier","generation","repair"}


def test_minor_join_imperfection_does_not_erase_supported_relation():
    raw=positive()
    raw["findings"].append({"dimension":"readability","criterion":"Recoverable join punctuation",
        "source_basis":"The contiguous cues unambiguously complete the same clause",
        "materiality":"minor","original":"supported","proposal":"deficient"})
    assert cr.reduce_candidate_assessment(raw,None)["choice"]=="proposal"
    raw["findings"][-1]["materiality"]="consequential"
    assert cr.reduce_candidate_assessment(raw,None)["choice"]=="original"
    # Material lexical loss still vetoes even if joining punctuation is minor.
    raw["findings"][-1]["materiality"]="minor"
    raw["findings"].append({"dimension":"meaning","criterion":"Distinct lost referent",
        "source_basis":"The source specifies a material referent",
        "materiality":"consequential","original":"supported","proposal":"deficient"})
    assert cr.reduce_candidate_assessment(raw,None)["choice"]=="original"


def test_measured_adequate_incumbent_can_receive_bounded_readability_repair(tmp_path):
    from nvidia_transcribe.allocation_physics import PhysicalContrast
    from nvidia_transcribe.subtitles import SubtitleConfig, render_subtitles
    from nvidia_transcribe.physical_authority import validate_final_record

    primary="If you fail to keep your promise, you will not receive any reward whatsoever."
    short="Break your promise, lose your reward."
    rows=[row(0,"若失信则不得赏。",primary,start=1.,end=2.8)]
    uid=rows[0]["id"]
    contract={"source":{"path":"authored.wav","duration_s":2.8},"source_language":"zh","utterances":rows}
    render_cfg=SubtitleConfig(ass_layout="standard")
    context=PhysicalContrast(contract,rows,render_cfg,None)
    assert context.measure([uid],[primary+"!"])["protected_gain"] is False
    assert context.measure([uid],[short],corrective=True)["protected_gain"] is True
    context=PhysicalContrast(contract,rows,render_cfg,None)

    class Adequate(Model):
        def __init__(self):
            super().__init__(lambda t,p:{"corrected_text":primary+"!"},
                             lambda p,k:reply({"decisions":{b["key"]:positive(original="supported")
                                                          for b in owned_blocks(p)}}))
        def bind_native_attempt_journal(self,path):
            pass
        def complete_without_recovery(self,**wire):
            p=json.loads(wire["messages"][-1]["content"])
            self.calls.append(p)
            if "allocation_keys" in p:
                assert p["corrective_context"]["reading_burden"]
                return reply({"result":{"allocation":{"r01":short}}})
            assert owned_blocks(p)[0]["physical_contrast"]["protected_gain"]
            return reply({"decisions":{"d01":positive(original="supported")}})

    cp=tmp_path/"review.json"
    kw=dict(cfg=cfg(),checkpoint_path=cp,adaptive_semantics=True)
    model=Adequate()
    selected,report=run(rows,model,physical_context=context,**kw)
    assert report["status"]=="completed",report["errors"]
    assert selected[0]["translated_text"]==short
    assert context.corrective_attempted==1
    assert report["corrective_realization"]["receipts"][0]["status"]=="repair_admitted"
    assert validate_final_record(selected,report["physical_reconciliation"],context.identity)==1
    delivery=render_subtitles({**contract,"utterances":selected,"translation_review":report},
        output_dir=tmp_path/"delivery",episode_stem="actual",config=render_cfg,require_reconciled_delivery=True)
    assert delivery["physical_reconciliation_check"]["status"]=="verified"
    before=cp.read_bytes()
    replay_comparisons({**contract,"utterances":selected,"translation_review":report},json.loads(before))
    other=Adequate()
    same,summary=run(rows,other,physical_context=PhysicalContrast(contract,rows,render_cfg,None),**kw)
    assert same==selected and summary["api_calls"]==0 and not other.calls and cp.read_bytes()==before


@pytest.mark.parametrize("findings", [
    [{"dimension": "readability", "criterion": "Local flow", "source_basis": "Joined English",
      "materiality": "minor", "original": "deficient", "proposal": "supported"}],
    [],
])
def test_automatic_budget_limited_connected_owner_passes_pipeline_and_studio_validation(tmp_path, findings):
    from nvidia_transcribe import subtitle_pipeline as pipeline, studio_review
    from nvidia_transcribe.subtitles import SubtitleConfig

    rows = [
        row(0, "好了。", "Fine.", start=1.0, end=2.0),
        row(1, "若失信", "Original incomplete.", start=10.0, end=11.0),
        row(2, "则不得赏。", "Original reward.", start=11.1, end=12.5),
    ]
    for group in connected_units.nominate(rows):
        candidate = {**connected_units.request_record(group, []),
                     "joint_mt": "Original incomplete. Original reward.", "joint_input_tokens": 8}
        for r in group:
            r["translation_unit_candidate"] = deepcopy(candidate)
    assert connected_units.groups(rows) == [[0], [1, 2]]
    a, b, c = [r["id"] for r in rows]

    def propose(t, p):
        uid = t["utterance_id"]
        if "supplementary_observations" in p:
            assert uid == a
            return {"corrected_text": "Fine."}
        texts = {a: "Fine.", b: "If you break faith,", c: "you get no reward."}
        return {"corrected_text": texts[uid], "evidence_request": evidence_request(uid)}

    def compare(p, kw):
        assert p["candidate_admission_policy"] == cr.POLICY
        return reply({"decisions": {block["key"]: {
            "owned_meaning": {
                "original": {"status": "deficient", "basis": "Missing conditional relation"},
                "proposal": {"status": "supported", "basis": "Complete conditional relation"},
            },
            "findings": findings,
            "reason": "Whole-meaning improvement without extra aggregate finding.",
        } for block in owned_blocks(p)}})

    provider = Provider()
    cp = tmp_path / "review.json"
    out, report = run(rows, Model(propose, compare),
                      cfg=config(max_evidence_requests_per_batch=2),
                      evidence_provider=provider, checkpoint_path=cp, adaptive_semantics=True)
    assert report["status"] == "completed"
    assert [uid for uid, _ in provider.requests] == [a]
    assert report["budget_limited_groups"] == [{"policy": "compare_initial_under_budget_limit",
        "target_ids": [b, c], "exhausted_ids": [b, c]}]
    assert [r["translated_text"] for r in out[1:]] == ["If you break faith,", "you get no reward."]
    assert not any("translation_review_corrective_realization" in r for r in out[1:])
    pipeline.validate_deferred_review(out, report, {})
    contract = {
        "schema_version": "nemotron-recording-contract/v1",
        "source": {"path": "clip.wav", "duration_s": 15.0},
        "source_language": "zh",
        "target_language": "en",
        "utterances": out,
        "translation": {"backend": "none"},
        "translation_review": report,
    }
    replay_comparisons(contract, json.loads(cp.read_text()))
    job_dir = tmp_path / "job"
    (job_dir / "output").mkdir(parents=True)
    (job_dir / "output" / "translated.contract.json").write_text(json.dumps(contract), encoding="utf-8")
    _, snap = studio_review.selected_snapshot(job_dir)
    assert len(snap["utterances"]) == 3
    rendered = pipeline.generate_subtitles(
        output_dir=job_dir / "output",
        config=pipeline.SubtitlePipelineConfig(
            re_render_only=True,
            subtitles=SubtitleConfig(ass_layout="standard"),
        ),
    )
    assert rendered["subtitles"]["srt_displayed_cues"] > 0
    again, summary = run(rows, Model(lambda *a: pytest.fail("Unexpected call")),
                         cfg=config(max_evidence_requests_per_batch=2),
                         evidence_provider=Provider(), checkpoint_path=cp, adaptive_semantics=True)
    assert again == out and summary["api_calls"] == 0


@pytest.mark.parametrize("stale_version", ["v5", "v6", "v7"])
def test_v8_comparator_rubric_policy_rejects_stale_payload(tmp_path, stale_version):
    from nvidia_transcribe.review_execution import comparison_ownership

    assert cr.POLICY == "bounded-corrective-realization/v8"
    assert "title-case heading/label fragments" in cr.ADMISSION_GUIDANCE
    assert "broken correlative" in cr.ADMISSION_GUIDANCE
    cp = tmp_path / "review.json"
    _, report = run(fixture_rows(1), CorrectiveModel(), cfg=cfg(), checkpoint_path=cp)
    assert report["status"] == "completed"
    record = next(iter(json.loads(cp.read_text())["records"].values()))["record"]
    request = next(r for r in record["requests"].values() if r["stage"] == "comparison")
    payload = json.loads(request["messages"][-1]["content"])
    assert payload["candidate_admission_policy"] == "bounded-corrective-realization/v8"
    stale = deepcopy(payload)
    stale["candidate_admission_policy"] = "bounded-corrective-realization/" + stale_version
    with pytest.raises(ValueError, match="Candidate admission policy/schema mismatch"):
        comparison_ownership(stale, request["schema"])


@pytest.mark.parametrize("limit", [1, 2])
def test_resume_reserves_later_batch_corrective_admissions_and_preserves_ordinals(tmp_path, limit):
    rows = fixture_rows(2)
    u0, u1 = [r["id"] for r in rows]
    cp = tmp_path / "review.json"

    class DeferredFirstBatch(CorrectiveModel):
        def __init__(self, *, fail_first_comparison=False):
            super().__init__()
            self.fail_first_comparison = fail_first_comparison

        def complete(self, *, messages, **kwargs):
            p = json.loads(messages[-1]["content"])
            if "target_utterances" in p:
                return super().complete(messages=messages, **kwargs)
            self.calls.append(p)
            blocks = owned_blocks(p)
            if self.fail_first_comparison and any(b["constituents"][0]["utterance_id"] == u0 for b in blocks):
                return reply({"decisions": {b["key"]: {"invalid": "deferred comparison fixture"} for b in blocks}})
            return reply({"decisions": {b["key"]: assessment() for b in blocks}})

    first = DeferredFirstBatch(fail_first_comparison=True)
    out1, rep1 = run(rows, first, cfg=cfg(limit=limit, batch_size=1), checkpoint_path=cp)
    assert rep1["status"] == "completed_with_deferred_comparisons"
    assert rep1["deferred_comparison_ids"] == [u0]
    assert first.generations == 1
    assert out1[1]["translated_text"] == "Faithful complete 0"
    assert out1[1]["translation_review_corrective_realization"]["status"] == "repair_admitted"

    second = DeferredFirstBatch(fail_first_comparison=False)
    out2, rep2 = run(rows, second, cfg=cfg(limit=limit, batch_size=1), checkpoint_path=cp)
    assert rep2["status"] == "completed", rep2["errors"]
    assert out2[1]["translated_text"] == "Faithful complete 0"
    assert out2[1]["translation_review_corrective_realization"]["status"] == "repair_admitted"
    if limit == 1:
        assert second.generations == 0
        assert rep2["corrective_realization"]["admitted_owners"] == 1
        assert rep2["corrective_realization"]["calls_this_invocation"] == 0
        assert out2[0]["translation_review_corrective_realization"]["status"] == "budget_exhausted"
    else:
        assert second.generations == 1
        assert rep2["corrective_realization"]["admitted_owners"] == 2
        assert out2[0]["translated_text"] == "Faithful complete 0"
        assert out2[0]["translation_review_corrective_realization"]["status"] == "repair_admitted"

    doc = json.loads(cp.read_text())
    slots = {
        owner: slot
        for wrapped in doc["records"].values()
        for owner, slot in (wrapped["record"].get("corrective_realization") or {}).items()
    }
    assert slots[u1]["admitted"] is True and slots[u1]["ordinal"] == 0
    if limit == 1:
        assert slots[u0]["admitted"] is False and slots[u0]["ordinal"] is None
    else:
        assert slots[u0]["admitted"] is True and slots[u0]["ordinal"] == 1

    contract = {"utterances": out2, "source_language": "zh", "translation_review": rep2}
    replayed = replay_comparisons(contract, doc)
    assert replayed["decision_count"] == 2
    before = cp.read_bytes()
    third = DeferredFirstBatch(fail_first_comparison=False)
    out3, rep3 = run(rows, third, cfg=cfg(limit=limit, batch_size=1), checkpoint_path=cp)
    assert out3 == out2 and not third.calls and rep3["api_calls"] == 0 and cp.read_bytes() == before


def test_resume_reserves_later_batch_adequate_lane_budget(tmp_path, unmarked_selection_policy):
    rows = fixture_rows(2)
    u0, u1 = [r["id"] for r in rows]
    cp = tmp_path / "review.json"

    def propose(t, p):
        uid = t["utterance_id"]
        if "supplementary_observations" in p:
            return {"corrected_text": "Later candidate."}
        return {"corrected_text": "Earlier candidate.", "evidence_request": evidence_request(uid)}

    class FailFirstProvider(Provider):
        def __init__(self, *, fail_u0):
            super().__init__()
            self.fail_u0 = fail_u0

        def collect(self, uid, request):
            obs = super().collect(uid, request)
            if self.fail_u0 and uid == u0:
                obs["status"] = "acquisition_failed"
            return obs

    class AdequateLater(CorrectiveModel):
        def complete(self, *, messages, **kwargs):
            p = json.loads(messages[-1]["content"])
            if "target_utterances" in p:
                return super().complete(messages=messages, **kwargs)
            self.calls.append(p)
            return reply({"decisions": {b["key"]: positive() for b in owned_blocks(p)}})

    first = AdequateLater(propose)
    out1, rep1 = run(rows, first, cfg=cfg(limit=2, batch_size=1),
                     evidence_provider=FailFirstProvider(fail_u0=True), checkpoint_path=cp)
    assert rep1["status"] == "completed_with_deferred_evidence"
    assert rep1["corrective_realization"]["adequate_incumbents_examined"] == 1
    assert out1[1]["translation_review_corrective_realization"]["status"] == "earlier_admitted"

    second = AdequateLater(propose)
    out2, rep2 = run(rows, second, cfg=cfg(limit=2, batch_size=1),
                     evidence_provider=FailFirstProvider(fail_u0=False), checkpoint_path=cp)
    assert rep2["status"] == "completed", rep2["errors"]
    assert rep2["corrective_realization"]["adequate_incumbents_examined"] == 1
    assert rep2["corrective_realization"]["calls_this_invocation"] == 0
    assert out2[0]["translation_review_corrective_realization"]["status"] == "earlier_assessment_budget_exhausted"
    assert out2[1]["translation_review_corrective_realization"]["status"] == "earlier_admitted"
    replay_comparisons({"utterances": out2, "source_language": "zh", "translation_review": rep2},
                       json.loads(cp.read_text()))


@pytest.mark.parametrize("limit", [1, 2])
def test_resume_preserves_intrabatch_retained_corrective_ordinal(tmp_path, limit):
    rows = fixture_rows(2)
    u0, u1 = [r["id"] for r in rows]
    cp = tmp_path / "review.json"

    class PartialBatch(CorrectiveModel):
        def __init__(self, *, defer_u0=False):
            super().__init__()
            self.defer_u0 = defer_u0

        def complete(self, *, messages, **kwargs):
            p = json.loads(messages[-1]["content"])
            if "target_utterances" in p:
                return super().complete(messages=messages, **kwargs)
            self.calls.append(p)
            decisions = {}
            for block in owned_blocks(p):
                uid = block["constituents"][0]["utterance_id"]
                if self.defer_u0 and uid == u0:
                    decisions[block["key"]] = {"invalid": "partial deferred owner"}
                else:
                    decisions[block["key"]] = assessment()
            return reply({"decisions": decisions})

    first = PartialBatch(defer_u0=True)
    out1, rep1 = run(rows, first, cfg=cfg(limit=limit, batch_size=2), checkpoint_path=cp)
    assert rep1["status"] == "completed_with_deferred_comparisons"
    assert rep1["deferred_comparison_ids"] == [u0]
    assert first.generations == 1
    assert out1[1]["translated_text"] == "Faithful complete 0"

    second = PartialBatch(defer_u0=False)
    out2, rep2 = run(rows, second, cfg=cfg(limit=limit, batch_size=2), checkpoint_path=cp)
    assert rep2["status"] == "completed", rep2["errors"]
    assert out2[1]["translated_text"] == "Faithful complete 0"
    if limit == 1:
        assert second.generations == 0
        assert out2[0]["translation_review_corrective_realization"]["status"] == "budget_exhausted"
    else:
        assert second.generations == 1
        assert out2[0]["translated_text"] == "Faithful complete 0"
    replay_comparisons({"utterances": out2, "source_language": "zh", "translation_review": rep2},
                       json.loads(cp.read_text()))


def test_replay_rejects_duplicate_gap_or_unjustified_nonadmitted_corrective_ordinals(tmp_path):
    rows = fixture_rows(2)
    u0, u1 = [r["id"] for r in rows]
    cp = tmp_path / "review.json"
    out, rep = run(rows, CorrectiveModel(), cfg=cfg(limit=2, batch_size=1), checkpoint_path=cp)
    assert rep["status"] == "completed"
    base_doc = json.loads(cp.read_text())
    contract = {"utterances": out, "source_language": "zh", "translation_review": rep}

    # Duplicate ordinal across batches.
    dup = deepcopy(base_doc)
    for wrapped in dup["records"].values():
        rec = wrapped["record"]
        if u1 in (rec.get("corrective_realization") or {}):
            rec["corrective_realization"][u1]["ordinal"] = 0
            wrapped["sha256"] = digest(rec)
    with pytest.raises(ValueError, match="Duplicate retained corrective ordinal"):
        replay_comparisons(contract, dup)

    # Non-contiguous ordinal gap ({0, 2} with limit=3).
    cp3 = tmp_path / "review3.json"
    out3, rep3 = run(rows, CorrectiveModel(), cfg=cfg(limit=3, batch_size=1), checkpoint_path=cp3)
    gap = json.loads(cp3.read_text())
    for wrapped in gap["records"].values():
        rec = wrapped["record"]
        if u1 in (rec.get("corrective_realization") or {}):
            rec["corrective_realization"][u1]["ordinal"] = 2
            wrapped["sha256"] = digest(rec)
    with pytest.raises(ValueError, match="Invalid retained corrective ordinal"):
        replay_comparisons({"utterances": out3, "source_language": "zh", "translation_review": rep3}, gap)

    # Unjustified admitted=False when budget was not exhausted.
    unjustified = deepcopy(base_doc)
    for wrapped in unjustified["records"].values():
        rec = wrapped["record"]
        if u1 in (rec.get("corrective_realization") or {}):
            slot = rec["corrective_realization"][u1]
            slot["admitted"] = False
            slot["ordinal"] = None
            slot["attempts"] = {}
            wrapped["sha256"] = digest(rec)
    with pytest.raises(ValueError, match="Corrective owner admission mismatch"):
        replay_comparisons(contract, unjustified)


def test_resume_lookahead_propagates_effective_corrective_discourse_terms_for_adaptive_batches(tmp_path):
    rows = [
        row(0, "若失信则不得赏。", "Original incomplete.", speaker="S0"),
        row(1, "燕国使者来了。", "Original incomplete.", speaker="S1"),
        row(2, "燕国使者若失信则不得赏。", "Original incomplete.", speaker="S2"),
    ]
    u0, u1, u2 = [r["id"] for r in rows]
    cp = tmp_path / "review.json"
    yan_term = {
        "source": "燕国",
        "english": "Yan",
        "reference_ids": [u2],
        "interpretation": {
            "kind": "entity",
            "sense": "State of Yan",
            "referent": "The state of Yan",
            "confidence": "supported",
            "basis": "Consistent polity reference",
            "source_alternative": "",
            "mentions": [{"source": "燕国", "reference_id": u2, "relation": "context"}],
        },
    }

    def propose(t, p):
        uid = t["utterance_id"]
        if uid == u1:
            if "supplementary_observations" in p:
                return {"corrected_text": "A malformed conditional", "discourse_terms": []}
            return {
                "corrected_text": "Yan envoy arrived.",
                "discourse_terms": [yan_term],
                "evidence_request": evidence_request(uid),
            }
        return {"corrected_text": "A malformed conditional"}

    class AdaptiveResumeModel(CorrectiveModel):
        def __init__(self, *, fail_first_comparison=False):
            super().__init__(propose)
            self.fail_first_comparison = fail_first_comparison

        def complete(self, *, messages, **kwargs):
            p = json.loads(messages[-1]["content"])
            if "target_utterances" in p:
                return super().complete(messages=messages, **kwargs)
            self.calls.append(p)
            blocks = owned_blocks(p)
            if self.fail_first_comparison and any(b["constituents"][0]["utterance_id"] == u0 for b in blocks):
                return reply({"decisions": {b["key"]: {"invalid": "deferred comparison fixture"} for b in blocks}})
            return reply({"decisions": {b["key"]: assessment() for b in blocks}})

    first = AdaptiveResumeModel(fail_first_comparison=True)
    out1, rep1 = run(
        rows, first, cfg=cfg(limit=2, batch_size=1),
        evidence_provider=Provider(), checkpoint_path=cp, adaptive_semantics=True,
    )
    assert rep1["status"] == "completed_with_deferred_comparisons"
    assert rep1["deferred_comparison_ids"] == [u0]
    assert first.generations == 1
    assert out1[1]["translated_text"] == "Yan envoy arrived."
    assert out1[1]["translation_review_corrective_realization"]["status"] == "earlier_admitted"
    assert out1[2]["translated_text"] == "Faithful complete 0"
    assert out1[2]["translation_review_corrective_realization"]["status"] == "repair_admitted"
    assert any(plan.get("continuity") for plan in rep1["adaptive_semantics"]["batches"].values())

    second = AdaptiveResumeModel(fail_first_comparison=False)
    out2, rep2 = run(
        rows, second, cfg=cfg(limit=2, batch_size=1),
        evidence_provider=Provider(), checkpoint_path=cp, adaptive_semantics=True,
    )
    assert rep2["status"] == "completed", rep2["errors"]
    assert second.generations == 0
    assert rep2["corrective_realization"]["admitted_owners"] == 2
    assert rep2["corrective_realization"]["calls_this_invocation"] == 0
    assert out2[0]["translation_review_corrective_realization"]["status"] == "budget_exhausted"
    assert out2[1]["translated_text"] == "Yan envoy arrived."
    assert out2[2]["translated_text"] == "Faithful complete 0"

    doc = json.loads(cp.read_text())
    slots = {
        owner: slot
        for wrapped in doc["records"].values()
        for owner, slot in (wrapped["record"].get("corrective_realization") or {}).items()
    }
    assert slots[u0]["admitted"] is False and slots[u0]["ordinal"] is None
    assert slots[u1]["admitted"] is True and slots[u1]["ordinal"] == 0
    assert slots[u2]["admitted"] is True and slots[u2]["ordinal"] == 1

    contract = {"utterances": out2, "source_language": "zh", "translation_review": rep2}
    replayed = replay_comparisons(contract, doc)
    assert replayed["decision_count"] == 3
    before = cp.read_bytes()
    third = AdaptiveResumeModel(fail_first_comparison=False)
    out3, rep3 = run(
        rows, third, cfg=cfg(limit=2, batch_size=1),
        evidence_provider=Provider(), checkpoint_path=cp, adaptive_semantics=True,
    )
    assert out3 == out2 and not third.calls and rep3["api_calls"] == 0 and cp.read_bytes() == before


def test_base_adequate_incumbent_is_final_without_challenger_calls(tmp_path):
    """#120 B4: under the current selection policy a later assessment could only
    displace a base-adequate incumbent by contradicting that disposition, so the
    earlier/repair challenge is not dispatched at all."""
    rows=fixture_rows(1)
    uid=rows[0]["id"]
    def propose(t,p):
        if "supplementary_observations" in p:
            return {"corrected_text":"Later candidate."}
        return {"corrected_text":"Earlier candidate.","evidence_request":evidence_request(uid)}
    class Earlier(CorrectiveModel):
        def complete(self,*,messages,**kwargs):
            p=json.loads(messages[-1]["content"])
            if "target_utterances" in p:
                return super().complete(messages=messages,**kwargs)
            self.calls.append(p)
            return reply({"decisions":{b["key"]:positive() for b in owned_blocks(p)}})
    model=Earlier(propose)
    cp=tmp_path/"review.json"
    out,report=run(rows,model,cfg=cfg(),evidence_provider=Provider(),checkpoint_path=cp)
    assert report["status"]=="completed" and model.generations==0
    assert not any("assessment_pair" in p for p in model.calls)
    assert out[0]["translated_text"]=="Later candidate."
    assert "translation_review_corrective_realization" not in out[0]
    assert report["corrective_realization"]["adequate_incumbents_examined"]==0
    replay_comparisons({"utterances":out,"translation_review":report,"source_language":"zh"},json.loads(cp.read_text()))


def test_measured_repair_is_blocked_when_assessment_contradicts_adequate_incumbent(tmp_path):
    """Only the measured physical repair still challenges an adequate incumbent;
    its admission is withheld if the model's own assessment of the incumbent
    contradicts the base disposition."""
    from nvidia_transcribe.allocation_physics import PhysicalContrast
    from nvidia_transcribe.subtitles import SubtitleConfig

    primary="If you fail to keep your promise, you will not receive any reward whatsoever."
    short="Break your promise, lose your reward."
    rows=[row(0,"若失信则不得赏。",primary,start=1.,end=2.8)]
    contract={"source":{"path":"authored.wav","duration_s":2.8},"source_language":"zh","utterances":rows}
    context=PhysicalContrast(contract,rows,SubtitleConfig(ass_layout="standard"),None)

    class Contradicting(Model):
        def __init__(self):
            super().__init__(lambda t,p:{"corrected_text":primary+"!"},
                             lambda p,k:reply({"decisions":{b["key"]:positive(original="supported")
                                                          for b in owned_blocks(p)}}))
        def bind_native_attempt_journal(self,path):
            pass
        def complete_without_recovery(self,**wire):
            p=json.loads(wire["messages"][-1]["content"])
            self.calls.append(p)
            if "allocation_keys" in p:
                return reply({"result":{"allocation":{"r01":short}}})
            return reply({"decisions":{"d01":positive(original="deficient")}})

    cp=tmp_path/"review.json"
    selected,report=run(rows,Contradicting(),physical_context=context,cfg=cfg(),checkpoint_path=cp,
                        adaptive_semantics=True)
    assert report["status"]=="completed",report["errors"]
    assert selected[0]["translated_text"]!=short
    receipt=report["corrective_realization"]["receipts"][0]
    assert receipt["status"]!="repair_admitted"
    assert receipt["status"]=="incumbent_retained_adequate"
    assert cp.read_text().count('"blocked": "contradicts_base_incumbent_disposition"')+cp.read_text().count(
        '"blocked":"contradicts_base_incumbent_disposition"')>=1
    replay_comparisons({**contract,"utterances":selected,"translation_review":report},json.loads(cp.read_text()))


def test_a_request_that_was_never_sent_does_not_block_the_job(tmp_path):
    from nvidia_transcribe import corrective_realization
    from nvidia_transcribe.ninfer_messages_client import RequestNotSent
    from nvidia_transcribe.review_execution import ReviewProgress
    class Refused:
        def complete(self, **kwargs):
            raise RequestNotSent("refused")
    path = tmp_path / "review.json"
    progress = ReviewProgress(path, True)
    record = progress.admit({"config": {}}, {}, {})
    attempts = {}
    record["corrective_realization"] = {"u1": {"attempts": attempts}}
    with pytest.raises(RequestNotSent):
        corrective_realization._call(Refused(), progress, record, attempts, "generation",
                                     [{"role": "user", "content": "x"}], {}, [], set())
    corrective_realization.check_pending(ReviewProgress(path, True).records)

"""Regression coverage of actual canonical practical comparison and replay."""
from copy import deepcopy
import json

import pytest

from nvidia_transcribe import practical_context as pc
from nvidia_transcribe.recording_context import RecordingContext, digest
from nvidia_transcribe.review_projection import replay_comparisons
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig
from test_recording_review import Model, config, row, reply, owned_blocks, run


def controls(**kw):
    return SemanticProcessingConfig.from_mapping({
        "version":1,"staged_selection":True,"comparison_context":"practical",**kw})


def decision(choice, vetoes=()):
    return {"preferred":choice,"fallbacks":[],"vetoes":list(vetoes),"reason":"fixture decision"}


def data(n, long=False):
    return [row(i,("甲"*100 if long else "语句")+str(i)+"。",f"Original {i}.") for i in range(n)]


def route(payload):
    return payload["practical_context"]["route"]


def test_context_packing_is_raw_complete_or_additional_whole_rows():
    rows=data(12)
    for item in rows:
        item["machine_translated_text"]="long MT "*500
    ctx=RecordingContext(rows,"bilingual",2048)
    assert ctx.for_targets(6,7)["coverage"]=="bounded"
    plan=pc.plan(ctx,6,7,0,0)
    assert plan["initial"]["route"]=="source_complete"
    assert len(plan["initial_context"]["dialogue"])==12
    assert "long MT" not in json.dumps(plan["initial_context"])
    assert plan["expanded"] is None
    ctx=RecordingContext(data(20,True),"bilingual",2048)
    plan=pc.plan(ctx,10,11,1,1)
    assert plan["initial"]["route"]=="local_first"
    assert plan["expanded"]["coverage"]=="bounded"
    broader=plan["expanded_context"]
    assert not {r["id"] for r in ctx.rows[9:12]} & {r[0] for r in broader["dialogue"]}
    assert len(json.dumps(broader,ensure_ascii=False,separators=(",",":")).encode())<=2048
    assert plan["expanded"]["exposed_occurrences"]==3+len(broader["dialogue"])
    assert pc.plan(RecordingContext(data(2),"bilingual",1024),0,1,0,1)["initial"]["route"]=="local_complete"
    huge=[row(0,"甲"*1000,"a"),row(1,"乙"*1000,"b")]
    assert pc.plan(RecordingContext(huge,"bilingual",1024),0,1,0,0)["initial"]["route"]=="local_no_extra"


@pytest.mark.parametrize("invalid",[
    {"staged_selection":False},{"narrative_context":"global"},{"context_mode":"english"}])
def test_practical_dependencies_rejected(invalid):
    with pytest.raises(ValueError):
        controls(**invalid)


def test_actual_api_option_admission():
    from nvidia_transcribe.studio_api import Options
    opt=Options(source_language="zh",semantic_processing=controls().as_dict())
    assert opt.semantic_processing==controls().as_dict()
    with pytest.raises(ValueError):
        Options(source_language="zh",semantic_processing={"comparison_context":"practical"})


@pytest.mark.parametrize("length,long,choice,expected",[
    (1,False,"none",["local_complete"]),
    (12,False,"none",["source_complete"]),
    (20,True,"original",["local_first"]),
    (20,True,"proposal",["local_first"]),
    (20,True,"none",["local_first","source_expanded"]),
])
def test_canonical_exposure_selection_and_zero_call_continuation(tmp_path,length,long,choice,expected):
    rows=data(length,long)
    target=rows[length//2]["id"]
    cfg=config(semantic_processing=controls(context_max_bytes=2048,context_before=0,context_after=0))
    path=tmp_path/"review.json"
    def propose(t,p):
        return {"corrected_text":"Candidate."}
    def compare(p,kw):
        selection="proposal" if route(p)=="source_expanded" else choice
        return reply({"decisions":{b["key"]:decision(selection) for b in owned_blocks(p)}})
    model=Model(propose,compare)
    out,report=run(rows,model,cfg=cfg,checkpoint_path=path,target_utterance_ids={target})
    assert report["status"]=="completed",report["errors"]
    assert [route(p) for p in model.calls[1:]]==expected
    assert out[length//2]["translated_text"]==("Candidate." if choice=="proposal" or len(expected)==2 else rows[length//2]["translated_text"])
    assert all(a["source_text"]==b["source_text"] and a["machine_translated_text"]==b["machine_translated_text"] for a,b in zip(rows,out))
    original=path.read_bytes()
    replay=replay_comparisons({"utterances":out,"translation_review":report},json.loads(original))
    assert replay["decision_count"]==1 and replay["decisions"][0]["context_exposure"]["route"]==expected[-1]
    assert bool(replay["decisions"][0]["initial_comparison_request_sha256"])==(len(expected)==2)
    again,rep=run(rows,model,cfg=cfg,checkpoint_path=path,target_utterance_ids={target})
    assert again==out and rep["api_calls"]==0 and path.read_bytes()==original


def test_veto_remains_binding_and_invalid_expansion_is_not_retried(tmp_path):
    rows=data(20,True)
    target=rows[10]["id"]
    cfg=config(semantic_processing=controls(context_max_bytes=2048,context_before=0,context_after=0))
    for name,veto,expected in (("veto",True,2),("invalid",False,3)):
        def compare(p,kw):
            if route(p)=="source_expanded":
                return reply({"decisions":{}})
            vetoes=[{"candidate":"proposal","kind":"material_source_contradiction",
                     "basis":"Actual contradiction.","source_ids":[target]}] if veto else []
            return reply({"decisions":{b["key"]:decision("none",vetoes) for b in owned_blocks(p)}})
        path=tmp_path/(name+".json")
        model=Model(lambda t,p:{"corrected_text":"Candidate."},compare)
        out,report=run(rows,model,cfg=cfg,checkpoint_path=path,target_utterance_ids={target})
        assert report["status"]=="completed",report["errors"]
        assert len(model.calls)==expected
        assert out[10]["translated_text"]==rows[10]["translated_text"]
        assert out[10]["translation_review_status"]=="review_unresolved_preference_preserved_machine_translation"
        replay_comparisons({"utterances":out,"translation_review":report},json.loads(path.read_bytes()))
        again,rep=run(rows,model,cfg=cfg,checkpoint_path=path,target_utterance_ids={target})
        assert again==out and rep["api_calls"]==0 and len(model.calls)==expected


def test_interrupted_expansion_reservation_never_replays(tmp_path):
    rows=data(20,True);target=rows[10]["id"]
    cfg=config(semantic_processing=controls(context_max_bytes=2048,context_before=0,context_after=0))
    def compare(p,kw):
        if route(p)=="source_expanded":
            raise RuntimeError("simulated interrupted expansion")
        return reply({"decisions":{b["key"]:decision("none") for b in owned_blocks(p)}})
    model=Model(lambda t,p:{"corrected_text":"Candidate."},compare)
    path=tmp_path/"review.json"
    _,report=run(rows,model,cfg=cfg,checkpoint_path=path,target_utterance_ids={target})
    assert report["status"]=="completed_with_errors"
    record,=json.loads(path.read_bytes())["records"].values()
    assert record["record"]["practical_escalation"]["status"]=="reserved"
    _,report=run(rows,model,cfg=cfg,checkpoint_path=path,target_utterance_ids={target})
    assert report["status"]=="completed_with_errors" and report["api_calls"]==0
    assert len(model.calls)==3 and any("Unresolved practical expansion" in e for e in report["errors"])


def test_atomic_owner_expands_together_and_replay_rejects_changed_source(tmp_path):
    from test_connected_units import attach, row as joint_row
    rows=attach([joint_row(0,"他说",1,2,"He said."),
                 joint_row(1,"向西走",2.1,3,"Go west.")]+[
                    joint_row(i,"甲"*100+"。",10*i,10*i+1) for i in range(2,20)])
    targets={rows[0]["id"],rows[1]["id"]}
    cfg=config(semantic_processing=controls(context_max_bytes=2048,context_before=0,context_after=0))
    def compare(p,kw):
        block,=owned_blocks(p)
        assert block["atomic"] and {x["utterance_id"] for x in block["constituents"]}==targets
        return reply({"decisions":{block["key"]:decision("proposal" if route(p)=="source_expanded" else "none")}})
    model=Model(lambda t,p:{"corrected_text":"He said to" if t["utterance_id"]==rows[0]["id"] else "go west."},compare)
    path=tmp_path/"review.json"
    out,report=run(rows,model,cfg=cfg,checkpoint_path=path,target_utterance_ids=targets)
    assert report["status"]=="completed",report["errors"]
    assert out[0]["translation_unit"]==out[1]["translation_unit"]
    checkpoint=json.loads(path.read_bytes())
    contract={"utterances":out,"translation_review":report}
    result=replay_comparisons(contract,checkpoint)
    assert result["decision_count"]==1 and result["decisions"][0]["atomic"]
    changed=deepcopy(contract);changed["utterances"][2]["source_text"]="different raw source"
    with pytest.raises(ValueError,match="Practical source exposure"):
        replay_comparisons(changed,checkpoint)


def test_default_contract_unchanged():
    assert SemanticProcessingConfig().as_dict()==SemanticProcessingConfig.from_mapping({
        "comparison_context":"recording","staged_selection":False}).as_dict()

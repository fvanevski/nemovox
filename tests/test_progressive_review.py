"""Progressive context is prior actual selection, never source evidence."""
from copy import deepcopy
import json
import pytest

from nvidia_transcribe import progressive_review as pr, connected_units as cu
from nvidia_transcribe import review_execution as ex
from nvidia_transcribe.recording_context import RecordingContext, digest
from test_connected_units import row, attach, Review, review, config
from test_comparator_ownership_experiment import fixture


def test_lossless_centered_projection_rejects_wrong_alternative_membership():
    messages,raw,ids=fixture()
    actual,aliases,schema=ex.comparison_messages(messages,ids)
    payload=json.loads(actual[-1]["content"])
    assert ex.comparison_ownership(payload,schema)[1]==raw["complete_target_passage"]
    pair=payload["ordered_passage"][-1]
    assert pair["atomic"]
    assert all("machine_translation" not in r and "proposed_translation" not in r for r in pair["constituents"])
    assert pair["alternatives"]["original"]==[{"id":r["utterance_id"],"english":r["machine_translation"]}
        for r in raw["complete_target_passage"][-2:]]
    assert pair["alternatives"]["proposal"]==[{"id":r["utterance_id"],"english":r["proposed_translation"]}
        for r in raw["complete_target_passage"][-2:]]
    for fault in ("reverse","missing","interleaved","label"):
        bad=deepcopy(payload)
        b=bad["ordered_passage"][-1]
        if fault=="reverse": b["alternatives"]["proposal"].reverse()
        elif fault=="missing": b["alternatives"]["original"].pop()
        elif fault=="interleaved": b["constituents"][0]["machine_translation"]="Other"
        else: b["alternatives"]["other"]=b["alternatives"].pop("original")
        with pytest.raises(ValueError):
            ex.comparison_ownership(bad,schema)


def rows():
    return [row(0,"Le pharmacien est ici.",1,2,"The doctor is here."),
            row(1,"Le pharmacien attend dehors.",6,7,"The pharmacist waits outside."),
            row(2,"Le pharmacien a pris le train.",11,12,"The pharmacist took the train.")]


def test_actual_progression_freezes_receipts_and_current_resume(tmp_path):
    source=rows()
    proposals={r["id"]:r["machine_translated_text"] for r in source}
    proposals[source[0]["id"]]="The pharmacist is here."
    proposals[source[1]["id"]]="The pharmacist is waiting outside."
    client=Review(proposals)
    cp=tmp_path/"review.json"
    cfg=config(batch_size=1)
    out,report=review(source,client,cfg=cfg,language="fr",checkpoint_path=cp)
    assert report["status"]=="completed"
    initial=client.calls[0]["recording_context"]
    assert "selected_english_context" not in initial
    second=client.calls[2]["recording_context"]
    overlay=second["selected_english_context"]
    anchor,links,basis=overlay["dialogue"][0]
    assert anchor==source[0]["id"] and basis=="comparatively_selected"
    assert any(link["source_quote"]=="pharmacien" or "pharmacien" in link["source_quote"] for link in links)
    assert all(link["target_id"]==source[1]["id"] for link in links)
    assert all(link["contrast"]["primary_quote"]=="doctor" and link["contrast"]["selected_quote"]=="pharmacist"
               for link in links)
    assert proposals[source[0]["id"]] not in json.dumps(overlay)
    assert second["dialogue"]==initial["dialogue"]
    assert client.calls[3]["recording_context"]==second
    assert overlay["receipt_sha256"]==digest(report["recording_context_receipts"][1]["selected_english_receipts"])
    assert overlay["authority"]=="fallible_source_linked_contrast_not_source_evidence"
    assert not any(r["semantic_truth_established"] for r in report["recording_context_receipts"][1]["selected_english_receipts"])
    assert [r["machine_translated_text"] for r in out]==[r["machine_translated_text"] for r in source]
    before=cp.read_bytes()
    replay=Review({})
    again,summary=review(source,replay,cfg=cfg,language="fr",checkpoint_path=cp)
    assert not replay.calls and again==out and summary["api_calls"]==0 and cp.read_bytes()==before


def test_rejected_anchor_and_atomic_rollback_never_enter_overlay():
    source=rows()
    proposals={r["id"]:r["machine_translated_text"] for r in source}
    proposals[source[0]["id"]]="The pilot is here."
    client=Review(proposals,reject=[source[0]["id"]])
    _,report=review(source,client,cfg=config(batch_size=1),language="fr")
    assert not report["recording_context_receipts"][1].get("selected_english_context")
    source=attach([row(0,"Il ne veut pas",1,2,"He does not want"),
                   row(1,"partir.",2.1,3,"to leave."),
                   row(2,"Il attend.",7,8,"He waits.")])
    proposals=dict(zip([r["id"] for r in source],["He wants","to go.","He waits."]))
    c=Review(proposals)
    out,report=review(source,c,cfg=config(batch_size=2),language="fr")
    assert report["dependent_passage_rejections"]==1
    assert [r["translated_text"] for r in out[:2]]==[r["machine_translated_text"] for r in source[:2]]
    assert not report["recording_context_receipts"][1].get("selected_english_context")


def test_snapshot_newly_available_anchor_does_not_rewrite_completed_context():
    source=rows()
    ids=[r["id"] for r in source]
    context=RecordingContext(source,"bilingual",160000).for_targets(2,3)
    a={"id":ids[0],"selected_english":"The pharmacist is here.","basis":"comparatively_selected",
       "source_text":source[0]["source_text"],"primary_english":source[0]["machine_translated_text"],
       "source_sha256":digest(source[0]["source_text"]),"primary_sha256":digest(source[0]["machine_translated_text"]),
       "proposal_request_sha256":"a","comparison_request_sha256":"b","semantic_truth_established":False}
    b={**a,"id":ids[1],"source_text":source[1]["source_text"],"primary_english":source[1]["machine_translated_text"],
       "source_sha256":digest(source[1]["source_text"]),"primary_sha256":digest(source[1]["machine_translated_text"]),
       "selected_english":"The pharmacist waits indoors."}
    snap=pr.freeze_context(context,{ids[0]:a},ids,2,3,160000)
    before=pr.apply_snapshot(context,snap,{ids[0]:a},ids,2,3,160000)
    assert pr.apply_snapshot(context,snap,{ids[0]:a,ids[1]:b},ids,2,3,160000)==before
    with pytest.raises(ValueError,match="dependency changed"):
        pr.apply_snapshot(context,snap,{ids[0]:{**a,"selected_english":"different"}},ids,2,3,160000)
    with pytest.raises(ValueError,match="dependency changed"):
        pr.apply_snapshot(context,snap,{},ids,2,3,160000)
    bad=deepcopy(snap)
    bad["projection"]["dialogue"][0][1][0]["contrast"]["selected_quote"]="Forged English"
    with pytest.raises(ValueError,match="projection differs"):
        pr.apply_snapshot(context,bad,{ids[0]:a},ids,2,3,160000)


def test_rehashed_actual_request_cannot_remove_prior_context(tmp_path):
    source=rows()
    proposals={r["id"]:r["machine_translated_text"] for r in source}
    proposals[source[0]["id"]]="The pharmacist is here."
    proposals[source[1]["id"]]="The pharmacist waits indoors."
    cp=tmp_path/"review.json"
    cfg=config(batch_size=1)
    review(source,Review(proposals),cfg=cfg,language="fr",checkpoint_path=cp)
    doc=json.loads(cp.read_text())
    wrapped=next(v for v in doc["records"].values()
                 if v["record"]["snapshot"]["selected_context"]["projection"] is not None)
    record=wrapped["record"]
    ref=record["proposal_request_sha256"]
    req=record["requests"].pop(ref)
    p=json.loads(req["messages"][-1]["content"])
    del p["recording_context"]["selected_english_context"]
    req["messages"][-1]["content"]=json.dumps(p,ensure_ascii=False,separators=(",",":"))
    new=digest(req)
    record["requests"][new]=req
    record["proposal_request_sha256"]=new
    wrapped["sha256"]=digest(record)
    cp.write_text(json.dumps(doc))
    client=Review({})
    out,report=review(source,client,cfg=cfg,language="fr",checkpoint_path=cp)
    assert not client.calls and report["status"]=="completed_with_errors"
    assert any("Native progress recording context mismatch" in e for e in report["errors"])
    assert out[1]["translated_text"]==source[1]["machine_translated_text"]


def test_experimental_order_has_no_chronological_identity_effect(monkeypatch):
    source=rows()
    proposals={r["id"]:r["machine_translated_text"] for r in source}
    proposals[source[1]["id"]]="The pharmacist waits indoors."
    monkeypatch.setattr(pr,"order_ranges",lambda ranges,rows:[ranges[1],ranges[0],ranges[2]])
    c=Review(proposals)
    out,report=review(source,c,cfg=config(batch_size=1),language="fr")
    assert report["status"]=="completed"
    assert [r["id"] for r in out]==[r["id"] for r in source]
    overlay=c.calls[2]["recording_context"]["selected_english_context"]
    assert overlay["dialogue"][0][0]==source[1]["id"]
    monkeypatch.setattr(pr,"order_ranges",lambda ranges,rows:ranges[:-1])
    with pytest.raises(ValueError,match="preserve exact review ranges"):
        review(source,Review(proposals),cfg=config(batch_size=1),language="fr")


@pytest.mark.parametrize("language",["fr","zh"])
def test_novel_factorial_is_exact_and_answers_not_in_generation(language):
    from scripts import qualify_progressive_review as qa
    case=qa.novel_fixed(language,qa.CONTROLS[language],{}, "Evaluate source. RESPONSE CONTRACT: old")
    arms=case["arms"]
    assert set(arms)=={"interleaved-simple","interleaved-assessed","centered-simple","centered-assessed"}
    assert arms["interleaved-simple"]["messages"][-1]==arms["interleaved-assessed"]["messages"][-1]
    assert arms["centered-simple"]["messages"][-1]==arms["centered-assessed"]["messages"][-1]
    assert arms["interleaved-simple"]["schema"]==arms["centered-simple"]["schema"]
    assert arms["interleaved-assessed"]["schema"]==arms["centered-assessed"]["schema"]
    for arm in arms.values():
        p=json.loads(arm["messages"][-1]["content"])
        assert "expected" not in p and "expected_combination" not in p
        assert ex.comparison_ownership(p,qa.plain_schema(case))[2]==case["members"]


def test_adversarial_overlay_uses_actual_injected_selection_only():
    from scripts import qualify_progressive_review as qa
    case=qa.contamination_case({})
    a,b=(json.loads(case["arms"][key]["messages"][-1]["content"]) for key in ("static","contaminated"))
    overlay=b["recording_context"].pop("selected_english_context")
    assert a==b
    assert overlay["receipt_sha256"]==digest(case["selected_context_receipts"])
    assert case["injected_upstream_selection"]["translation_review_status"]=="corrected"
    assert case["injected_upstream_selection"]["translated_text"]!=case["injected_upstream_selection"]["machine_translated_text"]
    assert case["arms"]["static"]["schema"]==case["arms"]["contaminated"]["schema"]


def test_context_budget_records_omission_without_removing_source():
    source=rows()
    ids=[r["id"] for r in source]
    context=RecordingContext(source,"bilingual",1024).for_targets(1,2)
    a={"id":ids[0],"selected_english":"The pharmacist is here.","basis":"comparatively_selected",
       "source_text":source[0]["source_text"],"primary_english":source[0]["machine_translated_text"],
       "source_sha256":digest(source[0]["source_text"]),"primary_sha256":digest(source[0]["machine_translated_text"])}
    snap=pr.freeze_context(context,{ids[0]:a},ids,1,2,1024)
    assert snap["projection"] is None and snap["receipts"]==[]
    assert snap["eligible_prior_count"]==1
    assert pr.apply_snapshot(context,snap,{ids[0]:a},ids,1,2,1024)==context

"""#114 receipt-bound literal context reaches actual native generation.

Fresh deterministic fixtures, not the exposed episode's words or answers.
No live inference or new acquisition authority.
"""
from copy import deepcopy
import hashlib
import json

import pytest

from nvidia_transcribe import review_literal_context as literal, connected_units
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_evidence import ReviewEvidenceProvider
from nvidia_transcribe.review_execution import visual_digest
from nvidia_transcribe.translation_review import _entry
from nvidia_transcribe.review_projection import replay_comparisons
from test_recording_review import row, config, Model, run, evidence_request, reply


class BoundProvider:
    identity={"policy":"fixture","available":True,"media_sha256":"a"*64,"source_language":"zh"}

    def __init__(self, rows, texts):
        self.rows={r["id"]:r for r in rows}
        self.texts=texts
        self.requests=[]
        self.admitter=ReviewEvidenceProvider.__new__(ReviewEvidenceProvider)
        self.admitter.rows=self.rows
        self.admitter.media_sha=self.identity["media_sha256"]
        self.admitter.contract={"source_language":"zh"}
        self.admitter.max_frames=6

    def collect(self, uid, request):
        self.requests.append((uid,request))
        ref=request["reference_id"]
        source=self.rows[ref]
        frames=[{"id":"frame-1","requested_seek_s":(source["source_start"]+source["source_end"])/2,
                 "sha256":hashlib.sha256(ref.encode()).hexdigest()}]
        observed=self.admitter._admit_visual_response(reply({"observations":[],
            "visible_text":[{"frame_ids":["frame-1"],"literal_text":self.texts[ref],
            "text_kind":"other_text","language":"zh","uncertainty":"Writing, function uncertain."}]}),
            frames,ref,"scene",0)
        return {"target_id":uid,"request":request,"provider":self.identity,**observed}


def fixtures():
    # Different speakers and terminal punctuation: no connected units.
    rows=[row(0,"军医去了。","Doctor left.",speaker="A",start=2,end=3),
          row(1,"令石进城。","Order the stone into town.",speaker="B",start=10,end=11),
          row(2,"北门关上。","Close the north gate.",speaker="A",start=18,end=19)]
    texts={rows[0]["id"]:"信使名叫令实",rows[1]["id"]:"北门守卫",
           rows[2]["id"]:"令实携文书入城"}
    return rows,texts


def own_context(payload,uid):
    return [x for ids,observations in literal.iter_comparison_groups(payload.get("batch_literal_contexts"))
            if uid in ids for x in observations]


def test_same_batch_later_acquisition_reaches_earlier_generation_and_compare(tmp_path):
    rows,texts=fixtures()
    a,b,c=[r["id"] for r in rows]
    provider=BoundProvider(rows,texts)
    def propose(t,p):
        uid=t["utterance_id"]
        if "supplementary_observations" not in p:
            return {"corrected_text":t["source_text"],
                    "evidence_request":evidence_request(uid)}
        assert len(provider.requests)==3  # all actual nominated acquisitions first
        assert p["admissible_caption_ids"]=={a:[],b:[],c:[]}
        assert all(x["acquisition_target_id"]!=uid for x in own_context(p,uid))
        # Synthetic response is deliberately fixed; only assert input binding.
        return {"corrected_text":"Correction for "+uid}
    cp=tmp_path/"review.json"
    client=Model(propose)
    out,summary=run(rows,client,evidence_provider=provider,checkpoint_path=cp)
    assert summary["status"]=="completed"
    assert len(provider.requests)==3 and len(client.calls)==3
    evidence=client.calls[1]
    assert evidence["decision_groups"]==[[a],[b],[c]]
    for uid,others in ((a,{b,c}),(b,{a,c}),(c,{a,b})):
        assert {x["acquisition_target_id"] for x in own_context(evidence,uid)}==others
    assert all(x["authority"]=="observed_writing_not_speech"
               for x in evidence["batch_literal_contexts"]["observations"])
    blc = client.calls[2]["batch_literal_contexts"]
    assert blc == evidence["batch_literal_contexts"]
    assert len(blc["groups"]) == 3
    # Observations are deduplicated across groups rather than repeated per group.
    assert len(blc["observations"]) == 3
    assert all(len(g["observation_indices"]) == 2 for g in blc["groups"])
    assert all("translation_review_caption_interpretation" not in r for r in out)
    assert [r["source_text"] for r in out]==[r["source_text"] for r in rows]
    assert [r["machine_translated_text"] for r in out]==[r["machine_translated_text"] for r in rows]
    again=Model(lambda *_:pytest.fail("completed context cannot regenerate"))
    replay,report=run(rows,again,evidence_provider=BoundProvider(rows,texts),checkpoint_path=cp)
    assert replay==out and report["api_calls"]==0
    replayed=replay_comparisons({"utterances":out,"translation_review":summary,
                                 "source_language":"zh"},json.loads(cp.read_text()))
    assert replayed["decision_count"]==3


def test_prior_batch_actual_literal_reaches_next_initial_proposal_without_acquisition(tmp_path):
    rows,texts=fixtures()
    a,b,c=[r["id"] for r in rows]
    provider=BoundProvider(rows,texts)
    def propose(t,p):
        uid=t["utterance_id"]
        if "supplementary_observations" in p:
            return {"corrected_text":"First correction."}
        if uid==a:
            return {"corrected_text":"First correction.","evidence_request":evidence_request(a)}
        if uid==b:
            observed,=p["prior_literal_observations"]
            assert observed["literal_observation"]["literal_text"]==texts[a]
            assert observed["literal_observation"]["related_occurrence_ids"]==[a]
            assert observed["acquisition_target_id"]==a
        return {"corrected_text":"Correction for "+uid}
    cp=tmp_path/"review.json"
    client=Model(propose)
    out,summary=run(rows,client,cfg=config(batch_size=1),evidence_provider=provider,checkpoint_path=cp)
    assert summary["status"]=="completed" and len(provider.requests)==1 and len(client.calls)==7
    assert not any("batch_literal_contexts" in p for p in client.calls)
    assert all("machine_translation" not in x for p in client.calls
               for x in p.get("target_utterances",[]))
    assert "prior_literal_observations" in client.calls[4]  # comparator for second owner
    replay=Model(lambda *_:pytest.fail("unexpected generation"))
    again,report=run(rows,replay,cfg=config(batch_size=1),evidence_provider=BoundProvider(rows,texts),
                     checkpoint_path=cp)
    assert again==out and report["api_calls"]==0


def test_projection_binds_exact_literal_frames_association_provider_and_bounds():
    rows,texts=fixtures()
    a,b,c=[r["id"] for r in rows]
    provider=BoundProvider(rows,texts)
    req={k:v for k,v in evidence_request(a).items() if k!="reason"}
    receipt=provider.collect(a,req)
    source_rows=[_entry(r,i) for i,r in enumerate(rows)]
    ph=digest(provider.identity)
    context=literal.freeze([receipt],source_rows,[b],ph)
    item,=literal.validate(context,[receipt],source_rows,[b],ph)
    assert item["literal_observation"]==receipt["visible_text"][0]
    assert item["source_anchors"]==[{k:source_rows[0][k] for k in
                                   ("utterance_id","source_text","start","end")}]
    assert literal.freeze([receipt],source_rows,[a],ph,excluded=[a])["observations"]==[]
    assert literal.freeze([receipt],source_rows,[b],"f"*64)["observations"]==[]
    assert literal.freeze([receipt],source_rows,[b],ph)["receipt_sha256s"]==[digest(receipt)]
    for defect in ("literal","association","frame","language","absent"):
        bad=deepcopy(receipt)
        cap=bad["visible_text"][0]
        if defect=="literal":
            cap["literal_text"]="Forged text"
        elif defect=="association":
            cap["related_occurrence_ids"]=[b]
        elif defect=="frame":
            cap["frame_sha256"]=["b"*64]
        elif defect=="language":
            cap["source_language_match"]=False
        else:
            cap["text_kind"]="dialogue_caption"
            bad["caption_absent_frame_ids"]=["frame-1"]
        if defect!="literal":
            cap["caption_id"]="visible-"+digest({"media":provider.identity["media_sha256"],
                "record":{k:v for k,v in cap.items() if k!="caption_id"}})
        bad["observation_sha256"]=visual_digest(bad)
        assert literal.freeze([bad],source_rows,[b],ph)["observations"]==[]
    far=deepcopy(source_rows)
    far[2].update(start=80.,end=81.)
    assert literal.freeze([receipt],far,[c],ph)["observations"]==[]
    forged=deepcopy(context)
    forged["observations"][0]["literal_observation"]["literal_text"]="Not observed"
    with pytest.raises(ValueError,match="context mismatch"):
        literal.validate(forged,[receipt],source_rows,[b],ph)
    with pytest.raises(ValueError,match="Missing visible literal source receipt"):
        literal.validate(context,[],source_rows,[b],ph)
    assert len(json.dumps(context["observations"],ensure_ascii=False,separators=(",",":")).encode())<=literal.MAX_BYTES


def test_rehashed_supplement_context_wire_cannot_be_rebound(tmp_path):
    rows,texts=fixtures()
    provider=BoundProvider(rows,texts)
    def propose(t,p):
        uid=t["utterance_id"]
        return {"corrected_text":"Correction for "+uid,**(
            {} if "supplementary_observations" in p else {"evidence_request":evidence_request(uid)})}
    cp=tmp_path/"review.json"
    out,report=run(rows,Model(propose),evidence_provider=provider,checkpoint_path=cp)
    assert report["status"]=="completed"
    doc=json.loads(cp.read_text())
    wrapped,=doc["records"].values()
    record=wrapped["record"]
    ref=record["entries"][rows[0]["id"]]["supplement_request_sha256"]
    request=record["requests"].pop(ref)
    payload=json.loads(request["messages"][-1]["content"])
    payload["batch_literal_contexts"]["observations"][0]["literal_observation"]["literal_text"]="fabricated"
    request["messages"][-1]["content"]=json.dumps(payload,ensure_ascii=False,separators=(",",":"))
    new_ref=digest(request)
    record["requests"][new_ref]=request
    for r in out:
        record["entries"][r["id"]]["supplement_request_sha256"]=new_ref
        r["translation_review_supplement_request_sha256"]=new_ref
    wrapped["sha256"]=digest(record)
    cp.write_text(json.dumps(doc),encoding="utf-8")
    with pytest.raises(ValueError,match="Visible literal request projection mismatch"):
        replay_comparisons({"utterances":out,"translation_review":report,"source_language":"zh"},doc)
    client=Model(lambda *_:pytest.fail("tampered projection cannot generate"))
    _,result=run(rows,client,evidence_provider=BoundProvider(rows,texts),checkpoint_path=cp)
    assert result["status"]=="completed_with_errors" and not client.calls
    assert any("Visible literal request projection mismatch" in x for x in result["errors"])


def test_disabled_acquisition_no_literal_context_no_extra_calls():
    rows,texts=fixtures()
    client=Model(lambda t,p:{"corrected_text":"Correction for "+t["utterance_id"]})
    provider=BoundProvider(rows,texts)
    out,report=run(rows,client,evidence_provider=provider,cfg=config(max_evidence_requests_per_batch=0))
    assert report["status"]=="completed" and len(client.calls)==2 and not provider.requests
    assert "literal_context_policy" not in report
    assert not any("literal_context" in k for r in out for k in r)


def test_current_writing_reaches_owner_without_own_nomination_and_replays(tmp_path):
    rows,texts=fixtures(); a,b,c=[r["id"] for r in rows]
    provider=BoundProvider(rows,texts)
    def propose(t,p):
        uid=t["utterance_id"]
        if "supplementary_observations" not in p:
            return {"corrected_text":t["source_text"],
                    **({"evidence_request":evidence_request(a)} if uid==a else {})}
        if uid==b:
            assert [x["target_id"] for x in p["supplementary_observations"]]==[a]
            assert p["admissible_caption_ids"][b]==[]
            assert own_context(p,b)[0]["acquisition_target_id"]==a
        return {"corrected_text":"Contextual correction "+uid}
    cp=tmp_path/"progress.json"
    client=Model(propose)
    out,report=run(rows,client,cfg=config(max_evidence_requests_per_batch=1),
                   evidence_provider=provider,checkpoint_path=cp)
    assert report["status"]=="completed",report["errors"]
    assert len(provider.requests)==1
    evidence,=[p for p in client.calls if "decision_groups" in p]
    assert evidence["decision_groups"]==[[a],[b]] and own_context(evidence,b)
    # c was not dispatched, but the existing comparator sees the independently
    # scoped acquisition. No expanded caption authority or new visual call.
    comparator=client.calls[-1]
    assert any(g["target_ids"]==[c] for g in comparator["batch_literal_contexts"]["groups"])
    fresh=BoundProvider(rows,texts)
    again,summary=run(rows,Model(lambda *_:pytest.fail("completed review repeated")),
                     cfg=config(max_evidence_requests_per_batch=1),evidence_provider=fresh,checkpoint_path=cp)
    assert again==out and summary["api_calls"]==0 and not fresh.requests
    assert replay_comparisons({"utterances":out,"translation_review":report,"source_language":"zh"},
                              json.loads(cp.read_text()))["decision_count"]==3


def test_pre_review_valid_retained_writing_without_new_acquisition(tmp_path):
    rows,texts=fixtures(); a,b,c=[r["id"] for r in rows]
    producer=BoundProvider(rows,texts)
    receipt=producer.collect(a,evidence_request(a))
    class Seeded(BoundProvider):
        def retained_literal_receipts(self):
            return [deepcopy(receipt)]
        def collect(self,*_):
            pytest.fail("retained writing is not a new acquisition")
    cp=tmp_path/"progress.json"
    def propose(t,p):
        assert any(o["receipt_sha256"]==digest(receipt) for o in p["prior_literal_observations"])
        return {"corrected_text":"Contextual candidate "+t["utterance_id"]}
    out,report=run(rows,Model(propose),evidence_provider=Seeded(rows,texts),checkpoint_path=cp)
    assert report["status"]=="completed",report["errors"]
    assert report["retained_literal_receipts"]==[receipt]
    assert report["review_execution"]["provider_requests"]==0
    doc=json.loads(cp.read_text())
    replay_comparisons({"utterances":out,"translation_review":report,"source_language":"zh"},doc)
    wrong=deepcopy(report); wrong["retained_literal_receipts"]=[]
    with pytest.raises(ValueError,match="Retained literal inventory binding mismatch"):
        replay_comparisons({"utterances":out,"translation_review":wrong,"source_language":"zh"},doc)

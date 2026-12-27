"""Regressions for the comprehensive native dialogue review workflow."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from types import SimpleNamespace

import pytest

from review_fakes import assessment, owned_assessment

from nvidia_transcribe.recording_context import RecordingContext, supported_terms, digest
from nvidia_transcribe.review_evidence import ReviewEvidenceProvider
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe import connected_units
from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances


def row(i, source, english, speaker="S01", start=None, end=None):
    start = 10*i if start is None else start
    end = start+1 if end is None else end
    return {"id":f"event-{i:05d}", "source_text":source, "speaker_id":speaker,
            "source_start":start, "source_end":end, "translated_text":english,
            "machine_translated_text":english, "timestamp_provenance":
            {"backend":"moss_events","native_event_index":i,"timing_status":"observed_segment"}}


def config(**kwargs):
    return TranslationReviewConfig(**{"profile":"balanced", "wire_protocol":"ninfer_messages",
        "thinking_budget":2048, "reasoning_effort":"xhigh", "max_tokens":4096, **kwargs})


def reply(body):
    return {"choices":[{"finish_reason":"stop","message":{"content":json.dumps(body)}}]}


def exhausted():
    return {"choices":[{"finish_reason":"length","message":{"content":" "*2048}}],
            "_client_request_diagnostics":{"native_stop_reason":"max_tokens"}}


def owned_blocks(payload):
    return [c for c in payload["ordered_passage"] if "key" in c]


def ids(payload):
    return [r["utterance_id"] for c in owned_blocks(payload) for r in c["constituents"]]


def decisions(payload,choice="proposal"):
    return reply({"decisions":{c["key"]:owned_assessment(payload,choice,"specific source meaning")
                               for c in owned_blocks(payload)}})


class Model:
    def __init__(self, propose, compare=None):
        self.propose = propose
        self.compare = compare
        self.calls = []
    def complete(self, *, messages, **kwargs):
        p = json.loads(messages[-1]["content"])
        self.calls.append(p)
        if "target_utterances" in p:
            supplemented="supplementary_observations" in p
            reviews=kwargs["response_format"]["schema"]["properties"]["reviews"]
            schema=next(iter(reviews["properties"].values())) if supplemented else reviews["items"]
            assert "discourse_terms" in schema["required"]
            assert "interpretation" in schema["properties"]["discourse_terms"]["items"]["required"]
            assert ("caption_evidence_ids" if supplemented else "evidence_request") in schema["required"]
            if supplemented:
                assert list(p["response_keys"].values())==[t["utterance_id"] for t in p["target_utterances"]]
                return reply({"reviews":{key:{"reason":"source evidence","discourse_terms":[],
                    "caption_evidence_ids":[],**self.propose(t,p)}
                    for key,t in zip(p["response_keys"],p["target_utterances"],strict=True)}})
            return reply({"reviews":[{"utterance_id":t["utterance_id"], "reason":"source evidence",
                "discourse_terms":[],
                "evidence_request":{"kind":"none","reference_id":"","question":"","reason":"text sufficient","focus":"none"},
                **self.propose(t,p)} for t in p["target_utterances"]]})
        if self.compare:
            return self.compare(p,kwargs)
        return decisions(p)


def run(rows, client, **kw):
    return review_translated_utterances(rows, source_language="zh",
        config=kw.pop("cfg",config()), text_client=client, **kw)


def test_full_context_in_both_stages_and_mode_is_cache_bound(tmp_path):
    from nvidia_transcribe.semantic_processing import SemanticProcessingConfig
    cfg = config(semantic_processing=SemanticProcessingConfig(proposal_source_projection="mask_targets"))
    rows = [row(i, f"明皇{i}。", f"Emperor {i}.") for i in range(15)]
    ckpt = tmp_path/"review.json"
    def propose(t,p):
        return {"corrected_text":"Ming Emperor."}
    client = Model(propose)
    target = {rows[7]["id"]}
    _, report = run(rows,client,cfg=cfg,target_utterance_ids=target,checkpoint_path=ckpt)
    assert report["status"] == "completed"
    assert len(client.calls) == 2
    proposal_context = client.calls[0]["recording_context"]
    comparison_context = client.calls[1]["recording_context"]
    assert proposal_context["target_primary_english_withheld"] is True
    assert proposal_context["dialogue"][7][-1] is None
    assert comparison_context["dialogue"][7][-1] == rows[7]["machine_translated_text"]
    assert all(p == c for i, (p, c) in enumerate(zip(proposal_context["dialogue"], comparison_context["dialogue"], strict=True)) if i != 7)
    ctx = proposal_context
    assert ctx["coverage"] == "complete" and ctx["included_occurrences"] == 15
    assert ctx["dialogue"][0][-2:] == ["明皇0。","Emperor 0."]
    assert ctx["dialogue"][-1][-2:] == ["明皇14。","Emperor 14."]
    assert "machine_translation" not in client.calls[0]["target_utterances"][0]
    replay = Model(propose)
    _, summary = run(rows,replay,cfg=cfg,target_utterance_ids=target,checkpoint_path=ckpt)
    assert summary["cache_hits"] == 1 and not replay.calls
    english = Model(propose)
    _, summary = run(rows,english,cfg=config(context_mode="english", semantic_processing=cfg.semantic_processing),
        target_utterance_ids=target,checkpoint_path=ckpt)
    assert not summary["cache_hits"]
    assert "source" not in english.calls[0]["recording_context"]["columns"]
    assert english.calls[0]["target_utterances"][0]["source_text"] == rows[7]["source_text"]
    changed = deepcopy(rows)
    changed[-1]["machine_translated_text"] = "Distant context changed."
    replay = Model(propose)
    _, summary = run(changed,replay,cfg=cfg,target_utterance_ids=target,checkpoint_path=ckpt)
    assert summary["cache_hits"] == 0


def test_context_fallback_whole_observations_explicit():
    rows = [row(i,"甲"*100,"English "*40) for i in range(40)]
    ctx = RecordingContext(rows,"bilingual",2500).for_targets(20,21)
    assert ctx["coverage"] == "bounded"
    assert len(json.dumps(ctx,ensure_ascii=False,separators=(",",":")).encode()) <= 2500
    assert any(r[0]==rows[20]["id"] for r in ctx["dialogue"])
    assert [r[0] for r in ctx["dialogue"]] == sorted(r[0] for r in ctx["dialogue"])


def test_advisory_term_only_after_valid_accepted_source_citations():
    rows=[row(0,"明皇来了。","Bright Emperor came."),row(1,"明皇走了。","Emperor left.")]
    def propose(t,p):
        item={"corrected_text":"Ming Emperor."}
        if t["utterance_id"]==rows[0]["id"]:
            item["discourse_terms"]=[structured_term("明皇","Ming Emperor",rows[1]["id"])]
        return item
    client=Model(propose)
    out,report=run(rows,client,cfg=config(batch_size=1))
    assert report["status"]=="completed"
    assert report["discourse_terms"][0]["reference_ids"] == [rows[1]["id"]]
    record=report["discourse_terms"][0]
    assert client.calls[2]["advisory_discourse_terms"] == [{**record,
        "accepted_target_ids":[rows[0]["id"]],"supporting_contexts":[{
            "accepted_target_id":rows[0]["id"],"reference_ids":[rows[1]["id"]],
            "interpretation":record["interpretation"],"caption_evidence_ids":[]}]}]
    assert out[0]["translation_review_discourse_terms"]
    invalid={"corrected_text":"Ming Emperor","discourse_terms":[
        {"source":"明皇","english":"Ming Emperor","reference_ids":["missing"]}]}
    target={"utterance_id":rows[0]["id"],"source_text":rows[0]["source_text"]}
    assert not supported_terms(invalid,target,{})


class Provider:
    identity={"policy":"test","available":True}
    def __init__(self):
        self.requests=[]
    def collect(self, uid, request):
        self.requests.append((uid,request))
        return {"target_id":uid,"request":request,"status":"observed","provider":self.identity,
                "observations":[{"description":"A character points to a cup."}]}


def test_conditional_evidence_refines_only_nominated_atomic_unit_and_replays(tmp_path):
    rows=[row(0,"拿", "Take",start=1,end=2),row(1,"那个", "that.",start=2.1,end=3),
          row(2,"好了。","All right.",start=6,end=7)]
    for group in connected_units.nominate(rows):
        record={**connected_units.request_record(group,[]),"joint_mt":"Take that.","joint_input_tokens":8}
        for r in group:
            r["translation_unit_candidate"]=deepcopy(record)
    assert connected_units.groups(rows)==[[0,1],[2]]
    p=Provider()
    def propose(t,payload):
        uid=t["utterance_id"]
        if "supplementary_observations" in payload:
            return {"corrected_text":"Take" if uid==rows[0]["id"] else "that cup."}
        result={"corrected_text":t["source_text"] if uid!=rows[2]["id"] else "All right."}
        if uid==rows[1]["id"]:
            result["evidence_request"]={"kind":"visual","reference_id":rows[1]["id"],
                                        "question":"What object is indicated?","reason":"Object reference ambiguous.","focus":"interaction"}
        return result
    client=Model(propose)
    cp=tmp_path/"review.json"
    out,report=run(rows,client,evidence_provider=p,checkpoint_path=cp)
    assert report["status"]=="completed"
    assert len(p.requests)==1 and len(client.calls)==3
    assert [x["kind"] for x in report["evidence_assessments"]]==["none","visual","none"]
    assert out[1]["translation_review_initial_proposal"]["corrected_text"]==rows[1]["source_text"]
    assert [t["utterance_id"] for t in client.calls[1]["target_utterances"]]==[r["id"] for r in rows[:2]]
    assert client.calls[2]["supplementary_observations"][0]["status"]=="observed"
    assert out[1]["translated_text"]=="that cup."
    assert out[2]["translated_text"]=="All right."
    assert out[0]["translation_unit"]==out[1]["translation_unit"]
    again=Model(propose)
    replay,_=run(rows,again,evidence_provider=p,checkpoint_path=cp)
    assert not again.calls and len(p.requests)==1 and replay==out


def test_recovery_preserves_other_decisions_and_never_regenerates_proposals():
    rows=[row(0,"一。","One."),row(1,"二。","Two."),row(2,"三。","Three.")]
    def propose(t,p):
        return {"corrected_text":"Correct "+t["utterance_id"]}
    def compare(p,kw):
        owned=ids(p)
        if len(owned)>1 or owned==[rows[1]["id"]]:
            return exhausted()
        return decisions(p)
    model=Model(propose,compare)
    out,summary=run(rows,model)
    assert summary["status"]=="completed_with_deferred_comparisons"
    assert summary["deferred_comparison_ids"]==[rows[1]["id"]]
    assert len([c for c in model.calls if "target_utterances" in c])==1
    assert summary["changed"]==2
    assert out[1]["translated_text"]=="Two."
    assert out[0]["translated_text"]=="Correct "+rows[0]["id"]
    assert out[2]["translated_text"]=="Correct "+rows[2]["id"]
    assert len(summary["comparison_recoveries"])==5
    assert [len(owned_blocks(p)) for p in model.calls if "ordered_passage" in p]==[3,2,1,1,1]


def test_visual_role_inherits_or_is_explicit(tmp_path):
    from nvidia_transcribe.model_resources import ResourceConfigError

    reg = load_model_resources(environ={})
    review = reg.resolve("translation_review")
    assert reg.visual_inherits_review
    assert reg.resolve("visual_inspection") == review
    path = tmp_path / "models.json"
    doc = {"version": 1, "resources": {"vision": {"adapter": review.adapter,
           "endpoint": review.endpoint, "model": review.model,
           "engine_path": review.engine_path, "checkpoint_path": review.checkpoint_path,
           "runtime_config_path": review.runtime_config_path, "runtime_cwd": review.runtime_cwd}},
           "roles": {"visual_inspection": "vision"}}
    path.write_text(json.dumps(doc))
    reg = load_model_resources(path, environ={})
    assert not reg.visual_inherits_review
    assert reg.resolve("visual_inspection").name == "vision"
    assert reg.resolve("visual_inspection").fingerprint() == reg.resolve("translation_review").fingerprint()

    # Same adapter is insufficient: a distinct checkpoint/runtime is a
    # different binding. Admission must reject it before any acquisition.
    doc["resources"]["vision"]["checkpoint_path"] = "/other/checkpoint.ninfer"
    path.write_text(json.dumps(doc))
    with pytest.raises(ResourceConfigError, match="must share"):
        load_model_resources(path, environ={})

    # The retired generic review/vision adapter cannot return by role override.
    doc["resources"]["vision"] = {"adapter": "openai_chat",
        "endpoint": "http://127.0.0.1:9999/v1", "model": "vision"}
    path.write_text(json.dumps(doc))
    with pytest.raises(ResourceConfigError, match="unknown adapter"):
        load_model_resources(path, environ={})


def test_provider_missing_media_and_invalid_reference():
    registry=load_model_resources(environ={})
    rows=[row(0,"甲","A")]
    p=ReviewEvidenceProvider(media_path=None,contract={"utterances":rows},lifecycle=None,
        review_resource=registry.resolve("translation_review"),visual_resource=registry.resolve("visual_inspection"),
        acoustic_resource=None,review_client=None)
    request={"kind":"visual","reference_id":rows[0]["id"],"question":"What is visible?"}
    assert p.collect(rows[0]["id"],request)["status"]=="media_unavailable"
    assert p.collect(rows[0]["id"],{**request,"reference_id":"forged"})["status"]=="invalid_nomination"


def test_shared_vision_submits_frame_hashes_without_switch(tmp_path,monkeypatch):
    from nvidia_transcribe import review_evidence
    media=tmp_path/"media.mkv"
    media.write_bytes(b"test media")
    rows=[row(0,"甲","A",start=1,end=2)]
    registry=load_model_resources(environ={})
    resource=registry.resolve("translation_review")
    captured=[]
    class Vision:
        def complete(self,**kw):
            captured.append(kw)
            return reply({"observations":[{"frame_ids":["frame-1"],
                          "category":"environment","description":"A cup","interpretation":"","uncertainty":"None visible"}],
                          "visible_text":[{"frame_ids":["frame-2"],"literal_text":"杯子",
                              "text_kind":"dialogue_caption","language":"zh","uncertainty":""}]})
        def close(self):
            raise AssertionError("shared resource must not switch")
    monkeypatch.setattr(review_evidence,"visual_stream_index",lambda path, **kw: 0)
    monkeypatch.setattr(review_evidence.subprocess,"run",
        lambda *a,**k: SimpleNamespace(stdout=b"\xff\xd8\xfftest-frame"))
    p=ReviewEvidenceProvider(media_path=media,contract={"utterances":rows,
        "source":{"content_sha256":hashlib.sha256(media.read_bytes()).hexdigest()},
        "native_dialogue":{"decoded_duration_s":10},"source_language":"zh"},lifecycle=None,
        review_resource=resource,visual_resource=resource,acoustic_resource=None,review_client=Vision())
    request={"kind":"visual","reference_id":rows[0]["id"],"question":"What is visible?"}
    result=p.collect(rows[0]["id"],request)
    assert result["status"]=="observed"
    assert len(result["frames"])>=3
    assert all(len(f["sha256"])==64 for f in result["frames"])
    assert len([b for b in captured[0]["messages"][1]["content"] if b["type"]=="image"])==len(result["frames"])
    assert captured[0]["reasoning_effort"]=="xhigh"
    caption,=result["visible_text"]
    assert caption["literal_text"]=="杯子" and caption["source_language_match"] is True
    assert caption["related_occurrence_ids"]==[rows[0]["id"]]
    assert caption["frame_sha256"]==[result["frames"][1]["sha256"]]
    assert result["visual_stream"]=={"selector":"0:V:0","container_index":0}
    assert result["observation_sha256"]==digest({k:result[k] for k in ("frames","observations","visible_text","focus","visual_stream")})
    assert p.collect(rows[0]["id"],request)==result and len(captured)==1


def test_distinct_visual_resource_is_rejected_before_acquisition():
    from nvidia_transcribe.model_resources import ModelResource
    from nvidia_transcribe.resource_lifecycle import ResourceLifecycleError
    review = load_model_resources(environ={}).resolve("translation_review")
    vision = ModelResource(name="vision", adapter="openai_chat",
                           endpoint="http://127.0.0.1:9999/v1", model="vision")
    with pytest.raises(ResourceLifecycleError, match="Vision must share"):
        ReviewEvidenceProvider(media_path=None, contract={"utterances": []},
            lifecycle=None, review_resource=review, visual_resource=vision,
            acoustic_resource=None, review_client=None)


def test_acoustic_crop_preserves_observations_and_original_stream(tmp_path,monkeypatch):
    from nvidia_transcribe import review_evidence
    media=tmp_path/"media.mkv"
    media.write_bytes(b"original")
    rows=[row(0,"甲","A",start=4,end=5)]
    registry=load_model_resources(environ={})
    review=registry.resolve("translation_review")
    asr=registry.resolve("asr")
    events=[]
    class Review:
        def close(self):
            events.append("review_released")
    def crop(path,**kw):
        assert kw["audio_stream_index"]==2 and kw["start_s"]==2
        kw["out_wav"].write_bytes(b"crop")
        events.append("crop")
        return 5
    def recognize(path,**kw):
        assert kw["resource"]==asr and kw["source_language"]=="zh"
        assert kw["audio_stream_index"]==0
        events.append("recognize")
        return {"contract":{"utterances":[row(0,"乙","B",start=1,end=2)],
                "model_provenance":{"adapter":"moss_events"},"native_dialogue":{"event_count":1}}}
    monkeypatch.setattr(review_evidence,"extract_wav_segment",crop)
    monkeypatch.setattr(review_evidence,"process_moss_media",recognize)
    p=ReviewEvidenceProvider(media_path=media,contract={"utterances":rows,
        "source":{"content_sha256":hashlib.sha256(media.read_bytes()).hexdigest(),
                  "selected_audio_stream":2},"source_language":"zh",
        "native_dialogue":{"decoded_duration_s":10}},lifecycle=object(),
        review_resource=review,visual_resource=review,acoustic_resource=asr,review_client=Review())
    result=p.collect(rows[0]["id"],{"kind":"acoustic","reference_id":rows[0]["id"],
        "question":"Re-observe the spoken word."})
    assert result["status"]=="observed" and not result["independently_confirmed"]
    assert result["observations"][0]["absolute_interval"]==[3,4]
    assert events==["crop","review_released","recognize"]
    assert rows[0]["source_text"]=="甲"


def test_explicit_advisory_decisions_are_required_in_direct_and_keyed_proposals():
    from nvidia_transcribe.translation_review import _native_proposals, ProposalDecisionError
    target={"utterance_id":"u","machine_translation":"A"}
    base={"utterance_id":"u","corrected_text":"B","reason":"meaning"}
    none={"kind":"none","reference_id":"","question":"","reason":"text sufficient","focus":"none"}
    for item in (base,{**base,"discourse_terms":[]},{**base,"evidence_request":none},
                 {**base,"discourse_terms":[],"evidence_request":None},
                 {**base,"discourse_terms":[],"evidence_request":{**none,"kind":"other"}},
                 {**base,"discourse_terms":[],"evidence_request":{**none,"reference_id":None}},
                 {**base,"discourse_terms":[],"evidence_request":{k:v for k,v in none.items() if k!="focus"}}):
        with pytest.raises(ProposalDecisionError):
            _native_proposals(reply({"reviews":[item]}),[target],require_advisory=True)
    item={**base,"discourse_terms":[],"evidence_request":none}
    result=_native_proposals(reply({"reviews":[item]}),[target],require_advisory=True)
    assert result["u"]["evidence_request"]==none
    keyed={k:v for k,v in item.items() if k!="utterance_id"}
    with pytest.raises(ProposalDecisionError):
        _native_proposals(reply({"reviews":{"r01":{k:v for k,v in keyed.items() if k!="evidence_request"}}}),
                          [target],{"r01":"u"},require_advisory=True)
    assert _native_proposals(reply({"reviews":{"r01":keyed}}),[target],{"r01":"u"},
                             require_advisory=True)==result
    visual={**item,"evidence_request":{"kind":"visual","reference_id":"u","question":"Read caption",
                                      "reason":"Ambiguous source","focus":"text"}}
    disabled=_native_proposals(reply({"reviews":[visual]}),[target],require_advisory=True,allow_evidence=False)["u"]
    assert disabled["corrected_text"]=="B" and disabled["evidence_request"]["kind"]=="none"
    assert disabled["evidence_request_admission"]=={"outcome":"withdrawn","reason":"invalid_evidence_nomination",
                                                    "submitted":visual["evidence_request"]}


def test_explicit_none_avoids_acquisition_and_extra_calls():
    rows=[row(0,"十一。","Eleven.")]
    p=Provider()
    out,report=run(rows,Model(lambda t,p:{"corrected_text":"Eleven."}),evidence_provider=p)
    assert report["status"]=="completed" and report["api_calls"]==1
    assert report["evidence_assessments"][0]["kind"]=="none"
    assert report["discourse_assessments"]==[{"target_id":rows[0]["id"],"nominated":[]}]
    assert p.requests==[] and out[0]["translated_text"]=="Eleven."


@pytest.mark.parametrize("reject", [False,True])
def test_caption_interpretation_is_bound_to_source_and_comparative_selection(tmp_path,reject):
    rows=[row(0,"大人打不过。","The adults cannot beat us."),row(1,"走吧。","Let's go.")]
    class CaptionProvider(Provider):
        def collect(self,uid,request):
            self.requests.append((uid,request))
            body={"frames":[{"id":"frame-1","sha256":"a"*64}],
                  "observations":[{"description":"A character speaks."}],
                  "visible_text":[{"caption_id":"visible-test","literal_text":"打又打不过",
                      "text_kind":"dialogue_caption","source_language_match":True,
                      "frame_ids":["frame-1"],"related_occurrence_ids":[uid],
                      "independently_confirmed":False}],"focus":"text"}
            return {"target_id":uid,"request":request,"provider":self.identity,
                "status":"observed","kind":"visual",**body,"observation_sha256":digest(body)}
    p=CaptionProvider()
    def propose(t,payload):
        if t["utterance_id"]==rows[1]["id"]:
            return {"corrected_text":"Let's go."}
        if "supplementary_observations" in payload:
            return {"corrected_text":"I can't even beat him.","caption_evidence_ids":["visible-test"]}
        return {"corrected_text":"My lord cannot win.",
                "evidence_request":{"kind":"visual","reference_id":rows[0]["id"],
                "question":"What literal dialogue caption is visible?","reason":"Possible homophone error.","focus":"text"}}
    def compare(payload,kw):
        assert payload["caption_interpretations"][0]["caption_ids"]==["visible-test"]
        assert payload["supplementary_observations"][0]["visible_text"][0]["literal_text"]=="打又打不过"
        return decisions(payload,"original" if reject else "proposal")
    cp=tmp_path/"review.json"
    client=Model(propose,compare)
    out,report=run(rows,client,evidence_provider=p,checkpoint_path=cp)
    assert report["status"]=="completed"
    assert out[0]["source_text"]==rows[0]["source_text"]
    assert out[0]["machine_translated_text"]==rows[0]["machine_translated_text"]
    interpretation=out[0]["translation_review_caption_interpretation"]
    assert interpretation["canonical_source_changed"] is False
    assert interpretation["status"]==("proposed_not_selected" if reject else "selected_interpretation")
    assert out[0]["translated_text"]==(rows[0]["translated_text"] if reject else "I can't even beat him.")
    assert out[0]["translation_review_initial_proposal"]["corrected_text"]=="My lord cannot win."
    assert out[1]["translated_text"]==rows[1]["translated_text"]
    replay=Model(propose,compare)
    again,summary=run(rows,replay,evidence_provider=p,checkpoint_path=cp)
    assert not replay.calls and len(p.requests)==1 and again==out
    assert summary["cache_hits"]==2


def test_caption_references_reject_wrong_occurrence_wrong_language_and_logo():
    from nvidia_transcribe.translation_review import _caption_references, ProposalDecisionError
    caption={"caption_id":"v1","text_kind":"dialogue_caption","source_language_match":True,
             "related_occurrence_ids":["u1"]}
    item={"caption_evidence_ids":["v1"]}
    for c in ({**caption,"related_occurrence_ids":["u2"]},
              {**caption,"source_language_match":False},
              {**caption,"text_kind":"other_text"}):
        with pytest.raises(ProposalDecisionError):
            _caption_references(item,{"utterance_id":"u1"},[{"kind":"visual","status":"observed","visible_text":[c]}])
    assert _caption_references(item,{"utterance_id":"u1"},[{"kind":"visual","status":"observed","visible_text":[caption]}])==[caption]


def test_rejected_term_never_enters_later_batches():
    rows=[row(0,"明皇来了。","Emperor came."),row(1,"明皇走了。","Emperor left.")]
    def propose(t,p):
        if t["utterance_id"]==rows[0]["id"]:
            return {"corrected_text":"Bright Emperor came.","discourse_terms":[
                structured_term("明皇","Bright Emperor",rows[1]["id"])]}
        assert p["advisory_discourse_terms"]==[]
        return {"corrected_text":"Emperor left."}
    def compare(p,kw):
        return decisions(p,"original")
    out,report=run(rows,Model(propose,compare),cfg=config(batch_size=1))
    assert report["status"]=="completed"
    assert report["discourse_terms"]==[]
    assert report["discourse_assessments"][0]["nominated"]
    assert not out[0].get("translation_review_discourse_terms")


def test_early_deferred_retry_freezes_completed_downstream_context(tmp_path):
    rows=[row(i,"明皇来了。",f"Emperor {i}.") for i in range(5)]
    def propose(t,p):
        uid=t["utterance_id"]
        return {"corrected_text":"Ming Emperor "+uid,
                "discourse_terms":[structured_term("明皇","Ming Emperor",
                    rows[(int(uid[-5:])+1)%len(rows)]["id"])]}
    def first_compare(p,kw):
        return exhausted() if rows[0]["id"] in ids(p) else decisions(p)
    cp=tmp_path/"progress.json"
    first=Model(propose,first_compare)
    old,summary=run(rows,first,cfg=config(batch_size=1),checkpoint_path=cp)
    assert summary["deferred_comparison_ids"]==[rows[0]["id"]]
    assert all(r["translated_text"]!=r["machine_translated_text"] for r in old[1:])
    second=Model(lambda t,p:pytest.fail("must not regenerate proposals"))
    new,report=run(rows,second,cfg=config(batch_size=1),checkpoint_path=cp)
    assert report["status"]=="completed" and report["api_calls"]==1 and report["cache_hits"]==4
    assert ids(second.calls[0])==[rows[0]["id"]]
    assert new[1:]==old[1:]
    assert len(report["discourse_terms"])==len(rows)
    assert report["recording_context_receipts"][1:]==summary["recording_context_receipts"][1:]
    third=Model(lambda t,p:pytest.fail("must not call model"))
    replay,receipt=run(rows,third,cfg=config(batch_size=1),checkpoint_path=cp)
    assert replay==new and receipt["api_calls"]==0 and receipt["cache_hits"]==5


def test_failed_refinement_retries_only_owned_unit_and_reuses_acquisition(tmp_path):
    rows=[row(0,"拿", "Take",start=1,end=2),row(1,"那个", "that.",start=2.1,end=3),
          row(2,"好了。","All right.",start=6,end=7),row(3,"再见。","Bye.",start=20,end=21)]
    for group in connected_units.nominate(rows):
        record={**connected_units.request_record(group,[]),"joint_mt":"Take that.","joint_input_tokens":8}
        for r in group:
            r["translation_unit_candidate"]=deepcopy(record)
    provider=Provider()
    def propose(t,p):
        uid=t["utterance_id"]
        if "supplementary_observations" in p:
            return {"corrected_text":"Take" if uid==rows[0]["id"] else "that cup."}
        if uid==rows[1]["id"]:
            return {"corrected_text":"the thing.","evidence_request":{"kind":"visual","focus":"interaction",
                "reference_id":uid,"question":"What is indicated?","reason":"Ambiguous object"}}
        return {"corrected_text":"Take" if uid==rows[0]["id"] else "Finished."}
    class FailedSupplement(Model):
        def complete(self,*,messages,**kw):
            payload=json.loads(messages[-1]["content"])
            if "target_utterances" in payload and "supplementary_observations" in payload:
                self.calls.append(payload)
                return exhausted()
            return super().complete(messages=messages,**kw)
    cp=tmp_path/"progress.json"
    first=FailedSupplement(propose)
    old,report=run(rows,first,evidence_provider=provider,checkpoint_path=cp)
    assert report["status"]=="completed_with_deferred_evidence"
    assert {x["target_id"] for x in report["supplementary_proposal_errors"]}=={r["id"] for r in rows[:2]}
    assert [r["translated_text"] for r in old[:2]]==["Take","that."]
    assert len(provider.requests)==1
    # New provider instance proves durable, not just in-memory, reuse.
    again_provider=Provider()
    second=Model(propose)
    new,report=run(rows,second,evidence_provider=again_provider,checkpoint_path=cp)
    assert report["status"]=="completed" and report["cache_hits"]==2
    assert report["review_execution"]["checkpoint_acquisition_reuses"]==1
    assert len(again_provider.requests)==0
    assert len(second.calls)==2
    assert [t["utterance_id"] for t in second.calls[0]["target_utterances"]]==[r["id"] for r in rows[:2]]
    assert ids(second.calls[1])==[r["id"] for r in rows[:2]]
    assert new[2:]==old[2:]
    assert new[1]["translated_text"]=="that cup."
    assert new[0]["translation_unit"]==new[1]["translation_unit"]
    final,receipt=run(rows,Model(propose),evidence_provider=Provider(),checkpoint_path=cp)
    assert final==new and receipt["api_calls"]==0


def test_keyed_comparison_rejects_duplicate_and_unknown_keys():
    from nvidia_transcribe.review_execution import keyed_schema,keyed_decisions
    aliases,schema=keyed_schema(["passage:"+"a"*64,"event-00001"])
    assert schema["properties"]["decisions"]["required"]==["d01","d02"]
    assert not schema["properties"]["decisions"]["additionalProperties"]
    good = json.dumps(assessment("proposal", "ok"))
    for raw, error in (
        ('{"decisions":{"d01":' + good + ',"d01":' + good + '}}', "duplicate_json_key"),
        ('{"decisions":{"d01":' + good + ',"d03":' + good + '}}', "invalid_keyed_comparison_ids"),
    ):
        with pytest.raises(ValueError, match=error):
            keyed_decisions({"choices":[{"finish_reason":"stop","message":{"content":raw}}]},aliases)
    valid=keyed_decisions(reply({"decisions":{"d01":assessment("proposal","ok"),
        "d02":assessment("original","no")}}),aliases)
    assert set(valid)==set(aliases.values())


def test_visual_sampling_and_nearby_scene_projection():
    from nvidia_transcribe.review_evidence import visual_seeks
    from nvidia_transcribe.review_execution import scene_projection
    scene=visual_seeks(5,12,30,6,"scene")
    speech=visual_seeks(5,12,30,6,"speech_activity")
    assert len(scene)<=6 and len(speech)<=6 and scene[0]==speech[0] and scene[-1]==speech[-1]
    assert max(speech[1:-1])-min(speech[1:-1])<=1.31
    assert max(scene[1:-1])-min(scene[1:-1])>1.31
    obs={"observation_id":"scene-a","requested_seek_interval":[5,12],"related_occurrence_ids":["a"],
         "category":"participants","description":"Two children.","interpretation":"","uncertainty":""}
    assert scene_projection([obs],[{"utterance_id":"b","start":13,"end":14}])==[obs]
    assert scene_projection([obs],[{"utterance_id":"c","start":30,"end":31}])==[]


def test_progress_corruption_is_not_a_cache_hit(tmp_path):
    cp=tmp_path/"progress.json"
    rows=[row(0,"一。","One.")]
    run(rows,Model(lambda t,p:{"corrected_text":"First."}),checkpoint_path=cp)
    doc=json.loads(cp.read_text())
    next(iter(doc["records"].values()))["record"]["snapshot"]["discourse_terms"]=[{"fake":True}]
    cp.write_text(json.dumps(doc))
    with pytest.raises(ValueError,match="digest mismatch"):
        run(rows,Model(lambda t,p:pytest.fail("corrupted checkpoint")),checkpoint_path=cp)


def test_structured_scene_observation_reaches_later_batch_without_new_acquisition(tmp_path):
    rows=[row(0,"拿那个。","Take that.",start=1,end=2),
          row(1,"放那里。","Put it there.",start=4,end=5)]
    class SceneProvider(Provider):
        def collect(self,uid,request):
            self.requests.append((uid,request))
            body={"frames":[{"id":"frame-1","sha256":"a"*64,"requested_seek_s":1.5}],
                "observations":[{"observation_id":"scene-cup","frame_ids":["frame-1"],
                    "category":"interactions","description":"A child points at a cup beside a shelf.",
                    "interpretation":"The cup may be the intended object.","uncertainty":"No speech attribution.",
                    "requested_seek_interval":[1.5,1.5],"related_occurrence_ids":[uid],
                    "independently_confirmed":False}],
                "visible_text":[],"focus":"interaction"}
            return {"target_id":uid,"request":request,"provider":self.identity,"status":"observed",
                "kind":"visual",**body,"observation_sha256":digest(body)}
    p=SceneProvider()
    def propose(t,payload):
        if t["utterance_id"]==rows[0]["id"]:
            if "supplementary_observations" in payload:
                return {"corrected_text":"Take the cup."}
            return {"corrected_text":"Take that.","evidence_request":{"kind":"visual","focus":"interaction",
                "reference_id":rows[0]["id"],"question":"What is indicated?","reason":"Unclear object"}}
        prior,=payload["advisory_scene_observations"]
        assert prior["observation_id"]=="scene-cup"
        return {"corrected_text":"Put the cup there."}
    cp=tmp_path/"progress.json"
    out,report=run(rows,Model(propose),cfg=config(batch_size=1),evidence_provider=p,checkpoint_path=cp)
    assert report["status"]=="completed" and len(p.requests)==1
    assert report["recording_context_receipts"][1]["advisory_scene_observations"]==report["scene_observations"]
    assert out[1]["translated_text"]=="Put the cup there."
    new_provider=SceneProvider()
    again,receipt=run(rows,Model(lambda t,p:pytest.fail("unexpected model request")),cfg=config(batch_size=1),
        evidence_provider=new_provider,checkpoint_path=cp)
    assert again==out and receipt["api_calls"]==0 and new_provider.requests==[]


def test_retryable_transport_does_not_fan_out_comparisons(tmp_path):
    import httpx
    rows=[row(i,"一。",f"Number {i}.") for i in range(4)]
    def fail(p,kw):
        raise httpx.ReadTimeout("bounded test transport")
    cp=tmp_path/"progress.json"
    out,report=run(rows,Model(lambda t,p:{"corrected_text":"One."},fail),checkpoint_path=cp)
    assert report["status"]=="completed_with_deferred_comparisons"
    assert report["api_calls"]==2
    assert report["review_execution"]["recovery_comparison_requests"]==0
    assert set(report["deferred_comparison_ids"])=={r["id"] for r in rows}
    fixed,receipt=run(rows,Model(lambda t,p:pytest.fail("proposal regenerated")),checkpoint_path=cp)
    assert receipt["api_calls"]==1 and receipt["status"]=="completed"
    assert all(r["translated_text"]=="One." for r in fixed)


def evidence_request(reference_id, kind="visual"):
    return {"kind":kind,"reference_id":reference_id,"question":"What is the relevant evidence?",
            "reason":"Ambiguous source","focus":"scene" if kind=="visual" else "none"}


class NominationModel(Model):
    """Exercise the real direct and keyed proposal parsers, not a validator mock."""
    def complete(self, *, messages, **kwargs):
        payload=json.loads(messages[-1]["content"])
        if "response_keys" not in payload or "supplementary_observations" in payload:
            return super().complete(messages=messages, **kwargs)
        self.calls.append(payload)
        schema=kwargs["response_format"]["schema"]["properties"]["reviews"]
        assert set(schema["required"])==set(payload["response_keys"])
        targets={t["utterance_id"]:t for t in payload["target_utterances"]}
        return reply({"reviews":{key:{"reason":"source evidence","discourse_terms":[],
            "evidence_request":{"kind":"none","reference_id":"","question":"",
                                "reason":"text sufficient","focus":"none"},
            **self.propose(targets[uid],payload)}
            for key,uid in payload["response_keys"].items()}})


def test_unknown_reference_is_withdrawn_without_losing_the_batch_or_claiming_evidence(tmp_path):
    rows=[row(0,"甲。","A."),row(1,"乙。","B.")]
    a,b=[r["id"] for r in rows]
    provider=Provider()
    bad=evidence_request("missing-event")
    def propose(t,payload):
        if t["utterance_id"]==b:
            return {"corrected_text":"Better B."}
        return {"corrected_text":"Better A.","evidence_request":bad}
    cp=tmp_path/"progress.json"
    out,report=run(rows,NominationModel(propose),evidence_provider=provider,checkpoint_path=cp)
    assert report["status"]=="completed" and report["proposal_recoveries"]==[]
    assert [r["translated_text"] for r in out]==["Better A.","Better B."]
    # Nothing was acquired, and nothing says it was.
    assert provider.requests==[] and report["review_execution"]["provider_requests"]==0
    assert "translation_review_evidence" not in out[0]
    assert out[0]["translation_review_evidence_assessment"]["kind"]=="none"
    assert report["evidence_request_admissions"]==[
        {"target_id":a,"outcome":"withdrawn","reason":"unknown_evidence_reference","submitted":bad}]
    fresh=Provider()
    again,receipt=run(rows,Model(lambda t,p:pytest.fail("completed proposal regenerated")),
                      evidence_provider=fresh,checkpoint_path=cp)
    assert again==out and receipt["api_calls"]==0 and fresh.requests==[]
    assert receipt["evidence_request_admissions"]==report["evidence_request_admissions"]
    # A rehashed record cannot hide the withdrawal.
    doc=json.loads(cp.read_text())
    wrapped,=doc["records"].values()
    wrapped["record"]["entries"][a].pop("evidence_request_admission")
    wrapped["sha256"]=digest(wrapped["record"])
    cp.write_text(json.dumps(doc))
    _,tampered=run(rows,Model(propose),evidence_provider=Provider(),checkpoint_path=cp)
    assert any("initial nomination mismatch" in e for e in tampered["errors"])


def test_valid_reference_may_name_another_occurrence(tmp_path):
    rows=[row(0,"甲。","A."),row(1,"乙。","B.")]
    a,b=[r["id"] for r in rows]
    provider=Provider()
    def propose(t,payload):
        if t["utterance_id"]==b:
            return {"corrected_text":"B."}
        return {"corrected_text":"A.",**({} if "supplementary_observations" in payload else
                {"evidence_request":evidence_request(b)})}
    cp=tmp_path/"progress.json"
    out,report=run(rows,Model(propose),cfg=config(batch_size=1),evidence_provider=provider,checkpoint_path=cp)
    assert report["status"]=="completed" and report["evidence_request_admissions"]==[]
    assert provider.requests==[
        (a,{k:v for k,v in evidence_request(b).items() if k!="reason"})]
    assert out[0]["translation_review_evidence"]["status"]=="observed"
    fresh_provider=Provider()
    again,receipt=run(rows,Model(lambda t,p:pytest.fail("completed proposal regenerated")),
        cfg=config(batch_size=1),evidence_provider=fresh_provider,checkpoint_path=cp)
    assert again==out and receipt["api_calls"]==0 and fresh_provider.requests==[]


@pytest.mark.parametrize("request_fields,expected,reason",[
    # Unambiguous: the request itself settles what was meant.
    ({"kind":"visual","focus":"text","question":"CAPTION"},{"focus":"caption"},"invalid_caption_question"),
    ({"kind":"visual","focus":"scene","question":"caption, loosely"},{"focus":"caption","question":"CAPTION"},
     "invalid_caption_question"),
    ({"kind":"visual","focus":"caption","question":"What do the subtitles say?"},{"question":"CAPTION"},
     "invalid_caption_question"),
    ({"kind":"acoustic","focus":"speech_activity"},{"focus":"none"},"invalid_evidence_focus"),
    ({"kind":"visual","focus":"scene","reason":"x"*501},{"reason":"x"*500},"missing_or_invalid_evidence_assessment"),
    ({"kind":"none","focus":"scene","reference_id":"","question":""},{"focus":"none"},"invalid_evidence_focus"),
    # Ambiguous or impossible: withdrawn, never guessed.
    ({"kind":"visual","focus":"text","question":"CAPTION Who points to it?"},None,"invalid_caption_question"),
    ({"kind":"acoustic","focus":"none","question":"CAPTION"},None,"invalid_caption_question"),
    ({"kind":"acoustic","focus":"scene"},None,"invalid_evidence_focus"),
    ({"kind":"visual","focus":"none"},None,"invalid_evidence_focus"),
    ({"kind":"visual","focus":"caption","reference_id":"gone"},None,"invalid_caption_question"),
    ({"kind":"visual","focus":"scene","reference_id":"gone"},None,"unknown_evidence_reference"),
    ({"kind":"visual","focus":"scene","question":" "},None,"invalid_evidence_nomination"),
    ({"kind":"visual","focus":"scene","question":"q"*501},None,"invalid_evidence_nomination"),
    ({"kind":"visual","focus":"scene","reason":" "},None,"missing_or_invalid_evidence_assessment"),
    ({"kind":"none","focus":"none"},None,"none_evidence_assessment_has_request"),
])
def test_faulty_evidence_request_is_corrected_only_when_unambiguous(request_fields,expected,reason):
    from nvidia_transcribe.caption_context import CAPTION_QUESTION
    from nvidia_transcribe.translation_review import _advisory_decision, _native_proposals
    def text(value):
        if value=="caption, loosely":
            return CAPTION_QUESTION.upper().replace(" ","  ").rstrip(".")
        return value.replace("CAPTION",CAPTION_QUESTION) if isinstance(value,str) else value
    submitted={"reference_id":"u","question":"What is shown?","reason":"Ambiguous source",
               **{k:text(v) for k,v in request_fields.items()}}
    item={"utterance_id":"u","corrected_text":"B","reason":"meaning","discourse_terms":[],
          "evidence_request":submitted}
    policy=dict(allow_evidence=True,reference_ids={"u"})
    row_,=_native_proposals(reply({"reviews":[item]}),[{"utterance_id":"u","machine_translation":"A"}],
                            require_advisory=True,**policy).values()
    assert row_["corrected_text"]=="B" and row_["changed"] is True
    assert _advisory_decision(row_,**policy)==row_["evidence_request"]
    assert row_["evidence_request_admission"]=={
        "outcome":"withdrawn" if expected is None else "corrected","reason":reason,"submitted":submitted}
    if expected is None:
        assert row_["evidence_request"]=={"kind":"none","reference_id":"","question":"","focus":"none",
                                          "reason":"Withdrawn by the application: "+reason}
    else:
        assert row_["evidence_request"]=={**submitted,**{k:text(v) for k,v in expected.items()}}


def _joined(rows):
    for group in connected_units.nominate(rows):
        record={**connected_units.request_record(group,[]),"joint_mt":"Take that.","joint_input_tokens":8}
        for r in group:
            r["translation_unit_candidate"]=deepcopy(record)
    return rows


class RowModel(NominationModel):
    """Answers a partial retry only for its response keys; records what was asked."""
    def __init__(self,propose):
        super().__init__(propose)
        self.asked=[]
    def complete(self,*,messages,**kw):
        p=json.loads(messages[-1]["content"])
        if "target_utterances" in p and "supplementary_observations" not in p:
            keys=p.get("response_keys")
            self.asked.append(list(keys.values()) if keys else [t["utterance_id"] for t in p["target_utterances"]])
            if keys:
                assert ("Only the targets listed in response_keys" in messages[0]["content"])==(
                    len(keys)<len(p["target_utterances"]))
        return super().complete(messages=messages,**kw)


@pytest.mark.parametrize("bad",[{"corrected_text":" "},{"corrected_text":None},{"evidence_request":None}])
@pytest.mark.parametrize("joined",[False,True])
def test_defective_row_retries_only_its_owned_passage(tmp_path,bad,joined):
    rows=[row(0,"拿","Take",start=1,end=2),row(1,"那个","that.",start=2.1,end=3),
          row(2,"好了。","All right.",start=6,end=7)]
    if joined:
        _joined(rows)
        assert connected_units.groups(rows)==[[0,1],[2]]
    a,b,c=[r["id"] for r in rows]
    affected=[a,b] if joined else [b]
    def propose(t,p):
        uid=t["utterance_id"]
        retry="response_keys" in p
        text={a:"Grab" if retry else "Take",b:"that one.",c:"Fine."}[uid]
        return {"corrected_text":text,**(bad if uid==b and not retry else {})}
    cp=tmp_path/"progress.json"
    client=RowModel(propose)
    out,report=run(rows,client,checkpoint_path=cp)
    assert client.asked==[[a,b,c],affected]
    assert report["status"]=="completed" and report["errors"]==[]
    assert [r["translated_text"] for r in out]==["Grab" if joined else "Take","that one.","Fine."]
    recovery,=report["proposal_recoveries"]
    assert recovery["target_ids"]==affected and list(recovery["rejected_rows"])==[b]
    assert recovery["outcome"]=="complete"
    again,receipt=run(rows,Model(lambda t,p:pytest.fail("regenerated")),checkpoint_path=cp)
    assert again==out and receipt["api_calls"]==0
    # Corrective repair reads the same first proposals and their real source request.
    from nvidia_transcribe.corrective_realization import _initial_entries
    from nvidia_transcribe.translation_review import _entry, initial_proposal_ref
    from nvidia_transcribe.review_projection import replay_comparisons
    doc=json.loads(cp.read_text())
    wrapped,=doc["records"].values()
    record=wrapped["record"]
    replay=replay_comparisons({"utterances":out,"source_language":"zh","translation_review":report},doc)
    assert replay["decision_count"]==2
    targets=[_entry(r,i) for i,r in enumerate(rows)]
    first=_initial_entries(record,targets)
    assert {uid:x["corrected_text"] for uid,x in first.items()}=={r["id"]:r["translated_text"] for r in out}
    ref=record["proposal_row_recovery"]["request_sha256"]
    assert initial_proposal_ref(record,affected)==ref!=record["proposal_request_sha256"]
    assert initial_proposal_ref(record,[c])==record["proposal_request_sha256"]
    # Rehashed records cannot widen, narrow, drop or redirect the recovery.
    original=deepcopy(record["proposal_row_recovery"])
    for change in ({"target_ids":[a,b,c]},{"target_ids":[]},{"target_ids":[c]},
                   {"request_sha256":record["proposal_request_sha256"]},None):
        if change is None:
            record.pop("proposal_row_recovery")
        else:
            record["proposal_row_recovery"]={**original,**change}
        wrapped["sha256"]=digest(record)
        cp.write_text(json.dumps(doc))
        _,tampered=run(rows,Model(propose),checkpoint_path=cp)
        assert tampered["status"]=="completed_with_errors" and tampered["api_calls"]==0


@pytest.mark.parametrize("persistent",[False,True])
def test_failed_row_retry_falls_back_to_one_whole_batch_attempt(tmp_path,persistent):
    rows=[row(0,"甲。","A."),row(1,"乙。","B.")]
    a,b=[r["id"] for r in rows]
    class Counting(RowModel):
        def propose_for(self,t,p):
            whole=len(p.get("response_keys",{}))==2
            good=t["utterance_id"]==a or whole and not persistent
            return {"corrected_text":"Better." if good else ""}
    client=Counting(None)
    client.propose=client.propose_for
    cp=tmp_path/"progress.json"
    out,report=run(rows,client,checkpoint_path=cp)
    assert client.asked==[[a,b],[b],[a,b]]
    assert [x["outcome"] for x in report["proposal_recoveries"] if "outcome" in x]==(
        ["whole_batch_recovery"] if persistent else ["whole_batch_recovery","complete"])
    if persistent:
        assert report["status"]=="completed_with_errors"
        assert [r["translated_text"] for r in out]==["A.","B."]
        return
    assert report["status"]=="completed" and [r["translated_text"] for r in out]==["Better.","Better."]
    record,=[w["record"] for w in json.loads(cp.read_text())["records"].values()]
    assert "proposal_row_recovery" not in record
    again,receipt=run(rows,Model(lambda t,p:pytest.fail("regenerated")),checkpoint_path=cp)
    assert again==out and receipt["api_calls"]==0


def test_cut_off_row_retry_is_not_admitted(tmp_path):
    rows=[row(0,"甲。","A."),row(1,"乙。","B.")]
    b=rows[1]["id"]
    class CutOff(RowModel):
        def complete(self,*,messages,**kw):
            answer=super().complete(messages=messages,**kw)
            if len(json.loads(messages[-1]["content"]).get("response_keys",{}))==1:
                answer["choices"][0]["finish_reason"]="length"
            return answer
    def propose(t,p):
        keys=p.get("response_keys",{})
        text={0:"" if t["utterance_id"]==b else "First.",1:"Cut off.",2:"Whole."}[len(keys)]
        return {"corrected_text":text}
    client=CutOff(propose)
    out,report=run(rows,client,checkpoint_path=tmp_path/"progress.json")
    assert client.asked==[[r["id"] for r in rows],[b],[r["id"] for r in rows]]
    assert report["proposal_recoveries"][0]["outcome"]=="whole_batch_recovery"
    assert report["status"]=="completed" and [r["translated_text"] for r in out]==["Whole.","Whole."]


def test_interrupted_row_recovery_does_not_bind_a_later_attempt(tmp_path):
    rows=[row(0,"甲。","A."),row(1,"乙。","B.")]
    b=rows[1]["id"]
    cp=tmp_path/"progress.json"
    def propose(t,p):
        return {"corrected_text":"" if t["utterance_id"]==b and "response_keys" not in p else "Better."}
    run(rows,RowModel(propose),checkpoint_path=cp)
    doc=json.loads(cp.read_text())
    wrapped,=doc["records"].values()
    wrapped["record"]["entries"]=None
    wrapped["sha256"]=digest(wrapped["record"])
    cp.write_text(json.dumps(doc))
    out,report=run(rows,RowModel(lambda t,p:{"corrected_text":"New."}),checkpoint_path=cp)
    assert report["status"]=="completed" and [r["translated_text"] for r in out]==["New.","New."]
    again,receipt=run(rows,Model(lambda t,p:pytest.fail("regenerated")),checkpoint_path=cp)
    assert again==out and receipt["api_calls"]==0


def test_row_recovery_must_match_the_rejected_allocations_and_the_same_request():
    from nvidia_transcribe.translation_review import _initial_proposals
    targets=[{"utterance_id":u,"machine_translation":u} for u in ("a","b","c")]
    payload={"target_utterances":targets,"context":"same"}
    def request(stage,payload,body):
        return {"stage":stage,"messages":[{"role":"user","content":json.dumps(payload)}],
                "response":reply({"reviews":body})["choices"]}
    def state(ids,stage="proposal_recovery",**changes):
        first=request("proposal",payload,[{"utterance_id":u,"corrected_text":"" if u=="b" else u.upper(),"reason":"r"}
                                          for u in ("a","b","c")])
        keys={f"r{i+1:02d}":u for i,u in enumerate(ids)}
        retry=request(stage,{**payload,"response_keys":keys,**changes},
                      {k:{"corrected_text":"new "+u,"reason":"r"} for k,u in keys.items()})
        return {"proposal_request_sha256":digest(first),"requests":{digest(first):first,digest(retry):retry},
                "proposal_row_recovery":{"request_sha256":digest(retry),"target_ids":list(ids)}}
    groups=[["a","b"],["c"]]
    good=_initial_proposals(state(["a","b"]),targets,groups=groups)
    assert {u:x["corrected_text"] for u,x in good.items()}=={"a":"new a","b":"new b","c":"C"}
    for forged in (state(["b"]),state(["a","b","c"]),state(["a","b"],stage="proposal"),
                   state(["a","b"],context="other")):
        with pytest.raises(ValueError,match="row recovery mismatch"):
            _initial_proposals(forged,targets,groups=groups)
    # A retry whose content no longer matches its own identity is not evidence.
    altered=state(["a","b"])
    retry=altered["requests"][altered["proposal_row_recovery"]["request_sha256"]]
    retry["response"][0]["message"]["content"]=retry["response"][0]["message"]["content"].replace("new b","other b")
    with pytest.raises(ValueError,match="row recovery mismatch"):
        _initial_proposals(altered,targets,groups=groups)
    # Even without group membership, a rejected row must be covered.
    with pytest.raises(ValueError,match="row recovery mismatch"):
        _initial_proposals(state(["a"]),targets)


def test_row_isolation_never_hides_identity_defects():
    from nvidia_transcribe.translation_review import _native_proposals, ProposalDecisionError
    targets=[{"utterance_id":u,"machine_translation":u} for u in ("a","b")]
    good={"corrected_text":"x","reason":"r"}
    bad={"corrected_text":"","reason":"r"}
    for values,reason in (
            ([{"utterance_id":"a",**bad},{"utterance_id":"a",**good},{"utterance_id":"b",**good}],"duplicate_proposal_id"),
            ([{"utterance_id":"a",**good},{"utterance_id":"a",**bad},{"utterance_id":"b",**good}],"duplicate_proposal_id"),
            ([{"utterance_id":"a",**bad}],"missing_proposal_ids"),
            ([{"utterance_id":"a",**good},{"utterance_id":"z",**bad}],"unexpected_proposal_id"),
            ([{"utterance_id":"a",**good},bad],"invalid_proposal_shape")):
        with pytest.raises(ProposalDecisionError,match=reason):
            _native_proposals(reply({"reviews":values}),targets,rejected={})
    rejected={}
    kept=_native_proposals(reply({"reviews":[{"utterance_id":"a",**good},{"utterance_id":"b",**bad}]}),
                           targets,rejected=rejected)
    assert list(kept)==["a"] and rejected=={"b":"invalid_proposal_text:1"}


def test_zero_budget_uses_text_only_schema_and_resumes(tmp_path):
    rows=[row(0,"甲。","A.")]
    class DisabledModel(NominationModel):
        def complete(self,*,messages,**kw):
            p=json.loads(messages[-1]["content"])
            if "target_utterances" in p:
                schema=kw["response_format"]["schema"]["properties"]["reviews"]
                items=schema["properties"]["r01"] if "response_keys" in p else schema["items"]
                assert items["properties"]["evidence_request"]["properties"]["kind"]["enum"]==["none"]
                assert "Acquisition is disabled" in messages[0]["content"]
            return super().complete(messages=messages,**kw)
    def propose(t,p):
        return {"corrected_text":"A.","evidence_request":evidence_request(rows[0]["id"])}
    p=Provider()
    cp=tmp_path/"progress.json"
    cfg=config(max_evidence_requests_per_batch=0)
    out,report=run(rows,DisabledModel(propose),cfg=cfg,evidence_provider=p,checkpoint_path=cp)
    assert report["status"]=="completed" and report["api_calls"]==1
    assert report["proposal_recoveries"]==[]
    assert report["evidence_request_admissions"][0]["outcome"]=="withdrawn"
    assert report["evidence_assessments"][0]["kind"]=="none"
    assert report["supplementary_proposal_errors"]==[] and p.requests==[]
    assert report["review_execution"]["provider_requests"]==0
    again,receipt=run(rows,Model(lambda t,p:pytest.fail("regenerated text-only proposal")),
        cfg=cfg,evidence_provider=Provider(),checkpoint_path=cp)
    assert again==out and receipt["api_calls"]==0 and receipt["cache_hits"]==1


@pytest.mark.parametrize("kind,status,end,available,visual,acoustic",[
    ("visual","media_unavailable",2,False,True,True),
    ("visual","reference_untimed",2,True,True,True),
    ("visual","visual_resource_unavailable",2,True,False,True),
    ("acoustic","acoustic_resource_unavailable",2,True,True,False),
    ("acoustic","reference_exceeds_acoustic_budget",40,True,True,True),
])
def test_permanent_evidence_limitation_completes_and_reuses_receipt(
        tmp_path,monkeypatch,kind,status,end,available,visual,acoustic):
    from nvidia_transcribe import review_evidence
    media=tmp_path/"media.mkv"
    media.write_bytes(b"authenticated test media")
    rows=[row(0,"甲。","A.",start=1,end=end)]
    if status=="reference_untimed":
        rows[0]["source_start"]=rows[0]["source_end"]=None
    registry=load_model_resources(environ={})
    review=registry.resolve("translation_review")
    def forbidden(*a,**kw):
        pytest.fail("terminal limitation must not invoke media or model acquisition")
    monkeypatch.setattr(review_evidence.subprocess,"run",forbidden)
    monkeypatch.setattr(review_evidence,"extract_wav_segment",forbidden)
    monkeypatch.setattr(review_evidence,"process_moss_media",forbidden)
    def provider():
        return ReviewEvidenceProvider(media_path=media if available else None,
            contract={"utterances":rows,"source":{"content_sha256":hashlib.sha256(media.read_bytes()).hexdigest(),
                "selected_audio_stream":0},"native_dialogue":{"decoded_duration_s":60},"source_language":"zh"},
            lifecycle=None,review_resource=review,visual_resource=review if visual else None,
            acoustic_resource=registry.resolve("asr") if acoustic else None,review_client=None)
    def propose(t,p):
        assert "supplementary_observations" not in p
        return {"corrected_text":"Text-supported A.","evidence_request":evidence_request(rows[0]["id"],kind)}
    def compare(p,kw):
        assert p["supplementary_observations"][0]["status"]==status
        return decisions(p,"original")
    cp=tmp_path/"progress.json"
    out,report=run(rows,Model(propose,compare),evidence_provider=provider(),checkpoint_path=cp)
    assert report["status"]=="completed" and report["api_calls"]==2
    assert report["supplementary_evidence_unresolved_count"]==1
    assert report["supplementary_proposal_errors"]==[]
    assert report["supplementary_evidence"][0]["status"]==status
    assert out[0]["translated_text"]=="A."
    p2=provider()
    again,receipt=run(rows,Model(lambda t,p:pytest.fail("unexpected proposal")),
        evidence_provider=p2,checkpoint_path=cp)
    assert again==out and receipt["api_calls"]==0 and receipt["cache_hits"]==1
    assert receipt["review_execution"]["provider_requests"]==0
    assert receipt["review_execution"]["checkpoint_acquisition_reuses"]==0


def test_retryable_acquisition_failure_resolves_only_pending_unit(tmp_path):
    rows=[row(0,"甲。","A."),row(1,"乙。","B."),row(2,"丙。","C.")]
    a,b,c=[r["id"] for r in rows]
    class TransientProvider(Provider):
        def collect(self,uid,request):
            obs=super().collect(uid,request)
            if uid==b:
                obs["status"]="acquisition_failed"
            return obs
    def propose(t,p):
        uid=t["utterance_id"]
        if "supplementary_observations" in p:
            return {"corrected_text":"Refined "+uid}
        if uid in (a,b):
            return {"corrected_text":"Proposed "+uid,"evidence_request":evidence_request(uid)}
        return {"corrected_text":"Revised C."}
    cfg=config(max_evidence_requests_per_batch=3)
    cp=tmp_path/"progress.json"
    first=TransientProvider()
    old,report=run(rows,Model(propose),cfg=cfg,evidence_provider=first,checkpoint_path=cp)
    assert report["status"]=="completed_with_deferred_evidence"
    assert report["supplementary_proposal_errors"]==[{"target_id":b,"reason":"unresolved_evidence_acquisition"}]
    assert old[1]["translation_review_evidence"]["status"]=="acquisition_failed"
    assert old[1]["translated_text"]=="B."
    p2=Provider()
    second=Model(propose)
    final,receipt=run(rows,second,cfg=cfg,evidence_provider=p2,checkpoint_path=cp)
    assert receipt["status"]=="completed" and receipt["cache_hits"]==2
    assert receipt["api_calls"]==2 and receipt["review_execution"]["checkpoint_acquisition_reuses"]==1
    assert [uid for uid,_ in p2.requests]==[b]
    assert final[0]==old[0] and final[2]==old[2]
    assert final[1]["translated_text"]=="Refined "+b
    assert [t["utterance_id"] for t in second.calls[0]["target_utterances"]]==[b]
    assert ids(second.calls[1])==[b]


def test_invalid_legacy_checkpoint_nomination_fails_closed(tmp_path):
    rows=[row(0,"甲。","A.")]
    uid=rows[0]["id"]
    cp=tmp_path/"progress.json"
    p=Provider()
    def propose(t,payload):
        return {"corrected_text":"A.",**({} if "supplementary_observations" in payload else
            {"evidence_request":evidence_request(uid)})}
    _,report=run(rows,Model(propose),evidence_provider=p,checkpoint_path=cp)
    assert report["status"]=="completed"
    # Emulate a structurally valid pre-fix checkpoint with an invalid
    # admitted nomination, including coherent request and envelope digests.
    doc=json.loads(cp.read_text())
    wrapped=next(iter(doc["records"].values()))
    record=wrapped["record"]
    item=record["entries"][uid]
    ref=record["proposal_request_sha256"]
    receipt=record["requests"].pop(ref)
    response=json.loads(receipt["response"][0]["message"]["content"])
    response["reviews"][0]["evidence_request"]["reference_id"]="missing"
    receipt["response"][0]["message"]["content"]=json.dumps(response)
    ref=digest(receipt)
    record["requests"][ref]=receipt
    record["proposal_request_sha256"]=ref
    item["evidence_request"]["reference_id"]="missing"
    wrapped["sha256"]=digest(record)
    cp.write_text(json.dumps(doc))
    p2=Provider()
    _,report=run(rows,Model(lambda t,p:pytest.fail("invalid checkpoint must fail visibly")),
        evidence_provider=p2,checkpoint_path=cp)
    assert report["status"]=="completed_with_errors"
    assert any("unknown_evidence_reference" in e for e in report["errors"])
    assert p2.requests==[] and report["supplementary_proposal_errors"]==[]


def visual_fixture(tmp_path, monkeypatch, rows, client):
    """Real provider with only frame extraction and model transport replaced."""
    from nvidia_transcribe import review_evidence
    media = tmp_path / "visual-fixture.mkv"
    media.write_bytes(b"authenticated fixture media")
    resource = load_model_resources(environ={}).resolve("translation_review")
    monkeypatch.setattr(review_evidence,"visual_stream_index",lambda path, **kw: 0)
    monkeypatch.setattr(review_evidence.subprocess, "run",
        lambda *a, **kw: SimpleNamespace(stdout=b"\xff\xd8\xfftest-frame"))
    return ReviewEvidenceProvider(media_path=media,
        contract={"utterances":rows,
            "source":{"content_sha256":hashlib.sha256(media.read_bytes()).hexdigest()},
            "native_dialogue":{"decoded_duration_s":60},"source_language":"zh"},
        lifecycle=None,review_resource=resource,visual_resource=resource,
        acoustic_resource=None,review_client=client)


def caption_only_body():
    return {"observations":[], "visible_text":[{
        "frame_ids":["frame-2"], "literal_text":"杯子", "text_kind":"dialogue_caption",
        "language":"zh", "uncertainty":""}]}


class FixtureVision:
    def __init__(self, body=None, error=None):
        self.body = body
        self.error = error
        self.calls = []
    def complete(self, **kw):
        self.calls.append(kw)
        if self.error is not None:
            raise self.error
        return reply(self.body)
    def close(self):
        pytest.fail("shared visual resource must not switch")


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422, 408, 429, 500, 503, None])
def test_visual_http_failure_respects_shared_retry_policy(tmp_path, monkeypatch, status):
    import httpx
    from nvidia_transcribe.review_execution import retryable_review_transport
    rows = [row(0,"杯子。","Cup.",start=1,end=2),
            row(1,"走吧。","Go.",start=20,end=21)]
    uid = rows[0]["id"]
    request = httpx.Request("POST","http://127.0.0.1:8001/v1/messages")
    error = (httpx.HTTPStatusError("fixture status",request=request,
                response=httpx.Response(status,request=request))
             if status is not None else httpx.ReadTimeout("fixture timeout",request=request))
    retryable = status in (408,429,500,503,None)
    assert retryable_review_transport(error) is retryable
    vision = FixtureVision(error=error)
    provider = visual_fixture(tmp_path,monkeypatch,rows,vision)
    def propose(t,p):
        if t["utterance_id"] != uid:
            return {"corrected_text":"Let's go."}
        if "supplementary_observations" in p:
            caption, = p["supplementary_observations"][0]["visible_text"]
            return {"corrected_text":"The cup.","caption_evidence_ids":[caption["caption_id"]]}
        return {"corrected_text":"The object.","evidence_request":{
            **evidence_request(uid),"focus":"text"}}
    cp = tmp_path/"progress.json"
    cfg = config(batch_size=1)
    old,report = run(rows,Model(propose),cfg=cfg,evidence_provider=provider,checkpoint_path=cp)
    assert len(vision.calls)==1 and provider.cache=={}
    assert old[0]["translated_text"]=="Cup."
    assert old[1]["translated_text"]=="Let's go."
    if retryable:
        assert report["status"]=="completed_with_deferred_evidence"
        assert report["errors"]==[]
        assert old[0]["translation_review_evidence"]["status"]=="acquisition_failed"
        assert old[0]["translation_review_evidence"].get("http_status")==status
        assert report["supplementary_proposal_errors"]==[
            {"target_id":uid,"reason":"unresolved_evidence_acquisition"}]
    else:
        assert report["status"]=="completed_with_errors"
        assert any("HTTPStatusError" in reason for reason in report["errors"])
        assert report["supplementary_proposal_errors"]==[]
        assert old[0]["translation_review_status"]=="review_error_preserved_machine_translation"
        assert "translation_review_evidence" not in old[0]
        record=next(w["record"] for w in json.loads(cp.read_text())["records"].values()
                    if uid in (w["record"]["entries"] or {}))
        assert "supplementary_observation" not in record["entries"][uid]
    # Corrected endpoint (or recovered transient service) can finish the
    # admitted proposal; no successful downstream work is reopened.
    next_vision = FixtureVision(caption_only_body())
    next_provider = visual_fixture(tmp_path,monkeypatch,rows,next_vision)
    model=Model(propose)
    new,receipt=run(rows,model,cfg=cfg,evidence_provider=next_provider,checkpoint_path=cp)
    assert receipt["status"]=="completed" and receipt["cache_hits"]==1
    assert receipt["api_calls"]==2 and len(next_vision.calls)==1
    assert new[1]==old[1] and new[0]["translated_text"]=="The cup."
    assert len(model.calls[0]["target_utterances"])==1
    assert "supplementary_observations" in model.calls[0]
    assert ids(model.calls[1])==[uid]


def test_caption_only_real_provider_refinement_and_durable_reuse(tmp_path,monkeypatch):
    rows=[row(0,"大人打不过。","The adults cannot win.",start=1,end=2)]
    uid=rows[0]["id"]
    body=caption_only_body()
    body["visible_text"][0]["literal_text"]="打又打不过"
    vision=FixtureVision(body)
    provider=visual_fixture(tmp_path,monkeypatch,rows,vision)
    def propose(t,p):
        if "supplementary_observations" in p:
            obs,=p["supplementary_observations"]
            assert obs["observations"]==[]
            caption,=obs["visible_text"]
            assert caption["related_occurrence_ids"]==[uid]
            assert caption["source_language_match"] is True
            return {"corrected_text":"I can't even beat him.","caption_evidence_ids":[caption["caption_id"]]}
        return {"corrected_text":"My lord cannot win.","evidence_request":{
            **evidence_request(uid),"focus":"text"}}
    def compare(p,kw):
        obs,=p["supplementary_observations"]
        caption,=obs["visible_text"]
        assert p["caption_interpretations"][0]["caption_ids"]==[caption["caption_id"]]
        assert p["caption_interpretations"][0]["literal_captions"]==[{
            "caption_id":caption["caption_id"],"literal_text":"打又打不过","uncertainty":""}]
        assert obs["observations"]==[]
        return decisions(p)
    cp=tmp_path/"progress.json"
    out,report=run(rows,Model(propose,compare),evidence_provider=provider,checkpoint_path=cp)
    assert report["status"]=="completed" and report["api_calls"]==3
    assert out[0]["source_text"]==rows[0]["source_text"]
    assert out[0]["machine_translated_text"]==rows[0]["machine_translated_text"]
    assert out[0]["translated_text"]=="I can't even beat him."
    obs=out[0]["translation_review_evidence"]
    assert obs["status"]=="observed" and obs["observations"]==[]
    assert report["scene_observations"]==[]
    caption,=obs["visible_text"]
    assert caption["frame_sha256"]==[obs["frames"][1]["sha256"]]
    assert caption["reference_occurrence_id"]==uid
    assert caption["independently_confirmed"] is False
    assert obs["visual_stream"]=={"selector":"0:V:0","container_index":0}
    assert obs["observation_sha256"]==digest({k:obs[k] for k in ("frames","observations","visible_text","focus","visual_stream")})
    assert out[0]["translation_review_caption_interpretation"]["status"]=="selected_interpretation"
    assert provider.collect(uid,obs["request"])==obs and len(vision.calls)==1
    no_vision=FixtureVision(error=AssertionError("unexpected vision inference"))
    p2=visual_fixture(tmp_path,monkeypatch,rows,no_vision)
    again,receipt=run(rows,Model(lambda t,p:pytest.fail("unexpected text inference")),
        evidence_provider=p2,checkpoint_path=cp)
    assert again==out and receipt["api_calls"]==0 and receipt["cache_hits"]==1
    assert receipt["review_execution"]["checkpoint_acquisition_reuses"]==1
    assert receipt["review_execution"]["provider_requests"]==0
    assert p2.collect(uid,obs["request"])==obs and no_vision.calls==[]


@pytest.mark.parametrize("case",["both_empty","bad_scene","bad_caption","blank_caption",
    "wrong_collection_type","too_many_scenes","too_many_captions"])
def test_visual_collections_reject_empty_or_malformed_evidence(tmp_path,monkeypatch,case):
    rows=[row(0,"杯子。","Cup.",start=1,end=2)]
    uid=rows[0]["id"]
    body=caption_only_body()
    scene={"frame_ids":["frame-2"],"category":"environment","description":"A cup.",
           "interpretation":"","uncertainty":""}
    if case=="both_empty":
        body["visible_text"]=[]
    elif case=="bad_scene":
        body["observations"]=[{**scene,"frame_ids":["forged"]}]
    elif case=="bad_caption":
        body["observations"]=[scene]
        body["visible_text"][0]["frame_ids"]=["forged"]
    elif case=="blank_caption":
        body["visible_text"][0]["literal_text"]=" "
    elif case=="wrong_collection_type":
        body["observations"]={}
    elif case=="too_many_scenes":
        body["observations"]=[scene]*13
    else:
        body["visible_text"]*=17
    vision=FixtureVision(body)
    provider=visual_fixture(tmp_path,monkeypatch,rows,vision)
    request={k:v for k,v in evidence_request(uid).items() if k!="reason"}
    request["focus"]="text"
    obs=provider.collect(uid,request)
    assert obs["status"]=="acquisition_failed"
    assert obs["error_type"]=="ValueError"
    assert "observation_sha256" not in obs and provider.cache=={}
    assert len(vision.calls)==1


def audio_only_fixture(tmp_path, rows, client, *, acoustic=False):
    """Real PCM audio, deliberately given a video-looking filename."""
    import wave
    media = tmp_path / "audio-only.mkv"
    with wave.open(str(media), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\0\0" * 16000 * 24)
    registry = load_model_resources(environ={})
    review = registry.resolve("translation_review")
    return ReviewEvidenceProvider(media_path=media,
        contract={"utterances":rows,
                  "source":{"content_sha256":hashlib.sha256(media.read_bytes()).hexdigest(),
                            "selected_audio_stream":0},
                  "native_dialogue":{"decoded_duration_s":24},"source_language":"zh"},
        lifecycle=None, review_resource=review, visual_resource=review,
        acoustic_resource=registry.resolve("asr") if acoustic else None,
        review_client=client)


def test_audio_only_visual_limitation_finishes_admitted_proposal_and_reuses(tmp_path, monkeypatch):
    """The old failed acquisition remains resumable with its original identity."""
    import subprocess
    from nvidia_transcribe import review_evidence
    rows = [row(0,"甲。","A.",start=1,end=2),
            row(1,"乙。","B.",start=10,end=11)]
    uid, neighbor = [r["id"] for r in rows]
    cp = tmp_path/"progress.json"
    vision = FixtureVision(error=AssertionError("no visual inference on audio"))
    first = audio_only_fixture(tmp_path, rows, vision)
    def propose(t,p):
        if t["utterance_id"] == neighbor:
            return {"corrected_text":"Improved B."}
        assert "supplementary_observations" not in p
        return {"corrected_text":"Improved A.","evidence_request":evidence_request(uid)}
    def fail_frame(cmd, **kw):
        assert cmd[0] == "ffmpeg"
        raise subprocess.CalledProcessError(1, cmd)
    # Reproduce the old generic frame-extraction failure in the real review
    # state machine, retaining the admitted proposal and completed neighbor.
    with monkeypatch.context() as old:
        old.setattr(review_evidence,"visual_stream_index",lambda path, **kw: 0)
        old.setattr(review_evidence.subprocess,"run",fail_frame)
        previous,report=run(rows,Model(propose),cfg=config(batch_size=1),
            evidence_provider=first,checkpoint_path=cp)
    assert report["status"]=="completed_with_deferred_evidence"
    assert previous[0]["translated_text"]=="A."
    assert previous[0]["translation_review_evidence"]["status"]=="acquisition_failed"
    assert previous[1]["translated_text"]=="Improved B."
    before=json.loads(cp.read_text())
    second=audio_only_fixture(tmp_path,rows,vision)
    assert second.identity==first.identity
    native_run=subprocess.run
    def probe_only(cmd,*args,**kw):
        assert cmd[0]=="ffprobe", "impossible visual acquisition retried"
        return native_run(cmd,*args,**kw)
    monkeypatch.setattr(review_evidence.subprocess,"run",probe_only)
    def compare(p,kw):
        assert ids(p)==[uid]
        obs,=p["supplementary_observations"]
        assert obs["status"]=="visual_media_unavailable"
        assert "observations" not in obs and "observation_sha256" not in obs
        return decisions(p)
    model=Model(lambda t,p:pytest.fail("admitted proposal regenerated"),compare)
    final,receipt=run(rows,model,cfg=config(batch_size=1),
        evidence_provider=second,checkpoint_path=cp)
    assert receipt["status"]=="completed" and receipt["api_calls"]==1
    assert receipt["cache_hits"]==1 and receipt["supplementary_proposal_errors"]==[]
    assert receipt["supplementary_evidence_unresolved_count"]==1
    assert final[0]["translated_text"]=="Improved A."
    assert final[0]["machine_translated_text"]=="A."
    assert final[0]["source_text"]==rows[0]["source_text"]
    assert final[1]==previous[1]
    after=json.loads(cp.read_text())
    for key,wrapper in before["records"].items():
        record=wrapper["record"]
        newer=after["records"][key]["record"]
        assert newer["snapshot"]==record["snapshot"]
        assert all(newer["requests"].get(ref)==value for ref,value in record["requests"].items())
    third=audio_only_fixture(tmp_path,rows,vision)
    monkeypatch.setattr(review_evidence,"visual_stream_index",
        lambda path, **kw:pytest.fail("completed terminal limitation probed again"))
    again,done=run(rows,Model(lambda t,p:pytest.fail("unexpected proposal")),
        cfg=config(batch_size=1),evidence_provider=third,checkpoint_path=cp)
    assert again==final and done["api_calls"]==0 and done["cache_hits"]==2
    assert done["review_execution"]["provider_requests"]==0 and vision.calls==[]


def test_audio_only_acoustic_remains_available(tmp_path,monkeypatch):
    from nvidia_transcribe import review_evidence
    rows=[row(0,"甲。","A.",start=4,end=5)]
    uid=rows[0]["id"]
    events=[]
    class Review:
        def close(self):
            events.append("released")
    provider=audio_only_fixture(tmp_path,rows,Review(),acoustic=True)
    visual={k:v for k,v in evidence_request(uid).items() if k!="reason"}
    assert provider.collect(uid,visual)["status"]=="visual_media_unavailable"
    def recognize(path,**kw):
        assert kw["audio_stream_index"]==0 and path.is_file()
        events.append("recognized")
        return {"contract":{"utterances":[row(0,"乙","B",start=1,end=2)],
                "model_provenance":{"adapter":"moss_events"},
                "native_dialogue":{"event_count":1}}}
    monkeypatch.setattr(review_evidence,"process_moss_media",recognize)
    req={k:v for k,v in evidence_request(uid,"acoustic").items() if k!="reason"}
    result=provider.collect(uid,req)
    assert result["status"]=="observed" and result["kind"]=="acoustic"
    assert result["observations"][0]["absolute_interval"]==[3,4]
    assert events==["released","recognized"]


@pytest.mark.parametrize("raw", ["{}", "null", "not-json", '{"streams":null}',
    '{"streams":[{}]}', '{"streams":[{"index":0,"codec_type":"audio"}]}'])
def test_visual_probe_invalid_metadata_is_not_terminal(tmp_path,monkeypatch,raw):
    from nvidia_transcribe import media
    rows=[row(0,"甲。","A.",start=1,end=2)]
    provider=audio_only_fixture(tmp_path,rows,FixtureVision(error=AssertionError("no inference")))
    request={k:v for k,v in evidence_request(rows[0]["id"]).items() if k!="reason"}
    with monkeypatch.context() as bad:
        bad.setattr(media.subprocess,"check_output",lambda *a,**kw:raw)
        result=provider.collect(rows[0]["id"],request)
        assert result["status"]=="acquisition_failed"
        assert result["error_type"]=="MediaInspectionError"
        assert provider.cache=={}
    # A later successful probe may establish the actual immutable absence.
    assert provider.collect(rows[0]["id"],request)["status"]=="visual_media_unavailable"


@pytest.mark.parametrize("failure",["missing","timeout","nonzero"])
def test_visual_probe_execution_failure_is_retryable(tmp_path,monkeypatch,failure):
    import subprocess
    from nvidia_transcribe import media
    rows=[row(0,"甲。","A.",start=1,end=2)]
    provider=audio_only_fixture(tmp_path,rows,FixtureVision(error=AssertionError("no inference")))
    request={k:v for k,v in evidence_request(rows[0]["id"]).items() if k!="reason"}
    def fail(cmd,**kw):
        if failure=="missing":
            raise FileNotFoundError("ffprobe")
        if failure=="timeout":
            raise subprocess.TimeoutExpired(cmd,30)
        raise subprocess.CalledProcessError(1,cmd)
    with monkeypatch.context() as bad:
        bad.setattr(media.subprocess,"check_output",fail)
        assert provider.collect(rows[0]["id"],request)["status"]=="acquisition_failed"
    assert provider.collect(rows[0]["id"],request)["status"]=="visual_media_unavailable"


def test_real_video_probe_and_transient_frame_failure_recover(tmp_path,monkeypatch):
    import subprocess
    from nvidia_transcribe import review_evidence
    # Small synthetic audiovisual file; filename is deliberately not a media hint.
    media=tmp_path/"video.bin"
    subprocess.run(["ffmpeg","-nostdin","-v","error","-f","lavfi","-i",
        "color=c=black:s=32x32:r=10:d=4","-f","lavfi","-i",
        "anullsrc=r=16000:cl=mono","-t","4","-c:v","ffv1","-c:a","pcm_s16le",
        "-f","matroska",str(media)],check=True,capture_output=True,timeout=30)
    rows=[row(0,"甲。","A.",start=1,end=2)]
    uid=rows[0]["id"]
    resource=load_model_resources(environ={}).resolve("translation_review")
    vision=FixtureVision(caption_only_body())
    provider=ReviewEvidenceProvider(media_path=media,
        contract={"utterances":rows,"source":{"content_sha256":hashlib.sha256(media.read_bytes()).hexdigest()},
                  "native_dialogue":{"decoded_duration_s":4},"source_language":"zh"},
        lifecycle=None,review_resource=resource,visual_resource=resource,
        acoustic_resource=None,review_client=vision)
    request={k:v for k,v in evidence_request(uid).items() if k!="reason"}
    native_run=subprocess.run
    def fail_frame(cmd,*a,**kw):
        if cmd[0]=="ffmpeg":
            assert "0:V:0" in cmd
            raise subprocess.CalledProcessError(1,cmd)
        return native_run(cmd,*a,**kw)
    with monkeypatch.context() as bad:
        bad.setattr(review_evidence.subprocess,"run",fail_frame)
        assert provider.collect(uid,request)["status"]=="acquisition_failed"
    def real_frame(cmd,*a,**kw):
        assert cmd[0]=="ffmpeg" and "0:V:0" in cmd
        return native_run(cmd,*a,**kw)
    monkeypatch.setattr(review_evidence.subprocess,"run",real_frame)
    obs=provider.collect(uid,request)
    assert obs["status"]=="observed" and len(vision.calls)==1
    assert provider.collect(uid,request)==obs and len(vision.calls)==1


def test_attached_cover_art_does_not_supply_visual_observations(tmp_path,monkeypatch):
    import subprocess
    from nvidia_transcribe import review_evidence
    from nvidia_transcribe.media import visual_stream_index
    media=tmp_path/"cover.flac"
    subprocess.run(["ffmpeg","-nostdin","-v","error","-f","lavfi","-i",
        "anullsrc=r=16000:cl=mono","-f","lavfi","-i",
        "color=c=black:s=32x32:r=1","-t","4","-map","0:a","-map","1:v",
        "-c:a","flac","-c:v","mjpeg","-frames:v","1","-disposition:v","attached_pic",
        str(media)],check=True,capture_output=True,timeout=30)
    # Prove the fixture actually has an ordinary v stream (its cover image).
    video=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams",
        "v:0","-show_entries","stream=index,codec_type","-of","json",str(media)],text=True))
    assert len(video["streams"])==1
    assert visual_stream_index(media) is None
    rows=[row(0,"甲。","A.",start=0.1,end=0.5)]
    resource=load_model_resources(environ={}).resolve("translation_review")
    vision=FixtureVision(error=AssertionError("cover art must not become scene evidence"))
    provider=ReviewEvidenceProvider(media_path=media,
        contract={"utterances":rows,"source":{"content_sha256":hashlib.sha256(media.read_bytes()).hexdigest()},
                  "native_dialogue":{"decoded_duration_s":4},"source_language":"zh"},
        lifecycle=None,review_resource=resource,visual_resource=resource,
        acoustic_resource=None,review_client=vision)
    native_run=subprocess.run
    probes=[]
    def probe_only(cmd,*a,**kw):
        assert cmd[0]=="ffprobe"
        probes.append(cmd)
        return native_run(cmd,*a,**kw)
    monkeypatch.setattr(review_evidence.subprocess,"run",probe_only)
    request={k:v for k,v in evidence_request(rows[0]["id"]).items() if k!="reason"}
    first=provider.collect(rows[0]["id"],request)
    assert first["status"]=="visual_media_unavailable"
    assert provider.collect(rows[0]["id"],request)==first
    assert len(probes)==1 and vision.calls==[] and provider.cache=={}


@pytest.mark.parametrize("case", ["legacy_no_video","legacy_different_stream",
    "legacy_equivalent","legacy_probe_failure","current_different_legacy",
    "current_index_mismatch","current_digest_mismatch"])
def test_visual_checkpoint_stream_admission_precedes_all_dependent_batches(tmp_path,monkeypatch,case):
    """Exercise complete review, including a later frozen dependent context."""
    from nvidia_transcribe import review_evidence
    from nvidia_transcribe.media import MediaInspectionError
    rows=[row(0,"拿那个。","Take that.",start=1,end=2),
          row(1,"放那里。","Put it there.",start=4,end=5)]
    a,b=[r["id"] for r in rows]
    scene={"observations":[{"frame_ids":["frame-2"],"category":"interactions",
           "description":"A child points at a cup.","interpretation":"Cup is the object.",
           "uncertainty":"No speech attribution."}],"visible_text":[]}
    original=visual_fixture(tmp_path,monkeypatch,rows,FixtureVision(scene))
    legacy=case.startswith("legacy")
    if legacy:
        # Emulate the historical receipt format at acquisition, before the
        # actual review state machine stores proposals, snapshots and requests.
        acquire=original._visual
        def historical(*args,**kw):
            obs=acquire(*args,**kw)
            obs.pop("visual_stream")
            obs["observation_sha256"]=digest({k:obs[k] for k in
                ("frames","observations","visible_text","focus")})
            return obs
        monkeypatch.setattr(original,"_visual",historical)
    def propose(t,p):
        if t["utterance_id"]==a:
            if "supplementary_observations" in p:
                return {"corrected_text":"Take the cup."}
            return {"corrected_text":"Take that.","evidence_request":evidence_request(a)}
        prior,=p["advisory_scene_observations"]
        assert prior["description"]=="A child points at a cup."
        return {"corrected_text":"Put the cup there."}
    cp=tmp_path/"progress.json"
    cfg=config(batch_size=1)
    out,report=run(rows,Model(propose),cfg=cfg,evidence_provider=original,checkpoint_path=cp)
    assert report["status"]=="completed" and out[0]["translated_text"]=="Take the cup."
    assert out[1]["translated_text"]=="Put the cup there."
    before=json.loads(cp.read_text())
    records=[w["record"] for w in before["records"].values()]
    assert len(records)==2
    assert any(rec["snapshot"]["scene_observations"] for rec in records)
    assert out[0]["translation_review_evidence"]["status"]=="observed"
    # The current receipt digest must bind stream selection, including a
    # provenance-only mutation with an otherwise valid outer wrapper.
    if case=="current_digest_mismatch":
        for wrapper in before["records"].values():
            for item in (wrapper["record"]["entries"] or {}).values():
                obs=item.get("supplementary_observation")
                if obs:
                    obs["visual_stream"]["container_index"]=2
            wrapper["sha256"]=digest(wrapper["record"])
        cp.write_text(json.dumps(before))
    saved=cp.read_bytes()
    no_vision=FixtureVision(error=AssertionError("unexpected visual inference"))
    current=visual_fixture(tmp_path,monkeypatch,rows,no_vision)
    probes=[]
    def stream(path,*,legacy=False):
        probes.append(legacy)
        if case=="legacy_probe_failure" and legacy:
            raise MediaInspectionError("probe unavailable")
        if case=="legacy_no_video":
            return 0 if legacy else None
        if case=="legacy_different_stream":
            return 0 if legacy else 1
        if case=="current_different_legacy":
            return 2 if legacy else 0
        if case=="current_index_mismatch":
            return 1
        return 0
    monkeypatch.setattr(review_evidence,"visual_stream_index",stream)
    no_text=Model(lambda t,p:pytest.fail("unexpected text inference"),
                  lambda p,k:pytest.fail("unexpected comparison"))
    if case in ("legacy_equivalent","current_different_legacy"):
        again,summary=run(rows,no_text,cfg=cfg,evidence_provider=current,checkpoint_path=cp)
        assert again==out and summary["status"]=="completed"
        assert summary["api_calls"]==0 and summary["cache_hits"]==2
        assert summary["review_execution"]["provider_requests"]==0
        assert probes==([False,True] if legacy else [False])
    else:
        error=MediaInspectionError if case=="legacy_probe_failure" else ValueError
        match="probe unavailable" if case=="legacy_probe_failure" else "use --fresh-translation"
        with pytest.raises(error,match=match):
            run(rows,no_text,cfg=cfg,evidence_provider=current,checkpoint_path=cp)
        assert current.cache=={}
    assert cp.read_bytes()==saved and no_text.calls==[] and no_vision.calls==[]


def test_regenerate_incompatible_visual_checkpoint_without_dependent_context(tmp_path,monkeypatch):
    from nvidia_transcribe import review_evidence
    rows=[row(0,"甲。","A.",start=1,end=2),row(1,"乙。","B.",start=4,end=5)]
    a,b=[r["id"] for r in rows]
    scene={"observations":[{"frame_ids":["frame-2"],"category":"environment",
           "description":"A cover image.","interpretation":"","uncertainty":""}],
           "visible_text":[]}
    provider=visual_fixture(tmp_path,monkeypatch,rows,FixtureVision(scene))
    cp=tmp_path/"progress.json"
    cfg=config(batch_size=1)
    def propose(t,p):
        if t["utterance_id"]==a:
            if "supplementary_observations" in p:
                return {"corrected_text":"Cover-derived A."}
            return {"corrected_text":"Text A.","evidence_request":evidence_request(a)}
        return {"corrected_text":"Cover-derived B."}
    _,report=run(rows,Model(propose),cfg=cfg,evidence_provider=provider,checkpoint_path=cp)
    assert report["status"]=="completed"
    clean=visual_fixture(tmp_path,monkeypatch,rows,FixtureVision(error=AssertionError("no video")))
    monkeypatch.setattr(review_evidence,"visual_stream_index",lambda path,**kw:None)
    with pytest.raises(ValueError,match="use --fresh-translation"):
        run(rows,Model(lambda t,p:pytest.fail("not admitted")),cfg=cfg,
            evidence_provider=clean,checkpoint_path=cp)
    def text_only(t,p):
        assert p["advisory_scene_observations"]==[]
        assert "supplementary_observations" not in p
        return {"corrected_text":"Text A." if t["utterance_id"]==a else "Text B.",
                **({"evidence_request":evidence_request(a)} if t["utterance_id"]==a else {})}
    out,summary=run(rows,Model(text_only),cfg=cfg,evidence_provider=clean,checkpoint_path=cp,resume=False)
    assert summary["status"]=="completed" and summary["cache_hits"]==0
    assert out[0]["translation_review_evidence"]["status"]=="visual_media_unavailable"
    assert [r["translated_text"] for r in out]==["Text A.","Text B."]
    assert summary["scene_observations"]==[]


def test_acoustic_speech_activity_focus_is_corrected_and_acquired_once(tmp_path):
    rows=[row(0,"甲。","A."),row(1,"乙。","B."),row(2,"丙。","C.")]
    a,b,c=[r["id"] for r in rows]
    originals={r["id"]:r["translated_text"] for r in rows}
    provider=Provider()

    class FocusModel(NominationModel):
        def complete(self,*,messages,**kw):
            payload=json.loads(messages[-1]["content"])
            if "target_utterances" in payload and "supplementary_observations" not in payload:
                schema=kw["response_format"]["schema"]["properties"]["reviews"]
                item=(next(iter(schema["properties"].values())) if "response_keys" in payload
                      else schema["items"])
                branches=item["properties"]["evidence_request"]["anyOf"]
                assert {(v["properties"]["kind"]["enum"][0],tuple(v["properties"]["focus"]["enum"]))
                        for v in branches}=={("none",("none",)),("acoustic",("none",)),
                            ("visual",("scene","speech_activity","interaction","text")),("visual",("caption",))}
                from nvidia_transcribe.caption_context import CAPTION_QUESTION
                caption=next(v for v in branches if v["properties"]["focus"]["enum"]==["caption"])
                assert caption["properties"]["question"]["enum"]==[CAPTION_QUESTION]
                assert "response_keys" not in payload
                assert "focus MUST be none" in messages[0]["content"]
            return super().complete(messages=messages,**kw)

    def propose(t,p):
        uid=t["utterance_id"]
        result={"corrected_text":originals[uid]}
        if uid==a and "supplementary_observations" not in p:
            req=evidence_request(a,"acoustic")
            req["focus"]="speech_activity"
            result["evidence_request"]=req
        return result

    cp=tmp_path/"progress.json"
    first=FocusModel(propose)
    out,report=run(rows,first,evidence_provider=provider,checkpoint_path=cp)
    assert report["status"]=="completed"
    assert report["subdivisions"]==report["proposal_recoveries"]==[]
    admission,=report["evidence_request_admissions"]
    assert admission["target_id"]==a and admission["outcome"]=="corrected"
    assert admission["submitted"]["focus"]=="speech_activity"
    assert [r["translated_text"] for r in out]==["A.","B.","C."]
    assert out[1]["translation_review_status"]==out[2]["translation_review_status"]=="unchanged"
    records=[w["record"] for w in json.loads(cp.read_text())["records"].values()]
    assert all(item["evidence_request"]["focus"]!="speech_activity"
               for rec in records for item in rec["entries"].values())
    # The admission survives the evidence revision of its row.
    assert any(rec["entries"][a].get("supplement_request_sha256") and
               rec["entries"][a]["evidence_request_admission"]["outcome"]=="corrected" for rec in records)
    assert len(provider.requests)==1 and provider.requests[0][1]["focus"]=="none"
    replay,summary=run(rows,Model(lambda t,p:pytest.fail("unexpected regenerated proposal")),
                       evidence_provider=Provider(),checkpoint_path=cp)
    assert replay==out and summary["api_calls"]==0


@pytest.mark.parametrize("persistent",[False,True])
@pytest.mark.parametrize("contradicted_shared_frame",[False,True])
@pytest.mark.parametrize("failure",["citation","native_exhaustion"])
def test_connected_caption_citation_recovery_uses_exact_owned_choices(
        tmp_path,monkeypatch,persistent,contradicted_shared_frame,failure):
    rows=[row(0,"拿","Take",start=1,end=2),row(1,"那个","that.",start=2.1,end=3),
          row(2,"好了。","All right.",start=10,end=11)]
    a,b,c=[r["id"] for r in rows]
    for group in connected_units.nominate(rows):
        record={**connected_units.request_record(group,[]),"joint_mt":"Take that.","joint_input_tokens":8}
        for r in group:
            r["translation_unit_candidate"]=deepcopy(record)
    assert connected_units.groups(rows)==[[0,1],[2]]
    body=caption_only_body()
    if contradicted_shared_frame:
        # The reference B's leading anchor lies in A, while frame-2
        # lies in B. Preserve the grouped record and original union.
        body["visible_text"][0]["frame_ids"]=["frame-1","frame-2"]
        body["caption_absent_frame_ids"]=["frame-1"]
    vision=FixtureVision(body)
    provider=visual_fixture(tmp_path,monkeypatch,rows,vision)

    def propose(t,p):
        uid=t["utterance_id"]
        if "supplementary_observations" in p:
            assert set(p["admissible_caption_ids"])=={a,b}
            assert p["admissible_caption_ids"][a]==[]
            cap,=p["admissible_caption_ids"][b]
            if contradicted_shared_frame:
                observation,=p["supplementary_observations"]
                caption,=observation["visible_text"]
                assert caption["related_occurrence_ids"]==[a,b]
                assert observation["caption_absent_frame_ids"]==["frame-1"]
                assert p["caption_literal_alternatives"][a]==[]
                assert [v["caption_id"] for v in p["caption_literal_alternatives"][b]]==[cap]
            return {"corrected_text":"Take" if uid==a else "the cup.",
                    "caption_evidence_ids":[cap] if uid==b or persistent or not first.recovering else []}
        if uid==b:
            return {"corrected_text":"that thing.","evidence_request":{**evidence_request(b),"focus":"text"}}
        return {"corrected_text":"Take" if uid==a else "All right."}

    class CaptionModel(Model):
        recovering=False
        def complete(self,*,messages,**kw):
            payload=json.loads(messages[-1]["content"])
            self.recovering="The previous response" in messages[0]["content"]
            if not self.recovering:
                if failure=="native_exhaustion" and "target_utterances" in payload and "supplementary_observations" in payload:
                    self.calls.append(payload)
                    response=exhausted()
                    # A plausible partial English/citation object is still
                    # not a complete response and must never be admitted.
                    response["choices"][0]["message"]["content"] = (
                        '{"reviews":[{"corrected_text":"the cup.","discourse_terms":['
                        + "\\r     "*1024)
                    return response
                return super().complete(messages=messages,**kw)
            self.calls.append(payload)
            assert "supplementary_observations" in payload
            guidance=messages[0]["content"]
            if failure=="native_exhaustion":
                assert "exhausted its output budget" in guidance
                assert "contained invalid caption citations" not in guidance
            else:
                assert "contained invalid caption citations" in guidance
            schema=kw["response_format"]["schema"]["properties"]["reviews"]
            targets={t["utterance_id"]:t for t in payload["target_utterances"]}
            assert set(payload["response_keys"].values())=={a,b}
            for key,uid in payload["response_keys"].items():
                cap_schema=schema["properties"][key]["properties"]["caption_evidence_ids"]
                assert cap_schema["maxItems"]==(0 if uid==a else 1)
                if uid==b:
                    assert cap_schema["items"]["enum"]==payload["admissible_caption_ids"][b]
            if failure=="native_exhaustion" and persistent:
                return exhausted()
            return reply({"reviews":{key:{"reason":"source evidence","discourse_terms":[],
                **self.propose(targets[uid],payload)} for key,uid in payload["response_keys"].items()}})

    cp=tmp_path/"progress.json"
    first=CaptionModel(propose)
    out,report=run(rows,first,evidence_provider=provider,checkpoint_path=cp)
    assert report["review_execution"]["evidence_proposal_recovery_requests"]==1
    assert len(vision.calls)==1
    assert out[2]["translated_text"]=="All right."
    records=[w["record"] for w in json.loads(cp.read_text())["records"].values()]
    requests=[q for rec in records for q in rec["requests"].values()]
    assert sum(q["stage"]=="evidence_proposal" for q in requests)==1
    assert sum(q["stage"]=="evidence_proposal_recovery" for q in requests)==1
    if failure=="native_exhaustion":
        original,=[q for q in requests if q["stage"]=="evidence_proposal"]
        assert original["response"][0]["finish_reason"]=="length"
        assert original["diagnostics"]["native_stop_reason"]=="max_tokens"
        if persistent:
            assert all(e["reason"]=="incomplete_supplemented_proposal"
                       for e in report["supplementary_proposal_errors"])
    if persistent:
        assert report["status"]=="completed_with_deferred_evidence"
        assert [r["translated_text"] for r in out[:2]]==["Take","that."]
        assert {e["target_id"] for e in report["supplementary_proposal_errors"]}=={a,b}
        assert all(not item.get("supplement_request_sha256")
                   for rec in records for uid,item in (rec["entries"] or {}).items() if uid in (a,b))
        def corrected(t,p):
            assert "supplementary_observations" in p
            uid=t["utterance_id"]
            return {"corrected_text":"Take" if uid==a else "the cup.",
                    "caption_evidence_ids":p["admissible_caption_ids"][uid]}
        no_vision=FixtureVision(error=AssertionError("acquisition should be reused"))
        again_provider=visual_fixture(tmp_path,monkeypatch,rows,no_vision)
        final,report=run(rows,Model(corrected),evidence_provider=again_provider,checkpoint_path=cp)
        assert report["status"]=="completed" and report["cache_hits"]==1
        assert not no_vision.calls
    else:
        assert report["status"]=="completed"
        final=out
    assert final[1]["translated_text"]=="the cup."
    assert final[0]["translation_unit"]==final[1]["translation_unit"]
    assert all(r["source_text"]==o["source_text"] and r["machine_translated_text"]==o["machine_translated_text"]
               for r,o in zip(final,rows))
    no_vision=FixtureVision(error=AssertionError("unexpected acquisition"))
    replay,report=run(rows,Model(lambda t,p:pytest.fail("unexpected text inference")),
        evidence_provider=visual_fixture(tmp_path,monkeypatch,rows,no_vision),checkpoint_path=cp)
    assert replay==final and report["api_calls"]==0 and not no_vision.calls


def structured_term(source, english, ref, *, kind="entity", sense="ruler", referent="local ruler",
                    alternative="", mentions=None):
    return {"source":source,"english":english,"reference_ids":[ref],"interpretation":{
        "kind":kind,"sense":sense,"referent":referent,"confidence":"supported",
        "basis":"Source exchange identifies the contextual role.",
        "source_alternative":alternative,"mentions":mentions or []}}


def test_structured_discourse_exact_anchors_distinct_senses_and_referents():
    from nvidia_transcribe.recording_context import relevant_terms
    a,b,c,d="a","b","c","d"
    targets={a:{"utterance_id":a,"source_text":"王来了"},b:{"utterance_id":b,"source_text":"君主到了"},
             c:{"utterance_id":c,"source_text":"王是姓氏"},d:{"utterance_id":d,"source_text":"他走了"}}
    alias={"source":"君主","reference_id":b,"relation":"alias"}
    term=structured_term("王","King",b,mentions=[alias])
    item={"corrected_text":"The King arrived.","discourse_terms":[term]}
    admitted=supported_terms(item,targets[a],targets)
    assert len(admitted)==1
    assert admitted[0]["interpretation"]["mentions"]==[alias]
    assert relevant_terms(admitted,[targets[b]])[0]["english"]=="King"
    forged=deepcopy(term); forged["interpretation"]["mentions"][0]["source"]="皇帝"
    assert not supported_terms({**item,"discourse_terms":[forged]},targets[a],targets)
    alternative=deepcopy(term); alternative["interpretation"]["source_alternative"]="国王"
    assert not supported_terms({**item,"discourse_terms":[alternative]},targets[a],targets)
    caption={"caption_id":"visible-a","source_language_match":True,"text_kind":"dialogue_caption",
             "literal_text":"国王来了","related_occurrence_ids":[a]}
    assert supported_terms({**item,"discourse_terms":[alternative],"caption_observations_used":[caption]},
                           targets[a],targets)[0]["caption_evidence_ids"]==["visible-a"]
    other=structured_term("王","King",c,sense="surname",referent="person surnamed Wang")
    other_term=supported_terms({**item,"discourse_terms":[other]},targets[a],targets)
    assert len(relevant_terms(admitted+other_term,[targets[c]]))==2
    pronoun=structured_term("他","they",a,kind="referent",
        mentions=[{"source":"王","reference_id":a,"relation":"context"}])
    note=supported_terms({"corrected_text":"They left.","discourse_terms":[pronoun]},targets[d],targets)
    assert note and not relevant_terms(note,[{"utterance_id":"unrelated","source_text":"他回来"}])
    assert relevant_terms(note,[targets[a]])


def test_structured_advisory_reaches_comparator_and_frozen_next_batch(tmp_path):
    rows=[row(0,"王来了。","The ruler arrived."),row(1,"君主走了。","The ruler left.")]
    a,b=[r["id"] for r in rows]
    term=structured_term("王","King",b,mentions=[{"source":"君主","reference_id":b,"relation":"alias"}])
    def propose(t,p):
        if t["utterance_id"]==a:
            return {"corrected_text":"The King arrived.","discourse_terms":[term]}
        assert p["advisory_discourse_terms"][0]["interpretation"]["referent"]=="local ruler"
        return {"corrected_text":"The King left."}
    def compare(p,kw):
        if a in ids(p):
            record,=p["candidate_discourse_terms"]
            assert record["id"]==a and record["terms"][0]["interpretation"]["sense"]=="ruler"
        return decisions(p)
    cp=tmp_path/"progress.json"
    out,report=run(rows,Model(propose,compare),cfg=config(batch_size=1),checkpoint_path=cp)
    assert report["status"]=="completed" and out[1]["translated_text"]=="The King left."
    replay=Model(lambda t,p:pytest.fail("unexpected regenerated proposal"))
    again,summary=run(rows,replay,cfg=config(batch_size=1),checkpoint_path=cp)
    assert again==out and summary["api_calls"]==0
    # A v4 comparator checkpoint cannot masquerade as the successor.
    old=json.loads(cp.read_text()); old["schema"]="native-review-progress/v4"
    cp.write_text(json.dumps(old))
    fresh=Model(propose,compare)
    _,summary=run(rows,fresh,cfg=config(batch_size=1),checkpoint_path=cp)
    assert summary["cache_hits"]==0 and fresh.calls
    assert json.loads(cp.read_text())["schema"]=="native-review-progress/v7"


@pytest.mark.parametrize("conflict",[False,True])
def test_caption_focus_reuses_exact_observation_and_projects_frame_absence(tmp_path,monkeypatch,conflict):
    from nvidia_transcribe.caption_context import CAPTION_QUESTION, frame_observations, routing_context
    rows=[row(0,"杯子。","Cup.",start=1,end=2),row(1,"那个。","That.",start=3,end=4)]
    body={"observations":[],"visible_text":[],"caption_absent_frame_ids":["frame-2"]}
    if conflict:
        body["visible_text"]=caption_only_body()["visible_text"]
    vision=FixtureVision(body)
    p=visual_fixture(tmp_path,monkeypatch,rows,vision)
    a,b=[r["id"] for r in rows]
    req={"kind":"visual","reference_id":a,"question":CAPTION_QUESTION,"focus":"caption"}
    first=p.collect(a,req); second=p.collect(b,req)
    assert first["status"]==second["status"]=="observed"
    assert first["observation_sha256"]==second["observation_sha256"]
    assert len(vision.calls)==1 and p.telemetry["caption_attempts"]==1
    assert p.telemetry["caption_cache_reuses"]==1
    source={**p.contract["source"],"duration_s":60}
    facts=frame_observations([first,second],source,0)
    assert len(facts)==1 and facts[0]["status"]==("unknown" if conflict else "absent")
    assert facts[0]["contradictory"] is conflict
    doc={"video_stream_index":0,"status":"sampled","samples":[{"caption_candidates":[]}],
         "caption_observations":[]}
    ctx=routing_context(doc,[first],source,[{"utterance_id":a,"start":1,"end":2},
                                          {"utterance_id":b,"start":3,"end":4}])
    assert ctx["occurrences"][0]["status"]==("conflicting" if conflict else "absent_at_observed_frames")
    assert ctx["occurrences"][1]["status"]=="unknown"
    assert p.collect(a,{**req,"question":"Invent a different question"})["status"]=="invalid_nomination"


def test_distant_caption_reference_inspects_own_occurrence_within_same_frame_budget(tmp_path, monkeypatch):
    from nvidia_transcribe.caption_context import CAPTION_QUESTION
    from nvidia_transcribe.review_execution import visual_digest
    from nvidia_transcribe.translation_review import _available_captions

    rows = [row(0, "旧地。", "Old place.", start=1, end=2),
            row(1, "新地。", "New place.", start=40, end=41),
            row(2, "别地。", "Another place.", start=49, end=50)]
    ref, target, other = [r["id"] for r in rows]
    body = {"observations": [], "visible_text": [
        {"frame_ids": ["frame-2"], "literal_text": "旧地", "text_kind": "dialogue_caption",
         "language": "zh", "uncertainty": ""},
        {"frame_ids": ["frame-5"], "literal_text": "新地", "text_kind": "dialogue_caption",
         "language": "zh", "uncertainty": ""}]}
    vision = FixtureVision(body)
    provider = visual_fixture(tmp_path, monkeypatch, rows, vision)
    request = {"kind": "visual", "reference_id": ref, "question": CAPTION_QUESTION, "focus": "caption"}
    receipt = provider.collect(target, request)
    assert receipt["status"] == "observed"
    assert receipt["caption_target"] == {"occurrence_id": target, "interval": [40, 41]}
    assert len(receipt["frames"]) <= provider.max_frames
    assert sum(1 <= f["requested_seek_s"] <= 2 for f in receipt["frames"]) == 3
    assert sum(40 <= f["requested_seek_s"] <= 41 for f in receipt["frames"]) == 3
    assert receipt["observation_sha256"] == visual_digest(receipt)
    caps = _available_captions({"utterance_id": target, "start": 40, "end": 41}, [receipt])
    assert [v["literal_text"] for v in caps.values()] == ["新地"]
    assert receipt["visible_text"][0]["related_occurrence_ids"] == [ref]
    assert receipt["visible_text"][1]["related_occurrence_ids"] == [target]
    assert provider.collect(target, request) == receipt and len(vision.calls) == 1
    second = provider.collect(other, request)
    assert len(vision.calls) == 2
    assert second["caption_target"]["occurrence_id"] == other
    restored = visual_fixture(tmp_path, monkeypatch, rows, FixtureVision(error=AssertionError("reacquisition")))
    restored.restore(receipt)
    assert restored.collect(target, request) == receipt
    forged = deepcopy(receipt)
    forged["caption_target"]["occurrence_id"] = other
    forged["observation_sha256"] = visual_digest(forged)
    with pytest.raises(ValueError, match="caption target"):
        restored.restore(forged)


def test_distant_caption_target_alternative_reaches_complete_review_and_replay(tmp_path, monkeypatch):
    from nvidia_transcribe.caption_context import CAPTION_QUESTION
    from nvidia_transcribe.review_projection import replay_comparisons

    rows = [row(0, "北门。", "North gate.", start=1, end=2),
            row(1, "南冥。", "South darkness.", start=42, end=44)]
    ref, target = [r["id"] for r in rows]
    body = {"observations": [], "visible_text": [
        {"frame_ids": ["frame-2"], "literal_text": "北门", "text_kind": "dialogue_caption",
         "language": "zh", "uncertainty": ""},
        {"frame_ids": ["frame-5"], "literal_text": "南门", "text_kind": "dialogue_caption",
         "language": "zh", "uncertainty": ""}]}
    vision = FixtureVision(body)
    provider = visual_fixture(tmp_path, monkeypatch, rows, vision)

    def propose(t, payload):
        if t["utterance_id"] == ref:
            return {"corrected_text": "North gate."}
        if "supplementary_observations" in payload:
            alternatives = payload["caption_literal_alternatives"][target]
            found, = alternatives
            assert found["literal_text"] == "南门"
            return {"corrected_text": "South gate.", "caption_evidence_ids": [found["caption_id"]]}
        return {"corrected_text": "South darkness.", "evidence_request": {
            "kind": "visual", "reference_id": ref, "question": CAPTION_QUESTION,
            "focus": "caption", "reason": "Uncertain place term."}}

    cp = tmp_path / "distant-progress.json"
    out, report = run(rows, Model(propose), evidence_provider=provider, checkpoint_path=cp)
    assert report["status"] == "completed"
    assert out[1]["translated_text"] == "South gate."
    assert out[1]["source_text"] == rows[1]["source_text"]
    assert out[1]["machine_translated_text"] == rows[1]["machine_translated_text"]
    assert len(vision.calls) == 1
    replay_comparisons({"utterances": out, "translation_review": report, "source_language": "zh"},
                       json.loads(cp.read_text()))
    from nvidia_transcribe.review_execution import visual_digest
    forged = deepcopy(out)
    observed = forged[1]["translation_review_evidence"]
    observed["frames"][-1]["requested_seek_s"] = 43.9
    observed["observation_sha256"] = visual_digest(observed)
    with pytest.raises(ValueError, match="caption target frame geometry"):
        replay_comparisons({"utterances": forged, "translation_review": report, "source_language": "zh"},
                           json.loads(cp.read_text()))
    forbidden = FixtureVision(error=AssertionError("unexpected reacquisition"))
    again, resumed = run(rows, Model(lambda *_: pytest.fail("unexpected model call")),
                         evidence_provider=visual_fixture(tmp_path, monkeypatch, rows, forbidden),
                         checkpoint_path=cp)
    assert again == out and resumed["api_calls"] == 0 and not forbidden.calls


def test_caption_routing_intervals_and_sparse_candidates_are_not_equivalent():
    from nvidia_transcribe.caption_context import routing_context
    source={"content_sha256":"a"*64,"duration_s":30}
    doc={"status":"sampled","video_stream_index":0,
         "samples":[{"caption_candidates":[[0,.8,1,.9]]},{"caption_candidates":[]}],
         "caption_observations":[{"interval_s":[1,3],"status":"absent","evidence_sha256":"b"*64}]}
    rows=[{"utterance_id":"a","start":1,"end":2},{"utterance_id":"b","start":2,"end":4}]
    out=routing_context(doc,[],source,rows)
    assert out["candidate_sample_count"]==1 and out["candidate_regions_are_unconfirmed"]
    assert [x["status"] for x in out["occurrences"]]==["supported_interval_absence","unknown"]
    doc["caption_observations"].append({"interval_s":[1.5,2.5],"status":"present","evidence_sha256":"c"*64})
    assert routing_context(doc,[],source,rows)["occurrences"][0]["status"]=="conflicting"


def test_shared_caption_context_is_bound_and_frozen_on_resume(tmp_path,monkeypatch):
    from nvidia_transcribe import presentation
    from nvidia_transcribe.caption_context import CAPTION_QUESTION, merge_frame_observations
    rows=[row(0,"杯子。","Cup.",start=1,end=2),row(1,"那个。","That.",start=3,end=4)]
    a,b=[r["id"] for r in rows]
    vision=FixtureVision({"observations":[],"visible_text":[],"caption_absent_frame_ids":["frame-2"]})
    initial=visual_fixture(tmp_path,monkeypatch,rows,vision)
    source={**initial.contract["source"],"duration_s":60.,"fingerprint_sha256":"f"*64}
    contract={**initial.contract,"source":source}
    doc={"schema":presentation.SCHEMA,"media_fingerprint_sha256":source["fingerprint_sha256"],
         "media_content_sha256":source["content_sha256"],"duration_s":60.,
         "video_stream_index":0,"samples":[],"caption_observations":[],"status":"sampled"}
    def provider(observations):
        return ReviewEvidenceProvider(media_path=initial.path,contract=contract,lifecycle=None,
            review_resource=initial.review_resource,visual_resource=initial.visual_resource,
            acoustic_resource=None,review_client=vision,presentation_observations=observations)
    with pytest.raises(ValueError,match="visual stream mismatch"):
        provider({**doc,"video_stream_index":1})
    def propose(t,p):
        uid=t["utterance_id"]
        if "supplementary_observations" in p:
            return {"corrected_text":"Cup." if uid==a else "That."}
        context=p["caption_context"]
        if uid==a:
            return {"corrected_text":"Cup.","evidence_request":{
                "kind":"visual","reference_id":a,"question":CAPTION_QUESTION,"focus":"caption",
                "reason":"Confirm uncertain wording."}}
        assert context["prior_absent_frames"]==1
        assert {o["id"]:o["status"] for o in context["occurrences"]}[a]=="absent_at_observed_frames"
        return {"corrected_text":"That."}
    cp=tmp_path/"progress.json"
    out,report=run(rows,Model(propose),cfg=config(batch_size=1),evidence_provider=provider(doc),checkpoint_path=cp)
    assert report["status"]=="completed" and len(vision.calls)==1
    merged=merge_frame_observations(doc,report["supplementary_evidence"],source)
    assert merged["caption_frame_observations"]
    again=provider(merged)
    replay,summary=run(rows,Model(lambda t,p:pytest.fail("unexpected inference")),
        cfg=config(batch_size=1),evidence_provider=again,checkpoint_path=cp)
    assert replay==out and summary["api_calls"]==0 and len(vision.calls)==1
    assert summary["recording_context_receipts"]==report["recording_context_receipts"]


def test_caption_with_only_contradicted_frames_is_not_admissible():
    from nvidia_transcribe.translation_review import _caption_references, ProposalDecisionError
    caption={"caption_id":"visible-x","text_kind":"dialogue_caption","source_language_match":True,
             "related_occurrence_ids":["u"],"frame_ids":["f1"]}
    receipt={"kind":"visual","status":"observed","visible_text":[caption],
             "caption_absent_frame_ids":["f1"],
             "frames":[{"id":"f1","requested_seek_s":1.2},{"id":"f2","requested_seek_s":1.8}]}
    target={"utterance_id":"u","start":1,"end":2}
    item={"caption_evidence_ids":["visible-x"]}
    with pytest.raises(ProposalDecisionError,match="unbound_caption_reference"):
        _caption_references(item,target,[receipt])
    caption["frame_ids"].append("f2")
    assert _caption_references(item,target,[receipt])==[caption]


def test_grouped_caption_cannot_borrow_another_occurrences_surviving_frame():
    from nvidia_transcribe.translation_review import _available_captions, _caption_references, ProposalDecisionError
    caption={"caption_id":"visible-x","text_kind":"dialogue_caption","source_language_match":True,
             "related_occurrence_ids":["a","b"],"frame_ids":["f1","f2"]}
    receipt={"kind":"visual","status":"observed","visible_text":[caption],
             "caption_absent_frame_ids":["f1"],
             "frames":[{"id":"f1","requested_seek_s":1.5},{"id":"f2","requested_seek_s":2.5}]}
    a={"utterance_id":"a","start":1,"end":2}
    b={"utterance_id":"b","start":2.1,"end":3}
    item={"caption_evidence_ids":["visible-x"]}
    assert _available_captions(a,[receipt])=={}
    with pytest.raises(ProposalDecisionError,match="unbound_caption_reference"):
        _caption_references(item,a,[receipt])
    assert _caption_references(item,b,[receipt])==[caption]
    assert _available_captions({"utterance_id":"b","start":None,"end":3},[receipt])=={}
    # A separate surviving supporting frame actually inside A restores eligibility.
    caption["frame_ids"].append("f3")
    receipt["frames"].append({"id":"f3","requested_seek_s":1.8})
    assert _caption_references(item,a,[receipt])==[caption]



@pytest.mark.parametrize("defect,reason",[
    ("flat","incomplete_term"),("overlong","invalid_or_overlong_sense")])
def test_defective_discourse_term_is_withdrawn_without_losing_the_proposal(tmp_path,defect,reason):
    rows=[row(0,"明皇来了。","Emperor came."),row(1,"明皇走了。","Emperor left.")]
    a,b=[r["id"] for r in rows]
    good=structured_term("明皇","Ming Emperor",b)
    bad=structured_term("明皇","Ming Emperor",b,sense="x"*301 if defect=="overlong" else "ruler")
    if defect=="flat":
        bad.pop("interpretation")
    def propose(t,p):
        if t["utterance_id"]==b:
            return {"corrected_text":"Emperor left."}
        return {"corrected_text":"Ming Emperor came.","discourse_terms":[bad,good]}
    cp=tmp_path/"progress.json"
    result,report=run(rows,NominationModel(propose),cfg=config(batch_size=1),checkpoint_path=cp)
    assert report["status"]=="completed" and report["proposal_recoveries"]==[]
    assert result[0]["translated_text"]=="Ming Emperor came."
    assert [x["interpretation"]["kind"] for x in report["discourse_terms"]]==["entity"]
    assert report["discourse_assessments"][0]=={"target_id":a,"nominated":[good],
        "withdrawn":[{"index":0,"reason":reason}]}
    again,summary=run(rows,Model(lambda *_:pytest.fail("regenerated")),cfg=config(batch_size=1),checkpoint_path=cp)
    assert again==result and summary["api_calls"]==0
    # A rehashed record cannot hide or invent a withdrawal.
    doc=json.loads(cp.read_text())
    wrapped=next(w for w in doc["records"].values() if a in (w["record"]["entries"] or {}))
    wrapped["record"]["entries"][a].pop("withdrawn_discourse_terms")
    wrapped["sha256"]=digest(wrapped["record"])
    cp.write_text(json.dumps(doc))
    _,tampered=run(rows,Model(propose),cfg=config(batch_size=1),checkpoint_path=cp)
    assert any("initial allocation mismatch" in e for e in tampered["errors"])


def test_owned_caption_can_anchor_single_occurrence_alternative():
    from nvidia_transcribe.recording_context import relevant_terms
    target={"utterance_id":"a","source_text":"白神"}
    term=structured_term("白神","demigod","a",kind="term",sense="cultivation rank",
                         referent="",alternative="半神")
    item={"corrected_text":"A demigod.","discourse_terms":[term]}
    assert not supported_terms(item,target,{"a":target})
    cap={"caption_id":"visible-a","source_language_match":True,"text_kind":"dialogue_caption",
         "literal_text":"半神","related_occurrence_ids":["a"]}
    admitted=supported_terms({**item,"caption_observations_used":[cap]},target,{"a":target})
    assert len(admitted)==1
    assert relevant_terms(admitted,[{"utterance_id":"b","source_text":"半神来了"}])
    assert not supported_terms({**item,"caption_observations_used":[
        {**cap,"related_occurrence_ids":["b"]}]},target,{"a":target})


def test_caption_low_yield_is_guidance_not_absence(monkeypatch):
    from nvidia_transcribe import caption_context
    facts=[{"time_s":i,"status":"absent","contradictory":False} for i in (1,2,3)]
    monkeypatch.setattr(caption_context,"frame_observations",lambda *args:facts)
    doc={"status":"sampled","samples":[{"caption_candidates":[]}],"caption_observations":[]}
    target={"utterance_id":"new","start":10,"end":11}
    ctx=caption_context.routing_context(doc,[],{},[target])
    assert ctx["caption_query_guidance"]=="low_observed_yield"
    assert ctx["occurrences"][0]["status"]=="unknown"
    facts.append({"time_s":5,"status":"present","contradictory":False})
    assert caption_context.routing_context(doc,[],{},[target])["caption_query_guidance"]=="inspect_if_material"



@pytest.mark.parametrize("link",["target","unlisted_occurrence","caption_id","wrong_target_literal"])
def test_supplementary_discourse_link_admission_is_independent_of_translation(
        tmp_path,monkeypatch,link):
    """A valid caption-supported correction reaches the existing comparator.

    Complete structured metadata with a bad evidence link is retained only
    as a nomination. It cannot poison a connected proposal or later context.
    """
    rows=[row(0,"碑子。","Stone tablet.",start=1,end=2),
          row(1,"杯子在这。","The cup is here.",start=20,end=21),
          row(2,"碑子。","Tablet.",start=40,end=41)]
    a,b,c=[r["id"] for r in rows]
    vision=FixtureVision(caption_only_body())
    provider=visual_fixture(tmp_path,monkeypatch,rows,vision)
    observed_terms=[]
    def propose(t,p):
        uid=t["utterance_id"]
        if uid==b:
            terms=p["advisory_discourse_terms"]
            assert bool(terms)==(link=="target")
            if terms:
                assert terms[0]["interpretation"]["source_alternative"]=="杯子"
                assert terms[0]["caption_evidence_ids"]
            return {"corrected_text":"The cup is here."}
        if uid==c:
            return {"corrected_text":"Tablet."}
        if "supplementary_observations" not in p:
            return {"corrected_text":"The object.","evidence_request":{
                **evidence_request(a),"focus":"text"}}
        cap,=p["supplementary_observations"][0]["visible_text"]
        reference={"target":a,"unlisted_occurrence":c,
                   "caption_id":cap["caption_id"],"wrong_target_literal":a}[link]
        term=structured_term("碑子","cup",b,kind="term",sense="drinking vessel",
            referent="",alternative="杯子",mentions=[
                {"source":"杯子" if link=="wrong_target_literal" else "碑子",
                 "reference_id":reference,"relation":"context"},
                {"source":"杯子","reference_id":b,"relation":"context"}])
        observed_terms.append(term)
        return {"corrected_text":"The cup.","discourse_terms":[term],
                "caption_evidence_ids":[cap["caption_id"]]}
    def compare(p,kw):
        assert ids(p)==[a]
        record,=p["candidate_discourse_terms"]
        assert record["id"]==a
        assert bool(record["terms"])==(link=="target")
        assert p["caption_interpretations"][0]["literal_captions"][0]["literal_text"]=="杯子"
        return decisions(p)
    cp=tmp_path/"progress.json"
    cfg=config(batch_size=1)
    out,report=run(rows,Model(propose,compare),cfg=cfg,evidence_provider=provider,checkpoint_path=cp)
    assert report["status"]=="completed"
    assert report["supplementary_proposal_errors"]==[]
    assert out[0]["translated_text"]=="The cup."
    assert out[0]["source_text"]==rows[0]["source_text"]
    assert out[0]["machine_translated_text"]==rows[0]["machine_translated_text"]
    assert out[0]["translation_review_caption_interpretation"]["status"]=="selected_interpretation"
    assert report["discourse_assessments"][0]["nominated"]==observed_terms
    assert bool(report["discourse_terms"])==(link=="target")
    assert bool(out[0].get("translation_review_discourse_terms"))==(link=="target")
    assert len(vision.calls)==1 and report["review_execution"]["evidence_proposal_recovery_requests"]==0
    replay,summary=run(rows,Model(lambda t,p:pytest.fail("unexpected inference")),
                       cfg=cfg,evidence_provider=provider,checkpoint_path=cp)
    assert replay==out and summary["api_calls"]==0 and len(vision.calls)==1
    assert summary["discourse_terms"]==report["discourse_terms"]
    assert summary["recording_context_receipts"]==report["recording_context_receipts"]



def test_caption_seeks_use_existing_budget_inside_occurrence():
    from nvidia_transcribe.review_evidence import visual_seeks
    seeks = visual_seeks(5, 10, 30, 6, "caption")
    assert len(seeks) == 6 and seeks == sorted(set(seeks))
    assert 5 < seeks[0] < 5.5 and seeks[-1] < 10
    assert all(5 <= s <= 10 for s in seeks)


@pytest.mark.parametrize("count",range(3,9))
@pytest.mark.parametrize("start,end,duration",[(0.,2.,30.),(5.,12.,30.),(28.,30.,30.),(0.,.05,.05)])
def test_caption_seeks_respect_occurrence_and_configured_budget(count,start,end,duration):
    from nvidia_transcribe.review_evidence import visual_seeks
    seeks=visual_seeks(start,end,duration,count,"caption")
    assert 1<=len(seeks)<=count and seeks==sorted(set(seeks))
    assert all(start<=s<=end and 0<=s<=duration-.01+1e-6 for s in seeks)


def test_caption_policy_transition_invalidates_review_progress_and_current_resume(tmp_path,monkeypatch):
    from nvidia_transcribe import review_evidence
    from nvidia_transcribe.caption_context import CAPTION_QUESTION
    rows=[row(0,"杯子。","Cup.",start=1,end=2)]
    uid=rows[0]["id"]
    cp=tmp_path/"progress.json"
    def propose(t,p):
        if "supplementary_observations" in p:
            cap,=p["supplementary_observations"][0]["visible_text"]
            return {"corrected_text":"The cup.","caption_evidence_ids":[cap["caption_id"]]}
        return {"corrected_text":"The object.","evidence_request":{
            **evidence_request(uid),"focus":"caption","question":CAPTION_QUESTION}}
    current_policy=review_evidence._POLICY
    assert current_policy=="adaptive-media-observations/v6"
    # Simulate an older provider identity, without shipping a legacy
    # production sampling branch. The checkpoint is generated through the
    # actual review admission and provider transport.
    with monkeypatch.context() as old:
        old.setattr(review_evidence,"_POLICY","adaptive-media-observations/v5")
        old_vision=FixtureVision(caption_only_body())
        _,old_report=run(rows,Model(propose),cfg=config(batch_size=1),
            evidence_provider=visual_fixture(tmp_path,old,rows,old_vision),checkpoint_path=cp)
        assert old_report["status"]=="completed" and len(old_vision.calls)==1
    new_vision=FixtureVision(caption_only_body())
    updated,report=run(rows,Model(propose),cfg=config(batch_size=1),
        evidence_provider=visual_fixture(tmp_path,monkeypatch,rows,new_vision),checkpoint_path=cp)
    assert report["status"]=="completed" and report["cache_hits"]==0
    assert len(new_vision.calls)==1 and report["api_calls"]>0
    assert updated[0]["source_text"]==rows[0]["source_text"]
    assert updated[0]["machine_translated_text"]==rows[0]["machine_translated_text"]
    forbidden=FixtureVision(error=AssertionError("unexpected new visual acquisition"))
    replay,receipt=run(rows,Model(lambda t,p:pytest.fail("unexpected new review inference")),
        cfg=config(batch_size=1),evidence_provider=visual_fixture(tmp_path,monkeypatch,rows,forbidden),
        checkpoint_path=cp)
    assert replay==updated and receipt["api_calls"]==0 and not forbidden.calls


def test_uncited_literal_reaches_actual_comparator_without_fabricated_citation(tmp_path, monkeypatch):
    rows=[row(0,"碑子。","Stone tablet.",start=1,end=2)]
    uid=rows[0]["id"]
    provider=visual_fixture(tmp_path,monkeypatch,rows,FixtureVision(caption_only_body()))
    def propose(t,p):
        if "supplementary_observations" in p:
            return {"corrected_text":"The tablet.","caption_evidence_ids":[]}
        return {"corrected_text":"The tablet.","evidence_request":{
            **evidence_request(uid),"focus":"text"}}
    def compare(p,kw):
        observation,=p["supplementary_observations"]
        cap,=observation["visible_text"]
        assert p["caption_interpretations"]==[]
        assert p["caption_alternatives"]==[{"id":uid,"alternatives":[{
            "caption_id":cap["caption_id"],"literal_text":"杯子","uncertainty":"",
            "cited_by_proposal":False}]}]
        return decisions(p,"original")
    cp=tmp_path/"progress.json"
    out,report=run(rows,Model(propose,compare),evidence_provider=provider,checkpoint_path=cp)
    assert report["status"]=="completed" and report["api_calls"]==3
    assert out[0]["source_text"]==rows[0]["source_text"]
    assert out[0]["machine_translated_text"]==rows[0]["machine_translated_text"]
    assert out[0]["translated_text"]==rows[0]["machine_translated_text"]
    assert not out[0].get("translation_review_caption_interpretation")
    replay=Model(lambda t,p:pytest.fail("unexpected inference"))
    again,summary=run(rows,replay,evidence_provider=provider,checkpoint_path=cp)
    assert again==out and not replay.calls and summary["api_calls"]==0


def test_comparison_alternatives_stay_in_owned_acquisition_unit():
    from nvidia_transcribe.translation_review import _comparison_caption_alternatives
    targets=[{"utterance_id":"a","start":1.0,"end":2.0},
             {"utterance_id":"b","start":2.1,"end":3.0},
             {"utterance_id":"c","start":20.0,"end":21.0}]
    cap={"caption_id":"visible-b","literal_text":"杯子","text_kind":"dialogue_caption",
         "source_language_match":True,"related_occurrence_ids":["b","c"],"frame_ids":["f"]}
    wrong={**cap,"caption_id":"wrong","source_language_match":False}
    logo={**cap,"caption_id":"logo","text_kind":"other_text"}
    receipt={"target_id":"a","kind":"visual","status":"observed",
             "frames":[{"id":"f","requested_seek_s":2.5}],
             "visible_text":[cap,wrong,logo]}
    entries={"a":{"supplementary_observation":receipt},"b":{},"c":{}}
    result=_comparison_caption_alternatives(targets,entries,[[0,1],[2]],0)
    assert result==[{"id":"b","alternatives":[{
        "caption_id":"visible-b","literal_text":"杯子","uncertainty":"",
        "cited_by_proposal":False}]}]
    receipt["caption_absent_frame_ids"]=["f"]
    assert _comparison_caption_alternatives(targets,entries,[[0,1],[2]],0)==[]


def test_keyed_comparison_preserves_relevant_unselected_context_on_subset():
    from nvidia_transcribe.review_execution import comparison_messages
    targets=[{"utterance_id":"a","source_text":"王来了"},
             {"utterance_id":"b","source_text":"王走了"},
             {"utterance_id":"c","source_text":"他走了"},
             {"utterance_id":"d","source_text":"杯子"}]
    term={**structured_term("王","King","a"),"status":"candidate_interpretation_not_selected"}
    pronoun={**structured_term("他","they","c",kind="referent"),"status":"candidate_interpretation_not_selected"}
    unrelated={**structured_term("杯子","cup","d",kind="term",referent=""),
               "status":"candidate_interpretation_not_selected"}
    for t in targets:
        t.update(machine_translation="primary", proposed_translation="proposal")
    payload={"comparisons":[{"utterance_id":"a"},{"utterance_id":"b"}],
             "passage_checks":[],"complete_target_passage":targets,
             "candidate_discourse_terms":[{"id":"b","terms":[term,pronoun]},
                                          {"id":"d","terms":[unrelated]}],
             "caption_interpretations":[],
             "caption_alternatives":[{"id":"a","alternatives":[{"caption_id":"cap-a"}]},
                                     {"id":"b","alternatives":[{"caption_id":"cap-b"}]}],
             "supplementary_observations":[{"target_id":"b","visible_text":[{"caption_id":"cap-a"}]},
                                           {"target_id":"c","visible_text":[{"caption_id":"cap-b"}]}]}
    messages=[{"role":"system","content":"compare"},{"role":"user","content":json.dumps(payload)}]
    projected,aliases,_=comparison_messages(messages,["a"],recovery=True)
    actual=json.loads(projected[-1]["content"])
    assert aliases=={"d01":"a"}
    assert owned_blocks(actual)==[{"key":"d01","constituents":[targets[0]],"atomic":False}]
    assert actual["candidate_discourse_terms"]==[{"id":"b","terms":[term],"context_only":True}]
    assert actual["caption_alternatives"]==[payload["caption_alternatives"][0]]
    assert actual["supplementary_observations"]==[payload["supplementary_observations"][0]]
    assert actual["ordered_passage"]==[owned_blocks(actual)[0]] + [
        {"context_only":True,"row":t} for t in targets[1:]]


@pytest.mark.parametrize("old_policy", ["mt_postedit_v16_structured_discourse_caption_contrast",
                                        "mt_postedit_v17_proposition_evidence_scope",
                                        "mt_postedit_v18_bound_caption_semantics",
                                        "mt_postedit_v19_supplement_recovery",
                                        "mt_postedit_v20_source_uncertainty_nomination",
                                        "mt_postedit_v21_selective_source_nomination",
                                        "mt_postedit_v22_no_video_feasibility",
                                        "mt_postedit_v23_direct_comparator_ownership",
                                        "mt_postedit_v24_explicit_comparator_choice_binding",
                                        "mt_postedit_native_material_narrative_review_v8"])
def test_semantic_policy_version_retires_old_progress_without_changing_source(tmp_path,monkeypatch,old_policy):
    from nvidia_transcribe import translation_review
    rows=[row(0,"不能去。","Cannot go.")]
    cp=tmp_path/"progress.json"
    with monkeypatch.context() as old:
        old.setattr(translation_review,"_NATIVE_PROMPT_VERSION",old_policy)
        run(rows,Model(lambda t,p:{"corrected_text":"You must not go."}),checkpoint_path=cp)
    client=Model(lambda t,p:{"corrected_text":"You cannot go."})
    out,report=run(rows,client,checkpoint_path=cp)
    assert report["status"]=="completed" and report["cache_hits"]==0
    assert report["api_calls"]==2
    assert out[0]["source_text"]==rows[0]["source_text"]
    assert out[0]["machine_translated_text"]==rows[0]["machine_translated_text"]
    replay=Model(lambda t,p:pytest.fail("unexpected regeneration"))
    again,summary=run(rows,replay,checkpoint_path=cp)
    assert again==out and summary["api_calls"]==0


@pytest.mark.parametrize("kind,focus", [
    ("visual","text"), ("visual","scene"), ("visual","interaction"),
    ("visual","speech_activity"), ("acoustic","none")])
@pytest.mark.parametrize("suffix", ["", " Use occurrence-level observations before global yield hints."])
def test_reserved_caption_question_requires_caption_focus(tmp_path,monkeypatch,kind,focus,suffix):
    from nvidia_transcribe.caption_context import CAPTION_QUESTION
    from nvidia_transcribe.translation_review import _advisory_decision, ProposalDecisionError
    rows=[row(0,"杯子。","Cup.",start=1,end=2)]
    uid=rows[0]["id"]
    request={"kind":kind,"focus":focus,"reference_id":uid,
             "question":CAPTION_QUESTION+suffix,"reason":"Literal needed"}
    with pytest.raises(ProposalDecisionError, match="invalid_caption_question"):
        _advisory_decision({"discourse_terms":[],"evidence_request":request},
                           allow_evidence=True, reference_ids=[uid])
    vision=FixtureVision(caption_only_body())
    provider=visual_fixture(tmp_path,monkeypatch,rows,vision)
    assert provider.collect(uid,{k:v for k,v in request.items() if k!="reason"})["status"]=="invalid_nomination"
    assert not vision.calls and provider.cache=={}


@pytest.mark.parametrize("mixed",[False,True])
def test_caption_question_under_wrong_focus_is_read_once_or_withdrawn(tmp_path,monkeypatch,mixed):
    from nvidia_transcribe.caption_context import CAPTION_QUESTION
    rows=[row(0,"碑子。","Tablet.",start=1,end=2)]
    uid=rows[0]["id"]
    vision=FixtureVision(caption_only_body())
    provider=visual_fixture(tmp_path,monkeypatch,rows,vision)
    def propose(t,p):
        if "supplementary_observations" in p:
            cap,=p["supplementary_observations"][0]["visible_text"]
            return {"corrected_text":"The cup.","caption_evidence_ids":[cap["caption_id"]]}
        return {"corrected_text":"The object.","evidence_request":{
            **evidence_request(uid),"focus":"text",
            "question":CAPTION_QUESTION+(" Who is holding it?" if mixed else "")}}
    cp=tmp_path/"review.json"
    out,report=run(rows,NominationModel(propose),evidence_provider=provider,checkpoint_path=cp)
    assert report["status"]=="completed" and report["proposal_recoveries"]==[]
    admission,=report["evidence_request_admissions"]
    assert admission["reason"]=="invalid_caption_question"
    assert admission["outcome"]==("withdrawn" if mixed else "corrected")
    if mixed:
        assert out[0]["translated_text"]=="The object."
        assert not vision.calls and "translation_review_evidence" not in out[0]
        return
    assert len(vision.calls)==1
    assert out[0]["translation_review_evidence"]["request"]["focus"]=="caption"
    assert out[0]["source_text"]==rows[0]["source_text"]
    assert out[0]["machine_translated_text"]==rows[0]["machine_translated_text"]
    replay=Model(lambda t,p:pytest.fail("unexpected new inference"))
    again,summary=run(rows,replay,evidence_provider=provider,checkpoint_path=cp)
    assert again==out and summary["api_calls"]==0 and len(vision.calls)==1


def test_generic_text_and_canonical_caption_remain_distinct():
    from nvidia_transcribe.caption_context import CAPTION_QUESTION, caption_question_mismatch
    assert not caption_question_mismatch("visual","text","What does the sign say and who points to it?")
    assert not caption_question_mismatch("visual","caption",CAPTION_QUESTION)
    assert caption_question_mismatch("visual","caption",CAPTION_QUESTION+" Please.")
    assert caption_question_mismatch("visual","text",CAPTION_QUESTION.upper().replace(" ","  "))


def test_terminal_exhausted_proposal_remains_auditable_and_retryable(tmp_path):
    from scripts.evaluate_semantic_review import request_audit
    rows=[row(0,"不能去。","Cannot go.")]
    uid=rows[0]["id"]
    class ExhaustedModel:
        def complete(self, **kwargs):
            return exhausted()
    cp=tmp_path/"progress.json"
    out,report=run(rows,ExhaustedModel(),checkpoint_path=cp)
    assert report["status"]=="completed_with_errors"
    assert out[0]["translated_text"]==rows[0]["machine_translated_text"]
    audit=request_audit(cp,{uid})
    assert audit["missing_entry_ids"]==[uid]
    batch,=audit["batches"]
    assert batch["attempted_ids"]==[uid] and batch["entries"]=={}
    request,=batch["requests"]
    assert request["stage"]=="proposal"
    assert request["response"][0]["finish_reason"]=="length"
    fresh=Model(lambda t,p:{"corrected_text":"You cannot go."})
    again,summary=run(rows,fresh,checkpoint_path=cp)
    assert summary["status"]=="completed" and summary["cache_hits"]==0
    assert again[0]["translated_text"]=="You cannot go."


class NoVideoProvider(Provider):
    def caption_context(self,targets,receipts):
        return {"video_status":"no_video","candidate_sample_count":0,
                "occurrences":[{"id":t["utterance_id"],"status":"unknown"} for t in targets]}


def test_no_video_modality_schema_and_parser_withdraw_visual(tmp_path):
    rows=[row(0,"甲。","A.")]
    uid=rows[0]["id"]
    provider=NoVideoProvider()
    class AudioModel(NominationModel):
        def complete(self,*,messages,**kw):
            p=json.loads(messages[-1]["content"])
            if "target_utterances" in p and "supplementary_observations" not in p:
                items=kw["response_format"]["schema"]["properties"]["reviews"]
                spec=(items["properties"]["r01"] if "response_keys" in p else items["items"])
                variants=spec["properties"]["evidence_request"]["anyOf"]
                assert {v["properties"]["kind"]["enum"][0] for v in variants}=={"none","acoustic"}
            return super().complete(messages=messages,**kw)
    def propose(t,p):
        if "supplementary_observations" in p:
            return {"corrected_text":"A."}
        return {"corrected_text":"A.","evidence_request":
                evidence_request(uid,"visual")}
    out,report=run(rows,AudioModel(propose),evidence_provider=provider,
                   checkpoint_path=tmp_path/"progress.json")
    assert report["status"]=="completed"
    assert report["proposal_recoveries"]==[] and provider.requests==[]
    admission,=report["evidence_request_admissions"]
    assert (admission["outcome"],admission["reason"])==("withdrawn","unavailable_visual_nomination")
    assert out[0]["translation_review_evidence_assessment"]["kind"]=="none"
    replay,receipt=run(rows,Model(lambda t,p:pytest.fail("completed review regenerated")),
        evidence_provider=NoVideoProvider(),checkpoint_path=tmp_path/"progress.json")
    assert replay==out and receipt["api_calls"]==0 and receipt["cache_hits"]==1


@pytest.mark.parametrize("context,expected",[
    (None,True),({},True),({"video_status":"unknown"},True),
    ({"video_status":"sampled"},True),({"video_status":"no_video"},False)])
def test_visual_nomination_feasibility_distinguishes_absence_from_unknown(context,expected):
    from nvidia_transcribe.translation_review import (
        _visual_nomination_allowed,_evidence_request_schema,_advisory_decision,ProposalDecisionError)
    allowed=_visual_nomination_allowed(context)
    assert allowed is expected
    schema=_evidence_request_schema(True,allow_visual=allowed)
    assert {v["properties"]["kind"]["enum"][0] for v in schema["anyOf"]}==(
        {"none","acoustic","visual"} if expected else {"none","acoustic"})
    item={"discourse_terms":[],"evidence_request":evidence_request("a")}
    if expected:
        assert _advisory_decision(item,allow_evidence=True,reference_ids={"a"},
                                  allow_visual=allowed)==item["evidence_request"]
    else:
        with pytest.raises(ProposalDecisionError,match="unavailable_visual_nomination"):
            _advisory_decision(item,allow_evidence=True,reference_ids={"a"},allow_visual=allowed)


def test_retained_no_video_visual_nomination_is_rejected_before_reuse(tmp_path):
    rows=[row(0,"甲。","A.")]
    uid=rows[0]["id"]
    cp=tmp_path/"progress.json"
    provider=NoVideoProvider()
    _,report=run(rows,Model(lambda t,p:{"corrected_text":"A."}),evidence_provider=provider,
                 checkpoint_path=cp)
    assert report["status"]=="completed"
    doc=json.loads(cp.read_text())
    wrapped=next(iter(doc["records"].values()))
    record=wrapped["record"]
    ref=record["proposal_request_sha256"]
    receipt=record["requests"].pop(ref)
    response=json.loads(receipt["response"][0]["message"]["content"])
    invalid=evidence_request(uid)
    response["reviews"][0]["evidence_request"]=invalid
    receipt["response"][0]["message"]["content"]=json.dumps(response)
    ref=digest(receipt)
    record["requests"][ref]=receipt
    record["proposal_request_sha256"]=ref
    record["entries"][uid]["evidence_request"]=invalid
    wrapped["sha256"]=digest(record)
    cp.write_text(json.dumps(doc))
    p2=NoVideoProvider()
    _,report=run(rows,Model(lambda t,p:pytest.fail("invalid checkpoint regenerated")),
        evidence_provider=p2,checkpoint_path=cp)
    assert report["status"]=="completed_with_errors"
    assert any("unavailable_visual_nomination" in e for e in report["errors"])
    assert p2.requests==[]


@pytest.mark.parametrize("defect", ["context_source", "owned_proposal", "swap_keys"])
def test_rehashed_comparator_receipt_cannot_rebind_current_decisions(tmp_path, defect):
    rows = [row(0, "一。", "One."), row(1, "二。", "Two."), row(2, "三。", "Three.")]
    cp = tmp_path / "review.json"
    def propose(t, p):
        return {"corrected_text": {"event-00000":"First.", "event-00001":"Two.",
                                    "event-00002":"Third."}[t["utterance_id"]]}
    _, report = run(rows, Model(propose), checkpoint_path=cp)
    assert report["status"] == "completed"
    doc = json.loads(cp.read_text())
    wrapped, = doc["records"].values()
    state = wrapped["record"]
    ref, = [k for k, v in state["requests"].items() if v["stage"] == "comparison"]
    request = state["requests"].pop(ref)
    data = json.loads(request["messages"][-1]["content"])
    blocks = data["ordered_passage"]
    if defect == "context_source":
        blocks[1]["row"]["source_text"] = "Different source"
    elif defect == "owned_proposal":
        blocks[0]["constituents"][0]["proposed_translation"] = "Different proposal"
    else:
        blocks[0]["key"], blocks[2]["key"] = blocks[2]["key"], blocks[0]["key"]
    request["messages"][-1]["content"] = json.dumps(data, ensure_ascii=False, separators=(",",":"))
    new_ref = digest(request)
    state["requests"][new_ref] = request
    for entry in state["entries"].values():
        if entry.get("comparison_request_sha256") == ref:
            entry["comparison_request_sha256"] = new_ref
    wrapped["sha256"] = digest(state)
    cp.write_text(json.dumps(doc))
    client = Model(lambda t,p:pytest.fail("invalid receipt must not regenerate inference"))
    result, summary = run(rows, client, checkpoint_path=cp)
    assert summary["status"] == "completed_with_errors" and not client.calls
    assert any("Native progress comparison" in e for e in summary["errors"])
    assert [r["translated_text"] for r in result] == [r["machine_translated_text"] for r in rows]


def test_meaning_authority_applies_to_actual_native_requests_and_selection(tmp_path):
    from nvidia_transcribe.review_authority import SOURCE_FIRST, COMPARISON
    from nvidia_transcribe.semantic_processing import SemanticProcessingConfig
    cfg = config(semantic_processing=SemanticProcessingConfig(meaning_policy="meaning_contrast"))
    # Synthetic cases, not the previously scored ordinary recordings.
    rows = [
        row(0, "倾盆大雨。", "Rain pours from a basin."),
        row(1, "你们等着受罚吧。", "You'll face punishment."),
    ]
    prompts = []
    class Inspect(Model):
        def complete(self, *, messages, **kwargs):
            prompts.append(messages[0]["content"])
            return super().complete(messages=messages, **kwargs)
    def propose(t,p):
        return {"corrected_text": "It's pouring." if t["utterance_id"] == rows[0]["id"]
                else "You'll be executed."}
    def compare(p,kw):
        return reply({"decisions":{c["key"]:assessment(
            "proposal" if c["constituents"][0]["utterance_id"]==rows[0]["id"] else "original",
            "Source supports the idiom or general punishment, not added execution."
        ) for c in owned_blocks(p)}})
    client=Inspect(propose,compare)
    out,report=run(rows,client,cfg=cfg,checkpoint_path=tmp_path/"review.json")
    assert SOURCE_FIRST in prompts[0] and COMPARISON in prompts[1]
    actual = {r["utterance_id"]: r["machine_translation"]
              for block in owned_blocks(client.calls[1]) for r in block["constituents"]}
    assert actual == {r["id"]: r["machine_translated_text"] for r in rows}
    assert [r["translated_text"] for r in out] == ["It's pouring.", "You'll face punishment."]
    for old,new in zip(rows,out,strict=True):
        assert old["source_text"]==new["source_text"]
        assert old["machine_translated_text"]==new["machine_translated_text"]
        assert old["speaker_id"]==new["speaker_id"]
        assert old["source_start"]==new["source_start"] and old["source_end"]==new["source_end"]
    assert report["changed"]==1
    replay=Inspect(lambda t,p:pytest.fail("unexpected regeneration"))
    again,summary=run(rows,replay,cfg=cfg,checkpoint_path=tmp_path/"review.json")
    assert again==out and summary["api_calls"]==0


def test_observed_rolling_identity_binds_review_progress(tmp_path):
    rows = [row(0, "杯子。", "Cup.")]
    path = tmp_path/"review.json"
    class Observed(Model):
        def __init__(self, identity, propose):
            super().__init__(propose)
            self.execution_fingerprint = identity
            self.execution_receipt = {"identity":identity}
    one = Observed("runtime-a", lambda t,p:{"corrected_text":"The cup."})
    first, summary = run(rows,one,checkpoint_path=path)
    assert summary["resource_fingerprint"]=="runtime-a"
    assert summary["observed_review_runtime"]=={"identity":"runtime-a"}
    again = Observed("runtime-a", lambda t,p:pytest.fail("same observed runtime reran review"))
    same, summary = run(rows,again,checkpoint_path=path)
    assert same==first and not again.calls and summary["cache_hits"]==1
    newer = Observed("runtime-b", lambda t,p:{"corrected_text":"A cup."})
    new, summary = run(rows,newer,checkpoint_path=path)
    assert len(newer.calls)==2 and summary["cache_hits"]==0
    assert summary["resource_fingerprint"]=="runtime-b"
    assert new[0]["machine_translated_text"]==rows[0]["machine_translated_text"]


@pytest.mark.parametrize("defect", ["proposal_advisory", "comparison_advisory", "missing_stage"])
def test_interpretation_receipt_binds_actual_downstream_requests(tmp_path, defect):
    from nvidia_transcribe.semantic_processing import SemanticProcessingConfig, StageInference
    cfg = config(semantic_processing=SemanticProcessingConfig(
        interpretation="source", hypotheses=2, adjudication="source_supported",
        realization_use_interpretation=True, comparison_use_interpretation=True,
        interpretation_inference=StageInference("low", 2048, 6144),
        adjudication_inference=StageInference("medium", 1024, 4096),
        proposal=StageInference("high", 3072, 8192),
        comparison=StageInference("low", 1024, 4096),
    ))
    rows = [row(0, "一。", "One."), row(1, "二。", "Two.")]
    cp = tmp_path / "review.json"

    class InterpretingModel(Model):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.controls = []

        def complete(self, *, messages, **kwargs):
            self.controls.append((kwargs["reasoning_effort"], kwargs["thinking_budget"], kwargs["max_tokens"]))
            payload = json.loads(messages[-1]["content"])
            if "owned_keys" not in payload:
                return super().complete(messages=messages, **kwargs)
            self.calls.append(payload)
            stage = "adjudication" if "hypotheses" in payload else "interpretation"
            source = {item["id"]: item["source_text"] for item in payload["source_rows"]}
            values = {}
            for key, uid in payload["owned_keys"].items():
                support = [{"source_id": uid, "quote": source[uid]}]
                if stage == "interpretation":
                    values[key] = {"core": "core " + uid, "h1": "first " + uid, "h2": "",
                        "material_uncertainty": "", "incidental_uncertainty": "", "support": support}
                else:
                    values[key] = {"choice": "h1", "core": "core " + uid,
                        "reason": "Source evidence.", "support": support}
            return reply({stage: values})

    first = InterpretingModel(lambda t, p: {"corrected_text": "Changed " + t["utterance_id"]})
    selected, summary = run(rows, first, cfg=cfg, checkpoint_path=cp)
    assert summary["status"] == "completed", summary["errors"]
    assert summary["changed"] == 2 and len(first.calls) == 4
    assert first.controls == [("low", 2048, 6144), ("medium", 1024, 4096),
                              ("high", 3072, 8192), ("low", 1024, 4096)]
    assert "source_interpretation_advisory" in first.calls[2]
    assert "source_interpretation_advisory" in first.calls[3]
    replay = InterpretingModel(lambda t, p: pytest.fail("unexpected regeneration"))
    again, summary = run(rows, replay, cfg=cfg, checkpoint_path=cp)
    assert again == selected and not replay.calls and summary["api_calls"] == 0

    doc = json.loads(cp.read_text())
    wrapped, = doc["records"].values()
    state = wrapped["record"]
    if defect == "missing_stage":
        del state["interpretation_stages"]["interpretation"]
    else:
        stage = defect.removesuffix("_advisory")
        ref, = [key for key, value in state["requests"].items() if value["stage"] == stage]
        req = state["requests"].pop(ref)
        payload = json.loads(req["messages"][-1]["content"])
        owner = next(iter(payload["source_interpretation_advisory"]))
        payload["source_interpretation_advisory"][owner]["core"] = "different retained advisory"
        req["messages"][-1]["content"] = json.dumps(payload)
        new_ref = digest(req)
        state["requests"][new_ref] = req
        if stage == "proposal":
            state["proposal_request_sha256"] = new_ref
        else:
            for entry in state["entries"].values():
                if entry.get("comparison_request_sha256") == ref:
                    entry["comparison_request_sha256"] = new_ref
    wrapped["sha256"] = digest(state)
    cp.write_text(json.dumps(doc))
    client = InterpretingModel(lambda t, p: pytest.fail("invalid receipt regenerated inference"))
    result, report = run(rows, client, cfg=cfg, checkpoint_path=cp)
    assert report["status"] == "completed_with_errors", report
    assert not client.calls
    assert any("interpretation" in error.lower() for error in report["errors"])
    assert [r["translated_text"] for r in result] == [r["machine_translated_text"] for r in rows]


def test_failed_interpretation_response_is_counted_in_real_review(tmp_path):
    from nvidia_transcribe.semantic_processing import SemanticProcessingConfig
    cfg = config(semantic_processing=SemanticProcessingConfig(interpretation="source"))
    rows = [row(0, "一。", "One."), row(1, "二。", "Two.")]
    class InvalidCitation(Model):
        def complete(self, *, messages, **kwargs):
            payload = json.loads(messages[-1]["content"])
            self.calls.append(payload)
            assert "owned_keys" in payload
            data = {}
            for key, uid in payload["owned_keys"].items():
                # Valid context quotation but never the first owned row.
                other = payload["source_rows"][-1]
                data[key] = {"core": "core", "h1": "first", "h2": "",
                             "material_uncertainty": "", "incidental_uncertainty": "",
                             "support": [{"source_id": other["id"], "quote": other["source_text"]}]}
            return {**reply({"interpretation": data}), "_client_request_diagnostics": {
                "completion_attempts": [{"response_id": "synthetic-" + str(len(self.calls))}]}}
    client = InvalidCitation(lambda t, p: pytest.fail("Invalid interpretation cannot authorize proposal"))
    out, report = run(rows, client, cfg=cfg, checkpoint_path=tmp_path/"review.json")
    assert report["status"] == "completed_with_errors"
    assert report["api_calls"] == len(client.calls) == 2
    assert [attempt["stage"] for attempt in report["native_attempts"]] == [
        "interpretation", "interpretation_recovery"]
    assert report["interpretation_receipts"][0]["completed_requests"] == 2
    assert [row["translated_text"] for row in out] == ["One.", "Two."]


@pytest.mark.parametrize("accept", [True, False])
def test_budget_limited_initial_allocation_uses_existing_comparator_and_replays(tmp_path, accept):
    from nvidia_transcribe.subtitle_pipeline import validate_deferred_review
    rows = [row(0, "甲。", "A."), row(1, "乙。", "B.")]
    a, b = [r["id"] for r in rows]
    def propose(t, p):
        uid = t["utterance_id"]
        return {"corrected_text": "Refined A." if "supplementary_observations" in p else
                "Proposed " + uid, **({} if "supplementary_observations" in p else
                {"evidence_request": evidence_request(uid)})}
    def compare(p, kw):
        assert any(x["status"] == "batch_budget_exhausted" and x["target_id"] == b
                   for x in p["supplementary_observations"])
        return reply({"decisions": {c["key"]: assessment(
            "proposal" if accept or c["constituents"][0]["utterance_id"] == a else "original",
            "Fixture source-grounded comparison") for c in owned_blocks(p)}})
    cp = tmp_path / "progress.json"
    cfg = config(max_evidence_requests_per_batch=1)
    provider = Provider()
    out, report = run(rows, Model(propose, compare), cfg=cfg, evidence_provider=provider,
                      checkpoint_path=cp)
    limit = {"policy": "compare_initial_under_budget_limit", "target_ids": [b],
             "exhausted_ids": [b]}
    assert report["status"] == "completed"
    assert report["budget_limited_groups"] == [limit]
    assert report["supplementary_evidence_unresolved_count"] == 1
    assert report["supplementary_proposal_errors"] == []
    assert [uid for uid, _ in provider.requests] == [a]
    assert out[1]["translation_review_budget_limited"] == limit
    assert out[1]["translation_review_evidence"]["status"] == "batch_budget_exhausted"
    assert out[1]["translated_text"] == ("Proposed " + b if accept else "B.")
    assert not out[1].get("translation_review_discourse_terms")
    assert out[1]["source_text"] == rows[1]["source_text"]
    validate_deferred_review(out, report, {})
    replay = Model(lambda t, p: pytest.fail("Unexpected model request"))
    provider2 = Provider()
    again, receipt = run(rows, replay, cfg=cfg, evidence_provider=provider2,
                         checkpoint_path=cp)
    assert again == out and receipt["api_calls"] == 0 and receipt["cache_hits"] == 2
    assert not provider2.requests
    assert receipt["budget_limited_groups"] == [limit]
    bad = deepcopy(out)
    bad[1]["translation_review_evidence"]["status"] = "observed"
    with pytest.raises(RuntimeError, match="budget-limited"):
        validate_deferred_review(bad, report, {})
    # Rehashed persisted metadata cannot omit the exact wire limitation.
    doc = json.loads(cp.read_text())
    wrapped, = doc["records"].values()
    state = wrapped["record"]
    ref = state["entries"][b]["comparison_request_sha256"]
    record = state["requests"].pop(ref)
    payload = json.loads(record["messages"][-1]["content"])
    payload["supplementary_observations"] = [
        ob for ob in payload["supplementary_observations"] if ob.get("target_id") != b]
    record["messages"][-1]["content"] = json.dumps(payload)
    new_ref = digest(record)
    state["requests"][new_ref] = record
    for item in state["entries"].values():
        if item.get("comparison_request_sha256") == ref:
            item["comparison_request_sha256"] = new_ref
    wrapped["sha256"] = digest(state)
    cp.write_text(json.dumps(doc))
    replay = Model(lambda t, p: pytest.fail("Corrupted receipt cannot regenerate"))
    _, invalid = run(rows, replay, cfg=cfg, evidence_provider=Provider(), checkpoint_path=cp)
    assert invalid["status"] == "completed_with_errors"
    assert not replay.calls
    assert any("budget-limited comparison evidence mismatch" in err for err in invalid["errors"])


def test_budget_limited_group_requires_all_nominations_unattempted_and_changed():
    from nvidia_transcribe.translation_review import _budget_limited_group
    a, b = "a", "b"
    provider = Provider()
    def item(uid):
        nomination = evidence_request(uid)
        return {"changed": True, "evidence_request": nomination,
                "supplementary_observation": {"target_id": uid,
                    "request": {k: nomination[k] for k in ("kind", "reference_id", "question", "focus")},
                    "provider": provider.identity, "status": "batch_budget_exhausted"}}
    entries = {a: item(a), b: item(b)}
    assert _budget_limited_group([a,b], entries, provider)["exhausted_ids"] == [a,b]
    for status in ("observed", "acquisition_failed", "reference_untimed"):
        bad = deepcopy(entries)
        bad[b]["supplementary_observation"]["status"] = status
        assert _budget_limited_group([a,b], bad, provider) is None
    bad = deepcopy(entries)
    bad[b]["supplementary_observation"]["observations"] = [{"description": "invented"}]
    assert _budget_limited_group([a,b], bad, provider) is None
    bad = deepcopy(entries)
    for entry in bad.values():
        entry["changed"] = False
    assert _budget_limited_group([a,b], bad, provider) is None


@pytest.mark.parametrize("budget", [1, 2])
def test_budget_limit_is_whole_connected_allocation_not_partial(tmp_path, budget):
    from nvidia_transcribe.subtitle_pipeline import validate_deferred_review
    rows = [row(0, "好了。", "Fine.", start=1, end=2),
            row(1, "拿", "Take", start=10, end=11),
            row(2, "那个", "that.", start=11.1, end=12)]
    for group in connected_units.nominate(rows):
        record = {**connected_units.request_record(group, []),
                  "joint_mt": "Take that.", "joint_input_tokens": 8}
        for member in group:
            member["translation_unit_candidate"] = deepcopy(record)
    assert connected_units.groups(rows) == [[0], [1,2]]
    a,b,c = [r["id"] for r in rows]
    replacements = {a:"Fine.", b:"Pick up", c:"the item."}
    def propose(t,p):
        uid = t["utterance_id"]
        if "supplementary_observations" in p:
            assert uid == a
            return {"corrected_text": replacements[uid]}
        return {"corrected_text": replacements[uid],
                "evidence_request": evidence_request(uid)}
    provider = Provider()
    model = Model(propose)
    cfg = config(max_evidence_requests_per_batch=budget)
    cp = tmp_path/"review.json"
    out,report = run(rows,model,cfg=cfg,evidence_provider=provider,checkpoint_path=cp)
    assert len(provider.requests) == 1
    assert report["status"] == "completed"
    assert report["budget_limited_groups"] == [{"policy":"compare_initial_under_budget_limit",
        "target_ids":[b,c],"exhausted_ids":[b,c]}]
    assert [r["translated_text"] for r in out[1:]] == ["Pick up","the item."]
    assert out[1]["translation_unit"] == out[2]["translation_unit"]
    assert out[1]["translation_unit"]["selection"] == "jointly_adjudicated"
    replay=Model(lambda t,p:pytest.fail("Unexpected proposal"))
    replayed, receipt=run(rows,replay,cfg=cfg,evidence_provider=Provider(),checkpoint_path=cp)
    assert replayed==out and receipt["api_calls"]==0
    validate_deferred_review(out,report,{})


def test_budget_skip_preserves_remaining_slot_and_mixed_connected_group_stays_deferred(tmp_path):
    from nvidia_transcribe.subtitle_pipeline import validate_deferred_review
    rows = [row(0, "好了。", "Fine.", start=1, end=2),
            row(1, "拿", "Take", start=10, end=11),
            row(2, "那个", "that.", start=11.1, end=12),
            row(3, "走吧。", "Go.", start=25, end=26)]
    for group in connected_units.nominate(rows):
        record = {**connected_units.request_record(group, []),
                  "joint_mt": "Take that.", "joint_input_tokens": 8}
        for member in group:
            member["translation_unit_candidate"] = deepcopy(record)
    assert connected_units.groups(rows) == [[0], [1, 2], [3]]
    a, b, c, d = [r["id"] for r in rows]
    replacements = {a: "Fine.", b: "Pick up", c: "the item.", d: "Let's go."}
    def propose(t, p):
        uid = t["utterance_id"]
        if "supplementary_observations" in p:
            assert uid in (a, d)
            return {"corrected_text": "Let's head out." if uid == d else replacements[uid]}
        return {"corrected_text": replacements[uid], "evidence_request": evidence_request(uid)}
    # Budget 2: group [a] uses 1, connected [b, c] needs 2 (> 1 remaining) so it
    # skips without partial acquisition, leaving slot 2 usable by singleton [d].
    provider = Provider()
    cp = tmp_path / "skip.json"
    out, report = run(rows, Model(propose), cfg=config(max_evidence_requests_per_batch=2),
                      evidence_provider=provider, checkpoint_path=cp)
    assert [uid for uid, _ in provider.requests] == [a, d]
    assert report["status"] == "completed"
    assert report["budget_limited_groups"] == [{"policy": "compare_initial_under_budget_limit",
        "target_ids": [b, c], "exhausted_ids": [b, c]}]
    assert [r["translated_text"] for r in out[1:]] == ["Pick up", "the item.", "Let's head out."]
    validate_deferred_review(out, report, {})
    replayed, receipt = run(rows, Model(lambda t, p: pytest.fail("Unexpected proposal")),
                            cfg=config(max_evidence_requests_per_batch=2),
                            evidence_provider=Provider(), checkpoint_path=cp)
    assert replayed == out and receipt["api_calls"] == 0

    # A genuinely mixed connected group (one observed + one acquisition_failed)
    # still defers the complete connected allocation and preserves primary MT.
    class MixedProvider(Provider):
        def collect(self, uid, request):
            obs = super().collect(uid, request)
            if uid == c:
                obs["status"] = "acquisition_failed"
            return obs
    mixed_out, mixed_report = run(rows[:3], Model(propose), cfg=config(max_evidence_requests_per_batch=3),
                                  evidence_provider=MixedProvider(), checkpoint_path=tmp_path / "mixed.json")
    assert mixed_report["status"] == "completed_with_deferred_evidence"
    assert mixed_report["budget_limited_groups"] == []
    assert {x["target_id"] for x in mixed_report["supplementary_proposal_errors"]} == {b, c}
    assert [r["translated_text"] for r in mixed_out[1:]] == ["Take", "that."]
    assert not any("translation_comparative_review" in r for r in mixed_out[1:])
    validate_deferred_review(mixed_out, mixed_report, {})


def test_budget_limited_review_material_uncertainty_still_blocks_selection(tmp_path):
    from nvidia_transcribe.review_uncertainty import bind_review_uncertainty
    rows = [row(0,"甲。","A."),row(1,"乙。","B.")]
    rows[1]["source_quality_status"] = "unresolved_wording"
    rows = bind_review_uncertainty(rows, {"schema":"nemovox-current-source-quality/v1"})
    a,b = [r["id"] for r in rows]
    def propose(t,p):
        uid=t["utterance_id"]
        return {"corrected_text":"A." if uid==a else "Different lexical meaning.",
                **({} if "supplementary_observations" in p else
                   {"evidence_request":evidence_request(uid)})}
    def compare(payload, kwargs):
        return reply({"decisions":{c["key"]:{"reason":"Missing evidence cannot establish the new meaning.",
            "findings":[{"dimension":"meaning","criterion":"Unresolved lexical replacement",
            "source_basis":"Source uncertainty remains; nominated evidence was not acquired.",
            "materiality":"consequential","original":"supported","proposal":"uncertain"}]}
            for c in owned_blocks(payload)}})
    out,report=run(rows,Model(propose, compare),cfg=config(max_evidence_requests_per_batch=1),
                   evidence_provider=Provider(),checkpoint_path=tmp_path/"review.json")
    assert report["budget_limited_groups"][0]["exhausted_ids"] == [b]
    assert out[1]["translation_comparative_review"]["choice"] == "original"
    assert out[1]["translation_review_status"] == "review_rejected_comparative_preserved_machine_translation"
    assert out[1]["translated_text"] == "B."


@pytest.mark.parametrize("accept", [True, False])
@pytest.mark.parametrize("change", ["wording", "suppress", "reorder"])
def test_budget_limited_specialist_overlay_roundtrip(tmp_path, monkeypatch, accept, change):
    """Operator display authority does not rewrite historical model selection."""
    from nvidia_transcribe import subtitle_pipeline as pipeline
    from nvidia_transcribe.moss_recording import build_native_recording
    from specialist_fakes import install_mt, pipeline_bindings
    recording = build_native_recording({"path":"clip.wav"}, "zh", {"model":"local"},
        {"text":"[1][S01]好了。[2][10][S01]拿[11][11.1][S01]那个[12]",
         "generated_tokens":120,"max_new_tokens":4096,"prompt_len":200,
         "max_input_tokens":131072}, 30.0, "audio")
    a,b,c = [row["id"] for row in recording["utterances"]]
    raw = tmp_path/"recording.contract.json"
    raw.write_text(json.dumps(recording), encoding="utf-8")
    primary = {a:"Fine.",b:"Take",c:"that."}
    proposed = {a:"Fine.",b:"Pick up",c:"the item."}
    calls = install_mt(monkeypatch, primary)
    provider = Provider()
    monkeypatch.setattr("nvidia_transcribe.review_evidence.ReviewEvidenceProvider",
                        lambda **kwargs: provider)
    def propose(t,p):
        uid=t["utterance_id"]
        if "supplementary_observations" in p:
            assert uid==a
            return {"corrected_text":primary[uid]}
        return {"corrected_text":proposed[uid],"evidence_request":evidence_request(uid)}
    client=Model(propose,lambda p,kw: decisions(p,"proposal" if accept else "original"))
    cfg=pipeline.SubtitlePipelineConfig(source_quality="off",
        translation_review=config(max_evidence_requests_per_batch=1))
    outdir=tmp_path/"job"
    pipeline.generate_subtitles(recording_contract_path=raw,output_dir=outdir,
        **pipeline_bindings(monkeypatch,client,cfg))
    path=outdir/"translated.contract.json"
    original=json.loads(path.read_bytes())
    review=original["translation_review"]
    assert review["budget_limited_groups"]==[{"policy":"compare_initial_under_budget_limit",
        "target_ids":[b,c],"exhausted_ids":[b,c]}]
    old={row["id"]:row for row in original["utterances"]}
    assert old[b]["translated_text"]==(proposed[b] if accept else primary[b])
    assert len(provider.requests)==1
    override = ({"translated_text":"Operator wording."} if change=="wording" else
                {"suppress":True} if change=="suppress" else
                {"proposed_start_s":3,"proposed_end_s":4})
    overlay=tmp_path/"overlay.json"
    overlay.write_text(json.dumps({"entries":[{"id":c,**override}]}))
    rerender=replace(cfg,re_render_only=True)
    def forbidden(*args,**kwargs):
        pytest.fail("offline overlay must not invoke translation or review")
    monkeypatch.setattr(pipeline,"translate_utterances",forbidden)
    monkeypatch.setattr(pipeline,"review_translated_utterances",forbidden)
    pipeline.generate_subtitles(output_dir=outdir,
        config=replace(rerender,validation_overlay_path=overlay))
    retained=path.read_bytes()
    applied=json.loads(retained)
    after={row["id"]:row for row in applied["utterances"]}
    assert after[c]["translation_review_budget_limited"]==old[c]["translation_review_budget_limited"]
    assert after[c]["translation_review_evidence"]==old[c]["translation_review_evidence"]
    assert after[c]["machine_translated_text"]==old[c]["machine_translated_text"]
    assert applied["translation_review"]==review
    if change=="wording":
        assert after[c]["translated_text"]=="Operator wording."
    elif change=="suppress":
        assert after[c]["translated_text"]==""
    else:
        assert after[c]["source_start"]==3
    files={fmt:(outdir/f"clip.en.{fmt}").read_bytes() for fmt in ("srt","ass")}
    again=pipeline.generate_subtitles(output_dir=outdir,config=rerender)
    assert path.read_bytes()==retained and len(calls)==1 and len(provider.requests)==1
    assert again["translation_review"]["budget_limited_groups"]==review["budget_limited_groups"]
    assert all((outdir/f"clip.en.{fmt}").read_bytes()==data for fmt,data in files.items())
    bad=deepcopy(applied)
    target=next(row for row in bad["utterances"] if row["id"]==c)
    target["translation_review_evidence"]["status"]="observed"
    path.write_text(json.dumps(bad),encoding="utf-8")
    with pytest.raises((ValueError,RuntimeError),match="budget-limited"):
        pipeline.generate_subtitles(output_dir=outdir,config=rerender)
    assert all((outdir/f"clip.en.{fmt}").read_bytes()==data for fmt,data in files.items())


def test_material_repair_not_blocked_by_immaterial_difference():
    from nvidia_transcribe.review_execution import evaluate_findings
    repair = {"dimension":"meaning","criterion":"Recover the speech act",
              "source_basis":"Earlier reliable dialogue identifies the object",
              "original":"deficient","proposal":"supported","materiality":"consequential"}
    detail = {"dimension":"meaning","criterion":"Redundant incidental description",
              "source_basis":"Description omitted without changing the event",
              "original":"supported","proposal":"deficient","materiality":"minor"}
    value = {"reason":"Resolve the material ambiguity without redundant detail.",
             "findings":[repair,detail]}
    assert evaluate_findings(value)["choice"] == "proposal"
    detail["materiality"] = "consequential"
    assert evaluate_findings(value)["choice"] == "original"
    del detail["materiality"]
    assert evaluate_findings(value)["choice"] == "original"
    detail["materiality"] = "unknown"
    with pytest.raises(ValueError,match="invalid_keyed_comparison_finding"):
        evaluate_findings(value)


def test_ordinary_native_uses_contextual_policy_and_not_lexical_negation_veto(tmp_path):
    from nvidia_transcribe.review_authority import SOURCE_FIRST, COMPARISON
    rows = [row(0,"Il n'est jamais revenu.","He never came back.")]
    prompts=[]
    class Inspect(Model):
        def complete(self, *, messages, **kwargs):
            prompts.append(messages[0]["content"])
            return super().complete(messages=messages, **kwargs)
    def compare(payload, kwargs):
        assert len(owned_blocks(payload)) == 1
        finding = {"dimension":"readability","criterion":"Natural narrative register",
                   "source_basis":"Both renderings convey continued absence.",
                   "original":"deficient","proposal":"supported","materiality":"consequential"}
        return reply({"decisions":{c["key"]:{"reason":"Equivalent polarity; natural rendering.",
            "findings":[finding]} for c in owned_blocks(payload)}})
    cp=tmp_path/"review.json"
    client=Inspect(lambda t,p:{"corrected_text":"He stayed away for good."},compare)
    out, report=review_translated_utterances(rows,source_language="fr",config=config(),
                                           text_client=client,checkpoint_path=cp)
    assert SOURCE_FIRST in prompts[0] and COMPARISON in prompts[1]
    assert out[0]["translated_text"] == "He stayed away for good."
    assert out[0]["translation_review_polarity_nomination"] == "lexical_negative_changed"
    assert report["rejected_polarity"] == 0 and report["polarity_nominations"] == 1
    assert out[0]["source_text"] == rows[0]["source_text"]
    assert out[0]["machine_translated_text"] == rows[0]["machine_translated_text"]
    replay=Inspect(lambda t,p:pytest.fail("unexpected model call"),compare)
    again, summary=review_translated_utterances(rows,source_language="fr",config=config(),
                                              text_client=replay,checkpoint_path=cp)
    assert again==out and not replay.calls and summary["cache_hits"]==1


def test_ordinary_native_uncertainty_does_not_freeze_primary_lexical_tokens(tmp_path):
    from nvidia_transcribe.review_uncertainty import bind_review_uncertainty
    rows=[row(0,"明天出发。","We depart for Northport tomorrow.")]
    rows[0]["source_quality_status"]="unresolved_wording"
    rows=bind_review_uncertainty(rows,{"schema":"nemovox-current-source-quality/v1"})
    def compare(payload,kwargs):
        block,=owned_blocks(payload)
        assert block["constituents"][0]["unresolved_source_evidence"]
        return reply({"decisions":{block["key"]:{"reason":"Avoid an unsupported destination.",
            "findings":[{"dimension":"meaning","criterion":"Do not invent a destination",
            "source_basis":"Source establishes departure tomorrow, not Northport.",
            "original":"deficient","proposal":"supported","materiality":"consequential"}]}}})
    out,report=run(rows,Model(lambda t,p:{"corrected_text":"We leave tomorrow."},compare),
                   checkpoint_path=tmp_path/"review.json")
    assert out[0]["translated_text"]=="We leave tomorrow."
    assert out[0]["translation_review_uncertainty_nomination"]=="unresolved_source_material_lexical_change"
    assert report["uncertainty_nominations"]==1 and report["unresolved_source_rejections"]==0
    assert out[0]["review_source_uncertainty"]==rows[0]["review_source_uncertainty"]
    assert out[0]["source_text"]==rows[0]["source_text"]
    assert out[0]["machine_translated_text"]==rows[0]["machine_translated_text"]


@pytest.mark.parametrize("frame_id,text_kind,expected", [
    ("frame-1","dialogue_caption",1),
    ("frame-2","dialogue_caption",0),
    ("frame-1","other_text",0),
])
def test_independent_caption_gap_report_and_zero_call_toggle(tmp_path,monkeypatch,frame_id,text_kind,expected):
    """Real collector and report consumer; fixture vision, no new acquisition for M7."""
    from nvidia_transcribe import caption_gap_advisory, moss_recording, studio_review
    from nvidia_transcribe.semantic_processing import SemanticProcessingConfig
    rows=[row(0,"杯子。","Cup.",start=1,end=2),
          row(1,"走吧。","Go.",start=20,end=21)]
    uid=rows[0]["id"]
    body=caption_only_body()
    body["visible_text"][0].update(frame_ids=[frame_id],text_kind=text_kind)
    vision=FixtureVision(body)
    provider=visual_fixture(tmp_path,monkeypatch,rows,vision)
    def propose(t,p):
        assert "advisory_gap_candidates" not in p
        if t["utterance_id"]!=uid:
            return {"corrected_text":"Go."}
        result={"corrected_text":"Cup."}
        if "supplementary_observations" not in p:
            result["evidence_request"]={"kind":"visual","reference_id":uid,"question":"What is visible?",
                                        "reason":"Inspect the object context.","focus":"scene"}
        return result
    cp=tmp_path/"review.json"
    # Explicit off is the frozen ordinary control; omitted override is now
    # automatic. The inference and retained checkpoint must be identical.
    off=config(semantic_processing=SemanticProcessingConfig(advisory_gap_nomination=False))
    ordinary,report=run(rows,Model(propose),cfg=off,evidence_provider=provider,checkpoint_path=cp)
    assert report["status"]=="completed"
    assert len(vision.calls)==1 and len(report["supplementary_evidence"])==1
    assert "advisory_gap_candidates" not in report
    assert report["advisory_gap_admission"]["state"]=="disabled"
    original_checkpoint=cp.read_bytes()
    replay_provider=visual_fixture(tmp_path,monkeypatch,rows,FixtureVision(error=AssertionError("new vision")))
    client=Model(lambda *a:pytest.fail("M7 changed inference"))
    selected,new=run(rows,client,evidence_provider=replay_provider,checkpoint_path=cp)
    assert selected==ordinary and not client.calls and cp.read_bytes()==original_checkpoint
    assert len(new["advisory_gap_candidates"])==expected
    assert new["advisory_gap_admission"]=={"policy_version":1,"mode":"auto",
        "state":"advisory_available" if expected else "no_qualifying_point","candidates":expected}
    # An explicit request is still guarded and changes no inference identity.
    cfg=config(semantic_processing=SemanticProcessingConfig(advisory_gap_nomination=True))
    again,requested_report=run(rows,client,cfg=cfg,evidence_provider=replay_provider,checkpoint_path=cp)
    assert again==ordinary and not client.calls and cp.read_bytes()==original_checkpoint
    assert requested_report["advisory_gap_candidates"]==new["advisory_gap_candidates"]
    assert new["supplementary_evidence"]==report["supplementary_evidence"]
    assert all(g["speech_status"]=="unverified" and not g["canonical_source_changed"]
               for g in new["advisory_gap_candidates"])
    contract={**provider.contract,"utterances":selected,"translation_review":new}
    # The transport fixture is not a full MOSS recording contract; exercise
    # actual Studio replay/projection with only the upstream schema check stubbed.
    monkeypatch.setattr(moss_recording,"validate_moss_contract",lambda *a,**kw: None)
    page=studio_review.review_page(contract,json.loads(original_checkpoint),offset=0,limit=10)
    assert page["advisory_gap_candidates"]==new["advisory_gap_candidates"]
    abstained=deepcopy(contract)
    rev=abstained["translation_review"]
    rev["semantic_processing"].pop("advisory_gap_nomination")
    rev.pop("advisory_gap_candidates")
    rev["supplementary_evidence"]=[]
    rev["advisory_gap_admission"]={"policy_version":1,"mode":"auto","state":"no_observed_visual_receipts"}
    with pytest.raises(ValueError,match="evidence inventory mismatch"):
        studio_review.review_page(abstained,json.loads(original_checkpoint),offset=0,limit=10)
    if expected:
        from nvidia_transcribe.review_execution import visual_digest
        receipt=new["supplementary_evidence"][0]
        conflicting=deepcopy(receipt)
        cap=conflicting["visible_text"][0]
        cap["literal_text"]="Different visible literal"
        cap["caption_id"]="visible-"+digest({"media":conflicting["provider"]["media_sha256"],
            "record":{k:v for k,v in cap.items() if k!="caption_id"}})
        conflicting["observation_sha256"]=visual_digest(conflicting)
        assert len(caption_gap_advisory.gap_advisories(selected,[receipt,receipt]))==1
        assert caption_gap_advisory.gap_advisories(selected,[receipt,conflicting])==[]
        assert caption_gap_advisory.gap_advisories(selected+[{}],[receipt])==[]
        bad=deepcopy(new)
        bad["advisory_gap_candidates"]=[]
        with pytest.raises(ValueError,match="Final advisory gap projection mismatch"):
            caption_gap_advisory.validate_report(selected,bad)
        bad=deepcopy(new)
        bad["supplementary_evidence"][0]["target_id"]="other"
        with pytest.raises(ValueError,match="Gap evidence is not bound"):
            caption_gap_advisory.validate_report(selected,bad)
        # A mutually consistent final row/report is not the acquisition
        # authority. Even recomputed observation and caption hashes cannot
        # replace the original retained checkpoint receipt.
        forged=deepcopy(contract)
        forged["utterances"][0]["translation_review_evidence"]=conflicting
        forged["translation_review"]["supplementary_evidence"]=[conflicting]
        forged["translation_review"]["advisory_gap_candidates"]=caption_gap_advisory.gap_advisories(
            forged["utterances"],[conflicting])
        with pytest.raises(ValueError,match="matching checkpoint receipt"):
            studio_review.review_page(forged,json.loads(original_checkpoint),offset=0,limit=10)
        omitted=deepcopy(contract)
        omitted["translation_review"]["supplementary_evidence"]=[]
        omitted["translation_review"]["advisory_gap_candidates"]=[]
        with pytest.raises(ValueError,match="evidence inventory mismatch"):
            studio_review.review_page(omitted,json.loads(original_checkpoint),offset=0,limit=10)


def test_pressure_preview_from_unbound_primary_reaches_proposal_and_replay(tmp_path):
    from nvidia_transcribe import pressure_conditioning as pc, review_projection
    from nvidia_transcribe.semantic_processing import SemanticProcessingConfig
    from nvidia_transcribe.subtitles import SubtitleConfig
    rows=[row(0,"必须在桥关闭之前离开。","It is absolutely necessary to leave before the bridge closes.",
              start=1.0,end=3.1)]
    contract={"source_language":"zh","target_language":"en","source":{"duration_s":3.1},"utterances":rows}
    cfg=SubtitleConfig(ass_layout="standard",schedule_aware_dwell=True,min_display_s=.6,max_display_s=2.1)
    frozen=deepcopy(rows)
    budgets=pc.preview(contract,rows,cfg)
    uid=rows[0]["id"]
    assert set(budgets)=={uid} and rows==frozen
    assert pc.validate(rows,budgets)==budgets
    forged=deepcopy(budgets)
    forged[uid]["primary_sha256"]="0"*64
    with pytest.raises(ValueError,match="binding mismatch"):
        pc.validate(rows,forged)
    assert pc.preview(contract,rows,replace(cfg,schedule_aware_dwell=False))=={}
    adequate=[{**rows[0],"machine_translated_text":"Leave.","translated_text":"Leave."}]
    assert pc.preview(contract,adequate,cfg)=={}
    sem=SemanticProcessingConfig(staged_selection=True,comparison_context="practical",primary_pressure_conditioning=True)
    review_cfg=config(semantic_processing=sem)
    def propose(t,p):
        assert p["physical_display_budget"]==budgets
        return {"corrected_text":"We must leave before the bridge closes."}
    def compare(p,kw):
        return reply({"decisions":{c["key"]:{"preferred":"proposal","fallbacks":[],"vetoes":[],
                    "reason":"Complete meaning and concise realization."} for c in owned_blocks(p)}})
    cp=tmp_path/"pressure.json"
    client=Model(propose,compare)
    out,report=run(rows,client,cfg=review_cfg,checkpoint_path=cp,physical_display_budgets=budgets)
    assert report["status"]=="completed"
    assert out[0]["source_text"]==rows[0]["source_text"] and out[0]["machine_translated_text"]==rows[0]["machine_translated_text"]
    assert out[0]["translated_text"]=="We must leave before the bridge closes."
    assert report["physical_display_budgets"]==budgets
    review_projection.replay_comparisons({**contract,"utterances":out,"translation_review":report},json.loads(cp.read_text()))
    disabled=deepcopy(report)
    disabled["semantic_processing"].pop("primary_pressure_conditioning")
    disabled.pop("physical_display_budgets")
    with pytest.raises(ValueError,match="Final physical budget projection mismatch"):
        review_projection.replay_comparisons({**contract,"utterances":out,"translation_review":disabled},json.loads(cp.read_text()))
    replay=Model(lambda *a:pytest.fail("new replay inference"))
    again,_=run(rows,replay,cfg=review_cfg,checkpoint_path=cp,physical_display_budgets=budgets)
    assert again==out and not replay.calls
    with pytest.raises(ValueError,match="Unexpected disabled physical"):
        run(rows,replay,physical_display_budgets=budgets)


@pytest.mark.parametrize("translation_fails", [False,True])
def test_layout_is_measured_once_during_translation(tmp_path,monkeypatch,translation_fails):
    import threading
    from nvidia_transcribe import subtitle_pipeline as pipeline, presentation
    from nvidia_transcribe.moss_recording import build_native_recording
    from nvidia_transcribe.subtitles import SubtitleConfig
    from specialist_fakes import install_mt, pipeline_bindings

    media=tmp_path/"clip.mkv"
    media.write_bytes(b"recording-bound synthetic media fixture")
    source={"path":str(media),"content_sha256":hashlib.sha256(media.read_bytes()).hexdigest(),
            "fingerprint_sha256":"a"*64,"duration_s":30.0}
    recording=build_native_recording(source,"zh",{"model":"local"},
        {"text":"[1][S01]必须在桥关闭之前离开。[3.1]","generated_tokens":120,
         "max_new_tokens":4096,"prompt_len":200,"max_input_tokens":131072},30.0,"audio")
    raw=tmp_path/"recording.json"
    raw.write_text(json.dumps(recording),encoding="utf-8")
    primary="Leave before the bridge closes."
    install_mt(monkeypatch,{recording["utterances"][0]["id"]:primary})
    doc={"schema":presentation.SCHEMA,"media_fingerprint_sha256":source["fingerprint_sha256"],
         "media_content_sha256":source["content_sha256"],"duration_s":30.0,
         "frame_size":[1920,1080],"active_picture":None,"samples":[],
         "status":"sampled","caption_status":"unknown","known_scene_boundaries_s":[]}
    started,translated,calls=threading.Event(),threading.Event(),[]
    def observe(path,actual_source,*,intervals,cancelled):
        started.set()
        assert translated.wait(10)
        stopped=threading.Event()
        while translation_fails and not cancelled() and not stopped.wait(.01):
            pass
        calls.append((actual_source==source,bool(intervals),cancelled()))
        return deepcopy(doc)
    monkeypatch.setattr(presentation,"observe_media",observe)
    original=pipeline.translate_utterances
    def translate(*a,**kw):
        assert started.wait(10)
        try:
            if translation_fails:
                raise RuntimeError("translation failed")
            return original(*a,**kw)
        finally:
            translated.set()
    monkeypatch.setattr(pipeline,"translate_utterances",translate)
    cfg=pipeline.SubtitlePipelineConfig(source_quality="off",review_evidence="off",signs="off",
        translation_review=config(),subtitles=SubtitleConfig(ass_layout="auto"))
    client=Model(lambda t,p:{"corrected_text":primary})
    go=lambda:pipeline.generate_subtitles(media,recording_contract_path=raw,output_dir=tmp_path/"job",
        **pipeline_bindings(monkeypatch,client,cfg))
    if translation_fails:
        with pytest.raises(RuntimeError,match="translation failed"):
            go()
        assert not (tmp_path/"job"/"presentation.observations.json").exists()
    else:
        go()
        assert json.loads((tmp_path/"job"/"presentation.observations.json").read_text())==doc
    assert calls==[(True,True,translation_fails)]


@pytest.mark.parametrize("pressure_enabled,evidence_enabled", [(False,True),(True,True),(True,False)])
def test_fixed_layout_pressure_preserves_ordinary_presentation_acquisition(
        tmp_path,monkeypatch,pressure_enabled,evidence_enabled):
    from nvidia_transcribe import subtitle_pipeline as pipeline, presentation, pressure_conditioning
    from nvidia_transcribe.moss_recording import build_native_recording
    from nvidia_transcribe.semantic_processing import SemanticProcessingConfig
    from nvidia_transcribe.subtitles import SubtitleConfig
    from specialist_fakes import install_mt, pipeline_bindings

    media=tmp_path/"clip.mkv"
    media.write_bytes(b"recording-bound synthetic media fixture")
    source={"path":str(media),"content_sha256":hashlib.sha256(media.read_bytes()).hexdigest(),
            "fingerprint_sha256":"a"*64,"duration_s":30.0}
    recording=build_native_recording(source,"zh",{"model":"local"},
        {"text":"[1][S01]必须在桥关闭之前离开。[3.1]","generated_tokens":120,
         "max_new_tokens":4096,"prompt_len":200,"max_input_tokens":131072},30.0,"audio")
    raw=tmp_path/"recording.json"
    raw.write_text(json.dumps(recording),encoding="utf-8")
    uid=recording["utterances"][0]["id"]
    primary="It is absolutely necessary to leave before the bridge closes."
    install_mt(monkeypatch,{uid:primary})
    doc={"schema":presentation.SCHEMA,"media_fingerprint_sha256":source["fingerprint_sha256"],
         "media_content_sha256":source["content_sha256"],"duration_s":30.0,
         "frame_size":[1920,1080],"active_picture":None,"samples":[],
         "status":"sampled","caption_status":"unknown","known_scene_boundaries_s":[]}
    acquired=[]
    def observe(path,actual_source,*,intervals):
        assert Path(path)==media and actual_source==source
        assert intervals and all(a<b for a,b in intervals)
        acquired.append(path)
        return deepcopy(doc)
    from pathlib import Path
    monkeypatch.setattr(presentation,"observe_media",observe)
    provided=[]
    def provider(**kwargs):
        provided.append(kwargs["presentation_observations"])
        return Provider()
    monkeypatch.setattr("nvidia_transcribe.review_evidence.ReviewEvidenceProvider",provider)
    previewed=[]
    original_preview=pressure_conditioning.preview
    def preview(contract,rows,cfg,presentation=None):
        previewed.append(presentation)
        return original_preview(contract,rows,cfg,presentation)
    monkeypatch.setattr(pressure_conditioning,"preview",preview)
    semantic=SemanticProcessingConfig(staged_selection=True,comparison_context="practical",
                                      primary_pressure_conditioning=pressure_enabled)
    cfg=pipeline.SubtitlePipelineConfig(source_quality="off",review_evidence="auto" if evidence_enabled else "off",
        translation_review=config(semantic_processing=semantic),
        subtitles=SubtitleConfig(ass_layout="standard",schedule_aware_dwell=True,min_display_s=.6,max_display_s=2.1))
    outdir=tmp_path/"job"
    client=Model(lambda t,p:{"corrected_text":primary})
    pipeline.generate_subtitles(media,recording_contract_path=raw,output_dir=outdir,
        **pipeline_bindings(monkeypatch,client,cfg))
    assert len(acquired)==int(evidence_enabled)
    assert provided==([doc] if evidence_enabled else [])
    assert previewed==([doc if evidence_enabled else None] if pressure_enabled else [])
    if evidence_enabled:
        # A finished review leaves the captions it read in the shared document.
        # A rerun must get the first run's inputs, not the review's own output.
        monkeypatch.setattr(presentation,"verify_media_source",lambda *a,**kw:None)
        path=outdir/"presentation.observations.json"
        fact={"time_s":1.5,"frame_sha256":"b"*64,"evidence_sha256":"c"*64,"video_stream_index":0,
              "status":"absent","caption_ids":[],"contradictory":False,"source_language":"zh"}
        path.write_text(json.dumps({**doc,"video_stream_index":0,"caption_frame_observations":[fact]}))
        pipeline.generate_subtitles(media,recording_contract_path=raw,output_dir=outdir,
            **pipeline_bindings(monkeypatch,client,cfg))
        assert len(acquired)==1
        assert provided[1]=={**doc,"video_stream_index":0}
        assert previewed[1:]==([provided[1]] if pressure_enabled else [])
    assert (outdir/"presentation.observations.json").exists()==evidence_enabled
    final=json.loads((outdir/"translated.contract.json").read_text())
    assert final["utterances"][0]["machine_translated_text"]==primary
    assert final["utterances"][0]["translated_text"]==primary


@pytest.mark.parametrize("change",["none","superseded_fact","evidence_off","no_evidence_requests",
                                    "review_off","re_render"])
def test_rerun_of_a_finished_review_measures_and_delivers_one_presentation(tmp_path,monkeypatch,change):
    """A caption read during review must not change the review's own identity, and
    a retained measured choice must reach the renderer in the context it was measured in."""
    from nvidia_transcribe import subtitle_pipeline as pipeline, presentation, allocation_physics
    from nvidia_transcribe.caption_context import CAPTION_QUESTION
    from nvidia_transcribe.moss_recording import build_native_recording
    from nvidia_transcribe.subtitles import SubtitleConfig
    from nvidia_transcribe.review_execution import comparison_ownership
    from specialist_fakes import install_mt, pipeline_bindings
    from dataclasses import replace

    vision=FixtureVision({"observations":[],"visible_text":[],"caption_absent_frame_ids":["frame-2"]})
    seed=visual_fixture(tmp_path,monkeypatch,[],vision)
    media=seed.path
    source={"path":str(media),"content_sha256":seed.media_sha,"fingerprint_sha256":"a"*64,"duration_s":30.0}
    recording=build_native_recording(source,"zh",{"model":"local"},
        {"text":"[1][S01]必须在桥关闭之前离开。[3.1][15][S02]我们明天早上再去看望他。[17]","generated_tokens":120,
         "max_new_tokens":4096,"prompt_len":200,"max_input_tokens":131072},30.0,"audio")
    raw=tmp_path/"recording.json"
    raw.write_text(json.dumps(recording),encoding="utf-8")
    # One line keeps a measured choice; the captions are read for the other.
    uid,other=[u["id"] for u in recording["utterances"]]
    short="Leave before the bridge closes."
    visit="We will visit him tomorrow morning."
    install_mt(monkeypatch,{uid:"It is absolutely and unquestionably necessary for all of us to leave "
                                "from here before the bridge finally closes.",
                            other:visit})
    doc={"schema":presentation.SCHEMA,"media_fingerprint_sha256":source["fingerprint_sha256"],
         "media_content_sha256":source["content_sha256"],"duration_s":30.0,"video_stream_index":0,
         "frame_size":[1920,1080],"active_picture":None,"samples":[],"caption_observations":[],
         "status":"sampled","caption_status":"unknown","known_scene_boundaries_s":[]}
    monkeypatch.setattr(presentation,"observe_media",lambda *a,**kw:deepcopy(doc))
    monkeypatch.setattr(presentation,"verify_media_source",lambda *a,**kw:None)
    monkeypatch.setattr("nvidia_transcribe.review_evidence.ReviewEvidenceProvider",
        lambda **kw:ReviewEvidenceProvider(**{**kw,"review_resource":seed.review_resource,
            "visual_resource":seed.visual_resource,"acoustic_resource":None,"review_client":vision}))
    contexts=[]
    original=allocation_physics.physical_context_for
    def measured(*args):
        contexts.append(original(*args))
        return contexts[-1]
    monkeypatch.setattr(allocation_physics,"physical_context_for",measured)
    def plain(t,p):
        return {"corrected_text":short if t["utterance_id"]==uid else visit}
    def propose(t,p):
        if t["utterance_id"]==uid or "supplementary_observations" in p:
            return plain(t,p)
        return {**plain(t,p),"evidence_request":{
            "kind":"visual","reference_id":other,"question":CAPTION_QUESTION,"focus":"caption",
            "reason":"Confirm uncertain wording."}}
    def compare(payload,kw):
        aliases,_,_=comparison_ownership(payload,kw["response_format"]["schema"])
        supported={k:{"status":"supported","basis":"Authored assessment fixture."} for k in ("original","proposal")}
        finding={"criterion":"material relation","dimension":"meaning","original":"supported","proposal":"supported",
                 "materiality":"consequential","source_basis":"Leaving before closure is required."}
        return reply({"decisions":{k:{"findings":[finding],("owned_meaning" if "candidate_admission_policy" in payload
            else "allocation_adequacy"):supported,"reason":"Both preserve the required relation."} for k in aliases}})
    cfg=pipeline.SubtitlePipelineConfig(source_quality="off",signs="off",translation_review=config(),
        subtitles=SubtitleConfig(ass_layout="standard",schedule_aware_dwell=True,min_display_s=.6,max_display_s=2.1))
    outdir=tmp_path/"job"
    path=outdir/"presentation.observations.json"
    def generate(client,cfg):
        pipeline.generate_subtitles(media,recording_contract_path=raw,output_dir=outdir,
            **pipeline_bindings(monkeypatch,client,cfg))
        report=json.loads((outdir/"translated.contract.json").read_text())["translation_review"]
        check=json.loads((outdir/"subtitles.metadata.json").read_text()).get("physical_reconciliation_check") or {}
        return report,check.get("status")
    first=Model(propose,compare)
    report,delivery=generate(first,cfg)
    assert first.calls
    assert len(vision.calls)==1
    assert delivery=="verified"
    assert [s["disposition"] for s in report["physical_reconciliation"]["steps"]]==["retained"]
    saved={p:p.read_bytes() for p in (path,outdir/"translation-review.checkpoint.json")}
    assert json.loads(saved[path])["caption_frame_observations"]
    subtitles={p:p.read_bytes() for p in outdir.iterdir() if p.suffix in (".srt",".ass")}
    assert len(subtitles)==2

    if change in ("evidence_off","no_evidence_requests"):
        # A new review without evidence owns none of the captions an earlier one read.
        again=(replace(cfg,review_evidence="off") if change=="evidence_off" else
               replace(cfg,translation_review=replace(cfg.translation_review,max_evidence_requests_per_batch=0)))
        report,delivery=generate(Model(plain,compare),again)
        assert [s["disposition"] for s in report["physical_reconciliation"]["steps"]]==["retained"]
        assert delivery=="verified" and json.loads(path.read_bytes())==doc
    elif change=="review_off":
        generate(Model(lambda *_:pytest.fail("review is off")),
                 replace(cfg,translation_review=replace(cfg.translation_review,profile="off")))
        assert path.read_bytes()==saved[path]
    else:
        if change=="superseded_fact":
            old=json.loads(saved[path])
            old["caption_frame_observations"].append({**old["caption_frame_observations"][0],
                "time_s":20.0,"evidence_sha256":"c"*64})
            path.write_text(json.dumps(old))
        report,delivery=generate(Model(lambda *_:pytest.fail("finished review ran again")),
                                 replace(cfg,re_render_only=change=="re_render"))
        assert {p:p.read_bytes() for p in saved}==saved
        assert {p:p.read_bytes() for p in subtitles}==subtitles
        if change!="re_render":
            assert delivery=="verified" and report["status"]=="completed" and report["api_calls"]==0
            assert contexts[0] is not None and contexts[0].identity==contexts[1].identity
    assert len(vision.calls)==1


def test_scoped_ordinary_pressure_comparison_and_resume(tmp_path):
    from nvidia_transcribe import pressure_conditioning as pc, review_projection
    from nvidia_transcribe.subtitles import SubtitleConfig
    rows=[row(0,"必须在桥关闭之前离开。","It is absolutely necessary to leave before the bridge closes.",
              start=1.0,end=3.1)]
    contract={"source_language":"zh","target_language":"en","source":{"duration_s":3.1},"utterances":rows}
    budgets=pc.preview(contract,rows,SubtitleConfig(ass_layout="standard",schedule_aware_dwell=True,
                                                   min_display_s=.6,max_display_s=2.1))
    uid=rows[0]["id"]
    assert set(budgets)=={uid}
    review_cfg=config(max_evidence_requests_per_batch=0)
    candidate="Leave before the bridge closes."
    finding={"criterion":"complete_material_meaning","dimension":"meaning","materiality":"consequential",
             "source_basis":"Leaving before closure is required.","original":"supported","proposal":"supported"}
    def propose(target,payload):
        assert payload["physical_display_budget"]==budgets
        return {"corrected_text":candidate}
    def compare(payload,kw):
        assert payload["pressure_equivalence_targets"]==[uid]
        return reply({"decisions":{c["key"]:{"findings":[finding],"reason":"Both preserve the required relation."}
                                  for c in owned_blocks(payload)}})
    cp=tmp_path/"pressure-trial.json";client=Model(propose,compare)
    out,report=run(rows,client,cfg=review_cfg,checkpoint_path=cp,qualify_pressure=True,
                   physical_display_budgets=budgets)
    assert len(client.calls)==2 and report["status"]=="completed"
    assert report["pressure_qualification"]=="ordinary-pressure/v1"
    assert report["semantic_processing"].get("staged_selection",False) is False
    assert out[0]["translated_text"]==rows[0]["machine_translated_text"]
    assert out[0]["translation_reviewed_text"]==candidate
    actual={**contract,"utterances":out,"translation_review":report}
    proof=review_projection.replay_comparisons(actual,json.loads(cp.read_text()))
    assert proof["decisions"][0]["replayed_choice"]=="original"
    replay=Model(lambda *a:pytest.fail("Unexpected continuation inference"))
    again,rep=run(rows,replay,cfg=review_cfg,checkpoint_path=cp,qualify_pressure=True,
                  physical_display_budgets=budgets)
    assert again==out and rep["api_calls"]==0 and not replay.calls
    with pytest.raises(ValueError,match="Incompatible scoped pressure"):
        run(rows,replay,cfg=review_cfg,qualify_pressure=True,physical_display_budgets={})
    ordinary=Model(lambda t,p:{"corrected_text":rows[0]["machine_translated_text"]})
    _,off=run(rows,ordinary,cfg=review_cfg)
    assert "physical_display_budget" not in ordinary.calls[0]
    assert "pressure_qualification" not in off


def test_c2r_side_alternatives_keep_ordinary_projection_and_bound_comparison(tmp_path):
    from scripts import pressure_alternatives as pa
    from nvidia_transcribe import review_projection
    uid="event-00000"
    rows=[row(0,"橋が閉まる前に出てください。","Please make sure to leave before the bridge closes.")]
    ordinary="Please leave before the bridge closes."
    compact="Leave before bridge closure."
    coverage={"coverage":{"primary":"supported","ordinary":"supported","compact":"supported"},
              "findings":[{"criterion":"departure before closure","source_basis":"Source explicitly orders departure before closure.",
                           "primary":"supported","ordinary":"supported","compact":"supported"}],
              "basis":"All render the required relation."}
    finding={"criterion":"departure before closure","dimension":"meaning","materiality":"consequential",
             "source_basis":"Source explicitly orders departure before closure.","original":"supported","proposal":"supported"}
    class Wire:
        calls=0
        def complete(self,**kw):
            self.calls+=1
            p=json.loads(kw["messages"][-1]["content"])
            if "target_utterances" in p:
                assert set(p["compact_budgets"])=={uid}
                value={"reviews":[{"utterance_id":uid,"corrected_text":ordinary,"reason":"source",
                        "discourse_terms":[],"evidence_request":{"kind":"none","reference_id":"","question":"",
                        "reason":"text sufficient","focus":"none"}}],"compact_alternatives":{uid:compact}}
            else:
                assert p["compact_targets"][uid]["ordinary"]==ordinary
                assert p["compact_targets"][uid]["compact"]==compact
                value={"decisions":{block["key"]:{"findings":[finding],"reason":"Both preserve the relation."}
                                    for block in owned_blocks(p)},"compact_assessments":{uid:coverage}}
            result=reply(value);result["choices"][0]["message"]["role"]="assistant"
            return result
    proof={}
    wire=Wire();adapter=pa.AlternativeClient(wire,{uid:{"max_characters":25}},lambda i,p:proof.update({i:p}))
    cp=tmp_path/"c2r.json"
    cfg=config(max_evidence_requests_per_batch=0)
    out,report=run(rows,adapter,cfg=cfg,checkpoint_path=cp)
    assert report["status"]=="completed" and wire.calls==2
    assert out[0]["translated_text"]==rows[0]["machine_translated_text"]
    assert out[0]["translation_reviewed_text"]==ordinary
    assert adapter.candidates[uid]["compact"]==compact and adapter.assessments[uid]["value"]==coverage
    assert set(proof)=={1,2} and all(x["projection_applied"] for x in proof.values())
    assert "compact_assessments" not in json.loads(proof[2]["projected_choices"][0]["message"]["content"])
    result={"source_language":"zh","target_language":"en","utterances":out,"translation_review":report}
    replay=review_projection.replay_comparisons(result,json.loads(cp.read_text()))
    assert replay["decisions"][0]["replayed_choice"]=="original"
    again,rep=run(rows,Model(lambda *a:pytest.fail("Unexpected repeat")),cfg=cfg,checkpoint_path=cp)
    assert again==out and rep["api_calls"]==0


def test_c2r_no_ordinary_change_withholds_compact_without_new_judge(tmp_path):
    from scripts import pressure_alternatives as pa
    rows=[row(0,"行け。","Go.")]
    uid=rows[0]["id"]
    class Wire:
        calls=0
        def complete(self,**kw):
            self.calls+=1
            assert self.calls==1
            value={"reviews":[{"utterance_id":uid,"corrected_text":"Go.","reason":"source",
                        "discourse_terms":[],"evidence_request":{"kind":"none","reference_id":"","question":"",
                        "reason":"text sufficient","focus":"none"}}],"compact_alternatives":{uid:"Go"}}
            result=reply(value);result["choices"][0]["message"]["role"]="assistant"
            return result
    wire=Wire();adapter=pa.AlternativeClient(wire,{uid:{"max_characters":2}},lambda *a:None)
    out,report=run(rows,adapter,cfg=config(max_evidence_requests_per_batch=0),checkpoint_path=tmp_path/"no-change.json")
    assert report["status"]=="completed" and wire.calls==1
    assert out[0]["translated_text"]=="Go." and not adapter.assessments

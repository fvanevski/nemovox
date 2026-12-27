"""Application-owned C3 admission and actual canonical CPU review/replay."""
from copy import deepcopy
import json

import pytest

from nvidia_transcribe import adaptive_semantics as auto, practical_context as pc
from nvidia_transcribe.recording_context import RecordingContext, digest
from nvidia_transcribe.semantic_context import text_digest
from nvidia_transcribe.review_projection import replay_comparisons
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig
from nvidia_transcribe.source_interpretation import interpret_batch, RejectedInterpretationResponse
from nvidia_transcribe.review_execution import ReviewProgress
from test_recording_review import Model, config, reply, row, run
from test_semantic_processing import Client, view, settings


def test_noop_and_advanced_precedence():
    rows = [row(0,"Bonjour.","Hello.")]
    assert auto.ordinary(config(),rows)
    assert auto.ordinary(config(semantic_processing=SemanticProcessingConfig(advisory_gap_nomination=False)),rows)
    assert not auto.ordinary(config(context_mode="english"),rows)
    assert not auto.ordinary(config(profile="off"),rows)
    assert not auto.ordinary(config(semantic_processing=SemanticProcessingConfig(staged_selection=True)),rows)
    assert not auto.ordinary(config(),[])
    assert auto.plan_for_batch(None,None,{},[]) == {}


def test_actual_direct_source_exposure_and_resume(tmp_path):
    rows = [row(i,"短い会話"+str(i)+"。","Long English "*100) for i in range(12)]
    cfg = config(context_max_bytes=2048,batch_size=1,context_utterances_before=0,context_utterances_after=0)
    target={rows[5]["id"]}
    path=tmp_path/"review.json"
    model=Model(lambda t,p:{"corrected_text":"A supported candidate."})
    out,report=run(rows,model,cfg=cfg,checkpoint_path=path,target_utterance_ids=target,adaptive_semantics=True)
    assert report["status"]=="completed",report["errors"]
    assert len(model.calls)==2
    assert model.calls[0]["recording_context"]["coverage"]=="bounded"
    assert model.calls[1]["practical_context"]["route"]=="source_complete"
    assert model.calls[1]["recording_context"]["representation"]=="source"
    assert report["semantic_processing"].get("staged_selection",False) is False
    assert len(report["adaptive_semantics"]["batches"])==1
    replay=replay_comparisons({"utterances":out,"source_language":"zh","translation_review":report},json.loads(path.read_bytes()))
    assert replay["decisions"][0]["context_exposure"]["route"]=="source_complete"
    before=path.read_bytes()
    other=Model(lambda t,p:{"corrected_text":"Unexpected."})
    again,receipt=run(rows,other,cfg=cfg,checkpoint_path=path,target_utterance_ids=target,adaptive_semantics=True)
    assert again==out and not other.calls and path.read_bytes()==before
    bad=deepcopy(report)
    bad["adaptive_semantics"]["batches"].clear()
    with pytest.raises(ValueError,match="automatic semantic plan"):
        replay_comparisons({"utterances":out,"source_language":"zh","translation_review":bad},json.loads(before))


def test_unaffected_adaptive_context_control_retains_ordinary_checkpoint_identity(tmp_path):
    rows=[row(0,"Bonjour.","Hello.")]
    path=tmp_path/"review.json"
    ordinary=Model(lambda t,p:{"corrected_text":"Good morning."})
    # Isolate unchanged contextual admission from the intentionally changed
    # v4 comparison policy. The explicit zero is a matched diagnostic control.
    control=config(semantic_processing=SemanticProcessingConfig(corrective_realization_limit=0))
    out,rep=run(rows,ordinary,cfg=control,checkpoint_path=path)
    before=path.read_bytes()
    auto_model=Model(lambda t,p:{"corrected_text":"Unexpected."})
    actual,auto_report=run(rows,auto_model,cfg=control,checkpoint_path=path,adaptive_semantics=True)
    assert actual==out and not auto_model.calls
    assert auto_report["adaptive_semantics"]["batches"]=={}
    assert path.read_bytes()==before


def test_pressure_scope_rejects_unsafe_opportunity(tmp_path):
    from test_pressure_delivery import inputs
    from nvidia_transcribe.subtitles import SubtitleConfig
    r,_,budget,_=inputs()
    r.pop("translation_unit")
    model=Model(lambda t,p:{"corrected_text":"Close the door."})
    out,report=run([r],model,checkpoint_path=tmp_path/"review.json",
                   adaptive_semantics=True,physical_display_budgets={r["id"]:budget})
    assert report["status"]=="completed",report["errors"]
    assert model.calls[0]["physical_display_budget"]=={r["id"]:budget}
    assert report["physical_display_budgets"]=={r["id"]:budget}
    assert len(model.calls)==2 and "pressure_equivalence_targets" not in model.calls[1]
    replay_comparisons({"utterances":out,"source_language":"zh","translation_review":report},
                       json.loads((tmp_path/"review.json").read_bytes()))
    clipped={**budget,"interval_s":[1.,1.8]}
    with pytest.raises(ValueError,match="automatic pressure opportunity"):
        run([r],model,adaptive_semantics=True,physical_display_budgets={r["id"]:clipped})
    assert auto.pressure_allowed(config(),SubtitleConfig(),("srt","ass"))
    assert not auto.pressure_allowed(config(),SubtitleConfig(),("ass",))
    assert not auto.pressure_allowed(config(style="literal"),SubtitleConfig(),("srt","ass"))


def test_bound_interpretation_nomination_and_stale_citation():
    rows=[row(0,"明皇来了。","Emperor came."),row(1,"明皇走了。","Emperor left.")]
    r=rows[0]
    r["review_source_uncertainty"]={"schema":"nemovox-review-source-uncertainty/v1",
        "source_id":r["id"],"source_text_sha256":text_digest(r["source_text"]),
        "source_unit_ids":[],"source_truth_accepted":False,
        "source_quality_status":"","nominations":[{"kind":"entity_variant","proposal_id":"p",
        "citations":[{"source_id":r["id"],"character_span":[0,2],"quote":"明皇"}]}]}
    ctx=RecordingContext(rows,"bilingual",2048)
    assert auto.interpretation_nomination(rows,ctx,0,1,0,1)["context_reference_ids"]==[rows[1]["id"]]
    assert auto.first_interpretation(rows,ctx,[(0,1),(1,2)],config(),None) is None
    r["review_source_uncertainty"]["nominations"][0]["citations"][0]["quote"]="虚假"
    assert auto.interpretation_nomination(rows,ctx,0,1,0,1) is None


def test_conditional_adjudication_and_rejected_application_replay(tmp_path):
    v=view()
    progress=ReviewProgress(tmp_path/"review.json",False)
    state=progress.admit({"view":v},[],[])
    client=Client()
    advisory,attempts=interpret_batch(client,progress,state,v,settings(),conditional_adjudication=True)
    assert len(client.calls)==len(attempts)==1
    assert all(a["adjudication_request_sha256"] is None for a in advisory.values())
    fresh=Client()
    assert interpret_batch(fresh,progress,state,v,settings(),conditional_adjudication=True)[0]==advisory
    assert not fresh.calls
    state=progress.admit({"other":v},[],[])
    broken=Client(invalid="foreign")
    with pytest.raises(RejectedInterpretationResponse):
        interpret_batch(broken,progress,state,v,settings(),conditional_adjudication=True)
    with pytest.raises(RejectedInterpretationResponse):
        interpret_batch(fresh,progress,state,v,settings(),conditional_adjudication=True)
    assert not fresh.calls


def test_targeted_bounded_raw_source_requires_actual_relevant_additional_reference():
    rows=[row(i,"短い会話"+str(i)+"。","Long English "*100) for i in range(80)]
    ctx=RecordingContext(rows,"bilingual",2048)
    start,end=30,31
    ordinary=ctx.for_targets(start,end)
    base=pc.plan(ctx,start,end,0,0)
    assert base["initial"]["route"]=="local_first" and base["expanded"] is not None
    prior={r[0] for r in ordinary["dialogue"]}|{rows[start]["id"]}
    extra=({r[0] for r in base["expanded_context"]["dialogue"]}|{rows[start]["id"]})-prior
    assert extra
    assert pc.adaptive_plan(ctx,start,end,0,0,ordinary) is None
    plan=pc.adaptive_plan(ctx,start,end,0,0,ordinary,references=sorted(extra))
    assert plan and plan["initial"]["route"]=="adaptive_source_targeted"
    assert plan["expanded"] is None


def test_continuity_nomination_is_not_english_uniformity_authority():
    rows=[row(0,"明皇来了。","The emperor came."),row(1,"明皇走了。","The bright king left.")]
    term={"source":"明皇","english":"emperor","reference_ids":[rows[1]["id"]],
          "accepted_target_id":rows[0]["id"],"accepted_target_ids":[rows[0]["id"]],
          "interpretation":{"kind":"title","confidence":"supported","mentions":[]}}
    signals=auto.continuity_opportunities(rows[1:],[term])
    assert signals==[{"owner":rows[1]["id"],"prior_term_sha256":digest(term)}]
    assert not auto.continuity_opportunities(rows[:1],[term])
    assert not auto.continuity_opportunities(rows[1:],[{**term,"interpretation":{"confidence":"tentative"}}])


def test_actual_automatic_interpretation_adjudication_and_application_rejection(tmp_path):
    from test_recording_review import reply
    rows=[row(0,"明皇来了。","Emperor came."),row(1,"明皇走了。","Emperor left.")]
    r=rows[0]
    r["review_source_uncertainty"]={"schema":"nemovox-review-source-uncertainty/v1",
        "source_id":r["id"],"source_text_sha256":text_digest(r["source_text"]),
        "source_unit_ids":[],"source_truth_accepted":False,
        "source_quality_status":"","nominations":[{"kind":"entity_variant","proposal_id":"p",
        "citations":[{"source_id":r["id"],"character_span":[0,2],"quote":"明皇"}]}]}
    cfg=config(batch_size=1)
    class Integrated(Model):
        def __init__(self, rejected):
            super().__init__(lambda t,p:{"corrected_text":"A defensible candidate."})
            self.rejected=rejected
            self.advisory_calls=[]
        def complete(self, *, messages, **kwargs):
            p=json.loads(messages[-1]["content"])
            if "owned_keys" not in p:
                return super().complete(messages=messages,**kwargs)
            self.advisory_calls.append(p)
            sources={r["id"]:r["source_text"] for r in p["source_rows"]}
            stage="adjudication" if "hypotheses" in p else "interpretation"
            value={}
            for key,uid in p["owned_keys"].items():
                support=[{"source_id":uid,"quote":sources[uid]}]
                if self.rejected:
                    support=[{"source_id":"foreign","quote":"bad"}]
                value[key]=({"core":"core","h1":"first","h2":"second",
                             "material_uncertainty":"identity","incidental_uncertainty":"",
                             "support":support} if stage=="interpretation" else
                            {"choice":"unresolved","core":"core","reason":"ambiguity remains","support":support})
            return reply({stage:value})
    for rejected in (False,True):
        path=tmp_path/("rejected.json" if rejected else "accepted.json")
        model=Integrated(rejected)
        out,report=run(rows,model,cfg=cfg,checkpoint_path=path,adaptive_semantics=True)
        assert report["status"]=="completed",report["errors"]
        assert len(model.advisory_calls)==(1 if rejected else 2)
        assert len(report["interpretation_receipts"])==1
        assert ("source_interpretation_advisory" in model.calls[0]) is not rejected
        assert all("source_interpretation_advisory" not in call for call in model.calls[2:])
        assert ("translation_review_interpretation" in out[0]) is not rejected
        assert "translation_review_interpretation" not in out[1]
        before=path.read_bytes()
        replay_comparisons({"utterances":out,"source_language":"zh","translation_review":report},
                           json.loads(before))
        second=Integrated(rejected)
        again,rep=run(rows,second,cfg=cfg,checkpoint_path=path,adaptive_semantics=True)
        assert again==out and not second.calls and not second.advisory_calls and path.read_bytes()==before

def test_public_controls_default_to_auto_and_allow_explicit_off():
    from nvidia_transcribe.cli import build_parser
    from nvidia_transcribe.studio_api import Options
    from nvidia_transcribe.subtitle_pipeline import SubtitlePipelineConfig
    parser=build_parser()
    args=["generate-subtitles","--output-dir","unused"]
    assert parser.parse_args(args).adaptive_semantics=="auto"
    assert parser.parse_args(args+["--adaptive-semantics","off"]).adaptive_semantics=="off"
    assert Options().adaptive_semantics=="auto"
    assert Options(adaptive_semantics="off").model_dump()["adaptive_semantics"]=="off"
    assert SubtitlePipelineConfig().adaptive_semantics=="auto"
    assert SubtitlePipelineConfig(adaptive_semantics="off").adaptive_semantics=="off"
    with pytest.raises(ValueError,match="Unsupported adaptive semantic mode"):
        SubtitlePipelineConfig(adaptive_semantics="always")


def test_continuity_word_boundary_does_not_nominate_existing_exact_term():
    rows=[row(0,"明皇来了。","The emperor came."),row(1,"明皇走了。","The emperor left.")]
    term={"source":"明皇","english":"emperor","reference_ids":[rows[1]["id"]],
          "accepted_target_ids":[rows[0]["id"]],
          "interpretation":{"kind":"title","confidence":"supported","mentions":[]}}
    assert auto.continuity_opportunities(rows[1:],[term])==[]


@pytest.mark.parametrize("use", ["interpretation", "adjudication"])
@pytest.mark.parametrize("first", ["refused", "answered"])
def test_changed_interpretation_settings_start_the_automatic_stage_again(tmp_path, first, use):
    from nvidia_transcribe.ninfer_messages_client import RequestNotSent
    from nvidia_transcribe.reasoning_uses import ReasoningUses
    rows = [row(0, "明皇来了。", "Emperor came."), row(1, "明皇走了。", "Emperor left.")]
    rows[0]["review_source_uncertainty"] = {
        "schema": "nemovox-review-source-uncertainty/v1", "source_id": rows[0]["id"],
        "source_text_sha256": text_digest(rows[0]["source_text"]), "source_unit_ids": [],
        "source_truth_accepted": False, "source_quality_status": "",
        "nominations": [{"kind": "entity_variant", "proposal_id": "p", "citations": [
            {"source_id": rows[0]["id"], "character_span": [0, 2], "quote": "明皇"}]}]}

    class Staged(Model):
        def __init__(self, budget, refuse=False):
            super().__init__(lambda t, p: {"corrected_text": "A defensible candidate."})
            self.reasoning_uses = ReasoningUses.from_mapping({use: {"thinking_budget": budget}}, {})
            self.refuse, self.interpretations = refuse, 0

        def for_use(self, name):
            return self

        def complete(self, *, messages, **kwargs):
            payload = json.loads(messages[-1]["content"])
            if "owned_keys" not in payload:
                return super().complete(messages=messages, **kwargs)
            stage = "adjudication" if "hypotheses" in payload else "interpretation"
            self.interpretations += stage == use
            if self.refuse and stage == use:
                raise RequestNotSent("refused")
            sources = {r["id"]: r["source_text"] for r in payload["source_rows"]}
            answer = ({"core": "core", "h1": "first", "h2": "second", "material_uncertainty": "identity",
                       "incidental_uncertainty": ""} if stage == "interpretation"
                      else {"choice": "unresolved", "core": "core", "reason": "a"})
            return reply({stage: {key: {**answer, "support": [{"source_id": uid, "quote": sources[uid]}]}
                                  for key, uid in payload["owned_keys"].items()}})

    def review(model):
        path = tmp_path / "review.json"
        out, report = run(rows, model, cfg=config(batch_size=1), checkpoint_path=path, adaptive_semantics=True)
        if report["status"] == "completed":  # offline checks use the recorded settings
            replay_comparisons({"utterances": out, "source_language": "zh", "translation_review": report},
                               json.loads(path.read_bytes()))
        return report["status"]

    model = Staged(1024, refuse=first == "refused")
    assert (review(model) == "completed") == (first == "answered") and model.interpretations == 1
    changed = Staged(2048)
    assert review(changed) == "completed" and changed.interpretations == 1
    same = Staged(2048)
    assert review(same) == "completed" and same.interpretations == 0

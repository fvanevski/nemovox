"""Production pre-MT caption admission, provenance and translation regressions."""
from copy import deepcopy
import pytest

from nvidia_transcribe import source_captions as c, source_recovery as p
from nvidia_transcribe import source_recovery_runtime as runtime
from nvidia_transcribe.review_execution import visual_digest
from nvidia_transcribe.source_assessment import _source_identity
from test_source_recovery import native, obs, independent, case
from test_specialist_translation import fake_worker, translate


def observation(recording, texts, seeks, *, absent=(), kind="dialogue_caption"):
    frames=[{"id":f"f{i}","requested_seek_s":t,"sha256":f"{i+1:064x}"} for i,t in enumerate(seeks)]
    literals=[]
    for i,text in enumerate(texts):
        literals.append({"caption_id":f"caption-{i}","literal_text":text,"frame_ids":[f"f{i}"],
                         "frame_sha256":[frames[i]["sha256"]],"text_kind":kind,
                         "source_language_match":True,"uncertainty":""})
    r={"status":"observed","kind":"visual","focus":c.CAPTION_FOCUS,
       "provider":{"media_sha256":recording["source"]["content_sha256"],
                   "source_language":"zh","visual_resource":"r"},
       "visual_stream":{"selector":"0:V:0","container_index":0},
       "frames":frames,"observations":[],"visible_text":literals,
       "caption_absent_frame_ids":list(absent)}
    r["observation_sha256"]=visual_digest(r)
    return {"window":[min(seeks)-.1,max(seeks)+.1],"observation":r}


def doc(recording, records):
    binding={"native_source_identity":_source_identity(recording),
             "media_sha256":recording["source"]["content_sha256"],"language":"zh",
             "duration_s":recording["native_dialogue"]["decoded_duration_s"],"runtime":"r",
             "stream":0,"plan":{"discovery":[r["window"] for r in records],"targeted":[]}}
    return c._document(binding,records,"complete",recording)


def test_caption_nomination_requires_distinct_positive_acoustic_occurrence():
    n=native()
    d=doc(n,[observation(n,["我同意"],[9])])
    candidates=c.validate_document(n,d)
    assert candidates[0]["kind"]=="uncovered"
    windows,_=p.windows(n,{"investigation_nominations":[]},[],[],caption_candidates=candidates)
    w=next(w for w in windows if any(r["kind"]=="caption" for r in w["reasons"]))
    m=obs("m","我同意",8.8,9.4)
    i=independent("i","我同意",8.9,9.5)
    data={"window":w,"moss":[m],"independent":[i]}
    rows,decisions=p.reconcile(n,[data],[],[],caption_candidates=candidates)
    assert len(rows)==len(n["utterances"])+1
    new=next(r for r in rows if r["id"].startswith("recovered-"))
    assert new["speaker_id"].startswith("unknown-")
    assert [new["source_start"],new["source_end"]]==[8.8,9.4]
    assert new["source_lineage"]["evidence"]["caption_candidate_id"]==candidates[0]["id"]
    assert new["source_words"]==[]
    for changed in ([],[independent("i","我不同意",8.9,9.5)],
                    [independent("i","我同意",8.9,9.5,avg_logprob=-1.4)]):
        assert p.reconcile(n,[{**data,"independent":changed}],[],[],caption_candidates=candidates)[1]==[]
    assert p.reconcile(n,[data],[],[],caption_candidates=[])[1]==[]


def test_clause_polarity_graphics_and_temporal_dedup():
    n=native("[2][S0]我不同意，先回去[5]")
    a=observation(n,["先回去","先回去","我同意"],[3,3.3,4])
    candidates=c.project(n,[a],0)["candidates"]
    assert {x["kind"] for x in candidates}=={"represented_or_lead_in","lexical_alternative"}
    assert len(next(x for x in candidates if x["kind"]=="represented_or_lead_in")["points"])==2
    graphic=observation(n,["广告"],[9],kind="other_text")
    assert not c.project(n,[graphic],0)["candidates"]
    contradictory=observation(n,["先回去"],[3],absent=["f0"])
    result=c.project(n,[a,contradictory],0)
    assert any(r["reason"]=="contradictory_absence_across_windows" for r in result["rejected"])


def test_lexical_admission_requires_full_owned_segment_and_three_way_agreement():
    n=native("[2][S0]我同意[5]")
    candidates=c.validate_document(n,doc(n,[observation(n,["我不同意"],[3])]))
    w=case([obs("m","我不同意",2,5)],[independent("i","我不同意",2,5)],"caption",[2,5])
    w["window"]["reasons"][0]["caption_candidate_id"]=candidates[0]["id"]
    rows,decisions=c.lexical_corrections(n,n["utterances"],[],[w],[[2,5]],candidates)
    assert len(decisions)==1 and decisions[0]["kind"]=="caption_lexical"
    assert rows[0]["source_text"]=="我不同意"
    assert p.interval(rows[0])==p.interval(n["utterances"][0])
    assert rows[0]["speaker_id"]==n["utterances"][0]["speaker_id"]
    assert n["utterances"][0]["source_text"]=="我同意"
    w["independent"][0]["source_end"]=3
    assert not c.lexical_corrections(n,n["utterances"],[],[w],[[2,5]],candidates)[1]


def test_advisory_literal_mt_bound_and_resume(tmp_path,monkeypatch):
    n=native("[2][S0]我同意[5]")
    d=doc(n,[observation(n,["我不同意"],[3])])
    candidates=c.validate_document(n,d)
    rows=c.bind_rows(n["utterances"],candidates,[])
    assert rows[0]["source_text"]=="我同意"
    assert c.row_evidence(rows[0])["alternatives"][0]["source_truth_accepted"] is False
    ledger=runtime.build_interpretation(n,rows,[],acquisition={"caption_document":d,
             "caption_case_observations":[],"case_observations_sha256":p.digest([]),
             "caption_speech_intervals":[],"overlap_intervals":[],"voice_advice":[]})
    runtime.validate_interpretation(ledger)
    broken=deepcopy(ledger)
    broken["utterances"][0]["source_caption_evidence"]["alternatives"][0]["literal"]="无关"
    with pytest.raises(ValueError):
        runtime.validate_interpretation(broken)
    calls=fake_worker(monkeypatch)
    path=tmp_path/"mt.json"
    result=translate(rows,path,language="zh",resume=True)
    # The ordinary translation API returns translated rows plus summary.
    out,summary=result
    assert len(out)==1 and out[0]["source_text"]=="我同意"
    assert len(out[0]["source_caption_mt"])==1
    assert len(calls)==1 and len(calls[0][1])==2
    translate(rows,path,language="zh",resume=True)
    assert len(calls)==1


def test_unknown_attempt_blocks_new_work(tmp_path):
    (tmp_path/".source-captions.pending").write_text("{}")
    with pytest.raises(ValueError,match="Unresolved source-caption"):
        c.check_pending(tmp_path)


def test_document_media_and_completion_binding():
    n=native()
    d=doc(n,[observation(n,["我同意"],[9])])
    d["body"]["records"]=[]
    d["sha256"]=c.digest(d["body"])
    with pytest.raises(ValueError,match="completion"):
        c.validate_document(n,d)


def test_cli_studio_opt_in_does_not_change_default():
    from nvidia_transcribe.cli import build_parser
    from nvidia_transcribe.studio_api import Options
    assert build_parser().parse_args(["generate-subtitles","--output-dir","x"]).source_quality=="auto"
    assert build_parser().parse_args(["generate-subtitles","--output-dir","x","--source-quality","multimodal"]).source_quality=="multimodal"
    assert Options().source_quality=="auto"
    assert Options(source_quality="multimodal").source_quality=="multimodal"


def test_acquisition_resume_failed_and_unknown(tmp_path,monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace
    from nvidia_transcribe import resource_lifecycle as life, review_evidence, moss_recording
    media=tmp_path/"clip"
    media.write_bytes(b"synthetic")
    n=native(source={"path":str(media),"content_sha256":c.file_sha(media),"selected_audio_stream":0})
    monkeypatch.setattr(moss_recording,"validate_moss_contract",lambda *a,**kw:None)
    monkeypatch.setattr(c,"visual_stream_index",lambda path:0)
    calls=[]
    class Client:
        execution_fingerprint="r"
        def bind_native_attempt_journal(self,path): pass
    @contextmanager
    def managed(*args,**kw):
        yield Client()
    monkeypatch.setattr(life,"managed_text_client",managed)
    class Provider:
        def __init__(self,**kw):
            self.identity={"media_sha256":n["source"]["content_sha256"],"source_language":"zh","visual_resource":"r"}
        def inspect_caption_window(self,w):
            calls.append(w)
            raise ValueError("Known invalid response")
    monkeypatch.setattr(review_evidence,"ReviewEvidenceProvider",Provider)
    r=SimpleNamespace(adapter="ninfer_qwen4",fingerprint=lambda:"resource")
    kw={"media_path":media,"resources":{"translation_review":r},"lifecycle":object(),"output_dir":tmp_path/"job"}
    d=c.acquire(n,{"investigation_nominations":[]},**kw)
    assert len(calls)<=4 and calls
    assert not d["body"]["projection"]["candidates"]
    assert all(x["observation"]["status"] in ("acquisition_failed","deferred_no_positive_caption") for x in d["body"]["records"])
    count=len(calls)
    assert c.acquire(n,{"investigation_nominations":[]},**kw)==d
    assert len(calls)==count
    def unknown(self,w):
        raise life.ResourceLifecycleError("ninfer_native_attempt_unverified")
    monkeypatch.setattr(Provider,"inspect_caption_window",unknown)
    kw["output_dir"]=tmp_path/"unknown"
    with pytest.raises(life.ResourceLifecycleError):
        c.acquire(n,{},**kw)
    with pytest.raises(ValueError,match="Unresolved source-caption"):
        c.acquire(n,{},**kw)
    monkeypatch.setattr(c,"visual_stream_index",lambda path:None)
    kw["output_dir"]=tmp_path/"audio"
    assert c.acquire(n,{},**kw)["body"]["status"]=="no_video"


def test_partial_literal_is_not_competing_polarity_or_mt():
    n=native("[2][S0]我可能不同意[5]")
    candidates=c.project(n,[observation(n,["我可能"],[3])],0)["candidates"]
    assert candidates[0]["kind"]=="incomplete_literal"
    assert c.bind_rows(n["utterances"],candidates,[])==n["utterances"]
    assert c.mt_alternatives(c.bind_rows(n["utterances"],candidates,[]))==[]
    assert p.windows(n,{},[],[],caption_candidates=candidates)==p.windows(n,{},[],[])


def test_short_distinct_literal_remains_advisory():
    n=native("[2][S0]正门[5]")
    candidates=c.project(n,[observation(n,["阵门"],[3])],0)["candidates"]
    assert candidates[0]["kind"]=="lexical_alternative"
    assert len(c.mt_alternatives(c.bind_rows(n["utterances"],candidates,[])))==1


def test_routing_uses_material_gaps_in_both_halves_not_first_hint():
    n=native("[1][S0]对话[2]",duration=120.)
    report={"investigation_nominations":[
        {"kind":"speech_activity_outside_native_events","start_s":s,"end_s":e,
         "singing_overlap_s":sing,"music_overlap_s":0}
        for s,e,sing in [(3.,4.,1.),(25.,27.,0.),(85.,87.,0.)]]}
    plan=c.plan_windows(n,report)
    assert len(plan["discovery"])<=4
    assert len(plan["discovery"])+len(plan["targeted"])<=8
    assert any(a<=26<=b for a,b in plan["discovery"])
    assert any(a<=86<=b for a,b in plan["discovery"])


def test_lexical_caption_does_not_displace_ordinary_full_budget():
    n=native("[2][S0]正门[5]",duration=120.)
    report={"investigation_nominations":[
        {"kind":"speech_activity_outside_native_events","start_s":float(i),
         "end_s":i+.5} for i in range(10,100,5)]}
    base,_=p.windows(n,report,[],[])
    assert len(base)==p.MAX_WINDOWS
    candidates=c.project(n,[observation(n,["阵门"],[3])],0)["candidates"]
    changed,deferred=p.windows(n,report,[],[],caption_candidates=candidates)
    assert [w["id"] for w in changed]==[w["id"] for w in base]
    assert any(r.get("caption_candidate_id")==candidates[0]["id"] for r in deferred)


def test_exact_visual_reuse_requires_projected_dialogue_owner():
    from nvidia_transcribe.review_evidence import ReviewEvidenceProvider, visual_seeks
    from nvidia_transcribe.caption_context import CAPTION_QUESTION
    from nvidia_transcribe.translation_review import _available_captions
    n=native("[2][S0]正门[5]")
    row=n["utterances"][0]
    uid=row["id"]
    seeks=[round(x,3) for x in visual_seeks(2,5,30,6,c.CAPTION_FOCUS)]
    record=observation(n,["阵门","正"],seeks)
    receipt=record["observation"]
    for lit in receipt["visible_text"]:
        lit["related_occurrence_ids"]=[uid]
    receipt["observation_sha256"]=visual_digest(receipt)
    projected=c.project(n,[record],0)
    provider=ReviewEvidenceProvider.__new__(ReviewEvidenceProvider)
    provider.available=True
    provider.rows={uid:row}
    provider.duration=30
    provider.max_frames=6
    provider.identity={"visual_resource":"r"}
    provider.source_caption_receipts=[receipt]
    provider.source_caption_document={"body":{"projection":projected}}
    request={"kind":"visual","focus":c.CAPTION_FOCUS,"reference_id":uid,"question":CAPTION_QUESTION}
    assert provider.reusable_caption(uid,request)==receipt
    assert provider.eligible_retained_caption_ids(uid,receipt)==["caption-0"]
    bound={**receipt,"source_caption_reuse_sha256":receipt["observation_sha256"],
           "source_caption_eligible_ids":["caption-0"]}
    assert list(_available_captions({"utterance_id":uid,"start":2,"end":5},[bound]))==["caption-0"]
    provider.source_caption_document={"body":{"projection":{"candidates":[]}}}
    assert provider.reusable_caption(uid,request) is None


def test_repeated_unowned_caption_can_nominate_with_one_displacement():
    n=native("[2][S0]正门[5]",duration=120.)
    report={"investigation_nominations":[
        {"kind":"speech_activity_outside_native_events","start_s":float(i),
         "end_s":i+.5} for i in range(10,100,5)]}
    base,_=p.windows(n,report,[],[])
    candidates=c.project(n,[observation(n,["等一下","等一下"],[110.,110.5])],0)["candidates"]
    changed,deferred=p.windows(n,report,[],[],caption_candidates=candidates)
    assert len(changed)<=p.MAX_WINDOWS
    assert sum(w["end_sample"]-w["start_sample"] for w in changed)<=p.MAX_SECONDS*p.RATE
    assert len({w["id"] for w in base}-{w["id"] for w in changed})<=1
    assert any(r.get("caption_candidate_id")==candidates[0]["id"] for w in changed for r in w["reasons"])


def typed(record, readability, modality, note):
    literal=record["observation"]["visible_text"][0]
    literal.update(literal_readability=readability, visual_modality=modality, uncertainty=note)
    record["observation"]["observation_sha256"]=visual_digest(record["observation"])
    return record


def test_typed_readability_is_independent_of_explanatory_note():
    n=native("[2][S0]正门[5]")
    a=typed(observation(n,["阵门"],[3]),"clear","dialogue","Clearly legible; may abridge speech.")
    candidates=c.validate_document(n,doc(n,[a]))
    assert candidates[0]["kind"]=="lexical_alternative"
    assert len(c.mt_alternatives(c.bind_rows(n["utterances"],candidates,[])))==1
    b=typed(observation(n,["阵门"],[3]),"clear","ambiguous","May be a scene label.")
    assert c.discovery_signal(n,[b],0)
    assert c.project(n,[b],0)["candidates"]==[]
    assert c.bind_rows(n["utterances"],[],[])==n["utterances"]
    partial=typed(observation(n,["阵"],[3]),"partial","dialogue","Obscured character.")
    assert c.discovery_signal(n,[partial],0)
    assert not c.project(n,[partial],0)["candidates"]
    label=typed(observation(n,["阵门"],[3],kind="other_text"),"clear","scene_label","")
    assert not c.discovery_signal(n,[label],0)
    conflicting=typed(observation(n,["阵门"],[3],absent=["f0"]),"clear","ambiguous","")
    assert not c.discovery_signal(n,[conflicting],0)
    legacy=observation(n,["阵门"],[3])
    legacy["observation"]["visible_text"][0]["uncertainty"]="Legible but qualified"
    legacy["observation"]["observation_sha256"]=visual_digest(legacy["observation"])
    assert not c.discovery_signal(n,[legacy],0)
    invalid=typed(observation(n,["阵门"],[3]),"clear","scene_label","")
    with pytest.raises(ValueError,match="typed visual literal"):
        c.project(n,[invalid],0)


def test_presentation_prior_uses_discovery_slots_without_losing_gap_control():
    n=native("[1][S0]对话[2]",duration=120.)
    report={"investigation_nominations":[
        {"kind":"speech_activity_outside_native_events","start_s":s,"end_s":e}
        for s,e in [(25.,27.),(85.,87.)]]}
    presentation={"samples":[{"time_s":42.,"caption_candidates":[{"region":"sample"}]},
                             {"time_s":101.,"caption_candidates":[{"region":"sample"}]}]}
    plan=c.plan_windows(n,report,presentation)
    assert all(any(a<=t<=b for a,b in plan["discovery"]) for t in (26,42,86,101))
    assert len(plan["discovery"])==4
    assert len(plan["discovery"])+len(plan["targeted"])<=8

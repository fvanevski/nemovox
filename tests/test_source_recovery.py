"""CPU regression coverage of source interpretation, admission and lineage."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import wave

import pytest

from nvidia_transcribe import source_recovery as p
from nvidia_transcribe import source_recovery_runtime as rt
from nvidia_transcribe.media import compute_file_sha256
from nvidia_transcribe.moss_recording import build_native_recording
from nvidia_transcribe.source_assessment import assess_native_dialogue
from nvidia_transcribe.model_resources import load_model_resources, ResourceConfigError


def native(text="[2][S0]原始对话[5]", duration=30.,source=None):
    g={"text":text,"generated_tokens":100,"max_new_tokens":4096,
       "prompt_len":200,"max_input_tokens":131072}
    return build_native_recording(source or {"path":"clip.wav","content_sha256":"media",
            "selected_audio_stream":0},"zh",{"model":"test"},g,duration,"audio")


def obs(uid,text,s,e,speaker="S0",**extra):
    return {"id":uid,"source_text":text,"source_start":s,"source_end":e,"speaker_id":speaker,**extra}


def independent(uid,text,s,e,**extra):
    return obs(uid,text,s,e,**{"no_speech_prob":.01,"avg_logprob":-.3,**extra})


def case(moss,other,kind,span,ids=(),window=(0,20)):
    return {"window":{"id":"window","start_sample":round(window[0]*p.RATE),
                      "end_sample":round(window[1]*p.RATE),
                      "reasons":[{"kind":kind,"interval":list(span),"native_ids":list(ids)}]},
            "moss":moss,"independent":other}


def test_overlap_nomination_inside_covered_native_dialogue_and_budget():
    c=native("[1][S0]一段完整的对话[12]")
    w,d=p.windows(c,assess_native_dialogue(c),[[3,3.8],[4.1,5]],[[1,12]])
    assert any(n["kind"]=="overlap" and n["interval"]==[3,5]
               for row in w for n in row["reasons"])
    assert not any(n["kind"]=="gap" for row in w for n in row["reasons"])
    long=native("[0][S0]原始对话[1000]",duration=1001.)
    w,d=p.windows(long,assess_native_dialogue(long),[[i,i+.8] for i in range(10,950,8)],[[0,1000]])
    assert len(w)<=p.MAX_WINDOWS
    assert sum(r["end_sample"]-r["start_sample"] for r in w)<=p.MAX_SECONDS*p.RATE
    assert d and all(r["end_sample"]-r["start_sample"]<=p.MAX_WINDOW_S*p.RATE for r in w)


def test_short_gap_candidates_do_not_starve_under_long_gap_pressure():
    c=native("[0][S0]原始对话[1]",duration=200.)
    nominations=[{"kind":"speech_activity_outside_native_events","start_s":10+i*8,
                  "end_s":15+i*8} for i in range(20)]
    nominations += [{"kind":"speech_activity_outside_native_events","start_s":180+i*3,
                     "end_s":181+i*3} for i in range(4)]
    w,d=p.windows(c,{"investigation_nominations":nominations},[],[[0,1]])
    selected=[n for x in w for n in x["reasons"]]
    assert any(n["kind"]=="gap" and n["interval"][0]>=180 for n in selected)
    assert any(n["kind"]=="gap" and n["interval"][1]-n["interval"][0]>1.5 for n in selected)
    assert len(w)<=p.MAX_WINDOWS
    assert sum(x["end_sample"]-x["start_sample"] for x in w)<=p.MAX_SECONDS*p.RATE
    assert d


def test_gap_requires_positive_independent_lexical_and_activity_evidence():
    c=native()
    orig=deepcopy(c)
    m=obs("m","额外的话",7,8)
    other=independent("w","额外的话",6.9,8.1)
    item=case([m],[other],"gap",(6.5,8.5))
    rows,decisions=p.reconcile(c,[item],[[2,5],[6.7,8.2]],[])
    assert len(rows)==2 and decisions[0]["kind"]=="uncovered_speech"
    assert rows[1]["speaker_id"].startswith("unknown-recovered-")
    assert rows[1]["source_lineage"]["native_occurrence_ids"]==[]
    assert c==orig and rows[0]==orig["utterances"][0]
    for bad,activity in [
        (case([m],[independent("w","别的话",7,8)],"gap",(6.5,8.5)),[[2,9]]),
        (item,[[2,5]]),
        (case([obs("m","I think so",7,8)],[independent("w","I think so",7,8)],"gap",(6,9)),[[2,9]]),
        (case([m],[independent("w","额外的话",7,8,no_speech_prob=.9)],"gap",(6,9)),[[2,9]]),
    ]:
        assert p.reconcile(c,[bad],activity,[])[0]==orig["utterances"]


def test_secondary_requires_independent_overlap_and_distinct_concurrent_crop_voice():
    c=native()
    main=obs("main","原始对话",2,5,"S7")
    second=obs("secondary","插进来的话",3,4,"S8")
    other=independent("w","插进来的话",3.05,4.1)
    item=case([main,second],[other],"overlap",(3,4))
    rows,decisions=p.reconcile(c,[item],[[2,5]],[[3,4]])
    assert len(rows)==2 and decisions[0]["kind"]=="secondary_speech"
    assert rows[0]==c["utterances"][0]
    assert rows[1]["speaker_id"] not in {"S7","S8","S0"}
    assert p.reconcile(c,[item],[[2,5]],[])[0]==c["utterances"]
    same=case([main,{**second,"speaker_id":"S7"}],[other],"overlap",(3,4))
    assert p.reconcile(c,[same],[[2,5]],[[3,4]])[0]==c["utterances"]
    only=case([second],[other],"overlap",(3,4))
    assert p.reconcile(c,[only],[[2,5]],[[3,4]])[0]==c["utterances"]


def test_distinctive_exact_secondary_phrase_with_skew_is_not_a_timing_correction():
    c=native("[1][S0]原始对话内容很长[8]")
    main=obs("primary","原始对话内容很长",1,8,"S7")
    second=obs("secondary","另外一个重要消息",4.6,6,"S8")
    other=independent("w","另外一个重要消息",4,5)
    item=case([main,second],[other],"overlap",(4,6))
    assert p.paired(second,[other],[0,20],"zh") is None
    rows,decisions=p.reconcile(c,[item],[[1,8]],[[4,6]])
    assert len(rows)==2 and decisions[0]["kind"]=="secondary_speech"
    assert rows[1]["source_lineage"]["evidence"]["correspondence"]=="unique_exact_phrase_with_boundary_skew"
    assert rows[0]==c["utterances"][0]
    for bad in (
        case([main,second],[other,{**other,"id":"w2"}],"overlap",(4,6)),
        case([main,second],[{**other,"source_text":"另外一个重要消失"}],"overlap",(4,6)),
        case([main,{**second,"speaker_id":"S7"}],[other],"overlap",(4,6)),
        case([main,second],[other],"gap",(4,6)),
        case([main,second],[{**other,"source_end":4.5}],"overlap",(4,6)),
        case([main,second],[{**other,"no_speech_prob":.9}],"overlap",(4,6)),
    ):
        assert p.reconcile(c,[bad],[[1,8]],[[4,6]])[0]==c["utterances"]
    assert p.reconcile(c,[item],[[1,8]],[])[0]==c["utterances"]
    assert p.reconcile(c,[item],[[1,3]],[[4,6]])[0]==c["utterances"]


def test_recovered_insertion_cannot_supply_native_foreground_corroboration():
    c=native()
    foreground=obs("a","刚才没有看见他",7,9,"S1")
    first=case([foreground],[independent("w1","刚才没有看见他",7,9)],"gap",(6,10))
    secondary=obs("b","另外一个人的话",8,9,"S2")
    second=case([foreground,secondary],[independent("w2","另外一个人的话",8,9)],
                "overlap",(8,9),window=(6,12))
    second["window"]["id"]="second-window"
    rows,decisions=p.reconcile(c,[first,second],[[2,5],[6,10]],[[8,9]])
    assert len(rows)==2
    assert [d["kind"] for d in decisions]==["uncovered_speech"]
    assert rows[1]["source_text"]==foreground["source_text"]
    assert rows[1]["source_lineage"]["native_occurrence_ids"]==[]


def test_repetition_is_not_global_string_dedup_and_one_independent_segment_cannot_be_spent_twice():
    c=native()
    a=obs("a","另外一句",7,8)
    b=obs("b","另外一句",9,10)
    item=case([a,b],[independent("one","另外一句",7,10)],"gap",(6,11))
    # Long combined independent segment cannot establish two distinct additions.
    rows,_=p.reconcile(c,[item],[[2,11]],[])
    assert len(rows)<=2
    item=case([a,b],[independent("one","另外一句",7,8),independent("two","另外一句",9,10)],"gap",(6,11))
    rows,_=p.reconcile(c,[item],[[2,11]],[])
    assert len(rows)==3
    assert p.reconcile(c,[item,item],[[2,11]],[])[0]==rows


def test_repeated_occurrence_split_keeps_original_id_and_native_interval():
    c=native("[4][S0]等等[10][15][S1]其他对话[17]")
    before=deepcopy(c)
    a=obs("a","等等",4.2,5)
    b=obs("b","等等",9,9.9)
    item=case([a,b],[independent("x","等等",4.1,5.1),independent("y","等等",8.8,10)],
              "timing",(4,10),["event-00000"])
    rows,decisions=p.reconcile(c,[item],[[4,5.3],[8.7,10],[15,17]],[])
    assert c==before and len(rows)==3
    assert decisions[0]["kind"]=="split"
    assert rows[0]["id"]=="event-00000" and rows[1]["id"].startswith("recovered-")
    assert rows[0]["source_lineage"]["native_interval"]==[4.,10.]
    assert rows[1]["source_lineage"]["native_occurrence_ids"]==["event-00000"]
    assert rows[2]==c["utterances"][1]
    assert all(not r["source_words"] for r in rows)
    interpreted=rt.build_interpretation(c,rows,decisions,acquisition={})
    rt.validate_interpretation(interpreted)
    orphaned=deepcopy(interpreted)
    del orphaned["source_interpretation"]
    with pytest.raises(ValueError,match="ledger missing"):
        rt.validate_interpretation(orphaned)
    for row in orphaned["utterances"]:
        row.pop("source_lineage",None)
    with pytest.raises(ValueError,match="ledger missing"):
        rt.validate_interpretation(orphaned)
    wrong_kind=deepcopy(interpreted)
    wrong_kind["source_interpretation"]["decisions"][0]["kind"]="secondary_speech"
    with pytest.raises(ValueError,match="decision lineage mismatch"):
        rt.validate_interpretation(wrong_kind)
    wrong_origin=deepcopy(interpreted)
    wrong_origin["source_interpretation"]["decisions"][0]["native_id"]="event-00001"
    with pytest.raises(ValueError,match="decision lineage mismatch"):
        rt.validate_interpretation(wrong_origin)
    report_bound=deepcopy(interpreted)
    ledger=report_bound["source_interpretation"]
    report_bound["source_quality"].update(source_recovery={"decisions":deepcopy(decisions)},
        selected_source_sha256=ledger["selected_source_sha256"],applied_corrections=len(decisions))
    rt.validate_interpretation(report_bound)
    report_bound["source_quality"]["source_recovery"]["decisions"]=[]
    with pytest.raises(ValueError,match="report disagrees"):
        rt.validate_interpretation(report_bound)
    wrong_inventory=deepcopy(interpreted)
    wrong_inventory["source_interpretation"]["effective_speaker_ids"]=[]
    with pytest.raises(ValueError,match="Effective speaker inventory"):
        rt.validate_interpretation(wrong_inventory)
    aliased=deepcopy(interpreted)
    aliased["utterances"][0]["utterance_id"]="unrelated"
    with pytest.raises(ValueError,match="aliases native occurrence"):
        rt.validate_interpretation(aliased)
    inconsistent=deepcopy(interpreted)
    inconsistent["source_interpretation"]["decisions"]=[]
    with pytest.raises(ValueError,match="decision inventory mismatch"):
        rt.validate_interpretation(inconsistent)
    corrupted=deepcopy(interpreted)
    corrupted["utterances"][0]["source_start"]+=.1
    with pytest.raises(ValueError,match="identity mismatch"):
        rt.validate_interpretation(corrupted)


def test_retiming_requires_independent_boundary_agreement():
    c=native("[4][S0]等等[10]")
    m=obs("a","等等",7,9)
    good=case([m],[independent("x","等等",6.9,9.1)],"timing",(4,10),["event-00000"])
    rows,decisions=p.reconcile(c,[good],[[4,10]],[])
    assert decisions[0]["kind"]=="retiming" and rows[0]["source_start"]==7
    bad=case([m],[independent("x","等等",6,9)],"timing",(4,10),["event-00000"])
    assert p.reconcile(c,[bad],[[4,10]],[])[0]==c["utterances"]


def test_crop_clock_rejects_outside_and_untimed_segments():
    w={"start_sample":10*p.RATE,"end_sample":13*p.RATE}
    accepted,rejected=rt.project([independent("a","话",.5,1),
                                   independent("b","话",2,3.3),
                                   independent("c","话",None,None)],w,independent=True)
    assert [(r["source_start"],r["source_end"]) for r in accepted]==[(10.5,11.)]
    assert len(rejected)==2


def test_multi_anchor_voice_proposal_is_local_and_provisional():
    c=native("[1][S0]甲[2][3][S0]乙[4][5][S0]丙[6][7][S1]丁[8][9][S1]戊[10]")
    rows=c["utterances"]
    vectors={r["id"]:v for r,v in zip(rows,[[1.,0.],[0.,1.],[0.,1.],[1.,0.],[1.,0.]])}
    advice=p.voice_advice(rows,vectors,provisional_ids=set(vectors))
    assert len(advice)==1 and advice[0]["status"]=="provisional_candidate"
    advisory=p.voice_advice(rows,vectors,provisional_ids=set(vectors)-{rows[3]["id"]})
    assert len(advisory)==1 and advisory[0]["status"]=="advisory_uncalibrated"
    assert p.apply_voice_advice(c,rows,advisory)[0]==rows
    selected,decisions=p.apply_voice_advice(c,rows,advice)
    assert len(decisions)==1 and selected[0]["speaker_id"]=="S1"
    assert selected[0]["source_lineage"]["native_speaker_id"]=="S0"
    assert selected[0]["source_lineage"]["speaker_status"]=="provisional_multi_anchor_uncalibrated"
    assert selected[1:]==rows[1:] and c["utterances"][0]["speaker_id"]=="S0"
    assert p.voice_advice(rows,{rows[0]["id"]:[1,0],rows[3]["id"]:[1,0]},provisional_ids=set())==[]
    singleton=p.voice_advice(rows,{rows[0]["id"]:[1,0],rows[3]["id"]:[1,0],rows[4]["id"]:[1,0]},
                            provisional_ids=set())
    assert singleton[0]["status"]=="advisory_uncalibrated"
    assert p.apply_voice_advice(c,rows,singleton)[0]==rows


def test_voice_acquisition_includes_short_and_music_masked_advisory_targets_only():
    c=native("[1][S0]甲乙[3][4][S0]丙丁[9][10][S1]戊己[12][13][S1]庚辛[18][20][S2]壬癸[23]")
    rows=c["utterances"]
    speech=[[1,3],[4,9],[10,12],[13,18],[20,23]]
    music=[[1,3],[13,18]]
    singing=[[20,23]]
    overlap=[]
    profiles=p.voice_target_profiles(c,speech,music,singing,overlap)
    targets=p.voice_targets(c,speech,music,singing,overlap)
    assert {r["id"] for r in targets}==set(profiles)=={r["id"] for r in rows[:4]}
    assert profiles[rows[0]["id"]]["provisional_eligible"] is False
    assert profiles[rows[1]["id"]]["provisional_eligible"] is True
    assert profiles[rows[2]["id"]]["provisional_eligible"] is False
    assert profiles[rows[3]["id"]]["provisional_eligible"] is False
    assert p.voice_targets(c,speech,music,singing,overlap,maximum=1)==[rows[1]]


def test_cpu_acoustic_resources_explicit_and_optional(tmp_path):
    assert not rt.configured({}) and "source_overlap" not in load_model_resources(environ={}).roles
    path=tmp_path/"resource.json"
    spec={"adapter":"pyannote_powerset","model":"local","checkpoint_path":"/local/model",
          "worker_python":"/local/python","device":"cpu"}
    doc={"version":1,"resources":{"seg":spec},"roles":{"source_overlap":"seg"}}
    path.write_text(json.dumps(doc))
    assert load_model_resources(path,environ={}).resolve("source_overlap").device=="cpu"
    doc["resources"]["seg"]["device"]="cuda:0"
    path.write_text(json.dumps(doc))
    with pytest.raises(ResourceConfigError):
        load_model_resources(path,environ={})


def test_public_pipeline_consumes_interpreted_source_and_rerenders_offline(tmp_path,monkeypatch):
    from nvidia_transcribe import subtitle_pipeline as pipeline
    from nvidia_transcribe.subtitles import SubtitleConfig
    from nvidia_transcribe.translation import TranslationConfig
    from nvidia_transcribe.translation_review import TranslationReviewConfig
    media=tmp_path/"clip.wav"
    media.write_bytes(b"synthetic media")
    c=native(source={"path":str(media),"content_sha256":compute_file_sha256(media),
                     "selected_audio_stream":0,"duration_s":30.})
    path=tmp_path/"recording.contract.json"
    path.write_text(json.dumps(c))
    original=path.read_bytes()
    item=case([obs("m","额外的话",7,8)],[independent("w","额外的话",7,8)],"gap",(6,9))
    rows,decisions=p.reconcile(c,[item],[[2,5],[6,9]],[])
    selected=rt.build_interpretation(c,rows,decisions,acquisition={})
    report={**c["source_quality"],"scope":"geometry_acoustic_activity_and_selective_recovery",
            "applied_corrections":1}
    calls=[]
    def recover(*args,**kw):
        calls.append(kw["media_path"])
        return deepcopy(selected),deepcopy(report),"computed_activity"
    monkeypatch.setattr(rt,"recover_source",recover)
    cfg=pipeline.SubtitlePipelineConfig(translation=TranslationConfig(backend="none"),
        translation_review=TranslationReviewConfig(profile="off"),
        subtitles=SubtitleConfig(ass_layout="standard"),episode_stem="clip")
    out=tmp_path/"out"
    resources={role:object() for role in rt.REQUIRED_ROLES}
    result=pipeline.generate_subtitles(media,recording_contract_path=path,output_dir=out,
                                       config=cfg,lifecycle=object(),lifecycle_resources=resources)
    assert calls==[media] and path.read_bytes()==original
    translated=json.loads((out/"translated.contract.json").read_text())
    assert len(translated["utterances"])==2
    assert len(translated["source_interpretation"]["native_utterances"])==1
    assert "额外的话" not in (out/"raw_source_transcript.txt").read_text()
    assert "额外的话" in (out/"refined_source_transcript.txt").read_text()
    row=next(r for r in result["cue_lineage"] if r["occurrence_id"].startswith("recovered-"))
    assert row["actual_event_interval"] is None
    assert row["effective_event_interval"]==[7,8]
    files={fmt:Path(result["files"][fmt]).read_bytes() for fmt in ("srt","ass")}
    monkeypatch.setattr(rt,"recover_source",lambda *a,**k:pytest.fail("offline inference"))
    replay=pipeline.generate_subtitles(output_dir=out,config=replace(cfg,re_render_only=True))
    assert all(Path(replay["files"][fmt]).read_bytes()==data for fmt,data in files.items())
    assert replay["cue_lineage"]==result["cue_lineage"]


@pytest.mark.parametrize("raw,count",[
    ("[1][S01]测试对话[2]",100),
    ("[1][S01][2]",100),
    ("[1][S01]测试对话[2][3][S01",4096),
])
def test_supplementary_contract_cannot_be_rendered_by_public_consumers(tmp_path,raw,count):
    from nvidia_transcribe.subtitles import render_subtitles
    from nvidia_transcribe import subtitle_pipeline as pipeline
    from nvidia_transcribe.translation import TranslationConfig
    from nvidia_transcribe.translation_review import TranslationReviewConfig
    g={"text":raw,"generated_tokens":count,"max_new_tokens":4096,
       "prompt_len":200,"max_input_tokens":131072}
    c=build_native_recording({"path":"crop.wav"},"zh",{"model":"test"},g,30.,"audio",
                             supplementary=True)
    with pytest.raises(ValueError,match="Supplementary MOSS observation"):
        render_subtitles(c,output_dir=tmp_path,episode_stem="crop")
    path=tmp_path/"translated.contract.json"
    path.write_text(json.dumps(c))
    cfg=pipeline.SubtitlePipelineConfig(re_render_only=True,
        translation=TranslationConfig(backend="none"),translation_review=TranslationReviewConfig(profile="off"))
    with pytest.raises(ValueError,match="Supplementary MOSS observation"):
        pipeline.generate_subtitles(output_dir=tmp_path,config=cfg)
    assert not list(tmp_path.glob("*.srt")) and not list(tmp_path.glob("*.ass"))


def test_separation_requires_local_pointer_and_exact_stem_bytes(tmp_path):
    from nvidia_transcribe._source_separation_worker import checkpoint_file
    from scripts.qualify_source_separation import validate_stems
    (tmp_path/"last_best_checkpoint").write_text("../outside")
    with pytest.raises(ValueError,match="filename"):
        checkpoint_file(tmp_path)
    (tmp_path/"last_best_checkpoint").write_text("model.pt")
    (tmp_path/"model.pt").write_bytes(b"local")
    assert checkpoint_file(tmp_path).name=="model.pt"
    case_dir=tmp_path/"case"
    case_dir.mkdir()
    def write_wav(path):
        with wave.open(str(path),"wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(p.RATE)
            f.writeframes(b"\0\0"*16)
    source=tmp_path/"input.wav"
    write_wav(source)
    stems=[]
    for i in range(2):
        path=case_dir/f"stem-{i}.wav"
        write_wav(path)
        stems.append({"id":f"stem-{i}","name":path.name,
                      "samples":16,"sha256":compute_file_sha256(path)})
    receipt={"cases":{"case":{"device":"cpu","input_sha256":compute_file_sha256(source),
                              "samples":16,"stems":stems}}}
    items=[{"id":"case","path":str(source)}]
    assert len(validate_stems(tmp_path,receipt,items,"cpu"))==2
    (case_dir/"stem-0.wav").write_bytes(b"changed")
    with pytest.raises(ValueError,match="digest mismatch"):
        validate_stems(tmp_path,receipt,items,"cpu")

def test_projection_quarantines_periodic_loops_and_overflows_without_discarding_short_repeats():
    w={"start_sample":0,"end_sample":20*p.RATE}
    repeated=[independent(str(i),"啊",float(i),float(i+1)) for i in range(8)]
    rows=repeated+[independent("loop","我可以"*14,9,12),
        independent("overrun","另外一句",12,29),
        independent("repeat1","等等",13,14),
        independent("repeat2","等等",15,16)]
    valid,rejected=rt.project(rows,w,independent=True)
    assert [r["id"] for r in valid]==["repeat1","repeat2"]
    assert len(rejected)==10
    assert sum(r["reason"]=="pathological_repetition_hypothesis" for r in rejected)==9
    assert rows[0]["source_start"]==0


def test_matching_cpu_acquisition_reuses_prior_receipt_without_worker(tmp_path,monkeypatch):
    from types import SimpleNamespace
    audio=tmp_path/"audio.wav"
    audio.write_bytes(b"pcm")
    prior=tmp_path/"previous"/"overlap.json"
    output=tmp_path/"current"/"overlap.json"
    ident={"asset":"same"}
    key={"identity":ident,"inputs":{},"audio_sha256":rt.sha(audio)}
    raw={"device":"cpu","result":{"intervals":[]}}
    receipt={"key":key,"raw":raw,"digest":p.digest(raw)}
    rt.atomic(prior,receipt)
    monkeypatch.setattr(rt.subprocess,"run",lambda *a,**k:pytest.fail("new worker inference"))
    assert rt.worker(SimpleNamespace(),ident,{"audio":str(audio)},output,True,
                     prior_outputs=[prior])==raw["result"]
    assert rt.read(output)==receipt
    output.unlink()
    rt.atomic(prior,{**receipt,"digest":"invalid"})
    with pytest.raises(ValueError,match="Corrupt source evidence checkpoint"):
        rt.worker(SimpleNamespace(),ident,{"audio":str(audio)},output,True,
                  prior_outputs=[prior])


def test_separation_energy_abstention_and_possible_bleed_are_not_admission(tmp_path):
    from array import array
    from scripts.qualify_source_separation import stem_energy,cross_stem_duplicates
    stems=[]
    for i,amp in enumerate((4000,100)):
        path=tmp_path/f"stem-{i}.wav"
        with wave.open(str(path),"wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(p.RATE)
            f.writeframes(array("h",[amp,-amp]*16).tobytes())
        stems.append({"id":str(i),"case_id":"case","path":str(path)})
    evidence=stem_energy(stems)
    assert not evidence["0"]["low_energy_abstention"]
    assert evidence["1"]["low_energy_abstention"]
    a={"case_id":"case","stem_id":"stem-0","moss":[obs("a","重复的话",1,2)]}
    b={"case_id":"case","stem_id":"stem-1","moss":[obs("b","重复的话",1.1,2.1)]}
    assert cross_stem_duplicates([a,b])[0]["status"]=="possible_bleed"
    b["moss"][0]["source_start"],b["moss"][0]["source_end"]=3,4
    assert cross_stem_duplicates([a,b])==[]




def lexical_fixture():
    recording = native("[2][S0]请把重要的书交给老师[5]")
    alternative = "请把重要的信交给老师"
    item = case([obs("m", alternative, 2, 5)],
                [independent("w", alternative, 2, 5)],
                "lexical", (2, 5), ["event-00000"])
    item["moss_disposition"] = {"status":"lexical_observations"}
    return recording, item, alternative


def test_lexical_nomination_is_bounded_and_not_an_admission():
    c = native("[2][S0]请把重要的书交给老师[5][7][S0]请把重要的信交给老师[10]")
    w, d = p.windows(c, assess_native_dialogue(c), [], [[2,5],[7,10]])
    assert any(n["kind"]=="lexical" for crop in w for n in crop["reasons"])
    assert len(w) <= p.MAX_WINDOWS
    assert sum(x["end_sample"]-x["start_sample"] for x in w) <= p.MAX_SECONDS*p.RATE
    assert p.reconcile(c, [], [[2,5],[7,10]], [])[0] == c["utterances"]


def test_correlated_lexical_change_retains_native_and_validates_evidence():
    c, item, alternative = lexical_fixture()
    original = deepcopy(c)
    speech = [[2,5]]
    challenges = p.lexical_challenges(c, c["utterances"], [item], speech, [])
    assert len(challenges) == 1 and challenges[0]["acoustic_pair"]
    rows, decisions = p.apply_lexical(c, c["utterances"], challenges, {})
    assert decisions == [{"kind":"lexical_correction","native_id":"event-00000",
                          "interpreted_ids":["event-00000"]}]
    assert c == original
    assert rows[0]["source_text"] == alternative
    assert {k:v for k,v in rows[0].items() if k not in ("source_text","source_lineage")} == {
        k:v for k,v in c["utterances"][0].items() if k != "source_text"}
    audit = []
    assert p.lexical_challenges(c,c["utterances"],[item],speech,[],audit=audit) == challenges
    inputs = {"policy":p.LEXICAL_POLICY,"cases":[item],"speech":speech,
              "music":[],"singing":[],"challenges":challenges,"audit":audit,"visual_receipts":{}}
    interpreted = rt.build_interpretation(c, rows, decisions, acquisition={
        "windows":[item["window"]],"overlap_intervals":[],
        "case_observations_sha256":p.digest([item]),"lexical_inputs":inputs,
        "lexical_inputs_sha256":p.digest(inputs)})
    rt.validate_interpretation(interpreted)
    bad = deepcopy(interpreted)
    bad["utterances"][0]["source_text"] = "unsupported"
    bad["source_interpretation"]["selected_source_sha256"] = p.digest(rt.row_projection(bad["utterances"]))
    with pytest.raises(ValueError, match="Lexical interpretation decision mismatch"):
        rt.validate_interpretation(bad)
    bad = deepcopy(interpreted)
    bad["source_interpretation"]["acquisition"]["lexical_inputs"]["cases"][0]["independent"][0]["source_text"] = "wrong"
    with pytest.raises(ValueError, match="Lexical interpretation acquisition mismatch"):
        rt.validate_interpretation(bad)


def test_lexical_conflict_partial_span_music_and_ambiguous_association_abstain():
    c, item, alt = lexical_fixture()
    for patch in (
        {"moss":[{**item["moss"][0],"source_text":c["utterances"][0]["source_text"]}]},
        {"independent":[{**item["independent"][0],"source_end":3}]},
        {"independent":[{**item["independent"][0],"no_speech_prob":.9}]},
        {"independent":[*item["independent"],independent("w2",alt,2,5)]},
        {"moss_disposition":{"status":"rejected_capacity"}},
    ):
        assert not p.lexical_challenges(c,c["utterances"],[{**item,**patch}],[[2,5]],[])
    assert p.lexical_challenges(c,c["utterances"],[item],[[2,5]],[],[[2,5]])[0]["acoustic_pair"]
    assert not p.lexical_challenges(c,c["utterances"],[item],[[2,5]],[],[],[[2,5]])
    no_moss = {**item,"moss":[],"moss_disposition":{"status":"no_lexical_observations"}}
    assert not p.lexical_challenges(c,c["utterances"],[no_moss],[[2,5]],[],[[2,5]])
    assert not p.lexical_challenges(c,c["utterances"],[item],[[2,5]],[[2,5]])
    conflict = deepcopy(item)
    conflict["window"]["id"] = "second"
    conflict["independent"][0]["source_text"] = c["utterances"][0]["source_text"]
    assert not p.lexical_challenges(c,c["utterances"],[item,conflict],[[2,5]],[])
    assert p.lexical_key("now here") != p.lexical_key("nowhere")


def test_caption_can_corroborate_only_a_full_acoustic_alternative():
    from nvidia_transcribe.caption_context import CAPTION_FOCUS, CAPTION_QUESTION
    from nvidia_transcribe.review_execution import visual_digest
    c, item, alt = lexical_fixture()
    item["moss"] = []
    item["moss_disposition"] = {"status":"no_lexical_observations"}
    challenges = p.lexical_challenges(c,c["utterances"],[item],[[2,5]],[])
    assert len(challenges) == 1 and not challenges[0]["acoustic_pair"]
    assert p.apply_lexical(c,c["utterances"],challenges,{})[1] == []
    uid = challenges[0]["native_id"]
    frames = [{"id":"a","sha256":"a"*64,"requested_seek_s":2.5},
              {"id":"b","sha256":"b"*64,"requested_seek_s":3.5}]
    receipt = {"status":"observed","kind":"visual","target_id":uid,"focus":CAPTION_FOCUS,
        "request":{"kind":"visual","reference_id":uid,"question":CAPTION_QUESTION,"focus":CAPTION_FOCUS},
        "provider":{"media_sha256":c["source"]["content_sha256"],"source_language":"zh",
                    "duration_s":30.,"visual_resource":"model","max_frames":6},
        "visual_stream":{"selector":"0:V:0","container_index":0},
        "frames":frames,"observations":[],"visible_text":[{
            "text_kind":"dialogue_caption","source_language_match":True,"uncertainty":"",
            "related_occurrence_ids":[uid],"reference_occurrence_id":uid,"literal_text":alt,
            "frame_ids":["a","b"],"frame_sha256":["a"*64,"b"*64]}]}
    receipt["observation_sha256"] = visual_digest(receipt)
    assert p.apply_lexical(c,c["utterances"],challenges,{uid:receipt})[1]
    for field,value in (("literal_text","another line"),("related_occurrence_ids",[uid,"other"]),
                        ("uncertainty","unclear"),("source_language_match",False)):
        bad = deepcopy(receipt)
        bad["visible_text"][0][field] = value
        bad["observation_sha256"] = visual_digest(bad)
        assert not p.apply_lexical(c,c["utterances"],challenges,{uid:bad})[1]
    bad = deepcopy(receipt)
    bad["caption_absent_frame_ids"] = ["a"]
    bad["observation_sha256"] = visual_digest(bad)
    assert not p.apply_lexical(c,c["utterances"],challenges,{uid:bad})[1]
    assert not p.apply_lexical(c,c["utterances"],[],{uid:receipt})[1]



def test_lexical_selected_source_public_pipeline_and_offline_rerender(tmp_path, monkeypatch):
    from nvidia_transcribe import subtitle_pipeline as pipeline
    from nvidia_transcribe.subtitles import SubtitleConfig
    from nvidia_transcribe.translation import TranslationConfig
    from nvidia_transcribe.translation_review import TranslationReviewConfig
    media = tmp_path/"clip.wav"
    media.write_bytes(b"synthetic media")
    c = native("[2][S0]请把重要的书交给老师[5]",source={
        "path":str(media),"content_sha256":compute_file_sha256(media),
        "selected_audio_stream":0,"duration_s":30.})
    _,item,alternative = lexical_fixture()
    audit = []
    challenges = p.lexical_challenges(c,c["utterances"],[item],[[2,5]],[],audit=audit)
    rows,decisions = p.apply_lexical(c,c["utterances"],challenges,{})
    inputs = {"policy":p.LEXICAL_POLICY,"cases":[item],"speech":[[2,5]],
              "music":[],"singing":[],"challenges":challenges,"audit":audit,"visual_receipts":{}}
    selected = rt.build_interpretation(c,rows,decisions,acquisition={
        "windows":[item["window"]],"overlap_intervals":[],
        "case_observations_sha256":p.digest([item]),"lexical_inputs":inputs,
        "lexical_inputs_sha256":p.digest(inputs)})
    report = {**c["source_quality"],"scope":"geometry_acoustic_activity_and_selective_recovery",
              "applied_corrections":1}
    def recover(*args,**kw):
        assert not kw["lexical_visual"]
        return deepcopy(selected),deepcopy(report),"computed_activity"
    monkeypatch.setattr(rt,"recover_source",recover)
    path = tmp_path/"recording.contract.json"
    path.write_text(json.dumps(c))
    original = path.read_bytes()
    cfg = pipeline.SubtitlePipelineConfig(translation=TranslationConfig(backend="none"),
        translation_review=TranslationReviewConfig(profile="off"),
        subtitles=SubtitleConfig(ass_layout="standard"),episode_stem="clip")
    out = tmp_path/"out"
    resources = {role:object() for role in rt.REQUIRED_ROLES}
    result = pipeline.generate_subtitles(media,recording_contract_path=path,output_dir=out,
        config=cfg,lifecycle=object(),lifecycle_resources=resources)
    translated = json.loads((out/"translated.contract.json").read_text())
    rt.validate_interpretation(translated)
    assert path.read_bytes()==original
    assert translated["utterances"][0]["source_text"]==alternative
    assert c["utterances"][0]["source_text"] in (out/"raw_source_transcript.txt").read_text()
    assert alternative in (out/"refined_source_transcript.txt").read_text()
    assert alternative not in (out/"raw_source_transcript.txt").read_text()
    assert result["cue_lineage"][0]["actual_event_interval"]==[2,5]
    files = {fmt:Path(result["files"][fmt]).read_bytes() for fmt in ("srt","ass")}
    monkeypatch.setattr(rt,"recover_source",lambda *a,**k:pytest.fail("offline inference"))
    replay = pipeline.generate_subtitles(output_dir=out,config=replace(cfg,re_render_only=True))
    assert all(Path(replay["files"][fmt]).read_bytes()==data for fmt,data in files.items())

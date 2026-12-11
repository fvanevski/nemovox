"""CPU tests for the controlled experimental protocol (no model calls)."""
import pytest
from scripts import build_caption_controls as b, qualify_caption_controlled as c


def test_frozen_scene_and_counterfactual_design():
    assert len(b.SCENES)==4
    assert {v[0] for v in b.SCENES.values()}=={"fr","zh"}
    assert len(c.HELD)==len(c.VARIANTS)==2
    assert c.LIMITS["max_arms"]==6
    assert c.LIMITS["fresh_full_asr"]==5
    for role,(lang,script) in b.SCENES.items():
        assert len(script)*b.SLOT==b.DURATION
        events=[{"slot":i,"speaker":0,"start_s":i*b.SLOT+1,
                 "end_s":i*b.SLOT+2,"source":x[0]} for i,x in enumerate(script)]
        positive=b.cues_for(role,lang,events,"correct")
        control=b.cues_for(role,lang,events,"control")
        assert any(v["style"]=="Label" for v in positive)
        assert all(0<=v["start"]<v["end"]<=b.DURATION for v in positive+control)
        assert len(positive)==8
        if lang=="fr":
            assert not control
        else:
            assert any(v["style"]=="Lyric" for v in control)
            assert next(v for v in control if v["slot"]==3)["literal"]==b.MISLEADING[lang]
        if role.startswith("held"):
            assert next(v for v in positive if v["slot"]==5)["literal"]==b.FRAGMENT[lang]


def test_terminal_meter_rejects_unknown_and_over_budget(tmp_path):
    p=tmp_path/"meter.json"
    meter={"attempts":[],"moss_crops":[],"mt_batches":[],"whole_moss":[]}
    c.save(p,meter)
    assert c.terminal_meter(p)==meter
    meter["whole_moss"]=[{"state":"unknown"}]
    c.save(p,meter)
    with pytest.raises(ValueError,match="Unknown"):
        c.terminal_meter(p)
    meter["whole_moss"]=[]
    meter["attempts"]=[{"state":"terminal","receipt":{"wall_s":601,"uncached_prompt_tokens":1,"output_tokens":1}}]
    c.save(p,meter)
    with pytest.raises(ValueError,match="budget"):
        c.terminal_meter(p)

def test_oracle_validator_consumes_supplementary_receipt_without_workers(tmp_path,monkeypatch):
    import shutil
    import wave
    from nvidia_transcribe import moss_recording as moss, source_recovery as policy
    from test_moss_recording import generation
    crop=tmp_path/"crop.wav"
    with wave.open(str(crop),"wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(policy.RATE)
        out.writeframes(b"\0\0"*policy.RATE)
    def decode(path,*,out_wav,**kwargs):
        shutil.copyfile(path,out_wav)
        return 1.
    monkeypatch.setattr(c,"extract_wav_segment",decode)
    def forbidden(*args,**kwargs):
        raise AssertionError("Retained evidence must not enter a worker")
    monkeypatch.setattr(c.rt,"process_moss_media",forbidden)
    monkeypatch.setattr(c.rt,"worker",forbidden)
    window={"id":"crop-fixture","start_sample":0,"end_sample":policy.RATE,"reasons":[]}
    receipts=tmp_path/"retained"
    recognition=receipts/"recognition"
    recognition.mkdir(parents=True)
    source={"path":str(crop),"content_sha256":c.sha(crop)}
    identity={"model":"fixture"}
    independent_identity={"model":"independent-fixture"}
    raw=generation("[0.1][S0]Quoi ?[0.7]")
    raw["max_new_tokens"]=moss._token_budget(1.)
    raw["generated_tokens"]=min(raw["generated_tokens"],raw["max_new_tokens"]-1)
    observed=moss.build_native_recording(source,"fr",identity,raw,1.,c.sha(crop),supplementary=True)
    cp=recognition/"recording.contract.json"
    raw_path=recognition/"native-dialogue.raw.json"
    manifest=recognition/"manifest.json"
    c.save(cp,observed)
    c.save(raw_path,raw)
    manifest_body={"key":{"schema":moss.SCHEMA,"media_sha256":c.sha(crop),"stream":0,
        "language":"fr","resource":identity,"geometry":"whole_recording",
        "observation_policy":"nemovox-supplementary-moss/v1"},
        "recording_sha256":c.sha(cp),"generation_file_sha256":c.sha(raw_path),
        "decoded_duration_s":1.,"audio_sha256":c.sha(crop)}
    c.save(manifest,manifest_body)
    independent={"device":"cpu","result":{window["id"]:{"duration_s":1.,"language":"fr",
                 "segments":[{"id":"i","source_text":"Quoi ?","source_start":.1,
                              "source_end":.7,"avg_logprob":-.4,"no_speech_prob":.01}]}}}
    indpath=receipts/"independent.json"
    c.save(indpath,{"key":{"identity":independent_identity,"inputs":{"language":"fr"},
                    "pcm_sha256":{window["id"]:c.sha(crop)},"item_ids":[window["id"]]},
                    "raw":independent,"digest":policy.digest(independent)})
    before={p.relative_to(receipts):c.sha(p) for p in receipts.rglob("*") if p.is_file()}
    check=tmp_path/"check.wav"
    case=c.validated_oracle_case(receipts,crop,window,"fr",identity,independent_identity,check)
    assert case["receipt_binding"]["supplementary_type_validated"]
    assert case["moss"][0]["source_text"]=="Quoi ?"
    assert case["independent"][0]["source_text"]=="Quoi ?"
    assert before=={p.relative_to(receipts):c.sha(p) for p in receipts.rglob("*") if p.is_file()}
    # The original failure must remain a real primary/supplementary boundary.
    with pytest.raises(ValueError,match="not interchangeable"):
        moss.validate_moss_contract(observed,media_path=crop)
    primary=moss.build_native_recording(source,"fr",identity,raw,1.,c.sha(crop))
    c.save(cp,primary)
    c.save(manifest,{**manifest_body,"recording_sha256":c.sha(cp)})
    with pytest.raises(ValueError,match="not interchangeable"):
        c.validated_oracle_case(receipts,crop,window,"fr",identity,independent_identity,check)
    c.save(cp,observed)
    c.save(manifest,{**manifest_body,"recording_sha256":c.sha(cp)})
    c.save(indpath,{"key":{},"raw":independent,"digest":policy.digest(independent)})
    with pytest.raises(ValueError,match="independent receipt identity"):
        c.validated_oracle_case(receipts,crop,window,"fr",identity,independent_identity,check)


def test_continuation_preserves_remaining_campaign_and_physical_budget():
    from scripts import qualify_caption_continuation as k
    previous={"started":100.,"attempts":[{"receipt":{"wall_s":3.,"uncached_prompt_tokens":100,
                 "output_tokens":10}}]*2,"moss_crops":[{"duration_s":4.127}],"mt_batches":[]}
    fr=k.role_limits({"limits":c.LIMITS},k.FR,previous,200,1439)
    zh=k.role_limits({"limits":c.LIMITS},k.ZH,{"attempts":[],"moss_crops":[]},200,1439)
    assert fr["campaign_admission_s"]==zh["campaign_admission_s"]==12961
    assert fr["elapsed_admission_s_per_arm"]==1700
    assert fr["native_attempts_per_arm"]==0 and zh["native_attempts_per_arm"]==8
    assert fr["supplementary_moss_per_arm"]==1 and zh["supplementary_moss_per_arm"]==2
    assert fr["fresh_full_asr"]==zh["fresh_full_asr"]==fr["max_arms"]==zh["max_arms"]==0
    with pytest.raises(ValueError,match="ceiling exhausted"):
        k.role_limits({"limits":c.LIMITS},k.FR,previous,200,14400)


def test_retained_visual_recovery_binds_exact_original_attempts_and_projection(tmp_path):
    from nvidia_transcribe.review_evidence import visual_seeks
    from test_source_captions import observation
    from test_source_recovery import native
    n=native("[2][S0]正门[5]")
    planned=[[2.,5.],[8.,10.]]
    records=[]
    attempts=[]
    for window in planned:
        seeks=[round(x,3) for x in visual_seeks(*window,30.,6,c.captions.CAPTION_FOCUS)]
        rec=observation(n,["阵门"],seeks)
        rec["window"]=window
        receipt={"wall_s":1.,"uncached_prompt_tokens":1,"output_tokens":1,
                 "request_sha256":str(len(records))}
        rec["observation"]["model_receipt"]={"completion_attempts":[receipt]}
        records.append(rec)
        attempts.append({"state":"terminal","receipt":receipt})
    c.save(tmp_path/"oracle-visual.json",records)
    c.save(tmp_path/"oracle-projection-native.json",c.captions.project(n,records,0))
    meter={"attempts":attempts,"moss_crops":[{"state":"terminal","duration_s":1.}],"mt_batches":[]}
    c.save(tmp_path/"meter.json",meter)
    assert c.retained_visual_records(tmp_path,n,planned,0,"r")==records
    meter["attempts"][0]["receipt"]["request_sha256"]="different"
    c.save(tmp_path/"meter.json",meter)
    with pytest.raises(ValueError,match="visual attempt receipts"):
        c.retained_visual_records(tmp_path,n,planned,0,"r")

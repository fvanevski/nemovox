"""Deterministic regressions for localized contextual source feedback."""
from copy import deepcopy

import pytest

from nvidia_transcribe import source_feedback as f, source_recovery as p
from nvidia_transcribe import source_recovery_runtime as rt
from nvidia_transcribe.moss_recording import build_native_recording
from nvidia_transcribe.review_execution import visual_digest
from nvidia_transcribe.recording_context import digest


def fixture(count=1):
    text="".join(f"[{2+6*i}][S0]请把重要的书交给老师[{7+6*i}]" for i in range(count))
    native=build_native_recording({"path":"clip.wav","content_sha256":"a"*64,
             "selected_audio_stream":0,"duration_s":60.},"zh",{"model":"local"},
             {"text":text,"generated_tokens":100,"max_new_tokens":4096,
              "prompt_len":200,"max_input_tokens":131072},60.,"b"*64)
    tracks={"speech":[[r["source_start"],r["source_end"]] for r in native["utterances"]],
            "music":[],"singing":[]}
    activity={"schema":"nemovox-speech-activity/v1","audio_sha256":"b"*64,
              "decoded_duration_s":60.,"resource_identity":{"model":"detector"},"event_intervals":tracks}
    identity={"resource_fingerprint":"whisper","assets":{"model.bin":"c"*64}}
    from nvidia_transcribe.source_assessment import _source_identity
    binding={"source_identity":_source_identity(native),"activity_identity":p.digest(activity),
             "resources":{"source_challenger":identity,"asr":{"model":"local"}}}
    contract=rt.build_interpretation(native,deepcopy(native["utterances"]),[],
        acquisition={"binding_sha256":p.digest(binding),"overlap_intervals":[]})
    return contract,tracks,activity,binding,identity


def receipt(contract,row,first="请把重要的信",second="交给老师"):
    uid=row["id"]
    start=row["source_start"]
    frames=[{"id":"a","requested_seek_s":start+.3,"sha256":"1"*64},
            {"id":"b","requested_seek_s":start+3.5,"sha256":"2"*64}]
    visible=[{"frame_ids":[frame["id"]],"frame_sha256":[frame["sha256"]],
              "literal_text":text,"text_kind":"dialogue_caption","source_language_match":True,
              "reference_occurrence_id":uid,"related_occurrence_ids":[uid],"uncertainty":"",
              "independently_confirmed":False} for frame,text in zip(frames,[first,second])]
    provider={"policy":"adaptive-media-observations/v5","available":True,"enabled":True,
              "media_sha256":contract["source"]["content_sha256"],"source_language":"zh",
              "duration_s":60.,"selected_audio_stream":0,"visual_resource":"visual",
              "acoustic_resource":"asr","max_frames":6}
    r={"kind":"visual","status":"observed","target_id":uid,"request":{"kind":"visual","reference_id":uid},
       "provider":provider,"independently_confirmed":False,"focus":"caption",
       "frames":frames,"visible_text":visible,"observations":[],
       "visual_stream":{"selector":"0:V:0","container_index":0}}
    r["observation_sha256"]=visual_digest(r)
    return r


def independent(plan,first="请把重要的信",second="交给老师",quality=-.25):
    return {n["id"]:{"language":"zh","duration_s":(n["end_sample"]-n["start_sample"])/p.RATE,
        "segments":[{"id":"x","source_text":first,"source_start":0.,"source_end":2.5,
                     "avg_logprob":quality,"no_speech_prob":.01},
                    {"id":"y","source_text":second,"source_start":2.5,"source_end":4.5,
                     "avg_logprob":quality,"no_speech_prob":.01}]} for n in plan["selected"]}


def acquisition(contract,planned,raw,activity,binding,identity):
    crops={n["id"]:"d"*64 for n in planned["selected"]}
    return {"recovery_binding":binding,"activity":activity,"worker_identity":identity,
            "parent_audio_sha256":"b"*64,"media_sha256":"a"*64,"stream":0,
            "crop_sha256":crops,"worker_key":{"identity":identity,"inputs":{"language":"zh",
                  "item_ids":[n["id"] for n in planned["selected"]]},"pcm_sha256":crops},
            "worker_raw_sha256":p.digest({"device":"cpu","result":raw}),"binding_sha256":"e"*64}


def test_localized_fragment_correspondence_preserves_unicode_and_abstains_on_ties():
    source="请把重要的书，交给老师。"
    al=f.align_fragment(source,"请把重要的信")
    assert al["edits"]==[{"start":5,"end":6,"before":"书","after":"信","tokens":["信"]}]
    assert f.align_fragment("the red book and the red book","the red letter") is None
    assert f.align_fragment("the red book","the red letter")["edits"][0]["before"]=="book"
    assert f.align_fragment(source,"unrelated words here") is None


def test_feedback_fragments_and_split_acoustic_segments_admit_only_localized_change():
    c,tracks,activity,binding,identity=fixture()
    original=deepcopy(c)
    r=receipt(c,c["utterances"][0])
    planned=f.plan(c,[r],tracks)
    assert len(planned["selected"])==1
    raw=independent(planned)
    result,summary=f.apply_feedback(c,receipts=[r],tracks=tracks,independent=raw,planned=planned,
          acquisition=acquisition(c,planned,raw,activity,binding,identity))
    assert summary["status"]=="admitted" and c==original
    assert result["utterances"][0]["source_text"]=="请把重要的信交给老师"
    assert result["source_interpretation"]["native_utterances"]==original["utterances"]
    assert result["source_interpretation"]["decisions"][-1]["kind"]=="lexical_correction"
    assert {k:v for k,v in result["utterances"][0].items() if k not in ("source_text","source_lineage")}=={
        k:v for k,v in c["utterances"][0].items() if k!="source_text"}
    rt.validate_interpretation(result)
    bad=deepcopy(result)
    bad["utterances"][0]["source_text"]="unsupported"
    bad["source_interpretation"]["selected_source_sha256"]=p.digest(rt.row_projection(bad["utterances"]))
    bad["source_quality"]["selected_source_sha256"]=bad["source_interpretation"]["selected_source_sha256"]
    with pytest.raises(ValueError,match="feedback decision mismatch"):
        rt.validate_interpretation(bad)
    bad=deepcopy(result)
    wrapped=bad["source_interpretation"]["acquisition"]["contextual_feedback"]
    wrapped["record"]["acquisition"]["worker_raw_sha256"]="f"*64
    wrapped["sha256"]=p.digest(wrapped["record"])
    with pytest.raises(ValueError,match="binding mismatch"):
        rt.validate_interpretation(bad)


def test_conflicting_or_weak_acoustic_observations_abstain():
    c,tracks,*_=fixture()
    r=receipt(c,c["utterances"][0])
    planned=f.plan(c,[r],tracks)
    for raw in (independent(planned,first="请把重要的书"),
                independent(planned,first="请把重要的花"),
                independent(planned,quality=-1.2)):
        assert f.adjudicate(c,planned,raw)[1]==[]
    raw=independent(planned)
    raw[next(iter(raw))]["segments"][1]["source_start"]=1.5
    assert f.adjudicate(c,planned,raw)[1]==[]
    assert f.plan(c,[],tracks)=={"selected":[],"deferred":[]}


def test_feedback_rejects_bad_association_absence_conflict_and_noise():
    c,tracks,*_=fixture()
    r=receipt(c,c["utterances"][0])
    for field,value in (("related_occurrence_ids",["other"]),("uncertainty","unclear"),
                        ("source_language_match",False),("independently_confirmed",True)):
        bad=deepcopy(r)
        bad["visible_text"][0][field]=value
        bad["observation_sha256"]=visual_digest(bad)
        assert f.plan(c,[bad],tracks)["selected"]==[]
    bad=deepcopy(r)
    bad["caption_absent_frame_ids"]=["a"]
    bad["observation_sha256"]=visual_digest(bad)
    assert not f.plan(c,[bad],tracks)["selected"]
    bad=deepcopy(r)
    bad["provider"]["media_sha256"]="0"*64
    assert not f.plan(c,[bad],tracks)["selected"]
    assert not f.plan(c,[r],{**tracks,"singing":[[2,7]]})["selected"]


def test_feedback_caps_and_deduplicates_actual_occurrences():
    c,tracks,*_=fixture(6)
    receipts=[receipt(c,row) for row in c["utterances"]]
    planned=f.plan(c,[*receipts,receipts[0]],tracks)
    assert len(planned["selected"])==f.MAX_CROPS
    assert len(planned["deferred"])==2
    assert sum(n["end_sample"]-n["start_sample"] for n in planned["selected"])<=f.MAX_SECONDS*p.RATE


def test_same_model_acoustic_nomination_is_not_independent_admission():
    c,tracks,*_=fixture()
    row=c["utterances"][0]
    uid=row["id"]
    body={"crop_offset_s":1.,"requested_crop_end_s":9.,"crop_sha256":"c"*64,
          "observations":[{"source":"请把重要的信","crop_interval":[1.,3.5],"absolute_interval":[2.,4.5]},
                          {"source":"交给老师","crop_interval":[3.5,5.5],"absolute_interval":[4.5,6.5]}],
          "model_receipt":{"adapter":"moss_events","resource_identity":{"model":"local"}},
          "native_dialogue":{"schema":"nemovox-native-dialogue/v1","event_count":2,
                             "generation_sha256":"d"*64,"audio_sha256":"e"*64}}
    r={"kind":"acoustic","status":"observed","target_id":uid,"request":{"kind":"acoustic","reference_id":uid},
       "provider":receipt(c,row)["provider"],"independently_confirmed":False,
       **body,"observation_sha256":digest(body)}
    planned=f.plan(c,[r],tracks)
    assert planned["selected"]
    assert not f.adjudicate(c,planned,independent(planned,first="请把重要的书"))[1]
    assert f.adjudicate(c,planned,independent(planned))[1]

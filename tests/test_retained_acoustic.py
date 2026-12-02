"""Production retained acoustic evidence contract and actual review-path tests."""
from copy import deepcopy
from dataclasses import replace
import json

import pytest

from nvidia_transcribe import source_recovery as p
from nvidia_transcribe import source_recovery_runtime as rt
from nvidia_transcribe import retained_acoustic as a
from nvidia_transcribe.moss_recording import build_native_recording
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances


def fixture(*, text="医生来了", speech=None, singing=None, overlaps=None, source=None):
    recording = build_native_recording(
        source or {"path":"clip.wav","content_sha256":"media","selected_audio_stream":0}, "zh",
        {"model":"test"}, {"text":"[2][S0]老师来了[5][7][S1]请坐[8]",
        "generated_tokens":100,"max_new_tokens":4096,"prompt_len":200,"max_input_tokens":131072},
        30., "audio")
    rows = deepcopy(recording["utterances"])
    assert len(rows)==2
    w = {"id":"crop", "start_sample":0, "end_sample":16*p.RATE,
         "reasons":[{"kind":"gap","interval":[10.,12.],"native_ids":[]}]}
    def obs(uid, txt, start, end, **extra):
        return {"id":uid,"source_text":txt,"source_start":start,"source_end":end,
                "avg_logprob":-.3,"no_speech_prob":.01,**extra}
    case = {"window":w,"crop_sha256":"a"*64,"moss":[],
            "independent":[obs("row",text,2.,5.), obs("agree","请坐",7.,8.),
                           obs("gap","没有被接纳的话",10.,12.), obs("bad","英文",13.,14.,no_speech_prob=.9)],
            "invalid_independent":[{"reason":"pathological_repetition_hypothesis"}]}
    acquisition = {"windows":[w],"binding_sha256":"b"*64,"case_observations_sha256":p.digest([case])}
    catalog = a.build_catalog(recording, rows, [case], speech=speech if speech is not None else [[2,5],[7,8],[10,12]],
        overlaps=overlaps or [], singing=singing or [], acquisition=acquisition, challenger_identity={"model":"whisper"})
    acquisition[a.FIELD] = catalog
    contract = rt.build_interpretation(recording, rows, [], acquisition=acquisition)
    translated = [{**r,"machine_translated_text":english,"translated_text":english}
                  for r,english in zip(rows,["The teacher came.","Sit down."])]
    return recording, contract, translated


class Client:
    def __init__(self): self.calls=[]
    def complete(self, *,messages,**kwargs):
        payload=json.loads(messages[-1]["content"])
        self.calls.append((messages, payload))
        if "target_utterances" in payload:
            body={"reviews":[{"utterance_id":r["utterance_id"],
                "corrected_text":"The doctor came." if r["source_text"]=="老师来了" else "Sit down.",
                "reason":"fixture", "discourse_terms":[],
                "evidence_request":{"kind":"none","reference_id":"","question":"","reason":"fixture","focus":"none"}}
                for r in payload["target_utterances"]]}
        else:
            body={"decisions":{b["key"]:{"choice":"proposal","reason":"fixture"}
                for b in payload["ordered_passage"] if "key" in b}}
        return {"choices":[{"finish_reason":"stop","message":{"content":json.dumps(body)}}]}


def config():
    return TranslationReviewConfig(profile="balanced",wire_protocol="ninfer_messages",
        thinking_budget=2048,reasoning_effort="xhigh",max_tokens=4096)


def test_advisory_does_not_admit_gap_or_mutate_source():
    recording, contract, rows = fixture()
    catalog = a.validate_catalog(contract)
    assert contract["utterances"] == recording["utterances"]
    assert contract["source_interpretation"]["decisions"] == []
    assert catalog["counts"] == {"unresolved_competing_wording":1,"literal_agreement":1,
                                "unowned_gap_hypothesis":1,"insufficient_recognizer_quality":1}
    index, _ = a.review_index(contract, rows)
    assert list(index) == [rows[0]["id"]]
    targets = [{"utterance_id":r["id"]} for r in rows]
    receipt = a.project_targets(targets, index)
    assert len(receipt["included_observation_ids"]) == 1
    assert targets[0][a.WIRE_FIELD][0]["source_language_hypothesis"] == "医生来了"
    assert a.WIRE_FIELD not in targets[1]
    assert "没有被接纳的话" not in json.dumps(targets,ensure_ascii=False)


@pytest.mark.parametrize("kwargs,status", [
    ({"speech":[[7,8],[10,12]]},"insufficient_speech_support"),
    ({"singing":[[2,5]]},"ambiguous_activity_or_voice"),
    ({"overlaps":[[2,5]]},"ambiguous_activity_or_voice"),
    ({"text":"I think so"},"unusable_source_wording"),
])
def test_uninformative_observations_are_not_review_alternatives(kwargs,status):
    _, contract, rows = fixture(**kwargs)
    assert a.validate_catalog(contract)["records"][0]["status"] == status
    assert a.review_index(contract,rows)[0] == {}


def test_rehashed_gap_cannot_be_assigned_to_neighbor():
    _, contract, rows = fixture()
    cat = contract["source_interpretation"]["acquisition"][a.FIELD]
    record = cat["records"][2]
    record.update(status="unresolved_competing_wording",row_id=rows[0]["id"])
    record["observation_id"]="acoustic-"+p.digest({k:v for k,v in record.items() if k!="observation_id"})[:24]
    cat["sha256"]=p.digest({k:v for k,v in cat.items() if k!="sha256"})
    with pytest.raises(ValueError,match="association mismatch"):
        a.validate_catalog(contract)


def test_selected_source_mismatch_fails_closed():
    _, contract, rows = fixture()
    rows[0]["source_text"]="changed"
    with pytest.raises(ValueError,match="Review source differs"):
        a.review_index(contract,rows)


def test_wire_budget_and_duplicate_wording():
    targets=[{"utterance_id":"a"}]
    records=[{"observation_id":str(i),"source_language_hypothesis":t}
             for i,t in enumerate(["医生","医生。","老师","农民","字"*1024])]
    receipt=a.project_targets(targets,{"a":records})
    assert receipt["included_observation_ids"]==["0","2"]
    assert receipt["omitted_observation_ids"]==["1","3","4"]
    assert targets[0][a.WIRE_FIELD]==[records[0],records[2]]


def test_real_review_projects_exact_alternative_and_binds_resume(tmp_path):
    _, contract, rows=fixture()
    cfg=config()
    cp=tmp_path/"review.json"
    baseline=Client()
    review_translated_utterances(rows,source_language="zh",config=cfg,text_client=baseline,checkpoint_path=cp)
    assert len(baseline.calls)==2 and a.WIRE_FIELD not in baseline.calls[0][1]["target_utterances"][0]
    client=Client()
    result, report=review_translated_utterances(rows,source_language="zh",config=cfg,text_client=client,
        checkpoint_path=cp,source_contract=contract)
    assert report["status"]=="completed" and len(client.calls)==2
    first=client.calls[0][1]["target_utterances"][0]
    owned=next(b for b in client.calls[1][1]["ordered_passage"] if "key" in b)
    assert first[a.WIRE_FIELD]==owned["constituents"][0][a.WIRE_FIELD]
    assert a.GUIDANCE in client.calls[0][0][0]["content"] and a.GUIDANCE in client.calls[1][0][0]["content"]
    assert result[0]["translated_text"]=="The doctor came."
    assert result[0]["machine_translated_text"]==rows[0]["machine_translated_text"]
    assert result[0]["source_text"]==rows[0]["source_text"]
    assert report["retained_acoustic_advisory"]["semantic_resolution_established"] is False
    resume=Client()
    again, summary=review_translated_utterances(rows,source_language="zh",config=cfg,text_client=resume,
        checkpoint_path=cp,source_contract=contract)
    assert not resume.calls and summary["api_calls"]==0 and again==result


def test_no_alternative_keeps_exact_request_and_checkpoint_identity(tmp_path):
    _, contract, rows=fixture(text="老师来了")
    cfg=config()
    baseline=Client()
    cp=tmp_path/"review.json"
    result,_=review_translated_utterances(rows,source_language="zh",config=cfg,text_client=baseline,checkpoint_path=cp)
    candidate=Client()
    again,report=review_translated_utterances(rows,source_language="zh",config=cfg,text_client=candidate,
        checkpoint_path=cp,source_contract=contract)
    assert not candidate.calls and report["api_calls"]==0 and result==again
    fresh=Client()
    review_translated_utterances(rows,source_language="zh",config=cfg,text_client=fresh,source_contract=contract)
    assert fresh.calls==baseline.calls


@pytest.mark.parametrize("stage", ["proposal","comparison"])
def test_rehashed_request_cannot_change_retained_projection(tmp_path,stage):
    _, contract, rows=fixture()
    cp=tmp_path/"review.json"
    cfg=config()
    review_translated_utterances(rows,source_language="zh",config=cfg,text_client=Client(),
        checkpoint_path=cp,source_contract=contract)
    document=json.loads(cp.read_text())
    wrapped,=document["records"].values()
    state=wrapped["record"]
    old,= [k for k,v in state["requests"].items() if v["stage"]==stage]
    request=state["requests"].pop(old)
    payload=json.loads(request["messages"][-1]["content"])
    target=(payload["target_utterances"][0] if stage=="proposal" else
            next(b["constituents"][0] for b in payload["ordered_passage"] if "key" in b))
    del target[a.WIRE_FIELD]
    request["messages"][-1]["content"]=json.dumps(payload,ensure_ascii=False,separators=(",",":"))
    new=digest(request)
    state["requests"][new]=request
    if stage=="proposal":
        state["proposal_request_sha256"]=new
    else:
        for entry in state["entries"].values():
            if entry.get("comparison_request_sha256")==old:
                entry["comparison_request_sha256"]=new
    wrapped["sha256"]=digest(state)
    cp.write_text(json.dumps(document))
    client=Client()
    result,report=review_translated_utterances(rows,source_language="zh",config=cfg,text_client=client,
        checkpoint_path=cp,source_contract=contract)
    assert report["status"]=="completed_with_errors" and not client.calls
    assert any("retained acoustic projection mismatch" in e for e in report["errors"])
    assert [r["translated_text"] for r in result]==[r["machine_translated_text"] for r in rows]


def test_public_pipeline_and_offline_render(tmp_path,monkeypatch):
    from nvidia_transcribe import subtitle_pipeline as pipeline
    from nvidia_transcribe.media import compute_file_sha256
    from nvidia_transcribe.subtitles import SubtitleConfig
    from nvidia_transcribe.translation import TranslationConfig
    media=tmp_path/"clip.wav"
    media.write_bytes(b"synthetic media")
    recording, contract, rows=fixture(source={"path":str(media),"content_sha256":compute_file_sha256(media),
                                             "selected_audio_stream":0,"duration_s":30.})
    path=tmp_path/"recording.json"
    path.write_text(json.dumps(recording))
    original=path.read_bytes()
    monkeypatch.setattr(rt,"recover_source",lambda *args,**kw:
        (deepcopy(contract),deepcopy(recording["source_quality"]),"fixture"))
    def translate(utterances,**kw):
        assert all(a.WIRE_FIELD not in u for u in utterances)
        return [{**u,"translated_text":r["machine_translated_text"],
                 "machine_translated_text":r["machine_translated_text"]} for u,r in zip(utterances,rows)], {"status":"completed"}
    monkeypatch.setattr(pipeline,"translate_utterances",translate)
    cfg=pipeline.SubtitlePipelineConfig(translation=TranslationConfig(backend="riva"),
        translation_review=config(),review_evidence="off",subtitles=SubtitleConfig(ass_layout="standard"),
        episode_stem="clip")
    client=Client()
    resources={role:object() for role in rt.REQUIRED_ROLES}
    from types import SimpleNamespace
    resources["riva_translation"]=SimpleNamespace(name="fixture")
    out=tmp_path/"out"
    result=pipeline.generate_subtitles(media,recording_contract_path=path,output_dir=out,config=cfg,
        lifecycle=object(),lifecycle_resources=resources,text_client=client)
    assert len(client.calls)==2 and a.WIRE_FIELD in client.calls[0][1]["target_utterances"][0]
    assert path.read_bytes()==original
    selected=json.loads((out/"translated.contract.json").read_text())
    assert a.validate_catalog(selected)["source_truth_accepted"] is False
    assert len(selected["utterances"])==2 and selected["utterances"][0]["translated_text"]=="The doctor came."
    files={fmt: __import__("pathlib").Path(result["files"][fmt]).read_bytes() for fmt in ("srt","ass")}
    assert all(b"The doctor came." in v for v in files.values())
    monkeypatch.setattr(rt,"recover_source",lambda *args,**kw:pytest.fail("offline acquisition"))
    replay=pipeline.generate_subtitles(output_dir=out,config=replace(cfg,re_render_only=True))
    assert all(__import__("pathlib").Path(replay["files"][fmt]).read_bytes()==data for fmt,data in files.items())
    assert replay["cue_lineage"]==result["cue_lineage"]


def test_matched_runner_verifies_actual_initial_request_delta(tmp_path):
    from scripts.evaluate_retained_acoustic import verify_initial_pair
    _, contract, rows=fixture()
    ids={r["id"] for r in rows}
    baseline=tmp_path/"baseline"
    candidate=tmp_path/"candidate"
    baseline.mkdir()
    candidate.mkdir()
    for path,source in ((baseline,None),(candidate,contract)):
        review_translated_utterances(rows,source_language="zh",config=config(),text_client=Client(),
            checkpoint_path=path/"translation-review.checkpoint.json",source_contract=source)
    item={"candidate_contract":contract,"primary_rows":rows}
    proof=verify_initial_pair(baseline,candidate,item,ids)
    assert proof["exact_declared_delta"] and len(proof["projection"]["included_observation_ids"])==1

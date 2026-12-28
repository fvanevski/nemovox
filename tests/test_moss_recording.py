"""Native event invariants, no live GPU required."""
import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from nvidia_transcribe import moss_recording as moss
from nvidia_transcribe.model_resources import ModelResources, ResourceConfigError, _validate_resource


def generation(text, count=120):
    return {"text": text, "generated_tokens": count, "max_new_tokens": 4096,
            "prompt_len": 200, "max_input_tokens": 131072,
            "device": "cuda:0", "dtype": "torch.bfloat16",
            "generation_control": {"policy": "moss-generation-control/v1", "status": "completed"}}


def build(text):
    return moss.build_native_recording({"path": "clip.wav"}, "zh", {"model": "local"}, generation(text), 30.0, "audio")


def test_contiguous_native_events_preserve_speech_repeats_overlap_and_scope():
    raw = "[0.75][S01]完整句子[4.67][2.00][S02]插话[3.50][5.15][S01]完整句子[12.21]"
    c = build(raw)
    moss.validate_moss_contract(c)
    assert [r["source_text"] for r in c["utterances"]] == ["完整句子", "插话", "完整句子"]
    assert [r["speaker_id"] for r in c["utterances"]] == ["S01", "S02", "S01"]
    assert [r["source_start"] for r in c["utterances"]] == [0.75, 2.0, 5.15]
    assert all(not r["source_words"] and not r["source_characters"] and not r["source_unit_ids"]
               for r in c["utterances"])
    assert c["native_dialogue"]["coverage_verified"] is False


def test_small_end_quantization_and_material_invalid_intervals():
    c = build("[1][S01] Bonjour [2][4][S02] erreur [4][28.12][S02] fin [30.04][29][S01] hors [31]")
    moss.validate_moss_contract(c)
    by_text = {r["source_text"]: r for r in c["utterances"]}
    assert by_text["fin"]["source_end"] == 30
    assert by_text["fin"]["timestamp_provenance"]["raw_end"] == "30.04"
    assert by_text["erreur"]["source_start"] is None
    assert by_text["hors"]["source_end"] is None
    assert len(c["native_dialogue"]["untimed_event_ids"]) == 2


@pytest.mark.parametrize("raw", ["junk[1][S01]ok[2]", "[1][S01]ok[2]junk",
    "[1][S01]unfinished", "[1][S01][2][S02]x[3]", "[1][S01] [2]"])
def test_generation_cannot_silently_drop_unparsed_material(raw):
    with pytest.raises(ValueError):
        build(raw)


def test_token_budget_exhaustion_rejected():
    with pytest.raises(ValueError, match="capacity"):
        moss.build_native_recording({}, "fr", {}, generation("[1][S01]ok[2]",4096), 30, "audio")
    assert moss._token_budget(1800) > 4096


def test_retained_native_contract_rejects_invalid_times_and_fake_lexical_observations():
    c = build("[1][S01]Bonjour[2]")
    c["utterances"][0]["source_end"] = 31
    with pytest.raises(ValueError, match="bounds"):
        moss.validate_moss_contract(c)
    c = build("[1][S01]Bonjour[2]")
    c["utterances"][0]["source_unit_ids"] = ["invented"]
    with pytest.raises(ValueError, match="event"):
        moss.validate_moss_contract(c)


def test_resource_admission():
    spec = {"adapter": "moss_events", "model": "MOSS", "checkpoint_path": "/local/model",
            "worker_python": "/local/python", "device": "cuda:0"}
    r = _validate_resource("moss_local", spec)
    registry = ModelResources({"moss_local": r}, {"asr": "moss_local"})
    assert registry.resolve("asr") == r
    with pytest.raises(ResourceConfigError):
        registry.resolve("asr", endpoint="http://localhost:8000/v1")
    with pytest.raises(ResourceConfigError):
        _validate_resource("moss_local", {**spec, "device": "cpu"})


def test_checkpoint_reuses_and_refuses_modified_generation(tmp_path, monkeypatch):
    media_path = tmp_path / "input.wav"
    media_path.write_bytes(b"input")
    media = SimpleNamespace(path=str(media_path), duration_s=30.0, to_dict=lambda: {"path": str(media_path), "duration_s": 30})
    monkeypatch.setattr(moss, "probe_media", lambda *a, **k: media)
    monkeypatch.setattr(moss, "_resource_identity", lambda r: {"model": "test"})
    def extract(*a, **kw):
        kw["out_wav"].write_bytes(b"wav")
        return 30.0
    monkeypatch.setattr(moss, "extract_wav_segment", extract)
    monkeypatch.setattr(moss, "validate_wav_file", lambda *a, **k: (30.0, "pcm"))
    calls = []
    @contextmanager
    def worker(**kwargs):
        calls.append("lease")
        yield
    def run(args, **kwargs):
        calls.append("inference")
        Path(args[args.index("--output")+1]).write_text(json.dumps(generation("[1][S01]Bonjour[2]")))
    monkeypatch.setattr(moss.subprocess, "run", run)
    options = dict(output_dir=tmp_path / "out", resource=SimpleNamespace(adapter="moss_events",
        name="moss", checkpoint_path=str(tmp_path), worker_python="python"), lifecycle=SimpleNamespace(worker=worker),
        source_language="fr")
    first = moss.process_moss_media(media_path, **options)
    second = moss.process_moss_media(media_path, **options)
    assert first["contract"] == second["contract"]
    assert second["resume"] == "reused"
    assert calls == ["lease", "inference"]
    Path(first["native_generation_path"]).write_text("{}")
    with pytest.raises(ValueError, match="identity mismatch"):
        moss.process_moss_media(media_path, **options)
    assert calls == ["lease", "inference"]


def test_native_repetitions_and_short_turns_are_not_legacy_ctc_fragments():
    from nvidia_transcribe.translation import TranslationConfig, translate_utterances
    c = build("[1][S01]好[2][2.1][S01]好[3][3.1][S02]了[4]")
    rows = c["utterances"]
    out, _ = translate_utterances(rows, source_language="zh", config=TranslationConfig(backend="none"))
    assert [r["translated_text"] for r in out] == ["好", "好", "了"]
    assert [r["id"] for r in out] == [r["id"] for r in rows]
    assert all(not r.get("merged_into") for r in out)


def test_worker_status_is_not_endpoint_health(tmp_path, monkeypatch):
    from nvidia_transcribe.resource_lifecycle import ModelLifecycle
    from nvidia_transcribe import resource_lifecycle
    (tmp_path / "config.json").write_text("{}")
    worker = tmp_path / "python"
    worker.touch()
    resource = _validate_resource("moss_local", {"adapter":"moss_events", "model":"MOSS",
        "checkpoint_path":str(tmp_path), "worker_python":str(worker), "device":"cuda:0"})
    monkeypatch.setattr(resource_lifecycle.subprocess, "run", lambda *a, **k: pytest.fail("endpoint probe"))
    assert ModelLifecycle().inspect(resource) == {"state":"startable_local_worker",
        "ready":False, "managed":True, "startable":True}


def test_native_recording_continuation_uses_event_contract_and_no_lexical_review(tmp_path, monkeypatch):
    from nvidia_transcribe import subtitle_pipeline as pipeline
    from nvidia_transcribe.translation import TranslationConfig
    from nvidia_transcribe.translation_review import TranslationReviewConfig
    c = build("[1][S01]Bonjour[3][5][S02]Salut[7]")
    c["source_language"] = "fr"
    for r in c["utterances"]:
        r["source_language"] = "fr"
    path = tmp_path / "recording.contract.json"
    path.write_text(json.dumps(c))
    monkeypatch.setattr(pipeline, "assess_recording_activity", lambda *a, **k: pytest.fail("implicit acoustic worker"))
    cfg = pipeline.SubtitlePipelineConfig(source_language="fr",
        translation=TranslationConfig(backend="none"),
        translation_review=TranslationReviewConfig(profile="off"), episode_stem="clip")
    meta = pipeline.generate_subtitles(recording_contract_path=path, output_dir=tmp_path / "subtitles", config=cfg)
    translated = json.loads(Path(meta["files"]["translated_contract"]).read_text())
    assert [r["source_text"] for r in translated["utterances"]] == ["Bonjour", "Salut"]
    assert translated["native_dialogue"]["event_count"] == 2
    assert meta["source_quality"]["status"] == "assessed"
    assert meta["source_quality"]["scope"] == "geometry_only"
    from dataclasses import replace
    with pytest.raises(ValueError, match="Explicit acoustic assessment"):
        pipeline.generate_subtitles(recording_contract_path=path,
            output_dir=tmp_path / "reject", config=replace(cfg, source_quality="on"))


def test_fresh_subtitle_pipeline_selects_native_worker_and_preserves_events(tmp_path, monkeypatch):
    from nvidia_transcribe import subtitle_pipeline as pipeline
    from nvidia_transcribe.translation import TranslationConfig
    from nvidia_transcribe.translation_review import TranslationReviewConfig
    media = tmp_path / "episode.wav"
    media.write_bytes(b"media")
    contract = build("[1][S01]完整句子[3][4][S02]另一句[6]")
    calls = []
    def native(path, **kw):
        calls.append((path, kw["resource"].adapter))
        return {"contract": contract, "contract_path": str(tmp_path / "recording.contract.json")}
    monkeypatch.setattr(pipeline, "recognize_recording", native)
    monkeypatch.setattr(pipeline, "assess_recording_activity", lambda *a, **k: pytest.fail("implicit acoustic worker"))
    cfg = pipeline.SubtitlePipelineConfig(source_language="zh", translation=TranslationConfig(backend="none"),
        translation_review=TranslationReviewConfig(profile="off"), episode_stem="clip")
    resource = SimpleNamespace(adapter="moss_events")
    meta = pipeline.generate_subtitles(media, output_dir=tmp_path / "out", config=cfg,
        lifecycle=object(), lifecycle_resources={"asr":resource})
    assert calls == [(media, "moss_events")]
    assert meta["source_quality"]["status"] == "assessed"
    assert meta["source_quality"]["scope"] == "geometry_only"
    assert json.loads(Path(meta["files"]["translated_contract"]).read_text())["native_dialogue"]["event_count"] == 2


def test_native_cli_uses_worker_and_reports_ordinary_recording_summary(tmp_path, monkeypatch, capsys):
    from nvidia_transcribe import cli
    cfg = tmp_path / "resources.json"
    cfg.write_text(json.dumps({"version":1,"resources":{"moss_local":{
        "adapter":"moss_events","model":"MOSS","checkpoint_path":str(tmp_path),
        "worker_python":"/local/python","device":"cuda:0"}},"roles":{"asr":"moss_local"}}))
    c = build("[1][S01]完整句子[3]")
    c["source"]["duration_s"] = 30
    def run(*args, **kwargs):
        assert kwargs["resource"].adapter == "moss_events"
        return {"contract":c, "contract_path":"recording.contract.json"}
    monkeypatch.setattr(cli, "recognize_recording", run)
    assert cli.main(["process-media","episode.wav","--output-dir",str(tmp_path/"out"),
        "--source-language","zh","--model-resources",str(cfg)]) == 0
    assert json.loads(capsys.readouterr().out)["utterance_count"] == 1


def test_resource_identity_and_str_media_path_hashing(tmp_path, monkeypatch):
    ckpt = tmp_path / "model"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}")
    (ckpt / "model.safetensors").write_bytes(b"weights")
    worker = tmp_path / "python"
    worker.touch()
    resource = _validate_resource("moss_local", {
        "adapter": "moss_events", "model": "MOSS",
        "checkpoint_path": str(ckpt), "worker_python": str(worker), "device": "cuda:0",
    })
    monkeypatch.setattr(moss.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout='{"ok": true}'))
    ident = moss._resource_identity(resource)
    assert ident["adapter_sha256"] and ident["worker_sha256"]
    assert set(ident["assets"]) == {"config.json", "model.safetensors"}
    media = tmp_path / "clip.wav"
    media.write_bytes(b"abc")
    c = build("[1][S01]Bonjour[2]")
    c["source"]["content_sha256"] = moss.compute_file_sha256(media)
    moss.validate_moss_contract(c, media_path=str(media))

def test_supplementary_nonlexical_spans_preserve_raw_ordinals_and_strict_primary():
    raw = "[0.1][S01][0.3][1][S02]Hello[2][3][S01]  [4][5][S02]Hello[6]"
    with pytest.raises(moss.DialogueGrammarError):
        moss.parse_dialogue(raw,30.)
    c=moss.build_native_recording({"path":"clip.wav"},"en",{"model":"local"},
        generation(raw),30.,"audio",supplementary=True)
    moss.validate_moss_contract(c,supplementary=True)
    with pytest.raises(ValueError,match="not interchangeable"):
        moss.validate_moss_contract(c)
    rows=c["utterances"]
    assert [r["id"] for r in rows]==["event-00001","event-00003"]
    assert [r["source_text"] for r in rows]==["Hello","Hello"]
    receipt=c["native_dialogue"]["supplementary_observation"]
    assert receipt["status"]=="lexical_observations"
    assert receipt["absence_of_speech_verified"] is False
    assert [r["native_event_index"] for r in receipt["nonlexical_spans"]]==[0,2]
    assert [raw[s:e] for s,e in (r["raw_character_span"] for r in receipt["nonlexical_spans"])]==[
        "[0.1][S01][0.3]","[3][S01]  [4]"]
    assert c["native_dialogue"]["generation_sha256"]==moss._digest(generation(raw))


@pytest.mark.parametrize("raw,status,count",[
    ("[1][S01][2][2][S01][3]","no_lexical_observations",2),
    ("","no_lexical_observations",0),
    ("[1][S01]Hello[2] trailing","rejected_grammar",0),
    ("[1][S01][2][3][S02]incomplete","rejected_grammar",1),
    ("[1][S01]Hello[S02]world[2]","rejected_grammar",0),
])
def test_supplementary_empty_or_malformed_never_promotes_partial_lexical_text(raw,status,count):
    c=moss.build_native_recording({"path":"clip.wav"},"en",{"model":"local"},
        generation(raw),30.,"audio",supplementary=True)
    moss.validate_moss_contract(c,supplementary=True)
    assert c["utterances"]==[]
    receipt=c["native_dialogue"]["supplementary_observation"]
    assert receipt["status"]==status and len(receipt["nonlexical_spans"])==count
    assert bool(receipt["grammar_error"])==(status=="rejected_grammar")


def test_supplementary_capacity_is_rejected_not_salvaged_and_primary_still_fails():
    g=generation("[1][S01]Hello[2][2][S01][3][3][S01",4096)
    args=({"path":"clip.wav"},"en",{"model":"local"},g,30.,"audio")
    with pytest.raises(ValueError,match="capacity"):
        moss.build_native_recording(*args)
    c=moss.build_native_recording(*args,supplementary=True)
    moss.validate_moss_contract(c,supplementary=True)
    assert c["utterances"]==[]
    r=c["native_dialogue"]["supplementary_observation"]
    assert r["status"]=="rejected_capacity"
    assert r["capacity"]=={"generated_tokens":4096,"max_new_tokens":4096}
    assert r["absence_of_speech_verified"] is False
    assert r["nonlexical_spans"]==[] and r["grammar_error"] is None
    assert c["native_dialogue"]["generation_sha256"]==moss._digest(g)
    for bad in ({"generated_tokens":4097},{"generated_tokens":None},{"generated_tokens":True},
                {"max_new_tokens":0,"generated_tokens":0},{"prompt_len":0},{"text":None}):
        invalid={**g,**bad}
        with pytest.raises(ValueError,match="accounting"):
            moss.build_native_recording(*args[:3],invalid,*args[4:],supplementary=True)
    r["capacity"]["generated_tokens"]=4095
    with pytest.raises(ValueError,match="capacity rejection"):
        moss.validate_moss_contract(c,supplementary=True)


@pytest.mark.parametrize("raw,status",[
    ("[1][S01][2][2][S02]Hello[3]","lexical_observations"),
    ("[1][S01][2]","no_lexical_observations"),
    ("[1][S01]Hello[2] unconsumed","rejected_grammar"),
    ("[1][S01]Hello[2][2][S01","rejected_capacity"),
])
def test_supplementary_worker_checkpoint_replays_disposition_without_inference(tmp_path,monkeypatch,raw,status):
    media_path=tmp_path/"input.wav"
    media_path.write_bytes(b"input")
    media=SimpleNamespace(path=str(media_path),duration_s=30.,
        to_dict=lambda:{"path":str(media_path),"duration_s":30.})
    monkeypatch.setattr(moss,"probe_media",lambda *a,**k:media)
    monkeypatch.setattr(moss,"_resource_identity",lambda r:{"model":"test"})
    def extract(*a,**kw):
        kw["out_wav"].write_bytes(b"wav")
        return 30.
    monkeypatch.setattr(moss,"extract_wav_segment",extract)
    monkeypatch.setattr(moss,"validate_wav_file",lambda *a,**k:(30.,"pcm"))
    calls=[]
    @contextmanager
    def lease(**kwargs):
        calls.append("lease")
        yield
    def run(args,**kwargs):
        calls.append("inference")
        Path(args[args.index("--output")+1]).write_text(json.dumps(
            generation(raw,4096 if status=="rejected_capacity" else 120)))
    monkeypatch.setattr(moss.subprocess,"run",run)
    options=dict(output_dir=tmp_path/"out",resource=SimpleNamespace(adapter="moss_events",
        name="moss",checkpoint_path=str(tmp_path),worker_python="python"),
        lifecycle=SimpleNamespace(worker=lease),source_language="en",supplementary=True)
    first=moss.process_moss_media(media_path,**options)
    replay=moss.process_moss_media(media_path,**options)
    assert first["contract"]==replay["contract"]
    assert first["contract"]["native_dialogue"]["supplementary_observation"]["status"]==status
    assert replay["resume"]=="reused" and calls==["lease","inference"]
    with pytest.raises(ValueError,match="identity mismatch"):
        moss.process_moss_media(media_path,**{**options,"supplementary":False})
    Path(first["native_generation_path"]).write_text("{}")
    with pytest.raises(ValueError,match="identity mismatch"):
        moss.process_moss_media(media_path,**options)
    assert calls==["lease","inference"]



def test_hotword_request_is_keyed_and_receipt_bound(tmp_path, monkeypatch):
    media_path = tmp_path / "input.wav"
    media_path.write_bytes(b"input")
    media = SimpleNamespace(path=str(media_path), duration_s=30.0, to_dict=lambda: {"path": str(media_path), "duration_s": 30})
    monkeypatch.setattr(moss, "probe_media", lambda *a, **k: media)
    monkeypatch.setattr(moss, "_resource_identity", lambda r: {"model": "test"})
    def extract(*a, **kw):
        kw["out_wav"].write_bytes(b"wav")
        return 30.0
    monkeypatch.setattr(moss, "extract_wav_segment", extract)
    monkeypatch.setattr(moss, "validate_wav_file", lambda *a, **k: (30.0, "pcm"))
    sent, echo = [], {"value": None}
    @contextmanager
    def worker(**kwargs):
        yield
    def run(args, **kwargs):
        words = json.loads(args[args.index("--hotwords") + 1])
        sent.append(words)
        Path(args[args.index("--output")+1]).write_text(json.dumps(
            {**generation("[1][S01]林汐[2]"), "hotwords": words if echo["value"] is None else echo["value"]}))
    monkeypatch.setattr(moss.subprocess, "run", run)
    options = dict(resource=SimpleNamespace(adapter="moss_events", name="moss", checkpoint_path=str(tmp_path),
        worker_python="python"), lifecycle=SimpleNamespace(worker=worker), source_language="zh")
    plain = moss.process_moss_media(media_path, output_dir=tmp_path / "plain", **options)
    hinted = moss.process_moss_media(media_path, output_dir=tmp_path / "hinted", hotwords=("林汐",), **options)
    assert sent == [[], ["林汐"]]
    assert "recognition_hotwords" not in plain["contract"]["native_dialogue"]
    assert hinted["contract"]["native_dialogue"]["recognition_hotwords"] == ["林汐"]
    assert json.loads((tmp_path / "hinted" / "manifest.json").read_text())["key"]["hotwords"] == ["林汐"]
    assert "hotwords" not in json.loads((tmp_path / "plain" / "manifest.json").read_text())["key"]
    # The same directory under a different hint is a different request.
    with pytest.raises(ValueError, match="identity mismatch"):
        moss.process_moss_media(media_path, output_dir=tmp_path / "hinted", hotwords=("林夕",), **options)
    echo["value"] = []
    with pytest.raises(ValueError, match="hotword receipt"):
        moss.process_moss_media(media_path, output_dir=tmp_path / "fresh", hotwords=("林汐",), **options)
    echo["value"] = None
    # A crop of a hinted recording carries the same hint context, keyed like any request.
    crop = moss.process_moss_media(media_path, output_dir=tmp_path / "crop", hotwords=("林汐",),
                                   supplementary=True, **options)
    assert sent[-1] == ["林汐"] and crop["contract"]["native_dialogue"]["recognition_hotwords"] == ["林汐"]


def test_unpaired_terminal_timestamp_is_ignored_and_recorded():
    # A completed generation ending in a lone start timestamp: no speaker, text or interval.
    c = build("[0.75][S01]完整句子[4.67][5.15][S02]插话[8.50][29.80]")
    moss.validate_moss_contract(c)
    assert [r["source_text"] for r in c["utterances"]] == ["完整句子", "插话"]
    assert c["native_dialogue"]["unpaired_terminal_timestamp"]["raw_timestamp"] == "29.80"
    assert any("Unpaired terminal" in w for w in c["processing_warnings"])
    assert "unpaired_terminal_timestamp" not in build("[0.75][S01]完整句子[4.67]")["native_dialogue"]


@pytest.mark.parametrize("raw", [
    "[0.75][S01]完整句子[4.67][5.0]插话[8.5]",       # a bare timestamp before more output
    "[0.75][S01]完整句子[4.67][29.8] trailing",      # text after the lone timestamp
    "[0.75][S01]完整句子[4.67][29.8][S02]",           # a speaker tag with no closing timestamp
    "[0.75][S01]完整句子[4.67][29.8][30.0]",          # two unpaired timestamps
])
def test_other_unconsumed_output_is_still_rejected(raw):
    with pytest.raises(moss.DialogueGrammarError):
        build(raw)

"""Offline rerender must never enter the inference workflow."""
import json
from pathlib import Path

import pytest

from nvidia_transcribe import cli, subtitle_pipeline as pipeline


@pytest.fixture
def prohibit_inference(monkeypatch):
    calls = []

    def forbidden(*args, **kwargs):
        calls.append("inference stage")
        pytest.fail("Offline rerender entered an inference stage")

    for name in ("managed_text_client", "recognize_recording",
                 "assess_recording_activity", "assess_native_dialogue", "preserve_source_utterances",
                 "translate_utterances", "review_translated_utterances"):
        monkeypatch.setattr(pipeline, name, forbidden)
    return calls


@pytest.mark.parametrize("input_kind", ["media", "recording", "none"])
def test_missing_translated_contract_fails_shared_pipeline_before_inference(
        tmp_path, input_kind, prohibit_inference):
    media = tmp_path / "synthetic.wav"
    media.touch()
    recording = tmp_path / "recording.contract.json"
    recording.write_text(json.dumps({"utterances": []}))
    out = tmp_path / "missing"
    with pytest.raises(FileNotFoundError, match="Offline re-render requires"):
        pipeline.generate_subtitles(
            media if input_kind == "media" else None,
            recording_contract_path=recording if input_kind == "recording" else None,
            output_dir=out, config=pipeline.SubtitlePipelineConfig(re_render_only=True),
            lifecycle=object(), lifecycle_resources={"asr": object()})
    assert not out.exists()
    assert not prohibit_inference


@pytest.mark.parametrize("input_kind", ["media", "recording", "none"])
def test_cli_missing_translated_contract_rejects_before_model_acquisition(
        tmp_path, monkeypatch, capsys, input_kind, prohibit_inference):
    # Use the public CLI with default, read-only resource bindings.
    monkeypatch.delenv("NEMOVOX_MODEL_RESOURCES", raising=False)
    out = tmp_path / "missing"
    args = ["generate-subtitles", "--output-dir", str(out),
            "--source-language", "fr", "--re-render"]
    if input_kind == "media":
        media = tmp_path / "synthetic.wav"
        media.touch()
        args.insert(1, str(media))
    elif input_kind == "recording":
        recording = tmp_path / "recording.contract.json"
        recording.write_text(json.dumps({"source_language": "fr", "utterances": []}))
        args.extend(["--recording-contract", str(recording)])
    assert cli.main(args) == 1
    assert "Offline re-render requires" in capsys.readouterr().err
    assert not out.exists()
    assert not prohibit_inference


def test_existing_contract_rerenders_both_formats_without_inference_or_mutation(
        tmp_path, prohibit_inference):
    translated = {
        "schema_version": "nemotron-recording-contract/v1",
        "source": {"path": "/synthetic/example.wav", "duration_s": 10.0},
        "source_language": "fr", "target_language": "en",
        "utterances": [{"id": "u1", "source_text": "On y va !",
                        "translated_text": "Let's go!", "speaker_id": "SPK_A",
                        "source_start": 1.0, "source_end": 3.0}],
    }
    contract = tmp_path / "translated.contract.json"
    original_bytes = json.dumps(translated).encode()
    contract.write_bytes(original_bytes)
    result = pipeline.generate_subtitles(
        output_dir=tmp_path,
        config=pipeline.SubtitlePipelineConfig(re_render_only=True, formats=("srt", "ass")),
        lifecycle=object(), lifecycle_resources={"asr": object()})
    for fmt in ("srt", "ass"):
        assert "Let's go!" in Path(result["files"][fmt]).read_text(encoding="utf-8")
    assert contract.read_bytes() == original_bytes
    assert not prohibit_inference


@pytest.mark.parametrize("bad_input", ["directory", "invalid_json"])
def test_rerender_unusable_contract_does_not_fall_back_to_inference(
        tmp_path, bad_input, prohibit_inference):
    contract = tmp_path / "translated.contract.json"
    if bad_input == "directory":
        contract.mkdir()
        expected = FileNotFoundError
    else:
        contract.write_text("not JSON")
        expected = json.JSONDecodeError
    with pytest.raises(expected):
        pipeline.generate_subtitles(
            output_dir=tmp_path, config=pipeline.SubtitlePipelineConfig(re_render_only=True),
            lifecycle=object(), lifecycle_resources={"asr": object()})
    assert not prohibit_inference


def test_presentation_observations_persist_and_replay_without_media(tmp_path, monkeypatch, prohibit_inference):
    from nvidia_transcribe import presentation
    source = {"fingerprint_sha256": "a"*64, "duration_s": 10.0}
    contract = {"source": source, "utterances": [
        {"id":"one", "source_start":1., "source_end":3., "translated_text":"Selected English."}]}
    path = tmp_path / "translated.contract.json"
    path.write_text(json.dumps(contract))
    original = path.read_bytes()
    doc = {"schema":presentation.SCHEMA,"media_fingerprint_sha256":source["fingerprint_sha256"],
           "duration_s":10., "frame_size":[1920,1080], "active_picture":[0,.12,1,.87],
           "samples":[], "status":"sampled", "caption_status":"unknown",
           "known_scene_boundaries_s":[]}
    calls = []
    def observe(media, actual_source, *, intervals):
        calls.append(media)
        assert actual_source == source
        assert intervals and all(a < b for a, b in intervals)
        return doc
    monkeypatch.setattr(presentation,"observe_media",observe)
    cfg = pipeline.SubtitlePipelineConfig(re_render_only=True, episode_stem="admitted-video")
    first = pipeline.generate_subtitles(tmp_path/"admitted-video.mkv",output_dir=tmp_path,config=cfg)
    ass = Path(first["files"]["ass"]).read_bytes()
    assert json.loads((tmp_path/"presentation.observations.json").read_text()) == doc
    second = pipeline.generate_subtitles(output_dir=tmp_path,config=cfg)
    assert Path(second["files"]["ass"]).read_bytes() == ass
    assert first["cue_lineage"] == second["cue_lineage"]
    assert len(calls) == 1 and not prohibit_inference and path.read_bytes() == original


@pytest.mark.parametrize(("layout","formats"), [
    ("auto", ("srt","ass")), ("standard", ("srt","ass")),
    ("raised_main", ("ass",)), ("auto", ("srt",)),
])
def test_retained_scene_constraints_are_independent_of_layout_and_format(
        tmp_path, monkeypatch, prohibit_inference, layout, formats):
    from nvidia_transcribe import presentation
    from nvidia_transcribe.subtitles import SubtitleConfig

    source = {"fingerprint_sha256":"a"*64,"duration_s":10.0}
    contract = {"source":source,"utterances":[
        {"id":"one","source_start":1.0,"source_end":1.4,
         "translated_text":"This complete sentence requires more reading time."}]}
    path = tmp_path/"translated.contract.json"
    path.write_text(json.dumps(contract))
    original = path.read_bytes()
    doc = {"schema":presentation.SCHEMA,"media_fingerprint_sha256":source["fingerprint_sha256"],
           "duration_s":10.0,"frame_size":[1920,1080],"active_picture":None,
           "samples":[],"known_scene_boundaries_s":[2.2],"status":"sampled","caption_status":"unknown",
           # The boundary is a shot change an onset window observed; the
           # window does not cover the cue's onset, so it allows no lead-in.
           "targeted_samples":[{"time_s":2.6,"onset_s":2.5,"window_s":[2.15,2.55],"frame_interval_s":.04,
                                "cuts_s":[2.2],"caption_candidates":[],
                                "onset_frame":{"time_s":2.55,"caption_candidates":[],"held_candidates":[]}}]}
    obs = tmp_path/"presentation.observations.json"
    obs.write_text(json.dumps(doc))
    def forbidden(*args, **kwargs):
        pytest.fail("Offline rendering reacquired presentation observations")
    monkeypatch.setattr(presentation,"observe_media",forbidden)
    result = pipeline.generate_subtitles(output_dir=tmp_path,
        config=pipeline.SubtitlePipelineConfig(re_render_only=True,formats=formats,
            subtitles=SubtitleConfig(ass_layout=layout)))
    assert path.read_bytes() == original and json.loads(obs.read_text()) == doc
    assert "presentation_observations" in result["files"] and not prohibit_inference
    for fmt,key,count in (("ass","cue_lineage","ass_displayed_cues"),
                          ("srt","srt_cue_lineage","srt_displayed_cues")):
        if fmt in formats:
            assert result["subtitles"][count] == 1
            # Pressured, but the retained observations hold no onset window.
            # Padding stops at the boundary; a reading hold (SRT, automatic
            # ASS) continues through it until the line can be read at 22 CPS.
            conflicts = result[key][0]["conflicts"]
            held = fmt == "srt" or layout == "auto"
            assert result[key][0]["display_interval"] == ([1.0,3.28] if held else [1.0,2.2])
            assert ("display_reading_hold:1.08s" in conflicts) == held
            assert not any(c.startswith("display_lead_in:") for c in conflicts)
            assert "display_clamped_at_known_scene_boundary" in conflicts
            assert fmt in result["files"]
        else:
            assert result["subtitles"][count] == 0
            assert result[key] == [] and fmt not in result["files"]


def test_public_offline_cli_does_not_resolve_model_registry(tmp_path, monkeypatch, prohibit_inference):
    def forbidden(*args, **kwargs):
        pytest.fail("Offline CLI accessed model registry or lifecycle")
    monkeypatch.setattr(cli, "load_model_resources", forbidden)
    monkeypatch.setattr(cli, "ModelLifecycle", forbidden)
    path = tmp_path / "translated.contract.json"
    raw = json.dumps({"source":{"duration_s":5}, "source_language":"en", "target_language":"en",
        "utterances":[{"id":"u1","source_text":"Hello","translated_text":"Hello",
                       "source_start":1,"source_end":3}]}).encode()
    path.write_bytes(raw)
    assert cli.main(["generate-subtitles","--re-render","--output-dir",str(tmp_path)]) == 0
    meta = json.loads((tmp_path / "subtitles.metadata.json").read_text())
    assert meta["offline_render_receipt"]["input_contract_sha256"] == meta["offline_render_receipt"]["output_contract_sha256"]
    assert path.read_bytes() == raw and not prohibit_inference

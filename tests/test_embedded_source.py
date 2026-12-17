"""Actual FFmpeg fixtures plus deterministic source/ownership authority tests."""
import copy
from pathlib import Path
import subprocess

import pytest

from nvidia_transcribe import embedded_source as route
from nvidia_transcribe.embedded_text import EmbeddedTextError


def make_media(tmp_path, *, cues=None, flags="0"):
    sub = tmp_path / "source.srt"
    sub.write_text(cues or "1\n00:00:00,500 --> 00:00:01,000\n甲\n\n2\n00:00:01,000 --> 00:00:02,000\n乙\n",
                   encoding="utf-8")
    path = tmp_path / "source.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi",
                    "-i", "anullsrc=r=16000:cl=mono", "-i", str(sub), "-t", "3",
                    "-map", "0:a", "-map", "1:s", "-c:a", "flac", "-c:s", "subrip",
                    "-metadata:s:a:0", "language=zho", "-metadata:s:s:0", "language=chi",
                    "-disposition:s:0", flags, str(path)], check=True, timeout=30)
    return path


def acquire(path, kind):
    return route.acquire(path, route=kind, stream=1, audio=0, language="zh")


def test_editorial_source_receipt_and_no_speech_authority(tmp_path):
    media = make_media(tmp_path)
    receipt, source = acquire(media, "subtitle")
    doc = route.build_editorial(receipt, source)
    assert doc["source_kind"] == "embedded_editorial_text"
    assert doc["model_provenance"]["asr_acquired"] is False
    assert doc["speakers"] == [] and "native_dialogue" not in doc
    assert [r["source_text"] for r in doc["utterances"]] == ["甲", "乙"]
    assert [r["source_start"] for r in doc["utterances"]] == [.5, 1.]
    assert all(r["speaker_id"] is None for r in doc["utterances"])
    assert route.inspect_tracks(media)[0]["index"] == 1
    for key, value in [("source_text", "invented"), ("speaker_id", "S0"),
                       ("source_start", .6), ("refined_text", "invented")]:
        bad = copy.deepcopy(doc)
        bad["utterances"][0][key] = value
        with pytest.raises(EmbeddedTextError):
            route.validate_contract(bad)
    bad = copy.deepcopy(doc)
    del bad["embedded_source"]
    with pytest.raises(EmbeddedTextError):
        route.validate_contract(bad)
    bad = copy.deepcopy(doc)
    bad["embedded_source"]["record"]["observation"]["cues"][0]["normalized_text"] = "fake"
    bad["embedded_source"]["sha256"] = route.digest(bad["embedded_source"]["record"])
    with pytest.raises(EmbeddedTextError, match="packet_projection"):
        route.validate_contract(bad)


def test_output_identity_no_route_switch(tmp_path):
    receipt, _ = acquire(make_media(tmp_path), "subtitle")
    output = tmp_path / "out"
    route.reserve_output(output, receipt)
    route.reserve_output(output, receipt)
    with pytest.raises(EmbeddedTextError):
        route.reserve_output(output, None)
    changed = copy.deepcopy(receipt)
    changed["sha256"] = "0"*64
    with pytest.raises(EmbeddedTextError):
        route.reserve_output(output, changed)
    another = tmp_path / "audio"
    another.mkdir()
    (another / "translation.checkpoint.json").write_text("{}")
    with pytest.raises(EmbeddedTextError, match="new_output"):
        route.reserve_output(another, receipt)


def test_reject_roles_and_partial_editorial_projection(tmp_path):
    with pytest.raises(EmbeddedTextError, match="track_role"):
        acquire(make_media(tmp_path, flags="forced"), "subtitle")
    other = tmp_path / "other"
    other.mkdir()
    path = make_media(other, cues="1\n00:00:00,500 --> 00:00:01,000\n[noise]\n")
    with pytest.raises(EmbeddedTextError, match="unadmitted_cues"):
        acquire(path, "subtitle")


def test_settings_fail_closed():
    for route_name, stream, kwargs in [
        ("audio", 1, {}), ("subtitle", None, {}), ("subtitle", 1, {"retained": True}),
        ("subtitle", 1, {"quality": "on"}), ("supplement", 1, {"review": "balanced"}),
        ("subtitle", 1, {"review": "balanced"}),
        ("subtitle", 1, {"advanced": True}), ("subtitle", 1, {"rerender": True}),
    ]:
        with pytest.raises(EmbeddedTextError):
            route.validate_settings(route_name, stream, "zh", media=Path("media.mkv"), **kwargs)


@pytest.mark.parametrize("overlap", [False, True])
def test_actual_editorial_pipeline_without_asr_and_offline_render(tmp_path, monkeypatch, overlap):
    from types import SimpleNamespace
    import json
    from nvidia_transcribe import subtitle_pipeline as pipeline
    from nvidia_transcribe.translation_review import TranslationReviewConfig
    from specialist_fakes import install_mt, resources

    media = make_media(tmp_path, cues=("1\n00:00:00,500 --> 00:00:01,900\n甲\n\n"
                                      "2\n00:00:01,700 --> 00:00:02,800\n乙\n") if overlap else None)
    receipt, source = acquire(media, "subtitle")
    editorial = route.build_editorial(receipt, source)
    calls = install_mt(monkeypatch, {r["id"]: word for r, word in
        zip(editorial["utterances"], ("First.", "Second."), strict=True)})
    def no_asr(*args, **kwargs):
        pytest.fail("editorial route acquired ASR")
    monkeypatch.setattr(pipeline, "process_moss_media", no_asr)
    out = tmp_path / "out"
    cfg = pipeline.SubtitlePipelineConfig(source_language="zh", source_route="subtitle",
        subtitle_stream_index=1, translation_review=TranslationReviewConfig(profile="off"))
    result = pipeline.generate_subtitles(media, output_dir=out, config=cfg,
        lifecycle=SimpleNamespace(selected_stages=[]), lifecycle_resources=resources())
    assert calls
    assert result["embedded_source_route"]["asr_acquisition"] == "skipped_editorial_route"
    assert not (out / "asr").exists()
    selected = out / "translated.contract.json"
    retained = selected.read_bytes()
    contract = json.loads(retained)
    route.validate_contract(contract)
    assert all(r["speaker_id"] is None for r in contract["utterances"])
    for fmt in ("srt", "ass"):
        emitted = next(out.glob("*." + fmt)).read_text()
        assert "First." in emitted and "Second." in emitted
    bad = copy.deepcopy(contract)
    bad["utterances"][0]["translated_text"] = "Invented English."
    with pytest.raises(EmbeddedTextError, match="selected_translation_changed"):
        route.validate_contract(bad)
    assert "Editorial subtitle source" in (out / "raw_source_transcript.txt").read_text()
    n = len(calls)
    pipeline.generate_subtitles(output_dir=out, config=pipeline.SubtitlePipelineConfig(re_render_only=True))
    assert selected.read_bytes() == retained and len(calls) == n


def test_editorial_cli_only_selects_specialist_task_resources(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from nvidia_transcribe import cli
    from specialist_fakes import resources

    bindings = resources()
    selected = []
    calls = []

    def resolve(role, **kwargs):
        selected.append(role)
        assert role in ("primary_translation", "fallback_translation")
        return bindings[role]

    def generate(*args, **kwargs):
        calls.append(kwargs)
        return {}

    monkeypatch.setattr(cli, "load_model_resources", lambda *a, **k:
                        SimpleNamespace(resolve=resolve, roles={}))
    monkeypatch.setattr(cli, "ModelLifecycle", lambda: SimpleNamespace())
    monkeypatch.setattr(cli, "generate_subtitles", generate)
    media = make_media(tmp_path)
    args = ["generate-subtitles", str(media), "--output-dir", str(tmp_path / "out"),
            "--source-language", "zh", "--source-route", "subtitle",
            "--subtitle-stream", "1"]
    assert cli.main(args) == 0
    assert selected == ["primary_translation", "fallback_translation"]
    assert len(calls) == 1
    assert calls[0]["config"].source_route == "subtitle"
    assert calls[0]["config"].translation_review.profile == "off"
    assert set(calls[0]["lifecycle_resources"]) == set(selected)
    assert cli.main(args + ["--translation-review", "balanced"]) == 2
    assert len(calls) == 1


def test_editorial_mt_failure_is_not_success_or_audio_fallback(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from nvidia_transcribe import specialist_translation as st, subtitle_pipeline as pipeline
    from specialist_fakes import resources

    media = make_media(tmp_path)
    invoked = []
    def failed(resource, items, lifecycle):
        invoked.append(resource.adapter)
        raise RuntimeError("synthetic transport failure")

    def no_asr(*args, **kwargs):
        pytest.fail("editorial failure must not acquire ASR")

    monkeypatch.setattr(st, "run_mt", failed)
    monkeypatch.setattr(pipeline, "process_moss_media", no_asr)
    out = tmp_path / "out"
    cfg = pipeline.SubtitlePipelineConfig(source_language="zh", source_route="subtitle",
                                          subtitle_stream_index=1)
    with pytest.raises(RuntimeError, match="synthetic transport failure"):
        pipeline.generate_subtitles(media, output_dir=out, config=cfg,
            lifecycle=SimpleNamespace(selected_stages=[]), lifecycle_resources=resources())
    assert invoked == ["hy_mt3_worker"]
    assert not list(out.glob("*.srt")) and not list(out.glob("*.ass"))
    assert not (out / "asr").exists()

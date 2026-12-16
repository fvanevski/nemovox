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


@pytest.mark.parametrize("kind", ["subtitle", "supplement"])
def test_output_identity_no_route_switch(tmp_path, kind):
    receipt, _ = acquire(make_media(tmp_path), kind)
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


def test_many_to_many_complete_owner_only(tmp_path):
    receipt, _ = acquire(make_media(tmp_path), "supplement")
    rows = [{"id": "a", "source_start": .5, "source_end": .75},
            {"id": "b", "source_start": .75, "source_end": 1.},
            {"id": "c", "source_start": 1., "source_end": 2.}]
    records = route.groups(receipt, rows, [[0, 1], [2]])
    assert [r["owner_ids"] for r in records] == [["a", "b"], ["c"]]
    assert route.for_owners(records, ["a", "c"]) == records[1:]
    assert route.groups(receipt, rows, [[0], [1], [2]]) == records[1:]
    assert route.groups(receipt, [{**rows[0], "source_start": None}, *rows[1:]], [[0, 1], [2]]) == []
    assert route.groups(receipt, [{**rows[0], "source_end": .8}, *rows[1:]], [[0, 1], [2]]) == records[1:]


def test_settings_fail_closed():
    for route_name, stream, kwargs in [
        ("audio", 1, {}), ("subtitle", None, {}), ("subtitle", 1, {"retained": True}),
        ("subtitle", 1, {"quality": "on"}), ("supplement", 1, {"review": "off"}),
        ("subtitle", 1, {"advanced": True}), ("subtitle", 1, {"rerender": True}),
    ]:
        with pytest.raises(EmbeddedTextError):
            route.validate_settings(route_name, stream, "zh", media=Path("media.mkv"), **kwargs)


def test_actual_editorial_pipeline_without_asr_and_offline_render(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import json
    from nvidia_transcribe import subtitle_pipeline as pipeline
    from nvidia_transcribe.translation_review import TranslationReviewConfig
    from specialist_fakes import install_mt, resources

    media = make_media(tmp_path)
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
    assert "First." in next(out.glob("*.srt")).read_text()
    assert "Second." in next(out.glob("*.ass")).read_text()
    assert "Editorial subtitle source" in (out / "raw_source_transcript.txt").read_text()
    n = len(calls)
    pipeline.generate_subtitles(output_dir=out, config=pipeline.SubtitlePipelineConfig(re_render_only=True))
    assert selected.read_bytes() == retained and len(calls) == n


def test_supplement_canonical_review_and_replay(tmp_path):
    import json
    from test_recording_review import Model, row, run, config
    from nvidia_transcribe.review_projection import replay_comparisons

    receipt, source = acquire(make_media(tmp_path), "supplement")
    rows = [row(0, "甲", "Old.", start=.5, end=1.), row(1, "乙", "Other.", start=1., end=2.)]
    model = Model(lambda t, p: {"corrected_text": "New."})
    path = tmp_path / "review.json"
    selected, report = run(rows, model, cfg=config(batch_size=1),
        checkpoint_path=path, embedded_source_receipt=receipt)
    assert report["status"] == "completed", report.get("errors")
    assert report["embedded_source_review"]["eligible_groups"] == 2
    assert len(model.calls) == 4
    for payload in model.calls:
        evidence = payload["advisory_embedded_text"]
        assert len(evidence) == 1
        assert evidence[0]["owner_ids"] in [[rows[0]["id"]], [rows[1]["id"]]]
    assert [r["source_text"] for r in selected] == [r["source_text"] for r in rows]
    contract = {"source": source, "source_language": "zh", "native_dialogue": {},
        "utterances": selected, "translation_review": report, "embedded_source": receipt}
    checkpoint = json.loads(path.read_text())
    replay_comparisons(contract, checkpoint)
    again = Model(lambda t, p: pytest.fail("unexpected new request"))
    _, resumed = run(rows, again, cfg=config(batch_size=1), checkpoint_path=path,
        embedded_source_receipt=receipt)
    assert resumed["cache_hits"] == 2 and not again.calls
    changed = copy.deepcopy(contract)
    changed["translation_review"]["embedded_source_review"]["eligible_groups"] = 0
    with pytest.raises(ValueError, match="embedded_review"):
        replay_comparisons(changed, checkpoint)

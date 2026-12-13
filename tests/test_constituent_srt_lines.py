"""Qualified SRT constituent preference and actual offline consumer."""
from dataclasses import replace
import json
import pytest

from nvidia_transcribe.subtitles import (
    SubtitleConfig, SubtitleCue, format_srt, format_ass,
    constituent_srt_wrap, wrap_subtitle_lines,
)


def test_constituent_wrap_preserves_physical_events():
    text="We need to speak to Dr. Carter before leaving."
    cfg=SubtitleConfig(max_chars=27,constituent_srt_lines=False)
    ordinary=wrap_subtitle_lines(text,27,2)
    assert ordinary[0].endswith("Dr.")
    better=constituent_srt_wrap(text,cfg)
    assert better!=ordinary and "Dr. Carter" in " ".join(better).strip()
    assert any("Dr. Carter" in x for x in better)
    assert " ".join(better)==text and len(better)==len(ordinary)==2
    assert all(len(x)<=27 for x in better)
    cue=SubtitleCue("a",1.,3.,text,"S")
    on=replace(cfg,constituent_srt_lines=True)
    assert format_srt([cue],config=on).splitlines()[:2]==format_srt([cue],config=cfg).splitlines()[:2]
    assert format_ass([cue],config=on)==format_ass([cue],config=cfg)
    assert constituent_srt_wrap(text,replace(cfg,max_chars=23))==wrap_subtitle_lines(text,23,2)


def test_studio_offline_constituent_pair_with_dwell(tmp_path, monkeypatch):
    from nvidia_transcribe import cli
    from nvidia_transcribe.delivery_validation import render_inventory
    from nvidia_transcribe.studio_api import (
        JobRequest, JobRunner, OfflineRenderOptions, Options, Source, StudioConfig,
    )

    assert Options().constituent_srt_lines is None
    assert "--constituent-srt-lines" not in Options().render_args()
    assert "--no-constituent-srt-lines" in Options(constituent_srt_lines=False).render_args()
    assert "--constituent-srt-lines" in OfflineRenderOptions(constituent_srt_lines=True).render_args()

    def forbidden(*args, **kwargs):
        pytest.fail("Offline renderer accessed model resolution")
    monkeypatch.setattr(cli, "load_model_resources", forbidden)
    monkeypatch.setattr(cli, "ModelLifecycle", forbidden)
    sentence = "We need to speak to Dr. Carter before leaving."
    contract = {
        "source_language": "en", "target_language": "en",
        "source": {"duration_s": 6.0},
        "utterances": [{
            "id": "event-00000", "source_text": sentence, "speaker_id": "S1",
            "source_start": 0.0, "source_end": 6.0,
            "translated_text": sentence, "machine_translated_text": sentence,
            "timestamp_provenance": {"backend": "moss_events", "native_event_index": 0,
                                     "timing_status": "observed_segment"},
        }],
    }
    raw = json.dumps(contract).encode()
    runner = JobRunner(StudioConfig(job_root=tmp_path/"jobs", upload_root=tmp_path/"uploads",
                                    media_roots=(tmp_path,)))
    results = {}
    try:
        monkeypatch.setattr(runner.executor, "submit", lambda *a, **kw: None)
        for enabled in (False, None, True):
            opts = Options(translation_review="off", ass_layout="standard", max_chars=27,
                           schedule_aware_dwell=True, constituent_srt_lines=enabled)
            spec = JobRequest(source=Source(kind="contract", value="synthetic"), options=opts)
            child = runner.submit(spec, None, snapshot=(raw, None, "a"*32, None))

            def command(job_id, args, stage, progress):
                assert "--schedule-aware-dwell" in args and "--re-render" in args
                assert ("--constituent-srt-lines" in args) == (enabled is True)
                assert ("--no-constituent-srt-lines" in args) == (enabled is False)
                assert cli.main(args) == 0
            monkeypatch.setattr(runner, "_command", command)
            runner._run(child["id"])
            assert runner.get(child["id"])["state"] == "complete"
            output = runner.config.job_root/child["id"]/"output"
            assert (output/"translated.contract.json").read_bytes() == raw
            meta = json.loads((output/"subtitles.metadata.json").read_text())
            assert meta["render_config"]["schedule_aware_dwell"] is True
            assert meta["render_config"]["constituent_srt_lines"] is enabled
            admission=meta["adaptive_admission"]["constituent_srt_lines"]
            assert admission["applied"] == int(enabled is not False)
            assert admission["mode"] == ("auto" if enabled is None else "request" if enabled else "off")
            files = {f: (output/f"subtitles.en.{f}").read_bytes() for f in ("srt", "ass")}
            inv = render_inventory(contract, meta, files)
            assert all(v["state"] == "physical_events_reconciled" for v in inv["formats"].values())
            results[enabled] = files
        assert results[None] == results[True]
        assert results[False]["ass"] == results[True]["ass"]
        ordinary = results[False]["srt"].decode().splitlines()
        improved = results[True]["srt"].decode().splitlines()
        assert ordinary[:2] == improved[:2]
        assert ordinary[2:4] == ["We need to speak to Dr.", "Carter before leaving."]
        assert improved[2:4] == ["We need to speak to", "Dr. Carter before leaving."]
        assert " ".join(ordinary[2:4]) == " ".join(improved[2:4]) == sentence
    finally:
        runner.executor.shutdown()


def test_auto_srt_language_and_feasibility_bypass():
    cue=SubtitleCue("a",1.,3.,"We need to speak to Dr. Carter before leaving.","S")
    cfg=SubtitleConfig(max_chars=27)
    ordinary=format_srt([cue],config=replace(cfg,constituent_srt_lines=False))
    diagnostic={}
    assert format_srt([cue],config=cfg,target_language="fr",admission=diagnostic)==ordinary
    assert diagnostic["state"]=="unsupported_target_language" and diagnostic["applied"]==0
    impossible=replace(cfg,max_chars=23)
    diagnostic={}
    assert format_srt([cue],config=impossible,admission=diagnostic)==format_srt(
        [cue],config=replace(impossible,constituent_srt_lines=False))
    assert diagnostic["state"]=="no_guarded_gain" and diagnostic["applied"]==0


@pytest.mark.parametrize("language_fields", [
    {"source_language":"fr"},  # missing selected language cannot inherit the filename tag
    {"source_language":"fr","target_language":""},
    {"source_language":"en","target_language":"fr"},
    {"source_language":"fr","target_language":"en","translation":{"backend":"none"}},
])
def test_actual_render_language_not_output_filename(tmp_path,language_fields):
    from nvidia_transcribe.subtitles import render_subtitles
    sentence="We need to speak to Dr. Carter before leaving."
    contract={**language_fields,"source":{"duration_s":6.0},"utterances":[{
        "id":"event-00000","source_text":sentence,"translated_text":sentence,
        "speaker_id":"S1","source_start":0.0,"source_end":6.0,
        "timestamp_provenance":{"backend":"moss_events","native_event_index":0,
                                "timing_status":"observed_segment"},
    }]}
    cfg=SubtitleConfig(ass_layout="standard",max_chars=27)
    for mode in (None,False):
        folder=tmp_path/str(mode)
        report=render_subtitles(contract,output_dir=folder,episode_stem="sample",
                                target_language="en",formats=("srt",),
                                config=replace(cfg,constituent_srt_lines=mode))
        if mode is None:
            assert report["adaptive_admission"]["constituent_srt_lines"]["state"]=="unsupported_target_language"
    assert (tmp_path/"None"/"sample.en.srt").read_bytes()==(tmp_path/"False"/"sample.en.srt").read_bytes()

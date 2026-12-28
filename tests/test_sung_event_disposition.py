"""Event-level dialogue delivery disposition for sustained sung passages (#169 V1)."""
from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from nvidia_transcribe import source_assessment, source_track, subtitle_pipeline as pipeline
from nvidia_transcribe.moss_recording import build_native_recording
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.source_assessment import (
    ACTIVITY_SCHEMA,
    SUNG_LYRIC_POLICY,
    assess_native_dialogue,
)
from nvidia_transcribe.source_recovery_runtime import (
    validate_interpretation,
    withhold_unsupported,
)
from nvidia_transcribe.translation import TranslationConfig
from nvidia_transcribe.translation_review import TranslationReviewConfig


def recording(text: str, duration: float = 120.0):
    generation = {
        "text": text,
        "generated_tokens": 200,
        "max_new_tokens": 4096,
        "prompt_len": 200,
        "max_input_tokens": 131072,
        "device": "cuda:0",
        "dtype": "torch.bfloat16",
    }
    return build_native_recording(
        {"path": "episode.wav"}, "zh", {"model": "local"}, generation, duration, "audio"
    )


def activity(speech, music=(), singing=(), duration: float = 120.0):
    return {
        "schema": ACTIVITY_SCHEMA,
        "audio_sha256": "audio",
        "decoded_duration_s": duration,
        "resource_identity": {"model": "detector"},
        "event_intervals": {
            "speech": [list(x) for x in speech],
            "music": [list(x) for x in music],
            "singing": [list(x) for x in singing],
        },
    }


# event-00000: cold open speech [2, 5]
# event-00001: short chant [20, 23] inside a 10 s singing burst (not a >=30 s song)
# event-00002: pure ED lyric [65, 70] inside sustained sung passage [60, 105]
# event-00003: dialogue spoken over ED song [75, 78] (speech overlaps song)
# event-00004: pure ED lyric [85, 90] inside sustained sung passage [60, 105]
# event-00005: spoken post-credits line [110, 114]
EPISODE_TEXT = (
    "[2][S01]开场白[5]"
    "[20][S02]冲啊[23]"
    "[65][S03]风吹过山谷[70]"
    "[75][S01]快跟我来[78]"
    "[85][S03]梦不会醒来[90]"
    "[110][S01]下集再见[114]"
)


def _episode_activity():
    return activity(
        speech=[[2, 5], [75, 78], [110, 114]],
        music=[[18, 28], [60, 108]],
        singing=[[18, 28], [60, 105]],
    )


def test_sustained_sung_lyrics_withheld_while_dialogue_over_song_and_chants_protected():
    native = recording(EPISODE_TEXT)
    report = assess_native_dialogue(native, _episode_activity())
    by_id = {n["event_id"]: n for n in report["sung_event_nominations"]}

    # Cold open, short 10s chant, and spoken post-credits are not nominated at all.
    assert set(by_id) == {"event-00002", "event-00003", "event-00004"}

    assert by_id["event-00002"]["disposition"] == "withheld"
    assert by_id["event-00002"]["reason"] == "sustained_sung_passage_without_speech"
    assert by_id["event-00002"]["policy"] == SUNG_LYRIC_POLICY
    assert by_id["event-00002"]["speech_share"] == 0.0

    # Dialogue spoken over the song has speech_share > 0 and stays protected.
    assert by_id["event-00003"]["disposition"] == "unresolved"
    assert by_id["event-00003"]["reason"] == "dialogue_over_sung_passage"
    assert by_id["event-00003"]["speech_share"] == 1.0

    assert by_id["event-00004"]["disposition"] == "withheld"

    out, updated_report = withhold_unsupported(native, native, report)
    assert [r["id"] for r in out["utterances"]] == [
        "event-00000",
        "event-00001",
        "event-00003",
        "event-00005",
    ]
    ledger = out["source_interpretation"]
    assert len(ledger["native_utterances"]) == 6
    assert ledger["decisions"] == [
        {
            "kind": "withheld",
            "native_id": "event-00002",
            "interpreted_ids": [],
            "policy": SUNG_LYRIC_POLICY,
            "reason": "sustained_sung_passage_without_speech",
        },
        {
            "kind": "withheld",
            "native_id": "event-00004",
            "interpreted_ids": [],
            "policy": SUNG_LYRIC_POLICY,
            "reason": "sustained_sung_passage_without_speech",
        },
    ]
    assert updated_report["applied_corrections"] == 2
    validate_interpretation(out)


def test_lyric_marking_embedded_track_protects_unmarked_dialogue_cue():
    native = recording(EPISODE_TEXT)
    act = _episode_activity()
    report = assess_native_dialogue(native, act)
    cues = [
        {"id": "cue-0", "start": 65.0, "end": 70.0, "text": "风吹过山谷", "lyric_marked": False},
        {"id": "cue-1", "start": 85.0, "end": 90.0, "text": "♪梦不会醒来♪", "lyric_marked": True},
    ]
    alignment = source_track.align(native["utterances"], cues, "zh")
    alignment.update(recording_sha256=digest(native), track={"stream_index": 2, "codec": "ass"})
    assert alignment["track_marks_lyrics"] is True
    block = source_assessment.nominate_track_differences(
        native, alignment, language="zh", activity=act
    )
    assert "event-00002" in block["dialogue_protected_event_ids"]
    assert "event-00004" not in block["dialogue_protected_event_ids"]

    report = {**report, "source_track": block}
    out, updated_report = withhold_unsupported(native, native, report)
    # event-00002 was protected by the lyric-marking track's unmarked dialogue cue;
    # event-00004 was lyric-marked and remains withheld.
    assert [r["id"] for r in out["utterances"]] == [
        "event-00000",
        "event-00001",
        "event-00002",
        "event-00003",
        "event-00005",
    ]
    nom_by_id = {n["event_id"]: n for n in updated_report["sung_event_nominations"]}
    assert nom_by_id["event-00002"]["disposition"] == "unresolved"
    assert nom_by_id["event-00002"]["reason"] == "protected_by_track_dialogue_cue"
    assert nom_by_id["event-00004"]["disposition"] == "withheld"
    validate_interpretation(out)


def test_burned_in_dialogue_caption_protects_while_unmarked_embedded_track_does_not():
    native = recording(EPISODE_TEXT)
    act = _episode_activity()
    cues = [
        {"id": "cue-0", "start": 65.0, "end": 70.0, "text": "风吹过山谷", "lyric_marked": False},
    ]
    # Burned-in caption track admits only confirmed dialogue_caption cues -> protects event-00002.
    burned_alignment = source_track.align(native["utterances"], cues, "zh")
    burned_alignment.update(
        recording_sha256=digest(native), track={"origin": "burned_in_caption"}
    )
    burned_block = source_assessment.nominate_track_differences(
        native, burned_alignment, language="zh", activity=act
    )
    assert "event-00002" in burned_block["dialogue_protected_event_ids"]

    # Unmarked embedded track (track_marks_lyrics=False) may carry lyrics as plain cues -> does NOT protect.
    plain_alignment = source_track.align(native["utterances"], cues, "zh")
    plain_alignment.update(
        recording_sha256=digest(native), track={"stream_index": 2, "codec": "subrip"}
    )
    plain_block = source_assessment.nominate_track_differences(
        native, plain_alignment, language="zh", activity=act
    )
    assert "dialogue_protected_event_ids" not in plain_block


def test_forged_sung_withheld_decision_rejected_by_validator():
    native = recording(EPISODE_TEXT)
    report = assess_native_dialogue(native, _episode_activity())
    out, _ = withhold_unsupported(native, native, report)
    forged = copy.deepcopy(out)
    forged["source_quality"]["sung_event_nominations"][0]["disposition"] = "unresolved"
    with pytest.raises(ValueError, match="lineage"):
        validate_interpretation(forged)
    # Deleting sung_event_nominations (or substituting geometry_only) also fails closed.
    forged_missing = copy.deepcopy(out)
    forged_missing["source_quality"].pop("sung_event_nominations")
    with pytest.raises(ValueError, match="lineage"):
        validate_interpretation(forged_missing)


def test_uncertain_correspondence_not_protected_and_source_quality_synced_when_all_protected():
    native = recording(EPISODE_TEXT)
    act = _episode_activity()
    report = assess_native_dialogue(native, act)
    # Clock-disagreement event has class='uncertain_correspondence' and empty cue_ids.
    alignment = source_track.align(native["utterances"], [], "zh")
    alignment.update(recording_sha256=digest(native), track={"origin": "burned_in_caption"})
    for ev in alignment["events"]:
        if ev["event_id"] == "event-00002":
            ev["class"] = source_track.UNCERTAIN_CORRESPONDENCE
            ev["cue_ids"] = []
    block = source_assessment.nominate_track_differences(
        native, alignment, language="zh", activity=act
    )
    assert "event-00002" not in (block.get("dialogue_protected_event_ids") or [])

    # When dialogue_protected_event_ids protects ALL sung events, contract['source_quality'] stays synced.
    report_all = {
        **report,
        "source_track": {**block, "dialogue_protected_event_ids": ["event-00002", "event-00004"]},
    }
    attached = {**native, "source_quality": report_all}
    out, updated_report = withhold_unsupported(native, attached, report_all)
    assert out["source_quality"] == updated_report
    assert all(n["disposition"] == "unresolved" for n in out["source_quality"]["sung_event_nominations"])


def test_pipeline_withholds_sung_lyrics_and_preserves_offline_rerender(tmp_path, monkeypatch):
    media = tmp_path / "episode.wav"
    media.write_bytes(b"media")
    native = recording(EPISODE_TEXT)
    monkeypatch.setattr(
        pipeline,
        "recognize_recording",
        lambda path, **kw: {"contract": native, "contract_path": str(tmp_path / "r.json")},
    )
    act = _episode_activity()
    monkeypatch.setattr(
        pipeline,
        "assess_recording_activity",
        lambda c, **kw: (assess_native_dialogue(c, act), "computed"),
    )
    out_dir = tmp_path / "out"
    cfg = pipeline.SubtitlePipelineConfig(
        source_language="zh",
        translation=TranslationConfig(backend="none"),
        translation_review=TranslationReviewConfig(profile="off"),
        episode_stem="clip",
        source_quality="on",
        recognition_hints="off",
        formats=("srt", "ass"),
    )
    meta = pipeline.generate_subtitles(
        media,
        output_dir=out_dir,
        config=cfg,
        lifecycle=object(),
        lifecycle_resources={"asr": SimpleNamespace(adapter="moss_events"), "speech_activity": object()},
    )
    translated = json.loads(Path(meta["files"]["translated_contract"]).read_text(encoding="utf-8"))
    assert [r["id"] for r in translated["utterances"]] == [
        "event-00000",
        "event-00001",
        "event-00003",
        "event-00005",
    ]
    assert [d["policy"] for d in translated["source_interpretation"]["decisions"]] == [
        SUNG_LYRIC_POLICY,
        SUNG_LYRIC_POLICY,
    ]
    assert len(translated["source_interpretation"]["native_utterances"]) == 6

    srt_text = Path(meta["files"]["srt"]).read_text(encoding="utf-8")
    ass_text = Path(meta["files"]["ass"]).read_text(encoding="utf-8")
    for delivered in (srt_text, ass_text):
        assert "开场白" in delivered
        assert "冲啊" in delivered
        assert "快跟我来" in delivered
        assert "下集再见" in delivered
        assert "风吹过山谷" not in delivered
        assert "梦不会醒来" not in delivered

    # Raw source transcript preserves the native ASR observations including lyrics.
    raw_text = Path(meta["files"]["raw_source_transcript"]).read_text(encoding="utf-8")
    assert "风吹过山谷" in raw_text and "梦不会醒来" in raw_text

    # Offline rerender preserves withheld disposition without re-running inference.
    rerender_meta = pipeline.generate_subtitles(
        output_dir=out_dir,
        config=replace(cfg, re_render_only=True),
    )
    rerender_srt = Path(rerender_meta["files"]["srt"]).read_text(encoding="utf-8")
    assert "快跟我来" in rerender_srt
    assert "风吹过山谷" not in rerender_srt
    assert "梦不会醒来" not in rerender_srt

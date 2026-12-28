"""End-to-end export verification for issue #169 (V1–V4).

Verifies:
- ASS geometry, per-line-count stability, sign layering, and true overlap separation
- SRT dialogue/lineage and raw/source transcript preservation
- Deterministic resume and offline --re-render-only parity
- No-caption video and audio-only cases
"""
from __future__ import annotations

import ctypes.util
import json
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from nvidia_transcribe import (
    burned_caption_reader,
    execution_provenance,
    presentation,
    sign_translation,
    subtitle_pipeline as pipeline,
)
from nvidia_transcribe.media import _bounded_file_fingerprint, compute_file_sha256
from nvidia_transcribe.moss_recording import build_native_recording
from nvidia_transcribe.source_assessment import (
    ACTIVITY_SCHEMA,
    SUNG_LYRIC_POLICY,
    assess_native_dialogue,
)
from nvidia_transcribe.translation import TranslationConfig
from nvidia_transcribe.translation_review import TranslationReviewConfig


# event-00000: ordinary line [10, 13]
# event-00001 + event-00002: true overlapping dialogue [20, 24] and [21, 25]
# event-00003: ordinary line [35, 38] (same 1-line count as event-00000)
# event-00004: pure ED lyric [65, 70] inside sustained sung passage [60, 105]
# event-00005: dialogue over ED song [75, 78] (speech overlaps song -> protected)
# event-00006: pure ED lyric [88, 93] inside sustained sung passage [60, 105]
TRANSCRIPT = (
    "[10][S01]出发吧[13]"
    "[20][S01]小心前面[24]"
    "[21][S02]我看见了[25]"
    "[35][S01]没事的[38]"
    "[65][S03]月光洒满山谷[70]"
    "[75][S01]快追上去[78]"
    "[88][S03]星辰照亮归途[93]"
)


def _recording(media: Path, duration: float = 120.0):
    generation = {
        "text": TRANSCRIPT,
        "generated_tokens": 250,
        "max_new_tokens": 4096,
        "prompt_len": 200,
        "max_input_tokens": 131072,
        "device": "cuda:0",
        "dtype": "torch.bfloat16",
    }
    rec = build_native_recording(
        {
            "path": str(media),
            "fingerprint_sha256": _bounded_file_fingerprint(media),
            "content_sha256": compute_file_sha256(media),
            "duration_s": duration,
        },
        "zh",
        {"model": "local"},
        generation,
        duration,
        "audio",
    )
    return rec


def _activity(duration: float = 120.0):
    return {
        "schema": ACTIVITY_SCHEMA,
        "audio_sha256": "audio",
        "decoded_duration_s": duration,
        "resource_identity": {"model": "detector"},
        "event_intervals": {
            "speech": [[10, 13], [20, 25], [35, 38], [75, 78]],
            "music": [[60, 108]],
            "singing": [[60, 105]],
        },
    }


def _presentation_doc(source: dict, *, video: bool = True, noisy_heuristic: bool = True) -> dict:
    if not video:
        return {
            "schema": presentation.SCHEMA,
            "media_fingerprint_sha256": source["fingerprint_sha256"],
            "media_content_sha256": source["content_sha256"],
            "duration_s": source["duration_s"],
            "frame_size": None,
            "active_picture": None,
            "samples": [],
            "targeted_samples": [],
            "caption_observations": [],
            "known_scene_boundaries_s": [],
            "sample_time_basis": "requested_seek_not_exact_pts",
            "method": "bounded-grayscale-edge-and-text-like-strokes/v2",
            "status": "no_video",
            "caption_status": "unknown",
        }
    samples = []
    if noisy_heuristic:
        # Uncorroborated uniform-sample highlights at y=0.84..0.89 that previously caused false jumps.
        samples = [
            {"time_s": 10.0, "caption_candidates": [[0.10, 0.84, 0.55, 0.89]]},
            {"time_s": 55.0, "caption_candidates": [[0.10, 0.84, 0.55, 0.89]]},
            {"time_s": 100.0, "caption_candidates": [[0.10, 0.84, 0.55, 0.89]]},
        ]
    return {
        "schema": presentation.SCHEMA,
        "media_fingerprint_sha256": source["fingerprint_sha256"],
        "media_content_sha256": source["content_sha256"],
        "duration_s": source["duration_s"],
        "frame_size": [1920, 1080],
        "active_picture": [0.0, 0.0, 1.0, 1.0],
        "samples": samples,
        "targeted_samples": [],
        "caption_observations": [],
        "known_scene_boundaries_s": [],
        "sample_time_basis": "requested_seek_not_exact_pts",
        "method": "bounded-grayscale-edge-and-text-like-strokes/v2",
        "status": "sampled",
        "caption_status": "candidate_regions_observed" if samples else "unknown",
    }


def _parse_ass_dialogues(ass_text: str) -> list[dict]:
    rows = []
    for line in ass_text.splitlines():
        if not line.startswith("Dialogue:"):
            continue
        parts = line.split(",", 9)
        text = parts[9]
        m = re.search(r"\\pos\((\d+),(\d+)\)", text)
        rows.append(
            {
                "layer": int(parts[0].split(":", 1)[1].strip()),
                "start": parts[1],
                "end": parts[2],
                "style": parts[3],
                "pos": (int(m.group(1)), int(m.group(2))) if m else None,
                "text": text,
            }
        )
    return rows


@pytest.mark.skipif(not ctypes.util.find_library("ass"), reason="libass unavailable")
def test_v4_exported_ass_srt_signs_lineage_and_deterministic_rerender(tmp_path, monkeypatch):
    media = tmp_path / "episode.mkv"
    media.write_bytes(b"fake-video-stream-bytes" * 64)
    native = _recording(media)
    source = native["source"]
    act = _activity()

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    # Write source-bound burned-caption detection & reader receipts (with both dialogue_caption and other).
    (out_dir / burned_caption_reader.DETECTION_NAME).write_text(
        json.dumps(
            {
                "schema": "nemovox-burned-caption-detection/v1",
                "media_sha256": source["content_sha256"],
                "decision": "present",
                "selected_band": {"box": [0.30, 0.90, 0.70, 0.95], "sample_count": 10},
                "bilingual_stack_detected": False,
                "active_picture": [0.0, 0.0, 1.0, 1.0],
            }
        ),
        encoding="utf-8",
    )
    (out_dir / burned_caption_reader.READER_NAME).write_text(
        json.dumps(
            {
                "schema": "nemovox-burned-caption-reader/v1",
                "media_sha256": source["content_sha256"],
                "status": "completed",
                "band_box": [0.30, 0.90, 0.70, 0.95],
                "captions": [
                    {
                        "id": "c1",
                        "segment_kind": "dialogue_caption",
                        "start_s": 10.0,
                        "end_s": 13.0,
                        "frames": [{"box": [0.32, 0.905, 0.68, 0.95], "time_s": 11.5}],
                    },
                    {
                        "id": "c2",
                        "segment_kind": "other",
                        "start_s": 65.0,
                        "end_s": 70.0,
                        "frames": [{"box": [0.20, 0.20, 0.80, 0.40], "time_s": 67.0}],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    # Pre-seed an admitted translated sign overlapping ordinary dialogue at t=10..13.
    translated_signs_doc = {
        "schema": sign_translation.SCHEMA,
        "counts": {"reviewed": 0, "machine_translation": 1, "unavailable": 0},
        "review": {"requests": 0},
        "signs": [
            {
                "cue_id": "pcard-0001",
                "start": 10.0,
                "end": 13.0,
                "class": "time_jump",
                "origin": "picture_card",
                "text": "三年后",
                "english": "Three Years Later",
                "purpose": "content",
                "status": "translated",
                "deliver": True,
                "term_agreement": [],
                "position": {"alignment": 8},
            }
        ],
    }

    asr_calls = []
    monkeypatch.setattr(
        pipeline,
        "recognize_recording",
        lambda path, **kw: (
            asr_calls.append(1),
            {"contract": native, "contract_path": str(tmp_path / "r.json")},
        )[1],
    )
    monkeypatch.setattr(
        pipeline,
        "assess_recording_activity",
        lambda c, **kw: (assess_native_dialogue(c, act), "computed"),
    )
    monkeypatch.setattr(
        presentation,
        "observe_media",
        lambda path, src, **kw: _presentation_doc(src, video=True, noisy_heuristic=True),
    )

    cfg = pipeline.SubtitlePipelineConfig(
        source_language="zh",
        translation=TranslationConfig(backend="none"),
        translation_review=TranslationReviewConfig(profile="off"),
        episode_stem="ep01",
        source_quality="on",
        recognition_hints="off",
        formats=("srt", "ass"),
    )
    meta = pipeline.generate_subtitles(
        media,
        output_dir=out_dir,
        config=cfg,
        lifecycle=object(),
        lifecycle_resources={
            "asr": SimpleNamespace(adapter="moss_events"),
            "speech_activity": object(),
        },
    )

    # 1. Sung lyrics withheld before delivery; dialogue-over-song retained; raw source preserved.
    translated = json.loads(Path(meta["files"]["translated_contract"]).read_text(encoding="utf-8"))
    assert [u["id"] for u in translated["utterances"]] == [
        "event-00000",
        "event-00001",
        "event-00002",
        "event-00003",
        "event-00005",
    ]
    assert [d["policy"] for d in translated["source_interpretation"]["decisions"]] == [
        SUNG_LYRIC_POLICY,
        SUNG_LYRIC_POLICY,
    ]
    assert len(translated["source_interpretation"]["native_utterances"]) == 7

    srt_text = Path(meta["files"]["srt"]).read_text(encoding="utf-8")
    ass_text = Path(meta["files"]["ass"]).read_text(encoding="utf-8")
    raw_text = Path(meta["files"]["raw_source_transcript"]).read_text(encoding="utf-8")
    for delivered in (srt_text, ass_text):
        assert "出发吧" in delivered
        assert "快追上去" in delivered  # dialogue over song protected
        assert "月光洒满山谷" not in delivered  # pure ED lyric suppressed
        assert "星辰照亮归途" not in delivered
    assert "月光洒满山谷" in raw_text and "星辰照亮归途" in raw_text

    # 2. Confirmed caption occupancy projected & stable baseline preserved (0 spurious reservation moves).
    obs_path = Path(meta["files"]["presentation_observations"])
    obs_saved = json.loads(obs_path.read_text(encoding="utf-8"))
    assert obs_saved["caption_status"] == "confirmed_burned_captions"
    assert obs_saved["caption_band_prior"]["region"] == [0.3, 0.9, 0.7, 0.95]
    assert len(obs_saved["caption_observations"]) == 1  # 'other' excluded
    assert execution_provenance.resolve(out_dir, obs_path, "presentation")["state"] == "verified"

    ass_rows = _parse_ass_dialogues(ass_text)
    assert len(ass_rows) == 5
    # Ordinary 1-line cues (event-00000, event-00003, event-00005) share one exact home Y.
    ordinary_ys = {r["pos"][1] for r in ass_rows if any(t in r["text"] for t in ("出发吧", "没事的", "快追上去"))}
    assert len(ordinary_ys) == 1
    # True overlapping cues sit at distinct Ys (raised lane above base cue, zero collision).
    ov_a = next(r for r in ass_rows if "小心前面" in r["text"])
    ov_b = next(r for r in ass_rows if "我看见了" in r["text"])
    assert ov_a["pos"][1] != ov_b["pos"][1]

    # 3. Deterministic offline rerender with signs layered cleanly alongside dialogue.
    (out_dir / sign_translation.NAME).write_text(json.dumps(translated_signs_doc), encoding="utf-8")
    rr1 = pipeline.generate_subtitles(
        output_dir=out_dir,
        config=replace(cfg, re_render_only=True, signs="ass"),
    )
    rr2 = pipeline.generate_subtitles(
        output_dir=out_dir,
        config=replace(cfg, re_render_only=True, signs="ass"),
    )
    assert len(asr_calls) == 1  # offline rerender never re-runs ASR
    srt_rr1 = Path(rr1["files"]["srt"]).read_bytes()
    srt_rr2 = Path(rr2["files"]["srt"]).read_bytes()
    ass_rr1 = Path(rr1["files"]["ass"]).read_bytes()
    ass_rr2 = Path(rr2["files"]["ass"]).read_bytes()
    assert srt_rr1 == srt_rr2
    assert ass_rr1 == ass_rr2

    # Sign is rendered in ASS on a distinct style/position away from dialogue, never in SRT dialogue.
    ass_with_signs = _parse_ass_dialogues(ass_rr1.decode("utf-8"))
    sign_rows = [r for r in ass_with_signs if "Three Years Later" in r["text"]]
    assert len(sign_rows) == 1
    assert sign_rows[0]["style"] != "Default"
    assert "Three Years Later" not in srt_rr1.decode("utf-8")


@pytest.mark.skipif(not ctypes.util.find_library("ass"), reason="libass unavailable")
@pytest.mark.parametrize("mode", ["no_caption_video", "audio_only"])
def test_v4_no_caption_and_audio_only_export_and_rerender(tmp_path, monkeypatch, mode):
    media = tmp_path / ("clip.mkv" if mode == "no_caption_video" else "clip.wav")
    media.write_bytes(b"media-bytes" * 32)
    native = _recording(media)
    act = _activity()
    out_dir = tmp_path / mode
    out_dir.mkdir()

    if mode == "no_caption_video":
        (out_dir / burned_caption_reader.DETECTION_NAME).write_text(
            json.dumps(
                {
                    "schema": "nemovox-burned-caption-detection/v1",
                    "media_sha256": native["source"]["content_sha256"],
                    "decision": "absent",
                    "selected_band": None,
                    "bilingual_stack_detected": False,
                    "active_picture": [0.0, 0.0, 1.0, 1.0],
                }
            ),
            encoding="utf-8",
        )

    monkeypatch.setattr(
        pipeline,
        "recognize_recording",
        lambda path, **kw: {"contract": native, "contract_path": str(tmp_path / "r.json")},
    )
    monkeypatch.setattr(
        pipeline,
        "assess_recording_activity",
        lambda c, **kw: (assess_native_dialogue(c, act), "computed"),
    )
    monkeypatch.setattr(
        presentation,
        "observe_media",
        lambda path, src, **kw: _presentation_doc(
            src, video=(mode == "no_caption_video"), noisy_heuristic=False
        ),
    )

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
        lifecycle_resources={
            "asr": SimpleNamespace(adapter="moss_events"),
            "speech_activity": object(),
        },
    )
    obs = json.loads(Path(meta["files"]["presentation_observations"]).read_text(encoding="utf-8"))
    assert "caption_band_prior" not in obs
    assert obs["status"] == ("sampled" if mode == "no_caption_video" else "no_video")

    srt_first = Path(meta["files"]["srt"]).read_bytes()
    ass_first = Path(meta["files"]["ass"]).read_bytes()
    assert "月光洒满山谷" not in srt_first.decode("utf-8")
    assert "快追上去" in srt_first.decode("utf-8")

    # Deterministic offline rerender matches byte-for-byte.
    rr = pipeline.generate_subtitles(
        output_dir=out_dir,
        config=replace(cfg, re_render_only=True),
    )
    assert Path(rr["files"]["srt"]).read_bytes() == srt_first
    assert Path(rr["files"]["ass"]).read_bytes() == ass_first


def test_generate_subtitles_does_not_shadow_presentation_module():
    """Regression test: local variables in generate_subtitles must not shadow the presentation module."""
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(pipeline.generate_subtitles))
    assigned = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }
    assert "presentation" not in assigned

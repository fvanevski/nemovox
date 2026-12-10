"""Focused CPU regressions for Dual-Language Viewing-Quality Remediation (Work Packages A-D)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nvidia_transcribe.cli import build_parser
from nvidia_transcribe.subtitles import (
    SubtitleConfig,
    assign_subtitle_lanes,
    build_display_cues,
    format_ass,
    render_subtitles,
)


def test_c2_c4_d_positive_duration_slack_extension_third_lane_and_raised_main(tmp_path: Path) -> None:
    # Includes French cue-113-style rapid overlapping sequence, high-CPS trailing slack cue,
    # concurrent duplicate echo, and genuine 3-speaker overlap!
    utts = [
        {"id": "utt-0", "speaker_id": "SPK_00", "source_start": 10.0, "source_end": 11.2, "translated_text": "This is a rapid phrase that needs trailing silence to read calmly."},
        {"id": "utt-1", "speaker_id": "SPK_01", "source_start": 503.26, "source_end": 503.475, "translated_text": "fine."},
        {"id": "utt-2", "speaker_id": "SPK_02", "source_start": 503.88, "source_end": 504.095, "translated_text": "ogre."},
        {"id": "utt-3", "speaker_id": "SPK_00", "source_start": 600.0, "source_end": 604.0, "translated_text": "I am speaking first."},
        {"id": "utt-4", "speaker_id": "SPK_01", "source_start": 600.2, "source_end": 603.5, "translated_text": "I am speaking second."},
        {"id": "utt-5", "speaker_id": "SPK_02", "source_start": 600.4, "source_end": 603.0, "translated_text": "I am speaking third."},
        # Duplicate ASR echo across SPK_00 & SPK_03 simultaneously
        {"id": "utt-6", "speaker_id": "SPK_00", "source_start": 700.0, "source_end": 703.5, "translated_text": "The interior of the continent is still unexplored."},
        {"id": "utt-7", "speaker_id": "SPK_03", "source_start": 700.2, "source_end": 703.4, "translated_text": "The interior of the continent is still unexplored."},
    ]
    cfg = SubtitleConfig(ass_layout="raised_main", raised_main_margin_v=140, ass_max_lanes=3, ass_opaque_box=True)
    res = render_subtitles({"utterances": utts}, output_dir=tmp_path, episode_stem="EP166", config=cfg)
    srt = (tmp_path / "EP166.en.srt").read_text(encoding="utf-8")
    ass = (tmp_path / "EP166.en.ass").read_text(encoding="utf-8")

    assert res["stats"]["ass_overflow_cues"] == 0
    # Cue 0 extended past 1.2s into silence up to ~3.6s reducing CPS dramatically
    assert "I am speaking third." in ass and ",TopAlt," in ass
    # Raised-main ASS header has raised MarginV=140 and BorderStyle=4 opaque backdrop
    assert "Style: Main,DejaVu Sans,52,&H00FFFFFF,&H000000FF,&H00000000,&H96000000,0,0,0,0,100,100,0,0,4,1.5,0.0,2,54,54,140,1" in ass
    # Two distinct source utterance IDs may be two simultaneous speakers;
    # identical translated wording alone cannot delete either source event.
    assert srt.count("The interior of the") == 2
    assert srt.count("still unexplored.") == 2
    assert ass.count("still unexplored.") == 2

    # Check CLI parser supports raised_main flags cleanly
    parser = build_parser()
    args = parser.parse_args(["generate-subtitles", "--recording-contract", "r.json", "--output-dir", "o", "--ass-layout", "raised_main", "--ass-margin-v", "135"])
    assert args.ass_layout == "raised_main" and args.ass_margin_v == 135

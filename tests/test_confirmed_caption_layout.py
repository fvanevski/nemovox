"""Confirmed burned-caption occupancy bound to ASS layout (#169 V2)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from nvidia_transcribe import presentation as p
from nvidia_transcribe.media import compute_file_sha256
from nvidia_transcribe.subtitles import SubtitleConfig
from tests.test_adaptive_presentation import cue, fixed_measurement, observations


def _source(duration: float = 1200.0, content_sha: str = "a" * 64) -> dict:
    return {
        "fingerprint_sha256": "f" * 64,
        "content_sha256": content_sha,
        "duration_s": duration,
    }


def _base_doc(active_picture=(0.0, 0.0, 1.0, 1.0), frame_size=(1920, 1080), duration: float = 1200.0) -> dict:
    return {
        **observations(list(active_picture)),
        "media_fingerprint_sha256": "f" * 64,
        "media_content_sha256": "a" * 64,
        "duration_s": duration,
        "frame_size": list(frame_size),
        "samples": [],
        "targeted_samples": [],
        "caption_observations": [],
        "known_scene_boundaries_s": [],
    }


def _write_receipts(
    tmp_path: Path,
    *,
    media_sha: str = "a" * 64,
    decision: str = "present",
    band_box=(0.30, 0.90, 0.70, 0.95),
    bilingual: bool = False,
    active_picture=(0.0, 0.0, 1.0, 1.0),
    captions=None,
):
    det_path = tmp_path / "burned-captions.detection.json"
    det_path.write_text(
        json.dumps(
            {
                "schema": "nemovox-burned-caption-detection/v1",
                "media_sha256": media_sha,
                "decision": decision,
                "selected_band": {"box": list(band_box), "sample_count": 10},
                "bilingual_stack_detected": bilingual,
                "active_picture": list(active_picture) if active_picture is not None else None,
            }
        ),
        encoding="utf-8",
    )
    rd_path = tmp_path / "burned-captions.reader.json"
    if captions is not None:
        rd_path.write_text(
            json.dumps(
                {
                    "schema": "nemovox-burned-caption-reader/v1",
                    "media_sha256": media_sha,
                    "status": "completed",
                    "band_box": list(band_box),
                    "captions": captions,
                }
            ),
            encoding="utf-8",
        )
    return det_path, rd_path if captions is not None else None


def test_project_burned_captions_binds_prior_intervals_and_digests(tmp_path):
    source = _source()
    doc = _base_doc()
    det_path, rd_path = _write_receipts(
        tmp_path,
        captions=[
            {
                "id": "c1",
                "segment_kind": "dialogue_caption",
                "start_s": 10.0,
                "end_s": 14.5,
                "frames": [{"box": [0.35, 0.905, 0.65, 0.955], "time_s": 11.0}],
            },
            # Broad 'other' class is never projected as dialogue caption occupancy.
            {
                "id": "c2",
                "segment_kind": "other",
                "start_s": 20.0,
                "end_s": 25.0,
                "frames": [{"box": [0.20, 0.20, 0.80, 0.40], "time_s": 22.0}],
            },
        ],
    )
    projected = p.project_burned_caption_observations(
        doc, detection_path=det_path, reader_path=rd_path, source=source
    )
    assert projected["caption_status"] == "confirmed_burned_captions"
    prior = projected["caption_band_prior"]
    assert prior["region"] == [0.3, 0.9, 0.7, 0.95]
    assert prior["evidence_sha256"] == compute_file_sha256(det_path)
    assert prior["method"] == "burned-caption-detection/v1"

    obs = projected["caption_observations"]
    assert len(obs) == 1
    assert obs[0]["interval_s"] == [10.0, 14.5]
    assert obs[0]["status"] == "present"
    assert obs[0]["regions"] == [[0.35, 0.905, 0.65, 0.955]]
    assert obs[0]["evidence_sha256"] == compute_file_sha256(rd_path)
    assert obs[0]["method"] == "burned-caption-reader/v1"

    # Never manufactures full-recording presence or absence.
    assert obs[0]["interval_s"][0] > 0.0 and obs[0]["interval_s"][1] < 1200.0
    p.admit_observations(projected, source)


def test_project_ignores_wrong_media_and_non_present_and_rejects_malformed_prior(tmp_path):
    source = _source(content_sha="a" * 64)
    doc = _base_doc()
    det_wrong, rd_wrong = _write_receipts(tmp_path, media_sha="b" * 64, captions=[])
    assert (
        p.project_burned_caption_observations(
            doc, detection_path=det_wrong, reader_path=rd_wrong, source=source
        )
        is doc
    )
    det_abs, _ = _write_receipts(tmp_path, decision="absent")
    assert (
        p.project_burned_caption_observations(doc, detection_path=det_abs, source=source)
        is doc
    )

    bad = copy.deepcopy(doc)
    bad["caption_band_prior"] = {
        "region": [0.3, 0.9, 0.7, 0.95],
        "bilingual_stack_detected": False,
        "evidence_sha256": "not-a-sha",
        "method": "burned-caption-detection/v1",
    }
    with pytest.raises(ValueError, match="caption band prior"):
        p.admit_observations(bad, source)


def test_heuristic_decorations_do_not_override_confirmed_band_while_genuine_competing_band_does(
    monkeypatch, tmp_path
):
    fixed_measurement(monkeypatch)
    source = _source()
    doc = _base_doc()
    # Uncorroborated uniform-sample background strokes at y=0.84..0.89 (like audit).
    doc["samples"] = [
        {"time_s": 100.0, "caption_candidates": [[0.10, 0.84, 0.55, 0.89]]},
        {"time_s": 500.0, "caption_candidates": [[0.10, 0.84, 0.55, 0.89]]},
        {"time_s": 900.0, "caption_candidates": [[0.10, 0.84, 0.55, 0.89]]},
    ]
    # Narrow side decoration recurring at t=160..175 (width 0.07 < 0.20) +
    # genuine wide centered competing band recurring at t=300..312 (width 0.40, y=0.72..0.78).
    narrow = [0.10, 0.75, 0.17, 0.82]
    wide_competing = [0.30, 0.72, 0.70, 0.78]
    doc["targeted_samples"] = [
        {
            "time_s": t + 1.0,
            "onset_s": t,
            "window_s": [t - 0.3, t + 0.05],
            "frame_interval_s": 0.04,
            "cuts_s": [],
            "caption_candidates": [box],
            "onset_frame": {"time_s": t, "caption_candidates": [box], "held_candidates": []},
        }
        for box, times in ((narrow, (160.0, 165.0, 170.0)), (wide_competing, (300.0, 305.0, 310.0)))
        for t in times
    ]
    det_path, rd_path = _write_receipts(
        tmp_path,
        band_box=(0.31, 0.90, 0.69, 0.95),
        captions=[
            {
                "id": "c1",
                "segment_kind": "dialogue_caption",
                "start_s": 162.0,
                "end_s": 168.0,
                "frames": [{"box": [0.32, 0.90, 0.68, 0.95], "time_s": 164.0}],
            }
        ],
    )
    projected = p.project_burned_caption_observations(
        doc, detection_path=det_path, reader_path=rd_path, source=source
    )

    c_ordinary = cue(0, 50.0, 52.0)
    c_side_deco = cue(1, 164.0, 166.0)
    c_competing = cue(2, 304.0, 306.0)
    shown, overflow, report = p.place_ass([c_ordinary, c_side_deco, c_competing], SubtitleConfig(), projected)
    assert not overflow
    # Ordinary cue and cue beside the narrow side decoration share the exact home baseline.
    assert c_ordinary.ass_position[1] == c_side_deco.ass_position[1]
    # Genuine centered competing band pushes c_competing above y=0.72*1080.
    assert c_competing.ass_bounds[3] < int(0.72 * 1080)
    assert report["baseline"]["moved"] == [{"display_event_id": 2, "reason": "reservation"}]


def test_bilingual_band_and_letterboxing_and_overlaps_protected(monkeypatch, tmp_path):
    fixed_measurement(monkeypatch)
    source = _source()

    # 1. Bilingual tall band at y=0.78..0.95 pushes dialogue cleanly above 0.78*h.
    bi_dir = tmp_path / "bi"
    bi_dir.mkdir()
    det_bi, rd_bi = _write_receipts(
        bi_dir,
        band_box=(0.20, 0.78, 0.80, 0.95),
        bilingual=True,
        captions=[
            {
                "id": "b1",
                "segment_kind": "dialogue_caption",
                "start_s": 10.0,
                "end_s": 15.0,
                "frames": [{"box": [0.20, 0.78, 0.80, 0.95], "time_s": 12.0}],
            }
        ],
    )
    doc_bi = p.project_burned_caption_observations(
        _base_doc(), detection_path=det_bi, reader_path=rd_bi, source=source
    )
    c0, c1 = cue(0, 11.0, 14.0), cue(1, 12.0, 15.0)
    c1.lane = 1
    shown, overflow, report = p.place_ass([c0, c1], SubtitleConfig(), doc_bi)
    assert not overflow
    assert c0.ass_bounds[3] <= int(0.78 * 1080)
    assert c1.ass_bounds[3] < c0.ass_bounds[1]
    assert report["baseline"]["moved"] == [{"display_event_id": 1, "reason": "raised_lane"}]

    # 2. Letterbox with captions inside picture -> English uses free bottom bar.
    (tmp_path / "lb_in").mkdir()
    det_in, _ = _write_receipts(
        tmp_path / "lb_in",
        band_box=(0.25, 0.79, 0.75, 0.85),
        active_picture=(0.0, 0.125, 1.0, 0.875),
    )
    doc_lb_in = p.project_burned_caption_observations(
        _base_doc(active_picture=(0.0, 0.125, 1.0, 0.875)),
        detection_path=det_in,
        source=source,
    )
    c_lb = cue(0, 10.0, 12.0)
    p.place_ass([c_lb], SubtitleConfig(), doc_lb_in)
    assert c_lb.ass_bounds[1] >= int(0.875 * 1080)

    # 3. Letterbox with captions inside bottom bar -> English avoids bottom bar collision.
    (tmp_path / "lb_bar").mkdir()
    det_bar, _ = _write_receipts(
        tmp_path / "lb_bar",
        band_box=(0.25, 0.89, 0.75, 0.95),
        active_picture=(0.0, 0.125, 1.0, 0.875),
    )
    doc_lb_bar = p.project_burned_caption_observations(
        _base_doc(active_picture=(0.0, 0.125, 1.0, 0.875)),
        detection_path=det_bar,
        source=source,
    )
    c_bar = cue(0, 10.0, 12.0)
    p.place_ass([c_bar], SubtitleConfig(), doc_lb_bar)
    # Must not overlap [0.89*1080, 0.95*1080]
    assert c_bar.ass_bounds[3] <= int(0.89 * 1080) or c_bar.ass_bounds[1] >= int(0.95 * 1080)


@pytest.mark.parametrize("res", [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)])
def test_geometry_relative_placement_across_resolutions(monkeypatch, tmp_path, res):
    w, h = res
    # Scale mock ink proportionally to PlayResY so verification is geometry-relative.
    def scaled_measure(cues, cfg):
        _, ch = cfg.play_res
        half_h = round(ch * 0.03)
        half_w = round(cfg.play_res[0] * 0.15)
        return {c.display_order: (-half_w, -half_h, half_w, half_h) for c in cues}, 1

    monkeypatch.setattr(p, "measure_blocks", scaled_measure)
    res_dir = tmp_path / f"{w}x{h}"
    res_dir.mkdir()
    det_path, rd_path = _write_receipts(
        res_dir,
        band_box=(0.25, 0.80, 0.75, 0.92),
        captions=[
            {
                "id": "r1",
                "segment_kind": "dialogue_caption",
                "start_s": 5.0,
                "end_s": 9.0,
                "frames": [{"box": [0.25, 0.80, 0.75, 0.92], "time_s": 7.0}],
            }
        ],
    )
    doc = p.project_burned_caption_observations(
        _base_doc(frame_size=res), detection_path=det_path, reader_path=rd_path, source=_source()
    )
    cfg = SubtitleConfig(play_res=res)
    c = cue(0, 6.0, 8.0)
    shown, overflow, _ = p.place_ass([c], cfg, doc)
    assert not overflow and len(shown) == 1
    # Geometry-relative clearance: bottom of cue sits strictly above band top (0.80)
    # with consistent normalized margin across 720p..2160p.
    bottom_frac = c.ass_bounds[3] / h
    assert 0.75 <= bottom_frac <= 0.79


def test_merged_taller_recurring_band_absent_release_and_rounding_bounds(monkeypatch, tmp_path):
    fixed_measurement(monkeypatch)
    # Fractional duration (120.0006) + sub-ms caption interval must not crash admit_observations.
    source = _source(duration=120.0006)
    doc = _base_doc(duration=120.0006)
    # Merged 2-line recurring band overlapping the single-line prior [0.30, 0.90, 0.70, 0.95]
    # and extending upward to y=0.78.
    merged_tall = [0.25, 0.78, 0.75, 0.95]
    doc["targeted_samples"] = [
        {
            "time_s": t + 1.0,
            "onset_s": t,
            "window_s": [t - 0.3, t + 0.05],
            "frame_interval_s": 0.04,
            "cuts_s": [],
            "caption_candidates": [merged_tall],
            "onset_frame": {"time_s": t, "caption_candidates": [merged_tall], "held_candidates": []},
        }
        for t in (40.0, 44.0, 48.0)
    ]
    det_path, rd_path = _write_receipts(
        tmp_path,
        band_box=(0.30, 0.90, 0.70, 0.95),
        captions=[
            {
                "id": "end_edge",
                "segment_kind": "dialogue_caption",
                "start_s": 119.0,
                "end_s": 120.0006,
                "frames": [{"box": [0.30, 0.90, 0.70, 0.95], "time_s": 119.5}],
            },
            {
                "id": "sub_ms",
                "segment_kind": "dialogue_caption",
                "start_s": 50.0,
                "end_s": 50.0002,
                "frames": [{"box": [0.30, 0.90, 0.70, 0.95], "time_s": 50.0}],
            },
        ],
    )
    projected = p.project_burned_caption_observations(
        doc, detection_path=det_path, reader_path=rd_path, source=source
    )
    assert len(projected["caption_observations"]) == 1
    assert projected["caption_observations"][0]["interval_s"][1] <= 120.0006

    # Explicit 'absent' observation releases the prior and reports released_caption_space.
    projected["caption_observations"].append(
        {
            "interval_s": [10.0, 20.0],
            "status": "absent",
            "regions": [],
            "evidence_sha256": "c" * 64,
            "method": "control",
        }
    )
    c_absent = cue(0, 12.0, 15.0)
    c_merged = cue(1, 43.0, 46.0)
    shown, overflow, report = p.place_ass([c_absent, c_merged], SubtitleConfig(), projected)
    assert not overflow
    assert c_merged.ass_bounds[3] <= int(0.78 * 1080)
    assert report["baseline"]["moved"] == [
        {"display_event_id": 0, "reason": "released_caption_space"},
        {"display_event_id": 1, "reason": "reservation"},
    ]

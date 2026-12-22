import json

from scripts.presentation_audit import audit, overlaps, pressure


def cue(i, start, end, text, bounds, lane=0):
    return {"occurrence_id": f"event-{i:05d}", "disposition": "displayed", "lane": lane,
            "display_interval": [start, end], "text": text,
            "ass_position": [960, (bounds[1] + bounds[3]) // 2], "ass_bounds": bounds, "conflicts": []}


def write(tmp_path, cues, samples, srt=None):
    meta = {"render_config": {"play_res": [1920, 1080]},
            "presentation": {"play_res": [1920, 1080], "status": "measured"},
            "cue_lineage": cues, "srt_cue_lineage": srt if srt is not None else cues,
            "subtitle_conflicts": [], "schedule_aware_dwell": None}
    doc = {"frame_size": [1920, 1080], "active_picture": [0., 0., 1., 1.], "samples": samples,
           "duration_s": 1200.0, "requested_sample_count": 24}
    (tmp_path / "subtitles.metadata.json").write_text(json.dumps(meta))
    (tmp_path / "presentation.observations.json").write_text(json.dumps(doc))
    return tmp_path


def test_far_sampled_band_is_reported_as_nonlocal_reservation(tmp_path):
    # One credits-like band sampled at 600 s forces cues at 10 s above it.
    band = [0.3, 0.74, 0.7, 0.80]  # leaves only a 30 px sliver below it
    cues = [cue(0, 10, 12, "Hello there.", [800, 734, 1120, 786]),
            cue(1, 20, 22, "Again.", [860, 734, 1060, 786])]
    samples = [{"time_s": 600.0, "caption_candidates": [band]}, {"time_s": 15.0, "caption_candidates": []}]
    result = audit(write(tmp_path, cues, samples))
    placement = result["summary"]["placement"]
    assert placement["reserved_candidate_bands"] == 1
    assert placement["cues_with_nonlocal_reservation"] == 2
    assert placement["median_nonlocal_reservation_px"] == 907 - 786
    assert all(r["local_region_floor_px"] == 907 and r["region_floor_px"] == 786 for r in result["cues"])


def test_local_band_is_not_nonlocal(tmp_path):
    band = [0.3, 0.74, 0.7, 0.80]
    cues = [cue(0, 10, 12, "Hello there.", [800, 734, 1120, 786])]
    samples = [{"time_s": 11.0, "caption_candidates": [band]}, {"time_s": 16.0, "caption_candidates": [band]}]
    placement = audit(write(tmp_path, cues, samples))["summary"]["placement"]
    assert placement["cues_with_nonlocal_reservation"] == 0
    # A band seen once is unconfirmed: it is not a local reason to sit above it.
    single = audit(write(tmp_path, cues, samples[:1]))["summary"]["placement"]
    assert single["cues_with_nonlocal_reservation"] == 1


def test_pressure_and_overlap_counts_use_actual_display_intervals():
    cues = [cue(0, 0, 1, "x" * 30, [0, 0, 1, 1]), cue(1, 0.5, 2.5, "y" * 20, [0, 0, 1, 1]),
            cue(2, 3, 4, "z" * 10, [0, 0, 1, 1]), {"disposition": "overflow", "display_interval": [0, 1], "text": "w" * 99}]
    p = pressure(cues)
    assert p["cues"] == 3 and p["over_25_cps"] == 1 and p["over_18_cps"] == 1 and p["max_cps"] == 30.0
    assert overlaps(cues) == 1

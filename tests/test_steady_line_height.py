from __future__ import annotations

from nvidia_transcribe import presentation as p


def _obs_with_caption_band_and_decoration():
    """Episode with an established bottom caption band [0.858, 0.951] plus a single-shot decoration at [0.70, 0.78]."""
    cap = [0.25, 0.858, 0.75, 0.951]
    deco = [0.28, 0.706, 0.90, 0.784]
    uniform = [
        {"time_s": 100.0, "caption_candidates": [cap]},
        {"time_s": 300.0, "caption_candidates": [cap]},
        {"time_s": 500.0, "caption_candidates": [cap]},
        {"time_s": 700.0, "caption_candidates": [cap]},
    ]
    targeted = [
        {
            "time_s": 200.0,
            "onset_s": 199.5,
            "window_s": [199.15, 199.55],
            "frame_interval_s": 0.04,
            "cuts_s": [],
            "caption_candidates": [deco, cap],
            "onset_frame": {
                "time_s": 199.55,
                "caption_candidates": [deco, cap],
                "held_candidates": [deco],
            },
        }
    ]
    return {
        "schema": p.SCHEMA,
        "duration_s": 800.0,
        "requested_sample_count": 4,
        "samples": uniform,
        "targeted_samples": targeted,
        "caption_frame_observations": [],
    }


def test_single_shot_decoration_above_established_caption_band_does_not_raise_line() -> None:
    doc = _obs_with_caption_band_and_decoration()
    # At t=199..201 (the shot containing the decoration): real caption band is reserved, decoration is NOT
    res_local = p._sampled_reservations(doc, 199.0, 201.0)
    assert any(b[1] >= 0.85 for b in res_local)
    assert not any(b[1] < 0.80 for b in res_local)


def test_distant_held_decoration_never_leaks_across_uniform_spacing() -> None:
    doc = _obs_with_caption_band_and_decoration()
    # 50s away (well inside uniform spacing=200s, outside +/-1s): decoration MUST NOT leak
    res_far = p._sampled_reservations(doc, 250.0, 252.0)
    assert any(b[1] >= 0.85 for b in res_far)
    assert not any(b[1] < 0.80 for b in res_far)


def test_confirmed_caption_read_above_band_still_reserves_space() -> None:
    doc = _obs_with_caption_band_and_decoration()
    doc["caption_frame_observations"] = [{"time_s": 199.6, "status": "present"}]
    res_confirmed = p._sampled_reservations(doc, 199.0, 201.0)
    assert any(b[1] < 0.80 for b in res_confirmed)

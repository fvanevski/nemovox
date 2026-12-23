"""Dialogue sits on one baseline per line count (#146 L2)."""
import ctypes.util

import pytest

from nvidia_transcribe import presentation as p
from nvidia_transcribe.subtitles import SubtitleConfig, wrap_subtitle_lines
from tests.test_adaptive_presentation import CREDIT, cue, observations, sampled

CFG = SubtitleConfig()
FLOOR = int(.84 * 1080)
TWO = "I never thought that once you grew up, you would stoop to this."
TWO_LOW = "one more no-name warrior came over here, near a warm oven on snow"


def metrics(monkeypatch):
    """Ink like a real font: 'g/p/y' reach 12 px below the baseline, capitals 40 above it."""
    def measure(cues, cfg):
        out = {}
        for c in cues:
            lines = wrap_subtitle_lines(c.text, cfg.max_chars, cfg.max_lines)
            last = 30 * len(lines) - 14                 # last baseline below the block centre
            top = last - 60 * (len(lines) - 1) - (40 if any(x.isupper() for x in lines[0]) else 28)
            out[c.display_order] = (-300, top, 300, last + (12 if set(lines[-1]) & set("gjpqy") else 0))
        return out, 1
    monkeypatch.setattr(p, "measure_blocks", measure)


def y(cues, doc=None, cfg=CFG):
    shown, overflow, report = p.place_ass(cues, cfg, doc)
    assert not overflow
    return [c.ass_position[1] for c in sorted(shown, key=lambda c: c.display_order)], report


def test_lines_with_and_without_descenders_share_a_baseline(monkeypatch):
    metrics(monkeypatch)
    ys, report = y([cue(0, 1, 2, "But..."), cue(1, 2, 3, "Stop, you guy."), cue(2, 3, 4, "no one")])
    assert len(set(ys)) == 1
    assert report["layout_policy"] == p.LAYOUT_POLICY and report["baseline"]["moved"] == []


def test_two_line_cues_share_a_position_and_the_last_baseline_of_one_line_cues(monkeypatch):
    metrics(monkeypatch)
    assert [len(wrap_subtitle_lines(t)) for t in (TWO, TWO_LOW)] == [2, 2]
    ys, _ = y([cue(0, 1, 3, TWO), cue(1, 3, 5, TWO_LOW), cue(2, 5, 6, "But...")])
    assert ys[0] == ys[1]
    assert ys[0] + 46 == ys[2] + 16  # last baselines


def test_ink_stays_above_the_floor(monkeypatch):
    metrics(monkeypatch)
    cues = [cue(0, 1, 2, "Stop, you guy."), cue(1, 2, 3, "But...")]
    y(cues)
    assert cues[0].ass_bounds[3] == FLOOR and cues[1].ass_bounds[3] == FLOOR - 12


def test_a_reservation_still_moves_a_cue_and_says_why(monkeypatch):
    metrics(monkeypatch)
    doc = sampled([(1150., CREDIT), (1158., CREDIT)])
    ys, report = y([cue(0, 10, 12), cue(1, 1150, 1152)], doc)
    assert ys[1] < ys[0]
    assert report["baseline"]["moved"] == [{"display_event_id": 1, "reason": "reservation"}]


def test_space_released_by_an_observed_absence_is_not_called_a_reservation(monkeypatch):
    metrics(monkeypatch)
    doc = {**observations([0, 0, 1, 1]), "caption_observations": [
        {"interval_s": [0., 5.], "status": "absent", "regions": [], "evidence_sha256": "c" * 64, "method": "control"}]}
    ys, report = y([cue(0, 1, 3), cue(1, 10, 12)], doc)
    assert ys[0] > ys[1]
    assert report["baseline"]["moved"] == [{"display_event_id": 0, "reason": "released_caption_space"}]


def test_a_raised_lane_sits_a_fixed_step_above_whatever_its_ink(monkeypatch):
    metrics(monkeypatch)
    found = []
    for low, high in (("But...", "no one"), ("Stop, you guy.", "Why, you?")):
        a, b = cue(0, 1, 4, low), cue(1, 2, 5, high)
        b.lane = 1
        ys, report = y([a, b])
        found.append(ys)
        assert report["baseline"]["moved"] == [{"display_event_id": 1, "reason": "raised_lane"}]
        assert b.ass_bounds[3] < a.ass_bounds[1]
    assert found[0] == found[1]


def test_a_tight_region_still_takes_a_line_that_fits_by_its_own_ink(monkeypatch):
    metrics(monkeypatch)
    # Room for "But..." (40 px) but not for a full line box (52 px).
    monkeypatch.setattr(p, "_regions", lambda cfg, doc, s, e, **k: ([(960, 1005), (13, FLOOR)], None))
    a = cue(0, 1, 2, "But...")
    ys, report = y([a])
    assert a.ass_bounds[1] >= 960 and a.ass_bounds[3] <= 1005
    assert report["baseline"]["moved"] == [{"display_event_id": 0, "reason": "tight_region"}]


@pytest.mark.skipif(not ctypes.util.find_library("ass"), reason="libass unavailable")
def test_rendered_baselines_agree():
    # "HEx." has no descender, so its ink bottom is the baseline (plus border and shadow).
    texts = ["HEx.", "HEx", "Hg HEx", "HExH"]
    cues = [cue(i, i, i + 1, t) for i, t in enumerate(texts)]
    ys, _ = y(cues)
    assert len(set(ys)) == 1
    flat = [cues[i].ass_bounds[3] for i in (1, 3)]
    assert max(flat) - min(flat) <= 1
    deep = cues[2].ass_bounds[3]
    assert max(flat) < deep <= FLOOR

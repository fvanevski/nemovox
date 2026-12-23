"""A box that recurs across occurrence windows is on-screen text (#146 L3)."""
import pytest

from nvidia_transcribe import presentation as p
from nvidia_transcribe.caption_context import routing_context
from tests.test_adaptive_presentation import CFG, cue, fixed_measurement
from tests.test_caption_read_admission import CAPTION, provider, read

BOX = (.42, .74, .55, .80)


def windows(rows, duration=1200.):
    """rows: (occurrence onset, box at the onset frame or None, box at the midpoint or None)."""
    out = []
    for t, onset, middle in rows:
        out.append({"time_s": t + 1., "caption_candidates": [list(middle)] if middle else [],
                    "onset_frame": {"time_s": t, "caption_candidates": [list(onset)] if onset else [],
                                    "held_candidates": []}})
    return {"duration_s": duration, "active_picture": [0., 0., 1., 1.], "requested_sample_count": 24,
            "status": "sampled", "samples": [], "targeted_samples": out, "caption_observations": []}


def shifted(dy, dx=0.):
    return (BOX[0] + dx, BOX[1] + dy, BOX[2] + dx, BOX[3] + dy)


RECURRING = [(100., BOX, None), (104., None, shifted(.004, .05)), (109., shifted(-.004), None), (113., None, None)]


def test_a_box_in_three_windows_reserves_for_every_line_in_its_span():
    doc = windows(RECURRING)
    [band] = p.recurring_bands(doc)
    assert band["interval_s"] == [100., 109.] and band["windows"] == 3
    # Covers every sighting's height, so a slightly taller line of text is clear too.
    assert band["region"][1] == pytest.approx(.736) and band["region"][3] == pytest.approx(.804)
    for start, end in ((100., 101.), (106., 107.), (109.5, 111.)):
        assert p._sampled_reservations(doc, start, end) == [band["region"]]
    assert p._sampled_reservations(doc, 112., 114.) == []
    assert p._sampled_reservations(doc, 90., 95.) == []


def test_a_recurring_box_moves_the_line_it_would_touch(monkeypatch):
    fixed_measurement(monkeypatch)
    inside, after = cue(0, 106., 107.), cue(1, 200., 202.)
    p.place_ass([inside, after], CFG, windows(RECURRING))
    assert inside.ass_bounds[3] <= .736 * 1080 < after.ass_bounds[3]


@pytest.mark.parametrize("rows", [
    [(100., BOX, None)],                                                        # one-off texture
    [(100., BOX, None), (104., BOX, None)],                                     # twice only
    [(100., BOX, BOX), (104., None, None), (113., None, None)],                 # one window, both frames
    [(100., BOX, None), (113., BOX, None), (126., BOX, None)],                  # too far apart
    [(100., BOX, None), (104., shifted(.02), None), (108., shifted(.04), None)],  # drifting edges
])
def test_texture_does_not_qualify(rows):
    doc = windows(rows)
    assert p.recurring_bands(doc) == []
    assert p._sampled_reservations(doc, 101.5, 103.) in ([], [list(BOX)])  # at most the existing rules


def test_drift_is_measured_from_the_first_sighting():
    rows = [(100. + 4 * i, shifted(.006 * i), None) for i in range(5)]
    assert p.recurring_bands(windows(rows)) == []


def test_a_caption_read_inside_a_recurring_band_is_not_suppressed():
    e = provider()
    e.presentation = windows(RECURRING) | {"samples": [{"time_s": 50. * i, "caption_candidates": []} for i in range(24)]}
    e.rows = {"event-00000": {"source_start": 105., "source_end": 107.},
              "event-00001": {"source_start": 300., "source_end": 302.}}
    for n in range(3):
        e._note_caption_evidence(read(n))
    assert e.caption_read_suppressed("event-00000", CAPTION) is None
    assert e.caption_read_suppressed("event-00000", {**CAPTION, "reference_id": "event-00001"})


def test_the_reviewer_is_told_only_about_lines_inside_the_band():
    source = {"content_sha256": "a" * 64, "duration_s": 1200.}
    targets = [{"utterance_id": "a", "start": 105., "end": 107.}, {"utterance_id": "b", "start": 300., "end": 302.}]
    a, b = routing_context(windows(RECURRING), [], source, targets)["occurrences"]
    assert a["recurring_text_like_box"] is True and "recurring_text_like_box" not in b
    assert a["status"] == "unknown"  # a hint, never a confirmation

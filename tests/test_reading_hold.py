"""Chained reading hold: onsets stay on the dialogue; cues stay until readable."""
import pytest
from nvidia_transcribe.subtitles import SubtitleCue, _label_reading_holds, assign_subtitle_lanes

R = 22.0  # target 18 + 4


def cue(i, start, end, chars, speaker=None):
    return SubtitleCue(f"u{i}", start, end, "x" * chars, speaker or f"S{i}",
                       raw_start=start, raw_end=end, display_occurrence_ids=[f"u{i}"])


def run(cues, hold=True, **kw):
    shown, overflow, _ = assign_subtitle_lanes(cues, reading_hold=hold, allow_sequential_stacking=False, **kw)
    _label_reading_holds(shown)
    return {c.utterance_id: c for c in shown}, overflow


def test_pressured_cue_is_held_and_the_next_keeps_its_onset_above_it():
    # 44 chars in 1.0 s, then a calm follower at its dialogue onset.
    out, _ = run([cue(0, 0., 1., 44), cue(1, 1., 4., 20)])
    a, b = out["u0"], out["u1"]
    assert b.start == 1. and a.start == 0.
    assert a.end == pytest.approx(2.) and a.lane == 0 and b.lane == 1
    assert "display_reading_hold:1.00s" in a.conflicts
    # Without the hold the pressured cue is cut at the next onset.
    base, _ = run([cue(0, 0., 1., 44), cue(1, 1., 4., 20)], hold=False)
    assert base["u0"].end == 1. and not any(c.startswith("display_reading_hold:") for c in base["u0"].conflicts)


def test_holds_chain_and_extend_past_the_followers_own_end():
    # Each 44-char line has 1 s; the reader (2 s per line) falls behind, so
    # every line stays until it would be read, alternating two lanes.
    out, overflow = run([cue(0, 0., 1., 44), cue(1, 1., 2., 44), cue(2, 2.5, 3.5, 44)])
    assert not overflow
    a, b, c = out["u0"], out["u1"], out["u2"]
    assert [x.start for x in (a, b, c)] == [0., 1., 2.5]
    assert a.end == pytest.approx(2.)                  # read 0-2
    assert b.end == pytest.approx(4.)                  # read 2-4, past its 2.0 dialogue end
    assert c.end == pytest.approx(6.)                  # read 4-6
    assert {a.lane, b.lane} == {0, 1} and c.lane != b.lane


def test_at_most_two_cues_share_the_screen():
    # A third arrival while two are up clips the held one instead of stacking.
    out, _ = run([cue(0, 0., 1., 80), cue(1, 1., 1.5, 10), cue(2, 1.5, 3., 10)])
    on = lambda t: [x for x in out.values() if x.start <= t < x.end]
    assert max(len(on(t / 100)) for t in range(0, 600)) <= 2
    assert out["u0"].end <= 1.5 + 1e-9


def test_calm_dialogue_is_unchanged():
    cues = [cue(0, 0., 2., 20), cue(1, 2., 4., 20)]
    out, _ = run(cues)
    base, _ = run(cues, hold=False)
    assert [(x.start, x.end, x.lane) for x in out.values()] == [(x.start, x.end, x.lane) for x in base.values()]
    assert not any(c.startswith("display_reading_hold:") for x in out.values() for c in x.conflicts)


def test_hold_is_bounded_by_maximum_display():
    out, _ = run([cue(0, 0., 1., 200)], max_display_s=6.5)
    assert out["u0"].end == pytest.approx(6.5)


def test_fragments_of_one_occurrence_are_never_co_displayed():
    a, b = cue(0, 0., 1., 44), cue(1, 1., 3., 20)
    b.display_occurrence_ids = a.display_occurrence_ids = ["same"]
    out, _ = run([a, b])
    assert out["u0"].end <= 1. + 1e-9

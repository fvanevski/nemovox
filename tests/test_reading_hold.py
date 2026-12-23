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


def test_a_held_line_stays_only_until_it_is_read_not_its_whole_padding():
    # A reaches the reader's finish at 2.0 s but is padded to 5.0 s.
    a = cue(0, 0., 5., 44)
    a.raw_end = 1.  # 1 s of speech; the rest is display padding
    out, _ = run([a, cue(1, 1., 4., 20)])
    assert out["u0"].end == pytest.approx(2.)
    assert "display_reading_hold:1.00s" in out["u0"].conflicts


def test_cutting_back_only_a_hold_extension_is_not_a_clamp():
    # Fragments of one occurrence: F1 is extended for reading, then the next
    # fragment cuts it back to its own end. Nothing of F1's own time is lost.
    f1, f2 = cue(0, 0., 1., 44), cue(1, 1., 3., 20)
    f1.display_occurrence_ids = f2.display_occurrence_ids = ["same"]
    out, _ = run([f1, f2])
    assert out["u0"].end == 1. and "display_clamped_before_next_cue" not in out["u0"].conflicts
    # A real clamp (cut before the cue's own end) is still labelled.
    g1, g2 = cue(0, 0., 2., 10), cue(1, 1., 3., 10)
    g1.display_occurrence_ids = g2.display_occurrence_ids = ["same"]
    out, _ = run([g1, g2])
    assert "display_clamped_before_next_cue" in out["u0"].conflicts


def test_selection_renders_without_delivery_relief(tmp_path):
    from nvidia_transcribe.subtitles import _render_subtitles
    rows = [{"id": f"r{i}", "speaker_id": f"S{i}", "source_start": float(i), "source_end": i + 1.,
             "translated_text": "A fairly long spoken line that runs quickly."} for i in range(3)]
    held = _render_subtitles({"utterances": rows}, output_dir=tmp_path / "a", episode_stem="a", formats=("srt",))
    free = _render_subtitles({"utterances": rows}, output_dir=tmp_path / "b", episode_stem="b", formats=("srt",),
                             delivery_relief=False)
    tag = lambda r: [c for x in r["srt_cue_lineage"] for c in x["conflicts"] if c.startswith("display_reading_hold:")]
    assert tag(held) and not tag(free)
    assert held["stats"]["reading_hold_cues"]["srt"] > 0 and free["stats"]["reading_hold_cues"]["srt"] == 0


def test_a_trivial_overlap_trims_the_held_tail_instead_of_raising_the_next_cue():
    # The reader finishes the held line at 2.0 s; the next line starts at 1.85.
    out, _ = run([cue(0, 0., 1., 44), cue(1, 1.85, 4., 20)])
    a, b = out["u0"], out["u1"]
    assert b.lane == 0 and b.start == 1.85 and a.end == pytest.approx(1.85)
    assert "lane_stability_trim:0.15s" in a.conflicts
    assert "display_clamped_before_next_cue" not in a.conflicts  # only the hold was cut


def test_a_longer_overlap_still_raises_the_next_cue():
    out, _ = run([cue(0, 0., 1., 44), cue(1, 1.7, 4., 20)])
    assert out["u1"].lane == 1 and out["u0"].end == pytest.approx(2.)
    assert not any(c.startswith("lane_stability_trim:") for c in out["u0"].conflicts)


def test_lane_stability_never_cuts_the_earlier_cues_speech():
    # The earlier line is still spoken until 1.9 s: its display is not trimmed.
    out, _ = run([cue(0, 0., 1.9, 44), cue(1, 1.85, 4., 20)])
    assert out["u1"].lane == 1 and out["u0"].end >= 1.9


def test_a_trivial_padded_overlap_does_not_stack_a_pressured_turn():
    # Sequential stacking (ASS) would keep a pressured line's padding above
    # the next turn; for a few hundredths of a second it is trimmed instead.
    a = SubtitleCue("u0", 0., 1.1, "x" * 20, "S0", raw_start=0., raw_end=1., display_occurrence_ids=["u0"])
    b = SubtitleCue("u1", 1.0, 3., "x" * 20, "S1", raw_start=1.0, raw_end=3., display_occurrence_ids=["u1"])
    shown, _, _ = assign_subtitle_lanes([a, b])
    out = {c.utterance_id: c for c in shown}
    assert out["u1"].lane == 0 and out["u0"].end == pytest.approx(1.0)
    assert "lane_stability_trim:0.10s" in out["u0"].conflicts


# --- a hold that would raise the next line (#146 L1) -------------------------------

def capped(cues, **kw):
    return run(cues, hold_cap_cps=25., **kw)[0]


def test_a_hold_that_would_raise_the_next_line_is_capped_while_the_line_stays_readable():
    out = capped([cue(0, 0., 1., 50), cue(1, 2.0, 4., 20)])  # read at 2.28 s; 25.0 cps when capped
    assert out["u1"].lane == 0 and out["u1"].start == 2. and out["u0"].end == pytest.approx(2.)
    assert "display_reading_hold_capped:0.28s" in out["u0"].conflicts
    assert "display_clamped_before_next_cue" not in out["u0"].conflicts


def test_a_hold_the_line_needs_to_stay_readable_still_raises_the_next_line():
    out = capped([cue(0, 0., 1., 51), cue(1, 2.0, 4., 20)])  # 25.5 cps when capped
    assert out["u1"].lane == 1 and out["u0"].end > 2.
    assert not any("capped" in c for c in out["u0"].conflicts)


def test_a_capped_hold_never_cuts_speech():
    out = capped([cue(0, 0., 2.1, 50), cue(1, 2.0, 4., 20)])
    assert out["u1"].lane == 1 and out["u0"].end >= 2.1


def test_the_reader_model_continues_from_a_capped_line():
    # The capped line is abandoned at 2.0 s, so the next one is read from there.
    out = capped([cue(0, 0., 1., 50), cue(1, 2.0, 3., 44)])
    assert out["u1"].end == pytest.approx(4.)


def test_only_positioned_ass_caps_holds(tmp_path):
    from nvidia_transcribe.subtitles import _render_subtitles
    words = "Could this method be nothing more than a decoy ok?"  # 50 characters
    assert len(words) == 50
    rows = [{"id": "a", "speaker_id": "S0", "source_start": 0., "source_end": 1., "translated_text": words},
            {"id": "b", "speaker_id": "S1", "source_start": 2., "source_end": 4., "translated_text": "Perhaps it is."}]
    out = _render_subtitles({"utterances": rows}, output_dir=tmp_path, episode_stem="a", formats=("srt", "ass"))
    first = lambda key: next(r for r in out[key] if r["occurrence_id"] == "a")
    assert first("cue_lineage")["display_interval"][1] == pytest.approx(2.)
    assert first("srt_cue_lineage")["display_interval"][1] == pytest.approx(2.28)
    assert out["stats"]["reading_hold_caps"] == {"ass": 1, "srt": 0}

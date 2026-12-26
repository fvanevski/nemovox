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


def test_narrow_side_banner_with_isolated_scene_highlights_stays_narrow(monkeypatch):
    """Issue #176 (Z1): isolated wide highlights must not inflate a narrow side badge into a centered band."""
    fixed_measurement(monkeypatch)
    badge = (.10, .75, .17, .82)
    highlight = (.10, .75, .76, .82)
    # 8 sightings of a narrow left-edge badge + 2 isolated scene highlights spanning center.
    rows = [
        (100., badge, badge),
        (104., badge, highlight),
        (108., badge, badge),
        (112., badge, highlight),
        (116., badge, badge),
    ]
    prior = {"region": [.25, .89, .90, .96]}
    doc = {**windows(rows), "caption_band_prior": prior}
    [band] = p.recurring_bands(doc)
    assert band["region"][0] == pytest.approx(.10)
    assert band["region"][2] == pytest.approx(.17)
    assert p._genuine_competing_bands(doc, 106., 107., [prior["region"]]) == []
    # A centered dialogue cue in the same interval must NOT be lifted by the left-edge badge.
    centered = cue(0, 106., 107.)
    control = cue(1, 200., 202.)
    p.place_ass([centered, control], CFG, doc)
    assert centered.ass_bounds[3] == pytest.approx(control.ass_bounds[3])


def test_corroborated_wide_caption_band_preserves_horizontal_extent(monkeypatch):
    """Issue #176 (Z1): genuine wide competing caption bands corroborated across windows stay protected."""
    fixed_measurement(monkeypatch)
    short = (.44, .74, .58, .80)
    wide = (.24, .74, .82, .80)
    # Mix of short and wide lines typical of a real centered bilingual/competing caption band.
    rows = [
        (100., wide, wide),
        (104., short, wide),
        (108., wide, short),
        (112., wide, wide),
    ]
    prior = {"region": [.25, .89, .90, .96]}
    doc = {**windows(rows), "caption_band_prior": prior}
    [band] = p.recurring_bands(doc)
    assert band["region"][0] <= .25
    assert band["region"][2] >= .81
    assert p._genuine_competing_bands(doc, 106., 107., [prior["region"]]) == [band["region"]]
    inside = cue(0, 106., 107.)
    after = cue(1, 200., 202.)
    p.place_ass([inside, after], CFG, doc)
    assert inside.ass_bounds[3] <= .74 * 1080 < after.ass_bounds[3]


@pytest.mark.parametrize("size", [(1280, 720), (1920, 1080), (3840, 2160)])
def test_geometry_relative_ass_stability_across_resolutions(monkeypatch, size):
    """Issue #176 (Z3): narrow side badges never lift centered dialogue and wide bands stay proportional from 720p-2160p."""
    from dataclasses import replace

    w, h = size
    half_w = int(w * 0.12)
    half_h = int(h * 0.03)
    monkeypatch.setattr(p, "measure_blocks",
                        lambda cues, cfg: ({c.display_order: (-half_w, -half_h, half_w, half_h) for c in cues}, 1))
    cfg = replace(CFG, play_res=(w, h))
    badge = (.10, .75, .17, .82)
    highlight = (.10, .75, .76, .82)
    prior = {"region": [.25, .89, .90, .96]}
    doc_badge = {
        **windows([(100., badge, badge), (104., badge, highlight), (108., badge, badge), (112., badge, badge)]),
        "frame_size": [w, h],
        "caption_band_prior": prior,
    }
    c_in, c_ctrl = cue(0, 106., 107.), cue(1, 200., 202.)
    p.place_ass([c_in, c_ctrl], cfg, doc_badge)
    assert c_in.ass_bounds[3] == c_ctrl.ass_bounds[3]
    assert 0 <= c_in.ass_bounds[1] < c_in.ass_bounds[3] <= h

    wide = (.24, .74, .82, .80)
    doc_wide = {
        **windows([(100., wide, wide), (104., wide, wide), (108., wide, wide)]),
        "frame_size": [w, h],
        "caption_band_prior": prior,
    }
    w_in, w_ctrl = cue(0, 106., 107.), cue(1, 200., 202.)
    p.place_ass([w_in, w_ctrl], cfg, doc_wide)
    assert w_in.ass_bounds[3] <= .74 * h < w_ctrl.ass_bounds[3]
    assert 0 <= w_in.ass_bounds[1] < w_in.ass_bounds[3] <= h


def test_offline_rerender_produces_byte_identical_outputs(tmp_path):
    """Issue #176 (Z3): offline render_subtitles is deterministic and byte-identical across repeated renders."""
    from nvidia_transcribe.subtitles import SubtitleConfig, render_subtitles
    from tests.test_adaptive_presentation import SOURCE, observations

    pres = {
        **observations(picture=[0.0, 0.0, 1.0, 1.0]),
        "caption_band_prior": {
            "region": [.25, .89, .90, .96],
            "bilingual_stack_detected": False,
            "evidence_sha256": "b" * 64,
            "method": "burned_caption_band",
        },
    }
    contract = {
        "schema_version": "nemovox-recording-contract/v1",
        "source_language": "zh",
        "target_language": "en",
        "source": {**SOURCE, "path": "ep.mkv"},
        "utterances": [
            {"id": "u1", "speaker_id": "S01", "source_start": 6.0, "source_end": 7.5,
             "source_text": "快走。", "translated_text": "Let's go quickly.", "machine_translated_text": "Let's go quickly."},
            {"id": "u2", "speaker_id": "S02", "source_start": 20.0, "source_end": 22.0,
             "source_text": "好的。", "translated_text": "Alright then.", "machine_translated_text": "Alright then."},
        ],
    }
    d1, d2 = tmp_path / "r1", tmp_path / "r2"
    r1 = render_subtitles(contract, output_dir=d1, episode_stem="ep", config=SubtitleConfig(),
                          formats=("srt", "ass"), presentation_observations=pres)
    r2 = render_subtitles(contract, output_dir=d2, episode_stem="ep", config=SubtitleConfig(),
                          formats=("srt", "ass"), presentation_observations=pres)
    assert next(d1.glob("*.ass")).read_bytes() == next(d2.glob("*.ass")).read_bytes()
    assert next(d1.glob("*.srt")).read_bytes() == next(d2.glob("*.srt")).read_bytes()
    assert not r1["presentation"].get("conflicts")
    assert not r2["presentation"].get("conflicts")

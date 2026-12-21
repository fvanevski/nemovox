"""CPU tests for standalone English SRT/ASS subtitle compositor (Work Package D)."""

from __future__ import annotations

from pathlib import Path

import pytest

from nvidia_transcribe.subtitles import (
    SubtitleConfig,
    assign_subtitle_lanes,
    build_display_cues,
    format_ass,
    format_srt,
    render_subtitles,
    wrap_subtitle_lines,
)


def test_wrap_subtitle_lines_prefers_phrase_breaks_and_balance() -> None:
    text = "I told you earlier, we have to leave before sundown."
    lines = wrap_subtitle_lines(text, max_chars=42, max_lines=2)
    assert len(lines) == 2
    assert lines[0] == "I told you earlier,"
    assert lines[1] == "we have to leave before sundown."
    assert all(len(ln) <= 42 for ln in lines)


def test_build_display_cues_adjusts_duration_and_keeps_unrenderable_honest() -> None:
    utts = [
        {"id": "utt-0000", "speaker_id": "SPK_00", "source_start": 1.0, "source_end": 1.4, "translated_text": "Look out!"},
        {"id": "utt-0001", "speaker_id": "SPK_00", "source_start": 5.0, "source_end": 15.0, "translated_text": "Too long without split check."},
        {"id": "utt-0002", "speaker_id": "SPK_01", "source_start": None, "source_end": None, "translated_text": "No timing evidence here."},
        {"id": "utt-0003", "speaker_id": "SPK_00", "source_start": 16.0, "source_end": 18.0, "translated_text": "Partial timing line.", "timestamp_provenance": {"timing_status": "partial"}},
    ]
    cues = build_display_cues(utts, config=SubtitleConfig(min_display_s=1.2, max_display_s=6.5))
    assert len(cues) == 4
    # Short cue extended to min_display_s while raw_end keeps original 1.4
    assert cues[0].start == 1.0
    assert cues[0].end == 2.2
    assert cues[0].raw_end == 1.4
    # A long indivisible phrase remains clamped with explicit infeasibility.
    assert cues[1].end - cues[1].start == pytest.approx(6.5)
    assert "max_display_clamped" in cues[1].conflicts
    assert "temporal_fit_unresolved" in cues[1].conflicts
    assert cues[1].raw_end == 15.0
    assert cues[1].text == utts[1]["translated_text"]
    # Missing timing stays unrenderable (no fabricated 0.0s cue in SRT/ASS)
    assert cues[2].unrenderable is True
    # Partial timing still renders with provenance warning
    assert cues[3].unrenderable is False
    assert "source_timing_partial" in cues[3].conflicts


def test_real_vs_display_induced_overlap_and_ass_lanes() -> None:
    # Two sequential speakers whose short cues get padded to min_display_s=1.2s;
    # acoustic intervals [1.0..1.4] and [1.5..1.9] do NOT overlap!
    utts = [
        {"id": "utt-0", "speaker_id": "SPK_00", "source_start": 1.0, "source_end": 1.4, "translated_text": "First speaker."},
        {"id": "utt-1", "speaker_id": "SPK_01", "source_start": 1.5, "source_end": 1.9, "translated_text": "Second speaker."},
    ]
    cues = build_display_cues(utts, config=SubtitleConfig(min_display_s=1.2))
    displayed, overflow, _ = assign_subtitle_lanes(cues, utterances=utts, overlap_threshold_s=0.4)
    assert overflow == []
    # Discretionary ASS stacking protects a short turn's reading time.
    assert {c.lane for c in displayed} == {0, 1}
    assert displayed[0].end > displayed[1].start
    assert "sequential_display_overlap" in displayed[1].conflicts
    # SRT does not inherit discretionary stacking.
    srt, _, _ = assign_subtitle_lanes(cues, utterances=utts, allow_sequential_stacking=False)
    assert all(c.lane == 0 for c in srt)
    assert srt[0].end <= srt[1].start

    # Genuine acoustic overlap >= 0.4s MUST separate onto Main (0) and Top (1)
    ov_utts = [
        {"id": "utt-0", "speaker_id": "SPK_00", "source_start": 10.0, "source_end": 13.0, "translated_text": "Main active speaker."},
        {"id": "utt-1", "speaker_id": "SPK_01", "source_start": 10.4, "source_end": 12.2, "translated_text": "Secondary interrupting speaker."},
        {"id": "utt-2", "speaker_id": "SPK_02", "source_start": 10.6, "source_end": 12.0, "translated_text": "Third simultaneous voice."},
    ]
    ov_cues = build_display_cues(ov_utts)
    disp2, ov2, _ = assign_subtitle_lanes(ov_cues, utterances=ov_utts, overlap_threshold_s=0.4)
    lanes_by_id = {c.utterance_id: c.lane for c in disp2}
    assert lanes_by_id["utt-0"] == 0
    assert lanes_by_id["utt-1"] == 1
    assert [c.utterance_id for c in ov2] == ["utt-2"]

    # SRT retains ALL dialogue including 3rd-speaker overflow; ASS has valid styles & Main/Top events
    srt_text = format_srt(disp2 + ov2)
    ass_text = format_ass(disp2, title="Overlap Test")
    assert "Main active speaker." in srt_text
    assert "Secondary interrupting speaker." in srt_text
    assert "Third simultaneous voice." in srt_text
    assert "[Script Info]" in ass_text and "ScriptType: v4.00+" in ass_text
    assert ",Main," in ass_text and ",Top," in ass_text


def test_render_subtitles_and_safe_sidecar_overwrite(tmp_path: Path) -> None:
    contract = {
        "utterances": [
            {"id": "utt-0000", "speaker_id": "SPK_00", "source_start": 1.0, "source_end": 3.0, "translated_text": "Let's go, Tao!"}
        ]
    }
    out_dir = tmp_path / "run"
    side_dir = tmp_path / "media"
    side_dir.mkdir()
    existing_srt = side_dir / "Episode01.en.srt"
    existing_srt.write_text("existing", encoding="utf-8")

    # Refuse silent overwrite when sidecar already exists
    with pytest.raises(FileExistsError, match="overwrite_sidecar"):
        render_subtitles(
            contract,
            output_dir=out_dir,
            episode_stem="Episode01",
            sidecar_dir=side_dir,
            overwrite_sidecar=False,
        )

    res = render_subtitles(
        contract,
        output_dir=out_dir,
        episode_stem="Episode01",
        sidecar_dir=side_dir,
        overwrite_sidecar=True,
    )
    assert (out_dir / "Episode01.en.srt").is_file()
    assert (out_dir / "Episode01.en.ass").is_file()
    assert "Let's go, Tao!" in existing_srt.read_text(encoding="utf-8")
    assert res["stats"]["renderable_cues"] == 1


def test_short_distinct_voice_overlap_preserves_main_readability(tmp_path):
    line = "The courier delivered the supplies to the shelter before night."
    rows = [
        {"id": "a", "speaker_id": "SPK_A", "source_start": 10.0,
         "source_end": 12.82, "translated_text": line},
        {"id": "b", "speaker_id": "SPK_B", "source_start": 10.4,
         "source_end": 10.615, "translated_text": "Yes."},
    ]
    displayed, overflow, _ = assign_subtitle_lanes(build_display_cues(rows), utterances=rows)
    assert not overflow
    by_id = {c.utterance_id: c for c in displayed}
    assert by_id["a"].lane != by_id["b"].lane
    assert by_id["a"].end - by_id["a"].start >= len(line) / 25
    result = render_subtitles({"utterances": rows}, output_dir=tmp_path, episode_stem="test")
    assert result["stats"]["ass_displayed_cues"] == 2
    # Lane identity is occupancy, not the style of a measured positioned cue.
    # Check actual concurrent events, their reading time and physical ordering.
    lineage = {row["occurrence_id"]: row for row in result["cue_lineage"]}
    a, b = lineage["a"], lineage["b"]
    assert a["disposition"] == b["disposition"] == "displayed"
    assert a["lane"] == 0 and b["lane"] == 1
    start, end = a["display_interval"]
    assert end - start >= len(line) / 25
    assert start < b["display_interval"][0] < end
    events = [line[10:].split(",", 9)
              for line in Path(result["outputs"]["ass"]).read_text().splitlines()
              if line.startswith("Dialogue: ")]
    assert len(events) == 2
    assert [(e[0], e[4]) for e in events] == [("0", "SPK_A"), ("1", "SPK_B")]
    if result["presentation"]["status"] == "measured":
        assert a["ass_position"] is not None and b["ass_position"] is not None
        assert a["ass_bounds"][3] < b["ass_bounds"][1]
        assert [e[3] for e in events] == ["Main", "Main"]
        for event, row in zip(events, (a, b)):
            x, y = row["ass_position"]
            assert event[9].startswith(r"{\an5\pos(" + f"{x},{y}" + ")}")
    else:
        assert result["presentation"]["status"] == "measurement_unavailable"
        assert result["presentation"]["effective_layout"] == "raised_main"
        assert a["ass_position"] is None and b["ass_position"] is None
        assert [e[3] for e in events] == ["Main", "Top"]
    assert not any("display_clamped_before_next_cue" in c["conflicts"]
                   for c in result["conflicts"] if c["utterance_id"] == "a")


@pytest.mark.parametrize("duration", [72.0, 72.004])
def test_media_end_bounds_both_formats_and_keeps_unrenderable_visible(tmp_path, duration):
    rows = [
        {"id": "last", "speaker_id": "SPK_A", "source_start": 71.9,
         "source_end": 72., "translated_text": "Yes."},
        {"id": "outside", "speaker_id": "SPK_B", "source_start": 72.1,
         "source_end": 72.3, "translated_text": "Outside."},
    ]
    res = render_subtitles({"source": {"duration_s": duration}, "utterances": rows},
                           output_dir=tmp_path, episode_stem="end")
    # "Yes." over 0.1 s is pressured: bounded lead-in into free time before it
    # reaches 22 CPS (0.19 s display); the media-end bound is unchanged.
    assert "00:01:11,810 --> 00:01:12,000" in Path(res["outputs"]["srt"]).read_text()
    assert "0:01:11.81,0:01:12.00" in Path(res["outputs"]["ass"]).read_text()
    assert res["stats"]["lead_in_cues"] == {"ass": 1, "srt": 1}
    assert res["stats"]["unrenderable_cues"] == 1
    assert "Outside." not in Path(res["outputs"]["srt"]).read_text()
    assert any("unrenderable_outside_media_duration" in c["conflicts"] for c in res["conflicts"])


def test_all_unlocalized_dialogue_does_not_publish_empty_sidecars(tmp_path):
    sidecars=tmp_path/"sidecars"
    sidecars.mkdir()
    res=render_subtitles({"utterances":[{"id":"x","source_text":"Known speech",
        "translated_text":"Known speech","source_start":None,"source_end":None}]},
        output_dir=tmp_path,episode_stem="untimed",sidecar_dir=sidecars)
    assert res["no_renderable_dialogue"] is True
    assert res["stats"]["unrenderable_cues"]==1
    assert not res["sidecars"] and not list(sidecars.iterdir())
    assert Path(res["outputs"]["srt"]).read_bytes()==b""
    silent=render_subtitles({"utterances":[]},output_dir=tmp_path,episode_stem="silence")
    assert silent["no_renderable_dialogue"] is False


def test_saturated_ass_retains_explicit_lineage_and_srt(tmp_path):
    rows = [{"id": str(i), "speaker_id": f"SPK_{i}", "source_start": 1.0,
             "source_end": 3.0, "translated_text": f"Distinct voice {i}."}
            for i in range(4)]
    result = render_subtitles({"utterances": rows}, output_dir=tmp_path,
                              episode_stem="saturation", config=SubtitleConfig(ass_max_lanes=2))
    assert result["stats"]["ass_displayed_cues"] == 2
    assert result["stats"]["ass_overflow_cues"] == 2
    assert {r["occurrence_id"] for r in result["cue_lineage"]} == {"0", "1", "2", "3"}
    assert all(r["display_interval"] is None for r in result["cue_lineage"]
               if r["disposition"] == "overflow")
    assert all(r["disposition"] == "displayed" for r in result["srt_cue_lineage"])
    assert all(f"Distinct voice {i}." in Path(result["outputs"]["srt"]).read_text()
               for i in range(4))


def test_split_allocations_do_not_extend_source_interval():
    row = {"id": "tiny", "source_start": 2.0, "source_end": 2.08,
           "translated_text": " ".join(["A different phrase follows."] * 8)}
    cues = build_display_cues([row], config=SubtitleConfig(max_chars=30))
    assert len(cues) > 1
    assert cues[0].raw_start == 2.0
    assert cues[-1].raw_end == 2.08
    assert all(2.0 <= c.raw_start < c.raw_end <= 2.08 for c in cues)
    assert all(a.raw_end == b.raw_start for a, b in zip(cues, cues[1:]))
    assert " ".join(c.text for c in cues) == row["translated_text"]


def test_discretionary_stacking_declined_under_combined_pressure():
    rows = [
        {"id": "a", "speaker_id": "SPK_A", "source_start": 1.0,
         "source_end": 1.4, "translated_text": "The entire mountain is covered in mist and the route ahead is unclear."},
        {"id": "b", "speaker_id": "SPK_B", "source_start": 1.5,
         "source_end": 1.9, "translated_text": "We should return to the village before the dangerous weather arrives."},
    ]
    placed, overflow, missing = assign_subtitle_lanes(build_display_cues(rows))
    assert not overflow and not missing
    assert all(c.lane == 0 for c in placed)
    assert placed[0].end <= placed[1].start
    assert any(c.startswith("high_reading_speed:") for c in placed[0].conflicts)


def test_same_speaker_concurrent_distinct_occurrences_not_deleted():
    rows = [{"id": str(i), "speaker_id": "SPK_A", "source_start": 1,
             "source_end": 2, "translated_text": "Yes."} for i in range(2)]
    placed, overflow, missing = assign_subtitle_lanes(build_display_cues(rows))
    assert not overflow and not missing
    assert {c.utterance_id for c in placed} == {"0", "1"}
    assert {c.lane for c in placed} == {0, 1}


def test_joint_continuation_groups_only_with_membership_and_no_intervening_event():
    selected = {"unit_id": "joint", "selection": "jointly_adjudicated",
                "constituents": [{"id": "a"}, {"id": "b"}]}
    a = {"id": "a", "speaker_id": "SPK_A", "source_start": 1.0,
         "source_end": 1.5, "translated_text": "We must", "translation_unit": selected}
    b = {"id": "b", "speaker_id": "SPK_A", "source_start": 1.55,
         "source_end": 2.1, "translated_text": "leave now.", "translation_unit": selected}
    grouped = build_display_cues([a, b])
    assert len(grouped) == 1 and grouped[0].text == "We must leave now."
    assert grouped[0].display_occurrence_ids == ["a", "b"]
    assert grouped[0].source_intervals == [(1.0, 1.5), (1.55, 2.1)]
    assert len(build_display_cues([a, {**b, "translation_unit": None}])) == 2
    assert len(build_display_cues([a, {**b, "translated_text": "Leave now."}])) == 2
    assert len(build_display_cues([a, {**b, "speaker_id": "SPK_B"}])) == 2
    other = {"id": "c", "speaker_id": "SPK_B", "source_start": 1.2,
             "source_end": 1.8, "translated_text": "Wait."}
    assert len(build_display_cues([a, b, other])) == 3


@pytest.mark.parametrize("speaker,expect_overlap", [("SPK_A", False),
                                                     ("SPK_B", True),
                                                     ("SPK_UNK", True)])
def test_sequential_stacking_respects_known_label_without_overriding_concurrency(
        speaker, expect_overlap):
    first_speaker = "SPK_UNK" if speaker == "SPK_UNK" else "SPK_A"
    rows = [
        {"id": "a", "speaker_id": first_speaker, "source_start": 1.0,
         "source_end": 1.4, "translated_text": "First speaker."},
        {"id": "b", "speaker_id": speaker, "source_start": 1.5,
         "source_end": 1.9, "translated_text": "Second speaker."},
    ]
    cues = build_display_cues(rows)
    placed, overflow, missing = assign_subtitle_lanes(cues)
    assert not overflow and not missing
    assert [c.utterance_id for c in placed] == ["a", "b"]
    assert [c.text for c in placed] == [c.text for c in cues]
    assert [c.start for c in placed] == [c.start for c in cues]
    assert (placed[0].end > placed[1].start) == expect_overlap
    srt, overflow, missing = assign_subtitle_lanes(
        cues, allow_sequential_stacking=False)
    assert not overflow and not missing
    assert srt[0].end <= srt[1].start


def test_same_label_tail_on_secondary_lane_is_clipped_without_losing_true_overlap():
    rows = [
        {"id": "a", "speaker_id": "SPK_A", "source_start": 1.0,
         "source_end": 2.5, "translated_text": "Wait."},
        {"id": "b", "speaker_id": "SPK_B", "source_start": 1.1,
         "source_end": 1.4, "translated_text": "Yes."},
        {"id": "c", "speaker_id": "SPK_B", "source_start": 1.6,
         "source_end": 2.0, "translated_text": "Go."},
    ]
    placed, overflow, missing = assign_subtitle_lanes(build_display_cues(rows))
    assert not overflow and not missing
    a, b, c = placed
    assert a.end >= 2.5
    assert a.start < b.start < c.start < a.end
    assert b.end == c.start
    assert b.lane == c.lane == 1
    assert [row.utterance_id for row in placed] == ["a", "b", "c"]


def test_same_label_material_reading_pressure_retains_bounded_tail():
    from copy import deepcopy

    rows = [
        {"id": "a", "speaker_id": "A", "source_start": 1., "source_end": 2.,
         "translated_text": "The entire building will collapse soon."},
        {"id": "b", "speaker_id": "A", "source_start": 2., "source_end": 2.4,
         "translated_text": "Run!"},
    ]
    cues = build_display_cues(rows)
    original = deepcopy(cues)
    ass, overflow, missing = assign_subtitle_lanes(cues)
    assert not overflow and not missing
    assert ass[0].end > ass[1].start and ass[1].lane == 1
    assert "sequential_display_overlap" in ass[1].conflicts
    srt, _, _ = assign_subtitle_lanes(cues, allow_sequential_stacking=False)
    assert srt[0].end == srt[1].start
    # The scheduler emits centisecond precision without mutating its inputs.
    assert cues == original
    assert ass[0].end == round(original[0].end * 100) / 100
    # No free lane: clipping is necessary, and pressure remains explicit.
    single, overflow, missing = assign_subtitle_lanes(cues, max_lanes=1)
    assert not overflow and not missing
    assert single[0].end == single[1].start
    assert any(x.startswith("high_reading_speed:") for x in single[0].conflicts)
    assert cues == original


def _connected_pressure_rows():
    unit = {"unit_id": "joint", "selection": "jointly_adjudicated",
            "constituents": [{"id": "a"}, {"id": "b"}]}
    return [
        {"id": "a", "speaker_id": "A", "source_start": 1., "source_end": 2.5,
         "timing_status": "full", "translation_unit": unit,
         "translated_text": "We are looking for a place that will shelter everyone"},
        {"id": "b", "speaker_id": "A", "source_start": 2.5, "source_end": 5.5,
         "timing_status": "full", "translation_unit": unit,
         "translated_text": "during the storm."},
    ]


def test_connected_phrase_redistribution_is_display_only_and_token_owned():
    from copy import deepcopy
    from nvidia_transcribe.subtitles import _redistribute_connected_display
    rows = _connected_pressure_rows()
    original_rows = deepcopy(rows)
    cfg = SubtitleConfig()
    cues = build_display_cues(rows)
    allocated = _redistribute_connected_display(cues, rows, cfg)
    assert rows == original_rows
    assert len(allocated) == len(cues) == 2
    assert allocated[0].text != cues[0].text
    assert " ".join(c.text for c in allocated) == " ".join(c.text for c in cues)
    assert [(c.raw_start, c.raw_end, c.start) for c in allocated] == [
        (c.raw_start, c.raw_end, c.start) for c in cues]
    assert all(len(c.text)/(c.raw_end-c.raw_start) <= cfg.target_cps+4 for c in allocated)
    for original in cues:
        segments = [s for c in allocated for s in c.display_text_segments
                    if s[0] == original.utterance_id]
        assert " ".join(s[3] for s in segments) == original.text
        assert segments[0][1] == 0
        assert segments[-1][2] == len(original.text.split())
        assert all(x[2] == y[1] for x, y in zip(segments, segments[1:]))
    displayed, overflow, missing = assign_subtitle_lanes(allocated)
    assert not overflow and not missing
    assert displayed[0].end <= displayed[1].start


@pytest.mark.parametrize("case", ["unrelated", "speaker", "sentence", "scene", "intervening",
                                  "uncertain", "no_gain"])
def test_connected_phrase_redistribution_declines_unsafe_or_unhelpful_cases(case):
    from nvidia_transcribe.subtitles import _redistribute_connected_display
    rows = _connected_pressure_rows()
    cuts = ()
    if case == "unrelated":
        rows[1] = {**rows[1], "translation_unit": None}
    elif case == "speaker":
        rows[1] = {**rows[1], "speaker_id": "B"}
    elif case == "sentence":
        rows[0] = {**rows[0], "translated_text": rows[0]["translated_text"] + "."}
    elif case == "scene":
        cuts = (2.5,)
    elif case == "intervening":
        rows.append({"id": "c", "speaker_id": "B", "source_start": 2.1,
                     "source_end": 2.8, "translated_text": "Wait."})
    elif case == "uncertain":
        rows[1] = {**rows[1], "speaker_uncertainty": True}
    elif case == "no_gain":
        rows[0] = {**rows[0], "translated_text": "We need a place"}
    cfg = SubtitleConfig()
    cues = build_display_cues(rows, config=cfg, scene_boundaries_s=cuts)
    assert _redistribute_connected_display(cues, rows, cfg, cuts) == cues



@pytest.mark.parametrize("span,count", [(6.49, 1), (6.5, 1), (6.51, 2), (11.92, 2), (13.0, 2)])
def test_temporal_fit_compact_two_clause_passage(span, count):
    row = {"id": "long", "speaker_id": "SPK_A", "source_start": 10.0,
           "source_end": 10.0 + span, "translated_text": "We must leave, but you should stay here."}
    cues = build_display_cues([row])
    assert len(cues) == count
    assert " ".join(c.text for c in cues) == row["translated_text"]
    assert cues[0].raw_start == row["source_start"]
    assert cues[-1].raw_end == row["source_end"]
    assert cues[-1].end == pytest.approx(row["source_end"], abs=.001)
    assert all(c.end - c.start <= 6.5 + 1e-9 for c in cues)
    assert all(c.source_intervals == [(10.0, 10.0 + span)] for c in cues)
    assert all("max_display_clamped" not in c.conflicts for c in cues)
    assert all("temporal_fit_unresolved" not in c.conflicts for c in cues)
    if count == 2:
        assert [c.text for c in cues] == ["We must leave,", "but you should stay here."]
        assert all(c.display_allocation_basis == "coarse_event_text_partition" for c in cues)
        assert cues[0].raw_end == cues[1].raw_start
        assert cues[0].end == cues[1].start


def test_temporal_fit_redistributes_overweight_existing_text_partition():
    from nvidia_transcribe.subtitles import _allocate_passage_dwell
    cfg = SubtitleConfig()
    chunks = ["A considerably longer independent passage with many words.", "Go now."]
    # Text already has two fragments. Unbounded proportional allocation
    # would overrun the first even though their aggregate capacity suffices.
    slots = _allocate_passage_dwell(chunks, 11.92, cfg)
    assert slots == pytest.approx([6.5, 5.42])
    assert sum(slots) == pytest.approx(11.92)
    # Ordinary already-feasible geometry is preserved.
    span = 5.0
    weights = [len(s) for s in chunks]
    floor = cfg.min_display_s
    expected = [floor + (span - 2 * floor) * w / sum(weights) for w in weights]
    assert _allocate_passage_dwell(chunks, span, cfg) == expected


def test_temporal_fit_multiple_meaningful_fragments_and_infeasible_capacity():
    text = "We must leave. You must stay. They will return."
    row = {"id": "long", "source_start": 0., "source_end": 19.5, "translated_text": text}
    cues = build_display_cues([row])
    assert [c.text for c in cues] == ["We must leave.", "You must stay.", "They will return."]
    assert [c.start for c in cues] == [0., 6.5, 13.]
    assert [c.end for c in cues] == [6.5, 13., 19.5]
    assert all(not c.conflicts for c in cues)
    # No repeated words, artificial timing evidence, or dwell relaxation if
    # even all meaningful boundaries cannot cover the coarse native span.
    row["source_end"] = 26.0
    impossible = build_display_cues([row])
    assert [c.text for c in impossible] == [c.text for c in cues]
    assert all("temporal_fit_unresolved" in c.conflicts for c in impossible)
    assert any("max_display_clamped" in c.conflicts for c in impossible)
    assert impossible[-1].raw_end == 26.0
    assert all(c.end - c.start <= 6.5 + 1e-9 for c in impossible)


@pytest.mark.parametrize("text", ["Wait!", "The king and the queen", "Go home now"])
def test_temporal_fit_sparse_text_not_artificially_repeated_or_fragmented(text):
    row = {"id": "sparse", "source_start": 1., "source_end": 18., "translated_text": text}
    [cue] = build_display_cues([row])
    assert cue.text == text
    assert cue.raw_end == 18.
    assert cue.end == pytest.approx(7.5)
    assert "temporal_fit_unresolved" in cue.conflicts
    assert "max_display_clamped" in cue.conflicts
    assert cue.display_allocation_basis is None


def test_temporal_fit_preserves_real_overlap_and_sequential_gap():
    rows = [
        {"id": "long", "speaker_id": "SPK_A", "source_start": 10., "source_end": 21.92,
         "translated_text": "We must leave, but you should stay here."},
        {"id": "overlap", "speaker_id": "SPK_B", "source_start": 16., "source_end": 18.,
         "translated_text": "Are you sure?"},
        {"id": "later", "speaker_id": "SPK_A", "source_start": 25., "source_end": 27.,
         "translated_text": "We have arrived."},
    ]
    cues = build_display_cues(rows)
    for allow in (True, False):
        displayed, overflow, unavailable = assign_subtitle_lanes(
            cues, max_lanes=3, allow_sequential_stacking=allow)
        assert not overflow and not unavailable
        long = [c for c in displayed if c.utterance_id == "long"]
        other = next(c for c in displayed if c.utterance_id == "overlap")
        later = next(c for c in displayed if c.utterance_id == "later")
        assert len(long) == 2 and long[0].end <= long[1].start
        assert long[-1].start < other.end and other.start < long[-1].end
        assert other.lane != long[-1].lane
        assert long[-1].end == pytest.approx(21.92)
        assert later.start == 25.


def test_temporal_fit_emitted_lineage_keeps_source_and_display_geometry_distinct(tmp_path):
    from copy import deepcopy
    row = {"id": "long", "speaker_id": "SPK_A", "source_start": 10., "source_end": 21.92,
           "source_text": "Original source", "machine_translated_text": "Primary MT",
           "translated_text": "We must leave, but you should stay here."}
    contract = {"source": {"duration_s": 21.92}, "utterances": [row]}
    frozen = deepcopy(contract)
    cfg = SubtitleConfig(ass_layout="standard")
    result = render_subtitles(contract, output_dir=tmp_path, episode_stem="temporal", config=cfg)
    assert contract == frozen
    for fmt, key in (("ass", "cue_lineage"), ("srt", "srt_cue_lineage")):
        lineage = result[key]
        assert len(lineage) == 2
        assert all(r["occurrence_id"] == "long" and r["disposition"] == "displayed" for r in lineage)
        assert all(r["actual_event_interval"] == [10., 21.92] for r in lineage)
        assert all(r["effective_event_interval"] == [10., 21.92] for r in lineage)
        assert all(r["display_allocation_basis"] == "coarse_event_text_partition" for r in lineage)
        assert " ".join(r["text"] for r in lineage) == row["translated_text"]
        assert lineage[0]["display_interval"][1] == lineage[1]["display_interval"][0]
        assert lineage[1]["display_interval"][1] == 21.92
        assert all(r["display_interval"][1] - r["display_interval"][0] <= 6.5 + 1e-9
                   for r in lineage)
        emitted = Path(result["outputs"][fmt]).read_text()
        assert "We must leave," in emitted and "but you should stay here." in emitted

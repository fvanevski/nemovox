"""Unit tests for #155 O3 recovery window ordering and unrecovered captioned lines."""
from __future__ import annotations

import pytest

from nvidia_transcribe import source_recovery as sr
from nvidia_transcribe import source_recovery_runtime as runtime
from test_source_recovery import independent, native, obs


def _recording(duration_s: float, utterances: list[dict]) -> dict:
    return {
        "source_language": "zh",
        "native_dialogue": {"decoded_duration_s": duration_s},
        "utterances": utterances,
    }


def _utt(idx: int, s: float, e: float, text: str = "台词测试内容") -> dict:
    return {"id": f"event-{idx:05d}", "source_start": s, "source_end": e, "source_text": text, "speaker_id": "S0"}


def _gap_nom(s: float, e: float, *, music_s: float = 0.0, singing_s: float = 0.0) -> dict:
    return {
        "kind": "speech_activity_outside_native_events",
        "start_s": s,
        "end_s": e,
        "music_overlap_s": music_s,
        "singing_overlap_s": singing_s,
    }


def test_captioned_gaps_placed_first_before_other_gaps():
    utts = [_utt(i, 100.0 + i * 10.0, 102.0 + i * 10.0) for i in range(6)]
    rec = _recording(600.0, utts)
    # 12 uncaptioned gaps + 3 captioned missed lines: captioned lines must take the first 3 windows!
    noms = [_gap_nom(200.0 + i * 10.0, 203.0 + i * 10.0) for i in range(12)]
    missed = [
        {"cue_id": "c1", "interval": [410.0, 411.0], "text": "来嘞"},
        {"cue_id": "c2", "interval": [430.0, 431.0], "text": "将军"},
        {"cue_id": "c3", "interval": [450.0, 451.0], "text": "杀"},
    ]
    report = {
        "investigation_nominations": noms,
        "source_track": {"missed_lines": missed, "nominations": [], "timing_differences": []},
    }
    windows, deferred = sr.windows(rec, report, overlaps=[], speech=[])
    selected_starts = [w["start_sample"] / sr.RATE for w in windows]
    # All 3 captioned missed lines must be selected first
    assert len(windows) == 3
    for m in missed:
        assert any(w["start_sample"] / sr.RATE <= m["interval"][0] and w["end_sample"] / sr.RATE >= m["interval"][1]
                   for w in windows)


def test_short_caption_keeps_its_identity_under_broad_detector_pressure():
    rec = _recording(180, [_utt(0, 2, 5)])
    track = {"missed_lines": [{"cue_id": "short", "interval": [32, 32.8], "text": "快走"}]}
    report = {"source_track": track, "investigation_nominations": [_gap_nom(10, 32.1), _gap_nom(32.7, 55)]}
    windows, _ = sr.windows(rec, report, overlaps=[], speech=[[32, 32.8]])
    [window] = windows
    assert [window["start_sample"] / sr.RATE, window["end_sample"] / sr.RATE] == [31, 33.8]
    assert window["reasons"][0] == {"kind": "captioned_gap", "native_ids": [],
                                    "interval": [32, 32.8], "cue_id": "short"}


def test_short_captions_share_existing_crops_and_respect_the_shared_budget():
    rec = _recording(250, [_utt(0, 2, 5)])
    missed = [{"cue_id": "shared", "interval": [5.1, 5.7], "text": "快走"}]
    missed.extend({"cue_id": str(i), "interval": [10 + 4 * i, 10.8 + 4 * i], "text": "快走"}
                  for i in range(sr.MAX_WINDOWS + 4))
    track = {"missed_lines": missed, "nominations": [
        {"event_id": "event-00000", "class": "lexical_difference", "differing_characters": 2}]}
    windows, deferred = sr.windows(rec, {"source_track": track}, [], [])
    first, *shared = windows
    assert [r["kind"] for r in first["reasons"]] == ["track", "captioned_gap"]
    assert first["reasons"][1]["cue_id"] == "shared"
    assert len(shared) == sr.MAX_WINDOWS
    assert sum(w["end_sample"] - w["start_sample"] for w in shared) <= sr.MAX_SECONDS * sr.RATE
    assert [r["cue_id"] for r in deferred] == [str(i) for i in range(sr.MAX_WINDOWS, sr.MAX_WINDOWS + 4)]


def _short_case(rec, *, text="快走", caption="快走", repeat=False, offset=False, speaker="S9", singing=False):
    track = {"alignment_sha256": "a" * 64,
             "missed_lines": [{"cue_id": "short", "interval": [7.2, 8], "text": caption}],
             **({"sung_passages": [[7.6, 45.0]]} if singing else {})}
    windows, _ = sr.windows(rec, {"source_track": track}, overlaps=[], speech=[])
    window, = windows
    observed = [obs("m1", text, 7, 8, speaker)]
    heard = [independent("w1", text, 7.3 if not offset else 8.05, 7.88 if not offset else 8.5)]
    if repeat:
        observed.append(obs("m2", text, 7.22, 7.95, speaker))
    return track, [{"window": window, "moss": observed, "independent": heard}]


def test_captioned_shout_uses_two_timed_observations_and_preserves_speaker_scope():
    rec = native()
    track, cases = _short_case(rec)
    outcomes = {}
    rows, decisions = sr.reconcile(rec, cases, [[7.4, 7.75]], [], track_block=track,
                                  caption_outcomes=outcomes)
    assert rows[0] == rec["utterances"][0]
    assert len(rows) == 2 and decisions[0]["kind"] == "uncovered_speech"
    added = rows[1]
    assert [added["source_start"], added["source_end"], added["source_text"]] == [7, 8, "快走"]
    lineage = added["source_lineage"]
    assert lineage["evidence"]["caption_cue_id"] == "short"
    assert lineage["evidence"]["caption_alignment_sha256"] == track["alignment_sha256"]
    assert lineage["evidence"]["independent_id"] == "w1"
    assert lineage["speaker_status"] == "unresolved_crop_local"
    assert added["speaker_id"] == "unknown-" + added["id"]
    assert outcomes["short"]["status"] == "recovered"
    assert sr.unrecovered_captioned_lines(track, rows) == []
    result = runtime.build_interpretation(rec, rows, decisions, acquisition={})
    runtime.validate_interpretation(result)


@pytest.mark.parametrize(("changes", "reason"), [
    ({"repeat": True}, "ambiguous_acoustic_occurrence"),
    ({"text": "快跑"}, "no_matching_acoustic_evidence"),
    ({"offset": True}, "no_matching_acoustic_evidence"),
    ({"speaker": None}, "no_matching_acoustic_evidence"),
    ({"singing": True}, "song_boundary"),
])
def test_captioned_gap_keeps_unresolved_occurrences_explicit(changes, reason):
    rec = native(duration=50)
    track, cases = _short_case(rec, **changes)
    outcomes = {}
    rows, decisions = sr.reconcile(rec, cases, [[7, 8]], [], track_block=track,
                                  caption_outcomes=outcomes)
    assert rows == rec["utterances"] and decisions == []
    assert sr.unrecovered_captioned_lines(track, rows, outcomes)[0]["reason"] == reason


def test_overlapping_retime_or_unrelated_insert_does_not_resolve_caption_gap():
    row = _utt(1, 7.3, 7.9, "快走")
    track = {"missed_lines": [{"cue_id": "short", "interval": [7, 8], "text": "快走"}]}
    for lineage in ({"kind": "corroborated_retiming"}, {"kind": "uncovered_speech"}):
        assert sr.unrecovered_captioned_lines(track, [{**row, "source_lineage": lineage}])[0]["cue_id"] == "short"


def test_ads_and_credits_never_displace_dialogue():
    utts = [_utt(i, 120.0 + i * 10.0, 122.0 + i * 10.0) for i in range(6)]
    rec = _recording(600.0, utts)
    # 12 story dialogue gaps + 2 high-scoring advertisement/credits gaps
    story_gaps = [_gap_nom(200.0 + i * 10.0, 202.0 + i * 10.0) for i in range(sr.MAX_WINDOWS)]
    ad_gap = _gap_nom(5.0, 9.5)       # length 4.5s (would score higher than 2.0s story gaps!)
    credits_gap = _gap_nom(560.0, 564.5)
    report = {"investigation_nominations": [ad_gap, credits_gap, *story_gaps]}
    non_story = [
        {"start_s": 0.0, "end_s": 30.0, "kind": "advertisement"},
        {"start_s": 550.0, "end_s": 595.0, "kind": "credits"},
    ]
    windows, deferred = sr.windows(rec, report, overlaps=[], speech=[], non_story_intervals=non_story)
    assert len(windows) == sr.MAX_WINDOWS
    # Neither ad_gap nor credits_gap displaced any of the 12 story gaps
    assert all(190.0 <= w["start_sample"] / sr.RATE <= 330.0 for w in windows)
    ns_deferred = {d.get("non_story_reason") for d in deferred}
    assert "advertisement" in ns_deferred and "credits" in ns_deferred


def test_without_captions_long_music_and_pre_story_separation_demoted():
    # Story dialogue runs 120s..480s; pre-story ad at 10s..14s and long music at 250s..255s
    utts = [_utt(i, 120.0 + i * 12.0, 122.0 + i * 12.0) for i in range(10)]
    rec = _recording(600.0, utts)
    story_gaps = [_gap_nom(300.0 + i * 10.0, 302.0 + i * 10.0) for i in range(sr.MAX_WINDOWS)]
    pre_story_gap = _gap_nom(10.0, 14.0)
    music_gap = _gap_nom(250.0, 255.0, music_s=4.5)
    report = {"investigation_nominations": [pre_story_gap, music_gap, *story_gaps]}

    windows, deferred = sr.windows(rec, report, overlaps=[], speech=[])
    assert len(windows) == sr.MAX_WINDOWS
    assert all(295.0 <= w["start_sample"] / sr.RATE <= 430.0 for w in windows)
    reasons = {d.get("non_story_reason") for d in deferred}
    assert "separated_pre_story" in reasons
    assert "long_music" in reasons


def test_without_captions_and_no_non_story_evidence_keeps_existing_order():
    # Short clip with no music and no story separation: higher-scoring gap still comes first
    utts = [_utt(0, 10.0, 12.0), _utt(1, 20.0, 22.0)]
    rec = _recording(60.0, utts)
    g_long = _gap_nom(30.0, 34.0)   # score ~4.0
    g_med = _gap_nom(40.0, 42.0)    # score ~2.0
    report = {"investigation_nominations": [g_med, g_long]}
    windows, deferred = sr.windows(rec, report, overlaps=[], speech=[])
    assert len(windows) == 2
    assert windows[0]["reasons"][0]["interval"] == [30.0, 34.0]
    assert windows[1]["reasons"][0]["interval"] == [40.0, 42.0]
    assert deferred == []


def test_unrecovered_captioned_lines_listed_without_inventing_speech():
    track_block = {
        "missed_lines": [
            {"cue_id": "c1", "interval": [120.0, 120.8], "text": "来嘞"},
            {"cue_id": "c2", "interval": [364.4, 365.0], "text": "爹"},
            {"cue_id": "c3", "interval": [465.4, 466.4], "text": "将军"},
        ]
    }
    # Audio recovery only recovered c1 (with source_lineage); c2 and c3 remain unrecovered
    rows = [
        {"id": "event-00001", "source_start": 10.0, "source_end": 12.0, "source_text": "原始台词"},
        {"id": "rec-00001", "source_start": 120.1, "source_end": 120.7, "source_text": "来嘞",
         "source_lineage": {"kind": "uncovered_speech", "evidence": {"caption_cue_id": "c1"}}},
    ]
    unrec = sr.unrecovered_captioned_lines(track_block, rows)
    assert [u["cue_id"] for u in unrec] == ["c2", "c3"]
    assert unrec[0] == {"cue_id": "c2", "interval": [364.4, 365.0], "caption_text": "爹", "status": "unrecovered"}
    assert unrec[1] == {"cue_id": "c3", "interval": [465.4, 466.4], "caption_text": "将军", "status": "unrecovered"}

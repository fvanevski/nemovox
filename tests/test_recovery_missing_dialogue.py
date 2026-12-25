"""Unit tests for #155 O3 recovery window ordering and unrecovered captioned lines."""
from __future__ import annotations

from nvidia_transcribe import source_recovery as sr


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
         "source_lineage": {"kind": "recovered_gap"}},
    ]
    unrec = sr.unrecovered_captioned_lines(track_block, rows)
    assert [u["cue_id"] for u in unrec] == ["c2", "c3"]
    assert unrec[0] == {"cue_id": "c2", "interval": [364.4, 365.0], "caption_text": "爹", "status": "unrecovered"}
    assert unrec[1] == {"cue_id": "c3", "interval": [465.4, 466.4], "caption_text": "将军", "status": "unrecovered"}

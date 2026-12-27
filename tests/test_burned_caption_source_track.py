"""Tests for #154 N4: burned-in captions as a source-track tier."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from nvidia_transcribe import recognition_hints, source_track
from nvidia_transcribe.burned_caption_reader import (
    ORIGIN,
    READER_NAME,
    READER_SCHEMA,
    TEXT_POLICY,
    burned_caption_cues,
)
from nvidia_transcribe.caption_context import CAPTION_FOCUS, CAPTION_QUESTION
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_evidence import ReviewEvidenceProvider
from nvidia_transcribe.subtitle_pipeline import _format_canonical_transcript


def no_clips(*args, **kwargs):
    pytest.fail("no event holds a same-sounding spelling of a hotword")


def _contract(utterances: list[dict], *, language: str = "zh") -> dict:
    return {
        "schema_version": "nemovox-recording/v1",
        "source_language": language,
        "source": {"content_sha256": "a" * 64, "duration_s": 120.0},
        "native_dialogue": {"decoded_duration_s": 120.0},
        "utterances": utterances,
    }


def _utt(idx: int, start: float, end: float, text: str, speaker: str = "S0") -> dict:
    return {
        "id": f"event-{idx:05d}",
        "source_start": start,
        "source_end": end,
        "source_text": text,
        "speaker_id": speaker,
    }


def _reader_result(captions: list[tuple[str, float, float, str]], *, output_dir: Path) -> dict:
    rows = []
    for cid, s, e, text in captions:
        rows.append({
            "id": cid,
            "origin": ORIGIN,
            "start_s": s,
            "end_s": e,
            "first_sample": int(s * 5),
            "end_sample": int(e * 5),
            "frames": [{"time_s": s, "crop_path": f"{cid}.png", "crop_sha256": "f" * 64, "box": [0.3, 0.85, 0.7, 0.91]}],
            "segment_kind": "dialogue_caption",
            "classification_reasons": ["matches_selected_dialogue_band"],
            "reading": {
                "text": text,
                "kind": "dialogue",
                "language": "zh",
                "script_match": True,
                "status": "admitted",
                "glyph_count_check": "within_range",
                "batch_index": 0,
                "sheet_sha256": "1" * 64,
                "response_sha256": "2" * 64,
            },
        })
    result = {
        "schema": READER_SCHEMA,
        "text_policy": TEXT_POLICY,
        "origin": ORIGIN,
        "status": "completed",
        "captions": rows,
        "admitted_dialogue_count": len(rows),
    }
    path = output_dir / READER_NAME
    path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return {**result, "path": READER_NAME, "sha256": digest(result)}


def _matching_utterances_and_captions():
    # 10 aligned events (meets MIN_ALIGNED_EVENTS=8 and high agreement)
    utts = [
        _utt(0, 1.0, 3.0, "徐霄将军回来了"),
        _utt(1, 4.0, 6.0, "老婆再撑一会儿"),        # lexical disagreement: 老婆 vs 老黄
        _utt(2, 7.0, 9.0, "马上就有酒有肉了"),
        _utt(3, 10.0, 12.0, "徐霄就在城外"),
        _utt(4, 13.0, 15.0, "在咱们北凉的地界儿"),
        _utt(5, 16.0, 18.0, "还没见过这样要饭的"),
        _utt(6, 19.0, 21.0, "徐霄大人请进"),
        _utt(7, 22.0, 24.0, "离阳硕果仅存的异姓王"),
        _utt(8, 25.0, 27.0, "在西北三州咱北凉王就是皇帝"),
        _utt(9, 28.0, 30.0, "末将愿立军令状"),
    ]
    caps = [
        ("c00001", 1.0, 3.0, "徐骁将军回来了"),        # same-reading name hint: 徐霄 -> 徐骁
        ("c00002", 4.0, 6.0, "老黄再撑一会儿"),        # lexical disagreement -> unresolved alternative
        ("c00003", 7.0, 9.0, "马上就有酒有肉了"),
        ("c00004", 10.0, 12.0, "徐骁就在城外"),
        ("c00005", 13.0, 15.0, "在咱们北凉的地界儿"),
        ("c00006", 16.0, 18.0, "还没见过这样要饭的"),
        ("c00007", 19.0, 21.0, "徐骁大人请进"),
        ("c00008", 22.0, 24.0, "离阳硕果仅存的异姓王"),
        ("c00009", 25.0, 27.0, "在西北三州咱北凉王就是皇帝"),
        ("c00010", 28.0, 30.0, "末将愿立军令状"),
        ("c00011", 35.0, 36.2, "来嘞"),                # missed spoken line (no ASR event)
    ]
    return utts, caps


def test_embedded_track_takes_precedence_and_acquires_no_burned_captions(tmp_path: Path):
    utts, caps = _matching_utterances_and_captions()
    first = _contract(utts)
    embedded_cues = [{"id": cid, "start": s, "end": e, "text": t, "card": False} for cid, s, e, t in caps]
    burned_called = []

    with (
        patch.object(recognition_hints, "source_tracks", return_value=[{"stream_index": 2, "codec": "subrip", "language_tag": "zh"}]),
        patch.object(recognition_hints, "read_track", return_value=embedded_cues),
    ):
        receipt = recognition_hints.plan(
            first,
            tmp_path / "ep.mkv",
            language="zh",
            series_identity=None,
            episode=None,
            burned_caption_provider=lambda fp: burned_called.append(fp) or None,
        )

    assert burned_called == []
    assert receipt["tiers"]["source_track"]["status"] == "admitted"
    assert receipt["tiers"]["source_track"].get("origin") != ORIGIN
    assert receipt["tier"] == "source_track"
    assert any(h["text"] == "徐骁" for h in receipt["hotwords"])


def test_agreement_below_limit_rejects_burned_captions(tmp_path: Path):
    utts, _ = _matching_utterances_and_captions()
    first = _contract(utts)
    unrelated_caps = [
        (f"c{i+1:05d}", float(i * 3 + 1), float(i * 3 + 3), f"完全不相关的台词第{i}句测试内容")
        for i in range(10)
    ]
    reader_rec = _reader_result(unrelated_caps, output_dir=tmp_path)

    with patch.object(recognition_hints, "source_tracks", return_value=[]):
        adopted, receipt, _ = recognition_hints.recognize(
            tmp_path / "ep.mp4",
            output_dir=tmp_path,
            policy="auto",
            language="zh",
            run_pass=lambda **kw: {"contract": first}, run_clips=no_clips,
            resume=False,
            first=first,
            first_dir=tmp_path / "asr",
            burned_caption_provider=lambda fp: reader_rec,
        )

    assert receipt is not None
    assert receipt["tiers"]["source_track"]["origin"] == ORIGIN
    assert receipt["tiers"]["source_track"]["status"] == "not_admitted"
    assert not (tmp_path / source_track.NAME).exists()
    assert "source_track_alignment" not in receipt
    assert adopted == first


def test_resume_rejects_a_burned_caption_plan_from_before_text_normalization(tmp_path: Path):
    utterances, _ = _matching_utterances_and_captions()
    first = _contract(utterances)
    plan_path = tmp_path / recognition_hints.PLAN_NAME
    plan_path.write_text(json.dumps({
        "schema": recognition_hints.SCHEMA,
        "first_pass_sha256": digest(first),
        "tiers": {"source_track": {"origin": ORIGIN, "status": "admitted"}},
        "hotwords": [{"text": "徐骁"}],
    }), encoding="utf-8")

    def unexpected_pass(**kwargs):
        pytest.fail("Stale burned-caption hotwords reached recognition")

    with pytest.raises(ValueError, match="Burned-caption text policy changed"):
        recognition_hints.recognize(
            tmp_path / "ep.mp4", output_dir=tmp_path, policy="auto", language="zh",
            run_pass=unexpected_pass, run_clips=unexpected_pass, resume=True, first=first, first_dir=tmp_path / "asr",
        )


def test_resume_reuses_current_burned_caption_plan_and_alignment(tmp_path: Path):
    utterances, _ = _matching_utterances_and_captions()
    first = _contract(utterances)
    captions = [
        (f"c{i:05d}", row["source_start"], row["source_end"], row["source_text"])
        for i, row in enumerate(utterances, 1)
    ]
    reader = _reader_result(captions, output_dir=tmp_path)
    inputs = dict(
        output_dir=tmp_path, policy="auto", language="zh", first=first,
        first_dir=tmp_path / "asr", run_pass=lambda **kw: {"contract": first}, run_clips=no_clips,
    )
    with patch.object(recognition_hints, "source_tracks", return_value=[]):
        recognition_hints.recognize(
            tmp_path / "ep.mp4", resume=False, burned_caption_provider=lambda fp: reader, **inputs,
        )
    alignment_path = tmp_path / source_track.NAME
    original_alignment = alignment_path.read_bytes()

    alignment_path.unlink()
    _, receipt, _ = recognition_hints.recognize(tmp_path / "ep.mp4", resume=True, **inputs)

    assert receipt["tiers"]["source_track"]["status"] == "admitted"
    assert alignment_path.read_bytes() == original_alignment


def test_one_caption_spanning_two_events_and_two_captions_within_one_event(tmp_path: Path):
    # Events 0 & 1 share one spanning caption; event 2 covers two captions; events 3..9 match 1:1
    utts = [
        _utt(0, 1.0, 2.2, "老黄", speaker="S0"),
        _utt(1, 2.3, 3.8, "再撑一会儿", speaker="S1"),
        _utt(2, 5.0, 8.5, "马上就有酒有肉了是嘞少爷", speaker="S0"),
        _utt(3, 10.0, 12.0, "在咱们北凉的地界儿"),
        _utt(4, 13.0, 15.0, "还没见过这样要饭的"),
        _utt(5, 16.0, 18.0, "这里坐镇的是人屠"),
        _utt(6, 19.0, 21.0, "离阳硕果仅存的异姓王"),
        _utt(7, 22.0, 24.0, "在西北三州咱北凉王就是皇帝"),
        _utt(8, 25.0, 27.0, "末将愿立军令状"),
        _utt(9, 28.0, 30.0, "只需给我一千兵马"),
    ]
    caps = [
        ("c00001", 1.0, 3.8, "老黄再撑一会儿"),           # 1 caption spanning 2 events
        ("c00002", 5.0, 6.8, "马上就有酒有肉了"),         # 2 captions within 1 event
        ("c00003", 6.9, 8.5, "是嘞少爷"),
        ("c00004", 10.0, 12.0, "在咱们北凉的地界儿"),
        ("c00005", 13.0, 15.0, "还没见过这样要饭的"),
        ("c00006", 16.0, 18.0, "这里坐镇的是人屠"),
        ("c00007", 19.0, 21.0, "离阳硕果仅存的异姓王"),
        ("c00008", 22.0, 24.0, "在西北三州咱北凉王就是皇帝"),
        ("c00009", 25.0, 27.0, "末将愿立军令状"),
        ("c00010", 28.0, 30.0, "只需给我一千兵马"),
    ]
    first = _contract(utts)
    reader_rec = _reader_result(caps, output_dir=tmp_path)

    with patch.object(recognition_hints, "source_tracks", return_value=[]):
        adopted, receipt, _ = recognition_hints.recognize(
            tmp_path / "ep.mp4",
            output_dir=tmp_path,
            policy="auto",
            language="zh",
            run_pass=lambda **kw: {"contract": first}, run_clips=no_clips,
            resume=False,
            first=first,
            first_dir=tmp_path / "asr",
            burned_caption_provider=lambda fp: reader_rec,
        )

    assert receipt["tiers"]["source_track"]["status"] == "admitted"
    assert receipt["tiers"]["source_track"]["origin"] == ORIGIN
    alignment = json.loads((tmp_path / source_track.NAME).read_text(encoding="utf-8"))
    assert alignment["track"]["origin"] == ORIGIN
    by_ev = {r["event_id"]: r for r in alignment["events"]}

    # 1 caption projected onto both events, preserving original speakers & timing
    assert by_ev["event-00000"]["cue_ids"] == ["c00001"]
    assert by_ev["event-00001"]["cue_ids"] == ["c00001"]
    assert by_ev["event-00000"]["track_text"] == "老黄"
    assert by_ev["event-00001"]["track_text"] == "再撑一会儿"
    assert adopted["utterances"][0]["speaker_id"] == "S0" and adopted["utterances"][0]["source_start"] == 1.0
    assert adopted["utterances"][1]["speaker_id"] == "S1" and adopted["utterances"][1]["source_start"] == 2.3

    # 2 captions combined onto the single event
    assert by_ev["event-00002"]["cue_ids"] == ["c00002", "c00003"]
    assert by_ev["event-00002"]["track_text"] == "马上就有酒有肉了是嘞少爷"


def test_review_answers_from_burned_captions_and_transcript_shows_unresolved_alternatives(tmp_path: Path):
    utts, caps = _matching_utterances_and_captions()
    first = _contract(utts)
    reader_rec = _reader_result(caps, output_dir=tmp_path)

    with patch.object(recognition_hints, "source_tracks", return_value=[]):
        # First pass only (no hinted re-run needed to test alignment/admit/review/transcript)
        receipt = recognition_hints.plan(
            first, tmp_path / "ep.mp4", language="zh", series_identity=None, episode=None,
            burned_caption_provider=lambda fp: reader_rec,
        )
        assert receipt["tiers"]["source_track"]["status"] == "admitted"
        assert any(h["text"] == "徐骁" for h in receipt["hotwords"])
        recognition_hints._align_admitted_track(
            first, tmp_path / "ep.mp4", receipt, tmp_path / recognition_hints.PLAN_NAME, tmp_path, "zh",
        )

    alignment = json.loads((tmp_path / source_track.NAME).read_text(encoding="utf-8"))
    assert alignment["track"]["origin"] == ORIGIN

    # 1. Missed line (c00011 at 35.0s) is recorded in alignment unmatched_cues
    assert any((c.get("id") or c.get("cue_id")) == "c00011" for c in alignment.get("unmatched_cues", []))

    # 2. Same-reading corrections admitted; lexical disagreement (老婆 vs 老黄) stays unresolved in exported transcript
    from nvidia_transcribe import source_assessment
    from nvidia_transcribe import source_recovery as source_recovery_policy
    block = source_assessment.nominate_track_differences(first, alignment, language="zh", activity=None)
    admitted_rows, decisions, dispositions = source_track.admit(
        first["utterances"], block, language="zh", independent=None, lineage_policy=source_recovery_policy.POLICY,
    )
    assert admitted_rows[0]["source_text"] == "徐骁将军回来了"
    assert admitted_rows[1]["source_text"] == "老婆再撑一会儿"  # lexical difference NOT overwritten
    block = {**block, "admission_policy": source_track.ADMISSION_POLICY, "dispositions": dispositions}
    unresolved = source_track.unresolved_alternatives(first["utterances"], admitted_rows, block, "zh")
    assert any(u["event_ids"] == ["event-00001"] and u["track_alternative"] == "老黄再撑一会儿" for u in unresolved)
    exported = _format_canonical_transcript(admitted_rows, {"source_track": {"unresolved_alternatives": unresolved}})
    assert "⟦track: 老黄再撑一会儿⟧" in exported

    # 3. ReviewEvidenceProvider answers CAPTION_FOCUS from burned-caption alignment with ZERO visual requests
    provider = ReviewEvidenceProvider(
        media_path=None,
        contract=first,
        lifecycle=None,
        review_resource=None,
        visual_resource=None,
        acoustic_resource=None,
        review_client=None,
        source_track=alignment,
    )
    req = {"kind": "visual", "reference_id": "event-00001", "question": CAPTION_QUESTION, "focus": CAPTION_FOCUS}
    obs = provider.collect("event-00001", req)
    assert obs["status"] == "observed"
    assert obs["kind"] == "source_track"
    assert obs["visible_text"][0]["literal_text"] == "老黄再撑一会儿"
    assert obs["visible_text"][0]["origin"] == ORIGIN
    assert provider.telemetry["track_literal_answers"] == 1
    assert provider.telemetry["visual_attempts"] == 0


def test_behaviour_without_captions_unchanged(tmp_path: Path):
    utts, _ = _matching_utterances_and_captions()
    first = _contract(utts)

    with patch.object(recognition_hints, "source_tracks", return_value=[]):
        adopted_none, receipt_none, _ = recognition_hints.recognize(
            tmp_path / "ep.mp4",
            output_dir=tmp_path / "with_provider",
            policy="auto",
            language="zh",
            run_pass=lambda **kw: {"contract": first}, run_clips=no_clips,
            resume=False,
            first=first,
            first_dir=tmp_path / "asr",
            burned_caption_provider=lambda fp: None,
        )
        adopted_base, receipt_base, _ = recognition_hints.recognize(
            tmp_path / "ep.mp4",
            output_dir=tmp_path / "without_provider",
            policy="auto",
            language="zh",
            run_pass=lambda **kw: {"contract": first}, run_clips=no_clips,
            resume=False,
            first=first,
            first_dir=tmp_path / "asr",
            burned_caption_provider=None,
        )

    assert adopted_none == adopted_base == first
    assert receipt_none == receipt_base
    assert not (tmp_path / "with_provider" / source_track.NAME).exists()


def test_burned_caption_cues_filters_non_dialogue_and_unadmitted():
    cues = burned_caption_cues({
        "captions": [
            {"id": "c1", "start_s": 1.0, "end_s": 2.0, "segment_kind": "dialogue_caption",
             "frames": [], "reading": {"status": "admitted", "text": "老黄"}},
            {"id": "c2", "start_s": 3.0, "end_s": 5.0, "segment_kind": "card",
             "frames": [], "reading": {"status": "admitted", "text": "两个月后"}},
            {"id": "c3", "start_s": 6.0, "end_s": 8.0, "segment_kind": "dialogue_caption",
             "frames": [], "reading": {"status": "failed", "text": ""}},
        ]
    })
    assert [c["id"] for c in cues] == ["c1"]
    assert cues[0]["origin"] == ORIGIN
    assert cues[0]["card"] is False


def test_burned_caption_cues_coalesces_adjacent_duplicates_and_preserves_same_reading_alignment():
    # Consecutive identical captions separated by <= 0.6s flicker merge into one cue;
    # a later repeat > 0.6s away remains a separate cue.
    cues = burned_caption_cues({
        "captions": [
            {"id": "c1", "start_s": 10.0, "end_s": 10.8, "segment_kind": "dialogue_caption",
             "frames": [{"time_s": 10.2}], "reading": {"status": "admitted", "text": "这里的磨刀石"}},
            {"id": "c2", "start_s": 11.2, "end_s": 12.0, "segment_kind": "dialogue_caption",
             "frames": [{"time_s": 11.4}], "reading": {"status": "admitted", "text": "这里 的 磨刀石"}},
            {"id": "c3", "start_s": 15.0, "end_s": 16.0, "segment_kind": "dialogue_caption",
             "frames": [{"time_s": 15.4}], "reading": {"status": "admitted", "text": "这里的磨刀石"}},
        ]
    })
    assert len(cues) == 2
    assert cues[0]["id"] == "c1"
    assert cues[0]["start"] == 10.0 and cues[0]["end"] == 12.0
    assert len(cues[0]["frames"]) == 2
    assert cues[1]["id"] == "c3" and cues[1]["start"] == 15.0

    # Without duplicate concatenation, homophone ASR aligns cleanly as same_reading_difference.
    utts = [{"id": "event-00000", "source_start": 10.0, "source_end": 12.0, "source_text": "这里的魔刀石"}]
    aligned = source_track.align(utts, cues[:1], "zh")
    ev = aligned["events"][0]
    assert ev["class"] == "same_reading_difference"
    assert ev.get("association") != "uncertain"
    assert ev["track_text"] == "这里的磨刀石"

    # Exact 0.6s IEEE 754 boundary (1.2 -> 1.8 where 1.2 + 0.6 == 1.7999999999999998) coalesces,
    # while MAX_CAPTION_DURATION_S (8.0s) still splits a longer chain and deduplicates/sorts frames.
    edge_cues = burned_caption_cues({
        "captions": [
            {"id": "e2", "start_s": 1.8, "end_s": 5.0, "segment_kind": "dialogue_caption",
             "frames": [{"time_s": 2.0}, {"time_s": 1.0}], "reading": {"status": "admitted", "text": "快走"}},
            {"id": "e1", "start_s": 0.4, "end_s": 1.2, "segment_kind": "dialogue_caption",
             "frames": [{"time_s": 1.0}], "reading": {"status": "admitted", "text": "快走"}},
            {"id": "e3", "start_s": 5.2, "end_s": 9.0, "segment_kind": "dialogue_caption",
             "frames": [{"time_s": 6.0}], "reading": {"status": "admitted", "text": "快走"}},
        ]
    })
    assert len(edge_cues) == 2
    assert edge_cues[0]["id"] == "e1" and edge_cues[0]["start"] == 0.4 and edge_cues[0]["end"] == 5.0
    assert edge_cues[0]["frames"] == [{"time_s": 1.0}, {"time_s": 2.0}]
    assert edge_cues[1]["id"] == "e3" and edge_cues[1]["start"] == 5.2


def test_w1_w2_w3_end_to_end_reader_coalesce_and_dialogue_over_song_admission(tmp_path):
    from nvidia_transcribe import source_assessment
    from nvidia_transcribe.burned_caption_reader import _strip_reader_wrappers
    from nvidia_transcribe.moss_recording import build_native_recording

    # W1: [unreadable] wrapper stripped cleanly when valid zh follows.
    cleaned = _strip_reader_wrappers("[unreadable] 这里的磨刀石", kind="dialogue", lang="zh", rep_lang="zh")
    assert cleaned == "这里的磨刀石"

    # W2: Adjacent duplicate segments with <= 0.6s gap coalesce into one clean cue.
    cues = burned_caption_cues({
        "captions": [
            {"id": "c1", "start_s": 50.0, "end_s": 51.0, "segment_kind": "dialogue_caption",
             "frames": [{"time_s": 50.5}], "reading": {"status": "admitted", "text": cleaned}},
            {"id": "c2", "start_s": 51.4, "end_s": 52.0, "segment_kind": "dialogue_caption",
             "frames": [{"time_s": 51.6}], "reading": {"status": "admitted", "text": "这里 的 磨刀石"}},
        ]
    })
    assert len(cues) == 1 and cues[0]["start"] == 50.0 and cues[0]["end"] == 52.0

    # W3: Event spoken over a >=30s sustained sung passage stays nominated and same-reading admitted.
    gen = {"text": "[50][S01]这里的魔刀石[52]", "generated_tokens": 50, "max_new_tokens": 4096,
           "prompt_len": 100, "max_input_tokens": 131072, "device": "cuda:0", "dtype": "torch.bfloat16"}
    contract = build_native_recording({"path": "ep.wav"}, "zh", {"model": "local"}, gen, 100.0, "audio")
    alignment = source_track.align(contract["utterances"], cues, "zh")
    alignment.update(recording_sha256=digest(contract), track={"origin": ORIGIN})
    activity = {
        "audio_sha256": "audio",
        "event_intervals": {"speech": [[50.0, 52.0]], "music": [[40.0, 85.0]], "singing": [[40.0, 80.0]]},
    }
    block = source_assessment.nominate_track_differences(contract, alignment, language="zh", activity=activity)
    assert [n["event_id"] for n in block["nominations"]] == ["event-00000"]
    assert block["excluded"]["singing"] == 0
    rows, decisions, _ = source_track.admit(
        contract["utterances"], block, language="zh", independent=None, lineage_policy="test/v1"
    )
    assert len(decisions) == 1
    assert rows[0]["source_text"] == "这里的磨刀石"

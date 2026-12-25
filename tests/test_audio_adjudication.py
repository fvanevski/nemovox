"""Unit tests for #155 O2 independent audio verdicts for disputed lines."""
from __future__ import annotations

import json
from pathlib import Path

from nvidia_transcribe import source_assessment, source_recovery, source_track
from nvidia_transcribe.audio_adjudication import (
    ADJUDICATION_SCHEMA,
    CHECKPOINT_SCHEMA,
    adjudicate_disputed_lines,
    compute_verdict,
    neighbor_crop_window,
    rank_disputed_nominations,
)


def _row(idx: int, start: float, end: float, text: str, speaker: str = "S0") -> dict:
    return {
        "id": f"event-{idx:05d}",
        "source_start": start,
        "source_end": end,
        "source_text": text,
        "speaker_id": speaker,
    }


def test_compute_verdict_agree_disagree_and_empty():
    # Both agree -> supports_caption
    v_cap = compute_verdict("老黄再撑一会儿", "老黄再撑一会儿",
                            asr_text="老婆再撑一会儿", caption_text="老黄再撑一会儿", language="zh")
    assert v_cap["verdict"] == "supports_caption"
    assert v_cap["recognizer_agreement"] == "agree"

    # Both agree -> supports_recognition
    v_orig = compute_verdict("老婆再撑一会儿", "老婆再撑一会儿",
                             asr_text="老婆再撑一会儿", caption_text="老黄再撑一会儿", language="zh")
    assert v_orig["verdict"] == "supports_recognition"
    assert v_orig["recognizer_agreement"] == "agree"

    # Disagree: independent Whisper supports caption, MOSS repeats first pass -> supports_caption
    v_dis1 = compute_verdict("老黄再撑一会儿", "老婆再撑一会儿",
                             asr_text="老婆再撑一会儿", caption_text="老黄再撑一会儿", language="zh")
    assert v_dis1["verdict"] == "supports_caption"
    assert v_dis1["recognizer_agreement"] == "disagree"

    # Disagree: MOSS supports caption, independent Whisper supports original -> supports_recognition
    v_dis2 = compute_verdict("老婆再撑一会儿", "老黄再撑一会儿",
                             asr_text="老婆再撑一会儿", caption_text="老黄再撑一会儿", language="zh")
    assert v_dis2["verdict"] == "supports_recognition"
    assert v_dis2["recognizer_agreement"] == "disagree"

    # Independent Whisper empty while MOSS returns caption -> undecided (MOSS alone is never independent)
    v_w_empty = compute_verdict("", "老黄再撑一会儿",
                                asr_text="老婆再撑一会儿", caption_text="老黄再撑一会儿", language="zh")
    assert v_w_empty["verdict"] == "undecided"
    assert v_w_empty["recognizer_agreement"] == "independent_empty"

    # Both empty -> undecided
    v_empty = compute_verdict("", "", asr_text="老婆再撑一会儿", caption_text="老黄再撑一会儿", language="zh")
    assert v_empty["verdict"] == "undecided"
    assert v_empty["recognizer_agreement"] == "both_empty"


def test_crop_outside_media_is_skipped_as_undecided(tmp_path: Path):
    rows = [
        _row(0, -1.0, 1.0, "老婆再撑一会儿"),      # negative start
        _row(1, 95.0, 105.0, "免生"),             # extends past 100s media
        _row(2, 120.0, 122.0, "打败仗了"),         # wholly past media
    ]
    block = {
        "alignment_sha256": "a" * 64,
        "nominations": [
            {"event_id": "event-00000", "class": "lexical_difference", "track_text": "老黄再撑一会儿"},
            {"event_id": "event-00001", "class": "lexical_difference", "track_text": "免礼"},
            {"event_id": "event-00002", "class": "lexical_difference", "track_text": "大胜归来"},
        ],
    }
    called = []
    res = adjudicate_disputed_lines(
        rows, block, language="zh", duration_s=100.0, media_sha256="b" * 64,
        checkpoint_path=tmp_path / "ckpt.json",
        acquire_crop=lambda item: called.append(item) or {},
        max_windows=5,
    )
    assert called == []
    assert res["counts"]["undecided"] == 3
    assert all(v["reason"] == "crop_outside_media" for v in res["verdicts"])
    assert neighbor_crop_window(rows, 0, 100.0) == (None, "crop_outside_media")


def test_resume_reuses_received_and_never_replays_unknown_attempts(tmp_path: Path):
    rows = [
        _row(0, 5.0, 7.0, "老婆再撑一会儿"),
        _row(1, 15.0, 17.0, "破了此人即可"),
        _row(2, 25.0, 27.0, "免生不必多礼"),
    ]
    block = {
        "alignment_sha256": "c" * 64,
        "nominations": [
            {"event_id": "event-00000", "class": "lexical_difference", "track_text": "老黄再撑一会儿"},
            {"event_id": "event-00001", "class": "lexical_difference", "track_text": "破了此阵即可"},
            {"event_id": "event-00002", "class": "lexical_difference", "track_text": "免礼不必多礼"},
        ],
    }
    ckpt = tmp_path / "ckpt.json"
    calls_1 = []

    def acquire_1(item):
        calls_1.append(item["event_id"])
        if item["event_id"] == "event-00001":
            raise RuntimeError("worker crashed mid-crop")
        return {
            "whisper_segments": [{"source_text": item["caption_text"],
                                  "source_start": item["source_start"], "source_end": item["source_end"]}],
            "moss_text": item["caption_text"],
            "crop_sha256": "d" * 64,
        }

    r1 = adjudicate_disputed_lines(
        rows, block, language="zh", duration_s=60.0, media_sha256="e" * 64,
        checkpoint_path=ckpt, acquire_crop=acquire_1, max_windows=5, resume=True,
    )
    assert r1["schema"] == ADJUDICATION_SCHEMA
    assert r1["acquired_count"] == 2
    assert r1["unknown_attempt_count"] == 1
    saved = json.loads(ckpt.read_text(encoding="utf-8"))
    assert saved["schema"] == CHECKPOINT_SCHEMA
    assert saved["entries"]["event-00001"]["status"] == "pending"

    # Resume with same binding: reuses 0 and 2, NEVER replays pending event-00001
    calls_2 = []
    r2 = adjudicate_disputed_lines(
        rows, block, language="zh", duration_s=60.0, media_sha256="e" * 64,
        checkpoint_path=ckpt,
        acquire_crop=lambda item: calls_2.append(item["event_id"]) or {},
        max_windows=5, resume=True,
    )
    assert calls_2 == []
    assert r2["reused_count"] == 2
    assert r2["acquired_count"] == 0
    assert r2["unknown_attempt_count"] == 1
    by_id = {v["event_id"]: v for v in r2["verdicts"]}
    assert by_id["event-00000"]["verdict"] == "supports_caption"
    assert by_id["event-00001"]["verdict"] == "undecided"
    assert by_id["event-00001"]["reason"] == "unresolved_prior_attempt"
    assert by_id["event-00002"]["verdict"] == "supports_caption"


def test_only_supports_caption_changes_canonical_source_and_ranking_respects_budget(tmp_path: Path):
    rows = [
        _row(0, 2.0, 4.5, "徐霄将军回来了", speaker="S0"),      # homophone -> excluded from audio
        _row(1, 10.0, 12.5, "老婆再撑一会儿", speaker="S0"),    # near_sound -> supports_caption -> admitted!
        _row(2, 20.0, 22.5, "破了此人即可", speaker="S1"),      # different_words -> supports_recognition -> kept!
        _row(3, 30.0, 32.5, "免生不必多礼", speaker="S0"),      # near_sound -> undecided -> kept + alternative!
    ]
    cues = [
        {"id": "c0", "start": 2.0, "end": 4.5, "text": "徐骁将军回来了", "card": False},
        {"id": "c1", "start": 10.0, "end": 12.5, "text": "老黄再撑一会儿", "card": False},
        {"id": "c2", "start": 20.0, "end": 22.5, "text": "破了此阵即可", "card": False},
        {"id": "c3", "start": 30.0, "end": 32.5, "text": "免礼不必多礼", "card": False},
    ]
    contract = {
        "source_language": "zh",
        "source": {"content_sha256": "1" * 64, "duration_s": 60.0},
        "native_dialogue": {"decoded_duration_s": 60.0},
        "utterances": rows,
    }
    from nvidia_transcribe.recording_context import digest
    alignment = source_track.align(rows, cues, "zh")
    alignment["recording_sha256"] = digest(contract)
    block = source_assessment.nominate_track_differences(contract, alignment, language="zh", activity=None)

    # Budget=2: excludes homophone (event-00000), selects top 2 by meaning impact, defers 3rd
    sel, defd = rank_disputed_nominations(rows, block, language="zh", duration_s=60.0, max_windows=2)
    assert len(sel) == 2
    assert all(s["event_id"] != "event-00000" for s in sel)
    assert any(d["event_id"] == "event-00000" and d["reason"] == "homophone_excluded_from_audio" for d in defd)
    assert any(d["reason"] == "shared_window_budget" for d in defd)

    # Full budget=4: test verdicts -> source_track.admit -> unresolved_alternatives
    def acquire(item):
        uid = item["event_id"]
        if uid == "event-00001":
            txt = "老黄再撑一会儿"  # supports caption
        elif uid == "event-00002":
            txt = "破了此人即可"    # supports original recognition
        else:
            txt = ""                # empty -> undecided
        segs = ([{"source_text": txt, "source_start": item["source_start"], "source_end": item["source_end"]}]
                if txt else [])
        return {"whisper_segments": segs, "moss_text": txt, "crop_sha256": "3" * 64}

    adj = adjudicate_disputed_lines(
        rows, block, language="zh", duration_s=60.0, media_sha256="1" * 64,
        checkpoint_path=tmp_path / "ckpt.json", acquire_crop=acquire, max_windows=4,
    )
    assert adj["counts"] == {"supports_caption": 1, "supports_recognition": 1, "undecided": 1}

    admitted_rows, decisions, dispositions = source_track.admit(
        rows, block, language="zh", independent=adj["admitted_independent_segments"],
        lineage_policy=source_recovery.POLICY,
    )
    # event-00000: same-reading admitted without audio; event-00001: admitted via supports_caption!
    assert admitted_rows[0]["source_text"] == "徐骁将军回来了"
    assert admitted_rows[1]["source_text"] == "老黄再撑一会儿"
    assert admitted_rows[1]["source_start"] == 10.0 and admitted_rows[1]["speaker_id"] == "S0"
    # event-00002 (supports_recognition) and event-00003 (undecided) stay unchanged & in unresolved_alternatives
    assert admitted_rows[2]["source_text"] == "破了此人即可"
    assert admitted_rows[3]["source_text"] == "免生不必多礼"
    block_out = {**block, "admission_policy": source_track.ADMISSION_POLICY, "dispositions": dispositions}
    unresolved = source_track.unresolved_alternatives(rows, admitted_rows, block_out, "zh")
    unres_ids = {u["event_ids"][0] for u in unresolved}
    assert "event-00002" in unres_ids and "event-00003" in unres_ids
    assert "event-00001" not in unres_ids


def test_t3_reuses_compatible_decisive_evidence_and_rejects_mismatched_binding(tmp_path):
    rows = [
        {"id": "event-00001", "speaker_id": "S01", "source_start": 5.0, "source_end": 7.0, "source_text": "印性很烈"},
    ]
    track_block = {
        "alignment_sha256": "align-t3",
        "nominations": [{"event_id": "event-00001", "track_text": "阴险狠毒", "class": "lexical_difference"}],
    }
    existing = [{
        "case_id": "crop-001",
        "crop_window_s": [4.0, 8.0],
        "crop_sha256": "sha-crop-1",
        "model_binding": {"model": "whisper-v3"},
        "whisper_segments": [{"source_start": 5.1, "source_end": 6.9, "source_text": "阴险狠毒"}],
        "moss_text": "印性很烈",
    }]
    calls = []

    def acquire(item):
        calls.append(item["event_id"])
        return {"whisper_segments": [{"source_start": 5.1, "source_end": 6.9, "source_text": "阴险狠毒"}],
                "moss_text": None, "crop_sha256": "sha-new"}

    # Exact model_binding match reuses existing decisive observation without acquiring.
    res = adjudicate_disputed_lines(
        rows, track_block, language="zh", duration_s=20.0, media_sha256="m1",
        checkpoint_path=tmp_path / "ckpt1.json", acquire_crop=acquire,
        max_windows=4, model_binding={"model": "whisper-v3"}, existing_observations=existing,
    )
    assert calls == []
    assert res["reused_existing_count"] == 1
    assert res["acquired_count"] == 0
    assert res["disposition_counts"]["reused_existing_evidence"] == 1
    assert res["verdicts"][0]["verdict"] == "supports_caption"
    assert res["verdicts"][0]["disposition"] == "reused_existing_evidence"

    # Different model_binding must NOT reuse existing observation.
    res2 = adjudicate_disputed_lines(
        rows, track_block, language="zh", duration_s=20.0, media_sha256="m1",
        checkpoint_path=tmp_path / "ckpt2.json", acquire_crop=acquire,
        max_windows=4, model_binding={"model": "whisper-other"}, existing_observations=existing,
    )
    assert calls == ["event-00001"]
    assert res2["reused_existing_count"] == 0
    assert res2["acquired_count"] == 1
    assert res2["disposition_counts"]["bounded_followup"] == 1

    # model_binding=None must also NOT reuse existing observations.
    calls.clear()
    res3 = adjudicate_disputed_lines(
        rows, track_block, language="zh", duration_s=20.0, media_sha256="m1",
        checkpoint_path=tmp_path / "ckpt3.json", acquire_crop=acquire,
        max_windows=4, model_binding=None, existing_observations=existing,
    )
    assert calls == ["event-00001"]
    assert res3["reused_existing_count"] == 0
    assert res3["acquired_count"] == 1


def test_t3_geometry_gating_prevents_unconditional_requery_and_emits_all_dispositions(tmp_path):
    rows = [
        # Neighbor before event-00002 to give event-00002 a wide alternate neighbor crop [1.0, 9.5].
        {"id": "event-00001", "speaker_id": "S01", "source_start": 1.0, "source_end": 4.0, "source_text": "前一句"},
        # Undecided in narrow track window [5.0, 7.0], but neighbor crop [1.0, 9.5] differs -> bounded_followup.
        {"id": "event-00002", "speaker_id": "S01", "source_start": 5.0, "source_end": 7.0, "source_text": "印性很烈"},
        {"id": "event-00003", "speaker_id": "S01", "source_start": 8.0, "source_end": 9.5, "source_text": "后一句"},
        # Undecided in existing window [19.0, 23.0] which already matches neighbor crop [19.5, 22.5] -> no_useful_further_check.
        {"id": "event-00004", "speaker_id": "S01", "source_start": 20.0, "source_end": 22.0, "source_text": "天气很好"},
        # Homophone -> no_useful_further_check.
        {"id": "event-00005", "speaker_id": "S01", "source_start": 30.0, "source_end": 32.0, "source_text": "魔音"},
        # Eligible alternate geometry but budget=1 exhausted -> deferred_budget.
        {"id": "event-00006", "speaker_id": "S01", "source_start": 40.0, "source_end": 42.0, "source_text": "快走"},
        # Outside media -> unavailable.
        {"id": "event-00007", "speaker_id": "S01", "source_start": 55.0, "source_end": 60.0, "source_text": "越界台词"},
    ]
    track_block = {
        "alignment_sha256": "align-t3-all",
        "nominations": [
            {"event_id": "event-00002", "track_text": "阴险狠毒令人防不胜防", "class": "lexical_difference"},
            {"event_id": "event-00004", "track_text": "大海很深", "class": "lexical_difference"},
            {"event_id": "event-00005", "track_text": "魔音", "class": "same_reading_difference"},
            {"event_id": "event-00006", "track_text": "停下", "class": "lexical_difference"},
            {"event_id": "event-00007", "track_text": "另一句话", "class": "lexical_difference"},
        ],
    }
    binding = {"model": "whisper-v3"}
    existing = [
        {
            "case_id": "crop-e2",
            "crop_window_s": [4.5, 7.5],
            "crop_sha256": "sha-e2",
            "model_binding": binding,
            "whisper_segments": [{"source_start": 5.1, "source_end": 6.9, "source_text": "无关噪声"}],
        },
        {
            "case_id": "crop-e4",
            "crop_window_s": [15.2, 26.8],
            "crop_sha256": "sha-e4",
            "model_binding": binding,
            "whisper_segments": [{"source_start": 20.1, "source_end": 21.9, "source_text": "无关噪声"}],
        },
    ]
    calls = []

    def acquire(item):
        calls.append(item["event_id"])
        return {"whisper_segments": [{"source_start": 5.1, "source_end": 6.9, "source_text": "阴险狠毒令人防不胜防"}],
                "moss_text": None, "crop_sha256": "sha-followup"}

    res = adjudicate_disputed_lines(
        rows, track_block, language="zh", duration_s=50.0, media_sha256="m2",
        checkpoint_path=tmp_path / "ckpt.json", acquire_crop=acquire,
        max_windows=1, model_binding=binding, existing_observations=existing,
    )
    assert calls == ["event-00002"]
    by_id = {d["event_id"]: d for d in res["dispositions"]}
    assert by_id["event-00002"]["disposition"] == "bounded_followup"
    assert by_id["event-00004"]["disposition"] == "no_useful_further_check"
    assert by_id["event-00004"]["reason"] == "same_geometry_already_undecided"
    assert by_id["event-00005"]["disposition"] == "no_useful_further_check"
    assert by_id["event-00005"]["reason"] == "homophone_excluded_from_audio"
    assert by_id["event-00006"]["disposition"] == "deferred_budget"
    assert by_id["event-00007"]["disposition"] == "unavailable"
    assert res["disposition_counts"] == {
        "reused_existing_evidence": 0,
        "no_useful_further_check": 2,
        "deferred_budget": 1,
        "unavailable": 1,
        "bounded_followup": 1,
    }


def test_t3_zero_budget_preserves_164_cap_while_reusing_decisive_evidence(tmp_path):
    rows = [
        {"id": "event-00001", "speaker_id": "S01", "source_start": 2.0, "source_end": 4.0, "source_text": "印性很烈"},
        {"id": "event-00002", "speaker_id": "S01", "source_start": 10.0, "source_end": 12.0, "source_text": "快走"},
    ]
    track_block = {
        "alignment_sha256": "align-zero",
        "nominations": [
            {"event_id": "event-00001", "track_text": "阴险狠毒", "class": "lexical_difference"},
            {"event_id": "event-00002", "track_text": "停下", "class": "lexical_difference"},
        ],
    }
    binding = {"model": "whisper-v3"}
    existing = [{
        "case_id": "crop-e1",
        "crop_window_s": [1.0, 5.0],
        "crop_sha256": "sha-e1",
        "model_binding": binding,
        "whisper_segments": [{"source_start": 2.1, "source_end": 3.9, "source_text": "阴险狠毒"}],
    }]

    res = adjudicate_disputed_lines(
        rows, track_block, language="zh", duration_s=20.0, media_sha256="m3",
        checkpoint_path=tmp_path / "ckpt.json",
        acquire_crop=lambda item: pytest.fail("zero budget must not acquire"),
        max_windows=0, model_binding=binding, existing_observations=existing,
    )
    assert res["acquired_count"] == 0
    assert res["selected_count"] == 0
    assert res["reused_existing_count"] == 1
    by_id = {d["event_id"]: d for d in res["dispositions"]}
    assert by_id["event-00001"]["disposition"] == "reused_existing_evidence"
    assert by_id["event-00002"]["disposition"] == "deferred_budget"

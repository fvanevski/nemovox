"""Unit tests for #154 N3 owned Qwen4 burned-in caption reader with checkpoints and receipts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from nvidia_transcribe.burned_caption_detection import DETECTION_SCHEMA
from nvidia_transcribe.burned_caption_reader import (
    CHECKPOINT_SCHEMA,
    ORIGIN,
    READER_SCHEMA,
    _extract_band_runs,
    burned_caption_cues,
    read_burned_captions,
)
from nvidia_transcribe.ninfer_messages_client import RequestNotSent, VerifiedNativeError
from nvidia_transcribe.reasoning_uses import ReasoningUses


def _make_crop(root: Path, name: str, *, pattern: int = 0) -> tuple[str, str]:
    img = np.full((32, 160), 20, dtype=np.uint8)
    # Draw crisp glyph-like strokes so _band_text_mask has non-zero support
    for col in range(12 + pattern * 3, 148, 12):
        img[6:26, col:col + 3] = 235
        img[14:17, col:col + 7] = 235
    ok, enc = cv2.imencode(".png", img)
    assert ok
    data = enc.tobytes()
    (root / name).write_bytes(data)
    return name, hashlib.sha256(data).hexdigest()


def _detection() -> dict:
    return {
        "schema": DETECTION_SCHEMA,
        "source_language": "zh",
        "decision": "present",
        "selected_band": {"box": [0.20, 0.84, 0.80, 0.92]},
        "rejected_bands": [],
    }


def _make_segments(root: Path, specs: list[tuple[str, int, int, int, str]]) -> list[dict]:
    segs = []
    for sid, first, end, pattern, pgroup in specs:
        cname, sha = _make_crop(root, f"{sid}.png", pattern=pattern)
        segs.append({
            "id": sid,
            "first_sample": first,
            "end_sample": end,
            "start_s": round(first / 5, 3),
            "end_s": round(end / 5, 3),
            "frame_time_s": round(first / 5, 3),
            "box": [0.30, 0.85, 0.70, 0.91],
            "glyph_range": [2, 12],
            "pixel_group": pgroup,
            "crop_path": cname,
            "crop_sha256": sha,
        })
    return segs


class _StubClient:
    def __init__(self, answers: dict[str, dict], *, model_binding: str = "qwen4-v1", fail_on: dict[int, Exception] | None = None):
        self.answers = answers
        self.execution_fingerprint = model_binding
        self.fail_on = fail_on or {}
        self.calls: list[list[str]] = []

    def complete_without_recovery(self, **kwargs):
        meta = json.loads(kwargs["messages"][1]["content"][0]["text"])
        ids = meta["ordered_ids"]
        call_idx = len(self.calls)
        self.calls.append(ids)
        if call_idx in self.fail_on:
            raise self.fail_on[call_idx]
        rows = [
            {"id": sid, **self.answers[sid]}
            for sid in ids
            if sid in self.answers
        ]
        return {
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"rows": rows}, ensure_ascii=False)}}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 120},
        }


def test_happy_path_provenance_and_touching_consolidation(tmp_path: Path):
    segs = _make_segments(tmp_path, [
        ("c00001", 5, 10, 0, "g1"),
        ("c00002", 10, 15, 0, "g1"),  # touching + same strokes + same text -> consolidates
        ("c00003", 20, 28, 1, "g2"),
    ])
    client = _StubClient({
        "c00001": {"text": "老黄再撑一会儿", "kind": "dialogue", "language": "zh"},
        "c00002": {"text": "老黄再撑一会儿", "kind": "dialogue", "language": "zh"},
        "c00003": {"text": "马上就有酒有肉了", "kind": "dialogue", "language": "zh"},
    })
    res = read_burned_captions(
        client=client,
        media_sha256="a" * 64,
        source_language="zh",
        detection=_detection(),
        segments=segs,
        crop_root=tmp_path,
        checkpoint_path=tmp_path / "ckpt.json",
        pack_size=2,
        max_requests=5,
    )
    assert res["schema"] == READER_SCHEMA
    assert res["status"] == "completed"
    assert res["origin"] == ORIGIN
    assert res["physical_requests"] == 2
    assert res["admitted_dialogue_count"] == 2
    assert len(res["captions"]) == 2

    first = res["captions"][0]
    assert first["origin"] == ORIGIN
    assert first["start_s"] == 1.0 and first["end_s"] == 3.0
    assert first["merged_segment_ids"] == ["c00001", "c00002"]
    assert len(first["frames"]) == 2
    assert first["frames"][0]["crop_sha256"] == segs[0]["crop_sha256"]
    assert first["frames"][1]["crop_sha256"] == segs[1]["crop_sha256"]
    assert first["reading"]["text"] == "老黄再撑一会儿"
    assert first["reading"]["status"] == "admitted"
    assert first["reading"]["sheet_sha256"]
    assert first["reading"]["response_sha256"]


@pytest.mark.parametrize(
    ("text", "reported_language", "expected_text", "status"),
    [
        ("[zh] 好", "zh-CN", "好", "admitted"),
        ("[zh]", "zh", "", "missing"),
        ("[unreadable] 好", "zh", "好", "admitted"),
        ("[unreadable]好", "zh", "好", "admitted"),
        ("[UNREADABLE] [zh] 好", "zh", "好", "admitted"),
        ("[zh] [unreadable] 好", "zh", "好", "admitted"),
        ("今天天气真不错 [unreadable]", "zh", "", "missing"),
        ("[unreadable]", "zh", "", "missing"),
        ("unreadable", "zh", "", "missing"),
        ("[unreadable] hello", "zh", "", "missing"),
        ("[unreadable] 好", "ja", "[unreadable] 好", "wrong_language"),
        ("[旁白] 快走", "zh", "[旁白] 快走", "admitted"),
        ("[zh]快走", "zh", "[zh]快走", "admitted"),
        ("[ja] 快走", "zh", "[ja] 快走", "admitted"),
        ("[zh] 快走", "ja", "[zh] 快走", "wrong_language"),
    ],
)
def test_reader_normalizes_only_the_matching_wrapper(
    tmp_path: Path, text: str, reported_language: str, expected_text: str, status: str,
):
    segs = _make_segments(tmp_path, [("c00001", 5, 10, 0, "g1")])
    segs[0]["glyph_range"] = [1, 1]
    checkpoint = tmp_path / "ckpt.json"
    inputs = dict(
        media_sha256="a" * 64, source_language="zh", detection=_detection(),
        segments=segs, crop_root=tmp_path, checkpoint_path=checkpoint,
    )
    first = read_burned_captions(
        client=_StubClient({"c00001": {"text": text, "kind": "dialogue", "language": reported_language}}),
        **inputs,
    )
    saved = checkpoint.read_bytes()
    retained = json.loads(saved)["batches"]["0"]
    assert retained["decoded"]["c00001"]["text"] == text

    resumed = read_burned_captions(client=_StubClient({}), **inputs)
    assert resumed["physical_requests"] == 0
    assert resumed["reused_batches"] == 1
    assert checkpoint.read_bytes() == saved

    for result in (first, resumed):
        caption = result["captions"][0]
        reading = caption["reading"]
        assert reading["text"] == expected_text
        assert reading["status"] == status
        assert reading["response_sha256"] == retained["response_sha256"]
        cues = burned_caption_cues(result)
        assert [cue["text"] for cue in cues] == ([expected_text] if status == "admitted" else [])
        if expected_text == "好":
            assert reading["script_match"] is True
            assert reading["glyph_count_check"] == "within_range"
            assert caption["segment_kind"] == "dialogue_caption"


def test_failed_request_loses_only_its_own_captions(tmp_path: Path):
    segs = _make_segments(tmp_path, [
        ("c00001", 5, 10, 0, "g1"),
        ("c00002", 15, 20, 1, "g2"),
        ("c00003", 25, 30, 2, "g3"),
    ])
    err = VerifiedNativeError({"error_code": "native_timeout", "status": "failed"})
    client = _StubClient(
        {
            "c00001": {"text": "第一句", "kind": "dialogue", "language": "zh"},
            "c00002": {"text": "第二句", "kind": "dialogue", "language": "zh"},
            "c00003": {"text": "第三句", "kind": "dialogue", "language": "zh"},
        },
        fail_on={1: err},
    )
    res = read_burned_captions(
        client=client,
        media_sha256="b" * 64,
        source_language="zh",
        detection=_detection(),
        segments=segs,
        crop_root=tmp_path,
        checkpoint_path=tmp_path / "ckpt.json",
        pack_size=1,
        max_requests=5,
    )
    assert res["status"] == "partial"
    assert res["failed_batches"] == 1
    assert res["admitted_dialogue_count"] == 2
    by_id = {c["id"]: c for c in res["captions"]}
    assert by_id["c00001"]["reading"]["status"] == "admitted"
    assert by_id["c00002"]["reading"]["status"] == "failed"
    assert by_id["c00003"]["reading"]["status"] == "admitted"

def test_changed_answer_limit_is_not_served_from_the_checkpoint(tmp_path: Path):
    segs = _make_segments(tmp_path, [("c00001", 5, 10, 0, "g1")])
    answers = {"c00001": {"text": "第一句", "kind": "dialogue", "language": "zh"}}
    def read(limit):
        client = _StubClient(answers)
        client.reasoning_uses = ReasoningUses.from_mapping({"burned_captions": {"max_tokens": limit}}, {})
        client.for_use = lambda name: client
        read_burned_captions(client=client, media_sha256="c" * 64, source_language="zh", detection=_detection(),
                             segments=segs, crop_root=tmp_path, checkpoint_path=tmp_path / "ckpt.json")
        return len(client.calls)
    assert [read(256), read(256), read(4096)] == [1, 0, 1]


def test_a_request_that_was_never_sent_leaves_no_attempt(tmp_path: Path):
    segs = _make_segments(tmp_path, [("c00001", 5, 10, 0, "g1")])
    answers = {"c00001": {"text": "第一句", "kind": "dialogue", "language": "zh"}}
    args = dict(media_sha256="c" * 64, source_language="zh", detection=_detection(), segments=segs,
                crop_root=tmp_path, checkpoint_path=tmp_path / "ckpt.json")
    with pytest.raises(RequestNotSent):
        read_burned_captions(client=_StubClient(answers, fail_on={0: RequestNotSent("refused")}), **args)
    fixed = _StubClient(answers, model_binding="other-settings")
    assert read_burned_captions(client=fixed, **args)["admitted_dialogue_count"] == 1


def test_unknown_request_loses_only_its_own_captions_and_never_replays_on_resume(tmp_path: Path):
    segs = _make_segments(tmp_path, [
        ("c00001", 5, 10, 0, "g1"),
        ("c00002", 15, 20, 1, "g2"),
        ("c00003", 25, 30, 2, "g3"),
    ])
    answers = {
        "c00001": {"text": "第一句", "kind": "dialogue", "language": "zh"},
        "c00002": {"text": "第二句", "kind": "dialogue", "language": "zh"},
        "c00003": {"text": "第三句", "kind": "dialogue", "language": "zh"},
    }
    ckpt = tmp_path / "ckpt.json"
    client1 = _StubClient(answers, fail_on={1: RuntimeError("socket dropped")})
    res1 = read_burned_captions(
        client=client1,
        media_sha256="c" * 64,
        source_language="zh",
        detection=_detection(),
        segments=segs,
        crop_root=tmp_path,
        checkpoint_path=ckpt,
        pack_size=1,
        max_requests=5,
    )
    assert res1["status"] == "partial"
    assert res1["unknown_batches"] == 1
    assert res1["admitted_dialogue_count"] == 2
    # Checkpoint retains batch 1 as pending so it is never replayed
    saved = json.loads(ckpt.read_text(encoding="utf-8"))
    assert saved["schema"] == CHECKPOINT_SCHEMA
    assert saved["batches"]["1"]["status"] == "pending"

    # Resume with the exact same binding: reuses batches 0 and 2, NEVER replays batch 1
    client2 = _StubClient(answers)
    res2 = read_burned_captions(
        client=client2,
        media_sha256="c" * 64,
        source_language="zh",
        detection=_detection(),
        segments=segs,
        crop_root=tmp_path,
        checkpoint_path=ckpt,
        pack_size=1,
        max_requests=5,
        resume=True,
    )
    assert client2.calls == []
    assert res2["physical_requests"] == 0
    assert res2["reused_batches"] == 2
    assert res2["unknown_batches"] == 1
    assert res2["status"] == "partial"
    by_id = {c["id"]: c for c in res2["captions"]}
    assert by_id["c00001"]["reading"]["status"] == "admitted"
    assert by_id["c00002"]["reading"]["status"] == "unknown_attempt"
    assert by_id["c00003"]["reading"]["status"] == "admitted"

    unchanged = ckpt.read_bytes()
    with pytest.raises(ValueError, match="unresolved prior attempt"):
        read_burned_captions(
            client=client2, media_sha256="c" * 64, source_language="zh", detection=_detection(),
            segments=segs, crop_root=tmp_path, checkpoint_path=ckpt, pack_size=1, max_requests=6,
        )
    assert client2.calls == []
    assert ckpt.read_bytes() == unchanged


def test_request_limit_marks_overflow_partial(tmp_path: Path):
    segs = _make_segments(tmp_path, [
        ("c00001", 5, 10, 0, "g1"),
        ("c00002", 15, 20, 1, "g2"),
        ("c00003", 25, 30, 2, "g3"),
    ])
    client = _StubClient({
        "c00001": {"text": "第一句", "kind": "dialogue", "language": "zh"},
        "c00002": {"text": "第二句", "kind": "dialogue", "language": "zh"},
        "c00003": {"text": "第三句", "kind": "dialogue", "language": "zh"},
    })
    res = read_burned_captions(
        client=client,
        media_sha256="d" * 64,
        source_language="zh",
        detection=_detection(),
        segments=segs,
        crop_root=tmp_path,
        checkpoint_path=tmp_path / "ckpt.json",
        pack_size=1,
        max_requests=2,
    )
    assert res["status"] == "partial"
    assert res["request_limit_reached"] is True
    assert res["physical_requests"] == 2
    by_id = {c["id"]: c for c in res["captions"]}
    assert by_id["c00001"]["reading"]["status"] == "admitted"
    assert by_id["c00002"]["reading"]["status"] == "admitted"
    assert by_id["c00003"]["reading"]["status"] == "request_limit"


@pytest.mark.parametrize("change", ["media", "pack_size", "model"])
def test_resume_reuses_only_matching_media_settings_and_model_binding(tmp_path: Path, change: str):
    segs = _make_segments(tmp_path, [
        ("c00001", 5, 10, 0, "g1"),
        ("c00002", 15, 20, 1, "g2"),
    ])
    answers = {
        "c00001": {"text": "第一句", "kind": "dialogue", "language": "zh"},
        "c00002": {"text": "第二句", "kind": "dialogue", "language": "zh"},
    }
    ckpt = tmp_path / "ckpt.json"
    c1 = _StubClient(answers, model_binding="qwen4-v1")
    r1 = read_burned_captions(
        client=c1, media_sha256="1" * 64, source_language="zh",
        detection=_detection(), segments=segs, crop_root=tmp_path,
        checkpoint_path=ckpt, pack_size=1, max_requests=5, resume=True,
    )
    assert r1["physical_requests"] == 2 and r1["reused_batches"] == 0

    # Unchanged resume reuses 100%
    c_same = _StubClient(answers, model_binding="qwen4-v1")
    r_same = read_burned_captions(
        client=c_same, media_sha256="1" * 64, source_language="zh",
        detection=_detection(), segments=segs, crop_root=tmp_path,
        checkpoint_path=ckpt, pack_size=1, max_requests=5, resume=True,
    )
    assert r_same["physical_requests"] == 0 and r_same["reused_batches"] == 2

    # Changed binding reuses 0
    c_diff = _StubClient(answers, model_binding="qwen4-v2" if change == "model" else "qwen4-v1")
    r_diff = read_burned_captions(
        client=c_diff,
        media_sha256="2" * 64 if change == "media" else "1" * 64,
        source_language="zh",
        detection=_detection(),
        segments=segs,
        crop_root=tmp_path,
        checkpoint_path=ckpt,
        pack_size=2 if change == "pack_size" else 1,
        max_requests=5,
        resume=True,
    )
    assert r_diff["reused_batches"] == 0
    assert r_diff["physical_requests"] == (1 if change == "pack_size" else 2)


def test_script_mismatch_and_repeat_conflict_withheld(tmp_path: Path):
    segs = _make_segments(tmp_path, [
        ("c00001", 5, 10, 0, "g1"),
        ("c00002", 15, 20, 1, "g2"),
        ("c00003", 25, 30, 1, "g2"),  # same pixel_group as c00002, conflicting text
    ])
    client = _StubClient({
        "c00001": {"text": "English echoed as zh", "kind": "dialogue", "language": "zh"},
        "c00002": {"text": "老黄", "kind": "dialogue", "language": "zh"},
        "c00003": {"text": "老婆", "kind": "dialogue", "language": "zh"},
    })
    res = read_burned_captions(
        client=client, media_sha256="e" * 64, source_language="zh",
        detection=_detection(), segments=segs, crop_root=tmp_path,
        checkpoint_path=tmp_path / "ckpt.json", pack_size=4, max_requests=2,
    )
    by_id = {c["id"]: c for c in res["captions"]}
    assert by_id["c00001"]["reading"]["status"] == "script_mismatch"
    assert by_id["c00002"]["reading"]["status"] == "repeat_conflict"
    assert by_id["c00003"]["reading"]["status"] == "repeat_conflict"
    assert res["admitted_dialogue_count"] == 0


def test_read_burned_captions_does_not_double_bind_journal(tmp_path: Path):
    segs = _make_segments(tmp_path, [("c00001", 5, 10, 0, "g1")])
    client = _StubClient({"c00001": {"text": "老黄", "kind": "dialogue", "language": "zh"}})
    client._scope = "already-bound"

    def _forbid_rebind(path):
        raise ValueError("Owned canonical review requires a job checkpoint before acquisition")

    client.bind_native_attempt_journal = _forbid_rebind
    res = read_burned_captions(
        client=client, media_sha256="f" * 64, source_language="zh",
        detection=_detection(), segments=segs, crop_root=tmp_path,
        checkpoint_path=tmp_path / "ckpt.json", pack_size=4, max_requests=2,
    )
    assert res["status"] == "completed"
    assert res["admitted_dialogue_count"] == 1


@pytest.mark.parametrize(("text", "native", "kind", "status"), [
    ("青峰破阵", "清风破阵", "other", "admitted"),
    ("我叫林舟", "我叫林舟", "other", "admitted"),
    ("守住北门", "扔掉长枪", "other", "pending_corroboration"),
    ("山河听令", None, "other", "pending_corroboration"),
    ("摄影：林舟", "摄影：林舟", "dialogue", "non_dialogue_literal"),
    ("剪辑：周北", "我们继续往前走", "other", "non_dialogue_literal"),
    ("錄音：祁江", "錄音：祁江", "dialogue", "non_dialogue_literal"),
    ("观看：example.test/剧集", "观看：example.test/剧集", "other", "non_dialogue_literal"),
    ("本片由星台独播", "本片由星台独播", "dialogue", "non_dialogue_literal"),
    ("♪长夜无边♪", "♪长夜无边♪", "dialogue", "non_dialogue_literal"),
    ("把门关上", None, "dialogue", "admitted"),
])
def test_reader_separates_corroborated_cues_from_candidates(tmp_path, text, native, kind, status):
    segments = _make_segments(tmp_path, [("c1", 50, 55, 0, "p1")])
    utterances = [] if native is None else [
        {"id": "native-1", "source_start": 10.0, "source_end": 11.0, "source_text": native}
    ]
    result = read_burned_captions(
        client=_StubClient({"c1": {"text": text, "kind": kind, "language": "zh"}}),
        media_sha256="a" * 64, source_language="zh", detection=_detection(), segments=segments,
        crop_root=tmp_path, checkpoint_path=tmp_path / "ckpt.json", utterances=utterances,
    )
    reading = result["captions"][0]["reading"]
    assert (reading["text"], reading["kind"], reading["status"]) == (text, kind, status)
    assert [cue["text"] for cue in burned_caption_cues(result)] == ([text] if status == "admitted" else [])


@pytest.mark.parametrize(("mode", "status"), [
    ("graphic", "not_dialogue"), ("scrolling", "not_dialogue"), ("too_short", "not_dialogue"),
    ("too_long", "not_dialogue"), ("wrong_language", "wrong_language"),
    ("wrong_script", "script_mismatch"), ("unreadable", "not_dialogue"),
    ("border_touch", "pending_corroboration"), ("repeat_conflict", "repeat_conflict"),
])
def test_other_reading_keeps_geometry_language_timing_and_repeat_guards(tmp_path, mode, status):
    segments = _make_segments(tmp_path, [("c1", 50, 55, 0, "p1")])
    row = segments[0]
    text, kind, language = "青峰破阵", "other", "zh"
    native = {"id": "native", "source_text": text, "source_start": 10.0, "source_end": 11.0}
    if mode == "graphic":
        row["box"] = [0.04, 0.14, 0.25, 0.20]
    if mode == "scrolling":
        row["scrolling"] = True
    if mode == "too_short":
        row["end_s"] = 10.199
    if mode == "too_long":
        row["end_s"] = 18.001
    if mode == "wrong_language":
        language = "ja"
    if mode == "wrong_script":
        text = "Only English"
    if mode == "unreadable":
        kind = "unreadable"
    if mode == "border_touch":
        native.update(source_start=9.0, source_end=10.0)
    answers = {"c1": {"text": text, "kind": kind, "language": language}}
    if mode == "repeat_conflict":
        segments.extend(_make_segments(tmp_path, [("c2", 60, 65, 0, "p1")]))
        answers["c2"] = {"text": "不同文字", "kind": "other", "language": "zh"}

    result = read_burned_captions(
        client=_StubClient(answers), media_sha256="a" * 64, source_language="zh", detection=_detection(),
        segments=segments, crop_root=tmp_path, checkpoint_path=tmp_path / "ckpt.json", utterances=[native],
    )
    assert {r["reading"]["status"] for r in result["captions"]} == {status}
    assert burned_caption_cues(result) == []


def test_extract_band_runs_segments_changing_captions():
    h, w = 180, 320
    frames = []
    for idx in range(15):
        frame = np.full((h, w), 30, dtype=np.uint8)
        if 2 <= idx < 6:
            # Caption 1 centered in band y=148..164
            for col in range(100, 220, 10):
                frame[150:162, col:col + 3] = 235
                frame[155:157, col:col + 6] = 235
        elif 8 <= idx < 12:
            # Caption 2 wider in same band
            for col in range(70, 250, 12):
                frame[150:162, col:col + 3] = 235
                frame[151:153, col:col + 7] = 235
        frames.append(frame)

    segs = _extract_band_runs(
        frames, frame_width=w, frame_height=h, band_y0=144, band_y1=168, duration_s=3.0, fps=5,
    )
    assert len(segs) == 2
    assert segs[0][0]["start_s"] == 0.4 and segs[0][0]["end_s"] == 1.2
    assert segs[1][0]["start_s"] == 1.6 and segs[1][0]["end_s"] == 2.4
    assert segs[0][1].size > 0 and segs[1][1].size > 0


def test_a_refused_language_probe_stops_instead_of_dropping_the_captions(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from nvidia_transcribe import burned_caption_detection, burned_caption_reader
    media = tmp_path / "ep.mkv"
    media.write_bytes(b"x")
    png = cv2.imencode(".png", np.zeros((540, 960), np.uint8))[1].tobytes()
    monkeypatch.setattr(burned_caption_reader.subprocess, "check_output", lambda *a, **k: png)
    monkeypatch.setattr(burned_caption_detection, "sample_video_for_detection", lambda *a, **k: [])
    def detect(samples, *, source_language, language_probe=None):
        if language_probe is not None:
            language_probe({"box": [0, .8, 1, .9]}, [{"time_s": 1.0}])
        return {"decision": "unknown", "reason": "recurring_band_unverified_language"}
    monkeypatch.setattr(burned_caption_detection, "detect_burned_captions_from_samples", detect)
    client = _StubClient({}, fail_on={0: RequestNotSent("refused")})
    with pytest.raises(RequestNotSent):
        burned_caption_reader.acquire_burned_captions(media, output_dir=tmp_path, language="zh", duration_s=10,
                                                      text_client=lambda: nullcontext(client))
    assert len(client.calls) == 1

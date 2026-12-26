"""Unit tests for #154 N2 burned-in caption detection and deterministic classification."""
from __future__ import annotations

import pytest

from nvidia_transcribe.burned_caption_detection import (
    DETECTION_SCHEMA,
    classify_segment,
    classify_segments,
    detect_burned_captions_from_samples,
    extract_frame_regions,
    matches_language_script,
)


def _blank_frame(width: int = 320, height: int = 180, *, bg: int = 50, letterbox: int = 0) -> bytearray:
    buf = bytearray([bg] * (width * height))
    if letterbox > 0:
        for y in range(letterbox):
            buf[y * width:(y + 1) * width] = bytes(width)
        for y in range(height - letterbox, height):
            buf[y * width:(y + 1) * width] = bytes(width)
    return buf


def _draw_glyph_line(
    buf: bytearray,
    width: int,
    height: int,
    *,
    x0: int,
    y0: int,
    glyphs: int,
    glyph_w: int = 8,
    glyph_h: int = 10,
    gap: int = 3,
    seed: int = 0,
    fg: int = 235,
    outline: int = 10,
) -> None:
    """Draw synthetic high-contrast glyph-like strokes (distinct per seed)."""
    for g in range(glyphs):
        gx = x0 + g * (glyph_w + gap)
        if gx + glyph_w >= width - 2:
            break
        pattern = (seed * 7 + g * 13 + 3) % 5
        for dy in range(glyph_h):
            y = y0 + dy
            if not 1 <= y < height - 1:
                continue
            for dx in range(glyph_w):
                x = gx + dx
                if not 1 <= x < width - 1:
                    continue
                # Create thin character-like strokes (not solid bars)
                stroke = False
                if pattern == 0:
                    stroke = dx in (1, glyph_w - 2) or dy in (1, glyph_h // 2)
                elif pattern == 1:
                    stroke = dx == glyph_w // 2 or dy in (1, glyph_h - 2)
                elif pattern == 2:
                    stroke = (dx == dy % glyph_w) or (dx == glyph_w - 2)
                elif pattern == 3:
                    stroke = dx in (1, glyph_w // 2, glyph_w - 2) and (dy % 2 == 0 or dy in (1, glyph_h - 2))
                else:
                    stroke = dy in (1, glyph_h - 2) or dx == (1 if dy < glyph_h // 2 else glyph_w - 2)
                if stroke:
                    buf[y * width + x] = fg
                    # Dark stroke neighbour for high contrast on any background
                    if x + 1 < width - 1 and buf[y * width + x + 1] != fg:
                        buf[y * width + x + 1] = outline


def _sample(buf: bytearray, t: float, width: int = 320, height: int = 180) -> dict:
    return {"time_s": t, **extract_frame_regions(bytes(buf), width, height)}


def test_matches_language_script_checks():
    assert matches_language_script("老黄，再撑一会儿", "zh")
    assert not matches_language_script("yet he brought them to near annihilation.", "zh")
    assert not matches_language_script("12345 !!!", "zh")
    assert matches_language_script("これはテストです", "ja")
    assert not matches_language_script("Hello world", "ja")
    assert matches_language_script("안녕하세요", "ko")
    assert matches_language_script("Hello world", "en")
    assert not matches_language_script("你好世界", "en")
    assert matches_language_script("Привет мир", "ru")


def test_none_at_all_makes_zero_probe_calls():
    samples = [_sample(_blank_frame(bg=60), t) for t in (10.0, 20.0, 30.0, 40.0, 50.0)]
    called = []

    def probe(band, chosen):
        called.append(band)
        return []

    res = detect_burned_captions_from_samples(samples, source_language="zh", language_probe=probe)
    assert res["schema"] == DETECTION_SCHEMA
    assert res["decision"] == "absent"
    assert res["reason"] == "no_recurring_caption_band"
    assert res["probe_requests"] == 0
    assert called == []


def test_letterboxed_picture_captions_on_picture():
    w, h = 320, 180
    samples = []
    for idx, t in enumerate((10.0, 25.0, 40.0, 55.0, 70.0)):
        buf = _blank_frame(w, h, bg=70, letterbox=24)
        # Captions sit inside active picture [24..156], around y=136..146
        n_glyphs = 6 + (idx % 4) * 2
        x0 = (w - n_glyphs * 11) // 2
        _draw_glyph_line(buf, w, h, x0=x0, y0=136, glyphs=n_glyphs, seed=idx + 1)
        samples.append(_sample(buf, t, w, h))

    def probe(band, chosen):
        return [{"time_s": c["time_s"], "text": "老黄再撑一会儿", "kind": "dialogue", "language": "zh"}
                for c in chosen]

    res = detect_burned_captions_from_samples(samples, source_language="zh", language_probe=probe)
    assert res["decision"] == "present"
    assert res["active_picture"] is not None
    assert res["active_picture"][1] > 0.1 and res["active_picture"][3] < 0.9
    assert res["selected_band"] is not None
    assert res["selected_band"]["in_black_bar_ratio"] == 0.0
    assert res["probe_requests"] == 1


def test_captions_in_letterbox_black_bar():
    w, h = 320, 180
    samples = []
    for idx, t in enumerate((10.0, 25.0, 40.0, 55.0)):
        buf = _blank_frame(w, h, bg=80, letterbox=26)
        # Captions sit inside bottom black bar [154..180], at y=160..170
        n_glyphs = 7 + (idx % 3) * 2
        x0 = (w - n_glyphs * 11) // 2
        _draw_glyph_line(buf, w, h, x0=x0, y0=160, glyphs=n_glyphs, seed=idx + 10)
        samples.append(_sample(buf, t, w, h))

    def probe(band, chosen):
        return [{"time_s": c["time_s"], "text": "连自己都信不过", "kind": "dialogue", "language": "zh"}
                for c in chosen]

    res = detect_burned_captions_from_samples(samples, source_language="zh", language_probe=probe)
    assert res["decision"] == "present"
    assert res["active_picture"] is not None
    assert res["selected_band"] is not None
    assert res["selected_band"]["in_black_bar_ratio"] == 1.0


@pytest.mark.parametrize(("lines", "kind", "decision"), [
    (["青峰破阵", "我叫林舟"], "dialogue", "present"),
    (["青峰破阵", "我叫林舟"], "other", "absent"),
    (["剪辑：周北", "錄音：祁江"], "dialogue", "absent"),
])
def test_burned_caption_band_needs_positive_dialogue_votes(lines, kind, decision):
    width, height = 320, 180
    samples = []
    for i, t in enumerate((10.0, 25.0, 40.0, 55.0, 70.0)):
        buf = _blank_frame(width, height, bg=70, letterbox=24)
        glyphs = 6 + (i % 4) * 2
        _draw_glyph_line(buf, width, height, x0=(width - glyphs * 11) // 2, y0=136, glyphs=glyphs, seed=i + 1)
        samples.append(_sample(buf, t, width, height))

    def probe(_band, chosen):
        return [{"time_s": sample["time_s"], "text": text, "kind": kind, "language": "zh"}
                for sample, text in zip(chosen, lines)]

    result = detect_burned_captions_from_samples(samples, source_language="zh", language_probe=probe)
    assert result["decision"] == decision
    assert result["probe_evidence"][0]["confirmed_dialogue"] == (2 if decision == "present" else 0)


def test_bilingual_captions_separates_bands_and_rejects_translation_row():
    w, h = 320, 180
    samples = []
    for idx, t in enumerate((10.0, 20.0, 30.0, 40.0)):
        buf = _blank_frame(w, h, bg=65)
        # Stacked bilingual: English row at y=132..141, Chinese row at y=150..160
        en_glyphs = 10 + (idx % 3) * 2
        zh_glyphs = 6 + (idx % 3) * 2
        _draw_glyph_line(buf, w, h, x0=(w - en_glyphs * 9) // 2, y0=132, glyphs=en_glyphs,
                         glyph_w=6, glyph_h=9, gap=3, seed=idx + 20)
        _draw_glyph_line(buf, w, h, x0=(w - zh_glyphs * 11) // 2, y0=150, glyphs=zh_glyphs,
                         glyph_w=8, glyph_h=10, gap=3, seed=idx + 50)
        samples.append(_sample(buf, t, w, h))

    def probe(band, chosen):
        # Bottom band (y0 > 0.80) is Chinese; upper band is English
        if band["box"][1] > 0.80:
            return [{"time_s": c["time_s"], "text": "你命中的因果定数", "kind": "dialogue", "language": "zh"}
                    for c in chosen]
        return [{"time_s": c["time_s"], "text": "Some of your destiny", "kind": "dialogue", "language": "en"}
                for c in chosen]

    res = detect_burned_captions_from_samples(samples, source_language="zh", language_probe=probe)
    assert res["bilingual_stack_detected"] is True
    assert len(res["candidate_bands"]) == 2
    assert res["decision"] == "present"
    assert res["selected_band"]["box"][1] > 0.80
    assert any(rb["reason"] == "wrong_language_captions" for rb in res["rejected_bands"])

    # Segment in upper English band is classified as "other", lower Chinese band as "dialogue_caption"
    en_seg = {"id": "s1", "start_s": 10.0, "end_s": 12.0, "box": [0.30, 0.73, 0.70, 0.79], "text": "Some of your destiny"}
    zh_seg = {"id": "s2", "start_s": 10.0, "end_s": 12.0, "box": [0.35, 0.83, 0.65, 0.89], "text": "你命中的因果定数"}
    classified = classify_segments([en_seg, zh_seg], res)
    assert classified[0]["segment_kind"] == "other"
    assert classified[1]["segment_kind"] == "dialogue_caption"


def test_wrong_language_rejected_even_when_probe_echoes_requested_language():
    w, h = 320, 180
    samples = []
    for idx, t in enumerate((10.0, 20.0, 30.0, 40.0)):
        buf = _blank_frame(w, h, bg=40, letterbox=24)
        n_glyphs = 11 + (idx % 3) * 2
        _draw_glyph_line(buf, w, h, x0=(w - n_glyphs * 9) // 2, y0=160, glyphs=n_glyphs,
                         glyph_w=6, glyph_h=9, gap=3, seed=idx + 100)
        samples.append(_sample(buf, t, w, h))

    # Simulate the exact N1 neg-wrong-lang failure: model outputs English text but echoes language="zh"
    def faulty_probe(band, chosen):
        return [{"time_s": c["time_s"], "text": "as long as he returns my stolen stuff.",
                 "kind": "dialogue", "language": "zh"} for c in chosen]

    res = detect_burned_captions_from_samples(samples, source_language="zh", language_probe=faulty_probe)
    assert res["decision"] == "absent"
    assert res["reason"] == "wrong_language_captions"
    assert res["selected_band"] is None
    assert res["probe_evidence"][0]["confirmed_dialogue"] == 0
    assert res["probe_evidence"][0]["wrong_language_hits"] == len(res["probe_evidence"][0]["records"])


def test_watermark_only_rejected_with_zero_probe_calls():
    w, h = 320, 180
    samples = []
    for t in (10.0, 20.0, 30.0, 40.0, 50.0):
        buf = _blank_frame(w, h, bg=60)
        # Persistent corner watermark (bottom-right) with identical glyphs every frame
        _draw_glyph_line(buf, w, h, x0=255, y0=150, glyphs=4, glyph_w=8, glyph_h=10, gap=3, seed=99)
        samples.append(_sample(buf, t, w, h))

    called = []
    res = detect_burned_captions_from_samples(samples, source_language="zh",
                                              language_probe=lambda b, c: called.append(b) or [])
    assert res["decision"] == "absent"
    assert res["reason"] == "watermark_only"
    assert res["probe_requests"] == 0
    assert called == []
    assert any(rb["reason"] == "corner_watermark" for rb in res["rejected_bands"])


def test_static_centered_logo_rejected_as_watermark():
    w, h = 320, 180
    samples = []
    for t in (10.0, 20.0, 30.0, 40.0):
        buf = _blank_frame(w, h, bg=60)
        # Identical static centered logo on every sample (never changes text)
        _draw_glyph_line(buf, w, h, x0=120, y0=150, glyphs=6, glyph_w=8, glyph_h=10, gap=3, seed=7)
        samples.append(_sample(buf, t, w, h))

    res = detect_burned_captions_from_samples(samples, source_language="zh",
                                              language_probe=lambda b, c: pytest.fail("Should not probe static logo"))
    assert res["decision"] == "absent"
    assert res["reason"] == "watermark_only"
    assert any(rb["reason"] == "static_watermark" for rb in res["rejected_bands"])


def test_credits_roll_rejected_with_zero_probe_calls():
    w, h = 320, 180
    samples = []
    # Multi-row scrolling credits moving upward across consecutive 1s samples
    for idx, t in enumerate((10.0, 11.0, 12.0, 13.0)):
        buf = _blank_frame(w, h, bg=20)
        for row_i in range(5):
            y0 = 150 - row_i * 26 - idx * 8
            if 10 <= y0 <= 160:
                _draw_glyph_line(buf, w, h, x0=100, y0=y0, glyphs=8, seed=row_i + 1)
        samples.append(_sample(buf, t, w, h))

    res = detect_burned_captions_from_samples(samples, source_language="zh",
                                              language_probe=lambda b, c: pytest.fail("Should not probe credits"))
    assert res["decision"] == "absent"
    assert res["reason"] == "credits_only"
    assert res["probe_requests"] == 0
    assert res["credits_frame_count"] >= 3


def test_inconclusive_probe_returns_unknown_never_absent():
    w, h = 320, 180
    samples = []
    for idx, t in enumerate((10.0, 20.0, 30.0, 40.0)):
        buf = _blank_frame(w, h, bg=50)
        n_glyphs = 6 + (idx % 3) * 2
        _draw_glyph_line(buf, w, h, x0=(w - n_glyphs * 11) // 2, y0=150, glyphs=n_glyphs, seed=idx + 3)
        samples.append(_sample(buf, t, w, h))

    res = detect_burned_captions_from_samples(samples, source_language="zh", language_probe=lambda b, c: [])
    assert res["decision"] == "unknown"
    assert res["reason"] == "language_probe_inconclusive"
    assert res["probe_requests"] == 1


def test_deterministic_segment_classification_all_five_kinds():
    detection = {
        "schema": DETECTION_SCHEMA,
        "source_language": "zh",
        "decision": "present",
        "selected_band": {"box": [0.20, 0.84, 0.80, 0.90]},
        "rejected_bands": [{"box": [0.72, 0.82, 0.95, 0.92], "reason": "corner_watermark"}],
    }
    utterances = [{"id": "e1", "source_start": 10.0, "source_end": 12.5}]
    ad_intervals = [(0.0, 8.0)]

    cases = [
        # Normal dialogue caption in band, corroborated by ASR
        ({"id": "d1", "start_s": 10.2, "end_s": 12.2, "box": [0.32, 0.845, 0.68, 0.895], "text": "老黄再撑一会儿"},
         "dialogue_caption"),
        # Short shout in band missed by ASR still stays dialogue_caption (not dropped by missing ASR)
        ({"id": "d2", "start_s": 20.0, "end_s": 20.8, "box": [0.44, 0.845, 0.56, 0.895], "text": "来嘞"},
         "dialogue_caption"),
        # Story card in middle of picture
        ({"id": "c1", "start_s": 30.0, "end_s": 33.0, "box": [0.35, 0.42, 0.65, 0.50], "text": "两个月后"},
         "card"),
        # Multi-line quote card overlapping lower region
        ({"id": "c2", "start_s": 40.0, "end_s": 45.0, "box": [0.25, 0.72, 0.75, 0.89], "line_count": 3},
         "card"),
        # Scrolling credits
        ({"id": "cr1", "start_s": 50.0, "end_s": 52.0, "box": [0.35, 0.60, 0.65, 0.66], "scrolling": True},
         "credits"),
        # Vertical edge credits column
        ({"id": "cr2", "start_s": 52.0, "end_s": 55.0, "box": [0.80, 0.40, 0.88, 0.72]},
         "credits"),
        # Pre-episode advertisement
        ({"id": "ad1", "start_s": 1.0, "end_s": 5.0, "box": [0.30, 0.84, 0.70, 0.90], "text": "广告"},
         "advertisement"),
        # Top wide promo banner
        ({"id": "ad2", "start_s": 60.0, "end_s": 64.0, "box": [0.10, 0.04, 0.90, 0.12]},
         "advertisement"),
        # Corner watermark
        ({"id": "o1", "start_s": 10.0, "end_s": 15.0, "box": [0.75, 0.83, 0.94, 0.91]},
         "other"),
        # Persistent static overlay > 8s
        ({"id": "o2", "start_s": 10.0, "end_s": 25.0, "box": [0.35, 0.845, 0.65, 0.895]},
         "other"),
        # Wrong-language text in band
        ({"id": "o3", "start_s": 70.0, "end_s": 72.0, "box": [0.35, 0.845, 0.65, 0.895], "text": "English only"},
         "other"),
    ]

    for seg, expected in cases:
        got = classify_segment(seg, detection, utterances=utterances, ad_intervals=ad_intervals)
        assert got["segment_kind"] == expected, f"{seg['id']}: expected {expected}, got {got}"
    d1 = classify_segment(cases[0][0], detection, utterances=utterances)
    assert d1["speech_overlap_s"] == 2.0
    assert "speech_corroborated" in d1["classification_reasons"]
    d2 = classify_segment(cases[1][0], detection, utterances=utterances)
    assert d2["speech_overlap_s"] == 0.0
    assert "no_asr_overlap" in d2["classification_reasons"]

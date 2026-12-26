"""Deterministic burned-in caption detection and segment classification (#154 N2).

Decides from bounded grayscale samples whether a recording carries recurring
dialogue captions in the spoken language, and classifies extracted text
segments deterministically by position, size, recurrence, duration and script.

Captions remain editorial evidence: this module never modifies native speech
timing, speakers, or ASR transcripts, and makes zero model calls when no
recurring caption band is observed.
"""
from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import re
import subprocess
import unicodedata
from typing import Any, Callable, Sequence

from nvidia_transcribe.media import visual_stream_index
from nvidia_transcribe.presentation import DIM_STROKE, LONG_RUN_FRACTION, MAX_LONG_RUN_SHARE, NEAR_BLACK, observe_frame

DETECTION_SCHEMA = "nemovox-burned-caption-detection/v1"
SEGMENT_KINDS = ("dialogue_caption", "card", "credits", "advertisement", "other")
DECISION_STATES = ("present", "absent", "unknown")

DEFAULT_SAMPLE_COUNT = 24
SAMPLE_WIDTH = 480
MIN_RECURRING_SAMPLES = 3
MAX_PROBE_CROPS = 4
MIN_CAPTION_DURATION_S = 0.2
MAX_CAPTION_DURATION_S = 8.0
STATIC_SIMILARITY_FLOOR = 0.92
BAND_EDGE_TOLERANCE = 0.025
BILINGUAL_MAX_GAP = 0.065

_CJK_LANGUAGES = {"zh", "yue", "wuu", "cmn"}
_CYRILLIC_LANGUAGES = {"ru", "uk", "bg", "sr", "be", "mk"}
_LATIN_LANGUAGES = {
    "en", "fr", "de", "es", "it", "pt", "nl", "pl", "cs", "ro", "sv", "no", "da", "fi", "tr", "vi", "id", "ms",
}


def language_code(value: str | None) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip().casefold().replace("_", "-").split("-")[0]


def _char_script(ch: str) -> str | None:
    cp = ord(ch)
    if (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF) or (0xF900 <= cp <= 0xFAFF):
        return "cjk"
    if (0x3040 <= cp <= 0x309F) or (0x30A0 <= cp <= 0x30FF):
        return "kana"
    if (0xAC00 <= cp <= 0xD7AF) or (0x1100 <= cp <= 0x11FF) or (0x3130 <= cp <= 0x318F):
        return "hangul"
    if 0x0400 <= cp <= 0x04FF:
        return "cyrillic"
    if 0x0370 <= cp <= 0x03FF:
        return "greek"
    if 0x0590 <= cp <= 0x05FF:
        return "hebrew"
    if 0x0600 <= cp <= 0x06FF:
        return "arabic"
    if 0x0E00 <= cp <= 0x0E7F:
        return "thai"
    if unicodedata.category(ch).startswith("L") and ("LATIN" in unicodedata.name(ch, "")):
        return "latin"
    return None


def script_counts(text: str) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for ch in unicodedata.normalize("NFC", text or ""):
        script = _char_script(ch)
        if script is not None:
            counts[script] += 1
    return dict(counts)


def matches_language_script(text: str, language: str) -> bool:
    """Deterministic script check; prevents wrong-language text echoed as source."""
    lang = language_code(language)
    counts = script_counts(text)
    total = sum(counts.values())
    if total == 0:
        return False
    if lang in _CJK_LANGUAGES:
        cjk = counts.get("cjk", 0)
        return cjk >= 1 and cjk / total >= 0.4
    if lang == "ja":
        jp = counts.get("kana", 0) + counts.get("cjk", 0)
        return jp >= 1 and jp / total >= 0.4
    if lang == "ko":
        ko = counts.get("hangul", 0)
        return ko >= 1 and ko / total >= 0.4
    if lang in _CYRILLIC_LANGUAGES:
        return counts.get("cyrillic", 0) / total >= 0.5
    if lang == "el":
        return counts.get("greek", 0) / total >= 0.5
    if lang == "ar":
        return counts.get("arabic", 0) / total >= 0.5
    if lang == "he":
        return counts.get("hebrew", 0) / total >= 0.5
    if lang == "th":
        return counts.get("thai", 0) / total >= 0.5
    if lang in _LATIN_LANGUAGES:
        return counts.get("latin", 0) / total >= 0.5
    return True


_WEB_OR_HANDLE = re.compile(
    r"https?://|www\.|(?<![a-z0-9_])@[a-z0-9_]{2,}(?![a-z0-9_])|"
    r"(?<![a-z0-9-])[a-z0-9][a-z0-9-]*(?:\.[a-z0-9][a-z0-9-]*)*\."
    r"(?:com|org|net|edu|gov|tv|io|cn|jp|kr|test)(?![a-z0-9])",
    re.IGNORECASE,
)
_ATTRIBUTION = re.compile(
    r"^(?:摄影|攝影|导演|導演|编剧|編劇|剪辑|剪輯|录音|錄音|字幕制作|字幕製作|配音|出品|发行|發行|"
    r"directed by|written by|produced by|subtitles by|presented by|exclusive on)"
    r"(?:\s*[:：]\s*|\s+\S)|^(?:本片|本节目|本節目)由\S+(?:独播|獨播|出品|赞助|贊助)[。.]?$",
    re.IGNORECASE,
)


def non_dialogue_literal(text: str) -> bool:
    """Positive textual evidence of a card, lyric, credit or platform overlay."""
    from nvidia_transcribe.source_track import is_card, lyric_marked

    return bool(is_card(text) or lyric_marked(text)
                or _WEB_OR_HANDLE.search(unicodedata.normalize("NFKC", text)) or _ATTRIBUTION.search(text))


def _stroke_pixel(value: int, darkest_neighbour: int, dark_frame: bool) -> bool:
    return ((value >= 185 and darkest_neighbour <= 90)
            or (dark_frame and value >= DIM_STROKE and darkest_neighbour <= NEAR_BLACK))


def _signature_bits(rows: Sequence[bytes], x0: int, y0: int, x1: int, y1: int, dark_frame: bool) -> int:
    """Compact 16x4 (64-bit) stroke signature for fast O(1) region comparison."""
    w = max(1, x1 - x0 + 1)
    h = max(1, y1 - y0 + 1)
    bits = 0
    for gy in range(4):
        sy0 = y0 + (gy * h) // 4
        sy1 = max(sy0 + 1, y0 + ((gy + 1) * h) // 4)
        for gx in range(16):
            sx0 = x0 + (gx * w) // 16
            sx1 = max(sx0 + 1, x0 + ((gx + 1) * w) // 16)
            lit = 0
            total = 0
            for y in range(max(1, sy0), min(len(rows) - 1, sy1)):
                row = rows[y]
                up = rows[y - 1]
                dn = rows[y + 1]
                for x in range(max(1, sx0), min(len(row) - 1, sx1)):
                    total += 1
                    darkest = min(row[x - 1], row[x + 1], up[x], dn[x])
                    if _stroke_pixel(row[x], darkest, dark_frame):
                        lit += 1
            if total and lit / total >= 0.12:
                bits |= 1 << (gy * 16 + gx)
    return bits


def signature_similarity(a: int, b: int) -> float:
    union = (a | b).bit_count()
    if union == 0:
        return 1.0 if a == b else 0.0
    return (a & b).bit_count() / union


def _text_like(rows: Sequence[bytes], x0: int, y0: int, x1: int, y1: int, width: int, dark_frame: bool) -> bool:
    long_run = max(2, round(width * LONG_RUN_FRACTION))
    peak = max(max(rows[y][x0:x1 + 1]) for y in range(y0, y1 + 1))
    lit = 185 if not dark_frame or peak >= 185 else DIM_STROKE
    bright = 0
    long_pixels = 0
    for y in range(y0, y1 + 1):
        run = 0
        for v in (*rows[y][x0:x1 + 1], 0):
            if v >= lit:
                run += 1
                continue
            bright += run
            if run > long_run:
                long_pixels += run
            run = 0
    return bright > 0 and long_pixels <= MAX_LONG_RUN_SHARE * bright


def extract_frame_regions(raw: bytes, width: int, height: int) -> dict[str, Any]:
    """Extract normalized text-like regions across the full frame plus letterbox geometry.

    Tight vertical merging preserves separation between stacked bilingual rows,
    and horizontal splitting separates corner watermarks/edge credits from
    centered captions on the same scanline.
    """
    obs = observe_frame(raw, width, height)
    picture = obs["active_picture"]
    rows = [raw[y * width:(y + 1) * width] for y in range(height)]
    sample_vals = sorted(raw[::max(1, len(raw) // 2048)])
    dark_frame = sample_vals[len(sample_vals) // 2] <= NEAR_BLACK

    # Collect horizontal stroke runs per scanline (splitting gaps > 8% of width
    # so a corner watermark and a centered caption never merge into one box).
    max_gap = max(8, int(width * 0.08))
    line_spans: list[tuple[int, int, int, int]] = []
    for y in range(1, height - 1):
        row = rows[y]
        up = rows[y - 1]
        dn = rows[y + 1]
        xs = [x for x in range(1, width - 1)
              if _stroke_pixel(row[x], min(row[x - 1], row[x + 1], up[x], dn[x]), dark_frame)]
        if len(xs) < max(3, width // 200):
            continue
        seg_start = xs[0]
        seg_prev = xs[0]
        seg_count = 1
        for x in xs[1:]:
            if x - seg_prev <= max_gap:
                seg_prev = x
                seg_count += 1
            else:
                if seg_count >= max(3, width // 200) and seg_prev - seg_start >= max(4, width * 0.02):
                    line_spans.append((y, seg_start, seg_prev, seg_count))
                seg_start = seg_prev = x
                seg_count = 1
        if seg_count >= max(3, width // 200) and seg_prev - seg_start >= max(4, width * 0.02):
            line_spans.append((y, seg_start, seg_prev, seg_count))

    # Merge vertically adjacent spans that overlap horizontally. Keep vertical gap
    # tight (<= 1 blank row) so stacked bilingual lines stay distinct.
    active: list[list[int]] = []
    for y, x0, x1, _ in line_spans:
        merged = False
        for box in active:
            if y <= box[3] + 2 and min(x1, box[2]) >= max(x0, box[0]) - max_gap // 2:
                box[0] = min(box[0], x0)
                box[2] = max(box[2], x1)
                box[3] = y
                merged = True
                break
        if not merged:
            active.append([x0, y, x1, y])

    regions = []
    pad_x = max(2, width // 160)
    pad_y = max(1, height // 240)
    for x0, y0, x1, y1 in active:
        rh = y1 - y0 + 1
        rw = x1 - x0 + 1
        if not (max(4, int(height * 0.015)) <= rh <= int(height * 0.16)
                and max(6, int(width * 0.02)) <= rw <= int(width * 0.96)):
            continue
        if not _text_like(rows, x0, y0, x1, y1, width, dark_frame):
            continue
        bx0 = max(0.0, (x0 - pad_x) / width)
        by0 = max(0.0, (y0 - pad_y) / height)
        bx1 = min(1.0, (x1 + pad_x + 1) / width)
        by1 = min(1.0, (y1 + pad_y + 1) / height)
        cx = (bx0 + bx1) / 2.0
        cy = (by0 + by1) / 2.0
        in_black_bar = bool(
            picture is not None and (cy >= picture[3] or cy <= picture[1])
        )
        centered = abs(cx - 0.5) <= 0.14 or (bx0 < 0.45 and bx1 > 0.55)
        corner = (bx1 <= 0.34 or bx0 >= 0.66)
        sig = _signature_bits(rows, x0, y0, x1, y1, dark_frame)
        regions.append({
            "box": [round(bx0, 4), round(by0, 4), round(bx1, 4), round(by1, 4)],
            "center_x": round(cx, 4),
            "center_y": round(cy, 4),
            "width_share": round(bx1 - bx0, 4),
            "height_share": round(by1 - by0, 4),
            "in_black_bar": in_black_bar,
            "centered": centered,
            "corner": corner,
            "signature": sig,
        })
    return {"active_picture": picture, "regions": regions}


def _consensus_picture(pictures: Sequence[list[float] | None]) -> list[float] | None:
    valid = [p for p in pictures if p is not None]
    if not valid:
        return None
    valid_top = sorted(p[1] for p in valid)
    valid_bot = sorted(p[3] for p in valid)
    mid = len(valid) // 2
    return [0.0, round(valid_top[mid], 4), 1.0, round(valid_bot[mid], 4)]


def _vertical_overlap_ratio(a: Sequence[float], b: Sequence[float]) -> float:
    ov = min(a[3], b[3]) - max(a[1], b[1])
    if ov <= 0:
        return 0.0
    return ov / max(1e-6, min(a[3] - a[1], b[3] - b[1]))


def _is_credits_frame(regions: Sequence[dict[str, Any]]) -> bool:
    """Detect dense multi-row credits screens (>= 4 stacked rows across picture)."""
    if len(regions) < 4:
        return False
    ys = sorted(r["center_y"] for r in regions)
    return (ys[-1] - ys[0]) >= 0.25


def _detect_scrolling_credits(samples: Sequence[dict[str, Any]]) -> set[tuple[int, int]]:
    """Flag regions that move monotonically upward with similar shape across consecutive samples."""
    flagged: set[tuple[int, int]] = set()
    for i in range(len(samples) - 1):
        dt = samples[i + 1]["time_s"] - samples[i]["time_s"]
        if not 0 < dt <= 4.0:
            continue
        for j, r1 in enumerate(samples[i]["regions"]):
            for k, r2 in enumerate(samples[i + 1]["regions"]):
                dy = r1["center_y"] - r2["center_y"]  # upward motion > 0
                if (0.02 <= dy <= 0.35
                        and abs(r1["center_x"] - r2["center_x"]) <= 0.06
                        and abs(r1["height_share"] - r2["height_share"]) <= 0.02
                        and signature_similarity(r1["signature"], r2["signature"]) >= 0.55):
                    flagged.add((i, j))
                    flagged.add((i + 1, k))
    return flagged


def detect_burned_captions_from_samples(
    samples: Sequence[dict[str, Any]],
    *,
    source_language: str,
    language_probe: Callable[[dict[str, Any], list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
    min_recurring_samples: int = MIN_RECURRING_SAMPLES,
) -> dict[str, Any]:
    """Decide from bounded sampled frames whether source-language dialogue captions recur.

    Each item in ``samples`` must contain ``time_s``, ``active_picture`` (or None),
    and ``regions`` (as produced by ``extract_frame_regions``).
    When ``language_probe`` is supplied, it is called ONLY for candidate recurring
    caption bands (never when no band exists), receiving ``(band_summary, chosen_samples)``
    and returning a list of ``{"time_s", "text", "kind", "language"}`` dicts.
    """
    lang = language_code(source_language)
    if not lang:
        raise ValueError("source_language must be a non-empty language code")

    ordered = sorted(samples, key=lambda s: s["time_s"])
    picture = _consensus_picture([s.get("active_picture") for s in ordered])
    scrolling = _detect_scrolling_credits(ordered)

    # Cluster non-credits regions by vertical band (tight y0/y1 tolerance so
    # stacked bilingual rows remain separate bands).
    clusters: list[dict[str, Any]] = []
    credits_sample_count = 0
    for si, sample in enumerate(ordered):
        regs = sample.get("regions", [])
        if _is_credits_frame(regs):
            credits_sample_count += 1
            continue
        for ri, reg in enumerate(regs):
            if (si, ri) in scrolling:
                continue
            y0, y1 = reg["box"][1], reg["box"][3]
            matched_cluster = None
            for cl in clusters:
                if (abs(cl["y0"] - y0) <= BAND_EDGE_TOLERANCE
                        and abs(cl["y1"] - y1) <= BAND_EDGE_TOLERANCE
                        and bool(cl["corner_anchor"]) == bool(reg["corner"])):
                    matched_cluster = cl
                    break
            if matched_cluster is None:
                matched_cluster = {
                    "y0": y0,
                    "y1": y1,
                    "corner_anchor": bool(reg["corner"]),
                    "items": [],
                }
                clusters.append(matched_cluster)
            matched_cluster["items"].append({"sample_index": si, "time_s": sample["time_s"], **reg})

    candidate_bands: list[dict[str, Any]] = []
    rejected_bands: list[dict[str, Any]] = []

    for cl in clusters:
        items = cl["items"]
        distinct_samples = len({it["sample_index"] for it in items})
        ys0 = sorted(it["box"][1] for it in items)
        ys1 = sorted(it["box"][3] for it in items)
        xs0 = min(it["box"][0] for it in items)
        xs1 = max(it["box"][2] for it in items)
        mid = len(items) // 2
        band_box = [round(xs0, 4), round(ys0[mid], 4), round(xs1, 4), round(ys1[mid], 4)]
        med_h = round(ys1[mid] - ys0[mid], 4)
        centered_ratio = sum(1 for it in items if it["centered"]) / len(items)
        corner_ratio = sum(1 for it in items if it["corner"]) / len(items)
        black_bar_ratio = sum(1 for it in items if it["in_black_bar"]) / len(items)

        # Measure shape diversity vs static persistence (watermark detection).
        unique_sigs: list[int] = []
        for it in items:
            if all(signature_similarity(it["signature"], u) < 0.88 for u in unique_sigs):
                unique_sigs.append(it["signature"])
        static_pairs = 0
        total_pairs = max(0, len(items) - 1)
        for a, b in zip(items, items[1:]):
            if (signature_similarity(a["signature"], b["signature"]) >= STATIC_SIMILARITY_FLOOR
                    and abs(a["box"][0] - b["box"][0]) <= 0.02
                    and abs(a["box"][2] - b["box"][2]) <= 0.02):
                static_pairs += 1
        static_ratio = static_pairs / total_pairs if total_pairs else 0.0

        summary = {
            "box": band_box,
            "sample_count": distinct_samples,
            "unique_shapes": len(unique_sigs),
            "static_ratio": round(static_ratio, 4),
            "centered_ratio": round(centered_ratio, 4),
            "corner_ratio": round(corner_ratio, 4),
            "in_black_bar_ratio": round(black_bar_ratio, 4),
            "median_height": med_h,
            "sample_times_s": sorted({round(it["time_s"], 3) for it in items}),
            "_items": items,
        }

        if distinct_samples < min_recurring_samples:
            continue
        if corner_ratio >= 0.6:
            rejected_bands.append({**{k: v for k, v in summary.items() if k != "_items"}, "reason": "corner_watermark"})
            continue
        if static_ratio >= 0.85 and len(unique_sigs) <= 1:
            rejected_bands.append({**{k: v for k, v in summary.items() if k != "_items"}, "reason": "static_watermark"})
            continue
        if band_box[3] <= 0.55:
            rejected_bands.append({**{k: v for k, v in summary.items() if k != "_items"}, "reason": "upper_frame_region"})
            continue
        if not (0.015 <= med_h <= 0.12):
            rejected_bands.append({**{k: v for k, v in summary.items() if k != "_items"}, "reason": "non_caption_height"})
            continue
        if centered_ratio < 0.6:
            rejected_bands.append({**{k: v for k, v in summary.items() if k != "_items"}, "reason": "not_centered"})
            continue
        candidate_bands.append(summary)

    # Order bottom-most band first (standard dialogue caption position).
    candidate_bands.sort(key=lambda b: (-b["box"][3], -b["sample_count"]))

    # Detect stacked bilingual bands (two recurring centered lower bands with
    # small vertical gap and co-occurring samples).
    bilingual_stack = False
    for i in range(len(candidate_bands)):
        for j in range(i + 1, len(candidate_bands)):
            low, high = candidate_bands[i], candidate_bands[j]
            if low["box"][1] < high["box"][1]:
                low, high = high, low
            gap = low["box"][1] - high["box"][3]
            shared_times = set(low["sample_times_s"]) & set(high["sample_times_s"])
            if -0.01 <= gap <= BILINGUAL_MAX_GAP and len(shared_times) >= 2:
                bilingual_stack = True
                break
        if bilingual_stack:
            break

    public_candidates = [{k: v for k, v in b.items() if k != "_items"} for b in candidate_bands]
    base_doc = {
        "schema": DETECTION_SCHEMA,
        "source_language": lang,
        "sampled_frame_count": len(ordered),
        "credits_frame_count": credits_sample_count,
        "scrolling_region_count": len(scrolling),
        "active_picture": picture,
        "bilingual_stack_detected": bilingual_stack,
        "candidate_bands": public_candidates,
        "selected_band": None,
        "rejected_bands": rejected_bands,
        "probe_evidence": [],
        "probe_requests": 0,
    }

    if not candidate_bands:
        reason = "credits_only" if (credits_sample_count > 0 or scrolling) else (
            "watermark_only" if rejected_bands else "no_recurring_caption_band"
        )
        return {**base_doc, "decision": "absent", "reason": reason}

    if language_probe is None:
        return {**base_doc, "decision": "unknown", "reason": "recurring_band_unverified_language"}

    # Probe each candidate band (bounded to MAX_PROBE_CROPS distinct samples per band).
    probe_evidence = []
    probe_requests = 0
    selected = None
    saw_wrong_language = False
    saw_inconclusive = False

    for band in candidate_bands:
        chosen = []
        seen_sigs: list[int] = []
        for it in band["_items"]:
            if all(signature_similarity(it["signature"], s) < 0.85 for s in seen_sigs):
                seen_sigs.append(it["signature"])
                chosen.append({k: v for k, v in it.items() if k != "signature"})
                if len(chosen) >= MAX_PROBE_CROPS:
                    break
        pub_band = {k: v for k, v in band.items() if k != "_items"}
        probe_requests += 1
        responses = language_probe(pub_band, chosen)
        confirmed_dialogue = 0
        wrong_lang_hits = 0
        non_dialogue_hits = 0
        band_records = []
        for resp in responses or []:
            text = str(resp.get("text") or "").strip()
            kind = str(resp.get("kind") or "")
            reported_lang = language_code(resp.get("language"))
            script_ok = matches_language_script(text, lang) if text else False
            lang_ok = (reported_lang == lang) and script_ok
            is_dialogue = kind == "dialogue" and lang_ok and not non_dialogue_literal(text)
            if is_dialogue:
                confirmed_dialogue += 1
            elif text and not lang_ok:
                wrong_lang_hits += 1
            elif text:
                non_dialogue_hits += 1
            band_records.append({
                "time_s": resp.get("time_s"),
                "kind": kind,
                "reported_language": reported_lang,
                "script_match": script_ok,
                "admitted": is_dialogue,
            })
        probe_evidence.append({
            "band_box": pub_band["box"],
            "probed_samples": len(chosen),
            "confirmed_dialogue": confirmed_dialogue,
            "wrong_language_hits": wrong_lang_hits,
            "non_dialogue_hits": non_dialogue_hits,
            "records": band_records,
        })
        needed = 2 if len(chosen) >= 2 else 1
        if confirmed_dialogue >= needed and selected is None:
            selected = pub_band
        elif wrong_lang_hits > 0:
            saw_wrong_language = True
            rejected_bands.append({**pub_band, "reason": "wrong_language_captions"})
        elif non_dialogue_hits > 0:
            rejected_bands.append({**pub_band, "reason": "non_dialogue_text"})
        else:
            saw_inconclusive = True

    base_doc["probe_evidence"] = probe_evidence
    base_doc["probe_requests"] = probe_requests
    base_doc["rejected_bands"] = rejected_bands

    if selected is not None:
        return {**base_doc, "decision": "present", "reason": "confirmed_source_language_dialogue_band",
                "selected_band": selected}
    if saw_wrong_language and not saw_inconclusive:
        return {**base_doc, "decision": "absent", "reason": "wrong_language_captions"}
    if not saw_inconclusive:
        return {**base_doc, "decision": "absent", "reason": "no_source_language_dialogue_band"}
    return {**base_doc, "decision": "unknown", "reason": "language_probe_inconclusive"}


def sample_video_for_detection(
    media_path: Path | str,
    *,
    duration_s: float,
    sample_count: int = DEFAULT_SAMPLE_COUNT,
    width: int = SAMPLE_WIDTH,
) -> list[dict[str, Any]]:
    """Extract bounded grayscale samples from a media file via FFmpeg."""
    if not math.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("duration_s must be positive and finite")
    if visual_stream_index(media_path) is None:
        return []
    probe = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "V:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", str(media_path)],
        text=True, timeout=30,
    ).strip().split(",")
    vw, vh = int(probe[0]), int(probe[1])
    out_w = min(width, vw)
    out_h = max(32, round(out_w * vh / vw) & ~1)
    # Sample uniformly inside [2%, 98%] of the recording.
    margin = duration_s * 0.02
    span = max(0.1, duration_s - 2 * margin)
    count = max(1, min(sample_count, int(duration_s)))
    times = [round(margin + span * (i + 0.5) / count, 3) for i in range(count)]
    samples = []
    for t in times:
        raw = subprocess.check_output(
            ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{t:.3f}", "-i", str(media_path),
             "-map", "0:V:0", "-frames:v", "1", "-vf", f"scale={out_w}:{out_h}:flags=area,format=gray",
             "-an", "-f", "rawvideo", "-threads", "1", "pipe:1"],
            timeout=30,
        )
        if len(raw) != out_w * out_h:
            continue
        obs = extract_frame_regions(raw, out_w, out_h)
        samples.append({"time_s": t, **obs})
    return samples


def _overlap_s(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def classify_segment(
    segment: dict[str, Any],
    detection: dict[str, Any],
    *,
    duration_s: float | None = None,
    utterances: Sequence[dict[str, Any]] | None = None,
    ad_intervals: Sequence[tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Deterministically classify one extracted text segment.

    Returns a new dict with ``segment_kind`` in ``SEGMENT_KINDS`` and
    ``classification_reasons`` (list of deterministic reasons).
    """
    box = segment["box"]
    x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    w = x1 - x0
    h = y1 - y0
    start_s = float(segment["start_s"])
    end_s = float(segment["end_s"])
    dur = max(0.0, end_s - start_s)
    lang = language_code(detection.get("source_language"))
    selected = detection.get("selected_band")
    rejected = detection.get("rejected_bands") or []
    text = segment.get("text")

    speech_ov = 0.0
    if utterances is not None:
        for utt in utterances:
            us, ue = utt.get("source_start"), utt.get("source_end")
            if us is not None and ue is not None:
                speech_ov += _overlap_s(start_s, end_s, float(us), float(ue))

    def result(kind: str, reasons: list[str]) -> dict[str, Any]:
        out = {**segment, "segment_kind": kind, "classification_reasons": reasons}
        if utterances is not None:
            out["speech_overlap_s"] = round(speech_ov, 3)
        return out

    # 1. Advertisements: explicit ad span or top/corner promo banner.
    if ad_intervals and any(_overlap_s(start_s, end_s, a, b) >= 0.5 * max(dur, 1e-6) for a, b in ad_intervals):
        return result("advertisement", ["within_ad_interval"])
    if segment.get("is_advertisement"):
        return result("advertisement", ["marked_advertisement"])
    if y1 <= 0.18 and w >= 0.55 and (selected is None or _vertical_overlap_ratio(box, selected["box"]) < 0.2):
        return result("advertisement", ["top_wide_banner"])

    # 2. Credits: scrolling motion, dense multi-row stack, or vertical edge column.
    if segment.get("scrolling"):
        return result("credits", ["scrolling_motion"])
    if int(segment.get("concurrent_regions") or 1) >= 4:
        return result("credits", ["multi_row_credits_stack"])
    if (x1 <= 0.34 or x0 >= 0.66) and h > w * 1.15:
        return result("credits", ["vertical_edge_credits_column"])

    # 3. Persistent static watermark / corner logo / invalid duration.
    if segment.get("static_across_recording") or dur > MAX_CAPTION_DURATION_S:
        return result("other", ["persistent_static_duration"])
    if dur < MIN_CAPTION_DURATION_S:
        return result("other", ["below_min_duration"])

    # 4. Script mismatch or explicitly rejected band (e.g. bilingual translation row or watermark).
    if isinstance(text, str) and text.strip() and lang and not matches_language_script(text, lang):
        return result("other", ["script_mismatch"])
    for rb in rejected:
        rbox = rb["box"]
        if (_vertical_overlap_ratio(box, rbox) >= 0.5
                and min(x1, rbox[2]) > max(x0, rbox[0])):
            if selected is None or _vertical_overlap_ratio(box, selected["box"]) < _vertical_overlap_ratio(box, rbox):
                return result("other", [f"rejected_band:{rb.get('reason', 'unknown')}"])

    # 5. Corner non-band text is watermark/other.
    if x1 <= 0.34 or x0 >= 0.66:
        return result("other", ["corner_non_band"])

    # 6. Check against confirmed recurring dialogue band.
    if selected is not None:
        sbox = selected["box"]
        sh = max(1e-4, sbox[3] - sbox[1])
        scy = (sbox[1] + sbox[3]) / 2.0
        v_ov = _vertical_overlap_ratio(box, sbox)
        in_band = (v_ov >= 0.45) or (abs(cy - scy) <= 0.55 * sh)
        line_count = int(segment.get("line_count") or 1)
        centered = abs(cx - 0.5) <= 0.16 or (x0 < 0.45 and x1 > 0.55)
        height_ok = 0.55 * sh <= h <= 1.65 * sh

        if in_band and centered and height_ok and line_count == 1:
            reasons = ["matches_selected_dialogue_band"]
            if utterances is not None:
                reasons.append("speech_corroborated" if speech_ov > 0 else "no_asr_overlap")
            return result("dialogue_caption", reasons)

        # Centered non-band or oversized/multi-line interior text -> story/title/quote card.
        if line_count >= 2 and h > 1.65 * sh:
            return result("card", ["multi_line_oversized_card"])
        if h >= 1.75 * sh:
            return result("card", ["oversized_typography_card"])
        if not in_band and 0.12 <= cy <= 0.88:
            return result("card", ["outside_dialogue_band_interior_card"])

    # Without a confirmed dialogue band, centered picture-interior text is a card.
    if (abs(cx - 0.5) <= 0.20) and (0.15 <= cy <= 0.85) and (h >= 0.04):
        return result("card", ["isolated_interior_card"])

    return result("other", ["unclassified_non_dialogue"])


def classify_segments(
    segments: Sequence[dict[str, Any]],
    detection: dict[str, Any],
    *,
    duration_s: float | None = None,
    utterances: Sequence[dict[str, Any]] | None = None,
    ad_intervals: Sequence[tuple[float, float]] | None = None,
) -> list[dict[str, Any]]:
    return [
        classify_segment(seg, detection, duration_s=duration_s, utterances=utterances, ad_intervals=ad_intervals)
        for seg in segments
    ]

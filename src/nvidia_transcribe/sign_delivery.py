"""Placement and delivery of translated on-screen signs (#144 J3).

Signs are added to a finished dialogue render. Dialogue text, timing and
position are never changed for a sign: the sign takes the free space nearest
the place it wants (its track position tag, otherwise the top of the frame),
clear of displayed dialogue, burned-in caption reservations, other signs and
text seen in the picture while the card is up. Where picture text leaves no
room, the sign goes where it covers least of it. One without free space is left out of the ASS and reported.

``without_signs`` is the inverse. Delivery checks remove exactly the reported
signs, then check the remaining dialogue under the ordinary rules.
"""
from __future__ import annotations

from dataclasses import replace
import math
import re
from typing import Any

from nvidia_transcribe.subtitles import (
    SubtitleConfig, SubtitleCue, _ass_escape, _ass_timestamp, _srt_timestamp, wrap_subtitle_lines)

STYLE = "Sign"
# Smaller than dialogue, so a card is not mistaken for speech and fits more text.
SIGN_FONT_SHARE = 0.77
SIGN_CHARS = 60
SIGN_LINES = 3
# Room for one missed line and its spacing.
BLOCK_GAP_LINES = 2.5
_SENTENCE_END = re.compile(r"[.!?…][\"'”’)\]]*$")
_SRT_BLOCK = re.compile(r"\n\n(?=\d+\n\d{2,}:\d{2}:\d{2},\d{3} --> )")


def wrapped(text: str, chars: int = SIGN_CHARS, lines: int = SIGN_LINES) -> list[str]:
    return wrap_subtitle_lines(text, chars, lines)


def pages(text: str, chars: int = SIGN_CHARS, lines: int = SIGN_LINES, *, bracketed: bool = False) -> list[str]:
    """The fewest pages within the line limits, evenly filled and broken at sentence ends where possible.

    A card's time is shared between its pages, so a short leftover page would
    only flash; even pages stay up equally long.
    """
    words = text.split()

    def fits(a, b):
        page = " ".join(words[a:b])
        rows = wrapped(f"[{page}]" if bracketed else page, chars, lines)
        # A single word longer than a line cannot be broken.
        return b - a == 1 or (len(rows) <= lines and max(map(len, rows)) <= chars)

    # best[k][b]: cheapest way to put the first b words on k pages.
    best: list[dict[int, tuple[float, int]]] = [{0: (0.0, 0)}]
    sizes = [0]
    for word in words:
        sizes.append(sizes[-1] + len(word) + 1)
    reach = {}
    for a in range(len(words)):
        b = a + 1
        while b < len(words) and fits(a, b + 1):
            b += 1
        reach[a] = b
    count = at = 0
    while at < len(words):
        at, count = reach[at], count + 1
    even = sizes[-1] / max(count, 1)
    for _ in range(count):
        row: dict[int, tuple[float, int]] = {}
        for a, (cost, _) in best[-1].items():
            for b in range(a + 1, reach.get(a, a) + 1):
                last = words[b - 1]
                broken = 0 if b == len(words) or _SENTENCE_END.search(last) else .1 if last[-1] in ",;:" else .3
                total = cost + 2 * ((sizes[b] - sizes[a] - even) / even) ** 2 + broken
                if b not in row or total < row[b][0]:
                    row[b] = (total, a)
        best.append(row)
    cuts = [len(words)]
    for row in reversed(best[1:]):
        cuts.append(row[cuts[-1]][1])
    cuts.reverse()
    return [" ".join(words[a:b]) for a, b in zip(cuts, cuts[1:])]


def _spans(texts: list[str], start: float, end: float, limit: float | None) -> list[tuple[float, float]] | None:
    """Page times in proportion to their text, inside the card's own time."""
    lo = math.ceil(start * 100 - 1e-6)
    hi = math.floor((end if limit is None else min(end, limit)) * 100 + 1e-6)
    if hi - lo < len(texts):
        return None
    total, seen, cuts = sum(map(len, texts)), 0, [lo]
    for n, text in enumerate(texts, 1):
        seen += len(text)
        cut = lo + round((hi - lo) * seen / total)
        cuts.append(min(max(cut, cuts[-1] + 1), hi - (len(texts) - n)))
    return [(a / 100, b / 100) for a, b in zip(cuts, cuts[1:])]


def _rows(sign, texts, spans, chars, lines, *, bracketed=False):
    return [{"cue_id": sign["cue_id"], "class": sign["class"], "page": n, "pages": len(texts),
             "start": a, "end": b, "text": text,
             "lines": wrapped(f"[{text}]" if bracketed else text, chars, lines),
             "cps": round(len(text) / (b - a), 1)}
            for n, (text, (a, b)) in enumerate(zip(texts, spans), 1)]


# --- ASS ------------------------------------------------------------------------

def _sign_config(cfg: SubtitleConfig) -> SubtitleConfig:
    return replace(cfg, font_size=round(cfg.font_size * SIGN_FONT_SHARE), max_chars=SIGN_CHARS, max_lines=SIGN_LINES)


def _style_line(cfg: SubtitleConfig) -> str:
    """Same metrics as the measured probe, distinct colour."""
    box = cfg.ass_opaque_box
    return (f"Style: {STYLE},{cfg.font_name},{_sign_config(cfg).font_size},&H00A8E4FF,&H000000FF,&H00000000,"
            f"{'&H96000000' if box else '&H64000000'},0,0,0,0,100,100,0,0,{4 if box else 1},"
            f"{1.5 if box else cfg.outline},{0.0 if box else cfg.shadow},8,{cfg.margin_h},{cfg.margin_h},{cfg.margin_v},1")


def _event_line(row: dict[str, Any]) -> str:
    x, y = row["position"]
    return (f"Dialogue: 0,{_ass_timestamp(row['start'])},{_ass_timestamp(row['end'])},{STYLE},,0,0,0,,"
            + r"{\an5\pos(" + f"{x},{y}" + ")}" + _ass_escape("\n".join(row["lines"])))


def _dialogue_boxes(lineage, cfg: SubtitleConfig):
    """Displayed dialogue as (start, end, box); explicit layouts reserve the lane's block."""
    width, height = cfg.play_res
    boxes = []
    for row in lineage:
        if row["disposition"] != "displayed":
            continue
        start, end = row["display_interval"]
        if row["ass_bounds"] is not None:
            boxes.append((start, end, tuple(row["ass_bounds"])))
            continue
        count = max(cfg.max_lines, len(wrap_subtitle_lines(row["text"], cfg.max_chars, cfg.max_lines)))
        tall = math.ceil(count * cfg.font_size * 1.25)
        if row["lane"] == 0:
            low = height - (cfg.raised_main_margin_v if cfg.ass_layout == "raised_main" else cfg.margin_v)
            boxes.append((start, end, (0, low - tall, width, low)))
        else:
            top = cfg.margin_v + (0 if row["lane"] == 1 else cfg.font_size * 2 + 18)
            boxes.append((start, end, (0, top, width, top + tall)))
    return boxes


def _placed(where, width: int, tall: int, cfg: SubtitleConfig, gap: int):
    """The left and top edges a block wants: at its track position, else top centre."""
    frame_w, frame_h = cfg.play_res
    alignment = (where or {}).get("alignment", 8)
    column, row = (alignment - 1) % 3, (alignment - 1) // 3
    x = where["x"] * frame_w if where and "x" in where else (cfg.margin_h, frame_w / 2, frame_w - cfg.margin_h)[column]
    y = where["y"] * frame_h if where and "y" in where else (frame_h - cfg.margin_v, frame_h / 2, cfg.margin_v)[row]
    left = x - (0, width / 2, width)[column]
    top = y - (tall, tall / 2, 0)[row]
    return (round(min(max(left, gap), max(gap, frame_w - gap - width))),
            round(min(max(top, gap), max(gap, frame_h - gap - tall))))


def _text_blocks(bands):
    """Lines close enough to belong to one text; short lines between them go undetected."""
    blocks: list[tuple[int, int]] = []
    line = 0
    for a, b in sorted(bands):
        if blocks and a - blocks[-1][1] <= BLOCK_GAP_LINES * max(line, b - a):
            blocks[-1] = (blocks[-1][0], max(blocks[-1][1], b))
        else:
            blocks.append((a, b))
        line = b - a
    return blocks


def _free_top(wanted: int, tall: int, regions, blocks, gap: int) -> int | None:
    """The free top edge nearest the wanted one."""
    return min(_free_tops(wanted, tall, regions, blocks, gap), key=lambda y: (abs(y - wanted), y), default=None)


def _free_tops(wanted: int, tall: int, regions, blocks, gap: int):
    """The nearest free top edge within each free stretch."""
    choices = []
    for lo, hi in regions:
        free = [(lo, hi)]
        for a, b in blocks:
            free = [piece for l, h in free for piece in ((l, min(h, a - gap)), (max(l, b + gap), h))
                    if piece[1] > piece[0]]
        choices += [min(max(wanted, l), h - tall) for l, h in free if h - l >= tall]
    return choices


def _least_covered_top(wanted: int, tall: int, regions, blocks, text, gap: int) -> int | None:
    tops = {y for lo, hi in regions for start in range(lo, hi - tall + 1, 4)
            for y in _free_tops(start, tall, [(lo, hi)], blocks, gap)}
    return min(tops, key=lambda y: (sum(max(0, min(y + tall, b) - max(y, a)) for a, b in text), abs(y - wanted), y),
               default=None)


def _place_ass(signs, cfg, observation, lineage, limit, withheld):
    from nvidia_transcribe.presentation import _regions, measure_blocks
    drafts = []
    for sign in signs:
        texts = pages(sign["english"])
        spans = _spans(texts, sign["start"], sign["end"], limit)
        if spans is None:
            withheld.append({"cue_id": sign["cue_id"], "format": "ass", "reason": "no_display_time"})
        else:
            drafts.append((sign, _rows(sign, texts, spans, SIGN_CHARS, SIGN_LINES)))
    flat = [row for _, rows in drafts for row in rows]
    if not flat:
        return []
    try:
        measured, _ = measure_blocks([SubtitleCue(row["cue_id"], row["start"], row["end"], row["text"], "",
                                                  display_order=n) for n, row in enumerate(flat)], _sign_config(cfg))
    except (OSError, RuntimeError, AttributeError, ValueError):
        # Without measurement a sign cannot be shown to be clear of dialogue.
        withheld += [{"cue_id": sign["cue_id"], "format": "ass", "reason": "placement_measurement_unavailable"}
                     for sign, _ in drafts]
        return []
    gap = max(8, round(cfg.play_res[1] * .012))
    taken = _dialogue_boxes(lineage, cfg)
    # Give time jumps and places priority when screen space is short (#157 Q3).
    indexed_drafts = []
    offset = 0
    for idx, (sign, rows) in enumerate(drafts):
        prio = 0 if (sign.get("class") in ("time_jump", "place") or sign.get("card_class") in ("time_jump", "place")) else 1
        indexed_drafts.append((prio, idx, offset, sign, rows))
        offset += len(rows)
    indexed_drafts.sort(key=lambda item: (item[0], item[1]))
    placed = []
    for _, _, base_n, sign, rows in indexed_drafts:
        boxes = [measured.get(base_n + k) for k in range(len(rows))]
        where = sign.get("position")
        # All pages of a card share one block, so the card stays in one place.
        width = max((b[2] - b[0] for b in boxes if b), default=0)
        tall = max((b[3] - b[1] for b in boxes if b), default=0)
        if None in boxes or width > cfg.play_res[0] - 2 * gap:
            withheld.append({"cue_id": sign["cue_id"], "format": "ass", "reason": "unmeasurable_or_too_wide"})
            continue
        start, end = rows[0]["start"], rows[-1]["end"]
        left, wanted = _placed(where, width, tall, cfg, gap)
        blocks = [(b[1], b[3]) for a, z, b in taken
                  if a < end and z > start and b[0] < left + width and b[2] > left]
        seen = sign.get("picture_text")
        frame_w, frame_h = cfg.play_res
        text = [(math.floor(b[1] * frame_h), math.ceil(b[3] * frame_h))
                for b in (seen or {}).get("regions", [])
                if b[0] * frame_w < left + width and b[2] * frame_w > left]
        regions = _regions(cfg, observation, start, end, floor=frame_h - gap if seen else None)[0]
        top = _free_top(wanted, tall, regions, blocks + _text_blocks(text), gap)
        over = top is None and bool(text)
        if over:
            top = _least_covered_top(wanted, tall, regions, blocks, text, gap)
        if top is None:
            withheld.append({"cue_id": sign["cue_id"], "format": "ass", "reason": "no_free_region"})
            continue
        column, line = divmod((where or {}).get("alignment", 8) - 1, 3)[::-1]
        for row, b in zip(rows, boxes):
            w, h = b[2] - b[0], b[3] - b[1]
            x0 = left + (0, (width - w) // 2, width - w)[column]
            y0 = top + (tall - h, (tall - h) // 2, 0)[line]
            row.update(position=[x0 - b[0], y0 - b[1]], bounds=[x0, y0, x0 + w, y0 + h],
                       placement="track_position" if where else "top", moved_px=top - wanted,
                       **({"over_picture_text": True} if over else {}))
        taken.append((start, end, (left, top, left + width, top + tall)))
        placed += rows
    return placed


def _ass_with_signs(text: str, rows, cfg) -> str:
    marker = "\n\n[Events]\n"
    head, events = text.split(marker, 1)
    return (head + "\n" + _style_line(cfg) + marker + events
            + "".join(_event_line(row) + "\n" for row in rows))


# --- SRT ------------------------------------------------------------------------

def _srt_blocks(text: str) -> list[str]:
    """Block bodies (time line and text) without their numbers."""
    return [b.split("\n", 1)[1] for b in _SRT_BLOCK.split(text.removesuffix("\n"))] if text else []


def _srt_text(bodies: list[str]) -> str:
    return "\n".join(f"{n}\n{body}\n" for n, body in enumerate(bodies, 1))


def _srt_body(row) -> str:
    return f"{_srt_timestamp(row['start'])} --> {_srt_timestamp(row['end'])}\n" + "\n".join(row["lines"])


def _srt_with_signs(text: str, rows) -> str:
    """Numbered in start order; at equal starts dialogue comes first."""
    def start(body):
        h, m, s = body.split(" --> ", 1)[0].replace(",", ".").split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)
    merged = [(start(body), 0, body, None) for body in _srt_blocks(text)]
    merged += [(row["start"], 1, _srt_body(row), row) for row in rows]
    merged.sort(key=lambda item: item[:2])
    for n, (_, _, _, row) in enumerate(merged, 1):
        if row is not None:
            row["index"] = n
    return _srt_text([body for _, _, body, _ in merged])


# --- delivery ---------------------------------------------------------------------

def add_signs(files: dict[str, str], document: dict[str, Any] | None, *, config: SubtitleConfig,
              observation, lineage, duration_s: float | None,
              formats=("srt", "ass")) -> tuple[dict[str, str], dict[str, Any] | None]:
    """The rendered texts with their signs, and the report; (files, None) without signs.

    ``config`` is the effective one of the dialogue render and ``lineage`` its
    ASS lineage. ``formats`` names the formats that carry signs.
    """
    entries = (document or {}).get("signs") or []
    if not entries:
        return files, None
    report: dict[str, Any] = {"ass": [], "srt": [], "withheld": [
        {"cue_id": s["cue_id"], "reason": "unavailable" if s["english"] is None else "promotion"}
        for s in entries if not s["deliver"]]}
    signs = sorted((s for s in entries if s["deliver"]), key=lambda s: (s["start"], s["end"]))
    result = dict(files)
    if "ass" in files and "ass" in formats:
        report["ass"] = _place_ass(signs, config, observation, lineage, duration_s, report["withheld"])
        if report["ass"]:
            result["ass"] = _ass_with_signs(files["ass"], report["ass"], config)
    if "srt" in files and "srt" in formats:
        for sign in signs:
            texts = pages(sign["english"], config.max_chars, SIGN_LINES, bracketed=True)
            spans = _spans(texts, sign["start"], sign["end"], duration_s)
            if spans is None:
                report["withheld"].append({"cue_id": sign["cue_id"], "format": "srt", "reason": "no_display_time"})
            else:
                report["srt"] += _rows(sign, texts, spans, config.max_chars, SIGN_LINES, bracketed=True)
        report["srt"].sort(key=lambda r: r["start"])
        if report["srt"]:
            result["srt"] = _srt_with_signs(files["srt"], report["srt"])
    return result, report


def without_signs(data: bytes, fmt: str, report: dict[str, Any] | None) -> bytes:
    """The dialogue-only file; ValueError unless the reported signs are exactly there."""
    rows = (report or {}).get(fmt) or []
    if not rows:
        return data
    text = data.decode("utf-8")
    if fmt == "srt":
        bodies = _srt_blocks(text)
        indexes = [row["index"] for row in rows]
        if (len(set(indexes)) != len(rows) or any(type(n) is not int or not 1 <= n <= len(bodies) for n in indexes)
                or any(bodies[row["index"] - 1] != _srt_body(row) for row in rows)):
            raise ValueError("Physical sign text or timing mismatch")
        return _srt_text([b for n, b in enumerate(bodies, 1) if n not in set(indexes)]).encode("utf-8")
    lines = text.split("\n")
    styles = [n for n, line in enumerate(lines) if line.startswith(f"Style: {STYLE},")]
    events = [n for n, line in enumerate(lines)
              if line.startswith("Dialogue: ") and line.split(",", 4)[3] == STYLE]
    if len(styles) != 1 or [lines[n] for n in events] != [_event_line(row) for row in rows]:
        raise ValueError("Physical sign text, timing or position mismatch")
    drop = {*styles, *events}
    return "\n".join(line for n, line in enumerate(lines) if n not in drop).encode("utf-8")

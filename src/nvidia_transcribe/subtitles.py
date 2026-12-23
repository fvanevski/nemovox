"""Standalone English SRT and ASS subtitle compositor with speaker-aware lanes."""

from __future__ import annotations

import os
import math
import re
import heapq
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

from nvidia_transcribe import connected_units
from nvidia_transcribe.schedule_dwell import READING_HOLD

# A display overlap at most this long is resolved by trimming the earlier
# cue's discretionary tail rather than raising the next cue (#138 H3).
TRIVIAL_OVERLAP_S = .25
LANE_STABILITY_TRIM = "lane_stability_trim:"
# A reading hold yields to the next line rather than raise it, as long as the
# held line then still reads at or below this rate (#146 L1).
HOLD_CAP_CPS = 25.
READING_HOLD_CAP = "display_reading_hold_capped:"
from nvidia_transcribe.adaptive_admission import decision, requested

_SENTENCE_END_CHARS = frozenset(".?!。？！")
_CLAUSE_END_CHARS = frozenset(",;:—–、，；：")
_PHRASE_BREAK_WORDS = frozenset(
    {"and", "but", "or", "so", "yet", "because", "although", "while", "when", "where", "if", "that", "which", "who", "to", "for", "of", "in", "on", "at", "with", "before", "after"}
)


@dataclass(frozen=True)
class SubtitleConfig:
    max_chars: int = 42
    max_lines: int = 2
    min_display_s: float = 1.2
    max_display_s: float = 6.5
    target_cps: float = 18.0
    overlap_threshold_s: float = 0.4
    play_res: tuple[int, int] = (1920, 1080)
    font_name: str = "DejaVu Sans"
    font_size: int = 52
    margin_h: int = 54
    margin_v: int = 42
    raised_main_margin_v: int = 150
    ass_layout: str = "auto"  # "auto" | "standard" | "raised_main"
    ass_opaque_box: bool = False
    ass_max_lanes: int = 3
    outline: float = 2.5
    shadow: float = 1.2
    speaker_prefixes_in_srt_overlap: bool = False
    schedule_aware_dwell: bool | None = None
    constituent_srt_lines: bool | None = None


@dataclass
class SubtitleCue:
    """Display cue retaining immutable source utterance reference and acoustic bounds."""

    utterance_id: str
    start: float
    end: float
    text: str
    speaker: str
    raw_start: float | None = None
    raw_end: float | None = None
    lane: int = 0
    timing_status: str = "full"
    unrenderable: bool = False
    overflow: bool = False
    grouped_utterance_ids: list[str] = field(default_factory=list)
    source_turn_ids: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    translation_unit_id: str | None = None
    unit_occurrence_ids: list[str] = field(default_factory=list)
    display_occurrence_ids: list[str] = field(default_factory=list)
    source_intervals: list[tuple[float, float]] = field(default_factory=list)
    display_order: int = 0
    ass_position: tuple[int, int] | None = None
    ass_bounds: tuple[int, int, int, int] | None = None
    # Display-only provenance for a reallocated jointly reviewed passage.
    display_text_segments: tuple[tuple[str, int, int, str], ...] = ()
    # Allocated fragment intervals are display estimates, not word timing.
    display_allocation_basis: str | None = None
    # End before a reading hold extended this cue; None when not held.
    reading_hold_from: float | None = None


def _finite_nonneg(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f != f or f in (float("inf"), float("-inf")) or f < 0.0:
        return None
    return f


def _display_width(text: str) -> int:
    """Approximate visual display width (wide CJK characters count slightly wider for wrap safety)."""
    total = 0
    for ch in text:
        total += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return total


def wrap_subtitle_lines(text: str, max_chars: int = 42, max_lines: int = 2) -> list[str]:
    """Wrap subtitle text cleanly favoring phrase/punctuation breaks and balanced line widths."""
    cleaned = " ".join((text or "").replace("\n", " ").split()).strip()
    if not cleaned:
        return [""]
    if len(cleaned) <= max_chars and _display_width(cleaned) <= max_chars + 4:
        return [cleaned]

    words = cleaned.split(" ")
    if len(words) == 1:
        return [cleaned]

    # When target fits cleanly in 2 lines, search all split indices and pick highest-quality balanced split.
    if max_lines == 2 and len(cleaned) <= max_chars * 2 + 4:
        best_score = float("-inf")
        best_pair: tuple[str, str] | None = None
        for split in range(1, len(words)):
            l1 = " ".join(words[:split])
            l2 = " ".join(words[split:])
            if len(l1) > max_chars or len(l2) > max_chars:
                continue
            balance_penalty = abs(len(l1) - len(l2)) * 0.45
            break_bonus = 0.0
            last_char = l1.rstrip("\"'»)]}”’")[-1:]
            if last_char in _SENTENCE_END_CHARS:
                break_bonus += 16.0
            elif last_char in _CLAUSE_END_CHARS:
                break_bonus += 10.0
            elif words[split].lower() in _PHRASE_BREAK_WORDS:
                break_bonus += 4.5
            # Slight bottom-heavy preference (professional subtitling pyramid style)
            pyramid_bonus = 1.5 if len(l2) >= len(l1) else 0.0
            score = break_bonus + pyramid_bonus - balance_penalty
            if score > best_score:
                best_score = score
                best_pair = (l1, l2)
        if best_pair is not None:
            return [best_pair[0], best_pair[1]]

    # Greedy phrase-aware fallback for >2 lines or overly dense unbroken tokens
    lines: list[str] = []
    cur: list[str] = []
    for w in words:
        cand = " ".join(cur + [w])
        if cur and len(cand) > max_chars:
            lines.append(" ".join(cur))
            cur = [w]
        else:
            cur.append(w)
    if cur:
        lines.append(" ".join(cur))
    return lines


def _punctuation_chunks(text: str, budget: int, max_chars: int, max_lines: int) -> list[str]:
    """Split oversized subtitle text across sub-cues along sentence/clause/phrase boundaries."""
    words = [w for w in text.split(" ") if w]
    if not words:
        return [text]
    # Dynamic partition: first minimize fragment count, then avoid tiny
    # trailing fragments while rewarding grammatical break opportunities.
    # The character budget bounds the inner loop; a single oversized token
    # is retained and subsequently diagnosed, never discarded.
    n = len(words)
    best = [(0, 0.0, n)] * (n + 1)
    for i in range(n - 1, -1, -1):
        choices = []
        for j in range(i + 1, n + 1):
            candidate = " ".join(words[i:j])
            wrapped = wrap_subtitle_lines(candidate, max_chars, max_lines)
            fits = (len(candidate) <= budget and len(wrapped) <= max_lines
                    and all(len(line) <= max_chars for line in wrapped))
            if not fits and j > i + 1:
                break
            tail_count, tail_cost, _ = best[j]
            last = candidate.rstrip("\"'»)]}”’")[-1:]
            bonus = (100 if last in _SENTENCE_END_CHARS else
                     50 if last in _CLAUSE_END_CHARS else
                     20 if j < n and words[j].lower() in _PHRASE_BREAK_WORDS else 0)
            choices.append((1 + tail_count, len(candidate) ** 2 + tail_cost - bonus, j))
            if not fits:
                break
        best[i] = min(choices)
    chunks = []
    i = 0
    while i < n:
        j = best[i][2]
        chunks.append(" ".join(words[i:j]))
        i = j
    return chunks


# Extra temporal cuts use stronger boundaries than ordinary line wrapping.
# A conjunction alone is not proof of a new clause (e.g. a list of names).
_TEMPORAL_CLAUSE_STARTS = frozenset(
    {"but", "yet", "because", "although", "while", "when", "if", "so"}
)
_TEMPORAL_COORDINATE_STARTS = frozenset(
    {"i", "you", "he", "she", "we", "they", "it", "then", "now"}
)


def _temporal_break_bonus(words: list[str], j: int) -> int:
    last = words[j - 1].rstrip("\"'»)]}”’")[-1:]
    if last in _SENTENCE_END_CHARS:
        return 100
    if last in _CLAUSE_END_CHARS:
        return 60
    following = words[j].casefold()
    if following in _TEMPORAL_CLAUSE_STARTS:
        return 30
    if (following in {"and", "or"} and j + 1 < len(words)
            and words[j + 1].casefold() in _TEMPORAL_COORDINATE_STARTS):
        return 20
    return 0


def _temporal_partition_options(chunk: str, max_parts: int, cfg: SubtitleConfig):
    """Best meaningful subpartitions of one existing text-fit chunk by count.

    Preserve existing text boundaries. Never split tokens or repeat short
    utterances just to occupy a coarse native interval. Additional boundaries
    are heuristic grammatical opportunities, not acoustic alignment.
    """
    words = chunk.split()
    n = len(words)
    options = {1: (len(chunk) ** 2, (chunk,))}
    if n < 2 or max_parts < 2:
        return options
    breaks = {j: _temporal_break_bonus(words, j) for j in range(1, n)}
    breaks = {j: bonus for j, bonus in breaks.items() if bonus}
    if not breaks:
        return options
    # Original text-fit chunks bound the search. Keep the best partition
    # at each achievable fragment count; do not greedily choose a cut that
    # strands a later meaningful split.
    points = [0, *sorted(breaks), n]
    best = {n: {0: (0, ())}}
    for i in reversed(points[:-1]):
        states = {}
        for j in points:
            if j <= i:
                continue
            part = " ".join(words[i:j])
            # A one-word complete sentence can stand alone; a bare fragment
            # of a phrase cannot justify an additional temporal-only cut.
            if j - i == 1 and not (
                    any(ch.isalnum() for ch in part)
                    and part.rstrip("\"'»)]}”’")[-1:] in _SENTENCE_END_CHARS):
                continue
            wrapped = wrap_subtitle_lines(part, cfg.max_chars, cfg.max_lines)
            if (len(part) > cfg.max_chars * cfg.max_lines
                    or len(wrapped) > cfg.max_lines
                    or any(len(line) > cfg.max_chars for line in wrapped)):
                continue
            for count, (tail_cost, tail) in best.get(j, {}).items():
                count += 1
                if count > max_parts:
                    continue
                candidate = (len(part) ** 2 + tail_cost - breaks.get(j, 0),
                             (part, *tail))
                if count not in states or candidate < states[count]:
                    states[count] = candidate
        best[i] = states
    options.update({count: choice for count, choice in best[0].items() if count > 1})
    return options


def _partition_for_temporal_fit(chunks: list[str], span: float, cfg: SubtitleConfig) -> list[str]:
    """Refine a text partition only if its total dwell capacity is insufficient."""
    if span <= len(chunks) * cfg.max_display_s + 1e-9:
        return chunks
    # Limit the demand by the available word boundaries, not by an arbitrarily
    # long interval. Sparse/indivisible text remains an explicit limitation.
    max_possible = sum(max(1, len(chunk.split())) for chunk in chunks)
    required = (max_possible if span >= max_possible * cfg.max_display_s else
                max(len(chunks), math.ceil((span - 1e-9) / cfg.max_display_s)))
    extra = required - len(chunks)
    if extra <= 0:
        return chunks
    choices = [_temporal_partition_options(chunk, extra + 1, cfg) for chunk in chunks]
    counts = [1] * len(chunks)
    queue = []

    def enqueue(i):
        count = counts[i]
        options = choices[i]
        if count + 1 in options:
            # Favor the largest marginal improvement in balance and grammar;
            # stable source order resolves ties.
            improvement = options[count][0] - options[count + 1][0]
            heapq.heappush(queue, (-improvement, i))

    for i in range(len(chunks)):
        enqueue(i)
    while extra > 0 and queue:
        _, i = heapq.heappop(queue)
        counts[i] += 1
        extra -= 1
        enqueue(i)
    return [part for options, count in zip(choices, counts) for part in options[count][1]]


def _allocate_passage_dwell(chunks: list[str], span: float, cfg: SubtitleConfig) -> list[float]:
    """Weighted display allocation with a feasible floor and dwell ceiling.

    Preserve the old allocation when it already fits. If total capacity is
    sufficient but proportional allocation would exceed a cue's ceiling,
    redistribute only the excess within the same coarse event. When capacity
    is insufficient, preserve the honest allocated geometry and let the
    compositor explicitly report the remaining max-dwell conflict.
    """
    n = len(chunks)
    weights = [max(1, len(ch)) for ch in chunks]
    floor_s = min(cfg.min_display_s, span / n)
    remaining = max(0.0, span - floor_s * n)
    allocs = [floor_s + remaining * w / sum(weights) for w in weights]
    cap = cfg.max_display_s
    if span > n * cap + 1e-9 or max(allocs) <= cap + 1e-9:
        return allocs

    floor_s = min(floor_s, cap)
    allocs = [floor_s] * n
    remaining = max(0.0, span - floor_s * n)
    active = list(range(n))
    while active:
        total = sum(weights[i] for i in active)
        saturated = [i for i in active if floor_s + remaining * weights[i] / total > cap]
        if not saturated:
            for i in active:
                allocs[i] = floor_s + remaining * weights[i] / total
            break
        for i in saturated:
            allocs[i] = cap
        remaining = max(0.0, remaining - (cap - floor_s) * len(saturated))
        saturated_set = set(saturated)
        active = [i for i in active if i not in saturated_set]
    return allocs


def _select_utterance_display_text(utt: dict[str, Any]) -> str:
    """Select English/target subtitle text if available, else refined source, else raw source."""
    for key in ("translated_text", "english_text", "refined_text", "source_text"):
        val = utt.get(key)
        if val is not None and str(val).strip():
            return " ".join(str(val).strip().split())
    return ""


def _resolve_utterance_timing(utt: dict[str, Any]) -> tuple[float | None, float | None, str]:
    """Extract credible acoustic or bounded speaker activity interval without fabricating timing."""
    prov = utt.get("timestamp_provenance") or {}
    t_status = str(prov.get("timing_status") or utt.get("timing_status") or "unknown")
    s = _finite_nonneg(utt.get("source_start") if utt.get("source_start") is not None else utt.get("start"))
    e = _finite_nonneg(utt.get("source_end") if utt.get("source_end") is not None else utt.get("end"))
    if s is not None and e is not None and e > s:
        return s, e, t_status
    return None, None, "unavailable"


def build_display_cues(
    utterances: Sequence[dict[str, Any]],
    *,
    config: SubtitleConfig | None = None,
    scene_boundaries_s: Sequence[float] = (),
) -> list[SubtitleCue]:
    """Build display-ready SubtitleCue objects from translated/refined utterances."""
    cfg = config or SubtitleConfig()
    budget = max(1, cfg.max_chars * cfg.max_lines)
    cues: list[SubtitleCue] = []

    for idx, utt in enumerate(utterances):
        if (
            utt.get("merged_into")
            or utt.get("fragment_suppressed")
            or utt.get("overlay_suppressed")
            or utt.get("suppressed_duplicate_of")
        ):
            continue
        uid = str(utt.get("utterance_id") or utt.get("id") or f"utt-{idx:04d}")
        grouped = [str(g) for g in (utt.get("grouped_utterance_ids") or [uid])]
        src_refs = [str(x) for x in (utt.get("source_turn_ids") or
                                     ([utt["source_turn_id"]] if utt.get("source_turn_id") else []))]
        spk = str(utt.get("speaker_id") or utt.get("global_speaker_id") or "SPK_UNK")
        text = _select_utterance_display_text(utt).translate(str.maketrans({"‘": "\'", "’": "\'", "“": '"', "”": '"'}))
        if not text:
            continue

        selected = utt.get("translation_unit") or {}
        unit_id = selected.get("unit_id")
        unit_members = [r["id"] for r in selected.get("constituents", [])]
        raw_s, raw_e, t_status = _resolve_utterance_timing(utt)
        if raw_s is None or raw_e is None:
            cues.append(
                SubtitleCue(
                    utterance_id=uid,
                    start=0.0,
                    end=0.0,
                    text=text,
                    speaker=spk,
                    raw_start=None,
                    raw_end=None,
                    timing_status="unavailable",
                    unrenderable=True,
                    grouped_utterance_ids=grouped,
                    source_turn_ids=src_refs,
                    conflicts=["unrenderable_no_usable_timing"],
                    translation_unit_id=unit_id,
                    unit_occurrence_ids=unit_members,
                )
            )
            continue

        wrapped_full = wrap_subtitle_lines(text, max_chars=cfg.max_chars, max_lines=cfg.max_lines)
        fits_single = (
            len(text) <= budget
            and len(wrapped_full) <= cfg.max_lines
            and all(len(ln) <= cfg.max_chars for ln in wrapped_full)
        )
        chunks = [text] if fits_single else _punctuation_chunks(text, budget, cfg.max_chars, cfg.max_lines)

        # Joint feasibility: text fit alone does not establish that a passage
        # can be displayed within the maximum dwell. Refine meaningful
        # partitions, then allocate within the original coarse event bounds.
        # No acoustic pause, clause boundary or word timing is inferred.
        span = raw_e - raw_s
        chunks = _partition_for_temporal_fit(chunks, span, cfg)
        allocs = _allocate_passage_dwell(chunks, span, cfg)
        temporal_infeasible = span > len(chunks) * cfg.max_display_s + 1e-9

        cursor = raw_s
        for j, ch_text in enumerate(chunks):
            sub_s = cursor
            sub_e = raw_e if j == len(chunks) - 1 else min(raw_e, cursor + allocs[j])
            cursor = sub_e

            disp_s, disp_e = sub_s, sub_e
            conflicts: list[str] = []
            if t_status in ("partial", "failed", "diarization_bounded_only", "approximate", "coarse_recovered", "relocated_reviewed"):
                conflicts.append(f"source_timing_{t_status}")

            if temporal_infeasible:
                conflicts.append("temporal_fit_unresolved")
            dur = disp_e - disp_s
            if dur > cfg.max_display_s + 1e-9:
                disp_e = disp_s + cfg.max_display_s
                conflicts.append("max_display_clamped")
            elif dur < cfg.min_display_s:
                # Extend comfortably without exceeding max_display_s; sequential lane scheduling will clamp before next cue
                ideal_dur = max(cfg.min_display_s, min(cfg.max_display_s, len(ch_text) / max(10.0, cfg.target_cps)))
                disp_e = disp_s + ideal_dur
                if j + 1 < len(chunks):
                    disp_e = min(disp_e, max(sub_e, cursor))
            elif len(ch_text) / max(0.2, dur) > cfg.target_cps:
                # Slightly extend rapid single-chunk cues into trailing silence if next cue permits
                ideal_dur = min(cfg.max_display_s, len(ch_text) / max(10.0, cfg.target_cps))
                if ideal_dur > dur:
                    disp_e = disp_s + ideal_dur

            wrapped = wrap_subtitle_lines(ch_text, max_chars=cfg.max_chars, max_lines=cfg.max_lines)
            if len(wrapped) > cfg.max_lines or any(len(ln) > cfg.max_chars for ln in wrapped):
                conflicts.append("line_wrap_exceeded")

            cues.append(
                SubtitleCue(
                    utterance_id=uid,
                    start=round(disp_s, 3),
                    end=round(max(disp_s + 0.1, disp_e), 3),
                    text=ch_text,
                    speaker=spk,
                    raw_start=sub_s,
                    raw_end=sub_e,
                    source_intervals=[(raw_s, raw_e)],
                    display_allocation_basis=("coarse_event_text_partition" if len(chunks) > 1 else None),
                    timing_status=t_status,
                    unrenderable=False,
                    grouped_utterance_ids=grouped,
                    source_turn_ids=src_refs,
                    conflicts=conflicts,
                    translation_unit_id=unit_id,
                    unit_occurrence_ids=unit_members,
                )
            )
    return _group_display_continuations(cues, utterances, cfg, scene_boundaries_s)


def _group_display_continuations(cues, utterances, cfg, scene_boundaries_s=()):
    """Only co-display a proven joint allocation's grammatical continuation.

    Never alter selected English or treat same-speaker proximity as membership.
    Any intervening, overlapping or uncertain occurrence defeats grouping.
    """
    by_id = {str(row.get("utterance_id") or row.get("id") or f"utt-{i:04d}"):
             (i, row) for i, row in enumerate(utterances)}
    counts = {}
    for cue in cues:
        counts[cue.utterance_id] = counts.get(cue.utterance_id, 0) + 1
    result = []
    for cue in cues:
        if not result:
            result.append(cue)
            continue
        prev = result[-1]
        a, b = by_id[prev.utterance_id], by_id[cue.utterance_id]
        text = prev.text + " " + cue.text
        wrapped = wrap_subtitle_lines(text, cfg.max_chars, cfg.max_lines)
        selected = a[1].get("translation_unit") or {}
        start, end = prev.raw_start, cue.raw_end
        if (not prev.unrenderable and not cue.unrenderable
                and not prev.display_occurrence_ids
                and counts[prev.utterance_id] == counts[cue.utterance_id] == 1
                and b[0] == a[0] + 1
                and prev.translation_unit_id is not None
                and prev.translation_unit_id == cue.translation_unit_id
                and selected.get("selection") == "jointly_adjudicated"
                and selected == b[1].get("translation_unit")
                and prev.utterance_id in prev.unit_occurrence_ids
                and cue.utterance_id in prev.unit_occurrence_ids
                and a[1].get("speaker_id") and a[1].get("speaker_id") == b[1].get("speaker_id")
                and prev.speaker != "SPK_UNK"
                and not any(row.get(key) for row in (a[1], b[1]) for key in
                            ("review_source_uncertainty", "source_quality_status", "speaker_uncertainty"))
                and start is not None and end is not None
                and prev.raw_end is not None and cue.raw_start is not None
                and 0 <= cue.raw_start - prev.raw_end <= 0.25
                and not prev.text.rstrip("\"'").endswith((".", "!", "?", "…"))
                and cue.text[0].islower()
                and end - start <= cfg.max_display_s
                and not any(start < cut < end for cut in scene_boundaries_s)
                and len(wrapped) <= cfg.max_lines
                and all(len(line) <= cfg.max_chars for line in wrapped)
                and cue.raw_start - start <= cfg.min_display_s
                and min(prev.raw_end-start, end-cue.raw_start) < cfg.min_display_s
                and not any(other.utterance_id not in (prev.utterance_id, cue.utterance_id)
                            and other.raw_start is not None and other.raw_end is not None
                            and other.raw_start < end and other.raw_end > start for other in cues)):
            result[-1] = replace(
                prev, text=text, raw_end=end,
                end=min(start + cfg.max_display_s,
                        max(end, start + cfg.min_display_s, start + len(text) / max(10.0, cfg.target_cps))),
                grouped_utterance_ids=list(dict.fromkeys(prev.grouped_utterance_ids + cue.grouped_utterance_ids)),
                source_turn_ids=list(dict.fromkeys(prev.source_turn_ids + cue.source_turn_ids)),
                display_occurrence_ids=[prev.utterance_id, cue.utterance_id],
                source_intervals=prev.source_intervals + cue.source_intervals,
                conflicts=list(dict.fromkeys(prev.conflicts + cue.conflicts + ["display_grouped_continuation"])),
            )
        else:
            result.append(cue)
    return result


def _redistribute_connected_display(cues, utterances, cfg, scene_boundaries_s=()):
    """Conservative ASS-only phrase redistribution within a proven joint pair.

    Keep the two native display anchors and immutable selected allocation.
    The new text slices explicitly identify their original normalized token
    ranges. Never infer translated word timing or change the source contract.
    """
    by_id = {str(row.get("utterance_id") or row.get("id") or f"utt-{i:04d}"):
             (i, row) for i, row in enumerate(utterances)}
    counts = {}
    for c in cues:
        counts[c.utterance_id] = counts.get(c.utterance_id, 0) + 1
    result = list(cues)
    for i in range(len(cues) - 1):
        a, b = result[i:i+2]
        if (a.unrenderable or b.unrenderable or a.display_occurrence_ids or b.display_occurrence_ids
                or counts[a.utterance_id] != 1 or counts[b.utterance_id] != 1
                or not a.translation_unit_id or a.translation_unit_id != b.translation_unit_id
                or a.speaker == "SPK_UNK" or a.speaker != b.speaker
                or a.timing_status not in ("full", "observed_segment")
                or b.timing_status not in ("full", "observed_segment")
                or any(v is None for v in (a.raw_start, a.raw_end, b.raw_start, b.raw_end))):
            continue
        ia, ra = by_id[a.utterance_id]
        ib, rb = by_id[b.utterance_id]
        unit = ra.get("translation_unit") or {}
        if (ib != ia + 1 or unit != rb.get("translation_unit")
                or unit.get("selection") != "jointly_adjudicated"
                or [r.get("id") for r in unit.get("constituents", [])]
                != [a.utterance_id, b.utterance_id]
                or not ra.get("speaker_id") or ra.get("speaker_id") != rb.get("speaker_id")
                or any(row.get(key) for row in (ra, rb) for key in
                       ("review_source_uncertainty", "source_quality_status", "speaker_uncertainty",
                        "condensation_applied", "pre_overlay_translation_unit"))
                or not 0 <= b.raw_start - a.raw_end <= .25
                or not a.text or not b.text or not b.text[0].islower()
                or a.text.rstrip("\"'»)]}”’")[-1:] in _SENTENCE_END_CHARS | {"…"}
                or any(a.raw_start < cut < b.raw_end for cut in scene_boundaries_s)
                or any(c.utterance_id not in (a.utterance_id, b.utterance_id)
                       and c.raw_start is not None and c.raw_end is not None
                       and c.raw_start < b.raw_end and c.raw_end > a.raw_start for c in cues)):
            continue
        # Only native slot duration is credited: neither tail extension nor
        # borrowing another onset can make an otherwise bad partition win.
        da = min(cfg.max_display_s, a.raw_end - a.raw_start)
        db = min(cfg.max_display_s, b.raw_end - b.raw_start)
        if min(da, db) <= 0:
            continue
        left, right = a.text.split(), b.text.split()
        words = left + right
        original = len(left)
        original_peak = max(len(a.text)/da, len(b.text)/db)
        limit = cfg.target_cps + 4
        if original_peak <= limit:
            continue
        choices = []
        for j in range(1, len(words)):
            if j == original:
                continue
            moved = words[min(j, original):max(j, original)]
            # Keep complete sentences at their original boundary and do not
            # introduce a sentence-internal uppercase/name break.
            if any(w.rstrip("\"'»)]}”’")[-1:] in _SENTENCE_END_CHARS | {"…"} for w in moved):
                continue
            last = words[j-1].rstrip("\"'»)]}”’")[-1:]
            if last not in _CLAUSE_END_CHARS and words[j] not in _PHRASE_BREAK_WORDS:
                continue
            first, second = " ".join(words[:j]), " ".join(words[j:])
            if any(len(wrap_subtitle_lines(text, cfg.max_chars, cfg.max_lines)) > cfg.max_lines
                   or any(len(line) > cfg.max_chars for line in
                          wrap_subtitle_lines(text, cfg.max_chars, cfg.max_lines))
                   for text in (first, second)):
                continue
            peak = max(len(first)/da, len(second)/db)
            if peak <= limit and original_peak - peak >= 4:
                choices.append((peak, abs(j-original), j))
        if not choices:
            continue
        _, _, split = min(choices)
        def allocated(anchor, lo, hi):
            segments = []
            owners = []
            for donor, offset, tokens in ((a, 0, left), (b, original, right)):
                start = max(lo-offset, 0)
                end = min(hi-offset, len(tokens))
                if start < end:
                    segments.append((donor.utterance_id, start, end, " ".join(tokens[start:end])))
                    owners.append(donor)
            text = " ".join(segment[3] for segment in segments)
            end = min(anchor.start + cfg.max_display_s,
                      max(anchor.raw_end, anchor.start + cfg.min_display_s,
                          anchor.start + len(text)/max(10., cfg.target_cps)))
            return replace(anchor, text=text, end=round(end, 3),
                           display_text_segments=tuple(segments),
                           display_occurrence_ids=[c.utterance_id for c in owners],
                           grouped_utterance_ids=list(dict.fromkeys(
                               x for c in owners for x in c.grouped_utterance_ids)),
                           source_turn_ids=list(dict.fromkeys(
                               x for c in owners for x in c.source_turn_ids)),
                           conflicts=[*anchor.conflicts, "display_connected_phrase_redistributed"])
        result[i] = allocated(a, 0, split)
        result[i+1] = allocated(b, split, len(words))
    return result


def _acoustic_bounds(cue: SubtitleCue) -> tuple[float, float]:
    if cue.raw_start is not None and cue.raw_end is not None:
        return cue.raw_start, cue.raw_end
    return cue.start, cue.end


def _acoustically_concurrent(a: SubtitleCue, b: SubtitleCue, overlap_threshold_s: float) -> bool:
    """Real overlap of a substantial fraction of a short voice is concurrency."""
    for as0, ae0 in a.source_intervals or [_acoustic_bounds(a)]:
        for bs0, be0 in b.source_intervals or [_acoustic_bounds(b)]:
            overlap = min(ae0, be0) - max(as0, bs0)
            shorter = min(ae0-as0, be0-bs0)
            if overlap > 0 and shorter > 0 and overlap >= min(
                    max(0., overlap_threshold_s), .5 * shorter):
                return True
    return False


def _label_reading_holds(cues) -> int:
    """Label each cue still held past its pre-hold end, after all retiming."""
    held = 0
    for c in cues:
        c.conflicts = [v for v in c.conflicts if not v.startswith(READING_HOLD)]
        if c.reading_hold_from is not None and c.end > c.reading_hold_from + .005:
            c.conflicts.append(f"{READING_HOLD}{c.end - c.reading_hold_from:.2f}s")
            held += 1
    return held


def assign_subtitle_lanes(
    cues: Sequence[SubtitleCue],
    *,
    utterances: Sequence[dict[str, Any]] = (),
    overlap_threshold_s: float = 0.4,
    max_lanes: int = 2,
    target_cps: float = 18.0,
    max_display_s: float = 6.5,
    min_display_s: float = 1.2,
    allow_sequential_stacking: bool = True,
    reading_hold: bool = False,
    hold_cap_cps: float | None = None,
) -> tuple[list[SubtitleCue], list[SubtitleCue], list[SubtitleCue]]:
    """Schedule actual display occupancy at emitted centisecond precision.

    Prefer the bottom lane and trailing slack. Retain real concurrency.
    Only stack successive turns when truncation creates real reading pressure
    and the aggregate simultaneous burden is bounded. Avoid discretionary
    stacking of successive cues with the same known observed speaker label
    unless clipping sacrifices material reading time and bounded occupancy
    can preserve it; the label does not override acoustic concurrency. Never move an onset
    later to clear a lane. Saturation is explicit, not a hidden collision.
    SRT uses the same policy without discretionary sequential stacking.

    Reading hold: a serial reader at target + 4 CPS reads cues in onset
    order. A cue stays displayed until that reader would finish it (bounded
    by max_display_s from its own onset); the next cue keeps its onset and
    takes a free lane above it. At most two cues share the screen; a third
    arrival clips the held one. Holds chain until a pause absorbs them.
    Reading time outranks shot boundaries: a hold may continue through a
    scene change (discretionary padding still stops at known boundaries).
    With hold_cap_cps, a hold that would raise the next cue ends at its onset
    instead when the held cue still reads at or below that rate and its
    speech has ended.
    """
    num_lanes = max(1, min(3, int(max_lanes)))
    displayed, overflow, unrenderable = [], [], []
    active = {}
    seen = set()
    reading_rate = target_cps + 4
    finish: dict[int, float] = {}
    last = None
    # Preserve input order on equal onset; no retroactive lane swaps.
    ordered = sorted(enumerate(cues), key=lambda item: (_acoustic_bounds(item[1])[0], item[0]))
    for order, (_, source) in enumerate(ordered):
        cue = replace(source, conflicts=list(source.conflicts),
                      grouped_utterance_ids=list(source.grouped_utterance_ids),
                      source_turn_ids=list(source.source_turn_ids),
                      unit_occurrence_ids=list(source.unit_occurrence_ids),
                      display_occurrence_ids=list(source.display_occurrence_ids),
                      source_intervals=list(source.source_intervals), display_order=order)
        if cue.unrenderable:
            unrenderable.append(cue)
            continue
        identity = (cue.utterance_id, cue.raw_start, cue.raw_end, cue.text,
                    tuple(cue.display_occurrence_ids), tuple(cue.source_turn_ids))
        if identity in seen:
            cue.unrenderable = True
            cue.conflicts.append("duplicate_display_replay")
            unrenderable.append(cue)
            continue
        seen.add(identity)
        cue.start = round(cue.start * 100) / 100
        cue.end = round(min(cue.end, cue.start + max_display_s) * 100) / 100
        if cue.end <= cue.start:
            cue.unrenderable = True
            cue.conflicts.append("unrenderable_at_display_precision")
            unrenderable.append(cue)
            continue
        active = {lane: prev for lane, prev in active.items() if prev.end > cue.start}

        def same_occurrence(prev):
            return bool(set(prev.display_occurrence_ids or [prev.utterance_id])
                        & set(cue.display_occurrence_ids or [cue.utterance_id]))

        def concurrent(prev):
            return not same_occurrence(prev) and _acoustically_concurrent(
                prev, cue, overlap_threshold_s)

        def trim_safe(prev):
            return not concurrent(prev) and prev.start < cue.start

        def clip(prev):
            # Cutting back only a reading-hold extension restores the cue; it
            # is not a clamp of its own display time.
            restored = (prev.reading_hold_from is not None
                        and cue.start >= prev.reading_hold_from - 1e-9)
            prev.end = cue.start
            if not restored:
                prev.conflicts.append("display_clamped_before_next_cue")

        # The held cue (if any): the reader is still on it, it is the only
        # active cue, and a lane is free for the arrival.
        hold = None
        if reading_hold and len(active) == 1 and len(active) < num_lanes:
            prev = next(iter(active.values()))
            if (trim_safe(prev) and not same_occurrence(prev)
                    and finish.get(prev.display_order, prev.end) > cue.start + 1e-9):
                hold = prev
        comfort_kept = False

        def keep_for_reading(prev):
            # Held only for reading: keep it until the reader finishes it, not
            # its whole padded end. It would otherwise be cut at this onset.
            until = max(cue.start, math.ceil(finish[prev.display_order] * 100 - 1e-6) / 100)
            prev.end = min(prev.end, until)
            if prev.reading_hold_from is None or prev.reading_hold_from > cue.start:
                prev.reading_hold_from = cue.start

        def burden_ok(others):
            pool = [cue, *others]
            return (len(pool) <= 2 and sum(len(c.text) for c in pool) <= 100
                    and sum(len(c.text) / max(0.01, c.end-c.start) for c in pool)
                    <= target_cps * 1.8)

        # Split fragments must not be co-displayed as independent speakers.
        for lane, prev in list(active.items()):
            if same_occurrence(prev) and trim_safe(prev):
                clip(prev)
                del active[lane]

        # If a fragment is too short for a distinct emitted onset, retain
        # explicit pressure rather than overlapping/reordering that occurrence.
        if any(same_occurrence(prev) for prev in active.values()):
            cue.overflow = True
            cue.conflicts.append("split_fragment_display_saturation")
            overflow.append(cue)
            continue

        # Same-label continuity is not identity proof. Prefer a single cue
        # unless clipping creates material reading pressure AND keeping the
        # tail actually buys reading time within the existing occupancy budget.
        # A short dwell by itself is not evidence that short text needs a tail.
        if allow_sequential_stacking and cue.speaker != "SPK_UNK":
            for lane, prev in list(active.items()):
                if prev.speaker != cue.speaker or not trim_safe(prev):
                    continue
                dwell = cue.start - prev.start
                required = len(prev.text) / max(10., target_cps)
                useful_tail = min(prev.end, prev.start + required) - cue.start
                retain = (len(prev.text) / dwell > target_cps + 4
                          and required - dwell >= min_display_s / 2
                          and useful_tail >= min_display_s / 4
                          and len(active) < num_lanes
                          and burden_ok(list(active.values())))
                if retain and prev is hold:
                    comfort_kept = True
                if not retain and prev is not hold:
                    clip(prev)
                    del active[lane]

        preferred = active.get(0)
        free = [lane for lane in range(num_lanes) if lane not in active]
        chosen = None
        if preferred is None:
            chosen = 0
        elif trim_safe(preferred):
            clipped_dwell = cue.start - preferred.start
            pressure = (clipped_dwell < min_display_s
                        or len(preferred.text) / clipped_dwell > target_cps)
            if (allow_sequential_stacking and free and pressure
                    and not concurrent(preferred) and burden_ok(list(active.values()))):
                chosen = free[0]
                comfort_kept = comfort_kept or preferred is hold
            elif preferred is hold and free:
                chosen = free[0]
            else:
                clip(preferred)
                del active[0]
                chosen = 0
        elif free:
            chosen = free[0]
        else:
            for lane, prev in sorted(active.items()):
                if trim_safe(prev):
                    clip(prev)
                    del active[lane]
                    chosen = lane
                    break

        # Lane stability: a raised lane chosen for a trivial display overlap
        # moves the reader's eye for a few frames of discretionary tail. Trim
        # that tail instead, where the earlier cue's speech has ended. A held
        # cue may then read a little above the reader model's rate.
        lower = active.get(0)
        if chosen and lower is not None and trim_safe(lower):
            # A held cue would stay only until the reader finishes it.
            shown = (min(lower.end, max(cue.start, math.ceil(finish[lower.display_order] * 100 - 1e-6) / 100))
                     if lower is hold and not comfort_kept else lower.end)
            trivial = shown - cue.start <= TRIVIAL_OVERLAP_S + 1e-9
            readable = (lower is hold and hold_cap_cps is not None
                        and len(lower.text) <= hold_cap_cps * (cue.start - lower.start) + 1e-9)
            if ((trivial or readable)
                    and (lower.raw_end is None or lower.raw_end <= cue.start + 1e-9)
                    and cue.start > lower.start):
                lower.conflicts.append(f"{LANE_STABILITY_TRIM if trivial else READING_HOLD_CAP}{shown - cue.start:.2f}s")
                clip(lower)
                del active[0]
                if lower is hold:
                    hold = None
                chosen = 0

        if hold is not None and not comfort_kept and any(p is hold for p in active.values()):
            keep_for_reading(hold)

        if chosen is None:
            cue.overflow = True
            cue.conflicts.append("display_lane_saturation")
            overflow.append(cue)
            continue

        # Existing padding on other lanes must not silently accumulate.
        # Actual simultaneous speech is retained even when reading load is
        # high; discretionary overlap is the first thing to sacrifice.
        for lane, prev in list(active.items()):
            if (prev is not hold and trim_safe(prev)
                    and (not allow_sequential_stacking or not burden_ok(list(active.values())))):
                clip(prev)
                del active[lane]
        if any(not concurrent(prev) for prev in active.values()):
            cue.conflicts.append("sequential_display_overlap")
        if active and not burden_ok(list(active.values())):
            cue.conflicts.append("simultaneous_display_pressure")
        cue.lane = chosen
        active[chosen] = cue
        displayed.append(cue)
        if reading_hold:
            # The reader starts this cue once the previous one is finished or
            # gone (a clipped cue is abandoned at its new end).
            begin = cue.start
            if last is not None:
                begin = max(begin, min(finish[last.display_order], last.end))
            done = begin + len(cue.text) / reading_rate
            held = min(cue.start + max_display_s, math.ceil(done * 100 - 1e-6) / 100)
            if held > cue.end:
                cue.reading_hold_from = cue.end
                cue.end = held
            finish[cue.display_order] = done
            last = cue

    for cue in displayed + overflow:
        cps = len(cue.text) / max(0.01, cue.end - cue.start)
        if cps > target_cps + 4:
            cue.conflicts.append(f"high_reading_speed:{cps:.1f}cps")
    displayed.sort(key=lambda c: (c.start, c.display_order))
    overflow.sort(key=lambda c: (c.start, c.display_order))
    return displayed, overflow, unrenderable


def _srt_timestamp(seconds: float) -> str:
    s = max(0.0, float(seconds))
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = int(s % 60)
    ms = int(round((s - int(s)) * 1000))
    if ms >= 1000:
        ms -= 1000
        sec += 1
    if sec >= 60:
        sec -= 60
        m += 1
    if m >= 60:
        m -= 60
        h += 1
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


def _ass_timestamp(seconds: float) -> str:
    s = max(0.0, float(seconds))
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    rem = s % 60
    # Avoid rounding 59.999 to 60.00 in centiseconds
    cs = int(round(rem * 100))
    sec = cs // 100
    crem = cs % 100
    if sec >= 60:
        sec -= 60
        m += 1
    if m >= 60:
        m -= 60
        h += 1
    return f"{h}:{m:02d}:{sec:02d}.{crem:02d}"


def _ass_escape(text: str) -> str:
    escaped = text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")
    return escaped.replace("\n", "\\N")


def _protected_line_boundary(words,index):
    """Specific lexical constituents, not a generic weak-word penalty."""
    left,right=words[index-1],words[index]
    a,b=left.casefold().rstrip("."),right.casefold()
    if a in {"mr","mrs","ms","dr","prof","capt","sgt"} and right[:1].isupper():
        return True
    if a in {"do","does","did","is","are","was","were","can","could","will","would","should","must","has","have","had"} and b=="not":
        return True
    return bool(re.fullmatch(r"[0-9]+(?:[.,][0-9]+)?",left) and b.rstrip(".,;:") in {
            "kg","g","mg","km","m","cm","mm","liters","litres","minutes","seconds","hours","days","percent"})


def constituent_srt_wrap(text, cfg, *, ordinary=None):
    """Refine an already feasible two-line SRT cue only; no ASS/timing change."""
    old = wrap_subtitle_lines(text, cfg.max_chars, cfg.max_lines) if ordinary is None else ordinary
    if len(old)!=2 or cfg.max_lines!=2 or any(len(x)>cfg.max_chars for x in old):
        return old
    words=" ".join(old).split()
    # Bound the quadratic candidate search for unusually wide CLI cues.
    if len(words) > 256:
        return old
    cut=len(old[0].split())
    if not _protected_line_boundary(words,cut):
        return old
    choices=[]
    # Same line count, unchanged tokens, no line above configured width.
    # SRT glyph geometry is player-controlled; no measured-pixel claim.
    for j in range(1,len(words)):
        if _protected_line_boundary(words,j):
            continue
        lines=[" ".join(words[:j])," ".join(words[j:])]
        if any(len(x)>cfg.max_chars or _display_width(x)>cfg.max_chars+4 for x in lines):
            continue
        choices.append((abs(j-cut),abs(len(lines[0])-len(lines[1])),j,lines))
    return min(choices)[-1] if choices else old


def format_srt(cues: Iterable[SubtitleCue], *, config: SubtitleConfig | None = None,
               target_language: str = "en", admission: dict | None = None) -> str:
    """Format all renderable cues (including overflow) into UTF-8 SRT text."""
    cfg = config or SubtitleConfig()
    ordered = sorted((c for c in cues if not c.unrenderable), key=lambda c: (c.start, c.display_order))
    from nvidia_transcribe.translation import is_english_source_to_english
    enabled = requested(cfg.constituent_srt_lines)
    supported = is_english_source_to_english(target_language, "en")
    evaluate = enabled and supported
    changed = 0
    blocks: list[str] = []
    for i, cue in enumerate(ordered, start=1):
        ordinary = wrap_subtitle_lines(cue.text, max_chars=cfg.max_chars, max_lines=cfg.max_lines)
        lines = constituent_srt_wrap(cue.text, cfg, ordinary=ordinary) if evaluate else ordinary
        changed += int(lines != ordinary)
        wrapped = "\n".join(lines)
        blocks.append(f"{i}\n{_srt_timestamp(cue.start)} --> {_srt_timestamp(cue.end)}\n{wrapped}\n")
    if admission is not None:
        admission.update(decision(cfg.constituent_srt_lines,
            "disabled" if not enabled else "unsupported_target_language" if not supported
            else "applied" if changed else "no_guarded_gain",
            examined=len(ordered) if evaluate else 0, applied=changed))
    return "\n".join(blocks)


def format_ass(lane_cues: Iterable[SubtitleCue], *, config: SubtitleConfig | None = None, title: str = "English Subtitles") -> str:
    """Format multi-lane cues into readable ASS v4+ script (Main, Top, optional TopAlt)."""
    cfg = config or SubtitleConfig()
    pw, ph = cfg.play_res
    main_margin_v = int(cfg.raised_main_margin_v) if cfg.ass_layout == "raised_main" else int(cfg.margin_v)
    top_alt_margin_v = int(cfg.margin_v) + int(cfg.font_size) * 2 + 18
    border_style = 4 if cfg.ass_opaque_box else 1
    back_colour = "&H96000000" if cfg.ass_opaque_box else "&H64000000"
    outline_px = 1.5 if cfg.ass_opaque_box else cfg.outline
    shadow_px = 0.0 if cfg.ass_opaque_box else cfg.shadow
    lines = [
        "[Script Info]",
        f"Title: {title}",
        "ScriptType: v4.00+",
        f"PlayResX: {pw}",
        f"PlayResY: {ph}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Main,{cfg.font_name},{cfg.font_size},&H00FFFFFF,&H000000FF,&H00000000,{back_colour},0,0,0,0,100,100,0,0,{border_style},{outline_px},{shadow_px},2,{cfg.margin_h},{cfg.margin_h},{main_margin_v},1",
        f"Style: Top,{cfg.font_name},{cfg.font_size},&H00EAF6FF,&H000000FF,&H00000000,{back_colour},0,0,0,0,100,100,0,0,{border_style},{outline_px},{shadow_px},8,{cfg.margin_h},{cfg.margin_h},{cfg.margin_v},1",
        f"Style: TopAlt,{cfg.font_name},{cfg.font_size},&H00D8F3DC,&H000000FF,&H00000000,{back_colour},0,0,0,0,100,100,0,0,{border_style},{outline_px},{shadow_px},8,{cfg.margin_h},{cfg.margin_h},{top_alt_margin_v},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    ordered = sorted((c for c in lane_cues if not c.unrenderable), key=lambda c: (c.start, c.display_order))
    for cue in ordered:
        # Measured adaptive placement already expresses chronological spatial
        # relationships via explicit positions. Use the same neutral style as
        # the measurement probe; lane is occupancy, not speaker identity.
        style = ("Main" if cue.ass_position is not None or cue.lane == 0
                 else ("Top" if cue.lane == 1 else "TopAlt"))
        wrapped = "\n".join(wrap_subtitle_lines(cue.text, max_chars=cfg.max_chars, max_lines=cfg.max_lines))
        lines.append(
            f"Dialogue: {cue.lane},{_ass_timestamp(cue.start)},{_ass_timestamp(cue.end)},{style},{cue.speaker},0,0,0,,"
            + (r"{\an5\pos(" + f"{cue.ass_position[0]},{cue.ass_position[1]}" + ")}" if cue.ass_position else "")
            + _ass_escape(wrapped)
        )
    return "\n".join(lines) + "\n"


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def render_subtitles(
    contract: dict[str, Any],
    *,
    output_dir: Path,
    episode_stem: str,
    target_language: str = "en",
    formats: Sequence[str] = ("srt", "ass"),
    config: SubtitleConfig | None = None,
    sidecar_dir: Path | None = None,
    overwrite_sidecar: bool = False,
    presentation_observations: dict[str, Any] | None = None,
    require_reconciled_delivery: bool = False,
    delivery_relief: bool = True,
    signs: dict[str, Any] | None = None,
    sign_formats: Sequence[str] = ("srt", "ass"),
) -> dict[str, Any]:
    """Render admitted selections; verify actual geometry before sidecar publication.

    Explicit offline rerender with a different render context does not rewrite
    English or claim fresh physical qualification.

    Delivery relief (reading holds and lead-in) is applied after text
    selection. Selection measures relief-free geometry (delivery_relief=False)
    so relief never hides the need it measures, and one owner's trial cannot
    shift a neighbour's relief. Delivery verifies the relief-free geometry
    against the reconciliation receipt, then binds the emitted geometry.

    ``signs`` (a translated sign record) are added last, around the finished
    dialogue, which they never change; ``sign_formats`` names the formats that
    carry them. Without signs the output is byte-identical.
    """
    from nvidia_transcribe.physical_authority import (
        validate_contract_reconciliation,render_context_identity,geometry_identity)
    report=contract.get("translation_review") or {}
    record=report.get("physical_reconciliation")
    retained=validate_contract_reconciliation(contract)
    overlay=(contract.get("validation_overlay") or {}).get("status")=="applied"
    verify=False
    if record is not None:
        same_context=(not overlay and record["render_context_sha256"]==render_context_identity(
            contract,config or SubtitleConfig(),presentation_observations)
            and {"ass","srt"}<=set(formats))
        if require_reconciled_delivery and retained and not same_context:
            raise ValueError("Ordinary physical delivery context changed")
        verify=bool(retained and same_context)
    selection_geometry=None
    if verify:
        selection_geometry=rendered_geometry(contract,config=config,formats=formats,
            presentation_observations=presentation_observations,target_language=target_language,
            delivery_relief=False)
    result=_render_subtitles(contract,output_dir=output_dir,episode_stem=episode_stem,
        target_language=target_language,formats=formats,config=config,
        presentation_observations=presentation_observations,
        delivery_relief=delivery_relief)
    if record is not None:
        result["physical_reconciliation_check"]={"status":
            "not_requalified_viewing_overlay" if overlay else
            "no_retained_preference" if not retained else "not_requalified_different_render_context",
            "receipt_sha256":None}
    if verify:
        from nvidia_transcribe.pressure_delivery import physical_snapshot
        from nvidia_transcribe.recording_context import digest
        files={fmt:Path(path).read_bytes() for fmt,path in result["outputs"].items()}
        snapshot=physical_snapshot(contract,{**result,"files":result["outputs"],"subtitles":result["stats"]},files)
        if selection_geometry==record["final_geometry_sha256"]:
            result["physical_reconciliation_check"]={"status":"verified",
                "receipt_sha256":digest(record),"geometry_sha256":record["final_geometry_sha256"],
                "delivered_geometry_sha256":geometry_identity(snapshot)}
        elif require_reconciled_delivery:
            raise ValueError("Actual emitted geometry differs from reconciled delivery")
        else:
            # Same inputs, but a changed renderer emits different geometry
            # (an older job rendered by current layout code). Explicit offline
            # rendering keeps the selected English without claiming the old
            # physical qualification for the new geometry.
            result["physical_reconciliation_check"]={"status":"not_requalified_changed_renderer",
                                                     "receipt_sha256":None}
    if signs is not None and not result["no_renderable_dialogue"]:
        _add_signs(result,signs,contract,config or SubtitleConfig(),presentation_observations,sign_formats)
    if sidecar_dir is not None:
        # Publish only after the geometry check has a status, and never a
        # format whose dialogue could not be rendered.
        published={fmt:Path(filename) for fmt,filename in result["outputs"].items()
                   if result["stats"][f"{fmt}_displayed_cues"]
                   or not result["cue_lineage" if fmt=="ass" else "srt_cue_lineage"]}
        for path in published.values():
            destination=Path(sidecar_dir)/path.name
            if destination.exists() and not overwrite_sidecar:
                raise FileExistsError(f"Refusing to overwrite existing sidecar without overwrite_sidecar=True: {destination}")
        for fmt,path in published.items():
            destination=Path(sidecar_dir)/path.name
            _atomic_write(destination,path.read_text(encoding="utf-8"))
            result["sidecars"][fmt]=str(destination)
    return result


def _add_signs(result, signs, contract, cfg, presentation_observations, formats):
    from nvidia_transcribe.presentation import adaptive_config
    from nvidia_transcribe.sign_delivery import add_signs
    if cfg.ass_layout == "auto":
        # The configuration the dialogue was actually rendered with.
        cfg = replace(adaptive_config(cfg, presentation_observations),
                      ass_layout=result["presentation"].get("effective_layout", "auto"))
    duration = _finite_nonneg((contract.get("source") or {}).get("duration_s"))
    files = {fmt: Path(path).read_text(encoding="utf-8") for fmt, path in result["outputs"].items()}
    texts, report = add_signs(files, signs, config=cfg, observation=presentation_observations,
                              lineage=result["cue_lineage"], duration_s=duration, formats=formats)
    if report is not None:
        result["sign_cues"] = report
        for fmt, text in texts.items():
            if text != files[fmt]:
                _atomic_write(Path(result["outputs"][fmt]), text)


def rendered_geometry(contract, *, config=None, formats=("srt", "ass"),
                      presentation_observations=None, target_language="en", delivery_relief=True):
    """Physical geometry identity of a private render, with or without relief."""
    from tempfile import TemporaryDirectory
    from nvidia_transcribe.physical_authority import geometry_identity
    from nvidia_transcribe.pressure_delivery import physical_snapshot
    with TemporaryDirectory(prefix="nemovox-geometry-") as d:
        out=_render_subtitles(contract,output_dir=Path(d),episode_stem="geometry",
            target_language=target_language,formats=formats,config=config,
            presentation_observations=presentation_observations,delivery_relief=delivery_relief)
        return geometry_identity(physical_snapshot(contract,
            {**out,"files":out["outputs"],"subtitles":out["stats"]},
            {fmt:Path(path).read_bytes() for fmt,path in out["outputs"].items()}))


def _render_subtitles(
    contract, *, output_dir, episode_stem, target_language="en", formats=("srt","ass"),
    config=None, presentation_observations=None,
    hypothetical_members=(), delivery_relief=True,
):
    """Shared renderer; hypothetical members are confined to private previews."""
    from nvidia_transcribe.source_recovery_runtime import validate_interpretation
    validate_interpretation(contract)
    cfg = config or SubtitleConfig()
    utterances = contract.get("utterances") or []
    connected_units._validate_selected_units(utterances, require_complete=(
        (contract.get("translation_review") or {}).get("translation_unit_schema") == connected_units.SCHEMA),
        hypothetical_members=hypothetical_members)
    from nvidia_transcribe.presentation import admit_observations, adaptive_config, constrain_scene_padding, place_ass
    observation = admit_observations(presentation_observations, contract.get("source") or {})
    if cfg.ass_layout not in ("auto", "standard", "raised_main"):
        raise ValueError("Unknown ASS layout")
    if cfg.ass_layout == "auto":
        cfg = adaptive_config(cfg, observation)
    cues = build_display_cues(utterances, config=cfg,
                              scene_boundaries_s=(observation or {}).get("known_scene_boundaries_s", []))
    ass_cues = (_redistribute_connected_display(
        cues, utterances, cfg, (observation or {}).get("known_scene_boundaries_s", []))
        if "ass" in {f.strip().lower() for f in formats} else cues)
    constrain_scene_padding(cues, observation)
    # Unchanged ASS cues share the already-constrained objects; only new
    # display allocations need a separate scene-padding pass.
    constrain_scene_padding([c for c, original in zip(ass_cues, cues)
                             if c is not original], observation)
    displayed, overflow, unrenderable = assign_subtitle_lanes(
        ass_cues,
        utterances=utterances,
        overlap_threshold_s=cfg.overlap_threshold_s,
        max_lanes=cfg.ass_max_lanes,
        target_cps=cfg.target_cps,
        max_display_s=cfg.max_display_s,
        min_display_s=cfg.min_display_s,
        # Held cues stack only where the follower is positioned just above
        # them; explicit layouts would send it to the top of the frame.
        reading_hold=delivery_relief and cfg.ass_layout == "auto",
        hold_cap_cps=HOLD_CAP_CPS,
    )
    srt_displayed, srt_overflow, srt_unrenderable = assign_subtitle_lanes(
        cues, utterances=utterances, overlap_threshold_s=cfg.overlap_threshold_s,
        max_lanes=cfg.ass_max_lanes, target_cps=cfg.target_cps,
        max_display_s=cfg.max_display_s, min_display_s=cfg.min_display_s,
        allow_sequential_stacking=False, reading_hold=delivery_relief,
    )

    # Limit final display times after all extension/scheduling. Floor the
    # media boundary to the common ASS/SRT time precision so serialization
    # cannot round a cue past the actual file end. Raw bounds stay unchanged.
    duration = _finite_nonneg((contract.get("source") or {}).get("duration_s"))
    if duration is not None:
        limit = math.floor(duration * 100 + 1e-9) / 100
        for bucket, unavailable in ((displayed, unrenderable), (overflow, unrenderable),
                                    (srt_displayed, srt_unrenderable), (srt_overflow, srt_unrenderable)):
            kept = []
            for cue in bucket:
                if cue.end > limit:
                    cue.end = limit
                    cue.conflicts.append("display_clamped_at_media_end")
                if cue.end <= cue.start or round(cue.end * 100) <= round(cue.start * 100):
                    cue.unrenderable = True
                    cue.conflicts.append("unrenderable_outside_media_duration")
                    unavailable.append(cue)
                    continue
                # A final clamp can create a new reading-speed conflict.
                cue.conflicts = [c for c in cue.conflicts if not c.startswith("high_reading_speed:")]
                cps = len(cue.text) / (cue.end - cue.start)
                if cps > cfg.target_cps + 4:
                    cue.conflicts.append(f"high_reading_speed:{cps:.1f}cps")
                kept.append(cue)
            bucket[:] = kept
    presentation = {"layout": cfg.ass_layout, "status": "manual_override" if cfg.ass_layout != "auto" else "ass_not_requested"}
    if cfg.ass_layout == "auto" and "ass" in {f.strip().lower() for f in formats}:
        displayed, placement_overflow, presentation = place_ass(displayed, cfg, observation)
        overflow.extend(placement_overflow)
        if presentation["status"] == "measurement_unavailable":
            cfg = replace(cfg, ass_layout="raised_main")
            presentation["effective_layout"] = "raised_main"
    schedule_report = None
    if requested(cfg.schedule_aware_dwell):
        from nvidia_transcribe.schedule_dwell import improve_schedule
        from nvidia_transcribe.presentation import _regions
        if {"srt", "ass"} <= {f.strip().lower() for f in formats}:
            schedule_report = improve_schedule(
                utterances, cues, displayed, srt_displayed,
                [*overflow, *unrenderable, *srt_overflow, *srt_unrenderable], cfg,
                region_key=lambda start, end: _regions(cfg, observation, start, end),
                scene_boundaries=(observation or {}).get("known_scene_boundaries_s", []),
                measurement_available=presentation["status"] != "measurement_unavailable")
        else:
            schedule_report = {"schema": "nemovox-schedule-aware-dwell/v1",
                               "state": "requires_both_formats", "decisions": [],
                               "examined": 0, "allocated_ticks": 0, "budget_skipped": 0}
    # Bounded lead-in into free display time, per format after its final
    # schedule; positioned ASS keeps its solved caption region.
    from nvidia_transcribe.schedule_dwell import apply_lead_in
    boundaries = (observation or {}).get("known_scene_boundaries_s", [])
    windows = [w for w in (observation or {}).get("targeted_samples", []) if "window_s" in w]
    positioned = cfg.ass_layout == "auto" and presentation.get("status") == "measured"
    if positioned:
        from nvidia_transcribe.presentation import _regions
    lead_in = {
        "ass": apply_lead_in(displayed, cfg, windows=windows, scene_boundaries=boundaries,
                             region_key=(lambda start, end: _regions(cfg, observation, start, end))
                             if positioned else None),
        "srt": apply_lead_in(srt_displayed, cfg, windows=windows, scene_boundaries=boundaries),
    } if delivery_relief else {"ass": 0, "srt": 0}
    reading_holds = {"ass": _label_reading_holds(displayed), "srt": _label_reading_holds(srt_displayed)}
    all_renderable = list(srt_displayed) + list(srt_overflow)
    lang_tag = (target_language or "en").strip().lower()
    outputs: dict[str, str] = {}
    fmts = {f.strip().lower() for f in formats if f.strip()}
    # A hypothetical schedule is not emitted dialogue. Keep per-format
    # lineage, counts and conflicts restricted to requested outputs.
    if "ass" not in fmts:
        displayed, overflow, unrenderable = [], [], []
    if "srt" not in fmts:
        srt_displayed, srt_overflow, srt_unrenderable, all_renderable = [], [], [], []

    no_renderable_dialogue = bool(cues) and not (("srt" in fmts and all_renderable) or
                                                 ("ass" in fmts and displayed))
    dwell_applied = sum(d["state"] == "applied" for d in (schedule_report or {}).get("decisions", []))
    dwell_admission = decision(cfg.schedule_aware_dwell,
        "disabled" if schedule_report is None else "applied" if dwell_applied
        else "no_guarded_gain" if schedule_report["state"] == "evaluated" else schedule_report["state"],
        examined=(schedule_report or {}).get("examined", 0), applied=dwell_applied,
        budget_skipped=(schedule_report or {}).get("budget_skipped", 0))
    line_admission = decision(cfg.constituent_srt_lines,
        "not_requested_format", examined=0, applied=0)
    if "srt" in fmts:
        # The output language tag is a filename choice, not evidence that
        # the selected text is English. Source-preserving translation keeps
        # the original language even when its requested target is English.
        selected_language = (contract.get("source_language")
                             if (contract.get("translation") or {}).get("backend") == "none"
                             else contract.get("target_language"))
        srt_text = format_srt(all_renderable, config=cfg, target_language=selected_language or "",
                              admission=line_admission)
        srt_out = output_dir / f"{episode_stem}.{lang_tag}.srt"
        _atomic_write(srt_out, srt_text)
        outputs["srt"] = str(srt_out)

    if "ass" in fmts:
        ass_text = format_ass(displayed, config=cfg, title=f"{episode_stem} ({lang_tag})")
        ass_out = output_dir / f"{episode_stem}.{lang_tag}.ass"
        _atomic_write(ass_out, ass_text)
        outputs["ass"] = str(ass_out)

    conflict_cues = (displayed + overflow + unrenderable if "ass" in fmts
                     else srt_displayed + srt_overflow + srt_unrenderable)
    conflicts_summary = [
        {
            "utterance_id": c.utterance_id,
            "speaker": c.speaker,
            "lane": c.lane,
            "start": c.start,
            "end": c.end,
            "text": c.text,
            "conflicts": c.conflicts,
        }
        for c in conflict_cues
        if c.conflicts
    ]
    # Actual event bounds are distinct from allocated display sub-cue bounds.
    by_id = {str(u.get("utterance_id") or u.get("id") or f"utt-{i:04d}"): u
             for i, u in enumerate(utterances)}
    def lineage_for(placed, excess, unavailable, *, srt=False):
        lineage = []
        for disposition, bucket in (("displayed", placed), ("overflow", excess),
                                    ("unrenderable", unavailable)):
            for cue in bucket:
                ids = cue.display_occurrence_ids or [cue.utterance_id]
                for uid in ids:
                    row = by_id.get(uid)
                    if row is None:
                        continue
                    actual = (connected_units.interval({
                        "source_start": row.get("raw_source_start"), "source_end": row.get("raw_source_end")})
                        if (row.get("timestamp_provenance") or {}).get("timing_source") == "viewing_validation_overlay"
                        else connected_units.interval(row))
                    source_lineage = row.get("source_lineage") or {}
                    interpreted = source_lineage.get("policy") == "source-recovery/v1"
                    if interpreted:
                        actual = source_lineage.get("native_interval")
                    lineage.append({"occurrence_id": uid,
                        **({"source_interpretation": source_lineage} if interpreted else {}),
                        "display_occurrence_ids": ids,
                        "display_event_id": cue.display_order,
                        "translation_unit_id": cue.translation_unit_id,
                        "unit_occurrence_ids": cue.unit_occurrence_ids or [uid],
                        "actual_event_interval": actual,
                        "effective_event_interval": connected_units.interval(row),
                        "timing_status": cue.timing_status,
                        "display_allocation_interval": [cue.raw_start, cue.raw_end],
                        **({"display_allocation_basis": cue.display_allocation_basis}
                           if cue.display_allocation_basis else {}),
                        "display_interval": ([cue.start, cue.end]
                                             if disposition == "displayed" or (srt and disposition == "overflow")
                                             else None),
                        "disposition": ("displayed" if srt and disposition == "overflow" else disposition),
                        "lane": None if srt else cue.lane, "text": cue.text,
                        **({"display_anchor_occurrence_id": cue.utterance_id,
                            "display_text_segments": [
                                {"occurrence_id": owner, "token_start": start,
                                 "token_end": end, "text": text}
                                for owner, start, end, text in cue.display_text_segments]}
                           if cue.display_text_segments else {}),
                        "ass_position": None if srt else cue.ass_position,
                        "ass_bounds": None if srt else cue.ass_bounds,
                        "conflicts": list(cue.conflicts)})
        return lineage

    lineage = lineage_for(displayed, overflow, unrenderable)
    srt_lineage = lineage_for(srt_displayed, srt_overflow, srt_unrenderable, srt=True)
    return {
        "outputs": outputs,
        "sidecars": {},
        "cue_lineage": lineage,
        "srt_cue_lineage": srt_lineage,
        "presentation": presentation,
        "adaptive_admission": {"schedule_aware_dwell": dwell_admission,
                               "constituent_srt_lines": line_admission},
        **({"schedule_aware_dwell": schedule_report} if schedule_report is not None else {}),
        "no_renderable_dialogue":no_renderable_dialogue,
        "stats": {
            "total_input_utterances": len(utterances),
            "renderable_cues": len(all_renderable) if "srt" in fmts else len(displayed),
            "srt_displayed_cues": len(all_renderable),
            "srt_unrenderable_cues": len(srt_unrenderable),
            "ass_sequential_overlap_cues": sum("sequential_display_overlap" in c.conflicts for c in displayed),
            "ass_displayed_cues": len(displayed),
            "lead_in_cues": {f: lead_in[f] for f in ("ass", "srt") if f in fmts},
            "reading_hold_cues": {f: reading_holds[f] for f in ("ass", "srt") if f in fmts},
            "lane_stability_trims": {f: sum(any(x.startswith(LANE_STABILITY_TRIM) for x in c.conflicts)
                                            for c in cues_)
                                     for f, cues_ in (("ass", displayed), ("srt", srt_displayed)) if f in fmts},
            "reading_hold_caps": {f: sum(any(x.startswith(READING_HOLD_CAP) for x in c.conflicts)
                                         for c in cues_)
                                  for f, cues_ in (("ass", displayed), ("srt", srt_displayed)) if f in fmts},
            "ass_lane_1_top_cues": sum(1 for c in displayed if c.lane == 1),
            "ass_overflow_cues": len(overflow),
            "unrenderable_cues": len(unrenderable) if "ass" in fmts else len(srt_unrenderable),
            "conflict_cues": len(conflicts_summary),
            "ass_placement_conflict_cues": sum(any(x.startswith("placement_") for x in c.conflicts) for c in displayed + overflow),
        },
        "conflicts": conflicts_summary,
    }

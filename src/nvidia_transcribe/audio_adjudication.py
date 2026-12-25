"""Independent audio verdicts for disputed source-track lines (#155 O2).

For material disagreements qualified by O1 (``near_sound`` and
``different_words``, excluding homophones and same-sound names), acquires
unprompted ``neighbors`` audio crops under a shared window budget and records
one of three verdicts per disputed line:

- ``supports_caption``: independent Whisper favors the caption reading; eligible
  to enter ``source_track.admit`` as positive acoustic support.
- ``supports_recognition``: independent Whisper favors the original ASR reading.
- ``undecided``: empty, tied, out-of-bounds, or unresolved prior attempt; the
  line keeps its original text and shows the alternative in the transcript.

Repeated unprompted MOSS observations are recorded for diagnostics but never
count as independent support on their own.
"""
from __future__ import annotations

import difflib
import json
import os
from pathlib import Path
from typing import Any, Callable, Sequence

from opencc import OpenCC

from nvidia_transcribe import recognition_hints, source_track
from nvidia_transcribe.recording_context import digest

ADJUDICATION_SCHEMA = "nemovox-audio-adjudication/v1"
CHECKPOINT_SCHEMA = "nemovox-audio-adjudication-checkpoint/v1"
CHECKPOINT_NAME = "audio-adjudication.checkpoint.json"
VERDICTS = ("supports_caption", "supports_recognition", "undecided")
ELIGIBLE_DISPUTE_TYPES = ("near_sound", "different_words")

DEFAULT_SHARED_BUDGET = 12
PAD_S = 0.5
NEIGHBOR_MAX_S = 5.0
MIN_CROP_S = 0.4
SUPPORT_FLOOR = 0.55
SUPPORT_MARGIN = 0.08

_T2S = OpenCC("t2s")


def _write_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _norm(text: str, language: str = "zh") -> str:
    raw = text or ""
    if language == "zh":
        raw = _T2S.convert(raw)
    return source_track._comparable(raw, language)


def _pinyin(text: str, language: str) -> str:
    if language != "zh":
        return _norm(text, language)
    from pypinyin import Style, lazy_pinyin
    return " ".join(lazy_pinyin(_norm(text, language), style=Style.NORMAL))


def _char_sim(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def _best_window_sim(hyp: str, target: str) -> float:
    """Local sliding-window similarity so neighbor context does not dilute the target line."""
    if not hyp or not target:
        return 0.0
    if target in hyp:
        return 1.0
    if len(hyp) <= len(target) + 2:
        return _char_sim(hyp, target)
    best = _char_sim(hyp, target)
    tlen = len(target)
    for wlen in (max(1, tlen - 2), tlen, min(len(hyp), tlen + 2)):
        for i in range(0, len(hyp) - wlen + 1):
            sc = _char_sim(hyp[i:i + wlen], target)
            if sc > best:
                best = sc
    return best


def classify_dispute(asr_text: str, caption_text: str, language: str = "zh") -> str:
    """Classify a disputed pair into ``same_sound``, ``near_sound``, or ``different_words``."""
    a = _norm(asr_text, language)
    c = _norm(caption_text, language)
    if not a or not c or a == c:
        return "same_sound"
    if recognition_hints.same_sound(a, c, language):
        return "same_sound"
    ops = [op for op in difflib.SequenceMatcher(None, a, c, autojunk=False).get_opcodes() if op[0] != "equal"]
    if ops and all(
        op[0] == "replace" and recognition_hints.same_sound(a[op[1]:op[2]], c[op[3]:op[4]], language)
        for op in ops
    ):
        return "same_sound"
    if _char_sim(_pinyin(a, language), _pinyin(c, language)) >= 0.65:
        return "near_sound"
    return "different_words"


def meaning_impact_score(asr_text: str, caption_text: str, dispute_type: str, language: str = "zh") -> float:
    """Deterministic priority score estimating likely effect on meaning."""
    a = _norm(asr_text, language)
    c = _norm(caption_text, language)
    if not a or not c:
        return 0.0
    diff_chars = sum(
        max(i2 - i1, j2 - j1)
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, c, autojunk=False).get_opcodes()
        if op != "equal"
    )
    diff_share = diff_chars / max(1, max(len(a), len(c)))
    type_bonus = 1.0 if dispute_type == "different_words" else 0.5
    return round(type_bonus + diff_share + min(diff_chars, 8) * 0.05, 4)


def neighbor_crop_window(
    rows: Sequence[dict[str, Any]],
    row_index: int,
    duration_s: float,
) -> tuple[list[float] | None, str | None]:
    """Compute O1-selected ``neighbors`` crop bounds, rejecting intervals outside media."""
    row = rows[row_index]
    s = row.get("source_start")
    e = row.get("source_end")
    if s is None or e is None or duration_s <= 0:
        return None, "crop_outside_media"
    s, e = float(s), float(e)
    if s < 0.0 or e <= s or s >= duration_s or e > duration_s + 0.05:
        return None, "crop_outside_media"
    e = min(e, duration_s)
    if e - s < MIN_CROP_S:
        mid = (s + e) / 2.0
        s = max(0.0, mid - MIN_CROP_S / 2.0)
        e = min(duration_s, s + MIN_CROP_S)
    prev_s = rows[row_index - 1].get("source_start") if row_index > 0 else None
    next_e = rows[row_index + 1].get("source_end") if row_index + 1 < len(rows) else None
    lo = s - PAD_S if prev_s is None else min(s - PAD_S, max(s - NEIGHBOR_MAX_S, float(prev_s)))
    hi = e + PAD_S if next_e is None else max(e + PAD_S, min(e + NEIGHBOR_MAX_S, float(next_e)))
    lo = max(0.0, lo)
    hi = min(duration_s, hi)
    if hi <= lo:
        return None, "crop_outside_media"
    return [round(lo, 3), round(hi, 3)], None


def rank_disputed_nominations(
    rows: Sequence[dict[str, Any]],
    track_block: dict[str, Any],
    *,
    language: str,
    duration_s: float,
    max_windows: int = DEFAULT_SHARED_BUDGET,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select and rank O1-eligible disputed lines under one shared window budget."""
    idx_by_id = {r["id"]: i for i, r in enumerate(rows)}
    eligible: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for nom in track_block.get("nominations") or []:
        uid = nom["event_id"]
        if uid not in idx_by_id:
            continue
        row_idx = idx_by_id[uid]
        row = rows[row_idx]
        if row.get("source_lineage"):
            continue
        asr_text = row.get("source_text") or ""
        cap_text = nom.get("track_text") or ""
        dtype = classify_dispute(asr_text, cap_text, language)
        if dtype not in ELIGIBLE_DISPUTE_TYPES:
            skipped.append({"event_id": uid, "dispute_type": dtype, "reason": "homophone_excluded_from_audio"})
            continue
        crop, crop_err = neighbor_crop_window(rows, row_idx, duration_s)
        priority = meaning_impact_score(asr_text, cap_text, dtype, language)
        item = {
            "event_id": uid,
            "row_index": row_idx,
            "source_start": row.get("source_start"),
            "source_end": row.get("source_end"),
            "asr_text": asr_text,
            "caption_text": cap_text,
            "dispute_type": dtype,
            "priority_score": priority,
            "crop_window_s": crop,
            "crop_error": crop_err,
        }
        eligible.append(item)

    eligible.sort(key=lambda x: (-x["priority_score"], x["source_start"] or 0.0, x["event_id"]))
    limit = max(0, int(max_windows))
    selected = eligible[:limit]
    deferred = [
        {**item, "reason": "shared_window_budget"} for item in eligible[limit:]
    ] + skipped
    return selected, deferred


def compute_verdict(
    whisper_text: str | None,
    moss_text: str | None = None,
    *,
    asr_text: str,
    caption_text: str,
    language: str = "zh",
) -> dict[str, Any]:
    """Compute the three-way audio verdict using independent Whisper as judge.

    MOSS crop observations are recorded for diagnostics (``recognizer_agreement``)
    but never independently authorize ``supports_caption``.
    """
    asr = _norm(asr_text, language)
    cap = _norm(caption_text, language)
    w_hyp = _norm(whisper_text or "", language)
    m_hyp = _norm(moss_text or "", language)

    def _single(hyp: str) -> tuple[str, float, float]:
        if not hyp:
            return "undecided", 0.0, 0.0
        sc = _best_window_sim(hyp, cap)
        so = _best_window_sim(hyp, asr)
        if sc >= SUPPORT_FLOOR and sc > so + SUPPORT_MARGIN:
            return "supports_caption", sc, so
        if so >= SUPPORT_FLOOR and so > sc + SUPPORT_MARGIN:
            return "supports_recognition", sc, so
        return "undecided", sc, so

    w_verdict, w_cap, w_orig = _single(w_hyp)
    m_verdict, m_cap, m_orig = _single(m_hyp)

    if not w_hyp and not m_hyp:
        agreement = "both_empty"
    elif not w_hyp:
        agreement = "independent_empty"
    elif not m_hyp:
        agreement = "moss_empty"
    elif w_verdict == m_verdict:
        agreement = "agree"
    else:
        agreement = "disagree"

    if not w_hyp:
        reason = "independent_empty"
        verdict = "undecided"
    elif w_verdict == "supports_caption":
        reason = "independent_supports_caption"
        verdict = "supports_caption"
    elif w_verdict == "supports_recognition":
        reason = "independent_supports_recognition"
        verdict = "supports_recognition"
    else:
        reason = "independent_ambiguous"
        verdict = "undecided"

    return {
        "verdict": verdict,
        "reason": reason,
        "recognizer_agreement": agreement,
        "independent": {
            "verdict": w_verdict,
            "sim_caption": round(w_cap, 4),
            "sim_recognition": round(w_orig, 4),
            "empty": not bool(w_hyp),
        },
        "moss_crop": {
            "verdict": m_verdict,
            "sim_caption": round(m_cap, 4),
            "sim_recognition": round(m_orig, 4),
            "empty": not bool(m_hyp),
        },
    }


def adjudicate_disputed_lines(
    rows: Sequence[dict[str, Any]],
    track_block: dict[str, Any],
    *,
    language: str,
    duration_s: float,
    media_sha256: str,
    checkpoint_path: Path | str,
    acquire_crop: Callable[[dict[str, Any]], dict[str, Any]],
    max_windows: int = DEFAULT_SHARED_BUDGET,
    resume: bool = True,
    model_binding: Any = None,
) -> dict[str, Any]:
    """Acquire unprompted crop evidence and record verdicts with no-replay checkpoints.

    ``acquire_crop(item)`` receives one selected disputed item (with
    ``crop_window_s``) and returns ``{"whisper_segments": [...], "moss_text": str | None,
    "crop_sha256": str | None}``.

    On ``resume=True`` with matching binding, ``received`` entries are reused,
    while ``pending`` (unknown prior attempt) entries are NEVER replayed and
    resolve to ``verdict == "undecided"``.
    """
    selected, deferred = rank_disputed_nominations(
        rows, track_block, language=language, duration_s=duration_s, max_windows=max_windows,
    )
    ckpt = Path(checkpoint_path)
    binding = digest({
        "schema": ADJUDICATION_SCHEMA,
        "media_sha256": media_sha256,
        "language": language,
        "alignment_sha256": track_block.get("alignment_sha256"),
        "selected_ids": [
            {"id": s["event_id"], "crop": s["crop_window_s"], "asr": s["asr_text"], "cap": s["caption_text"]}
            for s in selected
        ],
        "model_binding": model_binding,
    })

    prior_entries: dict[str, dict[str, Any]] = {}
    reused = 0
    if resume and ckpt.exists():
        loaded = json.loads(ckpt.read_text(encoding="utf-8"))
        if loaded.get("schema") == CHECKPOINT_SCHEMA and loaded.get("binding") == binding:
            prior_entries = dict(loaded.get("entries") or {})

    state: dict[str, Any] = {
        "schema": CHECKPOINT_SCHEMA,
        "binding": binding,
        "entries": dict(prior_entries),
    }

    verdicts: list[dict[str, Any]] = []
    admitted_segments: list[dict[str, Any]] = []
    acquired_count = 0
    unknown_count = 0

    for item in selected:
        uid = item["event_id"]
        if item["crop_window_s"] is None:
            verdicts.append({
                "event_id": uid,
                "dispute_type": item["dispute_type"],
                "priority_score": item["priority_score"],
                "crop_window_s": None,
                "unprompted": True,
                "verdict": "undecided",
                "reason": item["crop_error"] or "crop_outside_media",
                "recognizer_agreement": "skipped",
            })
            continue

        prior = prior_entries.get(uid)
        if prior is not None:
            if prior.get("status") == "received":
                reused += 1
                entry = prior
            else:
                # Pending = unknown prior attempt: NEVER replay.
                unknown_count += 1
                verdicts.append({
                    "event_id": uid,
                    "dispute_type": item["dispute_type"],
                    "priority_score": item["priority_score"],
                    "crop_window_s": item["crop_window_s"],
                    "unprompted": True,
                    "verdict": "undecided",
                    "reason": "unresolved_prior_attempt",
                    "recognizer_agreement": "unknown_attempt",
                })
                continue
        else:
            state["entries"][uid] = {"status": "pending", "crop_window_s": item["crop_window_s"]}
            _write_atomic(ckpt, state)
            try:
                obs = acquire_crop(item)
            except Exception as exc:
                # Leave "pending" in checkpoint so resume never replays it.
                unknown_count += 1
                verdicts.append({
                    "event_id": uid,
                    "dispute_type": item["dispute_type"],
                    "priority_score": item["priority_score"],
                    "crop_window_s": item["crop_window_s"],
                    "unprompted": True,
                    "verdict": "undecided",
                    "reason": f"acquisition_error:{type(exc).__name__}",
                    "recognizer_agreement": "unknown_attempt",
                })
                continue
            acquired_count += 1
            entry = {
                "status": "received",
                "crop_window_s": item["crop_window_s"],
                "crop_sha256": obs.get("crop_sha256"),
                "whisper_segments": list(obs.get("whisper_segments") or []),
                "moss_text": obs.get("moss_text"),
            }
            state["entries"][uid] = entry
            _write_atomic(ckpt, state)

        w_segs = entry.get("whisper_segments") or []
        w_text = "".join(s.get("source_text") or s.get("text") or "" for s in w_segs)
        scored = compute_verdict(
            w_text,
            entry.get("moss_text"),
            asr_text=item["asr_text"],
            caption_text=item["caption_text"],
            language=language,
        )
        verdict_rec = {
            "event_id": uid,
            "dispute_type": item["dispute_type"],
            "priority_score": item["priority_score"],
            "crop_window_s": item["crop_window_s"],
            "crop_sha256": entry.get("crop_sha256"),
            "unprompted": True,
            **scored,
        }
        verdicts.append(verdict_rec)

        # Only supports_caption passes independent acoustic segments to source_track.admit.
        if scored["verdict"] == "supports_caption":
            for seg in w_segs:
                admitted_segments.append(seg)

    counts = {v: sum(1 for r in verdicts if r["verdict"] == v) for v in VERDICTS}
    return {
        "schema": ADJUDICATION_SCHEMA,
        "binding": binding,
        "language": language,
        "crop_shape": "neighbors",
        "unprompted": True,
        "shared_budget": max_windows,
        "selected_count": len(selected),
        "deferred_count": len(deferred),
        "reused_count": reused,
        "acquired_count": acquired_count,
        "unknown_attempt_count": unknown_count,
        "counts": counts,
        "verdicts": verdicts,
        "deferred": deferred,
        "admitted_independent_segments": admitted_segments,
    }

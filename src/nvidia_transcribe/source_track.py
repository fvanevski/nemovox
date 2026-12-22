"""Event-level alignment of an admitted source-language subtitle track.

An embedded source-language track is an editorial transcription of the same
speech: a witness, not acoustic truth. This module records, for each native
dialogue event, which track text the event corresponds to and how the two
differ. It changes nothing: the record is evidence that later stages may
nominate or admit under their own rules.

Alignment is deterministic and local in time. Events and track cues are
grouped into clusters of time-overlapping intervals; within a cluster the
concatenated event text is aligned with the concatenated cue text, so a cue
that spans two events, or an event that spans two cues, is projected onto the
events character by character. Track text that no event transcribes (merged or
dropped clauses) is attached to the adjacent event it overlaps in time.

Cue classes excluded from alignment: bracketed cards (on-screen notices,
credits and quotations carried as a whole parenthesised cue). Lyrics are
excluded by the caller once speech/singing activity is known.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
import unicodedata
from typing import Any, Iterable

SCHEMA = "nemovox-source-track-alignment/v1"
NAME = "source-track.alignment.json"
CLUSTER_PAD_S = 0.3
MAX_DIFFS = 8

CLASSES = ("identical", "format_variant", "same_reading_difference", "lexical_difference",
           "no_track_text")

# Interjections and sentence-final particles: an editor's choice to write or
# omit them is not a lexical difference. Japanese kana are word-internal, so
# only lengthening and gemination marks are dropped there; spelling choice is
# judged on readings.
_INTERJECTIONS = {
    "zh": set("啊呀哎嗯哼呃哦嘿嗨唉哈吧呢嘛吗么啦哇呗喽噢诶欸哟喂"),
    "ja": set("ーっッ"),
}
# Structural particles an editor writes interchangeably, and variant forms a
# Traditional→Simplified conversion leaves in place (著 as the aspect particle).
_DE = set("的地得")
_VARIANT = {"著": "着"}
# Disfluent repetition (我我, 等会等会等会) is collapsed on both sides.
_REPEAT = re.compile(r"(.{1,4}?)\1+")
_DIGITS = dict(zip("0123456789", "零一二三四五六七八九"))
_FRACTION = re.compile(r"(\d+)\s*/\s*(\d+)")
_CARD = re.compile(r"\s*[（(【\[〔].*[）)】\]〕]\s*", re.S)


def is_card(text: str) -> bool:
    """A cue whose whole text is one bracketed block: a card, not dialogue."""
    return bool(_CARD.fullmatch(text or ""))


def _comparable(text: str, language: str) -> str:
    """Letters, digits and CJK only, with written fractions and digits spelled out (zh)."""
    text = unicodedata.normalize("NFKC", text or "")
    if language == "zh":
        text = _FRACTION.sub(lambda m: f"{m.group(2)}分之{m.group(1)}", text)
        text = "".join(_DIGITS.get(ch, ch) for ch in text)
    return "".join(ch for ch in text if ch.isalnum())


def _formatless(text: str, language: str) -> str:
    drop = _INTERJECTIONS.get(language, set())
    text = "".join(ch for ch in text if ch not in drop)
    if language == "zh":
        text = "".join("的" if ch in _DE else _VARIANT.get(ch, ch) for ch in text)
    return _REPEAT.sub(r"\1", text)


def _same_reading(a: str, b: str, language: str) -> bool:
    from nvidia_transcribe.recognition_hints import same_sound
    return same_sound(a, b, language)


def _reading(text: str, language: str) -> str:
    if language == "ja":
        from nvidia_transcribe.recognition_hints import _hira
        return _hira(text)
    return text


def classify(native: str, track: str, language: str) -> tuple[str, list[dict[str, str]]]:
    """Difference class of one event's text against its aligned track text."""
    if not track:
        return "no_track_text", []
    if native == track:
        return "identical", []
    a, t = _formatless(native, language), _formatless(track, language)
    if a == t or (language == "ja" and _reading(a, language) == _reading(t, language)):
        return "format_variant", []
    diffs, same = [], True
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, t, autojunk=False).get_opcodes():
        # An erhua 儿 is a spoken/written suffix choice, not a different word.
        if op == "equal" or (language == "zh" and a[i1:i2].replace("儿", "") == t[j1:j2].replace("儿", "")):
            continue
        diffs.append({"op": op, "native": a[i1:i2], "track": t[j1:j2]})
        same = same and op == "replace" and _same_reading(a[i1:i2], t[j1:j2], language)
    if not diffs:
        return "format_variant", []
    return ("same_reading_difference" if same else "lexical_difference"), diffs[:MAX_DIFFS]


def _clusters(events, cues):
    """Groups of time-overlapping events and cues (indices into each list)."""
    items = sorted([(e["start"], e["end"], "e", i) for i, e in enumerate(events)]
                   + [(c["start"], c["end"], "c", i) for i, c in enumerate(cues)])
    groups, end = [], None
    for start, stop, kind, index in items:
        if end is None or start >= end + CLUSTER_PAD_S:
            groups.append(([], []))
            end = stop
        groups[-1][0 if kind == "e" else 1].append(index)
        end = max(end, stop)
    return groups


def _overlap(a, b) -> float:
    return max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))


def _project(events, cues, ev_ids, cue_ids):
    """Track characters (with their cue) assigned to each event of one cluster."""
    ev_ids = sorted(ev_ids, key=lambda i: (events[i]["start"], i))
    cue_ids = sorted(cue_ids, key=lambda i: (cues[i]["start"], i))
    a_owner = [i for i in ev_ids for _ in events[i]["text"]]
    t_chars = [(ch, k) for k in cue_ids for ch in cues[k]["text"]]
    A = "".join(events[i]["text"] for i in ev_ids)
    T = "".join(ch for ch, _ in t_chars)
    assigned: dict[int, list[tuple[str, int]]] = {i: [] for i in ev_ids}
    if not ev_ids or not T:
        return assigned
    if not A:
        # Events without comparable text: attach by time.
        for ch, k in t_chars:
            assigned[max(ev_ids, key=lambda i: _overlap(events[i], cues[k]))].append((ch, k))
        return assigned
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, A, T, autojunk=False).get_opcodes():
        if op == "delete":
            continue
        for j in range(j1, j2):
            ch, k = t_chars[j]
            if op in ("equal", "replace"):
                owner = a_owner[i1 + (j - j1) * (i2 - i1) // (j2 - j1)]
            else:  # insert: track text no event wrote
                before = a_owner[i1 - 1] if i1 > 0 else None
                after = a_owner[i1] if i1 < len(A) else None
                options = [o for o in (before, after) if o is not None]
                owner = options[0] if len(set(options)) == 1 else max(
                    options, key=lambda o: (_overlap(events[o], cues[k]), o == before))
            assigned[owner].append((ch, k))
    return assigned


def align(utterances: Iterable[dict[str, Any]], cues: Iterable[dict[str, Any]],
          language: str) -> dict[str, Any]:
    """Per-event alignment record of native events against admitted track cues."""
    cue_list = [dict(c) for c in cues]
    for n, c in enumerate(cue_list):
        c.setdefault("id", f"cue-{n:05d}")
    excluded = [{"cue_id": c["id"], "reason": "card"} for c in cue_list if c.get("card") or is_card(c["text"])]
    excluded_ids = {x["cue_id"] for x in excluded}
    dialogue = [{"id": c["id"], "start": float(c["start"]), "end": float(c["end"]),
                 "text": _comparable(c["text"], language)}
                for c in cue_list if c["id"] not in excluded_ids]
    dialogue = [c for c in dialogue if c["text"]]
    events = []
    for row in utterances:
        s, e = row.get("source_start"), row.get("source_end")
        if s is None or e is None:
            continue
        events.append({"id": row.get("id"), "start": float(s), "end": float(e),
                       "text": _comparable(row.get("source_text") or "", language)})
    records, unmatched = {}, []
    for ev_ids, cue_ids in _clusters(events, dialogue):
        if not ev_ids:
            unmatched.extend(dialogue[k]["id"] for k in cue_ids)
            continue
        for i, chars in _project(events, dialogue, ev_ids, cue_ids).items():
            ev = events[i]
            track = "".join(ch for ch, _ in chars)
            ids = list(dict.fromkeys(dialogue[k]["id"] for _, k in chars))
            cls, diffs = classify(ev["text"], track, language)
            records[ev["id"]] = {"event_id": ev["id"], "class": cls, "native_text": ev["text"],
                                 "track_text": track, "cue_ids": ids, "differences": diffs,
                                 "overlap_s": round(sum(_overlap(ev, dialogue[k]) for k in
                                                        dict.fromkeys(k for _, k in chars)), 3)}
    ordered = [records[e["id"]] for e in sorted(events, key=lambda e: (e["start"], e["end"]))
               if e["id"] in records]
    counts = {c: sum(r["class"] == c for r in ordered) for c in CLASSES}
    return {"schema": SCHEMA, "language": language, "events": ordered, "counts": counts,
            "excluded_cues": excluded, "unmatched_cue_ids": unmatched,
            "cues_sha256": digest([{k: c[k] for k in ("id", "start", "end", "text")} for c in cue_list])}


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()

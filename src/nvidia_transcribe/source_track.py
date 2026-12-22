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


# Subtitle conventions for sung lines. A track that marks any cue this way
# distinguishes lyrics from dialogue itself, including dialogue over music.
_LYRIC_MARK = re.compile(r"[♪♫♬🎵🎶〽]")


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
    lyric = {c["id"] for c in cue_list if _LYRIC_MARK.search(c["text"] or "")}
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
                                 "lyric_marked": bool(lyric & set(ids)),
                                 "overlap_s": round(sum(_overlap(ev, dialogue[k]) for k in
                                                        dict.fromkeys(k for _, k in chars)), 3)}
    ordered = [records[e["id"]] for e in sorted(events, key=lambda e: (e["start"], e["end"]))
               if e["id"] in records]
    counts = {c: sum(r["class"] == c for r in ordered) for c in CLASSES}
    return {"schema": SCHEMA, "language": language, "events": ordered, "counts": counts,
            "excluded_cues": excluded, "unmatched_cue_ids": unmatched,
            "track_marks_lyrics": bool(lyric),
            "cues_sha256": digest([{k: c[k] for k in ("id", "start", "end", "text")} for c in cue_list])}


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


# --- admission of source-track readings ------------------------------------------
#
# Declared prospectively (issue #136 F3), before qualification outcomes:
#   same_reading_orthography: every material difference replaces characters
#     with characters of the same reading. The recognizer's own acoustic
#     observation supports the reading; the editorial track supplies the
#     written form. No inference.
#   independent_acoustic_agreement: other lexical differences need an
#     independent recognizer observation of the event. A repeat of the native
#     recognizer is not independent support.
# Revised in v2 (#136 residual campaign, declared before validation): each
# material difference unit is decided on its own, so the admissible units of a
# line are taken and the rest keep the native reading. A same-reading unit is
# taken by orthography. A unit the track omits is never taken (tracks
# condense). Text a unit adds (two or more characters) that a neighbouring
# native event already holds (NEIGHBOUR_SHARE of it as a subsequence) is an
# alignment artifact and is not taken. A unit that would rewrite a name the
# recognition hints adopted (an occurrence of a hotword in the native text) is
# not taken: the adopted spelling is the series' and the track may vary it.
# Any other unit is taken when replacing
# only that unit lets the native line explain at least UNIT_SUPPORT of the
# unit's tokens more of the independent observation (longest common
# subsequence over toneless pinyin or kana), and at least one. The observation
# is the independent segments that mostly overlap the event (most of the
# segment or most of the event).
# Anything else stays unresolved. Timing, speaker and identity never change.

ADMISSION_POLICY = "source-track-admission/v2"
UNIT_SUPPORT = 0.5
NEIGHBOURS = 2
NEIGHBOUR_SHARE = 0.8
READING_KIND = "source_track_reading"


def patched(native_raw: str, track_text: str, language: str, accept=None) -> str:
    """Native text with only its material differences replaced by the track's.

    Alignment runs on comparable characters; each is mapped back to the raw
    native unit it came from (a character, or a written fraction), so native
    punctuation, interjections, numeral style and single function words are
    kept and only materially different readings are taken from the track.
    ``accept(A, i1, i2, b)``, when given, decides each material unit (native
    comparable characters ``A[i1:i2]`` against track ``b``); refused units keep
    the native reading.
    """
    from nvidia_transcribe.source_assessment import _immaterial
    units, owner, comparable = [], [], []
    pos = 0
    while pos < len(native_raw):
        m = _FRACTION.match(native_raw, pos) if language == "zh" else None
        unit = m.group(0) if m else native_raw[pos]
        c = _comparable(unit, language)
        units.append(unit)
        owner.extend([len(units) - 1] * len(c))
        comparable.append(c)
        pos += len(unit)
    A = "".join(comparable)
    drop = _INTERJECTIONS.get(language, set())
    before: dict[int, str] = {}
    replaced: dict[int, str] = {}
    removed: set[int] = set()
    tail = ""
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, A, track_text, autojunk=False).get_opcodes():
        a, b = A[i1:i2], track_text[j1:j2]
        if op == "equal" or _formatless(a, language) == _formatless(b, language) or _immaterial(
                {"op": op, "native": a, "track": b}, language):
            continue
        if accept is not None and not accept(A, i1, i2, b):
            continue
        # Interjections stay as the native recognizer wrote them, on both sides.
        core = "".join(ch for ch in b if ch not in drop)
        span = list(dict.fromkeys(owner[i1:i2]))
        targets = [u for u in span if not all(ch in drop for ch in comparable[u])]
        if targets:
            first = targets[0]
            if len(targets) == 1 and len(span) == 1 and comparable[first] != a:
                # Part of one unit (a written fraction) changed: rewrite that unit.
                k = owner.index(first)
                core = comparable[first][:i1 - k] + core + comparable[first][i2 - k:]
            replaced[first] = replaced.get(first, "") + core
            removed.update(targets[1:])
        elif i1 < len(owner):
            before[owner[i1]] = before.get(owner[i1], "") + core
        else:
            tail += core
    out = []
    for k, unit in enumerate(units):
        out.append(before.get(k, ""))
        if k in replaced:
            out.append(replaced[k])
        elif k not in removed:
            out.append(unit)
    return "".join(out) + tail


def _tokens(text: str, language: str) -> list[str]:
    if language == "zh":
        from pypinyin import lazy_pinyin
        return lazy_pinyin(text)
    return list(_reading(text, language))


def _lcs(x: list[str], y: list[str]) -> int:
    prev = [0] * (len(y) + 1)
    for u in x:
        cur = [0]
        for k, v in enumerate(y):
            cur.append(prev[k] + 1 if u == v else max(prev[k + 1], cur[k]))
        prev = cur
    return prev[-1]


def _unit_gain(A: str, i1: int, i2: int, b: str, heard: list[str], language: str) -> tuple[int, int]:
    """Heard tokens explained by the track unit over the native one, and the unit's size.

    The native line and the native line with only this unit replaced are each
    matched against the independent observation (longest common token
    subsequence), so the comparison is local to the unit and not diluted by
    the length of the line.
    """
    gain = _lcs(_tokens(A[:i1] + b + A[i2:], language), heard) - _lcs(_tokens(A, language), heard)
    return gain, len(_tokens(b, language))


def admit(rows, block, *, language, independent=None, lineage_policy):
    """Apply admissible track readings to nominated events.

    ``independent`` is a list of absolute-timed independent recognizer
    segments, or None when no acoustic acquisition ran. Returns the rows,
    the interpretation decisions and one disposition per nomination.
    """
    from copy import deepcopy
    by_id = {r["id"]: r for r in rows}
    order = {r["id"]: k for k, r in enumerate(rows)}
    out = {r["id"]: r for r in rows}
    decisions, dispositions = [], []
    names = [_comparable(w, language) for w in block.get("adopted_names") or []]
    for n in block.get("nominations") or []:
        uid = n["event_id"]
        row = by_id.get(uid)
        base = {"event_id": uid, "class": n["class"]}
        if row is None or row.get("source_lineage"):
            dispositions.append({**base, "status": "unresolved", "reason": "event_reinterpreted_by_recovery"})
            continue
        evidence = {"admission_policy": ADMISSION_POLICY, "alignment_sha256": block["alignment_sha256"],
                    "cue_ids": n["cue_ids"], "native_text": row["source_text"], "track_text": n["track_text"],
                    "differences": n["differences"]}
        position = order.get(uid, 0)
        nearby = [_formatless(_comparable(rows[k].get("source_text") or "", language), language)
                  for k in range(max(0, position - NEIGHBOURS), min(len(rows), position + NEIGHBOURS + 1))
                  if k != position]
        heard = None
        if independent is not None:
            span = (row["source_start"], row["source_end"])
            # A segment belongs to the event when most of it, or most of the
            # event, lies in their overlap (crop lead-ins pad segment starts).
            text = "".join(_comparable(s.get("source_text") or "", language) for s in independent
                           if min(span[1], s["source_end"]) - max(span[0], s["source_start"])
                           > 0.5 * min(s["source_end"] - s["source_start"], span[1] - span[0]))
            heard = _tokens(text, language) if text else None
            if heard:
                evidence["independent"] = {"text": text}
        units = []

        def accept(A, i1, i2, b):
            a = A[i1:i2]
            unit = {"native": a, "track": b}
            held = [(m.start(), m.end()) for w in names if w for m in re.finditer(re.escape(w), A)]
            if any(s0 < i2 and i1 < e0 if i2 > i1 else s0 < i1 < e0 for s0, e0 in held):
                unit["decision"] = "adopted_name_kept"
            elif a and _same_reading(a, b, language):
                unit["decision"] = "same_reading_orthography"
            elif not b:
                unit["decision"] = "track_omission_not_taken"
            elif len(b) - len(a) >= 2 and any(
                    _lcs(list(_formatless(b, language)), list(x)) >= NEIGHBOUR_SHARE * len(_formatless(b, language))
                    for x in nearby):
                unit["decision"] = "neighbour_text_not_taken"
            elif not heard:
                unit["decision"] = "no_independent_acoustic_observation"
            else:
                gain, size = _unit_gain(A, i1, i2, b, heard, language)
                unit.update(heard_gain=gain, unit_tokens=size)
                unit["decision"] = ("independent_acoustic_agreement"
                                    if gain >= max(1, UNIT_SUPPORT * size)
                                    else "independent_observation_does_not_favor_track")
            units.append(unit)
            return unit["decision"] in ("same_reading_orthography", "independent_acoustic_agreement")

        text = patched(row["source_text"], n["track_text"], language, accept)
        evidence["units"] = units
        taken = sorted({u["decision"] for u in units} & {"same_reading_orthography", "independent_acoustic_agreement"})
        if not taken or not _comparable(text, language) or text == row["source_text"]:
            reasons = [u["decision"] for u in units if u["decision"] not in taken]
            dispositions.append({**base, "status": "unresolved",
                                 "reason": reasons[0] if reasons else "no_material_change_after_patch",
                                 "units": units})
            continue
        rule = "independent_acoustic_agreement" if "independent_acoustic_agreement" in taken else "same_reading_orthography"
        new = deepcopy(row)
        new["source_text"] = text
        new["alignment_status"] = "source_interpreted"
        new["source_lineage"] = {
            "policy": lineage_policy, "kind": READING_KIND, "native_occurrence_ids": [uid],
            "native_interval": [row["source_start"], row["source_end"]],
            "native_speaker_id": row["speaker_id"], "evidence": {**evidence, "rule": rule},
            "timing_status": "unchanged_native_segment", "speaker_status": "native_label_unverified"}
        out[uid] = new
        decisions.append({"kind": READING_KIND, "native_id": uid, "interpreted_ids": [uid]})
        partial = any(u["decision"] not in taken for u in units)
        dispositions.append({**base, "status": "admitted", "rule": rule, "partial": partial, "units": units})
    return [out[r["id"]] for r in rows], decisions, dispositions

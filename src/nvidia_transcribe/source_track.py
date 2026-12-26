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
Locally displaced distinctive text anchors can withhold a time-based assignment.
Their offsets are editorial observations and never change either clock.

Cue classes excluded from alignment: bracketed cards (on-screen notices,
credits and quotations carried as a whole parenthesised cue, or as whole
parenthesised lines beside a spoken one). ``signs`` records them separately,
bound to the alignment. Lyrics are excluded by the caller once speech/singing
activity is known.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
import difflib
from functools import lru_cache
import hashlib
import json
import re
from statistics import median
import unicodedata
from typing import Any, Iterable

SCHEMA = "nemovox-source-track-alignment/v1"
NAME = "source-track.alignment.json"
CLUSTER_PAD_S = 0.3
MAX_DIFFS = 8
DROPPED_SHARE = 0.5

# Local search bounds. Multiple strong, distinctive correspondences are needed
# before withholding otherwise useful time-based evidence.
_CLOCK_SEARCH_S = 8.0
_CLOCK_MIN_SHIFT_S = 1.5
_CLOCK_MAX_ANCHOR_GAP_S = 16.0
_CLOCK_TOLERANCE_S = 0.75
_CLOCK_MAX_DURATION_DELTA_S = 2.5
_CLOCK_MIN_ANCHOR_CHARS = 5
_CLOCK_MIN_ANCHORS = 3
_CLOCK_MIN_SIMILARITY = 0.85
_CLOCK_UNIQUENESS_MARGIN = 0.12
CLOCK_POLICY = "source-track-clock/v1"
UNCERTAIN_CORRESPONDENCE = "uncertain_correspondence"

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
_OPEN, _CLOSE = "（(【[〔", "）)】]〕"
# A bracketed line up to this length may be an annotation (speaker label, sound);
# whether it is one depends on how the track uses them (see signs()).
ANNOTATION_CHARS = 16


def bracketed(text: str) -> list[tuple[int, int]]:
    """Spans of the outermost bracketed blocks, brackets included."""
    spans, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch in _OPEN:
            start = i if depth == 0 else start
            depth += 1
        elif ch in _CLOSE and depth:
            depth -= 1
            if depth == 0:
                spans.append((start, i + 1))
    if depth:  # an unclosed inner bracket: the block runs to the last closing one
        end = max((i + 1 for i, ch in enumerate(text) if ch in _CLOSE and i > start), default=None)
        if end is not None:
            spans.append((start, end))
    return spans


def is_card(text: str) -> bool:
    """A cue made only of bracketed blocks: a card, not dialogue."""
    spans = bracketed(text or "")
    outside = "".join((text or "")[a:b] for a, b in zip([0, *(e for _, e in spans)],
                                                       [*(s for s, _ in spans), len(text or "")]))
    return bool(spans) and not outside.strip()


def split_card(text: str) -> tuple[list[str], str]:
    """Card lines (outer brackets removed) and the remaining text of one cue.

    A whole-card cue has no remaining text. Beside dialogue, only a block that
    fills its own lines is separated.
    """
    whole = is_card(text)
    lines, rest, pos = [], [], 0
    for start, end in bracketed(text):
        own_lines = not text[:start].rpartition("\n")[2].strip() and not text[end:].partition("\n")[0].strip()
        if whole or own_lines:
            lines.extend(x.strip() for x in text[start + 1:end - 1].split("\n") if x.strip())
            rest.append(text[pos:start])
            pos = end
    rest.append(text[pos:])
    return lines, "".join(rest).strip()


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


def worded(text: str, language: str) -> bool:
    """Whether comparable text holds more than interjections."""
    return bool(set(text) - set(_INTERJECTIONS.get(language, set())))


@lru_cache(maxsize=8192)
def _tone_readings(char: str) -> frozenset[str]:
    from pypinyin import Style, pinyin

    return frozenset(pinyin(char, style=Style.TONE3, heteronym=True, neutral_tone_with_five=True)[0])


def _same_reading(a: str, b: str, language: str) -> bool:
    from nvidia_transcribe.recognition_hints import same_sound

    if not same_sound(a, b, language):
        return False
    if language != "zh":
        return True
    # Use the native reading to disambiguate a polyphonic caption name. A
    # shared rare reading of both characters does not by itself settle it.
    tones = _tokens(a, language)
    return len(tones) == len(a) and all(x == y or tone in _tone_readings(y)
                                       for x, y, tone in zip(a, b, tones, strict=True))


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
    """Track characters (with their cue) assigned to each event of one cluster,
    and how many characters of each cue the events write themselves."""
    written: dict[int, int] = {}
    ev_ids = sorted(ev_ids, key=lambda i: (events[i]["start"], i))
    cue_ids = sorted(cue_ids, key=lambda i: (cues[i]["start"], i))
    a_owner = [i for i in ev_ids for _ in events[i]["text"]]
    t_chars = [(ch, k) for k in cue_ids for ch in cues[k]["text"]]
    A = "".join(events[i]["text"] for i in ev_ids)
    T = "".join(ch for ch, _ in t_chars)
    assigned: dict[int, list[tuple[str, int]]] = {i: [] for i in ev_ids}
    if not ev_ids or not T:
        return assigned, written
    if not A:
        # Events without comparable text: attach by time.
        for ch, k in t_chars:
            assigned[max(ev_ids, key=lambda i: _overlap(events[i], cues[k]))].append((ch, k))
        return assigned, written
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, A, T, autojunk=False).get_opcodes():
        if op == "delete":
            continue
        for j in range(j1, j2):
            ch, k = t_chars[j]
            written[k] = written.get(k, 0) + (op == "equal")
            if op in ("equal", "replace"):
                owner = a_owner[i1 + (j - j1) * (i2 - i1) // (j2 - j1)]
            else:  # insert: track text no event wrote
                before = a_owner[i1 - 1] if i1 > 0 else None
                after = a_owner[i1] if i1 < len(A) else None
                options = [o for o in (before, after) if o is not None]
                owner = options[0] if len(set(options)) == 1 else max(
                    options, key=lambda o: (_overlap(events[o], cues[k]), o == before))
            assigned[owner].append((ch, k))
    return assigned, written


def _dropped(cue, events, written: int) -> bool:
    """Whether the recording lacks this line although an event stands beside it:
    most of its time is outside every event and most of its text in none."""
    return (_outside(cue, events) >= DROPPED_SHARE * (cue["end"] - cue["start"])
            and written < DROPPED_SHARE * len(cue["text"]))


# Subtitle conventions for sung lines. A track that marks any cue this way
# distinguishes lyrics from dialogue itself, including dialogue over music.
_LYRIC_MARK = re.compile(r"[♪♫♬🎵🎶〽]")


def lyric_marked(text: str) -> bool:
    return bool(_LYRIC_MARK.search(text))


def _outside(event, cues) -> float:
    """Seconds of the event that none of the cues covers."""
    outside, at = 0.0, event["start"]
    for c in sorted(cues, key=lambda c: c["start"]):
        outside += max(0.0, min(c["start"], event["end"]) - at)
        at = max(at, min(c["end"], event["end"]))
    return outside + event["end"] - at


def _clock_anchors(events, cues, lyric_ids):
    """Mutual best text matches, with a margin over all local alternatives."""
    def eligible(row):
        return len(row["text"]) >= _CLOCK_MIN_ANCHOR_CHARS and len(set(row["text"])) >= 4

    native = sorted((e for e in events if eligible(e)), key=lambda r: r["start"])
    captions = sorted((c for c in cues if c["id"] not in lyric_ids and eligible(c)), key=lambda r: r["start"])
    starts = [c["start"] for c in captions]
    by_event, by_caption = defaultdict(list), defaultdict(list)
    for i, ev in enumerate(native):
        lo = bisect_left(starts, ev["start"] - _CLOCK_SEARCH_S)
        hi = bisect_right(starts, ev["start"] + _CLOCK_SEARCH_S)
        for j in range(lo, hi):
            match = difflib.SequenceMatcher(None, ev["text"], captions[j]["text"], autojunk=False)
            if match.quick_ratio() >= _CLOCK_MIN_SIMILARITY - _CLOCK_UNIQUENESS_MARGIN:
                score = match.ratio()
                by_event[i].append((score, j))
                by_caption[j].append((score, i))

    def unique_best(matches):
        ranked = sorted(matches, reverse=True)
        if (ranked and ranked[0][0] >= _CLOCK_MIN_SIMILARITY
                and (len(ranked) == 1 or ranked[0][0] - ranked[1][0] >= _CLOCK_UNIQUENESS_MARGIN)):
            return ranked[0][1]
        return None

    caption_owner = {j: unique_best(matches) for j, matches in by_caption.items()}
    anchors = []
    for i, matches in by_event.items():
        j = unique_best(matches)
        if j is None or caption_owner[j] != i:
            continue
        ev, caption = native[i], captions[j]
        start_delta = caption["start"] - ev["start"]
        end_delta = caption["end"] - ev["end"]
        if abs(start_delta - end_delta) <= _CLOCK_MAX_DURATION_DELTA_S:
            anchors.append((ev, caption, (start_delta + end_delta) / 2))
    return anchors


def _clock_disagreements(events, cues, lyric_ids):
    anchors = _clock_anchors(events, cues, lyric_ids)
    runs = []
    current = []
    for ev, caption, offset in anchors:
        shifted = _CLOCK_MIN_SHIFT_S <= abs(offset) <= _CLOCK_SEARCH_S
        if current and (not shifted
                        or ev["start"] - current[-1][0]["start"] > _CLOCK_MAX_ANCHOR_GAP_S
                        or abs(caption["start"] - current[-1][1]["start"]) > _CLOCK_MAX_ANCHOR_GAP_S):
            runs.append(current)
            current = []
        if shifted:
            current.append((ev, caption, offset))
    if current:
        runs.append(current)

    blocks = []
    for run in runs:
        if len(run) < 2:
            continue
        offsets = [offset for _, _, offset in run]
        consistent = (len(run) >= _CLOCK_MIN_ANCHORS and max(offsets) - min(offsets) <= _CLOCK_TOLERANCE_S
                      and all(a["start"] < b["start"] and c["start"] < d["start"]
                              for (a, c, _), (b, d, _) in zip(run, run[1:])))
        blocks.append({
            "status": "consistent_offset" if consistent else "ambiguous_offset",
            "editorial_offset_s": round(median(offsets), 3) if consistent else None,
            "interval_s": [min(row["start"] for pair in run for row in pair[:2]),
                           max(row["end"] for pair in run for row in pair[:2])],
            "anchors": [{"event_id": ev["id"], "cue_id": cap["id"],
                         "native_interval_s": [ev["start"], ev["end"]],
                         "cue_interval_s": [cap["start"], cap["end"]]} for ev, cap, _ in run],
        })
    return blocks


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
    lyric = {c["id"] for c in cue_list if lyric_marked(c["text"] or "")}
    events = []
    for row in utterances:
        s, e = row.get("source_start"), row.get("source_end")
        if s is None or e is None:
            continue
        events.append({"id": row.get("id"), "start": float(s), "end": float(e),
                       "text": _comparable(row.get("source_text") or "", language)})
    clock_blocks = _clock_disagreements(events, dialogue, lyric)
    clock_spans = [block["interval_s"] for block in clock_blocks]

    def withheld(row):
        return any(row["start"] < end and row["end"] > start for start, end in clock_spans)

    records, unmatched = {}, []
    ordinary_events = []
    for ev in events:
        if withheld(ev):
            records[ev["id"]] = {"event_id": ev["id"], "class": UNCERTAIN_CORRESPONDENCE,
                                 "native_text": ev["text"], "track_text": "", "cue_ids": [],
                                 "differences": [], "outside_cues_s": None, "lyric_marked": False,
                                 "overlap_s": 0.0}
        else:
            ordinary_events.append(ev)
    withheld_cue_ids = [c["id"] for c in dialogue if withheld(c)]
    withheld_cues = set(withheld_cue_ids)
    dialogue = [c for c in dialogue if c["id"] not in withheld_cues]
    for ev_ids, cue_ids in _clusters(ordinary_events, dialogue):
        if not ev_ids:
            unmatched.extend({**dialogue[k], "lyric_marked": dialogue[k]["id"] in lyric} for k in cue_ids)
            continue
        assigned, written = _project(ordinary_events, dialogue, ev_ids, cue_ids)
        unmatched.extend({**dialogue[k], "lyric_marked": dialogue[k]["id"] in lyric} for k in cue_ids
                         if _dropped(dialogue[k], [ordinary_events[i] for i in ev_ids], written.get(k, 0)))
        for i, chars in assigned.items():
            ev = ordinary_events[i]
            track = "".join(ch for ch, _ in chars)
            ids = list(dict.fromkeys(dialogue[k]["id"] for _, k in chars))
            own = [dialogue[k] for k in dict.fromkeys(k for _, k in chars)]
            cls, diffs = classify(ev["text"], track, language)
            # Padding admits candidates for text projection. Changing a word
            # needs real overlap and a clear owner for cues supplying new text.
            uncertain = False
            if diffs:
                changed_cues = {k for op, _, _, start, stop in difflib.SequenceMatcher(
                    None, ev["text"], track, autojunk=False).get_opcodes() if op in ("replace", "insert")
                    for _, k in chars[start:stop]}
                for k in changed_cues:
                    c = dialogue[k]
                    overlap = _overlap(ev, c)
                    if (overlap <= 0.5 * min(ev["end"] - ev["start"], c["end"] - c["start"])
                            or any(other != i and _overlap(ordinary_events[other], c) >= overlap
                                   for other in ev_ids)):
                        uncertain = True
                        break
            records[ev["id"]] = {"event_id": ev["id"], "class": cls, "native_text": ev["text"],
                                 "track_text": track, "cue_ids": ids, "differences": diffs,
                                 **({"association": "uncertain"} if uncertain else {}),
                                 "outside_cues_s": round(_outside(ev, own), 3) if own else None,
                                 "lyric_marked": bool(lyric & set(ids)),
                                 "overlap_s": round(sum(_overlap(ev, dialogue[k]) for k in
                                                        dict.fromkeys(k for _, k in chars)), 3)}
    ordered = [records[e["id"]] for e in sorted(events, key=lambda e: (e["start"], e["end"]))
               if e["id"] in records]
    counts = {c: sum(r["class"] == c for r in ordered) for c in CLASSES}
    if clock_blocks:
        counts[UNCERTAIN_CORRESPONDENCE] = len(events) - len(ordinary_events)
    return {"schema": SCHEMA, "language": language, "events": ordered, "counts": counts,
            "excluded_cues": excluded, "unmatched_cues": unmatched,
            **({"clock_disagreements": clock_blocks, "clock_withheld_cue_ids": withheld_cue_ids,
                "clock_policy": CLOCK_POLICY} if clock_blocks else {}),
            "track_marks_lyrics": bool(lyric),
            "cues_sha256": digest([{k: c[k] for k in ("id", "start", "end", "text")} for c in cue_list])}


# --- on-screen cards ------------------------------------------------------------------
#
# Declared prospectively (issue #144 J1). Classes come only from structure: where
# in the episode a card stands, its length, its recurrence and the dialogue
# around it. They choose handling and never discard a card.

SIGNS_SCHEMA = "nemovox-source-track-signs/v1"
SIGNS_NAME = "source-track.signs.json"
SIGN_CLASSES = ("title", "credit_disclaimer", "name_caption", "profile")
OPENING_SHARE = 0.2
CLOSING_SHARE = 0.8
TITLE_CHARS = 12
LONG_CHARS = 24
# A track that annotates sounds and speakers beside its dialogue brackets sounds
# on their own cues too; its short bracketed cues are not on-screen text.
MIN_ANNOTATED_CUES = 3
ANNOTATED_SHARE = .05
# Share of a bracketed cue's reading that unaligned speech in its span covers.
SPOKEN_SHARE = 0.6
SAME_CARD_GAP_S = 0.05


def _sign_class(sign) -> str:
    signals = sign["signals"]
    long = signals["characters"] > LONG_CHARS
    if signals["occurrences"] > 1 and not long:
        return "title"
    if signals["position"] < OPENING_SHARE:
        if long:
            return "credit_disclaimer"
        if signals["dialogue_gap_s"] != 0.0:  # speech under a card marks a caption
            return "title" if signals["characters"] <= TITLE_CHARS else "credit_disclaimer"
    elif signals["position"] >= CLOSING_SHARE and long:
        return "profile"
    return "name_caption"


def _spoken(cue, lines, speech, language: str) -> bool:
    """Whether the recording speaks the card and no dialogue cue carries that speech."""
    card = _tokens(_comparable("".join(lines), language), language)
    heard = [t for s in speech if _overlap(cue, s) > 0
             for t in _tokens(_comparable(s["text"], language), language)]
    return bool(heard) and _lcs(card, heard) >= SPOKEN_SHARE * len(card)


def _short(lines: list[str]) -> bool:
    return len(lines) == 1 and len(lines[0]) <= ANNOTATION_CHARS


def signs(cues: Iterable[dict[str, Any]], language: str, *, duration_s: float,
          alignment_sha256: str, unaligned_speech: Iterable[dict[str, Any]] = ()) -> dict[str, Any]:
    """Record of the track's card cues, bound to the alignment of the same cues.

    Signs are editorial on-screen text, not native speech events.
    ``unaligned_speech`` is the timed text of events without any track text: a
    bracketed cue that matches it is the track's cue for that speech (an inner
    voice or narration), already delivered as dialogue. A card that a character
    reads aloud has its own dialogue cue and stays a sign.
    """
    speech = list(unaligned_speech)
    cue_list = [{**c, "id": c.get("id", f"cue-{n:05d}")} for n, c in enumerate(cues)]
    dialogue = [c for c in cue_list if not (c.get("card") or is_card(c["text"]))]
    # Notes within a spoken line mark a track that annotates sounds and speakers.
    # Short notes on their own line do so only when they run through the track: a
    # few of them are cards shown while someone speaks.
    own_line = sum(_short(c.get("card_lines") or []) for c in dialogue)
    annotated = (sum(bool(c.get("annotated")) for c in dialogue) >= MIN_ANNOTATED_CUES
                 or own_line >= max(MIN_ANNOTATED_CUES, ANNOTATED_SHARE * len(dialogue)))
    found, excluded = [], []
    for c in sorted(cue_list, key=lambda c: (c["start"], c["end"])):
        lines = c.get("card_lines") or []
        size = len(_comparable("".join(lines), language))
        if not size:
            continue
        if any(lyric_marked(x) for x in lines):
            excluded.append({"cue_id": c["id"], "reason": "lyric"})
            continue
        if annotated and _short(lines):
            excluded.append({"cue_id": c["id"], "reason": "sound_or_speaker_annotation"})
            continue
        if speech and _spoken(c, lines, speech, language):
            excluded.append({"cue_id": c["id"], "reason": "spoken_text"})
            continue
        gap = min((max(0.0, d["start"] - c["end"], c["start"] - d["end"]) for d in dialogue), default=None)
        # Outline and fill layers, or a card carried on by the next cue: one sign.
        same = next((s for s in reversed(found) if c["start"] <= s["end"] + SAME_CARD_GAP_S
                     and _comparable(s["text"], language) == _comparable(" ".join(lines), language)), None)
        if same is not None:
            same["end"] = max(same["end"], float(c["end"]))
            same.setdefault("merged_cue_ids", []).append(c["id"])
            continue
        found.append({"cue_id": c["id"], "start": float(c["start"]), "end": float(c["end"]),
                      "text": " ".join(lines), "lines": list(lines),
                      **({"position": c["position"]} if "position" in c else {}),
                      "shares_cue_with_dialogue": not (c.get("card") or is_card(c["text"])),
                      "signals": {"position": round(c["start"] / duration_s, 4), "characters": size,
                                  "line_count": len(lines),
                                  "dialogue_gap_s": None if gap is None else round(gap, 3)}})
    keys = [_comparable(s["text"], language) for s in found]
    for sign, key in zip(found, keys):
        sign["signals"]["occurrences"] = keys.count(key)
        sign["class"] = _sign_class(sign)
    return {"schema": SIGNS_SCHEMA, "language": language, "alignment_sha256": alignment_sha256,
            "authority": "editorial_source_track_not_speech", "signs": found, "excluded_cues": excluded,
            "counts": {c: sum(s["class"] == c for s in found) for c in SIGN_CLASSES}}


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
# subsequence over tone-marked pinyin or kana), and at least one. The observation
# is the independent segments that mostly overlap the event (most of the
# segment or most of the event).
# Anything else stays unresolved. Timing, speaker and identity never change.

ADMISSION_POLICY = "source-track-admission/v3"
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
        from pypinyin import Style, lazy_pinyin

        return lazy_pinyin(text, style=Style.TONE3, neutral_tone_with_five=True)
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

# Unit decisions that put the track reading into the canonical text.
_TAKEN = {"same_reading_orthography", "independent_acoustic_agreement"}


def _blocked_unit_reason(A: str, i1: int, i2: int, b: str, *, names: list[str],
                         nearby: list[str], language: str) -> str | None:
    """Return a non-advisory blocking reason for one patched unit, or None."""
    a = A[i1:i2]
    held = [(m.start(), m.end()) for w in names if w for m in re.finditer(re.escape(w), A)]
    if any(s0 < i2 and i1 < e0 if i2 > i1 else s0 < i1 < e0 for s0, e0 in held):
        return "adopted_name_kept"
    if a and _same_reading(a, b, language):
        return None
    if not b:
        return "track_omission_not_taken"
    if len(b) - len(a) >= 2 and any(
            _lcs(list(_formatless(b, language)), list(x)) >= NEIGHBOUR_SHARE * len(_formatless(b, language))
            for x in nearby):
        return "neighbour_text_not_taken"
    return None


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
            blocked = _blocked_unit_reason(A, i1, i2, b, names=names, nearby=nearby, language=language)
            if blocked is not None:
                unit["decision"] = blocked
            elif a and _same_reading(a, b, language):
                unit["decision"] = "same_reading_orthography"
            elif not heard:
                unit["decision"] = "no_independent_acoustic_observation"
            else:
                gain, size = _unit_gain(A, i1, i2, b, heard, language)
                unit.update(heard_gain=gain, unit_tokens=size)
                unit["decision"] = ("independent_acoustic_agreement"
                                    if gain >= max(1, UNIT_SUPPORT * size)
                                    else "independent_observation_does_not_favor_track")
            units.append(unit)
            return unit["decision"] in _TAKEN

        text = patched(row["source_text"], n["track_text"], language, accept)
        evidence["units"] = units
        taken = sorted({u["decision"] for u in units} & _TAKEN)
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


def unresolved_alternatives(native_rows, rows, block, language):
    """What the track writes where admission left a difference open, per event.

    For the reader of the source export only: the canonical text stays as it
    is. Text the track takes from a neighbouring line is not an alternative.
    ``rows`` are the canonical rows; an event no longer among them is left out.
    """
    native = {r["id"]: r for r in native_rows}
    by_id = {r["id"]: r for r in rows}
    listed = []
    nominated = {n["event_id"]: n for n in block.get("nominations") or []}
    for d in block.get("dispositions") or []:
        n = nominated[d["event_id"]]
        if "units" in d:
            shown = [by_id[d["event_id"]]] if d["event_id"] in by_id else []
            decisions = iter(d["units"])  # one per material unit, in patching order
            text = patched(native[d["event_id"]]["source_text"], n["track_text"], language,
                           lambda *_: next(decisions)["decision"] != "neighbour_text_not_taken")
        else:  # recovery replaced the event, so the track's text cannot be placed within it
            shown = [r for r in rows if d["event_id"] in
                     ((r.get("source_lineage") or {}).get("native_occurrence_ids") or [])]
            text = n["track_text"]
        current = " ".join(r["source_text"] for r in shown)
        if not shown or _comparable(text, language) == _comparable(current, language):
            continue
        open_units = [u["decision"] for u in d.get("units", []) if u["decision"] not in _TAKEN]
        listed.append({"event_ids": [r["id"] for r in shown], "canonical_text": current,
                       "track_alternative": " ".join(text.split()), "cue_ids": list(n["cue_ids"]),
                       "reason": d.get("reason") or open_units[0]})
    listed_ids = {uid for item in listed for uid in item["event_ids"]}
    for drift in block.get("silence_timing_drifts") or []:
        uid = drift.get("event_id")
        row = by_id.get(uid)
        cue_text = " ".join(str(drift.get("cue_text") or "").split())
        if not uid or uid in listed_ids or row is None or not cue_text or not drift.get("cue_id"):
            continue
        lineage = row.get("source_lineage") or {}
        if (lineage.get("kind") != "corroborated_retiming"
                or (lineage.get("evidence") or {}).get("silence_drift_cue_id") != drift.get("cue_id")):
            continue
        if _comparable(cue_text, language) == _comparable(row["source_text"], language):
            continue
        listed.append({
            "event_ids": [uid],
            "canonical_text": row["source_text"],
            "track_alternative": " ".join(cue_text.split()),
            "cue_ids": [drift["cue_id"]],
            "reason": "silence_timing_drift_lexical_difference",
        })
        listed_ids.add(uid)
    return listed


_ADVISORY_DECISIONS = {"no_independent_acoustic_observation", "independent_observation_does_not_favor_track"}
_TEXT_PRESERVING_LINEAGE_KINDS = {"corroborated_retiming", "provisional_speaker_reassignment"}
ADVISORY_AUTHORITY = "editorial_source_track_not_speech"


def bound_advisory(literal, event_id, source_text):
    """Whether the advisory belongs to exactly this version of the occurrence."""
    return (isinstance(literal, dict) and literal.get("event_id") == event_id
            and literal.get("authority") == ADVISORY_AUTHORITY
            and literal.get("canonical_source_sha256") == digest(source_text)
            and bool(literal.get("cue_ids")) and bool(literal.get("alignment_sha256"))
            and isinstance(literal.get("track_text"), str) and bool(literal["track_text"].strip()))


def contradicts_term(row, term):
    literal = row.get("source_track_literal")
    source = row.get("source_text") or ""
    return (term in source and bound_advisory(literal, row.get("id", row.get("utterance_id")), source)
            and term not in literal["track_text"])


def review_advisories(contract):
    """Project unresolved, occurrence-owned lexical units beside canonical source."""
    block = (contract.get("source_quality") or {}).get("source_track") or {}
    alignment_sha = block.get("alignment_sha256")
    if not alignment_sha:
        return {}
    nominations = {n["event_id"]: n for n in block.get("nominations", [])}
    utterances = contract.get("utterances", [])
    rows = {row["id"]: row for row in utterances}
    order = {row["id"]: idx for idx, row in enumerate(utterances)}
    language = contract.get("source_language") or "zh"
    names = [_comparable(w, language) for w in block.get("adopted_names") or []]
    result = {}
    for disposition in block.get("dispositions", []):
        uid = disposition["event_id"]
        units = disposition.get("units", [])
        conflicts = [u for u in units if u["decision"] in _ADVISORY_DECISIONS]
        row, nomination = rows.get(uid), nominations.get(uid)
        if row is None or nomination is None or not nomination.get("cue_ids"):
            continue
        lineage = row.get("source_lineage")
        # Preserve advisories for non-text recovery decisions (retiming / speaker
        # reassignment) whose source_text remained unchanged from native, while
        # enforcing the same unit-level guards as admit() (adopted_name_kept,
        # track_omission_not_taken, neighbour_text_not_taken).
        if (not conflicts and disposition.get("reason") == "event_reinterpreted_by_recovery"
                and lineage and lineage.get("kind") in _TEXT_PRESERVING_LINEAGE_KINDS
                and lineage.get("native_occurrence_ids") == [uid]
                and _comparable(row["source_text"], language) == nomination["native_text"]):
            pos = order[uid]
            nearby = [_formatless(_comparable(utterances[k].get("source_text") or "", language), language)
                      for k in range(max(0, pos - NEIGHBOURS), min(len(utterances), pos + NEIGHBOURS + 1))
                      if k != pos]
            kept_conflicts = []

            def _allow_reinterpreted(A, i1, i2, b):
                if _blocked_unit_reason(A, i1, i2, b, names=names, nearby=nearby, language=language) is not None:
                    return False
                kept_conflicts.append({"decision": "event_reinterpreted_by_recovery",
                                       "native": A[i1:i2], "track": b})
                return True

            alternative = patched(row["source_text"], nomination["track_text"], language, _allow_reinterpreted)
            if kept_conflicts and _comparable(alternative, language) != _comparable(row["source_text"], language):
                result[uid] = {
                    "event_id": uid, "canonical_source_sha256": digest(row["source_text"]),
                    "track_text": alternative, "cue_ids": list(nomination["cue_ids"]),
                    "alignment_sha256": alignment_sha,
                    "origin": (block.get("track") or {}).get("origin") or "embedded_source_track",
                    "status": "unresolved_source_track_difference", "authority": ADVISORY_AUTHORITY,
                    "conflicts": kept_conflicts,
                }
            continue
        if not conflicts:
            continue
        native = row["source_text"]
        if lineage:
            evidence = lineage.get("evidence") or {}
            ordinary_sha = block.get("ordinary_alignment_sha256")
            late_cues = set(block.get("late_promoted_cue_ids") or ())
            ev_sha = evidence.get("alignment_sha256")
            ev_cues = set(evidence.get("cue_ids") or ())
            digest_ok = ev_sha == alignment_sha or (
                ordinary_sha is not None and ev_sha == ordinary_sha and not (ev_cues & late_cues)
            )
            if lineage.get("kind") in _TEXT_PRESERVING_LINEAGE_KINDS and lineage.get("native_occurrence_ids") == [uid]:
                native = row["source_text"]
            elif (lineage.get("kind") != READING_KIND or lineage.get("native_occurrence_ids") != [uid]
                    or not digest_ok):
                continue
            else:
                native = evidence.get("native_text", "")
        if _comparable(native, language) != nomination["native_text"]:
            continue
        decisions = iter(units)
        alternative = patched(native, nomination["track_text"], language,
                              lambda *_: next(decisions)["decision"] in _TAKEN | _ADVISORY_DECISIONS)
        if _comparable(alternative, language) == _comparable(row["source_text"], language):
            continue
        result[uid] = {
            "event_id": uid, "canonical_source_sha256": digest(row["source_text"]),
            "track_text": alternative, "cue_ids": list(nomination["cue_ids"]),
            "alignment_sha256": alignment_sha,
            "origin": (block.get("track") or {}).get("origin") or "embedded_source_track",
            "status": "unresolved_source_track_difference", "authority": ADVISORY_AUTHORITY,
            "conflicts": conflicts,
        }
    # X3 (#177): Surface lexical differences on corroborated silence-drift retimings.
    for drift in block.get("silence_timing_drifts") or []:
        uid = drift.get("event_id")
        row = rows.get(uid)
        cue_text = " ".join(str(drift.get("cue_text") or "").split())
        if not uid or uid in result or row is None or not cue_text or not drift.get("cue_id"):
            continue
        lineage = row.get("source_lineage") or {}
        if (lineage.get("kind") != "corroborated_retiming"
                or (lineage.get("evidence") or {}).get("silence_drift_cue_id") != drift.get("cue_id")):
            continue
        if _comparable(cue_text, language) == _comparable(row["source_text"], language):
            continue
        result[uid] = {
            "event_id": uid, "canonical_source_sha256": digest(row["source_text"]),
            "track_text": cue_text, "cue_ids": [drift["cue_id"]],
            "alignment_sha256": alignment_sha,
            "origin": (block.get("track") or {}).get("origin") or "embedded_source_track",
            "status": "unresolved_source_track_difference", "authority": ADVISORY_AUTHORITY,
            "conflicts": [{"decision": "silence_timing_drift_lexical_difference",
                           "native": row["source_text"], "track": cue_text}],
        }
    return result

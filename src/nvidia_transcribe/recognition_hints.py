"""Recognition hotwords for recurring homophone substitutions (Mandarin, Japanese).

The recording recognizer can write a name or coined term with ordinary
characters that sound the same, and every later stage then translates a
plausible phrase. The recognizer documents a hotword hint; this module decides
when to send one, using the highest available evidence tier:

``source_track``
    The recording's own embedded source-language text subtitle track. A
    hotword is a track-side span that the first recognition pass repeatedly
    wrote with different, same-sounding characters.
``series_names``
    Hotwords adopted by the recognizer in other episodes of the series,
    offered only when their sound recurs in the first pass with different
    characters.
``reasoning_proposal``
    When neither applies, recurring name-like first-pass spans (whole-line
    address, or before an address/kinship suffix) go to one bounded request
    to the owned reasoning resource, which may propose same-sounding
    characters for a name or coined term. A proposal is a hypothesis: it is
    admitted only with an identical reading, and only the recognizer's own
    hinted reading can put it in the transcript.

A hint can only replace a same-sounding first-pass spelling of a hotword, so
the first-pass text shows where it could matter. Only those events are
recognized again, as padded clips in one batch with the hotwords. The
recognizer still decides every event from audio; a hint is context, never an
observation. The first pass is retained, and failed hinted recognition falls
back to it with an explicit receipt.

An adopted name whose characters admit more than one reading also gets a
romanization built from the reading the first pass heard. It reaches
translation and review as a tagged example, so a correct name is not
romanized with the wrong reading.
"""
from __future__ import annotations

import difflib
import functools
import json
import math
import os
import re
import subprocess
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable

from nvidia_transcribe import reasoning_uses, series_glossary, source_track
from nvidia_transcribe.ninfer_messages_client import RequestNotSent
from nvidia_transcribe.recording_context import digest

SCHEMA = "nemovox-recognition-hints/v1"
STORE_SCHEMA = "nemovox-series-recognition-names/v1"
PLAN_NAME = "recognition-hints.json"
LANGUAGES = ("zh", "ja")
MAX_HOTWORDS = 20
MIN_SUBSTITUTIONS = 2          # distinct first-pass events with the same substitution
MIN_TRACK_AGREEMENT = 0.6      # admitted track must transcribe the same speech
MIN_ALIGNED_EVENTS = 10
BOUND_SHARE = 2 / 3            # replaced characters must mostly occur inside the hotword
MAX_WINDOW = {"zh": 6, "ja": 8}
ALIGN_PAD_S = 0.3
TEXT_CODECS = ("ass", "ssa", "subrip", "srt", "mov_text", "webvtt", "text")
TRACK_LANGUAGE_TAGS = {"zh": ("chi", "zho", "cmn", "zh", "chs", "cht", "yue"), "ja": ("jpn", "ja")}
_SIMPLIFIED = re.compile(r"simplified|简|chs|zh-hans|zh_hans|\bsc\b", re.I)
_TRADITIONAL = re.compile(r"traditional|繁|cht|zh-hant|zh_hant|\btc\b", re.I)
# Captions with sound/speaker annotations, or partial tracks, transcribe speech less directly.
_SECONDARY = re.compile(r"sdh|\bcc\b|hearing|forced|signs?\b|songs?\b|karaoke|字幕组|特效", re.I)
_TAG = re.compile(r"\{[^}]*\}|<[^>]+>")
# Caption annotations (speaker names, sound cues) are not speech.
_ANNOTATION = re.compile(r"[（(\[【〔][^）)\]】〕]{0,16}[）)\]】〕]")
_SRT_TIME = re.compile(r"(\d+):(\d\d):(\d\d)[,.](\d{3})\s*-->\s*(\d+):(\d\d):(\d\d)[,.](\d{3})")
_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_HIRAGANA = re.compile(r"[\u3041-\u3096]")


def supported(language: str | None) -> bool:
    return language in LANGUAGES


def _normal(text: str) -> str:
    """Comparable characters only: letters, digits and CJK; no punctuation or spacing."""
    text = unicodedata.normalize("NFKC", text or "")
    return "".join(ch for ch in text if ch.isalnum())


@functools.lru_cache(maxsize=8192)
def _pinyin(ch: str) -> frozenset[str]:
    from pypinyin import Style, pinyin
    return frozenset(pinyin(ch, style=Style.NORMAL, heteronym=True, errors=lambda x: [[x]])[0])


def han_readings(word: str, limit: int = 64) -> frozenset[str] | None:
    """Toneless pinyin spellings of a wholly Han word (heteronyms combined); None otherwise."""
    if not word or not all(_HAN.match(ch) for ch in word):
        return None
    readings = [""]
    for ch in word:
        readings = [r + p for r in readings for p in sorted(_pinyin(ch))]
        if len(readings) > limit:
            return None
    return frozenset(r for r in readings if r.isascii() and r.isalpha())


@functools.lru_cache(maxsize=1)
def _t2s():
    from opencc import OpenCC
    return OpenCC("t2s")


def _simplified(text: str) -> str:
    """Script normalization: a Traditional/Simplified pair is not a misrecognition."""
    return _t2s().convert(text)


@functools.lru_cache(maxsize=1)
def _kakasi():
    import pykakasi
    return pykakasi.kakasi()


@functools.lru_cache(maxsize=8192)
def _hira(text: str) -> str:
    return "".join(item["hira"] for item in _kakasi().convert(text))


def _distinctive(text: str, language: str) -> bool:
    """A hotword must carry characters the recognizer can choose differently.

    Japanese kana spelling is a free script choice, not a homophone error, so a
    Japanese hotword needs kanji, and its window holds no hiragana particles.
    """
    if language == "ja":
        return bool(_HAN.search(text)) and not _HIRAGANA.search(text)
    return bool(_HAN.search(text))


def _comparable(text: str, language: str) -> str:
    """Track agreement is measured on readings where spelling is a free choice."""
    return _hira(text) if language == "ja" else text


def same_sound(written: str, other: str, language: str) -> bool:
    """Different characters with the same toneless reading (zh) or kana reading (ja)."""
    if not written or not other or written == other:
        return False
    if language == "zh":
        return (len(written) == len(other) and _simplified(written) != _simplified(other)
                and all(a == b or (_pinyin(a) & _pinyin(b)) for a, b in zip(written, other)))
    if language == "ja":
        return _hira(written) == _hira(other) != ""
    return False


# --- source-language text track -------------------------------------------------

def source_tracks(media_path: str | Path, language: str) -> list[dict[str, Any]]:
    """Embedded text subtitle streams tagged with the source language, best first."""
    try:
        raw = subprocess.check_output(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams",
                                       "-select_streams", "s", str(media_path)], text=True,
                                      stderr=subprocess.PIPE, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return []
    found = []
    for position, stream in enumerate(json.loads(raw).get("streams") or []):
        tags = {str(k).lower(): str(v) for k, v in (stream.get("tags") or {}).items()}
        tag = tags.get("language", "").lower()
        if stream.get("codec_name") not in TEXT_CODECS or tag not in TRACK_LANGUAGE_TAGS.get(language, ()):
            continue
        title = tags.get("title", "")
        # The recognizer writes simplified Mandarin; prefer a matching script.
        rank = (0 if _SIMPLIFIED.search(title) else 2 if _TRADITIONAL.search(title) else 1) if language == "zh" else 0
        rank += 10 if _SECONDARY.search(title) else 0
        found.append({"stream_index": stream.get("index"), "subtitle_position": position,
                      "codec": stream.get("codec_name"), "language_tag": tag, "title": title, "_rank": rank})
    found.sort(key=lambda s: (s["_rank"], s["subtitle_position"]))
    return [{k: v for k, v in s.items() if k != "_rank"} for s in found]


_ALIGNMENT = re.compile(r"\\an([1-9])")
_POSITION = re.compile(r"\\pos\(\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\)")


def _ass_positions(media_path, track) -> dict[tuple[int, str], dict[str, float]]:
    r"""Explicit ``\pos`` of an ASS track by cue time and text, as shares of its frame.

    ffmpeg's SRT conversion keeps ``\an`` but drops ``\pos``. Position is only a
    placement preference, so an unreadable stream leaves it out.
    """
    if track.get("codec") not in ("ass", "ssa"):
        return {}
    try:
        text = subprocess.check_output(["ffmpeg", "-v", "error", "-nostdin", "-i", str(media_path),
                                        "-map", f"0:{int(track['stream_index'])}", "-c:s", "copy", "-f", "ass", "-"],
                                       stderr=subprocess.PIPE, timeout=600).decode("utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError):
        return {}
    frame = {axis: int(m.group(1)) if (m := re.search(rf"^PlayRes{axis}:\s*(\d+)", text, re.M)) else 0
             for axis in "XY"}
    found = {}
    for line in text.splitlines():
        fields = line.split(",", 9)
        if not line.startswith("Dialogue:") or len(fields) != 10 or not (frame["X"] and frame["Y"]):
            continue
        place = _POSITION.search(fields[9])
        clock = re.fullmatch(r"(\d+):(\d\d):(\d\d)\.(\d\d)", fields[1].strip())
        if place and clock:
            h, m, s, cs = map(int, clock.groups())
            shown = "".join(_TAG.sub("", fields[9]).replace("\\N", "").split())
            found[((h * 3600 + m * 60 + s) * 100 + cs, shown)] = {
                axis.lower(): round(min(max(float(value) / frame[axis], 0.0), 1.0), 4)
                for axis, value in zip("XY", place.groups())}
    return found


def read_track(media_path: str | Path, track: dict[str, Any]) -> list[dict[str, Any]]:
    """Timed cue text of one embedded track (presentation markup removed)."""
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-nostdin", "-i", str(media_path),
                                   "-map", f"0:{int(track['stream_index'])}", "-f", "srt", "-"],
                                  stderr=subprocess.PIPE, timeout=600)
    positions = _ass_positions(media_path, track)
    cues = []
    # A cue may hold empty lines: the next one starts at its number and time line.
    for block in re.split(r"\n\s*\n(?=\d+\s*\n\d+:\d\d:\d\d)", raw.decode("utf-8", errors="replace").replace("\r\n", "\n")):
        lines = block.strip().splitlines()
        for i, line in enumerate(lines):
            m = _SRT_TIME.search(line)
            if m:
                g = [int(x) for x in m.groups()]
                start = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
                end = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
                body = "\n".join(x for x in lines[i + 1:] if x.strip())
                marked = _TAG.sub("", body).replace("\\N", "\n").strip()
                # A wholly bracketed cue is a card (notice, credit, quotation), not
                # dialogue; a card can also share its cue with a spoken line.
                card = source_track.is_card(marked)
                card_lines, spoken = source_track.split_card(marked)
                spoken = " ".join(spoken.split("\n"))
                text = " ".join(marked.split("\n")) if card else _ANNOTATION.sub("", spoken).strip()
                alignment = _ALIGNMENT.search(body)
                place = positions.get((round(start * 100), "".join(marked.split())))
                position = ({"alignment": int(alignment.group(1)) if alignment else 2, **(place or {})}
                            if alignment or place else None)
                if text and end > start:
                    cues.append({"id": f"cue-{len(cues):05d}", "start": start, "end": end,
                                 "text": text, "card": card,
                                 **({"card_lines": card_lines} if card_lines else {}),
                                 **({"position": position} if card_lines and position else {}),
                                 **({"annotated": True} if not card and text != spoken.strip() else {})})
                break
    return cues


def _in_recording_script(cues, language):
    """Cues as MOSS writes: Simplified for zh; a Traditional spelling is not a correction."""
    if language != "zh":
        return cues
    return [{**c, "text": _simplified(c["text"]),
             **({"card_lines": [_simplified(x) for x in c["card_lines"]]} if "card_lines" in c else {})}
            for c in cues]


def _aligned_pairs(utterances, cues):
    """First-pass event text and overlapping track text, both normalized."""
    cues = sorted(cues, key=lambda c: c["start"])
    pairs = []
    for row in utterances:
        s, e = row.get("source_start"), row.get("source_end")
        text = _normal(row.get("source_text") or row.get("text") or "")
        if s is None or e is None or not text:
            continue
        joined = "".join(_normal(c["text"]) for c in cues
                         if c["start"] < e + ALIGN_PAD_S and c["end"] > s - ALIGN_PAD_S)
        if joined:
            pairs.append((row.get("id"), text, joined))
    return pairs


def _agreement(utterances, cues, language: str) -> float:
    """Recording-level agreement, independent of how either side segments speech."""
    asr = "".join(_normal(r.get("source_text") or "") for r in sorted(
        (r for r in utterances if r.get("source_start") is not None), key=lambda r: r["source_start"]))
    track = "".join(_normal(c["text"]) for c in sorted(cues, key=lambda c: c["start"]))
    a, t = _comparable(asr, language), _comparable(track, language)
    if not a or not t:
        return 0.0
    matched = sum(b.size for b in difflib.SequenceMatcher(None, a, t, autojunk=False).get_matching_blocks())
    return matched / ((len(a) + len(t)) / 2)


def _windows(track_text: str, j1: int, j2: int, language: str):
    limit = MAX_WINDOW[language]
    for length in range(max(2, j2 - j1), limit + 1):
        for start in range(max(0, j2 - length), min(j1, len(track_text) - length) + 1):
            yield track_text[start:start + length]


def track_hotwords(utterances, cues, language: str) -> dict[str, Any]:
    """Recurring same-sound substitutions between the first pass and the track."""
    # Keep the hint miner's ordinary pair construction. A clock disagreement
    # disqualifies both sides of a proximity-only pair before it can seed a hint.
    alignment = source_track.align(utterances, cues, language)
    withheld = {r["event_id"] for r in alignment["events"]
                if r["class"] == source_track.UNCERTAIN_CORRESPONDENCE}
    uncertain = {r["event_id"] for r in alignment["events"] if r.get("association") == "uncertain"}
    safe_cues = cues
    if withheld:
        withheld_cues = set(alignment["clock_withheld_cue_ids"])
        safe_cues = [c for i, c in enumerate(cues) if c.get("id", f"cue-{i:05d}") not in withheld_cues]
    pairs = [(uid, asr, track) for uid, asr, track in _aligned_pairs(utterances, safe_cues) if uid not in withheld]
    substitutions: dict[str, dict[str, Any]] = {}
    cue_texts = [_normal(c["text"]) for c in cues]
    corpus = "\n".join(cue_texts)

    @functools.lru_cache(maxsize=None)
    def lines_with(text: str) -> int:
        return sum(text in line for line in cue_texts)

    for uid, asr, track in pairs:
        if uid in uncertain:
            continue
        sm = difflib.SequenceMatcher(None, asr, track, autojunk=False)
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            written, heard = asr[i1:i2], track[j1:j2]
            if (op != "replace" or not _distinctive(heard, language)
                    or not source_track._same_reading(written, heard, language)):
                continue
            windows = [w for w in _windows(track, j1, j2, language) if _distinctive(w, language)]
            counts = {w: lines_with(w) for w in windows}
            if not counts:
                continue
            base = max(counts[w] for w in counts if len(w) == min(map(len, counts)))
            keep = [w for w in counts if counts[w] >= max(MIN_SUBSTITUTIONS, math.ceil(base / 2))]
            if not keep:
                continue
            word = max(keep, key=lambda w: (len(w), counts[w]))
            # A replaced character that mostly occurs outside this word is an
            # ordinary homophone (pronouns, particles), not a name or term.
            if corpus.count(heard) * BOUND_SHARE > corpus.count(word) * word.count(heard):
                continue
            slot = substitutions.setdefault(word, {"text": word, "events": set(), "written": Counter()})
            slot["events"].add(uid)
            slot["written"][written] += 1
    agreement = _agreement(utterances, cues, language)
    admitted = len(pairs) >= MIN_ALIGNED_EVENTS and agreement >= MIN_TRACK_AGREEMENT
    words = sorted((s for s in substitutions.values() if len(s["events"]) >= MIN_SUBSTITUTIONS),
                   key=lambda s: (-len(s["events"]), -len(s["text"]), s["text"]))
    chosen: list[dict[str, Any]] = []
    for s in words:
        if any(s["text"] in c["text"] for c in chosen):
            continue
        chosen.append({"text": s["text"], "tier": "source_track", "substituted_events": len(s["events"]),
                       "written_forms": dict(s["written"].most_common(3))})
    return {"aligned_events": len(pairs), "agreement": round(agreement, 4), "admitted": admitted,
            "hotwords": chosen[:MAX_HOTWORDS] if admitted else []}


# --- series ledger of adopted recognition names ----------------------------------

def _store(identity: dict[str, Any], root: Path | None = None) -> Path:
    return (root or series_glossary.store_root()) / f"{identity['key']}.{identity['source_language']}.recognition.json"


def _load(path: Path, identity: dict[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return {"schema": STORE_SCHEMA, "key": identity["key"],
                "source_language": identity["source_language"], "episodes": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data.get("schema") != STORE_SCHEMA or data.get("key") != identity["key"]
            or data.get("source_language") != identity["source_language"]):
        raise ValueError("Incompatible series recognition-name store")
    return data


def _occurrences(utterances, word: str, language: str) -> tuple[int, Counter]:
    """First-pass events writing ``word``'s sound with different characters."""
    events, forms = 0, Counter()
    for row in utterances:
        text = _normal(row.get("source_text") or row.get("text") or "")
        hit = None
        if language == "zh":
            n = len(word)
            hit = next((text[i:i + n] for i in range(len(text) - n + 1)
                        if same_sound(text[i:i + n], word, language)), None)
        else:
            target = _hira(word)
            for i in range(len(text)):
                for n in range(1, len(word) + 4):
                    piece = text[i:i + n]
                    if len(piece) == n and _hira(piece) == target and piece != word:
                        hit = piece
                        break
                if hit:
                    break
        if hit:
            events += 1
            forms[hit] += 1
    return events, forms


def series_hotwords(utterances, identity, episode_id: str, language: str,
                    root: Path | None = None) -> list[dict[str, Any]]:
    path = _store(identity, root)
    if not path.exists():
        return []
    with series_glossary._locked(path):
        data = _load(path, identity)
    support: dict[str, dict[str, Any]] = {}
    for eid, item in data["episodes"].items():
        if eid == episode_id:
            continue  # an episode never receives its own contribution
        for name in item["names"]:
            slot = support.setdefault(name["text"], {"episodes": 0, "observed": False})
            slot["episodes"] += 1
            slot["observed"] |= name["tier"] == "source_track"
    found = []
    for word, slot in support.items():
        events, forms = _occurrences(utterances, word, language)
        if events >= MIN_SUBSTITUTIONS:
            found.append({"text": word, "tier": "series_names", "substituted_events": events,
                          "written_forms": dict(forms.most_common(3)), "episodes": slot["episodes"],
                          "observed_in_source_track": slot["observed"]})
    found.sort(key=lambda h: (not h["observed_in_source_track"], -h["episodes"], -h["substituted_events"], h["text"]))
    return found[:MAX_HOTWORDS]


def harvest(identity, episode: dict[str, str], hinted_utterances, hotwords, root: Path | None = None):
    """Record the hotwords this episode's recognizer actually adopted."""
    adopted = []
    for h in hotwords:
        count = sum(h["text"] in _normal(r.get("source_text") or r.get("text") or "") for r in hinted_utterances)
        if count:
            adopted.append({"text": h["text"], "tier": h["tier"], "events": count})
    path = _store(identity, root)
    with series_glossary._locked(path):
        data = _load(path, identity)
        previous = data["episodes"].get(episode["id"])
        data["episodes"][episode["id"]] = {"name": episode["name"], "names": adopted,
                                           "order": previous["order"] if previous else len(data["episodes"])}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)
    return {"episode": episode["id"], "adopted": len(adopted), "store": str(path)}


# --- reasoning proposals --------------------------------------------------------

SUFFIXES = {
    "zh": ("哥哥", "大哥", "姐姐", "师兄", "师姐", "师弟", "师妹", "师父", "师傅", "前辈", "少侠",
           "公子", "姑娘", "大人", "殿下", "将军", "先生", "小姐", "兄", "哥", "姐", "叔", "伯", "爷", "君"),
    "ja": ("さん", "くん", "ちゃん", "様", "さま", "殿", "先輩", "先生", "君", "氏"),
}
SPAN = {"zh": (2, 4), "ja": (2, 6)}
MIN_CANDIDATE_EVENTS = 3
MAX_CANDIDATES = 12
CONTEXT_CHARS = 12000
PROPOSAL_NAME = "recognition-hints.proposal.json"
USE = "recognition_names"
PROPOSE = (
    "You check a speech-recognition transcript for personal names, place names or coined terms "
    "that the recognizer wrote with ordinary characters which only sound the same. Each candidate "
    "recurs in a name-like position: a whole line of direct address, or before an address or kinship "
    "word. Using the whole transcript, decide for each candidate whether it is most plausibly such a "
    "name or term written with the wrong characters. If so, give the characters you believe are "
    "intended; they must have exactly the same pronunciation as the candidate (tones may differ). "
    "Otherwise answer keep. Ordinary words, catchphrases and correctly written names are keep. "
    "Prefer keep when unsure. Give one entry per candidate id."
)


def _reading(text: str, language: str) -> str:
    if language == "zh":
        from pypinyin import lazy_pinyin
        return " ".join(lazy_pinyin(text))
    return _hira(text)


def name_candidates(utterances, language: str) -> list[dict[str, Any]]:
    """Recurring spans in name-like positions of the first pass."""
    lo, hi = SPAN[language]
    events: dict[str, set] = defaultdict(set)
    examples: dict[str, list[str]] = defaultdict(list)
    for row in utterances:
        raw = row.get("source_text") or row.get("text") or ""
        text = _normal(raw)
        found = set()
        if lo <= len(text) <= hi:
            found.add(text)
        for suffix in SUFFIXES[language]:
            start = text.find(suffix)
            while start != -1:
                if start >= lo:
                    found.update(text[start - n:start] for n in range(lo, min(hi, start) + 1))
                start = text.find(suffix, start + 1)
        for span in found:
            if _distinctive(span, language) and not any(span.endswith(x) for x in SUFFIXES[language]):
                events[span].add(row.get("id"))
                if len(examples[span]) < 3 and raw not in examples[span]:
                    examples[span].append(raw)
    kept = {s: len(e) for s, e in events.items() if len(e) >= MIN_CANDIDATE_EVENTS}
    # A shorter span mostly occurring inside a kept longer one is the same name.
    for span in sorted(kept, key=len):
        if any(span in other and kept[other] * 4 >= kept[span] * 3 for other in kept if other != span):
            kept.pop(span)
    ranked = sorted(kept, key=lambda s: (-kept[s], -len(s), s))[:MAX_CANDIDATES]
    return [{"id": f"c{i}", "text": s, "reading": _reading(s, language), "events": kept[s],
             "examples": examples[s]} for i, s in enumerate(ranked)]


# --- heard-reading romanization ------------------------------------------------

_GROUPS = {2: (1, 1), 3: (1, 2), 4: (2, 2)}


def _heard_forms(utterances, word: str, language: str) -> Counter:
    """First-pass spellings with the same reading as an adopted word."""
    forms: Counter = Counter()
    n = len(word)
    for row in utterances:
        text = _normal(row.get("source_text") or "")
        if language == "zh":
            forms.update(text[i:i + n] for i in range(len(text) - n + 1)
                         if same_sound(text[i:i + n], word, language))
    return forms


def _romanize_zh(word: str, utterances) -> str | None:
    from pypinyin import lazy_pinyin
    if not all(_HAN.match(ch) for ch in word):
        return None  # a romanization is built only for a wholly Han name
    if all(len(_pinyin(ch)) == 1 for ch in word):
        return None  # one reading per character: nothing for a translator to misread
    syllables = lazy_pinyin(word)
    if len(syllables) != len(word):
        return None
    forms = _heard_forms(utterances, word, "zh")
    if forms:
        heard = forms.most_common(1)[0][0]
        heard_default = lazy_pinyin(heard)
        if len(heard_default) != len(heard):
            heard_default = [lazy_pinyin(ch)[0] for ch in heard]
        for i, (ch, other) in enumerate(zip(word, heard)):
            if ch == other:
                continue
            common = _pinyin(ch) & _pinyin(other)
            if len(common) == 1:
                syllables[i] = next(iter(common))
            elif heard_default[i] in common:
                syllables[i] = heard_default[i]
    if not all(x.isascii() and x.isalpha() for x in syllables):
        return None
    sizes = _GROUPS.get(len(syllables), (len(syllables),))
    words, i = [], 0
    for size in sizes:
        group = syllables[i:i + size]
        i += size
        joined = group[0] + "".join(("'" if x[0] in "aoe" else "") + x for x in group[1:])
        words.append(joined.capitalize())
    return " ".join(words)


def _romanize_ja(word: str) -> str | None:
    if not _HAN.search(word):
        return None
    parts = [item["hepburn"] for item in _kakasi().convert(word) if item["hepburn"]]
    if not parts or not all(x.isascii() and x.isalpha() for x in parts):
        return None
    return " ".join(x.capitalize() for x in parts)


def name_readings(first_utterances, hotwords, language: str) -> list[dict[str, str]]:
    """Romanizations, from the reading the first pass heard, for adopted names.

    Only a word the first pass already used in a name-like position (whole-line
    address, or before an address suffix) gets one, so a coined term is never
    pushed toward transliteration; and only where a character admits more than
    one reading, so a translator could pick the wrong one.
    """
    names = name_candidates(first_utterances, language)
    out = []
    for hotword in hotwords:
        word = hotword["text"]
        if not any(c["text"] == word or same_sound(c["text"], word, language) for c in names):
            continue
        target = _romanize_zh(word, first_utterances) if language == "zh" else _romanize_ja(word)
        if target:
            out.append({"source": word, "target": target})
    return out


def proposal_request(candidates, utterances, language: str) -> dict[str, Any]:
    transcript, size = [], 0
    for row in utterances:
        line = (row.get("source_text") or "").strip()
        if not line or size + len(line) > CONTEXT_CHARS:
            continue
        transcript.append(line)
        size += len(line) + 1
    payload = {"language": language, "candidates": [{k: c[k] for k in ("id", "text", "reading", "examples")}
                                                     for c in candidates],
               "transcript": transcript}
    schema = {"type": "object", "additionalProperties": False, "required": ["proposals"], "properties": {
        "proposals": {"type": "array", "maxItems": len(candidates), "items": {
            "type": "object", "additionalProperties": False, "required": ["id", "decision", "characters"],
            "properties": {"id": {"type": "string", "enum": [c["id"] for c in candidates]},
                           "decision": {"type": "string", "enum": ["keep", "replace"]},
                           "characters": {"type": "string", "maxLength": 16}}}}}}
    messages = [{"role": "system", "content": PROPOSE},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
    return {"messages": messages, "schema": schema}


def admit_proposals(response: dict[str, Any], candidates, language: str):
    """Independently valid entries only; a malformed entry rejects itself, not the rest."""
    choices = response.get("choices")
    if not (isinstance(choices, list) and len(choices) == 1 and choices[0].get("finish_reason") == "stop"):
        raise ValueError("Incomplete recognition-name proposal response")
    parsed = json.loads(choices[0]["message"]["content"])
    by_id = {c["id"]: c for c in candidates}
    admitted, rejected, seen = [], [], set()
    for item in parsed.get("proposals") if isinstance(parsed, dict) else []:
        cid = item.get("id") if isinstance(item, dict) else None
        if cid not in by_id or cid in seen:
            rejected.append({"id": cid, "reason": "unknown_or_duplicate_id"})
            continue
        seen.add(cid)
        if item.get("decision") != "replace":
            continue
        word, cand = item.get("characters"), by_id[cid]
        if (not isinstance(word, str) or not _distinctive(word, language)
                or not same_sound(cand["text"], word, language)):
            rejected.append({"id": cid, "reason": "not_same_reading"})
            continue
        if any(a["text"] == word for a in admitted):
            continue  # two misheard spellings of one name: one hotword
        admitted.append({"text": word, "tier": "reasoning_proposal", "candidate": cand["text"],
                         "substituted_events": cand["events"]})
    return admitted, rejected


def propose(utterances, language: str, client, checkpoint: Path) -> tuple[list, dict[str, Any]]:
    """One bounded proposal request; a pending attempt is never replayed."""
    candidates = name_candidates(utterances, language)
    if not candidates:
        return [], {"status": "no_candidates"}
    request = proposal_request(candidates, utterances, language)
    selected = reasoning_uses.controls_for(client, USE)
    client = reasoning_uses.for_use(client, USE)
    controls = {"max_tokens": selected.max_tokens, "temperature": 0.0, **selected.wire(include_retry=False),
                "stop_on_whitespace_loop": True}
    binding = digest({**request, "controls": controls, "runtime": getattr(client, "execution_fingerprint", None)})
    state = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.exists() else {}
    if state and state.get("status") != "received":
        # An unresolved or failed attempt is never replayed; this optional tier
        # abstains for this output directory and the job continues without it.
        return [], {"status": "unresolved_prior_attempt", "prior_status": state.get("status"),
                    "candidates": len(candidates)}
    if state and state.get("binding") != binding:
        state = {}  # a completed request for a different first pass; a new request is not a replay
    if state:
        response = state["response"]
    else:
        bind = getattr(client, "bind_native_attempt_journal", None)
        if callable(bind):
            bind(checkpoint)
        state = {"schema": SCHEMA, "binding": binding, "status": "pending", "request": request}
        _write(checkpoint, state)
        try:
            response = client.complete(messages=request["messages"],
                                       response_format={"type": "json_schema", "schema": request["schema"]},
                                       **controls)
        except RequestNotSent:
            checkpoint.unlink()  # nothing reached the model: no attempt to remember
            raise
        except Exception as exc:
            _write(checkpoint, {**state, "status": "failed", "error": type(exc).__name__})
            raise
        if response.get("transport_error") is not None:
            _write(checkpoint, {**state, "status": "failed", "response": response})
            raise ValueError("Unresolved recognition-name proposal transport outcome; no replay")
        state = {**state, "status": "received", "response": response}
        _write(checkpoint, state)
    try:
        admitted, rejected = admit_proposals(response, candidates, language)
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        return [], {"status": "rejected_response", "error": f"{type(exc).__name__}: {exc}",
                    "candidates": len(candidates)}
    return admitted[:MAX_HOTWORDS], {"status": "selected" if admitted else "none", "candidates": len(candidates),
                                     "rejected": rejected, "request_binding": binding}


# --- planning and the hinted recognition pass ----------------------------------

def plan(first_pass: dict[str, Any], media_path, *, language: str, series_identity, episode,
         root: Path | None = None, proposer: Callable[[list], tuple[list, dict]] | None = None,
         burned_caption_provider: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None) -> dict[str, Any]:
    """Hotwords from the highest available tier, with the evidence used."""
    rows = first_pass.get("utterances") or []
    result: dict[str, Any] = {"schema": SCHEMA, "language": language,
                              "first_pass_sha256": digest(first_pass), "tiers": {}}
    track_info: dict[str, Any] = {"status": "absent"}
    embedded_admitted = False
    for track in source_tracks(media_path, language):
        try:
            cues = _in_recording_script(read_track(media_path, track), language)
        except (OSError, subprocess.SubprocessError) as exc:
            track_info = {**track, "status": "unreadable", "error": type(exc).__name__}
            continue
        found = track_hotwords(rows, [c for c in cues if not c.get("card")], language)
        track_info = {**track, "status": "admitted" if found["admitted"] else "not_admitted",
                      "cues": len(cues), "card_cues": sum(bool(c.get("card")) for c in cues),
                      "aligned_events": found["aligned_events"],
                      "agreement": found["agreement"]}
        if found["admitted"]:
            embedded_admitted = True
            result["tiers"]["source_track"] = track_info
            if found["hotwords"]:
                return {**result, "tier": "source_track", "hotwords": found["hotwords"],
                        "source_track_clock_policy": source_track.CLOCK_POLICY,
                        "source_track_admission_policy": source_track.ADMISSION_POLICY}
            break
    if not embedded_admitted and burned_caption_provider is not None:
        from nvidia_transcribe.burned_caption_reader import ORIGIN as BURNED_ORIGIN, burned_caption_cues
        try:
            burned = burned_caption_provider(first_pass)
        except RequestNotSent:
            raise  # a setting the model does not have, not a failed tier
        except Exception as exc:  # optional tier: detection or reader failure falls back cleanly
            burned = None
            result["tiers"]["burned_captions"] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"[:300]}
        if burned is not None:
            raw_cues = burned_caption_cues(burned)
            cues = _in_recording_script(raw_cues, language)
            # Confirm the recording-wide track and mine hotwords using the
            # ordinary dialogue votes. Supplemental cues can improve alignment
            # once that track has been independently admitted.
            found = track_hotwords(rows, [c for c in cues if "native_owner" not in c], language)
            track_info = {
                "origin": BURNED_ORIGIN,
                "status": "admitted" if found["admitted"] else "not_admitted",
                "reader_path": burned.get("path"),
                "reader_sha256": burned.get("sha256"),
                "reader_status": burned.get("status"),
                "reader_text_policy": burned.get("text_policy"),
                "cues": len(cues),
                "card_cues": 0,
                "aligned_events": found["aligned_events"],
                "agreement": found["agreement"],
            }
            if found["admitted"]:
                result["tiers"]["source_track"] = track_info
                if found["hotwords"]:
                    return {**result, "tier": "source_track", "hotwords": found["hotwords"],
                            "source_track_clock_policy": source_track.CLOCK_POLICY,
                            "source_track_admission_policy": source_track.ADMISSION_POLICY}
    result["tiers"].setdefault("source_track", track_info)
    if series_identity is not None and episode is not None:
        found = series_hotwords(rows, series_identity, episode["id"], language, root)
        result["tiers"]["series_names"] = {"status": "selected" if found else "none"}
        if found:
            return {**result, "tier": "series_names", "hotwords": found}
    if proposer is not None:
        try:
            found, info = proposer(rows)
        except RequestNotSent:
            raise
        except Exception as exc:  # optional tier: acquisition, transport or response failure
            found, info = [], {"status": "failed", "error": f"{type(exc).__name__}: {exc}"[:300]}
        result["tiers"]["reasoning_proposal"] = info
        if found:
            return {**result, "tier": "reasoning_proposal", "hotwords": found}
    else:
        result["tiers"]["reasoning_proposal"] = {"status": "unavailable"}
    return {**result, "tier": None, "hotwords": []}


# --- splicing the hinted pass into the first pass --------------------------------
#
# recognition-hint-splice/v2: the first pass is the recording. A clip's reading
# is taken only where the clip writes a hotword over first-pass characters with
# the same reading (zh: per-character toneless pinyin; ja: kana), inside one
# first-pass event that overlaps the clip's event in time. Everything else a
# clip hears differently (other words, punctuation, segmentation, missing or
# extra events) keeps the first pass. Title marks the recognizer put around a
# hotword are kept only where the track writes them.

SPLICE_POLICY = "recognition-hint-splice/v2"
CLIP_DIR = "asr-hinted"
CLIP_PAD_S = 8.0               # context on each side; 2 s lost names that 8 s and a full pass kept
CLIP_RATE = 16000
_MARKS = (("《", "》"), ("〈", "〉"), ("「", "」"), ("『", "』"), ("“", "”"))


def _owned(rows):
    chars, owner, raw = [], [], []
    for k, row in enumerate(rows):
        for i, ch in enumerate(row["source_text"]):
            for c in _normal(ch):
                chars.append(c)
                owner.append(k)
                raw.append(i)
    return "".join(chars), owner, raw


def _a_span(opcodes, p, q):
    """The first-pass span aligned to hinted span [p, q), when it is unambiguous."""
    a0 = a1 = None
    for op, i1, i2, j1, j2 in opcodes:
        if a0 is None and j1 <= p < j2:
            if op == "equal" or (op == "replace" and i2 - i1 == j2 - j1):
                a0 = i1 + (p - j1)
            elif op == "replace" and p == j1:
                a0 = i1
        if a1 is None and j1 < q <= j2:
            if op == "equal" or (op == "replace" and i2 - i1 == j2 - j1):
                a1 = i1 + (q - j1)
            elif op == "replace" and q == j2:
                a1 = i2
    return (a0, a1) if a0 is not None and a1 is not None and a0 < a1 else None


def _overlap(a, b):
    s1, e1, s2, e2 = a.get("source_start"), a.get("source_end"), b.get("source_start"), b.get("source_end")
    return None not in (s1, e1, s2, e2) and min(e1, e2) > max(s1, s2)


def candidate_events(rows, hotwords, language: str) -> dict[int, list[str]]:
    """Events, by index, holding a same-sounding first-pass spelling of a hotword.

    These are the only events a hinted reading may change, so recognizing any
    other part of the recording again cannot alter the result.
    """
    chars, owner, _ = _owned(rows)
    found: dict[int, list[str]] = {}
    for word in dict.fromkeys(_normal(h["text"] if isinstance(h, dict) else h) for h in hotwords):
        # A kana spelling can be several times longer than the kanji it stands for.
        sizes = (len(word),) if language == "zh" else range(1, 3 * len(word) + 3)
        for size in sizes:
            for i in range(len(chars) - size + 1):
                if owner[i] == owner[i + size - 1] and same_sound(word, chars[i:i + size], language):
                    words = found.setdefault(owner[i], [])
                    if word not in words:
                        words.append(word)
    return found


def clip_windows(rows, hotwords, language: str, duration_s: float) -> list[dict[str, Any]]:
    """Padded, merged sample windows around the timed candidate events."""
    total = int(duration_s * CLIP_RATE)
    merged: list[list] = []
    for k in sorted((k for k in candidate_events(rows, hotwords, language)
                     if None not in (rows[k].get("source_start"), rows[k].get("source_end"))),
                    key=lambda k: rows[k]["source_start"]):
        lo = max(0, int((rows[k]["source_start"] - CLIP_PAD_S) * CLIP_RATE))
        hi = min(total, int((rows[k]["source_end"] + CLIP_PAD_S) * CLIP_RATE))
        if lo >= hi:
            continue
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(hi, merged[-1][1])
            merged[-1][2].append(rows[k]["id"])
        else:
            merged.append([lo, hi, [rows[k]["id"]]])
    return [{"id": f"w{lo:010d}-{hi:010d}", "start_sample": lo, "end_sample": hi, "candidate_event_ids": ids}
            for lo, hi, ids in merged]


def recognize_clips(media_path, windows, *, source: dict[str, Any], hotwords, output_dir: Path, resource,
                    lifecycle, language: str, audio_stream_index: int, resume: bool) -> list[dict[str, Any]]:
    """Recognize the windows with the hotwords, in one batch under one model load."""
    from nvidia_transcribe.media import compute_file_sha256, extract_wav_segment
    from nvidia_transcribe.moss_recording import SUPPLEMENTARY_ATTEMPT_LATCH, process_moss_supplementary_batch
    from nvidia_transcribe.source_recovery_runtime import pcm_slice

    output_dir = Path(output_dir)
    crops = {w["id"]: output_dir / w["id"] / "crop.wav" for w in windows}
    if not (resume and all(p.is_file() for p in crops.values())):
        if compute_file_sha256(Path(media_path)) != source["content_sha256"]:
            raise ValueError("Media changed since the first recognition pass")
        with TemporaryDirectory(prefix="parent-pcm-", dir=_made(output_dir)) as temp:
            parent = Path(temp) / "recording.wav"
            extract_wav_segment(media_path, start_s=0, duration_s=source["duration_s"], out_wav=parent,
                                audio_stream_index=audio_stream_index)
            for w in windows:
                pcm_slice(parent, crops[w["id"]], w["start_sample"], w["end_sample"])
    items = [{"id": w["id"], "crop_path": crops[w["id"]], "output_dir": output_dir / w["id"] / "recognition",
              "expected_duration_s": (w["end_sample"] - w["start_sample"]) / CLIP_RATE,
              "crop_sha256": compute_file_sha256(crops[w["id"]])} for w in windows]

    def outcome(item):
        """What this clip's folder records: a published result or an unresolved attempt."""
        files = (item["output_dir"] / name for name in ("manifest.json", SUPPLEMENTARY_ATTEMPT_LATCH))
        return [p.stat().st_mtime_ns if p.is_file() else None for p in files]

    def recognized(again):
        return process_moss_supplementary_batch(items, resource=resource, lifecycle=lifecycle,
                                                source_language=language, resume=again, hotwords=hotwords)["items"]
    before = {i["id"]: outcome(i) for i in items}
    error = None
    try:
        results = recognized(resume)
    except (RuntimeError, ValueError) as exc:
        # Once the worker was started, every clip is published or unresolved, and
        # reading that back starts nothing. Use it now, as a rerun would.
        if not all(any(now := outcome(i)) and (resume or now != before[i["id"]]) for i in items):
            raise
        error = f"{type(exc).__name__}: {exc}"
        results = recognized(True)
    return [{**w, "contract": results[w["id"]]["contract"], "unresolved": results[w["id"]].get("reason"),
             "error": error,
             "resume": "computed" if outcome(i) != before[w["id"]] else "reused"} for w, i in zip(windows, items)]


def _made(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def splice(first: dict[str, Any], clips, hotwords, language: str, cues=()) -> dict[str, Any]:
    """The first-pass recording with supported hotword readings from the hinted clips."""
    rows = first["utterances"]
    # Longest first, ties in admission order: this list is part of the recording identity.
    words = sorted(dict.fromkeys(filter(None, (_normal(h["text"] if isinstance(h, dict) else h) for h in hotwords))),
                   key=len, reverse=True)
    track = "".join(c["text"] for c in cues if not c.get("card"))
    edits: dict[int, list] = {}
    spliced, ledger_clips = [], []
    for clip in clips:
        lo, hi = clip["start_sample"] / CLIP_RATE, clip["end_sample"] / CLIP_RATE
        contract = clip["contract"]
        ledger_clips.append({**{k: clip[k] for k in ("id", "start_sample", "end_sample", "candidate_event_ids")},
                             "recording_sha256": digest(contract) if contract is not None else None,
                             **({"unresolved": clip["unresolved"]} if clip.get("unresolved") else {})})
        if contract is None:
            continue
        # Clip events are timed from the clip's own start.
        hrows = [{**h, **{k: None if h[k] is None else h[k] + lo for k in ("source_start", "source_end")}}
                 for h in contract["utterances"]]
        inside = [k for k, row in enumerate(rows) if _overlap(row, {"source_start": lo, "source_end": hi})]
        A, a_owner, a_raw = _owned([rows[k] for k in inside])
        B, b_owner, _ = _owned(hrows)
        opcodes = difflib.SequenceMatcher(None, A, B, autojunk=False).get_opcodes()
        taken: set[int] = set()
        for word in words:
            p = B.find(word)
            while p >= 0:
                q = p + len(word)
                span = _a_span(opcodes, p, q)
                if span is not None:
                    a0, a1 = span
                    k, hrow, heard = inside[a_owner[a0]], hrows[b_owner[p]], A[a0:a1]
                    if (a_owner[a1 - 1] == a_owner[a0] and b_owner[q - 1] == b_owner[p]
                            and not taken & set(range(a0, a1))
                            and same_sound(word, heard, language) and _overlap(rows[k], hrow)):
                        marks = next(((o, c) for o, c in _MARKS if o + word + c in track), ("", ""))
                        start, end = a_raw[a0], a_raw[a1 - 1] + 1
                        text = rows[k]["source_text"]
                        # The first pass may already enclose the span in the same marks.
                        present = bool(marks[0]) and text[start - 1:start] == marks[0] and text[end:end + 1] == marks[1]
                        if present:
                            marks = ("", "")
                        edits.setdefault(k, []).append((start, end, marks[0] + word + marks[1]))
                        taken.update(range(a0, a1))
                        spliced.append({"event_id": rows[k]["id"], "clip_id": clip["id"],
                                        "clip_event_id": hrow["id"], "hotword": word, "first_reading": heard,
                                        "title_marks": "first_pass" if present else
                                                       "track" if marks[0] else "not_in_track"})
                p = B.find(word, p + 1)
    out_rows = []
    for k, row in enumerate(rows):
        if k not in edits:
            out_rows.append(row)
            continue
        text = row["source_text"]
        for start, end, new in sorted(edits[k], reverse=True):
            text = text[:start] + new + text[end:]
        out_rows.append({**row, "source_text": text, "recognition_splice": {
            "policy": SPLICE_POLICY, "first_text": row["source_text"],
            "hotwords": [x["hotword"] for x in spliced if x["event_id"] == row["id"]]}})
    ledger = {"policy": SPLICE_POLICY, "first_pass_sha256": digest(first), "hotwords": words,
              "clips": ledger_clips, "spliced": spliced,
              "counts": {"clips": len(ledger_clips),
                         "candidate_events": sum(len(c["candidate_event_ids"]) for c in ledger_clips),
                         "unresolved_clips": sum(c["recording_sha256"] is None for c in ledger_clips),
                         "spliced": len(spliced), "spliced_events": len(edits)}}
    result = {**first, "utterances": out_rows,
              "native_dialogue": {**first["native_dialogue"], "recognition_hotwords": words,
                                  "recognition_splice": ledger}}
    from nvidia_transcribe.source_assessment import assess_native_dialogue
    result["source_quality"] = assess_native_dialogue(result)
    return result


def recognize(media_path, *, output_dir: Path, policy: str, language: str | None,
              run_pass: Callable[..., dict[str, Any]],
              run_clips: Callable[..., list[dict[str, Any]]], resume: bool, root: Path | None = None,
              text_client: Callable[[], Any] | None = None,
              first: dict[str, Any] | None = None, first_dir: Path | None = None,
              burned_caption_provider: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
              ) -> tuple[dict[str, Any], dict[str, Any] | None, list[Path]]:
    """First pass, then hinted clips only where a tier's hotwords could apply.

    Returns the admitted recording contract, the hint receipt (None when the
    mechanism does not apply) and the recording directories it depends on.
    """
    output_dir = Path(output_dir)
    # A retained native recording (Studio's process-media step) is the first pass.
    first_dir = Path(first_dir) if first is not None else output_dir / "asr"
    if first is None:
        first = run_pass(output_dir=first_dir)["contract"]
    if policy == "off" or not supported(language):
        return first, None, [first_dir]
    receipt_path = output_dir / PLAN_NAME
    source = first.get("source") or {}
    identity = series_glossary.identify(source.get("path") or media_path, language)
    episode = series_glossary.episode_of(source)
    receipt = None
    if resume and receipt_path.exists():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt.get("schema") != SCHEMA or receipt.get("first_pass_sha256") != digest(first):
            raise ValueError("Recognition hint receipt does not match this recording; use --fresh")
        track = (receipt.get("tiers") or {}).get("source_track") or {}
        if track.get("origin") == "burned_in_caption":
            from nvidia_transcribe.burned_caption_reader import TEXT_POLICY

            if track.get("reader_text_policy") != TEXT_POLICY:
                raise ValueError("Burned-caption text policy changed; start a new subtitle job")
        if (receipt.get("tier") == "source_track" and receipt["hotwords"]
                and receipt.get("source_track_clock_policy") != source_track.CLOCK_POLICY):
            raise ValueError("Source-track clock policy changed; start a new subtitle job")
        if (receipt.get("tier") == "source_track" and receipt["hotwords"]
                and receipt.get("source_track_admission_policy") != source_track.ADMISSION_POLICY):
            raise ValueError("Source-track lexical policy changed; start a new subtitle job")
    if receipt is None:
        proposer = None
        if text_client is not None:
            def proposer(rows):
                # The reasoning resource is acquired only when tiers a and b yield nothing.
                with text_client() as client:
                    return propose(rows, language, client, output_dir / PROPOSAL_NAME)
        receipt = plan(first, media_path, language=language, series_identity=identity, episode=episode,
                       root=root, proposer=proposer, burned_caption_provider=burned_caption_provider)
        receipt["status"] = "no_hint" if not receipt["hotwords"] else "planned"
        _write(receipt_path, receipt)
    if not receipt["hotwords"]:
        _align_admitted_track(first, media_path, receipt, receipt_path, output_dir, language)
        return first, receipt, [first_dir]
    words = list(dict.fromkeys(h["text"] for h in receipt["hotwords"]))
    clip_dir = output_dir / CLIP_DIR
    duration = first["native_dialogue"]["decoded_duration_s"]
    windows = clip_windows(first["utterances"], receipt["hotwords"], language, duration)
    try:
        clips = run_clips(windows, first=first, output_dir=clip_dir, hotwords=tuple(words)) if windows else []
    except (RuntimeError, ValueError) as exc:
        receipt.update(status="fallback_first_pass", reason=f"hinted clips failed: {type(exc).__name__}: {exc}")
        _align_admitted_track(first, media_path, receipt, receipt_path, output_dir, language)
        return first, receipt, [first_dir]
    cues, cue_error = _admitted_cues(media_path, receipt, language, output_dir=output_dir)
    adopted = splice(first, clips, receipt["hotwords"], language, cues or ())
    ledger = adopted["native_dialogue"]["recognition_splice"]
    receipt.pop("reason", None)
    receipt.update(status="hinted_spliced", spliced_sha256=digest(adopted), splice_counts=ledger["counts"],
                   clip_audio_s=round(sum(w["end_sample"] - w["start_sample"] for w in windows) / CLIP_RATE, 3),
                   name_readings=name_readings(first["utterances"], receipt["hotwords"], language))
    # Not part of the ledger: a rerun reads the same clips back without the error.
    error = next((c["error"] for c in clips if c.get("error")), None)
    if error:
        receipt["clip_error"] = error
    if ledger["counts"]["unresolved_clips"]:
        # Too few names here is no reason to replace what this episode recorded before.
        receipt["series_harvest"] = {"status": "skipped_unresolved_clips"}
    elif identity is not None and episode is not None:
        try:
            receipt["series_harvest"] = harvest(identity, episode, adopted["utterances"], receipt["hotwords"], root)
        except (OSError, ValueError) as exc:
            receipt["series_harvest"] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    _align_admitted_track(adopted, media_path, receipt, receipt_path, output_dir, language,
                          cues=cues, cue_error=cue_error)
    return adopted, receipt, [first_dir, *(clip_dir / c["id"] / "recognition" for c in clips
                                           if c["contract"] is not None)]


def read_burned_caption_track(output_dir, track):
    """Read the retained observation bound to an admitted burned-caption track."""
    rpath = track.get("reader_path")
    if not rpath or output_dir is None:
        return None, "MissingBurnedCaptionReaderPath"
    try:
        record = json.loads((Path(output_dir) / rpath).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, type(exc).__name__
    if track.get("reader_sha256") and digest(record) != track["reader_sha256"]:
        return None, "BurnedCaptionReaderDigestMismatch"
    return record, None


def select_burned_caption_supplements(rows, baseline, supplements, language):
    """Keep only supplements with unambiguous ownership and no incumbent cue conflict."""
    if not supplements:
        return []
    def overlaps(a, b):
        return min(a["end"], b["end"]) > max(a["start"], b["start"])

    eligible = [c for c in supplements
                if not any(overlaps(c, b) for b in baseline)
                and not any(c["id"] != s["id"] and overlaps(c, s) for s in supplements)]
    if not eligible:
        return []
    projection = source_track.align(rows, [*baseline, *eligible], language)
    owners = defaultdict(list)
    for event in projection["events"]:
        for cue_id in event["cue_ids"]:
            owners[cue_id].append(event)
    missed = {c["id"] for c in projection["unmatched_cues"]}
    return [c for c in eligible if (
        c["id"] in missed and "native_owner" not in c
        or len(owners[c["id"]]) == 1 and owners[c["id"]][0]["event_id"] == c.get("native_owner")
        and owners[c["id"]][0]["cue_ids"] == [c["id"]]
        and owners[c["id"]][0].get("association") != "uncertain"
    )]


def _admitted_cues(media_path, receipt, language, *, output_dir: Path | None = None):
    """The admitted track's cues (Simplified for zh), or None with the read error."""
    track = (receipt.get("tiers") or {}).get("source_track") or {}
    if track.get("status") != "admitted":
        return None, None
    if track.get("origin") == "burned_in_caption":
        from nvidia_transcribe.burned_caption_reader import burned_caption_cues
        record, error = read_burned_caption_track(output_dir, track)
        if error is not None:
            return None, error
        return _in_recording_script(burned_caption_cues(record), language), None
    try:
        cues = read_track(media_path, track)
    except (OSError, subprocess.SubprocessError) as exc:
        return None, type(exc).__name__
    return _in_recording_script(cues, language), None


def _align_admitted_track(contract, media_path, receipt, receipt_path, output_dir, language, *,
                          cues=None, cue_error=None) -> None:
    """Event-level record of the admitted source track against the adopted recording.

    Deterministic and recomputed on resume; records nothing when no track is
    admitted. Failure to re-read the track is recorded, never fatal. The track's
    card cues are recorded beside it as signs, bound to the alignment digest;
    a track without cards leaves no sign record.
    """
    track = (receipt.get("tiers") or {}).get("source_track") or {}
    path = Path(output_dir) / source_track.NAME
    signs_path = Path(output_dir) / source_track.SIGNS_NAME
    signs_path.unlink(missing_ok=True)
    receipt.pop("source_track_signs", None)
    if track.get("status") != "admitted":
        path.unlink(missing_ok=True)
        receipt.pop("source_track_alignment", None)
        _write(receipt_path, receipt)
        return
    if cues is None and cue_error is None:
        cues, cue_error = _admitted_cues(media_path, receipt, language, output_dir=output_dir)
    if cue_error is not None:
        path.unlink(missing_ok=True)
        receipt["source_track_alignment"] = {"status": "unreadable", "error": cue_error}
        _write(receipt_path, receipt)
        return
    rows = contract.get("utterances") or []
    if track.get("origin") == "burned_in_caption":
        track_meta = {k: track.get(k) for k in ("origin", "reader_path", "reader_sha256", "reader_status")}
        ordinary = [cue for cue in cues if "native_owner" not in cue]
        supplements = select_burned_caption_supplements(
            rows, ordinary, [cue for cue in cues if "native_owner" in cue], language,
        )
        cues = [*ordinary, *supplements]
        if supplements:
            track_meta["supplemental_cue_ids"] = [c["id"] for c in supplements]
    else:
        track_meta = {k: track.get(k) for k in ("stream_index", "subtitle_position", "codec",
                                                "language_tag", "title")}
    record = source_track.align(rows, cues, language)
    record.update(recording_sha256=digest(contract), track=track_meta)
    _write(path, record)
    receipt["source_track_alignment"] = {"status": "recorded", "path": source_track.NAME,
                                         "sha256": source_track.digest(record), "counts": record["counts"]}
    ends = [r["source_end"] for r in contract.get("utterances") or [] if r.get("source_end") is not None]
    duration = (contract.get("native_dialogue") or {}).get("decoded_duration_s") or max(
        [*ends, *(c["end"] for c in cues)], default=0.0)
    silent = {r["event_id"] for r in record["events"] if r["class"] == "no_track_text"}
    signs = source_track.signs(cues, language, duration_s=duration,
                               unaligned_speech=[{"start": r["source_start"], "end": r["source_end"],
                                                  "text": r["source_text"]} for r in contract["utterances"]
                                                 if r.get("id") in silent],
                               alignment_sha256=receipt["source_track_alignment"]["sha256"])
    if signs["signs"]:
        _write(signs_path, signs)
        receipt["source_track_signs"] = {"status": "recorded", "path": source_track.SIGNS_NAME,
                                         "sha256": source_track.digest(signs), "counts": signs["counts"]}
    _write(receipt_path, receipt)


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)

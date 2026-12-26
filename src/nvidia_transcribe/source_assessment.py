"""Non-destructive assessment of native dialogue coverage and optional acoustic activity.

An uncovered interval is not necessarily speech. A detector observation is a
nomination for investigation, never a missing word, corrected speaker or
accepted source occurrence. All coordinates are on the decoded recording clock.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import math
from collections import Counter

SCHEMA = "nemovox-source-assessment/v1"
ACTIVITY_SCHEMA = "nemovox-speech-activity/v1"


def _finite(v):
    return type(v) in (float, int) and math.isfinite(v)


def _intervals(items, duration):
    """Validate and union positive intervals; preserve overlap semantics."""
    if not isinstance(items, (list, tuple)):
        raise ValueError("Activity intervals must be a list")
    spans = []
    for pair in items:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Activity interval must be a pair")
        s, e = pair
        if not (_finite(s) and _finite(e) and 0 <= s < e <= duration):
            raise ValueError("Activity interval outside decoded recording")
        spans.append([float(s), float(e)])
    merged = []
    for s, e in sorted(spans):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def _duration(spans):
    return sum(e - s for s, e in spans)


def _gaps(spans, duration):
    result = []
    last = 0.0
    for s, e in spans:
        if s > last:
            result.append([last, s])
        last = e
    if last < duration:
        result.append([last, duration])
    return result


def _intersect(a, b):
    i = j = 0
    result = []
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if s < e:
            result.append([s, e])
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return result


def _source_identity(contract):
    native = contract["native_dialogue"]
    rows = [{k: r.get(k) for k in ("id", "source_text", "speaker_id", "source_start", "source_end",
                                    "timestamp_provenance")} for r in contract["utterances"]]
    payload = {"native_dialogue": native, "source": contract["source"],
               "source_language": contract["source_language"], "events": rows}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                     allow_nan=False, separators=(",", ":")).encode()).hexdigest()


# Declared before qualification (#137 G1). A native event with no detected
# speech inside it, lying mostly in detected music (not singing: lyrics are
# out of scope), is nominated as unsupported. The detector misses short
# speech under music, so the event is withheld only when two independent
# corroborations also hold: its speaker label occurs nowhere else, and it lies
# outside the extent of detected speech (before the first or after the last).
# Every other nomination stays unresolved and is delivered.
UNSUPPORTED_POLICY = "unsupported-native-event/v1"
SUNG_LYRIC_POLICY = "sung-lyric-event/v1"
_MUSIC_SHARE = 0.5


def _sung_lyric_events(utterances, union, passages):
    """Events inside a sustained sung passage, dominated by singing and music.

    Declared before qualification (#169 V1): an event is withheld as a sung
    lyric only when it lies mostly in a sustained sung passage (>= 30 s with
    <= 3 s pauses), is dominated by singing and music, and has zero detected
    speech overlap. Overlapping speech (dialogue over songs), spoken cold opens
    or credits, and short chants/shouts outside sustained sung passages stay
    delivered.
    """
    if not passages:
        return []
    speech = union["speech"]
    singing = union["singing"]
    music = union["music"]
    out = []
    for row in utterances:
        s, e = row.get("source_start"), row.get("source_end")
        if not isinstance(s, (int, float)) or not isinstance(e, (int, float)) or e <= s:
            continue
        length = e - s
        span = [[s, e]]
        passage_share = _duration(_intersect(span, passages)) / length
        if passage_share < _SINGING_SHARE:
            continue
        singing_share = _duration(_intersect(span, singing)) / length
        music_share = _duration(_intersect(span, music)) / length
        if singing_share < _SINGING_SHARE or music_share < _MUSIC_SHARE:
            continue
        speech_share = _duration(_intersect(span, speech)) / length
        withheld = speech_share == 0.0
        out.append({
            "kind": "native_event_in_sung_passage",
            "event_id": row["id"],
            "interval": [s, e],
            "sung_passage_share": round(passage_share, 4),
            "singing_share": round(singing_share, 4),
            "music_share": round(music_share, 4),
            "speech_share": round(speech_share, 4),
            "disposition": "withheld" if withheld else "unresolved",
            "reason": ("sustained_sung_passage_without_speech"
                       if withheld else "dialogue_over_sung_passage"),
            "policy": SUNG_LYRIC_POLICY,
            "source_truth_accepted": False,
        })
    return out


def _unsupported_events(utterances, union, counts):
    speech = union["speech"]
    first, last = (speech[0][0], speech[-1][1]) if speech else (None, None)
    out = []
    for row in utterances:
        s, e = row.get("source_start"), row.get("source_end")
        if not isinstance(s, (int, float)) or not isinstance(e, (int, float)) or e <= s:
            continue
        span = [[s, e]]
        if _duration(_intersect(span, speech)) > 0:
            continue
        music = _duration(_intersect(span, union["music"])) / (e - s)
        singing = _duration(_intersect(span, union["singing"])) / (e - s)
        if music < _MUSIC_SHARE or singing >= _MUSIC_SHARE:
            continue
        singleton = counts.get(row.get("speaker_id")) == 1
        outside = first is None or e <= first or s >= last
        out.append({"kind": "native_event_without_speech_activity", "event_id": row["id"],
                    "interval": [s, e], "music_share": round(music, 4), "singing_share": round(singing, 4),
                    "singleton_speaker": singleton, "outside_speech_extent": outside,
                    "disposition": "withheld" if singleton and outside else "unresolved",
                    "policy": UNSUPPORTED_POLICY, "source_truth_accepted": False})
    return out


def assess_native_dialogue(contract, activity=None):
    """Compute a current-source report without modifying, suppressing or retiming events."""
    from nvidia_transcribe.moss_recording import validate_moss_contract

    validate_moss_contract(contract)
    native = contract["native_dialogue"]
    duration = native["decoded_duration_s"]
    rows = contract["utterances"]
    spans = _intervals([(r["source_start"], r["source_end"]) for r in rows
                        if r["source_start"] is not None], duration)
    gaps = _gaps(spans, duration)
    counts = Counter(r["speaker_id"] for r in rows)
    report = {
        "schema": SCHEMA, "status": "assessed", "scope": "geometry_only",
        "source_identity": _source_identity(contract),
        "audio_sha256": native["audio_sha256"], "decoded_duration_s": duration,
        "event_count": len(rows), "observed_event_union_s": _duration(spans),
        "observed_event_intervals": spans,
        "uncovered_intervals": gaps, "uncovered_duration_s": _duration(gaps),
        "untimed_event_ids": native["untimed_event_ids"],
        "clamped_event_ids": native["clamped_event_ids"],
        "speaker_event_counts": dict(sorted(counts.items())),
        "singleton_speaker_labels": sorted(k for k, v in counts.items() if v == 1),
        "speaker_identity_verified": False, "speech_recall_verified": False,
        "source_truth_accepted": False, "applied_corrections": 0,
        "activity": {"status": "not_requested"},
        "investigation_nominations": [],
    }
    if activity is None:
        return report
    if (activity.get("schema") != ACTIVITY_SCHEMA
            or activity.get("audio_sha256") != native["audio_sha256"]
            or activity.get("decoded_duration_s") != duration):
        raise ValueError("Acoustic observations do not bind the native recording audio")
    tracks = activity.get("event_intervals")
    if not isinstance(tracks, dict) or set(tracks) != {"speech", "singing", "music"}:
        raise ValueError("Expected distinct speech, singing and music observations")
    union = {k: _intervals(v, duration) for k, v in tracks.items()}
    speech = union["speech"]
    # Every nomination is an actual detector/geometry intersection. Do not
    # discard speech that overlaps music/singing or treat either as a speaker.
    candidates = _intersect(speech, gaps)
    nominations = []
    for s, e in candidates:
        singing = _duration(_intersect([[s, e]], union["singing"]))
        music = _duration(_intersect([[s, e]], union["music"]))
        nominations.append({"start_s": s, "end_s": e, "speech_activity_s": e-s,
                            "singing_overlap_s": singing, "music_overlap_s": music,
                            "kind": "speech_activity_outside_native_events",
                            "status": "unresolved", "source_truth_accepted": False})
    passages = sung_passages(union["singing"])
    report.update(scope="geometry_and_acoustic_activity",
                  activity={"status": "observed", "resource_identity": activity["resource_identity"],
                            "speech_union_s": _duration(speech),
                            "speech_outside_event_union_s": _duration(candidates),
                            "speech_inside_event_union_s": _duration(_intersect(speech, spans)),
                            "singing_union_s": _duration(union["singing"]),
                            "music_union_s": _duration(union["music"])},
                  investigation_nominations=nominations,
                  unsupported_event_nominations=_unsupported_events(contract["utterances"], union, counts),
                  sung_event_nominations=_sung_lyric_events(contract["utterances"], union, passages))
    return report


# --- source-track lexical nominations ------------------------------------------

TRACK_NOMINATION_KIND = "source_track_lexical_difference"
# A single added or omitted function word is editorial, not a different reading.
_FUNCTION_CHARS = {"zh": set("也个了就都还又再才是这那着过们一"), "ja": set("はがをにでともへのね")}
# Declared before outcomes were seen (#145 K1), from singing runs of the retained
# recordings: joined over pauses of up to 3 s, no run of spoken lines without a
# song under them exceeded 27 s, and openings and endings ran 33 s or more
# (except one opening whose long instrumental breaks split it into shorter runs).
# Shorter runs are fragments the detector hears in shouting, chanting or
# processed voices.
SUNG_PASSAGE_POLICY = "sung-passage/v1"
SILENCE_DRIFT_POLICY = "silence-anchored-timing-drift/v1"
SILENCE_DRIFT_MAX_OFFSET_S = 10.0
SILENCE_DRIFT_MIN_SIM = 0.75
_SILENCE_DRIFT_MIN_CHARS = 4
_SUNG_PAUSE_S = 3.0
_SUNG_PASSAGE_S = 30.0
_SINGING_SHARE = 0.5


def sung_passages(singing):
    """Runs of detected singing long enough to be a song, pauses included."""
    runs = []
    for s, e in singing:
        if runs and s - runs[-1][1] <= _SUNG_PAUSE_S:
            runs[-1][1] = e
        else:
            runs.append([s, e])
    return [r for r in runs if r[1] - r[0] >= _SUNG_PASSAGE_S]


# This much of an event must lie outside its own cues before its timing is worth
# an acoustic challenge (#145 K3).
_TIMING_DIFFERENCE_S = 1.0


def _immaterial(diff, language):
    chars = _FUNCTION_CHARS.get(language, set())
    return (diff["op"] in ("insert", "delete") and len(diff["native"] + diff["track"]) <= 1
            and set(diff["native"] + diff["track"]) <= chars)


def nominate_track_differences(contract, alignment, *, language, activity=None):
    """Events whose admitted source-track text differs materially from the native text.

    A nomination is an unresolved observation for later stages, never a
    correction: the track is an editorial witness, not acoustic truth.
    Differences confined to one added or omitted function word are not
    material. Lyrics are out of scope: events aligned to lyric-marked cues are
    excluded, and when the track marks lyrics at all its unmarked cues are
    dialogue (including dialogue over music). Otherwise events mostly inside
    a sustained sung passage with no overlapping speech activity are excluded,
    while dialogue spoken over a song (``speech > 0``) and shorter singing
    fragments stay eligible; without activity that exclusion is recorded as
    unavailable.
    """
    from nvidia_transcribe.recording_context import digest
    from nvidia_transcribe import source_track
    from nvidia_transcribe.source_recovery import SHORT_CAPTION_S

    if alignment.get("schema") != source_track.SCHEMA or alignment.get("recording_sha256") != digest(contract):
        raise ValueError("Source-track alignment does not bind this recording")
    rows = {r["id"]: r for r in contract["utterances"]}
    passages = None
    speech = None
    music = None
    singing = None
    if activity is not None:
        if activity.get("audio_sha256") != contract["native_dialogue"]["audio_sha256"]:
            raise ValueError("Acoustic observations do not bind the native recording audio")
        duration = contract["native_dialogue"]["decoded_duration_s"]
        singing = _intervals(activity["event_intervals"]["singing"], duration)
        passages = sung_passages(singing)
        speech = _intervals(activity["event_intervals"].get("speech", []), duration)
        music = _intervals(activity["event_intervals"].get("music", []), duration)
    sung_ids = []
    uncertain_ids = []
    nominations, excluded = [], {"function_word": 0, "lyric_marked": 0, "singing": 0}
    marks = bool(alignment.get("track_marks_lyrics"))
    # Editorial dialogue witnesses that distinguish dialogue from lyrics:
    # embedded tracks with explicit lyric marks, or burned-in caption tracks
    # whose reader only admits confirmed dialogue_caption cues.
    distinguishes_lyrics = marks or (alignment.get("track") or {}).get("origin") == "burned_in_caption"
    supplemental = set((alignment.get("track") or {}).get("supplemental_cue_ids") or ())
    dialogue_protected = (
        [i["event_id"] for i in alignment["events"]
         if i["class"] not in ("no_track_text", source_track.UNCERTAIN_CORRESPONDENCE)
         and bool(i.get("cue_ids")) and not i.get("lyric_marked")
         and any(cue_id not in supplemental for cue_id in i["cue_ids"])
         and i.get("association") != "uncertain"]
        if distinguishes_lyrics else []
    )
    def sung_non_dialogue(span):
        length = span[1] - span[0]
        if marks or not passages or length <= 0:
            return False
        if speech is not None and _duration(_intersect([span], speech)) > 0:
            return False
        return _duration(_intersect([span], passages)) >= _SINGING_SHARE * length

    for item in alignment["events"]:
        if item["class"] not in ("same_reading_difference", "lexical_difference"):
            continue
        row = rows.get(item["event_id"])
        if row is None:
            raise ValueError("Source-track alignment names an unknown event")
        material = [d for d in item["differences"] if not _immaterial(d, language)]
        if not material:
            excluded["function_word"] += 1
            continue
        if item.get("association") == "uncertain":
            uncertain_ids.append(item["event_id"])
            continue
        span = [row["source_start"], row["source_end"]]
        if item.get("lyric_marked"):
            excluded["lyric_marked"] += 1
            continue
        # Exclude sustained sung-passage events with no overlapping speech
        # (unless the track explicitly marks lyrics); dialogue spoken over a
        # song (speech > 0) stays eligible for nomination and advisory.
        if sung_non_dialogue(span):
            excluded["singing"] += 1
            sung_ids.append(item["event_id"])
            continue
        nominations.append({
            "kind": TRACK_NOMINATION_KIND, "event_id": item["event_id"], "class": item["class"],
            "native_text": item["native_text"], "track_text": item["track_text"],
            "cue_ids": item["cue_ids"], "differences": material,
            "differing_characters": sum(max(len(d["native"]), len(d["track"])) for d in material),
            "status": "unresolved", "source_truth_accepted": False})

    # Dialogue the track has and the recording does not: a wordless cry is an
    # editor's choice to write, and lyrics are out of scope.
    missed, short_excluded = [], []
    for c in alignment["unmatched_cues"]:
        span = [c["start"], c["end"]]
        reason = None
        if c["lyric_marked"] or sung_non_dialogue(span):
            reason = "song_boundary"
        elif not source_track.worded(c["text"], language):
            reason = "nonlexical_caption"
        if reason is None:
            missed.append({"cue_id": c["id"], "interval": span, "text": c["text"]})
        elif 0 < span[1] - span[0] <= SHORT_CAPTION_S:
            short_excluded.append({"cue_id": c["id"], "interval": span, "status": "not_nominated", "reason": reason})
    timing = [i["event_id"] for i in alignment["events"]
              if (i["outside_cues_s"] or 0) >= _TIMING_DIFFERENCE_S and not i["lyric_marked"]
              and not sung_non_dialogue([rows[i["event_id"]]["source_start"], rows[i["event_id"]]["source_end"]])]
    # X2 (#177): Silence-anchored ASR timing drift nomination. When a native
    # event sits in pure silence (speech == music == singing == 0) and a unique
    # unmatched source-track cue with positive speech activity and high lexical
    # similarity exists within +/- SILENCE_DRIFT_MAX_OFFSET_S, nominate it for
    # corroborated acoustic retiming on the cue's speech interval.
    silence_drifts = []
    if speech is not None and music is not None and singing is not None and missed:
        pair_candidates = []
        event_counts = Counter()
        cue_counts = Counter()
        for item in alignment["events"]:
            if item["class"] != "no_track_text":
                continue
            row = rows.get(item["event_id"])
            if row is None:
                continue
            s, e = row.get("source_start"), row.get("source_end")
            if not isinstance(s, (int, float)) or not isinstance(e, (int, float)) or e <= s:
                continue
            span = [[s, e]]
            if (_duration(_intersect(span, speech)) > 0.0
                    or _duration(_intersect(span, music)) > 0.0
                    or _duration(_intersect(span, singing)) > 0.0):
                continue
            ev_comp = source_track._comparable(row.get("source_text") or "", language)
            if len(ev_comp) < _SILENCE_DRIFT_MIN_CHARS:
                continue
            for m in missed:
                cid = m["cue_id"]
                cs, ce = m["interval"]
                if ce <= cs or max(s, cs) < min(e, ce):
                    continue
                if abs(cs - s) > SILENCE_DRIFT_MAX_OFFSET_S:
                    continue
                cue_speech = _duration(_intersect([[cs, ce]], speech)) / (ce - cs)
                if cue_speech < 0.5:
                    continue
                cue_comp = source_track._comparable(m["text"], language)
                if len(cue_comp) < _SILENCE_DRIFT_MIN_CHARS:
                    continue
                sim = difflib.SequenceMatcher(None, ev_comp, cue_comp, autojunk=False).ratio()
                if sim >= SILENCE_DRIFT_MIN_SIM:
                    pair_candidates.append((row, float(s), float(e), m, sim, cue_speech))
                    event_counts[row["id"]] += 1
                    cue_counts[cid] += 1
        # Nominate only strictly 1-to-1 (event <-> cue) pairs so neither
        # 1-to-many nor many-to-one ambiguity can misbind a cue.
        for row, s, e, best, sim, cue_speech in pair_candidates:
            if event_counts[row["id"]] != 1 or cue_counts[best["cue_id"]] != 1:
                continue
            silence_drifts.append({
                "event_id": row["id"],
                "native_interval": [s, e],
                "cue_id": best["cue_id"],
                "cue_interval": [float(best["interval"][0]), float(best["interval"][1])],
                "cue_text": best["text"],
                "offset_s": round(float(best["interval"][0]) - s, 3),
                "lexical_similarity": round(sim, 4),
                "speech_share_in_cue": round(cue_speech, 4),
                "policy": SILENCE_DRIFT_POLICY,
                "status": "unresolved",
                "source_truth_accepted": False,
            })
    return {"status": "assessed", "alignment_sha256": source_track.digest(alignment),
            "track": alignment.get("track"), "counts": alignment["counts"],
            **({"uncertain_association_event_ids": uncertain_ids} if uncertain_ids else {}),
            **({"clock_disagreements": alignment["clock_disagreements"]} if alignment.get("clock_disagreements") else {}),
            "nominations": nominations, "excluded": excluded,
            "missed_lines": missed, "timing_differences": timing,
            **({"silence_timing_drifts": silence_drifts} if silence_drifts else {}),
            **({"short_caption_gap_exclusions": short_excluded} if short_excluded else {}),
            # Names the recognition hints adopted; admission keeps their spelling.
            "adopted_names": list((contract.get("native_dialogue") or {}).get("recognition_hotwords") or []),
            "singing_exclusion": ("track_lyric_marks" if marks else
                                  "applied" if passages is not None else "unavailable"),
            "sung_passage_policy": SUNG_PASSAGE_POLICY, "sung_passages": passages,
            "singing_excluded_event_ids": sung_ids,
            **({"dialogue_protected_event_ids": dialogue_protected} if dialogue_protected else {}),
            "no_track_text_event_ids": [i["event_id"] for i in alignment["events"]
                                        if i["class"] == "no_track_text"]}

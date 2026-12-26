"""Conservative source occurrence interpretation from bounded acoustic evidence.

This module contains no model I/O. Native observations are immutable. Detector
scores nominate investigations, never words or speaker identities. The admission
policy deliberately abstains when lexical/temporal correspondence is ambiguous.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from difflib import SequenceMatcher
import hashlib
import json
import math
import unicodedata

POLICY = "source-recovery/v1"
RATE = 16000
MAX_WINDOWS = 12
MAX_SECONDS = 180
# Source-track lexical nominations have their own budget, selected first, so
# they neither compete with nor reduce the shared coverage budget above.
# The budget scales with the number of nominations (operator decision, #136):
# every nomination is windowed, bounded only by a resource ceiling that
# scales with recording length (each window is itself length-bounded).
TRACK_WINDOWS_PER_MINUTE = 6
MAX_WINDOW_S = 24
SHORT_CAPTION_S = 1.5
_CAPTION_BOUNDARY_SKEW_S = .35


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def normalized(text):
    return "".join(c.casefold() for c in unicodedata.normalize("NFKC", text) if c.isalnum())


def interval(row):
    a, b = row.get("source_start"), row.get("source_end")
    if (type(a) in (int, float) and type(b) in (int, float)
            and math.isfinite(a) and math.isfinite(b) and 0 <= a < b):
        return [a, b]
    return None


def overlap(a, b):
    return max(0., min(a[1], b[1])-max(a[0], b[0])) if a and b else 0.


def union(spans, duration):
    result = []
    for a, b in sorted(spans):
        if not (type(a) in (int, float) and type(b) in (int, float)
                and math.isfinite(a) and math.isfinite(b) and 0 <= a < b <= duration):
            raise ValueError("Invalid source evidence interval")
        if result and a <= result[-1][1]:
            result[-1][1] = max(result[-1][1], b)
        else:
            result.append([a, b])
    return result


def covered(span, spans):
    return sum(overlap(span, s) for s in spans)


def _story_bounds(rows, duration):
    """Main story dialogue span when a recording has enough dialogue to establish one."""
    if duration < 180.0 or len(rows) < 5:
        return None
    spans = sorted(
        (float(r["source_start"]), float(r["source_end"]))
        for r in rows
        if r.get("source_start") is not None and r.get("source_end") is not None
    )
    if len(spans) < 5:
        return None
    # Group nearby dialogue into clusters (gap <= 20s) and find the main story span.
    clusters = [[spans[0][0], spans[0][1], 1]]
    for s, e in spans[1:]:
        if s - clusters[-1][1] <= 20.0:
            clusters[-1][1] = max(clusters[-1][1], e)
            clusters[-1][2] += 1
        else:
            clusters.append([s, e, 1])
    story = [c for c in clusters if c[2] >= 3]
    if not story:
        return None
    return story[0][0], story[-1][1]


def _non_story_reason(s, e, *, music_s=0.0, singing_s=0.0, duration=0.0,
                      story_span=None, non_story_intervals=None):
    """Classify a gap as non-story using only available evidence, or None."""
    length = max(1e-6, e - s)
    if non_story_intervals:
        for item in non_story_intervals:
            if isinstance(item, dict):
                a, b, kind = float(item["start_s"]), float(item["end_s"]), str(item.get("kind") or "non_story")
            else:
                a, b, kind = float(item[0]), float(item[1]), "non_story"
            if overlap([s, e], [a, b]) >= 0.5 * length:
                return kind
    if length >= 3.0 and (singing_s / length >= 0.50 or music_s / length >= 0.60):
        return "long_music"
    if story_span is not None and duration >= 180.0:
        story_start, story_end = story_span
        if e <= story_start - 15.0 and e <= duration * 0.12:
            return "separated_pre_story"
        if s >= story_end + 15.0 and s >= duration * 0.88:
            return "separated_post_story"
    return None


def _short_caption_gaps(track_block):
    result = {}
    for cue in (track_block or {}).get("missed_lines", []):
        span = cue.get("interval") or []
        if cue.get("cue_id") and len(span) == 2 and 0 < span[1] - span[0] <= SHORT_CAPTION_S:
            result[cue["cue_id"]] = cue
    return result


def caption_alignment_sha256(track_block, cue_id):
    ordinary = track_block.get("ordinary_short_caption_alignment") or {}
    return ordinary["sha256"] if cue_id in ordinary.get("cue_ids", ()) else track_block.get("alignment_sha256")


def unrecovered_captioned_lines(track_block, rows, outcomes=None):
    """Captioned missed lines that audio recovery did not recover; never invented as speech."""
    if not track_block:
        return []
    short = _short_caption_gaps(track_block)
    recovered = [(r, r["source_lineage"]) for r in rows if interval(r) is not None
                 and (r.get("source_lineage") or {}).get("kind") in
                 ("uncovered_speech", "secondary_speech", "repeated_occurrence_split")]
    retimed_drift_cues = {
        (r.get("source_lineage") or {}).get("evidence", {}).get("silence_drift_cue_id")
        for r in rows
        if (r.get("source_lineage") or {}).get("kind") == "corroborated_retiming"
        and (r.get("source_lineage") or {}).get("evidence", {}).get("silence_drift_cue_id")
    }
    unrecovered = []
    for item in track_block.get("missed_lines") or []:
        iv = item.get("interval")
        if not iv or len(iv) != 2:
            continue
        cue_id = item.get("cue_id") or item.get("id")
        if cue_id in retimed_drift_cues:
            continue
        if cue_id in short:
            matched = any(
                (lineage.get("evidence") or {}).get("caption_cue_id") == cue_id
                and (lineage.get("evidence") or {}).get("caption_alignment_sha256") == caption_alignment_sha256(track_block, cue_id)
                and overlap(iv, interval(row)) > 0 and normalized(row["source_text"]) == normalized(item.get("text", ""))
                for row, lineage in recovered
            )
        else:
            matched = any(overlap(iv, interval(r)) >= .5 * (iv[1] - iv[0])
                          and text_supported(item.get("text") or "", r["source_text"]) for r, _ in recovered)
        if matched:
            continue
        outcome = (outcomes or {}).get(cue_id, {})
        unrecovered.append({
            "cue_id": cue_id,
            "interval": [float(iv[0]), float(iv[1])],
            "caption_text": item.get("text") or "",
            "status": "unrecovered",
            **({"reason": outcome["reason"]} if "reason" in outcome else {}),
        })
    return unrecovered


def windows(recording, report, overlaps, speech, *, non_story_intervals=None,
            caption_candidates=(), caption_singing=()):
    """Rank separately by cause, share budget across causes, retain deferred work.

    Source-track lexical nominations are placed first from their own budget.
    An admitted track also says where the other causes are worth a window: a
    gap or overlap where the track has a line the recording lacks, and an event
    that lasts well outside its own cues. Without that support a nomination
    only joins a window acquired anyway; otherwise it is recorded as skipped,
    which says nothing about whether anything was spoken there.

    Window coordinates are quantized to the parent PCM clock. Overlap can be
    nominated inside a fully covered native event; activity never implies overlap.
    """
    duration = recording["native_dialogue"]["decoded_duration_s"]
    rows = recording["utterances"]
    speech = union(speech, duration)
    overlaps = union(overlaps, duration)
    proposals = []
    clusters=[]
    for s,e in overlaps:
        if clusters and s-clusters[-1][1]<=1.25 and e-clusters[-1][0]<=MAX_WINDOW_S-2:
            clusters[-1][1]=e
        else:
            clusters.append([s,e])
    for s, e in clusters:
        observed=covered([s,e],overlaps)
        if observed >= .25:
            proposals.append(("overlap", s, e, [], observed))
    by_id = {r["id"]: r for r in rows}
    track = report.get("source_track")
    drift_cue_ids = {d.get("cue_id") for d in (track or {}).get("silence_timing_drifts", []) if d.get("cue_id")}
    short = {cid: item for cid, item in _short_caption_gaps(track).items() if cid not in drift_cue_ids}
    long_missed = [m for m in (track or {}).get("missed_lines", [])
                   if m.get("cue_id") not in short and m.get("cue_id") not in drift_cue_ids]
    missed = [m["interval"] for m in long_missed]
    mistimed = set((track or {}).get("timing_differences", []))
    story_span = _story_bounds(rows, duration)

    def supported(kind, s, e, ids):
        if track is None or kind == "captioned_gap":
            return True
        return bool(mistimed & set(ids)) if kind == "timing" else any(overlap([s, e], m) > 0 for m in missed)

    for n in (track or {}).get("nominations", []):
        # A lexical source-track difference needs an independent acoustic
        # observation of that event; same-reading ones are decided without one.
        row = by_id.get(n["event_id"])
        if n["class"] == "lexical_difference" and row is not None and interval(row):
            s, e = interval(row)
            proposals.append(("track", s, e, [row["id"]], float(n.get("differing_characters", 1))))
    gap_meta = {}
    for n in report.get("investigation_nominations", []):
        if n.get("kind") == "speech_activity_outside_native_events":
            s, e = n["start_s"], n["end_s"]
            if e-s >= .25:
                length=e-s
                # Prefer compact speech-bearing gaps; singing/music informs
                # priority, never categorically excludes masked dialogue.
                score=min(length,5)/(1+.5*max(0.,length-5))
                score*=1-.8*min(1.,n.get("singing_overlap_s",0)/length)
                score*=1-.3*min(1.,n.get("music_overlap_s",0)/length)
                gap_meta[(s, e)] = (n.get("music_overlap_s", 0.0), n.get("singing_overlap_s", 0.0))
                proposals.append(("gap", s, e, [], score))
    # O3: add direct captioned_gap proposals ONLY for missed lines not already covered
    # by an existing gap or overlap proposal (covered ones are prioritized below).
    for m in long_missed:
        iv = m.get("interval")
        if iv and len(iv) == 2 and iv[1] > iv[0]:
            s, e = float(iv[0]), float(iv[1])
            already = any(
                pk in ("gap", "overlap") and overlap([ps, pe], [s, e]) > 0
                for pk, ps, pe, _, _ in proposals
            )
            if not already:
                proposals.append(("captioned_gap", s, e, [], max(0.25, e - s)))
    for row in rows:
        span = interval(row)
        text = normalized(row["source_text"])
        if not span or not text:
            continue
        s, e = span
        islands = [x for x in speech if overlap(span, x) >= .15]
        # A long, sparse lexical event or multiple activity islands warrants a
        # challenge, not a trim. Never infer lexical timing from the detector.
        sparse = e-s >= 3.5 and len(text)/(e-s) <= 1.4
        separated = len(islands) > 1 and any(
            b[0]-a[1] >= .25 for a, b in zip(islands, islands[1:]))
        if (sparse or separated) and e-s <= MAX_WINDOW_S-2:
            proposals.append(("timing", s, e, [row["id"]], (e-s)/(1+len(text))))
    buckets = defaultdict(list)
    non_story_bucket = []
    deferred = []
    for kind, s, e, ids, score in proposals:
        music_s, singing_s = gap_meta.get((s, e), (0.0, 0.0))
        ns_reason = (
            None if kind == "track" else _non_story_reason(
                s, e, music_s=music_s, singing_s=singing_s, duration=duration,
                story_span=story_span, non_story_intervals=non_story_intervals,
            )
        )
        if ns_reason is not None and kind != "captioned_gap" and not (
            kind in ("gap", "overlap") and any(overlap([s, e], m) > 0 for m in missed)
        ):
            non_story_bucket.append((kind, s, e, ids, score, ns_reason))
            continue
        if e-s > MAX_WINDOW_S-2:
            # Do not discard long overlap/activity: bound each nomination.
            # Timing is occurrence atomic and was bounded above.
            cursor = s
            while cursor < e:
                end = min(e, cursor+MAX_WINDOW_S-2)
                bname = ("captioned_gap" if kind == "gap" and any(overlap([cursor, end], m) > 0 for m in missed)
                         else kind)
                buckets[bname].append((kind, cursor, end, ids, end-cursor))
                cursor = end
        else:
            # Short gaps compete with each other, not with long detector spans.
            # Keep the same total budget and the original gap evidence type.
            if kind == "captioned_gap" or (kind == "gap" and any(overlap([s, e], m) > 0 for m in missed)):
                bucket = "captioned_gap"
            else:
                bucket = "short_gap" if kind=="gap" and e-s<=1.5 else kind
            buckets[bucket].append((kind, s, e, ids, score))
    for items in buckets.values():
        items.sort(key=lambda x: (-x[4], x[1], x[2], x[3]))
    non_story_bucket.sort(key=lambda x: (-x[4], x[1], x[2], x[3]))
    selected = []
    budgets = {"track": [0, 0, math.ceil(duration / 60 * TRACK_WINDOWS_PER_MINUTE), math.inf],
               "shared": [0, 0, MAX_WINDOWS, MAX_SECONDS*RATE],
               "unsupported": [0, 0, 0, 0]}

    def place(kind, s, e, ids, budget, *, cue_id=None):
        lo = max(0, round((s-1)*RATE))
        hi = min(round(duration*RATE), round((e+1)*RATE))
        reason = {"kind":kind, "interval":[s,e], "native_ids":ids}
        if cue_id is not None:
            reason["cue_id"] = cue_id
        # Deduplicate overlapping nominations without dropping their reasons.
        existing = next((w for w in selected if
            w["start_sample"] <= round(s*RATE) and w["end_sample"] >= round(e*RATE)), None)
        count, used, max_count, max_samples = budgets[budget]
        if existing is not None:
            if reason not in existing["reasons"]:
                existing["reasons"].append(reason)
        elif count < max_count and used+hi-lo <= max_samples:
            selected.append({"start_sample":lo, "end_sample":hi, "reasons":[reason]})
            budgets[budget][0] += 1
            budgets[budget][1] += hi-lo
        else:
            deferred.append({**reason, "skipped": "no_source_track_support"} if budget == "unsupported" else reason)

    for kind, s, e, ids, _ in buckets.pop("track", []):
        place(kind, s, e, ids, "track")
    for drift in (track or {}).get("silence_timing_drifts", []):
        iv = drift.get("cue_interval")
        uid = drift.get("event_id")
        if iv and len(iv) == 2 and 0 <= iv[0] < iv[1] <= duration and uid in by_id:
            place("silence_drift", float(iv[0]), float(iv[1]), [uid], "track", cue_id=drift.get("cue_id"))
    for cue_id, item in sorted(short.items(), key=lambda x: (x[1]["interval"][0], x[0])):
        s, e = item["interval"]
        non_story = _non_story_reason(s, e, non_story_intervals=non_story_intervals)
        if non_story or not 0 <= s < e <= duration:
            deferred.append({"kind": "captioned_gap", "cue_id": cue_id, "interval": [s, e],
                             "native_ids": [], "skipped": non_story or "invalid_caption_interval"})
        else:
            place("captioned_gap", s, e, [], "shared", cue_id=cue_id)
    # O3: captioned gaps go first in the shared budget, before other gaps.
    for kind, s, e, ids, _ in buckets.pop("captioned_gap", []):
        place("gap", s, e, ids, "shared")
    unsupported = []
    while any(buckets.values()):
        for bucket in ("overlap", "timing", "short_gap", "gap"):
            if buckets[bucket]:
                kind, s, e, ids, _ = buckets[bucket].pop(0)
                if supported(kind, s, e, ids):
                    place(kind, s, e, ids, "shared")
                else:
                    unsupported.append((kind, s, e, ids))
    # Non-story segments (ads, credits, long music, separated pre/post-story)
    # come last and never displace story dialogue.
    for kind, s, e, ids, _, ns_reason in non_story_bucket:
        if supported(kind, s, e, ids):
            before = len(deferred)
            place(kind, s, e, ids, "shared")
            if len(deferred) > before:
                deferred[-1]["non_story_reason"] = ns_reason
        else:
            unsupported.append((kind, s, e, ids))
    for nomination in unsupported:
        place(*nomination, "unsupported")
    if track is not None:
        singing = union(caption_singing, duration)
        for cue in sorted(caption_candidates, key=lambda c: (c["start"], c["id"])):
            s, e = cue["start"], cue["end"]
            owner = [row for row in rows if overlap([s, e], interval(row)) > 0]
            native_ids = [row["id"] for row in owner]
            reason = _non_story_reason(s, e, non_story_intervals=non_story_intervals)
            if not 0 <= s < e <= duration:
                reason = "invalid_caption_interval"
            elif len(owner) > 1:
                reason = "ambiguous_native_owner"
            elif covered([s, e], singing) >= 0.5 * (e - s):
                reason = "song_boundary"
            elif not owner and covered([s, e], speech) < 0.5 * (e - s):
                reason = "insufficient_speech_activity"
            if reason:
                deferred.append({"kind": "burned_caption_check", "cue_id": cue["id"],
                                 "interval": [s, e], "native_ids": native_ids, "skipped": reason})
            else:
                span = [min(s, owner[0]["source_start"]), max(e, owner[0]["source_end"])] if owner else [s, e]
                reason = {"kind": "burned_caption_check", "cue_id": cue["id"],
                          "interval": span, "native_ids": native_ids}
                covering = next((w for w in selected if w["start_sample"] / RATE <= span[0]
                                 and w["end_sample"] / RATE >= span[1]), None)
                if covering is None:
                    deferred.append({**reason, "skipped": "no_covering_acoustic_crop"})
                else:
                    covering["reasons"].append(reason)
    for w in selected:
        w["id"] = "crop-"+digest([w["start_sample"],w["end_sample"]])[:16]
    return selected, deferred


def text_supported(text, other):
    # A short word needs exact agreement. For longer text, tolerate punctuation
    # and small recognition differences, not arbitrary semantic equivalence.
    a, b = normalized(text), normalized(other)
    return bool(a and b and (a == b or (min(len(a),len(b)) >= 5
                        and SequenceMatcher(None,a,b,autojunk=False).ratio() >= .85)))


def looks_source(text, language):
    # Mandarin/Japanese require source script evidence; mixed dialogue remains
    # possible, but unsupported cross-language additions should abstain.
    if language in {"zh","ja"}:
        return any("\u3400" <= c <= "\u9fff" or (language == "ja" and
                   "\u3040" <= c <= "\u30ff") for c in text)
    return bool(normalized(text))


def paired(moss, independent, span, language):
    """Require one temporally corresponding independent lexical observation.

    Ambiguous multi-match evidence is kept as unresolved. Do not treat segment
    bounds as word times or fabricate confidence.
    """
    iv = interval(moss)
    if not iv or not looks_source(moss["source_text"], language):
        return None
    if not (span[0] <= iv[0] < iv[1] <= span[1]):
        return None
    candidates = []
    for row in independent:
        other = interval(row)
        if (not other or not span[0] <= other[0] < other[1] <= span[1]
                or row.get("no_speech_prob", 1) > .5
                or row.get("avg_logprob", -100) < -1.1):
            continue
        if (overlap(iv, other) >= .45*min(iv[1]-iv[0],other[1]-other[0])
                and abs(iv[0]-other[0]) <= 1.5 and abs(iv[1]-other[1]) <= 1.5
                and text_supported(moss["source_text"], row["source_text"])):
            candidates.append(row)
    return candidates[0] if len(candidates) == 1 else None


def secondary_pair(moss, mixed, independent, span, language):
    """Distinctive exact lexical agreement can survive segment boundary skew.

    Only for overlap insertion, not retiming or ordinary uncovered speech.
    Require a unique phrase in BOTH recognizers, positive common timing,
    close onset/end estimates, and normal independent ASR quality gates.
    """
    iv=interval(moss)
    phrase=normalized(moss["source_text"])
    if (not iv or not span[0]<=iv[0]<iv[1]<=span[1]
            or len(phrase)<5 or not looks_source(moss["source_text"],language)
            or sum(normalized(r["source_text"])==phrase for r in mixed)!=1):
        return None
    matching=[r for r in independent if normalized(r["source_text"])==phrase]
    if len(matching)!=1:
        return None
    row=matching[0]
    other=interval(row)
    if (not other or not span[0]<=other[0]<other[1]<=span[1]
            or row.get("no_speech_prob",1)>.5 or row.get("avg_logprob",-100)<-1.1):
        return None
    if (overlap(iv,other)>=.25 and abs(iv[0]-other[0])<=1.
            and abs(iv[1]-other[1])<=1.):
        return row
    return None


def _caption_observations(case, cue, crop, speech, overlaps, sung, language):
    """Resolve one short caption search to a unique, timed acoustic pair."""
    from nvidia_transcribe.source_track import worded

    phrase = normalized(cue["text"])
    if not worded(phrase, language) or not looks_source(phrase, language):
        return None, "nonlexical_caption"
    matches = []
    for m in case["moss"]:
        if not m.get("speaker_id") or normalized(m["source_text"]) != phrase:
            continue
        for independent in case["independent"]:
            if (normalized(independent["source_text"]) != phrase
                    or paired(m, [independent], crop, language) is None):
                continue
            a, b = interval(m), interval(independent)
            common = [max(a[0], b[0]), min(a[1], b[1])]
            duration = common[1] - common[0]
            if (duration >= .5 * max(a[1] - a[0], b[1] - b[0])
                    and max(abs(a[0] - b[0]), abs(a[1] - b[1])) <= _CAPTION_BOUNDARY_SKEW_S
                    and overlap(common, cue["interval"]) >= .5 * duration):
                matches.append((m, independent, common))
    if not matches:
        return None, "no_matching_acoustic_evidence"
    if len(matches) != 1:
        return None, "ambiguous_acoustic_occurrence"
    m, independent, common = matches[0]
    length = common[1] - common[0]
    if covered(common, sung) >= .25 * length:
        return None, "song_boundary"
    if covered(common, overlaps) >= .25 * length:
        return None, "unresolved_concurrent_speech"
    if covered(common, speech) < .5 * length:
        return None, "insufficient_speech_activity"
    return (m, independent), None


def corroborated_caption_observations(recording, candidates, cases, *, speech, overlaps, singing):
    """Return only candidate cues with unique, time-bound lexical observations."""
    from nvidia_transcribe import source_track

    duration = recording["native_dialogue"]["decoded_duration_s"]
    speech, overlaps, singing = (union(items, duration) for items in (speech, overlaps, singing))
    language = recording["source_language"]
    native = {row["id"]: interval(row) for row in recording["utterances"]}
    by_id = {cue["id"]: cue for cue in candidates}
    seen = defaultdict(list)
    for case in cases:
        window = case["window"]
        crop = [window["start_sample"] / RATE, window["end_sample"] / RATE]
        for reason in window["reasons"]:
            if reason["kind"] != "burned_caption_check":
                continue
            cue = by_id[reason["cue_id"]]
            iv = [cue["start"], cue["end"]]
            native_ids = reason["native_ids"]
            phrase = normalized(cue["text"])
            heard = [row for row in case["independent"] if interval(row)
                     and crop[0] <= interval(row)[0] < interval(row)[1] <= crop[1]
                     and normalized(row["source_text"]) == phrase
                     and row.get("no_speech_prob", 1) <= .5 and row.get("avg_logprob", -100) >= -1.1
                     and overlap(iv, interval(row)) > .5 * min(iv[1] - iv[0], interval(row)[1] - interval(row)[0])]
            if len(heard) != 1:
                continue
            gap_occurrence = None
            moss_id = None
            independent_obs = heard[0]
            if native_ids:
                heard_iv = interval(heard[0])
                owner_iv = native[native_ids[0]]
                common = overlap(heard_iv, owner_iv)
                if (common <= .5 * min(heard_iv[1] - heard_iv[0], owner_iv[1] - owner_iv[0])
                        or any(overlap(heard_iv, other) >= common for uid, other in native.items()
                               if uid != native_ids[0])):
                    continue
                owned_span = [max(heard_iv[0], owner_iv[0], iv[0]), min(heard_iv[1], owner_iv[1], iv[1])]
                length = owned_span[1] - owned_span[0]
                if (length <= 0 or covered(owned_span, speech) < .5 * length
                        or covered(owned_span, singing) >= .25 * length
                        or covered(owned_span, overlaps) >= .25 * length):
                    continue
                projection = source_track.align(recording["utterances"], [cue], language)
                owners = [r for r in projection["events"] if cue["id"] in r["cue_ids"]]
                if [r["event_id"] for r in owners] != native_ids or owners[0].get("association") == "uncertain":
                    continue
                kind, native_owner = "track", native_ids[0]
            else:
                native_owner = None
                if iv[1] - iv[0] <= SHORT_CAPTION_S:
                    pair, _ = _caption_observations(case, {**cue, "interval": iv}, crop,
                                                    speech, overlaps, singing, language)
                    if pair is None:
                        continue
                    kind = "captioned_gap"
                    gap_occurrence = interval(pair[0])
                    moss_id = pair[0]["id"]
                    independent_obs = pair[1]
                else:
                    support = [m for m in case["moss"] if interval(m) and normalized(m["source_text"]) == phrase
                               and overlap(iv, interval(m)) >= .5 * (interval(m)[1] - interval(m)[0])
                               and covered(interval(m), speech) >= .5 * (interval(m)[1] - interval(m)[0])
                               and covered(interval(m), singing) < .25 * (interval(m)[1] - interval(m)[0])
                               and paired(m, case["independent"], crop, language) == heard[0]]
                    if len(support) != 1:
                        continue
                    kind = "gap"
                    gap_occurrence = interval(support[0])
                    moss_id = support[0]["id"]
            seen[cue["id"]].append({"cue": cue, "window_id": window["id"], "kind": kind,
                                    "crop_sha256": case.get("crop_sha256"),
                                    **({"gap_occurrence": gap_occurrence, "moss_id": moss_id} if gap_occurrence else {}),
                                    "independent_id": independent_obs["id"],
                                    "independent_interval": interval(independent_obs),
                                    "native_owner": native_owner})
    return [observations[0] for observations in seen.values() if len(observations) == 1]


def near_duplicate(candidate, row):
    a, b = interval(candidate), interval(row)
    if not a or not b or overlap(a,b) < .15*min(a[1]-a[0],b[1]-b[0]):
        return False
    x, y = normalized(candidate["source_text"]),normalized(row["source_text"])
    return bool(x and y and (x in y or y in x or text_supported(x,y)))


def interpreted(row, *, new_id, observation, origin, kind, evidence, speaker=None):
    out = deepcopy(row)
    out.update(id=new_id, source_text=observation["source_text"],
               source_start=observation["source_start"], source_end=observation["source_end"],
               source_words=[],source_characters=[],source_unit_ids=[],unit_count=0,
               timed_unit_count=0,untimed_unit_count=0,alignment_status="source_interpreted")
    out.pop("utterance_id", None)
    native_interval = interval(origin) if origin else None
    out["source_lineage"] = {"policy": POLICY, "kind":kind,
        "native_occurrence_ids":[origin["id"]] if origin else [],
        "native_interval":native_interval,
        "native_speaker_id":origin["speaker_id"] if origin else None,
        "evidence":deepcopy(evidence), "timing_status":"corroborated_segment_estimate",
        "speaker_status":"native_label_unverified" if origin else "unresolved_crop_local"}
    # Do not present a crop request index as a native recording index.
    out["timestamp_provenance"] = {"backend":"moss_events","timing_status":"interpreted_segment",
        "native_event_index":None, "speaker_scope":"interpreted_occurrence",
        "source_offset_s":0}
    out["speaker_id"] = speaker if speaker is not None else (
        origin["speaker_id"] if origin else "unknown-"+new_id)
    if not origin:
        out["raw_speaker_tag"] = None
        out["local_speaker_id"] = None
    return out


def reconcile(recording, cases, speech, overlaps, *, track_block=None, caption_outcomes=None):
    """Admit only corroborated insertions and repeated-occurrence splits.

    No deletion/retiming of unrelated native rows. A split preserves one original
    ID plus stable derived IDs, and exact original observation remains in ledger.
    All rejected hypotheses are retained in case receipts, not silently dropped.
    """
    duration = recording["native_dialogue"]["decoded_duration_s"]
    speech, overlaps = union(speech,duration), union(overlaps,duration)
    short = _short_caption_gaps(track_block)
    missed_by_id = {c["cue_id"]: c["text"] for c in (track_block or {}).get("missed_lines", [])}
    sung = union((track_block or {}).get("sung_passages") or [], duration)
    outcomes = caption_outcomes if caption_outcomes is not None else {}
    original = recording["utterances"]
    by_id = {r["id"]:r for r in original}
    current = deepcopy(by_id)
    decisions = []
    language = recording["source_language"]
    # First handle atomic splits; never interpret one original row twice.
    split_ids = set()
    used_independent = set()
    retimed_drift_cues = set()
    for case in cases:
        w = case["window"]
        span = [w["start_sample"]/RATE,w["end_sample"]/RATE]
        mixed = case["moss"]
        independent = case["independent"]
        matches = [(m,paired(m,independent,span,language)) for m in mixed]
        for reason in w["reasons"]:
            if reason["kind"] == "silence_drift":
                cue_iv = reason.get("interval")
                for uid in reason["native_ids"]:
                    if uid in split_ids or not cue_iv or len(cue_iv) != 2:
                        continue
                    row = by_id[uid]
                    # Positive independent acoustic corroboration on the cue's
                    # actual speech interval: both MOSS crop and Whisper
                    # challenger must observe matching text on agreeing bounds.
                    drift_items = [
                        (m, p) for m, p in matches if p is not None
                        and (w["id"], p["id"]) not in used_independent
                        and overlap(interval(m), cue_iv) > 0
                        and (text_supported(row["source_text"], m["source_text"])
                             or SequenceMatcher(
                                 None, normalized(row["source_text"]),
                                 normalized(m["source_text"]), autojunk=False,
                             ).ratio() >= 0.75)
                    ]
                    if len(drift_items) == 1:
                        m, p = drift_items[0]
                        mv, pv = interval(m), interval(p)
                        if (max(abs(mv[0] - pv[0]), abs(mv[1] - pv[1])) <= .65
                                and covered(mv, speech) >= .5 * (mv[1] - mv[0])
                                and not any(near_duplicate(m, r) for r in current.values()
                                            if r["id"] != uid)):
                            evidence = {
                                "case_id": w["id"],
                                "moss_id": m["id"],
                                "independent_id": p["id"],
                                "moss_interval": mv,
                                "independent_interval": pv,
                                "silence_drift_cue_id": reason.get("cue_id"),
                            }
                            current[uid] = interpreted(
                                row, new_id=uid,
                                observation={**m, "source_text": row["source_text"]},
                                origin=row, kind="corroborated_retiming", evidence=evidence,
                            )
                            split_ids.add(uid)
                            used_independent.add((w["id"], p["id"]))
                            if reason.get("cue_id"):
                                retimed_drift_cues.add(reason["cue_id"])
                            decisions.append({"kind": "retiming", "native_id": uid, "interpreted_ids": [uid]})
                continue
            if reason["kind"] != "timing":
                continue
            for uid in reason["native_ids"]:
                if uid in split_ids:
                    continue
                row = by_id[uid]
                iv = interval(row)
                if iv is None:
                    continue
                # Exact repeated wording, different disjoint crop events and
                # distinct independent events. No synthetic word boundaries.
                items = [(m,p) for m,p in matches if p is not None
                         and (w["id"],p["id"]) not in used_independent
                         and normalized(m["source_text"]) == normalized(row["source_text"])
                         and overlap(interval(m),iv) > 0
                         and interval(m)[0] >= iv[0]-1
                         and interval(m)[1] <= iv[1]+1]
                items.sort(key=lambda x: interval(x[0]))
                if len(items) == 1:
                    m,p = items[0]
                    mv,pv = interval(m),interval(p)
                    # Two independent segment estimates must support the same
                    # material change; activity alone never sets boundaries.
                    if (max(abs(mv[0]-iv[0]),abs(mv[1]-iv[1])) >= .6
                            and max(abs(mv[0]-pv[0]),abs(mv[1]-pv[1])) <= .65
                            and overlap(mv,iv) >= .5*min(mv[1]-mv[0],iv[1]-iv[0])
                            and covered(mv,speech) >= .5*(mv[1]-mv[0])
                            and not any(near_duplicate(m,r) for r in current.values()
                                        if r["id"] != uid)):
                        evidence = {"case_id":w["id"],"moss_id":m["id"],"independent_id":p["id"],
                                    "moss_interval":mv,"independent_interval":pv}
                        current[uid] = interpreted(row,new_id=uid,
                            observation={**m,"source_text":row["source_text"]},
                            origin=row,kind="corroborated_retiming",evidence=evidence)
                        split_ids.add(uid)
                        used_independent.add((w["id"],p["id"]))
                        decisions.append({"kind":"retiming","native_id":uid,"interpreted_ids":[uid]})
                    continue
                if len(items) != 2:
                    continue
                (m1,p1),(m2,p2) = items
                if (p1["id"] == p2["id"] or interval(m1)[1]+.2 > interval(m2)[0]
                        or interval(p1)[1] > interval(p2)[0]
                        or any(near_duplicate(m,r) for m in (m1,m2)
                               for r in current.values() if r["id"] != uid)
                        or any(covered(interval(m),speech)<.35*(interval(m)[1]-interval(m)[0])
                               for m in (m1,m2))):
                    continue
                added = []
                for i,(m,p) in enumerate(items):
                    new_id = uid if i == 0 else "recovered-"+digest([uid,"split",i])[:24]
                    if i and new_id in current:
                        raise ValueError("Recovered occurrence identity collision")
                    evidence = {"case_id":w["id"],"moss_id":m["id"],"independent_id":p["id"],
                                "moss_interval":interval(m),"independent_interval":interval(p)}
                    current[new_id] = interpreted(row,new_id=new_id,observation=m,
                                                 origin=row,kind="repeated_occurrence_split",evidence=evidence)
                    added.append(new_id)
                    used_independent.add((w["id"],p["id"]))
                split_ids.add(uid)
                decisions.append({"kind":"split","native_id":uid,"interpreted_ids":added})
    for case in cases:
        w = case["window"]
        span = [w["start_sample"]/RATE,w["end_sample"]/RATE]
        caption_pairs = defaultdict(list)
        for reason in w["reasons"]:
            if reason["kind"] != "captioned_gap":
                continue
            cue_id = reason["cue_id"]
            if cue_id in retimed_drift_cues:
                continue
            cue = short.get(cue_id)
            if (cue is None or cue["interval"] != reason["interval"]
                    or not (track_block or {}).get("alignment_sha256")):
                raise ValueError("Caption gap window does not bind an admitted source cue")
            pair, rejected = _caption_observations(case, cue, span, speech, overlaps, sung, language)
            outcomes[cue_id] = {"status": "unresolved", "case_id": w["id"],
                                "reason": rejected or "occurrence_already_owned"}
            if pair is not None:
                m, independent = pair
                caption_pairs[m["id"]].append((cue_id, independent))
        for m in case["moss"]:
            iv = interval(m)
            if iv is None:
                continue
            claims = caption_pairs.get(m["id"], [])
            if len(claims) > 1:
                for cue_id, _ in claims:
                    outcomes[cue_id]["reason"] = "ambiguous_caption_owner"
                continue
            cue_id, p = claims[0] if claims else (None, paired(m,case["independent"],span,language))
            correspondence = "short_caption_acoustic_match" if cue_id is not None else "ordinary_segment_match"
            in_caption_gap = any(overlap(iv, c["interval"]) >= .5 * min(iv[1] - iv[0],
                                  c["interval"][1] - c["interval"][0]) for c in short.values())
            if p is None and any(n["kind"]=="overlap" and overlap(iv,n["interval"])>=.2
                                 for n in w["reasons"]):
                p=secondary_pair(m,case["moss"],case["independent"],span,language)
                correspondence="unique_exact_phrase_with_boundary_skew"
            if (p is None or (w["id"],p["id"]) in used_independent
                    or (cue_id is None and covered(iv,speech)<.5*(iv[1]-iv[0]))):
                continue
            if any(near_duplicate(m,r) or near_duplicate(p,r) for r in current.values()):
                continue
            # Avoid paraphrase/partial duplicate inside dominant speech:
            # independent lexical match plus overlap evidence, and a distinct
            # crop-local concurrent observation of existing native speech.
            active = [r for r in current.values() if overlap(iv,interval(r))>.15]
            if cue_id is not None and (active or any(overlap(interval(p), interval(r)) > .15 for r in current.values())):
                continue
            gap = any(n["kind"] == "gap" and overlap(iv, n["interval"]) >= .5 * (iv[1] - iv[0])
                      and ("cue_id" not in n or normalized(missed_by_id.get(n["cue_id"], ""))
                           == normalized(m["source_text"])) for n in w["reasons"])
            secondary = any(n["kind"]=="overlap" and overlap(iv,n["interval"])>=.2
                            for n in w["reasons"]) and covered(iv,overlaps)>=.2
            if active:
                # A candidate cannot simply replace a differently recognized
                # primary line. An inferred insertion is not an independent
                # native foreground anchor for another inferred insertion.
                # Native-origin timing corrections retain their origin.
                native_active = [
                    r for r in active if r["id"] in by_id or
                    any(uid in by_id for uid in
                        (r.get("source_lineage") or {}).get("native_occurrence_ids", []))
                ]
                secondary = secondary and any(
                    other["speaker_id"] != m["speaker_id"]
                    and overlap(interval(other),iv)>=.15
                    and any(near_duplicate(other,r) for r in native_active)
                    for other in case["moss"])
                if not secondary:
                    continue
            elif cue_id is None and (not gap or in_caption_gap or correspondence!="ordinary_segment_match"):
                continue
            new_id = "recovered-"+digest([w["id"],m["id"],normalized(m["source_text"]),
                                          iv])[:24]
            if new_id in current:
                raise ValueError("Recovered occurrence identity collision")
            evidence = {"case_id":w["id"],"moss_id":m["id"],"independent_id":p["id"],
                        "moss_interval":iv,"independent_interval":interval(p),
                        "correspondence":correspondence}
            if cue_id is not None:
                evidence.update(caption_cue_id=cue_id, caption_alignment_sha256=caption_alignment_sha256(track_block, cue_id))
                outcomes[cue_id] = {"status": "recovered", "case_id": w["id"], "event_id": new_id}
            # A source-shaped row with no invented native association.
            template = {"source_language":language,"source_unit_ids":[],
                        "recognized_turn_ids":[],"occurrence_span_ids":[],
                        "event_refs":[],"timing_gaps":[],"chunk_indices":[]}
            kind = "secondary_speech" if active else "uncovered_speech"
            current[new_id] = interpreted(template,new_id=new_id,observation=m,
                                          origin=None,kind=kind,evidence=evidence)
            used_independent.add((w["id"],p["id"]))
            decisions.append({"kind":kind,"interpreted_ids":[new_id]})
    rows = sorted(current.values(), key=lambda r:(interval(r) is None,
                   interval(r)[0] if interval(r) else 0,
                   # Retain native order for equal onsets; use ID for new rows.
                   next((i for i,x in enumerate(original) if x["id"]==r["id"]),len(original)),
                   r["id"]))
    return rows, decisions


def voice_target_profiles(recording, speech, music, singing, overlaps):
    """Separate acquisition eligibility from automatic attribution eligibility.

    Short turns and music-masked speech may provide advisory voice evidence,
    but never supply automatic reassignment targets or anchors. Do not combine
    disjoint native events into a presumed single-speaker recording.
    """
    duration = recording["native_dialogue"]["decoded_duration_s"]
    speech=union(speech,duration)
    music=union(music,duration)
    singing=union(singing,duration)
    overlaps=union(overlaps,duration)
    noise=union([*music,*singing,*overlaps],duration)
    conflicting=union([*singing,*overlaps],duration)
    profiles={}
    rows=recording["utterances"]
    for row in rows:
        iv=interval(row)
        if not iv or not 1.5<=iv[1]-iv[0]<=18:
            continue
        length=iv[1]-iv[0]
        fractions={"speech_fraction":covered(iv,speech)/length,
                   "music_fraction":covered(iv,music)/length,
                   "singing_fraction":covered(iv,singing)/length,
                   "overlap_fraction":covered(iv,overlaps)/length,
                   "contaminated_fraction":covered(iv,noise)/length}
        if (fractions["speech_fraction"]<.7 or covered(iv,conflicting)>.15*length
                or any(overlap(iv,interval(other))>.15 for other in rows if other["id"]!=row["id"])):
            continue
        profiles[row["id"]]={**fractions,"duration_s":length,
            "provisional_eligible":length>=4 and fractions["contaminated_fraction"]<=.15}
    return profiles


def voice_targets(recording, speech, music, singing, overlaps, *, maximum=96):
    """Bound acquisition across anonymous labels, prioritizing clean anchors."""
    profiles=voice_target_profiles(recording,speech,music,singing,overlaps)
    by_label=defaultdict(list)
    for row in recording["utterances"]:
        if row["id"] in profiles:
            by_label[row["speaker_id"]].append(row)
    def rank(row):
        profile=profiles[row["id"]]
        return (not profile["provisional_eligible"], profile["music_fraction"],
                -profile["duration_s"],row["id"])
    for items in by_label.values():
        items.sort(key=rank)
    result=[]
    for i in range(3):
        for label in sorted(by_label):
            if len(by_label[label])>i and len(result)<maximum:
                result.append(by_label[label][i])
    return result


def voice_advice(rows, vectors, *, provisional_ids):
    """Multi-observation, occurrence-level evidence, not global relabeling.

    Thresholds are intentionally conservative and uncalibrated. Independent
    cluster cohesion and competing native controls are required for provisional
    reassignment; otherwise retain evidence as advisory. Lexical recovery never
    depends on this channel.
    """
    by_id = {r["id"]:r for r in rows}
    if not set(vectors)<=set(by_id) or not set(provisional_ids)<=set(vectors):
        raise ValueError("Unknown voice observation or provisional eligibility")
    norms = {}
    size = None
    for uid,v in vectors.items():
        if (not isinstance(v,list) or not v or any(type(x) not in (int,float)
                    or not math.isfinite(x) for x in v)):
            raise ValueError("Invalid voice vector")
        size = size or len(v)
        norm = math.sqrt(sum(x*x for x in v))
        if len(v)!=size or not norm:
            raise ValueError("Invalid voice vector dimension/norm")
        norms[uid] = [x/norm for x in v]
    result = []
    for uid,v in norms.items():
        scores = defaultdict(list)
        label = by_id[uid]["speaker_id"]
        for other,u in norms.items():
            if other != uid and not overlap(interval(by_id[uid]),interval(by_id[other])):
                scores[by_id[other]["speaker_id"]].append((sum(a*b for a,b in zip(v,u)),other))
        own = sorted(scores.get(label,[]),reverse=True)
        alternatives = []
        for target, pairs in scores.items():
            if target == label or len(pairs)<2:
                continue
            pairs.sort(reverse=True)
            if pairs[1][0]>=.62:
                alternatives.append((target,pairs[:2]))
        if len(alternatives)==1:
            target,pairs = alternatives[0]
            def coherence(pair):
                return sum(a*b for a,b in zip(norms[pair[0][1]],norms[pair[1][1]]))
            candidate_cohesion=coherence(pairs)
            native_cohesion=coherence(own[:2]) if len(own)>=2 else None
            # A plausible fragmented singleton lacks negative native controls:
            # report it, but do not auto-equate a whole anonymous label.
            eligibility={uid,*(pair[1] for pair in pairs),*(pair[1] for pair in own[:2])}
            provisional=(eligibility<=set(provisional_ids)
                         and candidate_cohesion>=.62 and len(own)>=2 and own[0][0]<=.40
                         and native_cohesion>=.62
                         and not overlap(interval(by_id[pairs[0][1]]),interval(by_id[pairs[1][1]]))
                         and not overlap(interval(by_id[own[0][1]]),interval(by_id[own[1][1]])))
            result.append({"occurrence_id":uid,"native_label":label,"candidate_label":target,
                           "support":[list(p) for p in pairs],"native_controls":[list(p) for p in own[:2]],
                           "candidate_anchor_cohesion":candidate_cohesion,
                           "native_anchor_cohesion":native_cohesion,
                           "all_observations_provisional_eligible":eligibility<=set(provisional_ids),
                           "status":"provisional_candidate" if provisional else "advisory_uncalibrated"})
    return result


def apply_voice_advice(recording, rows, advice):
    """Apply only nonconflicting occurrence-local, multi-anchor proposals.

    The effective label is still anonymous, provisional and uncalibrated.
    Never use a changed observation as an anchor or propagate a global alias.
    """
    native={r["id"]:r for r in recording["utterances"]}
    current={r["id"]:deepcopy(r) for r in rows}
    proposed={a["occurrence_id"] for a in advice}
    decisions=[]
    for item in advice:
        uid=item["occurrence_id"]
        if item["status"]!="provisional_candidate":
            continue
        anchors={pair[1] for pair in item["support"]+item["native_controls"]}
        if (uid not in current or current[uid]!=native[uid] or anchors&proposed
                or any(a not in current or current[a]!=native[a] for a in anchors)):
            continue
        row=current[uid]
        # Existing simultaneous speech attributed to the candidate label is
        # contradictory, not a reason to suppress one of the voices.
        if any(other["id"]!=uid and other["speaker_id"]==item["candidate_label"]
                and overlap(interval(row),interval(other))>.1 for other in current.values()):
            continue
        row["speaker_id"]=item["candidate_label"]
        row["source_lineage"]={"policy":POLICY,"kind":"provisional_speaker_reassignment",
            "native_occurrence_ids":[uid],"native_interval":interval(native[uid]),
            "native_speaker_id":native[uid]["speaker_id"],"evidence":deepcopy(item),
            "timing_status":"unchanged_native_segment",
            "speaker_status":"provisional_multi_anchor_uncalibrated"}
        decisions.append({"kind":"speaker_reassignment","native_id":uid,"interpreted_ids":[uid]})
    return [current[r["id"]] for r in rows],decisions

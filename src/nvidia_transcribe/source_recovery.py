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
import re
import unicodedata

POLICY = "source-recovery/v1"
RATE = 16000
MAX_WINDOWS = 12
MAX_SECONDS = 180
MAX_WINDOW_S = 24
LEXICAL_POLICY = "bounded-lexical-challenge/v1"
MAX_LEXICAL_WINDOWS = 3
MAX_LEXICAL_VISUAL = 2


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


def lexical_key(text):
    # Preserve word boundaries in scripts using whitespace. Ignore only
    # punctuation/case; never equate "now here" with "nowhere".
    return tuple(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def localized_variant(a, b):
    x, y = normalized(a), normalized(b)
    if not (6 <= min(len(x), len(y)) <= max(len(x), len(y)) <= 120
            and lexical_key(a) != lexical_key(b)):
        return False
    # Uncalibrated nomination / admission guard, not semantic equivalence.
    match = SequenceMatcher(None, x, y, autojunk=False)
    return (match.ratio() >= .75
            and sum(block.size for block in match.get_matching_blocks()) >= 5
            and sum(tag != "equal" for tag, *_ in match.get_opcodes()) == 1)


def lexical_nominations(rows, speech, overlaps):
    """Cheap local near-variant signal; not an ASR confidence estimate.

    Compare at most twelve preceding events. A genuine variation may be
    correct, so the signal buys investigation only, not replacement.
    """
    result = {}
    for i, row in enumerate(rows):
        iv = interval(row)
        if not iv or not 1 <= iv[1]-iv[0] <= 12:
            continue
        if covered(iv, speech) < .7*(iv[1]-iv[0]) or covered(iv, overlaps) > .15:
            continue
        for prior in rows[max(0, i-12):i]:
            pv = interval(prior)
            if (not pv or not 1 <= pv[1]-pv[0] <= 12 or pv[1] > iv[0]
                    or iv[0]-pv[1] > 90
                    or covered(pv, speech) < .7*(pv[1]-pv[0])
                    or covered(pv, overlaps) > .15
                    or not localized_variant(prior["source_text"], row["source_text"])):
                continue
            for target, span in ((prior, pv), (row, iv)):
                uid = target["id"]
                result[uid] = ("lexical", *span, [uid], len(normalized(target["source_text"])))
    return list(result.values())


def windows(recording, report, overlaps, speech):
    """Rank separately by cause, share budget across causes, retain deferred work.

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
                proposals.append(("gap", s, e, [], score))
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
    proposals.extend(lexical_nominations(rows, speech, overlaps))
    buckets = defaultdict(list)
    deferred = []
    for kind, s, e, ids, score in proposals:
        if e-s > MAX_WINDOW_S-2:
            # Do not discard long overlap/activity: bound each nomination.
            # Timing is occurrence atomic and was bounded above.
            cursor = s
            while cursor < e:
                end = min(e, cursor+MAX_WINDOW_S-2)
                buckets[kind].append((kind, cursor, end, ids, end-cursor))
                cursor = end
        else:
            # Short gaps compete with each other, not with long detector spans.
            # Keep the same total budget and the original gap evidence type.
            bucket = "short_gap" if kind=="gap" and e-s<=1.5 else kind
            buckets[bucket].append((kind, s, e, ids, score))
    for items in buckets.values():
        items.sort(key=lambda x: (-x[4], x[1], x[2], x[3]))
    selected = []
    used = 0
    lexical_windows = 0
    # Deduplicate overlapping nominations without dropping their reasons.
    while any(buckets.values()):
        for bucket in ("overlap", "timing", "short_gap", "gap", "lexical"):
            if not buckets[bucket]:
                continue
            kind, s, e, ids, _ = buckets[bucket].pop(0)
            lo = max(0, round((s-1)*RATE))
            hi = min(round(duration*RATE), round((e+1)*RATE))
            reason = {"kind":kind, "interval":[s,e], "native_ids":ids}
            existing = next((w for w in selected if
                w["start_sample"] <= round(s*RATE) and w["end_sample"] >= round(e*RATE)), None)
            if existing is not None:
                if reason not in existing["reasons"]:
                    existing["reasons"].append(reason)
            elif (len(selected) < MAX_WINDOWS and used+hi-lo <= MAX_SECONDS*RATE
                  and (kind != "lexical" or lexical_windows < MAX_LEXICAL_WINDOWS)):
                lexical_windows += int(kind == "lexical")
                selected.append({"start_sample":lo, "end_sample":hi, "reasons":[reason]})
                used += hi-lo
            else:
                deferred.append(reason)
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


def reconcile(recording, cases, speech, overlaps):
    """Admit only corroborated insertions and repeated-occurrence splits.

    No deletion/retiming of unrelated native rows. A split preserves one original
    ID plus stable derived IDs, and exact original observation remains in ledger.
    All rejected hypotheses are retained in case receipts, not silently dropped.
    """
    duration = recording["native_dialogue"]["decoded_duration_s"]
    speech, overlaps = union(speech,duration), union(overlaps,duration)
    original = recording["utterances"]
    by_id = {r["id"]:r for r in original}
    current = deepcopy(by_id)
    decisions = []
    language = recording["source_language"]
    # First handle atomic splits; never interpret one original row twice.
    split_ids = set()
    used_independent = set()
    for case in cases:
        w = case["window"]
        span = [w["start_sample"]/RATE,w["end_sample"]/RATE]
        mixed = case["moss"]
        independent = case["independent"]
        matches = [(m,paired(m,independent,span,language)) for m in mixed]
        for reason in w["reasons"]:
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
        for m in case["moss"]:
            p = paired(m,case["independent"],span,language)
            correspondence="ordinary_segment_match"
            iv = interval(m)
            if iv is None:
                continue
            if p is None and any(n["kind"]=="overlap" and overlap(iv,n["interval"])>=.2
                                 for n in w["reasons"]):
                p=secondary_pair(m,case["moss"],case["independent"],span,language)
                correspondence="unique_exact_phrase_with_boundary_skew"
            if (p is None or (w["id"],p["id"]) in used_independent
                    or covered(iv,speech)<.5*(iv[1]-iv[0])):
                continue
            if any(near_duplicate(m,r) or near_duplicate(p,r) for r in current.values()):
                continue
            # Avoid paraphrase/partial duplicate inside dominant speech:
            # independent lexical match plus overlap evidence, and a distinct
            # crop-local concurrent observation of existing native speech.
            active = [r for r in current.values() if overlap(iv,interval(r))>.15]
            gap = any(n["kind"]=="gap" and overlap(iv,n["interval"])>=.5*(iv[1]-iv[0])
                      for n in w["reasons"])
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
            elif not gap or correspondence!="ordinary_segment_match":
                continue
            new_id = "recovered-"+digest([w["id"],m["id"],normalized(m["source_text"]),
                                          iv])[:24]
            if new_id in current:
                raise ValueError("Recovered occurrence identity collision")
            evidence = {"case_id":w["id"],"moss_id":m["id"],"independent_id":p["id"],
                        "moss_interval":iv,"independent_interval":interval(p),
                        "correspondence":correspondence}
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


def lexical_challenges(recording, rows, cases, speech, overlaps, music=(), singing=(), *, audit=None):
    """Find occurrence-local alternatives in the existing bounded crops.

    A native event must be unchanged and isolated. A qualifying independent
    observation must span the whole event, not just match a substring. Every
    fully covering crop must agree; partial or conflicting segments abstain.
    A missing same-model lexical observation is not silence and does not by
    itself corroborate a challenger.
    """
    duration = recording["native_dialogue"]["decoded_duration_s"]
    speech = union(speech, duration)
    noise = union([*overlaps, *singing], duration)
    music = union(music, duration)
    current = {r["id"]: r for r in rows}
    language = recording["source_language"]
    result = []
    for native in recording["utterances"]:
        uid = native["id"]
        iv = interval(native)
        if (not iv or current.get(uid) != native or not 1 <= iv[1]-iv[0] <= 12
                or covered(iv, speech) < .8*(iv[1]-iv[0])
                or covered(iv, noise) > .15*(iv[1]-iv[0])
                or any(r["id"] != uid and overlap(iv, interval(r)) > .1 for r in rows)):
            continue
        evidence = []
        blocked = False
        considered = []
        reason = None
        for case in cases:
            w = case["window"]
            span = [w["start_sample"]/RATE, w["end_sample"]/RATE]
            if not span[0] <= iv[0] < iv[1] <= span[1]:
                continue
            considered.append(w["id"])
            def associated(items):
                return [r for r in items if overlap(iv, interval(r)) > .1]
            def full(r):
                v = interval(r)
                return (v is not None and span[0] <= v[0] < v[1] <= span[1]
                        and max(abs(v[0]-iv[0]), abs(v[1]-iv[1])) <= .65
                        and overlap(v, iv) >= .8*max(v[1]-v[0], iv[1]-iv[0]))
            other, moss = associated(case["independent"]), associated(case["moss"])
            disposition = (case.get("moss_disposition") or {}).get("status")
            if (disposition not in ("lexical_observations", "no_lexical_observations")
                    or len(other) != 1 or not full(other[0]) or len(moss) > 1
                    or case.get("invalid_moss") or case.get("invalid_independent")):
                reason = "unusable_or_nonunique_full_occurrence"
                blocked = True
                break
            p = other[0]
            if (any(type(p.get(k)) not in (int,float) or not math.isfinite(p[k])
                    for k in ("no_speech_prob","avg_logprob"))
                    or not 0 <= p["no_speech_prob"] <= .35 or p["avg_logprob"] < -.8
                    or not looks_source(p["source_text"], language)
                    or not localized_variant(native["source_text"], p["source_text"])
                    or (moss and (not full(moss[0]) or
                                  lexical_key(moss[0]["source_text"]) != lexical_key(p["source_text"])))):
                reason = "no_supported_localized_alternative_or_acoustic_conflict"
                blocked = True
                break
            # No use of the crop speaker tag to revise recording identity.
            evidence.append({"case_id": w["id"], "independent": deepcopy(p),
                             "moss": deepcopy(moss[0]) if moss else None})
        if blocked or not evidence:
            if audit is not None and considered:
                audit.append({"native_id":uid,"case_ids":considered,"status":reason or "no_observation"})
            continue
        keys = {lexical_key(e["independent"]["source_text"]) for e in evidence}
        if len(keys) != 1:
            if audit is not None:
                audit.append({"native_id":uid,"case_ids":considered,"status":"cross_crop_conflict"})
            continue
        # Select actual text from a matching acoustic observation; never
        # synthesize wording by splicing fragments or normalizing spelling.
        supported = next((e["moss"] for e in evidence if e["moss"] is not None), None)
        if supported is None and covered(iv, music) > .15*(iv[1]-iv[0]):
            if audit is not None:
                audit.append({"native_id":uid,"case_ids":considered,"status":"masked_single_acoustic"})
            continue
        alternative = (supported or evidence[0]["independent"])["source_text"]
        result.append({"native_id": uid, "source_text": alternative,
                       "acoustic_pair": supported is not None, "evidence": evidence})
        if audit is not None:
            audit.append({"native_id":uid,"case_ids":considered,
                          "status":"paired_alternative" if supported is not None else "single_acoustic_alternative"})
    return result


def caption_corroborates(recording, challenge, receipt):
    """Conservative full-literal corroboration of an independent acoustic alternative.

    Missing / delayed / ambiguous captions are not negative speech evidence.
    Requested seeks do not establish measured PTS, speaker or word times.
    """
    from nvidia_transcribe.caption_context import CAPTION_FOCUS, CAPTION_QUESTION
    from nvidia_transcribe.review_execution import visual_digest
    uid = challenge["native_id"]
    native = next(r for r in recording["utterances"] if r["id"] == uid)
    iv = interval(native)
    provider = receipt.get("provider") or {}
    request = receipt.get("request") or {}
    stream = receipt.get("visual_stream") or {}
    if (receipt.get("status") != "observed" or receipt.get("kind") != "visual"
            or receipt.get("focus") != CAPTION_FOCUS or receipt.get("target_id") != uid
            or request != {"kind":"visual", "reference_id":uid,
                           "question":CAPTION_QUESTION, "focus":CAPTION_FOCUS}
            or provider.get("media_sha256") != recording["source"]["content_sha256"]
            or provider.get("source_language") != recording["source_language"]
            or provider.get("duration_s") != recording["native_dialogue"]["decoded_duration_s"]
            or not provider.get("visual_resource") or stream.get("selector") != "0:V:0"
            or type(stream.get("container_index")) is not int
            or receipt.get("observation_sha256") != visual_digest(receipt)):
        return False
    frames = receipt.get("frames", [])
    limit = provider.get("max_frames")
    if type(limit) is not int or not 3 <= limit <= 8 or not 1 <= len(frames) <= limit:
        return False
    by_frame = {f["id"]: f for f in frames}
    if len(by_frame) != len(frames):
        return False
    if any(type(f.get("requested_seek_s")) not in (int, float)
           or not math.isfinite(f["requested_seek_s"])
           or not 0 <= f["requested_seek_s"] <= provider["duration_s"]
           or not isinstance(f.get("sha256"), str)
           or not re.fullmatch(r"[a-f0-9]{64}", f["sha256"]) for f in frames):
        return False
    absent = set(receipt.get("caption_absent_frame_ids", []))
    key = lexical_key(challenge["source_text"])
    support = set()
    for literal in receipt.get("visible_text", []):
        if literal.get("text_kind") != "dialogue_caption":
            continue
        ids = literal.get("frame_ids", [])
        if not ids or not set(ids) <= set(by_frame):
            return False
        inside = [fid for fid in ids if iv[0] <= by_frame[fid]["requested_seek_s"] <= iv[1]]
        if not inside:
            continue
        if (literal.get("source_language_match") is not True or literal.get("uncertainty") != ""
                or literal.get("related_occurrence_ids") != [uid]
                or literal.get("reference_occurrence_id") != uid
                or literal.get("frame_sha256") != [by_frame[fid]["sha256"] for fid in ids]
                or not isinstance(literal.get("literal_text"), str)
                or lexical_key(literal["literal_text"]) != key
                or absent.intersection(inside)):
            return False
        support.update(inside)
    return (len({by_frame[f]["sha256"] for f in support}) >= 2
            and len({by_frame[f]["requested_seek_s"] for f in support}) >= 2)


def apply_lexical(recording, rows, challenges, visual_receipts):
    """Add a single authenticated lexical decision, retaining native geometry."""
    native = {r["id"]: r for r in recording["utterances"]}
    current = {r["id"]: deepcopy(r) for r in rows}
    decisions = []
    for challenge in challenges:
        uid = challenge["native_id"]
        if current.get(uid) != native.get(uid):
            continue
        receipt = visual_receipts.get(uid)
        acoustic = challenge["acoustic_pair"]
        if not acoustic and (not receipt or not caption_corroborates(recording, challenge, receipt)):
            continue
        row = current[uid]
        row["source_text"] = challenge["source_text"]
        row["source_lineage"] = {"policy": POLICY, "kind": "corroborated_lexical_correction",
            "native_occurrence_ids": [uid], "native_interval": interval(native[uid]),
            "native_speaker_id": native[uid]["speaker_id"],
            "evidence": {"lexical_policy": LEXICAL_POLICY, "challenge_sha256": digest(challenge),
                         "support": "acoustic_pair" if acoustic else "independent_acoustic_and_caption",
                         **({} if acoustic else {"visual_sha256": receipt["observation_sha256"]})},
            "timing_status": "unchanged_native_segment", "speaker_status": "native_label_unverified"}
        decisions.append({"kind":"lexical_correction","native_id":uid,"interpreted_ids":[uid]})
    return [current[r["id"]] for r in rows], decisions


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

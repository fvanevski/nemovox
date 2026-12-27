"""Recording-bound caption routing hints, never source or identity authority."""
from __future__ import annotations

from copy import deepcopy
import re
import unicodedata
import math

from nvidia_transcribe.review_execution import visual_digest

CAPTION_QUESTION = "Read the source-language dialogue captions in the referenced occurrence."
CAPTION_FOCUS = "caption"


def caption_question_mismatch(kind, focus, question):
    """Bind the reserved question bidirectionally to caption focus.

    Reject the reserved literal even with copied trailing instructions in
    another focus. This is a protocol check, not an arbitrary semantic intent
    classifier. ``normalized_evidence_request`` decides which mismatches are
    unambiguous; no intent is ever inferred from the nomination's reason.
    """
    if not isinstance(question, str):
        return False
    if focus == CAPTION_FOCUS:
        return kind != "visual" or question != CAPTION_QUESTION
    reserved = " ".join(CAPTION_QUESTION.casefold().split()).rstrip(".")
    return reserved in " ".join(question.casefold().split())


def normalized_evidence_request(request):
    """Correct only a contradiction whose intent the request itself settles.

    Returns None when nothing unambiguous applies. The referenced occurrence
    and the modality are never changed.
    """
    kind, focus, question = request["kind"], request["focus"], request["question"]
    fixed = dict(request)
    if kind == "visual" and focus == CAPTION_FOCUS:
        # Caption focus has exactly one admissible question.
        fixed["question"] = CAPTION_QUESTION
    elif kind == "visual" and " ".join(question.casefold().split()).rstrip(".") == (
            " ".join(CAPTION_QUESTION.casefold().split()).rstrip(".")):
        # Exactly the reserved question. With anything added it may be a
        # genuinely mixed request, which is not guessed at.
        fixed["focus"], fixed["question"] = CAPTION_FOCUS, CAPTION_QUESTION
    elif kind == "acoustic" and focus == "speech_activity":
        fixed["focus"] = "none"
    elif kind == "none" and not request["reference_id"] and not question:
        fixed["focus"] = "none"
    # The reason is diagnostic; its length does not decide the request.
    fixed["reason"] = request["reason"].strip()[:500]
    return fixed if fixed != request else None


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _sha(value):
    return (isinstance(value,str) and len(value)==64
            and all(c in "0123456789abcdef" for c in value))


def frame_observations(receipts, source, stream):
    """Project actual requested frames; absence is never an interval inference.

    The full acquisition receipt retains literal text, associations and model
    provenance. This projection deliberately carries no translated text or
    invented geometry. Contradictory evidence is explicitly unknown.
    """
    if type(stream) is not int or not _sha(source.get("content_sha256")):
        return []
    result=[]
    for receipt in receipts:
        if (receipt.get("kind")!="visual" or receipt.get("status")!="observed"
                or (receipt.get("provider") or {}).get("media_sha256")!=source["content_sha256"]
                or receipt.get("visual_stream")!={"selector":"0:V:0","container_index":stream}
                or not _sha(receipt.get("observation_sha256"))
                or visual_digest(receipt)!=receipt["observation_sha256"]):
            continue
        absent=set(receipt.get("caption_absent_frame_ids",[]))
        for frame in receipt.get("frames",[]):
            fid=frame.get("id")
            seek=frame.get("requested_seek_s")
            if not _sha(frame.get("sha256")) or not _number(seek) or not 0<=seek<=source["duration_s"]:
                continue
            visible=[v for v in receipt.get("visible_text",[])
                     if fid in v.get("frame_ids",[]) and v.get("text_kind")=="dialogue_caption"]
            present=sorted({v["caption_id"] for v in visible if v.get("source_language_match") is True})
            # A dialogue caption of uncertain language also defeats a negative.
            conflict=bool(fid in absent and visible)
            status=("unknown" if conflict else "present" if present else
                    "absent" if fid in absent else "unknown")
            if status=="unknown" and not conflict:
                continue
            fact={"time_s":seek,"frame_sha256":frame["sha256"],
                  "evidence_sha256":receipt["observation_sha256"],
                  "video_stream_index":stream,"status":status,
                  "caption_ids":present,"contradictory":conflict,
                  "source_language":receipt["provider"].get("source_language") or "unknown"}
            if fact not in result:
                result.append(fact)
    return result


def admit_frame_observations(doc):
    """Validate optional shared observation facts, not their semantic truth."""
    facts=doc.get("caption_frame_observations",[])
    if not isinstance(facts,list):
        raise ValueError("Invalid caption frame observations")
    for item in facts:
        if (not isinstance(item,dict) or set(item)!={"time_s","frame_sha256","evidence_sha256",
                "video_stream_index","status","caption_ids","contradictory","source_language"}
                or not _number(item["time_s"]) or not 0<=item["time_s"]<=doc["duration_s"]
                or not _sha(item["frame_sha256"]) or not _sha(item["evidence_sha256"])
                or type(item["video_stream_index"]) is not int
                or item["video_stream_index"]!=doc.get("video_stream_index")
                or item["status"] not in ("present","absent","unknown")
                or type(item["contradictory"]) is not bool
                or not isinstance(item["source_language"],str) or not item["source_language"].strip()
                or not isinstance(item["caption_ids"],list)
                or any(not isinstance(v,str) or not v.startswith("visible-") for v in item["caption_ids"])
                or item["status"]=="present" and not item["caption_ids"]
                or item["status"]=="absent" and (item["caption_ids"] or item["contradictory"])
                or item["contradictory"] and item["status"]!="unknown"):
            raise ValueError("Invalid caption frame observation")
    return facts


def static_context(doc):
    """Bind static routing inputs, excluding observations generated by this run."""
    if doc is None:
        return None
    return {k:deepcopy(v) for k,v in doc.items() if k!="caption_frame_observations"}


def routing_context(doc, receipts, source, targets):
    """Bounded frame/interval routing facts; sparse empty samples imply unknown."""
    if doc is None:
        return None
    facts=frame_observations(receipts,source,doc.get("video_stream_index"))
    samples=doc.get("samples",[])
    regions=[]
    for sample in samples:
        for region in sample["caption_candidates"]:
            if region not in regions:
                regions.append(region)
    result={"video_status":doc.get("status","unknown"),
            "sample_count":len(samples),
            "candidate_sample_count":sum(bool(s["caption_candidates"]) for s in samples),
            "candidate_regions":regions[:8],
            "candidate_regions_are_unconfirmed":True,
            "prior_present_frames":sum(f["status"]=="present" for f in facts),
            "prior_absent_frames":sum(f["status"]=="absent" for f in facts),
            "occurrences":[]}
    # Routing preference, not an absence claim. One or more actual negative
    # frame observations plus no positive/conflicting evidence or sampled
    # candidates may reduce the expected value of another caption-only query.
    result["caption_query_guidance"]=(
        "low_observed_yield" if result["candidate_sample_count"]==0
        and result["prior_absent_frames"]>=3 and not result["prior_present_frames"]
        and not any(f["contradictory"] for f in facts)
        and not any(o["status"]=="present" for o in doc.get("caption_observations",[]))
        else "inspect_if_material")
    from nvidia_transcribe.presentation import recurring_at
    for target in targets:
        start,end=target.get("start"),target.get("end")
        status="unknown"
        points=[]
        intervals=[]
        if _number(start) and _number(end) and start<end:
            points=[f for f in facts if start<=f["time_s"]<=end]
            intervals=[o for o in doc.get("caption_observations",[])
                       if o["interval_s"][0]<end and o["interval_s"][1]>start]
            positive_frames=[f for f in points if f["status"]=="present"]
            negative_frames=[f for f in points if f["status"]=="absent"]
            positive=bool(positive_frames) or any(o["status"]=="present" for o in intervals)
            negative=bool(negative_frames)
            interval_absent=any(o["status"]=="absent" and o["interval_s"][0]<=start
                                and o["interval_s"][1]>=end for o in intervals)
            conflict=(any(f["contradictory"] for f in points)
                      or positive and interval_absent
                      or any(o["status"]=="absent" and o["interval_s"][0]<=f["time_s"]<=o["interval_s"][1]
                             for f in positive_frames for o in intervals)
                      or any(o["status"]=="present" and o["interval_s"][0]<=f["time_s"]<=o["interval_s"][1]
                             for f in negative_frames for o in intervals)
                      or any(p["time_s"]==n["time_s"] for p in positive_frames for n in negative_frames))
            if conflict:
                status="conflicting"
            elif positive_frames and negative:
                status="intermittent_at_observed_frames"
            elif positive:
                status="present_in_observed_interval"
            elif interval_absent and all(o["status"]=="absent" for o in intervals):
                status="supported_interval_absence"
            elif negative:
                status="absent_at_observed_frames"
        result["occurrences"].append({"id":target["utterance_id"],"status":status,
             "frame_evidence":points[-8:],
             "interval_evidence":[{"status":o["status"],"interval_s":o["interval_s"],
                                   "evidence_sha256":o["evidence_sha256"]} for o in intervals[-8:]]})
        if _number(start) and _number(end) and start<end and recurring_at(doc,start,end):
            # A detector hint worth a caption read, not a confirmation.
            result["occurrences"][-1]["recurring_text_like_box"]=True
    return result


def merge_frame_observations(doc, receipts, source):
    """Share frame facts with renderer/source assessment, without new acquisition."""
    if doc is None:
        return None
    result=deepcopy(doc)
    facts=list(result.get("caption_frame_observations",[]))
    for fact in frame_observations(receipts,source,result.get("video_stream_index")):
        if fact not in facts:
            facts.append(fact)
    if facts:
        result["caption_frame_observations"]=facts
    return result


_LATIN_TARGETS = frozenset({"en", "fr", "de", "es", "it", "pt", "nl"})
_REDACTED = "[…]"
_LANGUAGE_NAMES = {"en": "english", "fr": "french", "de": "german", "es": "spanish",
                   "it": "italian", "pt": "portuguese", "nl": "dutch"}


def _language_bases(value):
    """Base codes of a possibly compound label such as 'en+zh' or 'en, zh'."""
    parts = re.split(r"[+,/;&|\s]+|\band\b", str(value or "").casefold().replace("_", "-"))
    return {p.split("-")[0] for p in parts if p.split("-")[0]}


def _latin_only(line):
    letters = [c for c in line if c.isalpha()]
    return bool(letters) and all("LATIN" in unicodedata.name(c, "") for c in letters)


def _strip_target(literal, target):
    """Split a mixed-language reading: keep lines not written in the target script.

    Returns (kept_text, withheld_lines); kept_text is None when the target
    script cannot be separated deterministically (the whole item is withheld).
    """
    if target not in _LATIN_TARGETS:
        return None, [literal]
    kept, withheld = [], []
    for line in str(literal).splitlines():
        if not line.strip():
            continue
        if _latin_only(line):
            withheld.append(line.strip())
            continue
        latin = re.findall(r"[A-Za-z\u00c0-\u024f][A-Za-z\u00c0-\u024f'\u2019\-]*(?:[ ,.!?]+[A-Za-z\u00c0-\u024f'\u2019\-]+)*[.!?,]*", line)
        rest = line
        for run in latin:
            rest = rest.replace(run, " ")
        withheld.extend(r.strip() for r in latin if r.strip())
        if any(c.isalpha() for c in rest):
            kept.append(" ".join(rest.split()))
    return ("\n".join(kept) or None), withheld


def _fragments(lines):
    out = set()
    for line in lines:
        norm = " ".join(line.split())
        if len(norm) >= 4:
            out.add(norm)
        # Partial quotes: every contiguous run of at least two words (8+ chars)
        # inside a clause. Over-redaction only affects advisory descriptions.
        for piece in re.split(r"[,.!?;:\u2014\u2026]+", norm):
            words = piece.strip(" '\"\u2018\u2019\u201c\u201d").split()
            for i in range(len(words)):
                for j in range(i + 2, len(words) + 1):
                    window = " ".join(words[i:j])
                    if len(window) >= 8:
                        out.add(window)
    return sorted(out, key=len, reverse=True)


def _redact(value, fragments, target):
    """Remove quotes of withheld text and sentences that describe target-language writing."""
    if not isinstance(value, str) or not value:
        return value, 0
    flat, count = " ".join(value.split()), 0
    for frag in fragments:
        flat, n = re.subn(re.escape(frag), _REDACTED, flat, flags=re.IGNORECASE)
        count += n
    name = _LANGUAGE_NAMES.get(target)
    if name:
        marker = re.compile(r"\b(" + name + r"|latin[- ](?:script|letters|alphabet|characters)"
                            r"|bilingual|dual[- ]language|parallel translation)\b", re.IGNORECASE)
        sentences = re.split(r"(?<=[.!?;])\s+", flat)
        kept = [x for x in sentences if not marker.search(x)]
        if len(kept) != len(sentences):
            count += len(sentences) - len(kept)
            flat = " ".join(kept)
    return (flat if count else value), count


def withhold_target_text(observation, target_language):
    """Model-facing projection: withhold visible text in the translation target language.

    Burned-in target-language subtitles are an editorial translation, not source
    evidence; exposing them would let a reference translation steer generation.
    Pure target-language readings are dropped; mixed readings (for example one
    bilingual subtitle block labelled 'en+zh') keep only the non-target lines; and
    in free-text descriptions, quotes of withheld text and sentences describing
    target-language writing are removed. The model-facing copy carries no count
    or marker of what was withheld; the private receipt keeps every reading. A
    paraphrase that names no language is not detectable and is not claimed.
    """
    target = next(iter(_language_bases(target_language)), "")
    texts = observation.get("visible_text")
    if not target:
        return observation
    if not isinstance(texts, list):
        texts = []
    kept, withheld, dropped = [], [], 0
    for item in texts:
        bases = _language_bases(item.get("language"))
        if target not in bases:
            kept.append(item)
            continue
        # Labels are model-reported; a reading labelled only with the target
        # language may still contain a source line, so split every such reading.
        text, lines = _strip_target(item.get("literal_text", ""), target)
        withheld.extend(lines)
        if text is None:
            dropped += 1
        else:
            kept.append({**item, "literal_text": text,
                         "language": ",".join(sorted(bases - {target})) or "unknown"})
    fragments = _fragments(withheld)
    for i, item in enumerate(kept):
        note, n = _redact(item.get("uncertainty"), fragments, target)
        if n:
            kept[i] = {**item, "uncertainty": note}
            withheld = withheld or [""]
    observations = []
    for obs in observation.get("observations", []) or []:
        new = dict(obs)
        for key in ("description", "interpretation", "uncertainty"):
            new[key], _ = _redact(obs.get(key), fragments, target)
            if key not in obs:
                new.pop(key, None)
        observations.append(new)
    # No counts or markers: the model-facing copy does not reveal that
    # target-language text existed. The private receipt keeps every reading.
    if not withheld and observations == list(observation.get("observations", []) or []):
        return observation
    out = {**observation, "visible_text": kept} if "visible_text" in observation else dict(observation)
    if "observations" in observation:
        out["observations"] = observations
    return out

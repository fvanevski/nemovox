"""Read-only uncovered caption points from existing review observations.

A caption can outlast speech, be misclassified, or span a timing gap.
These are investigation targets, not evidence of missing speech or authority
to change an occurrence. No provider, model or renderer is invoked here.
"""
import math
import re

from nvidia_transcribe.adaptive_admission import decision, requested
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_execution import visual_digest

_SHA = re.compile(r"[a-f0-9]{64}")

def _observed(receipt):
    return (isinstance(receipt,dict) and receipt.get("status")=="observed"
            and receipt.get("kind")=="visual"
            and receipt.get("observation_sha256")==visual_digest(receipt)
            and isinstance((receipt.get("provider") or {}).get("media_sha256"),str)
            and _SHA.fullmatch(receipt["provider"]["media_sha256"]))


def _caption_frames(cap, obs, frames):
    ids=cap.get("frame_ids",[])
    if (not ids or len(ids)!=len(set(ids)) or any(i not in frames for i in ids)
            or cap.get("frame_sha256")!=[frames[i].get("sha256") for i in ids]
            or any(not isinstance(frames[i].get("sha256"),str)
                   or not _SHA.fullmatch(frames[i]["sha256"]) for i in ids)
            or set(ids).intersection(obs.get("caption_absent_frame_ids",[]))
            or cap.get("caption_id")!="visible-"+digest({"media":obs["provider"]["media_sha256"],
                     "record":{k:v for k,v in cap.items() if k!="caption_id"}})):
        return []
    return [frames[i] for i in ids]


def gap_advisories(rows,receipts):
    """Observed caption points outside known timed owners: advice, never insertion."""
    bounds=[]
    for row in rows:
        a,b=row.get("source_start"),row.get("source_end")
        if not (type(a) in (int,float) and type(b) in (int,float)
                and math.isfinite(a) and math.isfinite(b) and 0<=a<b):
            return []
        bounds.append((a,b))
    # A contradictory classification or literal at the same observed frame
    # must not produce a confident advisory. No inference across frames.
    classifications={}
    for obs in receipts:
        if not _observed(obs): continue
        frames={f.get("id"):f for f in obs.get("frames",[])}
        for cap in obs.get("visible_text",[]):
            for f in _caption_frames(cap,obs,frames):
                key=(obs["provider"]["media_sha256"],f["sha256"],f["requested_seek_s"])
                classifications.setdefault(key,set()).add((cap.get("text_kind"),cap.get("literal_text"),cap.get("uncertainty")))
        for fid in obs.get("caption_absent_frame_ids",[]):
            f=frames.get(fid)
            if f is not None:
                key=(obs["provider"]["media_sha256"],f["sha256"],f["requested_seek_s"])
                classifications.setdefault(key,set()).add(("absent",None,None))
    result=[]; seen=set()
    for obs in receipts:
        if not _observed(obs):
            continue
        frames={f.get("id"):f for f in obs.get("frames",[])}
        if len(frames)!=len(obs.get("frames",[])):
            continue
        for cap in obs.get("visible_text",[]):
            if (cap.get("text_kind")!="dialogue_caption" or cap.get("source_language_match") is not True
                    or cap.get("uncertainty")!="" or cap.get("related_occurrence_ids")!=[]):
                continue
            for f in _caption_frames(cap,obs,frames):
                t=f.get("requested_seek_s")
                if (type(t) not in (float,int) or not math.isfinite(t) or t<0
                        or any(a-.15<=t<=b+.15 for a,b in bounds)):
                    continue
                key=(obs["provider"]["media_sha256"],f["sha256"],t)
                if key in seen or len(classifications.get(key,set()))!=1: continue
                seen.add(key)
                result.append({"caption_id":cap["caption_id"],"literal_text":cap["literal_text"],
                    "requested_seek_s":t,"frame_sha256":f["sha256"],"observation_sha256":obs["observation_sha256"],
                    "status":"advisory_uncovered_caption_frame","speech_status":"unverified",
                    "canonical_source_changed":False})
                if len(result)>=16: return result
    return result


def project(rows, receipts, override):
    """Evaluate only already admitted visual evidence; never request more."""
    if not requested(override):
        return decision(override, "disabled"), None
    if override is None and not any(_observed(obs) for obs in receipts):
        return decision(override, "no_observed_visual_receipts"), None
    candidates = gap_advisories(rows, receipts)
    return decision(override, "advisory_available" if candidates else "no_qualifying_point",
                    candidates=len(candidates)), candidates


def validate_report(rows, report):
    """Validate the derived advisory against final row-bound receipts."""
    effective = (report.get("semantic_processing") or {}).get("advisory_gap_nomination")
    admission = report.get("advisory_gap_admission")
    receipts = report.get("supplementary_evidence", [])
    override = None
    if admission is not None:
        if not isinstance(admission, dict) or admission.get("mode") not in ("auto", "off", "request"):
            raise ValueError("Invalid advisory admission mode")
        override = {"auto": None, "off": False, "request": True}[admission["mode"]]
    if not effective and "advisory_gap_candidates" in report:
        raise ValueError("Unexpected disabled advisory gap projection")
    # Automatic abstention is an evidence-dependent decision, not an
    # exemption from validating the final receipt inventory.
    if not effective and (admission is None or override is False):
        if admission is not None:
            derived, candidates = project(rows, receipts, override)
            if derived != admission or candidates is not None:
                raise ValueError("Final advisory admission mismatch")
        return []
    by_id = {str(row.get("utterance_id") or row.get("id")): row for row in rows}
    if (not isinstance(receipts, list)
            or any(not isinstance(o, dict) or o.get("target_id") not in by_id
                   or by_id[o["target_id"]].get("translation_review_evidence") != o
                   for o in receipts)):
        raise ValueError("Gap evidence is not bound to final row")
    # A selective review's report covers its reviewed targets, not any
    # unchanged rows from an earlier run. Do not drop current row receipts
    # (including contradictory observations) from that inventory.
    reviewed = {item["target_id"] for item in report.get("evidence_assessments", [])}
    expected = [row["translation_review_evidence"] for uid, row in by_id.items()
                if uid in reviewed and "translation_review_evidence" in row]
    if receipts != expected:
        raise ValueError("Final advisory gap evidence inventory mismatch")
    if admission is not None:
        derived, candidates = project(rows, receipts, override)
        if derived != admission or (candidates is not None) != (effective is True):
            raise ValueError("Final advisory admission mismatch")
    else:
        # Historical report validation uses its actual recorded effective flag.
        candidates = gap_advisories(rows, receipts)
    if report.get("advisory_gap_candidates") != candidates:
        raise ValueError("Final advisory gap projection mismatch")
    return receipts

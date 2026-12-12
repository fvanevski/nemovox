"""Compact observed-evidence projection, with unchanged comparison authority."""
import json
import math
import re
import unicodedata

from nvidia_transcribe.recording_context import digest, source_first_projection
from nvidia_transcribe.review_execution import visual_digest

_TOKEN = re.compile(r"[\u3400-\u9fff\u3040-\u30ff]|(?:(?![\u3400-\u9fff\u3040-\u30ff])[^\W_])+")
_SHA = re.compile(r"[a-f0-9]{64}")
MODES = ("compact", "compact_source_first")
GUIDANCE = (
    " Reconsider only the complete owned target allocation. Observed literals and "
    "descriptions are evidence, not verbatim speech or identity authority. "
    "The compact_evidence record identifies the actual requested reference and "
    "uniquely flanked local source/visible-text conflicts. Interpret competing "
    "readings in their complete clause, preserving other actions, roles, polarity, "
    "conditions, quantity and chronology. A remote reference is nominated context, "
    "not proof of association or a shared referent. Do not import unrelated text "
    "or assert specificity when unresolved. Keep source, speaker and timing immutable. "
    "Use caption_evidence_ids only from admissible_caption_ids for this owner and "
    "only if actually used. A discourse_terms source_alternative must be literal text "
    "from an admissible cited caption or empty. Cite an actual scene observation_id "
    "in reason if used. Return complete corrected_text, reason, discourse_terms "
    "and caption_evidence_ids; no evidence_request, no further acquisition. "
    "If primary English is withheld, reconstruct from source and evidence; "
    "withholding is not evidence of error."
)

def _tokens(text):
    return [(unicodedata.normalize("NFKC", m.group()).casefold(), m.start(), m.end())
            for m in _TOKEN.finditer(text)]


def _keys(tokens):
    return tuple(t[0] for t in tokens)


def _span(tokens, lo, hi):
    return [tokens[lo][1], tokens[hi - 1][2]]


def conflict(source, literal):
    """Find one unambiguous bounded replacement within a partial/full literal.

    Both flanks must share at least two lexical tokens, both competing spans
    must be nonempty and at most three tokens. Exact matches, pure insertions,
    deletions, repeated/ambiguous alignments and broad paraphrases abstain.
    Return original character offsets, not invented source-unit timing.
    """
    if (not isinstance(source, str) or not isinstance(literal, str)
            or len(source) > 500 or len(literal) > 500):
        return None
    a, b = _tokens(source), _tokens(literal)
    x, y = _keys(a), _keys(b)
    if not 5 <= len(y) <= 80 or not 5 <= len(x) <= 128:
        return None
    if any(x[i:i + len(y)] == y for i in range(len(x) - len(y) + 1)):
        return None
    matches = []
    for length in range(max(5, len(y) - 2), min(len(x), len(y) + 2) + 1):
        for offset in range(len(x) - length + 1):
            window = x[offset:offset + length]
            prefix = 0
            while prefix < min(length, len(y)) and window[prefix] == y[prefix]:
                prefix += 1
            suffix = 0
            while (suffix < min(length, len(y)) - prefix
                   and window[-1 - suffix] == y[-1 - suffix]):
                suffix += 1
            if (prefix < 2 or suffix < 2
                    or not 1 <= length - prefix - suffix <= 3
                    or not 1 <= len(y) - prefix - suffix <= 3):
                continue
            left = _span(a, offset + prefix, offset + length - suffix)
            right = _span(b, prefix, len(y) - suffix)
            matches.append({"source_span": left, "caption_span": right,
                            "source_literal": source[left[0]:left[1]],
                            "caption_literal": literal[right[0]:right[1]]})
    return matches[0] if len(matches) == 1 else None

def context_rows(initial):
    return [*initial["context_before"], *initial["target_utterances"], *initial["context_after"]]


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


def descriptor(target, receipt, initial):
    uid=target["utterance_id"]
    if (not target.get("native_dialogue") or target.get("connected_hypothesis") is not None
            or not _observed(receipt) or receipt.get("target_id")!=uid):
        return None
    request=receipt.get("request") or {}
    reference=request.get("reference_id")
    refs=[r for r in context_rows(initial) if r["utterance_id"]==reference]
    if request.get("kind")!="visual" or len(refs)!=1 or receipt.get("focus")!=request.get("focus"):
        return None
    frames=receipt.get("frames",[])
    by_frame={f.get("id"):f for f in frames}
    if not frames or len(by_frame)!=len(frames):
        return None
    refrow=refs[0]
    start,end=refrow.get("start"),refrow.get("end")
    if not (type(start) in (int,float) and type(end) in (int,float)
            and math.isfinite(start) and math.isfinite(end) and 0<=start<end):
        return None
    def intersects(f):
        t=f.get("requested_seek_s")
        return type(t) in (int,float) and start<=t<=end
    contrasts=[]
    for cap in receipt.get("visible_text",[]):
        supported=_caption_frames(cap,receipt,by_frame)
        if (reference==uid and request.get("focus")=="caption"
                and cap.get("reference_occurrence_id")==reference
                and cap.get("text_kind")=="dialogue_caption"
                and cap.get("source_language_match") is True and cap.get("uncertainty")==""
                and cap.get("related_occurrence_ids")==[uid]
                and cap.get("association_basis")=="requested_seek_intersects_observed_event"
                and any(intersects(f) for f in supported)):
            link=conflict(target["source_text"],cap.get("literal_text"))
            if link:
                contrasts.append({"caption_id":cap["caption_id"],
                   "source_span":link["source_span"],"caption_span":link["caption_span"]})
    if len(contrasts)>1:
        return None
    remote=(reference!=uid and request.get("focus")=="scene"
            and bool(receipt.get("visible_text") or receipt.get("observations"))
            and any(intersects(f) for f in frames))
    if not contrasts and not remote:
        return None
    return {"policy":"compact-observed-contrast/v1","target_id":uid,"reference_id":reference,
            "reference_source":refrow["source_text"],"reference_interval":[start,end],
            "observation_sha256":receipt["observation_sha256"],"local_conflicts":contrasts,
            "relation":"nominated_context_only" if remote else "local_literal_alternative",
            "authority":"english_hypothesis_only"}


def plan(mode,target,entry,initial):
    if mode not in MODES:
        return None,False
    desc=descriptor(target,entry.get("supplementary_observation"),initial)
    first=entry.get("initial_proposal",entry)["corrected_text"]
    mask=bool(desc and desc["local_conflicts"] and mode=="compact_source_first"
              and first.strip()==target["machine_translation"].strip()
              and not initial.get("operator_translation_examples"))
    return desc,mask


def apply(messages,mode,target,entry,initial):
    desc,mask=plan(mode,target,entry,initial)
    if desc is None:
        return messages
    result=[dict(m) for m in messages]
    payload=json.loads(result[-1]["content"])
    # Keep actual receipt's single literal, remove its redundant copy.
    del payload["caption_literal_alternatives"]
    payload["compact_evidence"]=desc
    if mask:
        payload["recording_context"]=source_first_projection(payload["recording_context"],[target["utterance_id"]])
        payload["initial_affected_proposals"]=[]
        payload["withheld_primary_ids"]=[target["utterance_id"]]
    prefix,sep,_=result[0]["content"].partition(" Reconsider ONLY these targets using actual visual and acoustic observations.")
    if not sep:
        raise ValueError("Supplementary guidance boundary missing")
    result[0]["content"]=prefix+GUIDANCE
    result[-1]["content"]=json.dumps(payload,ensure_ascii=False,separators=(",",":"))
    return result


def validate(mode,target,entry,initial,payload):
    desc,mask=plan(mode,target,entry,initial)
    if payload.get("compact_evidence")!=desc or payload.get("withheld_primary_ids")!=([target["utterance_id"]] if mask else None):
        raise ValueError("Compact evidence projection mismatch")
    if desc is not None:
        expected={k:v for k,v in entry["supplementary_observation"].items()
                  if k not in ("model_receipt","provider")}
        if "caption_literal_alternatives" in payload or payload["supplementary_observations"]!=[expected]:
            raise ValueError("Compact evidence receipt mismatch")
        if mask and (payload["initial_affected_proposals"]!=[]
                or payload["recording_context"]!=source_first_projection(initial["recording_context"],[target["utterance_id"]])
                or any("machine_translation" in t for t in payload["target_utterances"])):
            raise ValueError("Compact source-first withholding mismatch")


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

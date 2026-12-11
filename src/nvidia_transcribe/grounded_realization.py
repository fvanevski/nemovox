"""Owner-scoped evidence representation for English realization and comparison.

This is an advisory projection of actual decision inputs, not source admission,
a caption reader, a translator, or an independent assessment. No inference or
source mutation. The retained #81 typed early records are supported as frozen
diagnostic inputs without reinstating their acquisition/MT pipeline.
"""
from copy import deepcopy
import json
import re
import unicodedata

from nvidia_transcribe.recording_context import digest

FIELD = "evidence_grounding"
TARGET_LANGUAGE_GUARD = "review_rejected_target_language_preserved_machine_translation"
GUIDANCE = (
    " EVIDENCE-GROUNDED REALIZATION: Read evidence_grounding in owner order. "
    "For each complete clause/exchange, first reconstruct material propositions: "
    "predicate and participants, polarity/scope, condition/consequence, speech act, "
    "referent and meaningful quantities. For each disputed relation distinguish "
    "what the actual competing source readings support, contradict or leave open. "
    "A localized caption can resolve a proposition without establishing the whole "
    "utterance. Missing words in a fragment are not evidence of their absence. "
    "Check the literal before its fallible advisory English; two translations of "
    "one observation are not independent corroboration. Read actual acoustic and "
    "scene observations in their respective scopes; neither fluent English nor "
    "plausible narrative is independent source evidence. Resolve only supported "
    "relations; preserve uncertainty and still express natural, concise English. "
    "Re-read the complete owned English allocation to check that it actually "
    "conveys those relations, including across cue boundaries. For comparison, "
    "apply that same source-relative test to each exact alternative independently; "
    "legitimate condensation and grammatical variation are not material vetoes. "
    "Do not transfer a neighboring owner's citation or infer source mutation. "
    "This projection is derived from supplied evidence; it confers no new authority."
)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def caption_supported_for_target(caption, observation, target):
    """Existing native association rule: preserve the requested-seek geometry."""
    if target["utterance_id"] not in caption.get("related_occurrence_ids", []):
        return False
    supporting = set(caption.get("frame_ids", []))
    absent = set(observation.get("caption_absent_frame_ids", []))
    if not supporting.intersection(absent):
        return True
    start, end = target.get("start"), target.get("end")
    if type(start) not in (int, float) or type(end) not in (int, float):
        return False
    surviving = supporting - absent
    return any(frame.get("id") in surviving
               and type(frame.get("requested_seek_s")) in (int, float)
               and start <= frame["requested_seek_s"] <= end
               for frame in observation.get("frames", []))


def available_captions(target, receipts):
    return {v["caption_id"]: v for obs in receipts if obs.get("status") == "observed"
            and obs.get("kind") == "visual" for v in obs.get("visible_text", [])
            if v.get("text_kind") == "dialogue_caption" and v.get("source_language_match") is True
            and caption_supported_for_target(v, obs, target)}


def owned_rows(payload):
    if "target_utterances" in payload:
        _require("ordered_passage" not in payload, "Ambiguous evidence owner representation")
        rows = payload["target_utterances"]
    else:
        rows = [r for block in payload["ordered_passage"] if "key" in block
                for r in block["constituents"]]
    ids = [r["utterance_id"] for r in rows]
    _require(bool(ids) and all(isinstance(uid, str) and uid for uid in ids)
             and len(set(ids)) == len(ids), "Invalid evidence projection owners")
    return rows


def _early(row):
    """Project the retained typed advisory records only at exact owner binding."""
    evidence = row.get("source_caption_evidence")
    mt = row.get("source_caption_mt", [])
    if not isinstance(evidence, dict) or evidence.get("schema") != "nemovox-source-caption-row/v1":
        _require(not mt, "Advisory MT without typed owner evidence")
        return []
    uid = row["utterance_id"]
    interval = [row.get("start"), row.get("end")]
    _require(evidence.get("sha256") == digest({k: v for k, v in evidence.items() if k != "sha256"})
             and evidence.get("owner") == uid
             and evidence.get("source_text_sha256") == digest(row["source_text"])
             and evidence.get("interval") == interval and evidence.get("speaker") == row.get("speaker")
             and all(type(t) in (int, float) for t in interval) and interval[0] < interval[1],
             "Early literal owner/source binding mismatch")
    alternatives = evidence.get("alternatives")
    _require(isinstance(alternatives, list) and 0 < len(alternatives) <= 2
             and isinstance(mt, list), "Invalid early advisory inventory")
    result = []
    seen = set()
    for alt in alternatives:
        cid, literal = alt["candidate_id"], alt["literal"]
        _require(isinstance(cid, str) and cid and cid not in seen
                 and isinstance(literal, str) and literal.strip()
                 and alt.get("source_truth_accepted") is False
                 and alt.get("status") == "advisory_literal_not_complete_occurrence"
                 and isinstance(alt.get("points"), list) and bool(alt["points"])
                 and all(p.get("literal") == literal and _sha(p.get("frame_sha256"))
                         and _sha(p.get("observation_sha256"))
                         and isinstance(p.get("caption_id"), str)
                         and type(p.get("seek_s")) in (int, float) for p in alt["points"])
                 and any(interval[0] <= p["seek_s"] <= interval[1] for p in alt["points"]),
                 "Invalid early localized literal")
        seen.add(cid)
        matching = [v for v in mt if v.get("candidate_id") == cid]
        _require(len(matching) <= 1, "Duplicate advisory MT")
        item = {"kind": "owner_bound_visual_literal", "id": cid, "literal": literal,
                "evidence_sha256": evidence["sha256"],
                "frame_references": deepcopy(alt["points"]),
                "acoustic_observations": deepcopy(alt.get("acoustic_observations", [])),
                "authority": "localized_literal_not_complete_occurrence"}
        if matching:
            v = matching[0]
            _require(v.get("schema") == "nemovox-source-caption-mt/v1"
                     and v.get("owner") == uid and v.get("source_evidence_sha256") == evidence["sha256"]
                     and v.get("literal") == literal and _sha(v.get("mt_receipt_sha256"))
                     and isinstance(v.get("state"), str)
                     and (v.get("english") is None or isinstance(v["english"], str)),
                     "Advisory MT binding mismatch")
            item["advisory_mt"] = {"english": v.get("english"), "state": v["state"],
                                   "receipt_sha256": v["mt_receipt_sha256"],
                                   "authority": "fallible_translation_of_same_literal"}
        result.append(item)
    _require(all(v.get("candidate_id") in seen for v in mt), "Unbound advisory MT")
    return result


def project(payload):
    """Keep lexical/association authority separate from interpretation authority."""
    rows = owned_rows(payload)
    ids = {r["utterance_id"] for r in rows}
    early_map = payload.get("caption_literal_alternatives")
    late = payload.get("caption_alternatives", [])
    _require(early_map is None or not late, "Ambiguous caption projection")
    if early_map is not None:
        _require(isinstance(early_map, dict) and set(early_map) <= ids,
                 "Foreign caption owner")
        by_id = early_map
    else:
        by_id = {}
        for item in late:
            uid = item["id"]
            _require(uid in ids and uid not in by_id, "Foreign or duplicate caption owner")
            by_id[uid] = item["alternatives"]
    receipts = payload.get("supplementary_observations", [])
    result = []
    for row in rows:
        uid = row["utterance_id"]
        available = available_captions(row, receipts)
        alternatives = _early(row)
        seen = set()
        for alt in by_id.get(uid, []):
            cid = alt["caption_id"]
            cap = available.get(cid)
            _require(cid not in seen and cap is not None
                     and alt["literal_text"] == cap["literal_text"]
                     and alt.get("uncertainty", "") == cap.get("uncertainty", ""),
                     "Unbound or altered available caption")
            seen.add(cid)
            alternatives.append({"kind": "associated_dialogue_caption", "id": cid,
                                 "literal": cap["literal_text"],
                                 "uncertainty": cap.get("uncertainty", ""),
                                 "frame_ids": deepcopy(cap.get("frame_ids", [])),
                                 "authority": "associated_literal_not_complete_spoken_occurrence"})
        result.append({"id": uid, "canonical_source": row["source_text"],
                       "source_quality_status": row.get("source_quality_status"),
                       "unresolved_source_evidence": deepcopy(row.get("unresolved_source_evidence")),
                       "alternatives": alternatives})
    return result


def condition(messages):
    """Idempotent after owner restriction or supplementary evidence expansion."""
    result = deepcopy(messages)
    payload = json.loads(result[-1]["content"])
    payload.pop(FIELD, None)
    payload[FIELD] = project(payload)
    result[-1]["content"] = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    result[0]["content"] = result[0]["content"].replace(GUIDANCE, "") + GUIDANCE
    return result


def validate_projection(messages, enabled):
    payload = json.loads(messages[-1]["content"])
    count = messages[0]["content"].count(GUIDANCE)
    if enabled:
        _require(count == 1 and payload.get(FIELD) == project(payload),
                 "Grounded evidence projection mismatch")
    else:
        _require(count == 0 and FIELD not in payload, "Unexpected grounded evidence projection")


def obvious_non_english(text, source_language):
    """High-precision script guard, NOT general language identification.

    Do not veto short names, mixed-script dialogue or Latin-script languages
    from a heuristic. The comparator still evaluates target-language adequacy.
    """
    if source_language not in ("zh", "ja"):
        return False
    letters = [c for c in text if c.isalpha()]
    if any("LATIN" in unicodedata.name(c, "") for c in letters):
        return False
    cjk = [c for c in letters if any(s in unicodedata.name(c, "") for s in
                                   ("CJK UNIFIED", "HIRAGANA", "KATAKANA"))]
    return (len(cjk) == len(letters) and
            (len(cjk) >= 8 or (len(cjk) >= 4 and any(c in text for c in "。！？"))))

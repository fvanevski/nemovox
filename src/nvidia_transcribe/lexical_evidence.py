"""Owner-bound lexical conflicts from already admitted visual caption observations.

This is an English-realization hint, not a source edit, acoustic alignment,
identity link, new acquisition or semantic oracle. No model call is made here.
"""
import math
import re
import unicodedata

from nvidia_transcribe.recording_context import digest, source_first_projection
from nvidia_transcribe.review_execution import visual_digest
from nvidia_transcribe.semantic_context import text_digest

POLICY = "caption-lexical-link/v1"
_MODES = ("linked", "linked_masked")
_TOKEN = re.compile(r"[\u3400-\u9fff\u3040-\u30ff]|(?:(?![\u3400-\u9fff\u3040-\u30ff])[^\W_])+")
_SHA = re.compile(r"[a-f0-9]{64}")
_GUIDANCE = (
    " The lexical_conflicts field is a bounded comparison of exact source and observed "
    "caption spans, NOT proof that the caption is the speech. Explicitly compare the "
    "two local readings in their complete clause; distinguish a material lexical difference "
    "from spelling, paraphrase, offset or observation error. Use the surrounding source "
    "propositions to decide which reading, if either, supports better English. "
    "Read-only lexical mentions are only contextual associations, not aliases or proof of "
    "a shared referent. Preserve all independently supported actions, arguments, polarity, "
    "conditions, quantities and chronology outside the disputed span. Do not turn a partial "
    "literal into a replacement utterance, infer new speech or change source/speaker/timing. "
    "If unresolved, preserve natural uncertainty; never invent specificity. "
    "Cite the exact caption ID only if the interpretation actually uses it."
)
_MASK_GUIDANCE = (
    " The initial English draft for the one explicitly withheld target is intentionally "
    "not supplied. Reconstruct its complete English from the exact source, bounded "
    "alternative and context. Do not infer that withholding establishes an error. "
    "The existing comparative decision stage will judge both actual English alternatives."
)
COMPARISON_GUIDANCE = (
    " For each lexical_conflicts record judge the specific competing readings against "
    "both complete actual English allocations. An associated caption is advisory, not "
    "a canonical source replacement; the context links establish literal occurrence only. "
    "Require the proposed lexical reading to preserve the remaining supported propositions. "
    "Do not favor a proposal merely for using the caption, and keep all existing material "
    "vetoes and atomic ownership protections."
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


def _context_mentions(context, uid, alternate):
    tokens = _keys(_tokens(alternate))
    result = []
    seen = {uid}
    for row in context:
        owner, text = row.get("utterance_id"), row.get("source_text")
        if (not isinstance(owner, str) or owner in seen or not isinstance(text, str)
                or len(text) > 1000):
            continue
        seen.add(owner)
        seq = _tokens(text)
        keys = _keys(seq)
        hits = [i for i in range(len(keys) - len(tokens) + 1)
                if keys[i:i + len(tokens)] == tokens]
        if len(hits) == 1:
            span = _span(seq, hits[0], hits[0] + len(tokens))
            result.append({"id": owner, "source_span": span,
                           "literal": text[span[0]:span[1]],
                           "relation": "lexical_context_only"})
        if len(result) == 3:
            break
    return result


def build(target, observation, context):
    """Project only a singly owned, legible, noncontradicted observed caption.

    The provider and retained-progress validators own media/resource/stream
    admission. This stricter selector additionally proves literal and frame
    identity, reference/target agreement and actual in-event requested seeks.
    """
    uid = target.get("utterance_id")
    if (not isinstance(observation, dict) or not target.get("native_dialogue")
            or target.get("connected_hypothesis") is not None
            or observation.get("target_id") != uid
            or observation.get("status") != "observed"
            or observation.get("kind") != "visual"
            or observation.get("focus") != "caption"
            or observation.get("observation_sha256") != visual_digest(observation)):
        return None
    request = observation.get("request") or {}
    media = (observation.get("provider") or {}).get("media_sha256")
    if (request.get("kind") != "visual" or request.get("focus") != "caption"
            or request.get("reference_id") != uid
            or not isinstance(media, str) or not _SHA.fullmatch(media)):
        return None
    start, end = target.get("start"), target.get("end")
    if (type(start) not in (float, int) or type(end) not in (float, int)
            or not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end):
        return None
    frames = observation.get("frames") or []
    by_frame = {f.get("id"): f for f in frames}
    if len(by_frame) != len(frames):
        return None
    captions = [c for c in observation.get("visible_text", [])
                if c.get("text_kind") == "dialogue_caption"
                and c.get("source_language_match") is True
                and uid in c.get("related_occurrence_ids", [])]
    if len(captions) != 1:
        return None
    c = captions[0]
    ids = c.get("frame_ids") or []
    if (c.get("uncertainty") != "" or c.get("reference_occurrence_id") != uid
            or c.get("related_occurrence_ids") != [uid]
            or c.get("association_basis") != "requested_seek_intersects_observed_event"
            or not ids or len(ids) != len(set(ids))
            or any(i not in by_frame for i in ids)
            or set(ids).intersection(observation.get("caption_absent_frame_ids", []))
            or c.get("frame_sha256") != [by_frame[i].get("sha256") for i in ids]
            or any(not isinstance(by_frame[i].get("sha256"), str)
                   or not _SHA.fullmatch(by_frame[i]["sha256"]) for i in ids)
            or not any(type(by_frame[i].get("requested_seek_s")) in (float, int)
                       and start <= by_frame[i]["requested_seek_s"] <= end for i in ids)
            or c.get("caption_id") != "visible-" + digest({"media": media,
                    "record": {k: v for k, v in c.items() if k != "caption_id"}})):
        return None
    link = conflict(target.get("source_text"), c.get("literal_text"))
    if link is None:
        return None
    return {"policy": POLICY, "id": uid, "caption_id": c["caption_id"],
            "observation_sha256": observation["observation_sha256"],
            "source_text_sha256": text_digest(target["source_text"]),
            **link, "context_mentions": _context_mentions(context, uid, link["caption_literal"]),
            "authority": "english_hypothesis_only"}


def context_rows(initial):
    return [*initial["context_before"], *initial["target_utterances"], *initial["context_after"]]


def plan(mode, target, entry, initial):
    if mode not in _MODES:
        return None, False
    link = build(target, entry.get("supplementary_observation"), context_rows(initial))
    if link is None:
        return None, False
    first = entry.get("initial_proposal", entry)["corrected_text"]
    # Pre-decision proxy for possible anchoring: existing realization
    # repeated the primary, not a claim that the primary is incorrect.
    mask = (mode == "linked_masked" and first.strip() == target["machine_translation"].strip()
            and not initial.get("operator_translation_examples"))
    return link, mask


def apply(messages, mode, target, entry, initial):
    link, mask = plan(mode, target, entry, initial)
    if link is None:
        return messages
    result = [dict(m) for m in messages]
    import json
    payload = json.loads(result[-1]["content"])
    payload["lexical_conflicts"] = [link]
    result[0]["content"] += _GUIDANCE
    if mask:
        uid = target["utterance_id"]
        payload["recording_context"] = source_first_projection(payload["recording_context"], [uid])
        payload["initial_affected_proposals"] = []
        payload["lexical_primary_withheld"] = [uid]
        result[0]["content"] += _MASK_GUIDANCE
    result[-1]["content"] = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return result


def validate_supplement(mode, target, entry, initial, payload):
    link, mask = plan(mode, target, entry, initial)
    if (payload.get("lexical_conflicts") != ([link] if link is not None else None)
            or payload.get("lexical_primary_withheld") != ([target["utterance_id"]] if mask else None)):
        raise ValueError("Retained lexical evidence projection mismatch")
    if mask:
        uid = target["utterance_id"]
        if (payload["recording_context"] != source_first_projection(initial["recording_context"], [uid])
                or payload["initial_affected_proposals"] != []
                or any(t.get("utterance_id") == uid and "machine_translation" in t
                       for t in payload["target_utterances"])):
            raise ValueError("Retained lexical primary masking mismatch")


def comparison_links(mode, targets, entries, initial, owned=None):
    if mode not in _MODES:
        return []
    links = []
    for target in targets:
        uid = target["utterance_id"]
        entry = entries[uid]
        if (owned is not None and uid not in owned) or not entry.get("supplement_request_sha256"):
            continue
        link, _ = plan(mode, target, entry, initial)
        if link is not None:
            links.append(link)
    return links


def validate_comparison(mode, targets, entries, initial, payload, owned):
    expected = comparison_links(mode, targets, entries, initial, owned)
    if payload.get("lexical_conflicts") != (expected or None):
        raise ValueError("Retained lexical comparison projection mismatch")

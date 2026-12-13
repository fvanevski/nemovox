"""Prospective uncertainty-aware comparison contract (#91).

Uses existing keyed ownership, preferred admission and practical projection.
No ordinary-default activation, new candidate generation or source authority.
The frozen-wire adapter is for paired qualification, not a public stage route.
"""
from copy import deepcopy
import json

from nvidia_transcribe import practical_context, preferred_selection
from nvidia_transcribe.recording_context import encode, term_applies
from nvidia_transcribe.review_execution import (
    FINDINGS_BINDING, comparison_ownership, keyed_decisions, keyed_schema,
)
from nvidia_transcribe.semantic_processing import unique_object
from nvidia_transcribe.source_interpretation import restrict_advisory

POLICY = "uncertainty-contrast-preferred/v2"
ARMS = ("ordinary", "contrast", "practical", "contrast_practical")
GUIDANCE = (
    " DECISIVE CONTRAST: evaluate both exact allocations symmetrically against "
    "the same source-supported meaning, context, readability and continuity. "
    "Neither being the primary nor being a proposal is evidence of quality; "
    "do not reward editing, novelty, fluency alone when meaning is lost, or "
    "literal agreement with fallible primary English. Choose proposal only "
    "when it has a concrete consequential advantage without a new material "
    "defect. A defensible repair can remove a known unsupported claim while "
    "preserving ambiguity and recoverable material meaning; unresolved detail "
    "alone neither vetoes that repair nor proves that an alternative is better. "
    "Distinguish supported contextual inference from a new unsupported guess, "
    "and harmless condensation from loss of a recoverable proposition. "
    "Reconstruct agent, patient and addressee from syntax and exchange; check "
    "negation scope, question/answer, condition/consequence, names, roles and "
    "meaningful quantities. Apply identical evidentiary standards to both. "
    "If both allocations are defensible and neither is materially better, "
    "prefer original; explicitly eligible proposal may be a fallback. "
    "If original is materially defective and proposal is defensible, prefer "
    "proposal even if a separate detail remains legitimately uncertain. "
    "If proposal is materially defective and original is defensible, prefer "
    "original. Veto material contradictions, unsupported assertions, harmful "
    "continuity errors and malformed allocations on EITHER side. Do not veto "
    "mere uncertainty or legitimate adaptation. If neither exact allocation "
    "is defensible, prefer none; preservation is unresolved, not adequate. "
    "Do not invent a fallback, mix atomic constituents or repair a candidate "
    "in imagination. Give a concise concrete contrast, including why any "
    "proposal preference has a meaningful advantage; reason is diagnostic, "
    "not independent admission authority. Use actual admitted source and "
    "observations only; missing evidence is missing."
)


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _payload(messages):
    _check(isinstance(messages, list) and len(messages) == 2
           and [m.get("role") for m in messages] == ["system", "user"],
           "Expected exact two-message comparison")
    return json.loads(messages[-1]["content"], object_pairs_hook=unique_object)


def _scope(payload, owned):
    """Same ownership restrictions as the canonical keyed recovery projection."""
    restrict_advisory(payload, owned)
    payload["caption_interpretations"] = [
        x for x in payload.get("caption_interpretations", []) if x["id"] in owned]
    cited = {v for x in payload["caption_interpretations"] for v in x["caption_ids"]}
    if "caption_alternatives" in payload:
        payload["caption_alternatives"] = [
            x for x in payload["caption_alternatives"] if x["id"] in owned]
        cited.update(cap["caption_id"] for x in payload["caption_alternatives"]
                     for cap in x["alternatives"])
    payload["supplementary_observations"] = [
        x for x in payload.get("supplementary_observations", [])
        if x.get("target_id") in owned
        or any(v["caption_id"] in cited for v in x.get("visible_text", []))]
    if "candidate_discourse_terms" in payload:
        targets = [r for b in payload["ordered_passage"] if "key" in b
                   for r in b["constituents"]]
        selected = []
        for record in payload["candidate_discourse_terms"]:
            if record["id"] in owned:
                selected.append(record)
            else:
                terms = [t for t in record["terms"] if any(term_applies(t, r) for r in targets)]
                if terms:
                    selected.append({**record, "terms": terms, "context_only": True})
        payload["candidate_discourse_terms"] = selected


def wire(messages, schema, arm, projection=None, *, owners=None, expanded=False):
    """Rebind an authenticated ordinary wire request, never regenerate candidates.

    C is the existing preferred/practical contract; B and D differ by GUIDANCE.
    Expanded requests retain the complete ordered passage and only own explicitly
    nominated whole allocations. Initial arms have byte-identical user payload
    except for the declared practical projection.
    """
    _check(arm in ARMS, "Unknown comparison arm")
    payload = _payload(messages)
    aliases, rows, membership = comparison_ownership(payload, schema)
    _check(schema == keyed_schema(list(aliases.values()))[1],
           "Expected ordinary findings control schema")
    if arm == "ordinary":
        _check(owners is None and not expanded, "Ordinary control cannot expand")
        return deepcopy(messages), aliases, deepcopy(schema)
    chosen = set(aliases.values()) if owners is None else set(owners)
    _check(chosen and chosen <= set(aliases.values()), "Invalid expansion ownership")
    _check((owners is None) != expanded, "Expansion must bind an explicit subset")
    _check(not expanded or arm in ("practical", "contrast_practical"),
           "Expansion requires practical projection")
    prefix, marker, suffix = messages[0]["content"].rpartition(" RESPONSE CONTRACT:")
    _check(marker and FINDINGS_BINDING in suffix, "Unrecognized ordinary response contract")
    ordered = [a for a in aliases.values() if a in chosen]
    new_aliases, new_schema = keyed_schema(ordered, preferred=True)
    by_owner = {v: k for k, v in new_aliases.items()}
    if owners is not None:
        blocks = []
        for block in payload["ordered_passage"]:
            if "key" not in block:
                blocks.append(block)
            elif aliases[block["key"]] in chosen:
                blocks.append({**block, "key": by_owner[aliases[block["key"]]]})
            else:
                blocks.extend({"context_only": True, "row": r} for r in block["constituents"])
        payload["ordered_passage"] = blocks
        _scope(payload, {uid for owner in chosen for uid in membership[owner]})
    result = deepcopy(messages)
    result[0]["content"] = prefix + preferred_selection.GUIDANCE
    if arm in ("contrast", "contrast_practical"):
        result[0]["content"] += GUIDANCE
    if owners is not None:
        result[-1]["content"] = encode(payload)
    if arm in ("practical", "contrast_practical"):
        _check(projection is not None, "Missing practical projection")
        result = practical_context.apply(result, projection, expanded=expanded)
    actual, actual_rows, actual_members = comparison_ownership(_payload(result), new_schema)
    _check(actual == new_aliases and actual_rows == rows
           and actual_members == {k: membership[k] for k in ordered},
           "Candidate ownership or allocation changed")
    return result, new_aliases, new_schema


def _valid_shape(item):
    required = {"preferred", "fallbacks", "vetoes"}
    if not isinstance(item, dict) or not required <= set(item) <= required | {"reason"}:
        return False
    if item["preferred"] not in (*preferred_selection.CANDIDATES, "none"):
        return False
    fs, vs = item["fallbacks"], item["vetoes"]
    if (not isinstance(fs, list) or len(fs) > 2
            or any(v not in preferred_selection.CANDIDATES for v in fs)
            or len(set(fs)) != len(fs) or item["preferred"] in fs
            or not isinstance(vs, list) or len(vs) > 2):
        return False
    if any(not isinstance(v, dict) or set(v) != {"candidate", "kind", "basis", "source_ids"}
           or v["candidate"] not in preferred_selection.CANDIDATES
           or not isinstance(v["source_ids"], list)
           or any(not isinstance(x, str) for x in v["source_ids"])
           or len(set(v["source_ids"])) != len(v["source_ids"])
           for v in vs):
        return False
    if len({v["candidate"] for v in vs}) != len(vs):
        return False
    return "reason" not in item or isinstance(item["reason"], str)


def decisions(reply, messages, schema, arm):
    """Canonical decoder plus independent structural admission screen.

    Existing preferred control is measured as it is; report screen differences.
    Candidate arms never admit a malformed, foreign, veto-conflicted or omitted
    owner as an adequate primary or proposal. Independently bound whole owners
    may survive a partial response; missing owners remain explicitly unresolved.
    No semantic decision is derived from natural-language rationale.
    """
    payload = _payload(messages)
    aliases, _, _ = comparison_ownership(payload, schema)
    known = set(aliases.values())
    try:
        canonical = keyed_decisions(reply, aliases, schema=schema, payload=payload)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError):
        canonical = {}
    invalid = set(known) - set(canonical)
    if arm != "ordinary":
        try:
            choices = reply["choices"]
            _check(isinstance(choices, list) and len(choices) == 1, "Invalid response count")
            envelope = json.loads(choices[0]["message"]["content"],
                                  object_pairs_hook=unique_object,
                                  parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite")))
            _check(isinstance(envelope, dict) and set(envelope) == {"decisions"}
                   and isinstance(envelope["decisions"], dict)
                   and set(envelope["decisions"]) <= set(aliases), "Invalid preference envelope")
            values = envelope["decisions"]
            for alias, owner in aliases.items():
                d = canonical.get(owner)
                if not _valid_shape(values.get(alias)) or d is None or d.get("issues"):
                    invalid.add(owner)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError):
            invalid = set(known)
    screened = {}
    for owner in aliases.values():
        d = canonical.get(owner)
        if owner in invalid:
            screened[owner] = {"choice": "original", "status": "unresolved_invalid",
                               "eligible_fallbacks": [], "admitted": False}
        else:
            admitted = d.get("selection_status", "admitted") == "admitted"
            screened[owner] = {
                "choice": d["choice"], "status": d.get("selection_status", "findings_choice"),
                "eligible_fallbacks": d.get("eligible_fallbacks", []), "admitted": admitted}
            if arm != "ordinary" and admitted:
                _check(not any(v["candidate"] == d["choice"] for v in d["vetoes"]),
                       "Vetoed allocation admitted")
    return {"canonical": canonical, "screened": screened, "invalid_owners": sorted(invalid),
            "canonical_invalid_admissions": sorted(
                o for o in invalid if canonical.get(o, {}).get("selection_status") == "admitted")}


def expansion_owners(result):
    """At most one expansion; never reconsider malformed, vetoed or fallback-bound owners."""
    return [o for o, d in result["canonical"].items()
            if o not in result["invalid_owners"] and practical_context.eligible(d)]


def prospective_route(messages, schema, projection, *, enabled=True, force_off=False,
                      bilingual_native=True, catalog_active=False, incompatible=False):
    """Unqualified A2 hypothesis, not an automatic production default.

    No arm selection from outcomes, reference grades or English heuristics.
    Complete-source replacement must actually reduce the user payload; bounded
    projection is separately tested but not nominated for automatic replacement.
    """
    payload = _payload(messages)
    _, rows, members = comparison_ownership(payload, schema)
    owned = {uid for ids in members.values() for uid in ids}
    if not enabled:
        return {"arm": None, "reason": "review_disabled"}
    if all(r["machine_translation"] == r["proposed_translation"]
           for r in rows if r["utterance_id"] in owned):
        return {"arm": None, "reason": "no_candidate_disagreement"}
    if force_off or not bilingual_native or catalog_active or incompatible:
        return {"arm": "ordinary", "reason": "protected_bypass"}
    if projection["initial"]["coverage"] != "complete":
        return {"arm": "ordinary", "reason": "bounded_source_not_qualified"}
    practical, _, _ = wire(messages, schema, "contrast_practical", projection)
    if len(practical[-1]["content"].encode()) < len(messages[-1]["content"].encode()):
        return {"arm": "contrast_practical", "reason": "complete_source_smaller_projection"}
    return {"arm": "contrast", "reason": "complete_source_no_projection_saving"}

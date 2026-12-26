"""Bounded native semantic contrast and allocation-pressure advice.

Only model-facing guidance changes: no source, ownership, selection, schema,
render timing or receipt authority. Nominal source-span rates are opportunity
signals, not measured presentation rates or independent semantic evidence.
"""
import math
import re

SEVERE_NOMINAL_CPS = 22.0
MAX_ADVISED_OWNERS = 8

PROPOSAL_GROUNDING = (
    " Convey the material commitments and intended communicative effect, not a "
    "lexical inventory. Use natural English constructions: an imperative can "
    "express obligation, an idiom can express the same relationship, and one "
    "emphatic expression can realize repeated emphasis. Preserve distinct "
    "conditions, restrictions, escalation, contrast and uncertainty when they "
    "change the story or the viewer's understanding. Distinct repeated speech acts "
    "remain distinct; preserve their function rather than mechanically repeating "
    "words that express one act. A plausible inference is "
    "not license to add a consequential identity, number or relation. Use the "
    "actual wording and discourse; leave a consequential unresolved distinction "
    "open when the available evidence does not settle it."
)
PROPOSAL_ACCESSIBILITY = (
    " For each complete owned allocation, seek the concise idiomatic expression "
    "of the intended act, not deletion of its commitments. Check the short "
    "constituents as well as the whole clause. On short 1-2 s clauses where "
    "verbose titles or filler phrasing would push reading speed far above "
    "normal, tighten to natural concise English without dropping material "
    "commitments. If a compact formulation would lose a consequential "
    "distinction, retain that distinction. Source intervals "
    "suggest viewing burden but are not actual display dwell or a hard limit. "
    "Keep each owned constituent nonempty and in its original speaker and order."
)
COMPARISON_GROUNDING = (
    " Assess each exact English allocation by what a viewer would materially "
    "understand from it in this exchange. For an alleged loss or addition, identify "
    "the consequential difference in that understanding and its actual source or "
    "context basis. A change of linguistic form is not itself a loss: obligation "
    "can be realized by an imperative, redundant emphasis by one emphatic "
    "expression, and an implicit referent by supported context. A distinct "
    "condition, restriction, escalation, attitude or factual commitment is not "
    "redundant just because the wording is repeated or the alternative is shorter. "
    "When two readings remain source-compatible, do not make one deficient merely "
    "for leaving a distinction open. Mark genuinely unresolved consequential "
    "contrasts uncertain. For a repair accompanied by a separate introduced "
    "material defect, record both findings, even if the repair is salient. "
    "Do not assert a literal source token or corroboration that is absent. "
    "Use the reason to summarize, not override, the binding findings. "
)
COMPARISON_ACCESSIBILITY = (
    " For the indicated pressure opportunities, compare the complete allocations: "
    "an adequate idiomatic compression can resolve a material reading burden "
    "without a meaning defect. Evaluate the densest constituent, not just the "
    "average. A shorter alternative is not automatically adequate or physically "
    "better, and a tied adequate rendering does not require a new defect finding. "
    "Do not trade a material loss or uncertainty for speed. "
)

def accessibility_enabled(cfg):
    return (cfg.target_language == "en" and cfg.profile in ("balanced", "expressive")
            and cfg.style != "literal" and not cfg.semantic_processing.staged_selection)


def proposal_guidance(*, accessibility=False):
    return PROPOSAL_GROUNDING + PROPOSAL_ACCESSIBILITY if accessibility else ""


def _rates(row):
    if not isinstance(row, dict) or row.get("native_dialogue") is not True:
        return None
    start, end = row.get("start"), row.get("end")
    if (type(start) not in (int, float) or type(end) not in (int, float)
            or not math.isfinite(start) or not math.isfinite(end)
            or not 0 <= start < end):
        return None
    duration = end - start
    rates = []
    for key in ("machine_translation", "proposed_translation"):
        text = row.get(key)
        if not isinstance(text, str) or not text.strip():
            return None
        rate = len(" ".join(text.split())) / duration
        if not math.isfinite(rate):
            return None
        rates.append(rate)
    return rates


def pressure_opportunities(payload):
    """Use only validated owned blocks; no pooling across distinct decisions.

    Invalid/unavailable member timing abstains for the entire allocation.
    Bound the advisory to the eight highest-pressure owners, with stable
    wire-order ties. Never use source/reference labels or the answer key.
    """
    blocks = payload.get("ordered_passage")
    if not isinstance(blocks, list):
        return []
    result = []
    for block in blocks:
        if not isinstance(block, dict) or block.get("context_only") is True:
            continue
        key, rows = block.get("key"), block.get("constituents")
        if (not isinstance(key, str) or not re.fullmatch(r"d[0-9]+", key)
                or not isinstance(rows, list) or not rows
                or type(block.get("atomic")) is not bool
                or block["atomic"] != (len(rows) > 1)):
            continue
        rates = [_rates(row) for row in rows]
        if any(pair is None for pair in rates):
            continue
        primary = max(pair[0] for pair in rates)
        proposal = max(pair[1] for pair in rates)
        if max(primary, proposal) > SEVERE_NOMINAL_CPS:
            result.append({"key": key, "members": len(rows),
                           "primary_peak": primary, "proposal_peak": proposal})
    return sorted(result, key=lambda x: -max(x["primary_peak"], x["proposal_peak"]))[:MAX_ADVISED_OWNERS]


def pressure_payload_entry(payload, *, accessibility=False):
    """Return structured nominal pressure advisories for the trailing user payload."""
    if not accessibility:
        return None
    opportunities = pressure_opportunities(payload)
    if not opportunities:
        return None
    return {
        "note": (
            "Nominal peak constituent characters per SOURCE-interval second "
            "(not emitted CPS, not selection authority)."
        ),
        "opportunities": [
            {"key": item["key"], "constituents": item["members"],
             "original_peak_cps": round(item["primary_peak"], 1),
             "proposal_peak_cps": round(item["proposal_peak"], 1)}
            for item in opportunities
        ],
    }


def comparison_guidance(payload=None, *, accessibility=False):
    if not accessibility:
        return ""
    return (
        COMPARISON_GROUNDING
        + COMPARISON_ACCESSIBILITY
        + "When nominal_pressure_opportunities is present in the user payload, "
        "it lists nominal peak constituent characters per SOURCE-interval second "
        "(not emitted CPS, not selection authority) for the highest-pressure decisions."
    )

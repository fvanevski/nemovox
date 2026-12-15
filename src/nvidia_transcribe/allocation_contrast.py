"""Bounded native semantic contrast and allocation-pressure advice.

Only model-facing guidance changes: no source, ownership, selection, schema,
render timing or receipt authority. Nominal source-span rates are opportunity
signals, not measured presentation rates or independent semantic evidence.
"""
import math
import re

SEVERE_NOMINAL_CPS = 25.0
MAX_ADVISED_OWNERS = 8

PROPOSAL_GROUNDING = (
    " Before finalizing a candidate, check each NEW or changed commitment against "
    "the actual source and adjacent turns: participant identity and number, actor, "
    "patient, addressee, speech act, modality, polarity, conditions and chronology. "
    "A repair to one relation does not license a new participant or stronger claim "
    "elsewhere. Distinguish what is explicit from what is contextually recoverable "
    "and what remains unresolved; reasonable contextual completion is welcome "
    "when it preserves the supported story. Do not invent a pronoun, quotation "
    "or literal source token as evidence. If several readings are compatible, "
    "prefer an informative natural formulation that does not unnecessarily settle "
    "a consequential unresolved distinction."
)
PROPOSAL_ACCESSIBILITY = (
    " Compose concise natural English across the complete owned clause or allocation. "
    "Inspect the actual start/end of each constituent; avoid concentrating redundant "
    "explanatory words into a short constituent or repeating them across adjacent "
    "constituents. Source intervals indicate potential reading burden, not final "
    "subtitle dwell or a hard character limit. Retain material meaning even when "
    "brevity is infeasible; preserve nonempty owned text, independent speakers, "
    "turns and order. Do not transfer text to another owner to fit."
)
COMPARISON_GROUNDING = (
    " For each owned decision, contrast the two actual English allocations before "
    "writing the summary reason. Check what each newly asserts or loses about "
    "participants (including number), agency, addressee, speech act, modality, "
    "polarity, conditional scope, chronology and referents. Treat a repair and an "
    "introduced defect as separate consequential findings even when the repair is "
    "more conspicuous. Do not hide a new material defect in the summary reason or "
    "merge it into a supported improvement; every decisive consequential contrast "
    "mentioned in the reason must have its own binding finding. A source_basis "
    "must describe actual visible wording or identified contextual evidence: do "
    "not claim a literal pronoun, quantity or phrase exists when it does not. "
    "Separate direct evidence, supported contextual inference and remaining "
    "ambiguity. Do not mark a compatible implicit rendering deficient merely "
    "because another rendering is more explicit. Do not manufacture findings "
    "for unchanged or immaterial distinctions. The reason summarizes the findings; "
    "it does not decide selection."
)
COMPARISON_ACCESSIBILITY = (
    " Assess communicative adequacy before reading burden. For an atomic allocation "
    "assess the ordered constituents jointly, including a very dense constituent "
    "that a mean over the passage could hide. A materially harder-to-read allocation "
    "can be deficient in readability if it adds avoidable burden while a defensibly "
    "adequate alternative conveys the material meaning in viewing order. Shorter "
    "text or a numerical timing proxy alone is not proof of a material improvement; "
    "do not trade a consequential meaning defect, invented specificity, uncertainty "
    "or broken ownership for brevity. Do not claim that final SRT/ASS geometry has "
    "been measured here. Preserve both-adequate and no-feasible-gain outcomes."
)

def accessibility_enabled(cfg):
    return (cfg.target_language == "en" and cfg.profile in ("balanced", "expressive")
            and cfg.style != "literal" and not cfg.semantic_processing.staged_selection)


def proposal_guidance(*, accessibility=False):
    return PROPOSAL_GROUNDING + (PROPOSAL_ACCESSIBILITY if accessibility else "")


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


def comparison_guidance(payload, *, accessibility=False):
    guidance = COMPARISON_GROUNDING
    if not accessibility:
        return guidance
    guidance += COMPARISON_ACCESSIBILITY
    opportunities = pressure_opportunities(payload)
    if opportunities:
        values = "; ".join(
            f'{item["key"]} ({item["members"]} constituents): '
            f'original {item["primary_peak"]:.1f}, proposal {item["proposal_peak"]:.1f}'
            for item in opportunities)
        guidance += (
            " Nominal peak constituent characters per SOURCE-interval second "
            "(not emitted CPS, not selection authority): " + values + "."
        )
    return guidance

"""Proportionate native preference admission over exact primary/proposal allocations.

Model preference and eligible fallbacks are distinct from material vetoes.
Unassessed allocations never become automatic fallbacks. Preserve primary
with explicit unresolved status if no defensible preferred choice is bound.
"""
from copy import deepcopy
import json

from nvidia_transcribe.semantic_processing import unique_object

POLICY = "preferred"
UNRESOLVED_STATUS = "review_unresolved_preference_preserved_machine_translation"
POST_GUARDS = (
    "review_rejected_direction_grammar_preserved_machine_translation",
    "review_rejected_dependent_passage_preserved_machine_translation",
    "review_rejected_interpretation_policy_preserved_machine_translation",
    "review_rejected_target_language_preserved_machine_translation",
)
CANDIDATES = ("original","proposal")
VETO_KINDS = ("material_source_contradiction","unsupported_specificity",
              "continuity_mismatch","malformed_allocation")
GUIDANCE = (
    " RESPONSE CONTRACT: each owned key has exactly the actual original and proposal allocations "
    "in ordered_passage. Choose preferred original or proposal, or none if no defensible choice "
    "can be established. Choose the best defensible, comprehensible and coherent narrative "
    "rendering, not the closest literal wording. Reasonable condensation, idiomatic restructuring "
    "and contextual inference are legitimate; do not force specificity when ambiguity remains. "
    "List only other allocations you explicitly consider defensible as fallbacks. You need not "
    "account for every candidate. A material veto is binding: give candidate, kind and concrete "
    "basis. For material source contradiction cite actual supplied source occurrence IDs, "
    "not generated narrative identifiers. Use [] where the veto is a target-English defect. "
    "A source-compatible alternative is not vetoed merely because another is preferable. "
    "Treat missing evidence as missing; never claim an unacquired observation confirms a choice. "
    "For atomic=true judge the complete allocation; do not mix constituent choices. "
    "Return a decisions object keyed by supplied owned keys. No third text or exhaustive rankings."
)


def _object(properties,required=None):
    return {"type":"object","properties":properties,
            "required":list(properties) if required is None else required,"additionalProperties":False}


def _enum(values):
    return {"type":"string","enum":list(values)}


def value_schema():
    return _object({"preferred":_enum((*CANDIDATES,"none")),
        "fallbacks":{"type":"array","items":_enum(CANDIDATES),"maxItems":2},
        "vetoes":{"type":"array","items":_object({"candidate":_enum(CANDIDATES),
            "kind":_enum(VETO_KINDS),"basis":{"type":"string"},
            "source_ids":{"type":"array","items":{"type":"string"}}}),"maxItems":2},
        "reason":{"type":"string"}},["preferred","fallbacks","vetoes"])


def allowed_source_ids(payload):
    """Only actual source-bearing rows, not advisory IDs or English-only context."""
    ids=set()
    def add(row):
        if isinstance(row,dict) and isinstance(row.get("source_text"),str) and row["source_text"].strip():
            uid=row.get("utterance_id")
            if isinstance(uid,str) and uid:
                ids.add(uid)
    for block in payload["ordered_passage"]:
        for row in block["constituents"] if "key" in block else [block["row"]]:
            add(row)
    for field in ("context_before","context_after"):
        for row in payload.get(field,[]):
            add(row)
    context=payload.get("recording_context")
    if isinstance(context,dict) and "source" in context.get("columns",[]):
        columns=context["columns"]
        for row in context.get("dialogue",[]):
            if isinstance(row,list) and len(row)==len(columns):
                record=dict(zip(columns,row))
                if isinstance(record.get("source"),str) and record["source"].strip() and isinstance(record.get("id"),str):
                    ids.add(record["id"])
    for row in (payload.get("narrative_context") or {}).get("source_anchors",[]):
        if isinstance(row.get("source"),str) and row["source"].strip() and isinstance(row.get("id"),str):
            ids.add(row["id"])
    return sorted(ids)


def admit(item,source_ids):
    """Quarantine reported vetoes even if their diagnostic basis is inadequate."""
    if not isinstance(item,dict):
        raise ValueError("invalid_preference_object")
    preferred=item.get("preferred")
    if preferred not in (*CANDIDATES,"none"):
        raise ValueError("invalid_preferred_candidate")
    raw_veto=item.get("vetoes",[])
    raw_fallback=item.get("fallbacks",[])
    if not isinstance(raw_veto,list) or not isinstance(raw_fallback,list):
        raise ValueError("invalid_preference_dispositions")
    vetoed=set();vetoes=[];issues=[]
    for veto in raw_veto:
        if not isinstance(veto,dict) or veto.get("candidate") not in CANDIDATES:
            raise ValueError("unbound_material_veto")
        candidate=veto["candidate"];vetoed.add(candidate)
        refs=veto.get("source_ids",[])
        valid_refs=(isinstance(refs,list) and all(isinstance(i,str) and i in source_ids for i in refs))
        valid=(veto.get("kind") in VETO_KINDS and isinstance(veto.get("basis"),str)
               and bool(veto["basis"].strip()) and valid_refs
               and (veto["kind"]!="material_source_contradiction" or bool(refs)))
        vetoes.append({"candidate":candidate,"kind":veto.get("kind"),"basis":veto.get("basis"),
                       "source_ids":deepcopy(refs),"binding":"bound" if valid else "unqualified_quarantine"})
        if not valid:
            issues.append("unqualified_veto_"+candidate)
    fallbacks=[]
    for candidate in raw_fallback:
        if candidate not in CANDIDATES:
            issues.append("unbound_fallback")
        elif candidate in vetoed:
            issues.append("vetoed_fallback_"+candidate)
        elif candidate!=preferred and candidate not in fallbacks:
            fallbacks.append(candidate)
    unresolved=preferred=="none" or preferred in vetoed
    if preferred in vetoed:
        issues.append("preferred_veto_conflict")
    reason=item.get("reason")
    supplied=isinstance(reason,str) and bool(reason.strip())
    return {"selection_policy":POLICY,"preferred":preferred,
            "choice":"original" if unresolved else preferred,
            "selection_status":"unresolved_preserved_primary" if unresolved else "admitted",
            "eligible_fallbacks":[] if unresolved else fallbacks,
            "vetoes":vetoes,"issues":issues,"findings":[],
            "reason":reason if supplied else ("No eligible preferred allocation; primary preserved with uncertainty."
                                             if unresolved else "Explicit preferred allocation admitted."),
            "reason_origin":"model" if supplied else "deterministic_status",
            "preference_response":deepcopy(item),"available_source_ids":list(source_ids)}


def decode(reply,aliases,payload):
    choices=reply.get("choices")
    if not isinstance(choices,list) or len(choices)!=1 or choices[0].get("finish_reason") not in ("stop","length"):
        raise ValueError("incomplete_preference_response")
    try:
        data=json.loads(choices[0]["message"]["content"],object_pairs_hook=unique_object,
                        parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite")))
    except (TypeError,KeyError,ValueError) as exc:
        raise ValueError("invalid_preference_json") from exc
    if not isinstance(data,dict) or not isinstance(data.get("decisions"),dict):
        raise ValueError("invalid_preference_envelope")
    values=data["decisions"]
    refs=allowed_source_ids(payload)
    # Foreign keys are not owners. Retain only independently bound known
    # decisions, never manufacture missing or malformed owner semantics.
    result={}
    for key,uid in aliases.items():
        if key not in values:
            continue
        try:
            result[uid]={"utterance_id":uid,**admit(values[key],refs)}
        except ValueError:
            continue
    return result


def unresolved_guard_reason(decision, guard_status):
    """Primary preservation after an active guard is not a fresh admission."""
    if (guard_status not in POST_GUARDS
            or decision.get("selection_policy") != POLICY
            or decision.get("choice") != "proposal"
            or "original" in decision.get("eligible_fallbacks", ())):
        return None
    primary = ("vetoed" if any(v.get("candidate") == "original"
                               for v in decision.get("vetoes", ()))
               else "unassessed")
    return f"{guard_status}:unresolved_primary_{primary}"


def validate_receipt(item):
    if not isinstance(item,dict) or item.get("selection_policy")!=POLICY:
        raise ValueError("Missing preferred selection receipt")
    derived=admit(item["preference_response"],item["available_source_ids"])
    if any(item.get(k)!=v for k,v in derived.items()):
        raise ValueError("Preferred selection receipt mismatch")
    return derived

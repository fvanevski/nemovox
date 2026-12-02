"""Exact four-way allocation authority for review-only pairs.

No generated third text, no independent recombination after adjudication,
no Riva or physical display authority. Raw verdict is retained separately
from the derived member decisions.
"""
from copy import deepcopy
import json
from nvidia_transcribe.semantic_context import text_digest

POLICY = "distinct-pair-allocation/v2"
CODES = ("00","01","10","11")
RETAINED = "review_retained_primary_in_selected_allocation"
GUIDANCE = (
    " For review-only pair keys, alternatives contains the exact distinct complete "
    "ordered allocations. A code's 0 retains that member's original, 1 its proposal; "
    "equivalent arrays occur only once. proposal_choice identifies the complete proposal "
    "array, not a preferred decision. Judge the entire supplied allocation, including "
    "genuinely dependent clauses. Select a supported improvement with no new material "
    "loss; if tied or inconclusive select 00. Do not compose another allocation. "
    "For other keys use the existing original/proposal labels (atomic binary keys "
    "apply to all constituents). "
)

def options(primary, proposal):
    if (len(primary)!=2 or len(proposal)!=2
            or [r["id"] for r in primary]!=[r["id"] for r in proposal]
            or len({r["id"] for r in primary})!=2
            or any(set(r)!={"id","english"} or not isinstance(r["english"],str)
                   or not r["english"].strip() for r in [*primary,*proposal])):
        raise ValueError("Invalid pair allocations")
    distinct={}
    for code in CODES:
        value=deepcopy([proposal[i] if bit=="1" else primary[i]
                        for i,bit in enumerate(code)])
        if value not in distinct.values():
            distinct[code]=value
    return distinct


def proposal_choice(primary, proposal):
    return next(code for code, value in options(primary, proposal).items() if value==proposal)


def project_block(block):
    if not review_only(block):
        return deepcopy(block)
    rows=block["constituents"]
    primary=[{"id":r["utterance_id"],"english":r["machine_translation"]} for r in rows]
    proposal=[{"id":r["utterance_id"],"english":r["proposed_translation"]} for r in rows]
    return {**block,"constituents":[{k:v for k,v in r.items()
            if k not in ("machine_translation","proposed_translation")} for r in rows],
            "alternatives":options(primary,proposal),"proposal_choice":proposal_choice(primary,proposal)}


def expand_block(block):
    if "alternatives" not in block:
        if "proposal_choice" in block:
            raise ValueError("Unbound proposal choice")
        return block["constituents"]
    if not review_only(block):
        raise ValueError("Explicit options require review-only owner")
    a=block["alternatives"]
    if not isinstance(a,dict) or "00" not in a or block.get("proposal_choice") not in a:
        raise ValueError("Invalid explicit pair allocation")
    primary,proposal=a["00"],a[block["proposal_choice"]]
    if a!=options(primary,proposal) or block["proposal_choice"]!=proposal_choice(primary,proposal):
        raise ValueError("Invalid explicit pair allocation")
    rows=deepcopy(block["constituents"])
    for i,row in enumerate(rows):
        if (row["utterance_id"]!=primary[i]["id"] or
                "machine_translation" in row or "proposed_translation" in row):
            raise ValueError("Explicit allocation membership mismatch")
        row.update(machine_translation=primary[i]["english"],proposed_translation=proposal[i]["english"])
    return rows

def review_only(block):
    rows=block.get("constituents",[])
    return (block.get("atomic") is True and len(rows)==2
            and all(isinstance(r.get("connected_hypothesis"),dict)
                    and r["connected_hypothesis"].get("kind")=="review_passage/v1" for r in rows)
            and rows[0]["connected_hypothesis"]==rows[1]["connected_hypothesis"])

def selected(passage, decision):
    permitted=options(passage["primary_allocation"],passage["proposal_allocation"])
    if decision["choice"] not in permitted:
        raise ValueError("Invalid exact allocation choice")
    return permitted[decision["choice"]]

def receipt(passage, decision):
    result={**passage,"verdict":decision}
    if decision["choice"] in CODES:
        result.update(allocation_policy=POLICY,selected_allocation=selected(passage,decision))
    return result

def member_decision(passage, decision, uid):
    result={**decision,"utterance_id":uid,"atomic_verdict_id":passage["utterance_id"]}
    if decision["choice"] in CODES:
        i=passage["target_ids"].index(uid)
        result.update(choice="proposal" if decision["choice"][i]=="1" else "original",
                      allocation_choice=decision["choice"])
    return result

def valid_receipt(rows, receipt):
    """Validate exact whole selected text and provenance in render/replay."""
    if not isinstance(receipt,dict) or not receipt.get("atomic_connected_allocation"):
        return False
    ids=[str(r.get("utterance_id") or r["id"]) for r in rows]
    actual=[{"id":uid,"english":r["translated_text"].strip()} for uid,r in zip(ids,rows)]
    if receipt.get("target_ids")!=ids:
        return False
    verdict=receipt.get("verdict",{})
    if receipt.get("allocation_policy")==POLICY:
        if (len(rows)!=2 or receipt.get("utterance_id")!="passage:"+text_digest(json.dumps(ids))
                or verdict.get("utterance_id")!=receipt.get("utterance_id")
                or not isinstance(verdict.get("reason"),str) or not verdict["reason"].strip()
                or not all((r.get("translation_unit_candidate") or {}).get("kind")=="review_passage/v1" for r in rows)
                or receipt.get("primary_allocation")!=[
                    {"id":uid,"english":r["machine_translated_text"]} for uid,r in zip(ids,rows)]):
            return False
        # Proposal is the actual reviewed text; it remains separate from selected text.
        if receipt.get("proposal_allocation")!=[
                {"id":uid,"english":r.get("translation_reviewed_text","").strip()} for uid,r in zip(ids,rows)]:
            return False
        try:
            expected=selected(receipt,verdict)
        except (ValueError,KeyError,TypeError):
            return False
        if expected!=actual or receipt.get("selected_allocation")!=expected:
            return False
        observations=receipt.get("source_occurrences")
        if not isinstance(observations,list) or len(observations)!=2:
            return False
        for uid,r,obs in zip(ids,rows,observations):
            if (not isinstance(obs,dict) or obs.get("utterance_id")!=uid or obs.get("source_text")!=r["source_text"]
                    or obs.get("machine_translation")!=r["machine_translated_text"]
                    or obs.get("connected_hypothesis")!=r.get("translation_unit_candidate")
                    or obs.get("speaker")!=(r.get("speaker_id") or r.get("global_speaker_id"))
                    or obs.get("start")!=r.get("source_start") or obs.get("end")!=r.get("source_end")):
                return False
            if r.get("translation_reviewed_text","").strip()!=r["machine_translated_text"].strip():
                member=member_decision(receipt,verdict,uid)
                expected_status="corrected" if member["choice"]=="proposal" else RETAINED
                if (r.get("translation_review_passage")!=receipt
                        or r.get("translation_comparative_review")!=member
                        or r.get("translation_review_status")!=expected_status):
                    return False
        return True
    return (verdict.get("choice")=="proposal" and receipt.get("proposal_allocation")==actual
            and not any((r.get("translation_unit_candidate") or {}).get("kind")=="review_passage/v1" for r in rows))

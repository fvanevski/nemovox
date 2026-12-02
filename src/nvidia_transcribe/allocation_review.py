"""Exact four-way allocation authority for review-only pairs.

No generated third text, no independent recombination after adjudication,
no Riva or physical display authority. Raw verdict is retained separately
from the derived member decisions.
"""
from copy import deepcopy
import json
from nvidia_transcribe.semantic_context import text_digest

POLICY = "explicit-pair-allocation/v1"
CODES = ("00","01","10","11")
RETAINED = "review_retained_primary_in_selected_allocation"
GUIDANCE = (
    " For review-only pair keys, alternatives are exactly 00, 01, 10, 11. "
    "Each is a complete ordered allocation: 0 selects that member's original, "
    "1 its proposal. Judge the entire supplied allocation, including genuinely "
    "dependent clauses. Select a supported improvement with no new material loss; "
    "if tied or inconclusive select 00. Do not compose another allocation. "
    "For other keys use the existing original/proposal labels. "
)

def options(primary, proposal):
    if (len(primary)!=2 or len(proposal)!=2
            or [r["id"] for r in primary]!=[r["id"] for r in proposal]
            or len({r["id"] for r in primary})!=2
            or any(set(r)!={"id","english"} or not isinstance(r["english"],str)
                   or not r["english"].strip() for r in [*primary,*proposal])):
        raise ValueError("Invalid pair allocations")
    return {code:deepcopy([proposal[i] if bit=="1" else primary[i]
                          for i,bit in enumerate(code)]) for code in CODES}

def review_only(block):
    rows=block.get("constituents",[])
    return (block.get("atomic") is True and len(rows)==2
            and all(isinstance(r.get("connected_hypothesis"),dict)
                    and r["connected_hypothesis"].get("kind")=="review_passage/v1" for r in rows)
            and rows[0]["connected_hypothesis"]==rows[1]["connected_hypothesis"])

def selected(passage, decision):
    if decision["choice"] not in CODES:
        raise ValueError("Invalid exact allocation choice")
    return options(passage["primary_allocation"],passage["proposal_allocation"])[decision["choice"]]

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
        for uid,r in zip(ids,rows):
            if r.get("translation_reviewed_text","").strip()!=r["machine_translated_text"].strip():
                if (r.get("translation_review_passage")!=receipt
                        or r.get("translation_comparative_review")!=member_decision(receipt,verdict,uid)):
                    return False
        return True
    return (verdict.get("choice")=="proposal" and receipt.get("proposal_allocation")==actual
            and not any((r.get("translation_unit_candidate") or {}).get("kind")=="review_passage/v1" for r in rows))

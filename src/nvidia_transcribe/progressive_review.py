"""Authenticated progressive context and lossless alternative-centered projection.

No selected translation becomes independent source evidence. Only completed
and locally finalizable native allocations enter a subsequent batch. The
caller supplies rows replayed through its actual current progress validator.
"""
from copy import deepcopy
from nvidia_transcribe.recording_context import digest, encode
from nvidia_transcribe import allocation_review as allocations

POLICY = "progressive-selected-english/v1"
ALTERNATIVES = "alternative-centered/v1"
CONTEXT_GUIDANCE = (
    " The recording_context selected_english_context contains prior completed "
    "review decisions, not additional source observations. Use these fallible "
    "interpretations for discourse continuity; original source and associated "
    "evidence prevail over an incompatible earlier interpretation. "
    "Provisional English remains primary MT; do not count agreement with a "
    "selected interpretation as independent corroboration. "
)
ALTERNATIVE_GUIDANCE = (
    " Atomic blocks contain source constituents once and two explicitly labeled "
    "complete ordered English allocations in alternatives.original and "
    "alternatives.proposal. Read each allocation in order as a whole, "
    "then check its constituent contributions and relations against the source. "
    "The original and proposal labels select those exact arrays. "
)

def admitted_group(rows, group):
    """Only expose groups that the final native rollback cannot invalidate.

    Match the acceptance boundary in translation_review, not model confidence.
    Exclude rejected, incomplete, or uncertain source groups. The caller checks
    the existing joined-direction guard before invoking this function.
    """
    members=[rows[i] for i in group]
    if not all(r.get("translation_review_status") in ("corrected","unchanged")
               and r.get("translation_review_batch_sha256")
               and r.get("translation_review_proposal_request_sha256")
               and isinstance(r.get("translated_text"),str)
               and r["translated_text"].strip() for r in members):
        return []
    if len({r["translation_review_batch_sha256"] for r in members})!=1:
        return []
    corrected=[r for r in members if r["translation_review_status"]=="corrected"]
    if len(group)>1 and corrected:
        receipt=corrected[0].get("translation_review_passage")
        ids=[r.get("utterance_id") or r.get("id") for r in members]
        if (not isinstance(receipt,dict) or not receipt.get("atomic_connected_allocation")
                or receipt.get("verdict",{}).get("choice")!="proposal"
                or receipt.get("proposal_allocation")!=[
                    {"id":uid,"english":r["translated_text"].strip()}
                    for uid,r in zip(ids,members)]
                or receipt.get("target_ids")!=ids
                or any(r.get("translation_review_passage")!=receipt for r in corrected)):
            return []
    result=[]
    for r in members:
        uid=r.get("utterance_id") or r.get("id")
        source=r["source_text"]
        primary=r["machine_translated_text"]
        selected=r["translated_text"]
        changed=r["translation_review_status"]=="corrected"
        comparison=r.get("translation_review_comparison_request_sha256")
        if not uid or (changed and not comparison) or (not changed and selected!=primary):
            return []
        result.append({"id":uid,"selected_english":selected,
            "basis":"comparatively_selected" if changed else "proposal_matches_primary",
            "source_sha256":digest(source),"primary_sha256":digest(primary),
            "batch_sha256":r["translation_review_batch_sha256"],
            "proposal_request_sha256":r["translation_review_proposal_request_sha256"],
            "comparison_request_sha256":comparison,
            "allocation_sha256":digest(r.get("translation_review_passage")) if len(group)>1 else None,
            "semantic_truth_established":False})
    return result

def extend_context(global_context, ledger, all_ids, start, end, max_bytes):
    """Preserve original complete/bounded source+primary. Add prior selections
    in recording order, using remaining byte allowance (not tokenizer count).
    All prior inputs remain private; current targets and never-reviewed rows
    are not selected-context records. A snapshot digest binds exact receipts.
    """
    positions={uid:i for i,uid in enumerate(all_ids)}
    if len(positions)!=len(all_ids):
        raise ValueError("Duplicate progressive occurrence identity")
    if not ledger:
        return global_context
    if any(uid!=r["id"] or uid not in positions or start<=positions[uid]<end
           for uid,r in ledger.items()):
        raise ValueError("Invalid progressive context membership")
    ordered=sorted(ledger.values(),key=lambda r:positions[r["id"]])
    selected=[]
    # Reserve a conservative envelope and retain whole records. Never evict
    # immutable dialogue to make room for speculative selected context.
    available=max_bytes-len(encode(global_context).encode())-640
    for r in sorted(ordered,key=lambda r:(max(start-positions[r["id"]],
                                                positions[r["id"]]-end+1,0),
                                            positions[r["id"]])):
        wire=[r["id"],r["selected_english"],r["basis"]]
        size=len(encode(wire).encode())+1
        if size<=available:
            selected.append(r)
            available-=size
    selected.sort(key=lambda r:positions[r["id"]])
    if not selected:
        return global_context
    projection={"schema":POLICY,"authority":"fallible_prior_selection_not_source_evidence",
                "coverage":"complete" if len(selected)==len(ordered) else "bounded",
                "eligible_prior_occurrences":len(ordered),"included_occurrences":len(selected),
                "columns":["id","selected_english","basis"],
                "dialogue":[[r["id"],r["selected_english"],r["basis"]] for r in selected],
                "receipt_sha256":digest(selected)}
    return {**global_context,"selected_english_context":projection}

def context_policy():
    return POLICY


def freeze_context(global_context, ledger, all_ids, start, end, max_bytes):
    enriched=extend_context(global_context,ledger,all_ids,start,end,max_bytes)
    projection=enriched.get("selected_english_context")
    return {"projection":projection,"eligible_prior_count":len(ledger),
            "receipts":[deepcopy(ledger[r[0]]) for r in projection["dialogue"]] if projection else []}


def apply_snapshot(global_context, frozen, ledger, all_ids, start, end, max_bytes):
    """Previously admitted contexts do not expand on ordinary continuation.

    A newly resolved prior cue is not a reason to invalidate a completed
    batch. A previously cited selection that has changed or disappeared is.
    Verify the actual selected-context receipt projection before using any
    proposal/comparison record, without treating a digest as semantic truth.
    """
    if not isinstance(frozen,dict) or set(frozen)!={"projection","receipts","eligible_prior_count"}:
        raise ValueError("Invalid progressive context snapshot")
    projection,receipts=frozen["projection"],frozen["receipts"]
    count=frozen["eligible_prior_count"]
    if (not isinstance(receipts,list) or type(count) is not int
            or not len(receipts)<=count<=len(all_ids)-(end-start)):
        raise ValueError("Invalid progressive context receipts or coverage")
    if projection is None:
        if receipts:
            raise ValueError("Unbound progressive context receipts")
        return global_context
    if not isinstance(projection,dict) or not receipts:
        raise ValueError("Invalid progressive context projection")
    ids=[r["id"] for r in receipts]
    if len(ids)!=len(set(ids)) or any(ledger.get(r["id"])!=r for r in receipts):
        raise ValueError("Prior selected-context dependency changed or unavailable")
    rebuilt=extend_context(global_context,{r["id"]:r for r in receipts},
                           all_ids,start,end,max_bytes).get("selected_english_context")
    if not rebuilt:
        raise ValueError("Invalid progressive context budget or membership")
    if projection.get("eligible_prior_occurrences")!=count:
        raise ValueError("Invalid progressive context coverage")
    rebuilt.update(eligible_prior_occurrences=count,
                   coverage="complete" if count==len(receipts) else "bounded")
    if rebuilt!=projection:
        raise ValueError("Progressive context projection differs from receipt")
    result={**global_context,"selected_english_context":deepcopy(projection)}
    if len(encode(result).encode())>max_bytes:
        raise ValueError("Progressive context exceeded its admitted allowance")
    return result


def alternative_policy(targets):
    if any((t.get("connected_hypothesis") or {}).get("kind")=="review_passage/v1" for t in targets):
        return allocations.POLICY
    return ALTERNATIVES if any(t.get("connected_hypothesis") for t in targets) else None

def project_alternatives(payload):
    """Replace interleaved English cells, only for multi-row owned blocks."""
    result=deepcopy(payload)
    for block in result["ordered_passage"]:
        if not block.get("atomic"):
            continue
        rows=block["constituents"]
        block["alternatives"]={label:[{"id":r["utterance_id"],"english":r[field]} for r in rows]
                               for label,field in (("original","machine_translation"),
                                                   ("proposal","proposed_translation"))}
        if allocations.review_only(block):
            block["alternatives"]=allocations.options(block["alternatives"]["original"],block["alternatives"]["proposal"])
        block["constituents"]=[{k:v for k,v in r.items()
                                if k not in ("machine_translation","proposed_translation")}
                               for r in rows]
    return result

def expand_block(block):
    """Reconstruct exact #52 canonical rows; reject ambiguous representations."""
    if "alternatives" not in block:
        return block["constituents"]
    if block.get("atomic") is not True:
        raise ValueError("Alternatives require atomic owner")
    rows=deepcopy(block["constituents"])
    if not isinstance(rows,list) or any(not isinstance(r,dict) for r in rows):
        raise ValueError("Invalid alternative source constituents")
    ids=[r.get("utterance_id") for r in rows]
    a=block["alternatives"]
    if not isinstance(a,dict):
        raise ValueError("Invalid alternative labels")
    if set(a)==set(allocations.CODES):
        if not allocations.review_only(block) or a!=allocations.options(a["00"],a["11"]):
            raise ValueError("Invalid explicit pair allocation")
        a={"original":a["00"],"proposal":a["11"]}
    if set(a)!={"original","proposal"}:
        raise ValueError("Invalid alternative labels")
    for label,field in (("original","machine_translation"),("proposal","proposed_translation")):
        seq=a[label]
        if (not isinstance(seq,list) or len(seq)!=len(rows)
                or any(not isinstance(r,dict) or set(r)!={"id","english"}
                       or not isinstance(r["english"],str) for r in seq)
                or [r["id"] for r in seq]!=ids):
            raise ValueError("Alternative allocation membership mismatch")
        for row,value in zip(rows,seq):
            if field in row:
                raise ValueError("Ambiguous interleaved and centered alternatives")
            row[field]=value["english"]
    return rows

def center_messages(messages):
    """Canonical projection shared by real serializer and frozen comparison study."""
    import json
    result=deepcopy(messages)
    payload=json.loads(result[-1]["content"])
    if any(b.get("atomic") for b in payload["ordered_passage"]):
        result[-1]["content"]=encode(project_alternatives(payload))
        result[0]["content"]+=ALTERNATIVE_GUIDANCE
    return result

def check_context(request, expected, policy=None):
    """Require exact transmitted context; check representation on admitted replay."""
    import json
    payload=json.loads(request["messages"][-1]["content"])
    if payload.get("recording_context")!=expected:
        raise ValueError("Native progress recording context mismatch")
    if policy:
        if any(b.get("atomic") and ("alternatives" not in b or
                  (policy==allocations.POLICY and allocations.review_only(b)
                   and set(b["alternatives"])!=set(allocations.CODES)))
               for b in payload.get("ordered_passage",[])):
            raise ValueError("Native progress alternative representation mismatch")

def order_ranges(ranges, rows):
    """Normal candidate scheduling remains chronological. Experimental runner
    can substitute a presealed order without changing targets/batch geometry.
    """
    return ranges

"""Authenticated progressive context and lossless alternative-centered projection.

No selected translation becomes independent source evidence. Only completed
and locally finalizable native allocations enter a subsequent batch. The
caller supplies rows replayed through its actual current progress validator.
"""
from copy import deepcopy
from difflib import SequenceMatcher
import re
from nvidia_transcribe.recording_context import digest, encode
from nvidia_transcribe import allocation_review as allocations

POLICY = "progressive-source-bound-contrast/v2"
ALTERNATIVES = "alternative-centered/v1"
CONTEXT_GUIDANCE = (
    " The selected_english_context supplies prior reviewed English contrasts linked "
    "to exact shared source spans in current targets. A shared literal is a relevance "
    "cue, not proof of the same sense, referent, or alignment. A localized English "
    "edit is not a claimed translation of that span; nominated terms are fallible "
    "interpretations. Use the contrasts only where the current source supports "
    "their applicability. Source grammar, role, modality and polarity remain "
    "authoritative; do not borrow a participant or proposition from another cue. "
    "Neither selection nor repetition is independent corroboration. "
)
ALTERNATIVE_GUIDANCE = (
    " Atomic blocks contain source constituents once and two explicitly labeled "
    "complete ordered English allocations in alternatives.original and "
    "alternatives.proposal. Read each allocation in order as a whole, "
    "then check its constituent contributions and relations against the source. "
    "The original and proposal labels select those exact arrays. "
)

def admitted_group(rows, group, *, terms_by_id=None):
    """Only expose groups that the final native rollback cannot invalidate.

    Match the acceptance boundary in translation_review, not model confidence.
    Exclude rejected, incomplete, or uncertain source groups. The caller checks
    the existing joined-direction guard before invoking this function.
    """
    members=[rows[i] for i in group]
    if not all(r.get("translation_review_status") in ("corrected","unchanged",allocations.RETAINED)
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
        if (not allocations.valid_receipt(members,receipt)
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
        if not changed:
            continue
        result.append({"id":uid,"selected_english":selected,
            "source_text":source,"primary_english":primary,
            "terms":deepcopy((terms_by_id or {}).get(uid,[])),
            "basis":"comparatively_selected",
            "source_sha256":digest(source),"primary_sha256":digest(primary),
            "batch_sha256":r["translation_review_batch_sha256"],
            "proposal_request_sha256":r["translation_review_proposal_request_sha256"],
            "comparison_request_sha256":comparison,
            "allocation_sha256":digest(r.get("translation_review_passage")) if len(group)>1 else None,
            "semantic_truth_established":False})
    return result

def _span_matches(anchor, target, literal=None):
    """Exact surface linkage, not a language parser or inferred alignment."""
    # Latin words require boundaries; for unsegmented CJK require a
    # reasonably substantial ideographic/katakana span. Preserve exact text
    # and offsets rather than normalize away source observations.
    if literal is not None:
        candidates=[literal]
    else:
        matcher=SequenceMatcher(None,anchor,target,autojunk=False)
        candidates=[]
        for i,j,n in matcher.get_matching_blocks():
            shared=anchor[i:i+n]
            candidates.extend(re.findall(r"[\u3400-\u9fff\u3040-\u30ff]{2,24}|[^\W\d_]+(?:[ -][^\W\d_]+){0,2}",shared,flags=re.UNICODE))
    result=[]
    for quote in sorted(set(candidates),key=lambda s:(-len(s),s)):
        if len(quote)>80:
            continue
        cjk=bool(re.search(r"[\u3400-\u9fff\u3040-\u30ff]",quote))
        if cjk:
            if literal is None and not (len(re.findall(r"[\u3400-\u9fff]",quote))>=2
                                        or len(re.findall(r"[\u30a0-\u30ff]",quote))>=3):
                continue
            pattern=re.escape(quote)
        else:
            if literal is None and len(quote)<5:
                continue
            pattern=r"(?<!\w)"+re.escape(quote)+r"(?!\w)"
        m,n=re.search(pattern,anchor),re.search(pattern,target)
        if m and n:
            result.append({"source_quote":quote,"anchor_span":list(m.span()),
                           "target_span":list(n.span())})
    return result[:2]


def _localized_edit(primary, selected, target_primary):
    """A bounded exact English contrast, not a source-span alignment.

    A single local edit can accompany a literal source link. For multiple
    edits, admit only one contrast with an additional exact target-primary
    lexical link. Shared bilingual surfaces do not establish equal sense
    or grammatical role; do not infer a translation alignment from them.
    """
    tokens=lambda s:list(re.finditer(r"\w+(?:['’]\w+)?",s,flags=re.UNICODE))
    a,b=tokens(primary),tokens(selected)
    av,bv=[m.group().casefold() for m in a],[m.group().casefold() for m in b]
    changes=[op for op in SequenceMatcher(None,av,bv,autojunk=False).get_opcodes() if op[0]!="equal"]
    eligible=[]
    for _,i,j,k,l in changes:
        # Keep one neighboring shared word for an insertion/deletion or
        # a short change in a sentence with several edits. The word makes
        # a repeat link explicit, not a claim about source correspondence.
        if i==j or k==l or len(changes)>1:
            if j<len(a) and l<len(b) and av[j]==bv[l]:
                j+=1
                l+=1
            elif i and k and av[i-1]==bv[k-1]:
                i-=1
                k-=1
            elif i==j or k==l:
                continue
        if not (0<j-i<=5 and 0<l-k<=5 and (i>0 or j<len(a)) and (k>0 or l<len(b))):
            continue
        pspan=[a[i].start(),a[j-1].end()]
        sspan=[b[k].start(),b[l-1].end()]
        old=primary[slice(*pspan)]
        new=selected[slice(*sspan)]
        m=re.search(r"(?<!\w)"+re.escape(old)+r"(?!\w)",target_primary,re.IGNORECASE)
        if len(changes)>1 and not (m and any(len(w.group())>=3 for w in tokens(old))):
            continue
        eligible.append({"kind":"localized_english_edit_not_aligned",
            "primary_quote":old,"primary_span":pspan,"selected_quote":new,"selected_span":sspan,
            **({"target_primary_quote":m.group(),"target_primary_span":list(m.span())} if m else {})})
    return eligible[0] if len(eligible)==1 else None

def _contrast_record(receipt, target_sources):
    source=receipt.get("source_text","")
    primary=receipt.get("primary_english","")
    selected=receipt["selected_english"]
    if (receipt.get("basis")!="comparatively_selected" or not source or not primary
            or digest(source)!=receipt.get("source_sha256") or digest(primary)!=receipt.get("primary_sha256")):
        return None
    matches=[]
    for uid,(target,target_primary) in target_sources.items():
        nominated=[]
        for term in receipt.get("terms",[]):
            literal=term.get("source")
            english=term.get("english")
            if (term.get("accepted_target_id")!=receipt["id"]
                    or not isinstance(literal,str) or not literal or not isinstance(english,str) or not english):
                continue
            m=re.search(r"(?<!\w)"+re.escape(english)+r"(?!\w)",selected,re.IGNORECASE)
            if not m:
                continue
            for link in _span_matches(source,target,literal):
                nominated.append({"target_id":uid,**link,"contrast":{
                    "kind":"prior_nominated_term_not_verified","selected_quote":m.group(),
                    "selected_span":list(m.span()),"term_sha256":digest(term)}})
        if nominated:
            matches.extend(nominated[:4])
        else:
            edit=_localized_edit(primary,selected,target_primary)
            if edit:
                matches.extend({"target_id":uid,**link,"contrast":edit}
                               for link in _span_matches(source,target))
    if not matches:
        return None
    return [receipt["id"],matches,receipt["basis"]]


def extend_context(global_context, ledger, all_ids, start, end, max_bytes):
    """Expose only relevant exact source-bound prior contrasts, not whole
    selected cues. Full immutable dialogue remains unchanged. The receipt
    contains the actual prior full selection; its limited wire projection
    is reconstructed on continuation. Bounded/no-source context abstains.
    """
    positions={uid:i for i,uid in enumerate(all_ids)}
    if len(positions)!=len(all_ids):
        raise ValueError("Duplicate progressive occurrence identity")
    if any(uid!=r["id"] or uid not in positions or start<=positions[uid]<end
           for uid,r in ledger.items()):
        raise ValueError("Invalid progressive context membership")
    if not ledger or "source" not in global_context.get("columns",[]):
        return global_context
    col=global_context["columns"].index("source")
    mt_col=global_context["columns"].index("provisional_english")
    targets={r[0]:(r[col],r[mt_col]) for r in global_context["dialogue"]
             if r[0] in set(all_ids[start:end])}
    selected=[]
    available=max_bytes-len(encode(global_context).encode())-768
    for r in sorted(ledger.values(),key=lambda r:(max(start-positions[r["id"]],
                                                positions[r["id"]]-end+1,0),
                                            positions[r["id"]])):
        wire=_contrast_record(r,targets)
        if wire is None:
            continue
        size=len(encode(wire).encode())+1
        if size<=available:
            selected.append((r,wire))
            available-=size
    selected.sort(key=lambda rw:positions[rw[0]["id"]])
    if not selected:
        return global_context
    projection={"schema":POLICY,"authority":"fallible_source_linked_contrast_not_source_evidence",
                "coverage":"complete" if len(selected)==len(ledger) else "bounded",
                "eligible_prior_occurrences":len(ledger),"included_occurrences":len(selected),
                "columns":["id","target_links_and_english_contrasts","basis"],
                "dialogue":[wire for _,wire in selected],
                "receipt_sha256":digest([r for r,_ in selected])}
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
        projected=project_alternatives(payload)
        result[-1]["content"]=encode(projected)
        if any(b.get("atomic") and set(b.get("alternatives",{}))=={"original","proposal"}
               for b in projected["ordered_passage"]):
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

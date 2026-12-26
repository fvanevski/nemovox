"""Deterministic source exposure and a single, durable unresolved-owner expansion.

Only comparison context changes. Detailed source/primary/proposal allocations,
native selection admission, and existing proposal/evidence stages stay shared.
"""
import json

from nvidia_transcribe.recording_context import RecordingContext, digest, encode

POLICY = "practical-source-context/v1"
GUIDANCE = (
    " Use the detailed local dialogue first. Additional raw source rows are "
    "read-only evidence, not other decision owners or a generated story. "
    "The exposure metadata describes coverage, not semantic sufficiency. "
    "If a consequential interpretation is not defensible, use preferred none "
    "rather than inventing specificity; distinguish actual contradictions "
    "from missing context. No new candidate, source change or third rendering."
)


def plan(recording, start, end, before, after):
    """Use complete raw source directly if admitted, otherwise local first.

    Bounded expansion spends its budget on whole additional source rows, not
    duplicated local rows or fallible English. Its union with the detailed
    local window is the actual source coverage.
    """
    rows = recording.rows
    if not 0 <= start < end <= len(rows) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Invalid practical source geometry")
    lo, hi = max(0, start-before), min(len(rows), end+after)
    local = set(range(lo, hi))
    raw = [[r["id"], r["speaker"], *r["interval"], r["source"]] for r in rows]
    def table(indices):
        return {"representation":"source",
                "coverage":"complete" if len(indices)==len(rows) else "bounded",
                "total_occurrences":len(rows), "included_occurrences":len(indices),
                "columns":["id","speaker","start","end","source"],
                "dialogue":[raw[i] for i in indices]}
    def fits(value):
        return len(encode(value).encode("utf-8")) <= recording.max_bytes
    initial, expanded = None, None
    if len(local) == len(rows):
        route = "local_complete"
    else:
        complete = table(range(len(rows)))
        if fits(complete):
            route, initial = "source_complete", complete
        else:
            # Byte-accurate final envelope check; reserve table metadata while
            # packing rather than serialize the whole table on every row.
            available = recording.max_bytes - 512
            selected = []
            for i in sorted(set(range(len(rows)))-local,
                            key=lambda i:(max(start-i, i-end+1, 0),i)):
                cost = len(encode(raw[i]).encode("utf-8"))+1
                if cost <= available:
                    selected.append(i)
                    available -= cost
            if selected:
                expanded = table(sorted(selected))
                if not fits(expanded):
                    raise ValueError("Practical source projection exceeded admitted byte budget")
            route = "local_first" if expanded else "local_no_extra"
    def view(name, context):
        context_ids = {v[0] for v in context["dialogue"]} if context else set()
        exposed = local | {i for i,r in enumerate(rows) if r["id"] in context_ids}
        return {"policy":POLICY,"route":name,"max_bytes":recording.max_bytes,
                "total_occurrences":len(rows),"local_occurrences":len(local),
                "exposed_occurrences":len(exposed),
                "coverage":"complete" if len(exposed)==len(rows) else "bounded",
                "recording_context_sha256":digest(context) if context is not None else None}
    return {"initial":view(route,initial),"initial_context":initial,
            "expanded":view("source_expanded",expanded) if expanded is not None else None,
            "expanded_context":expanded, "before":rows[lo:start],
            "targets":rows[start:end], "after":rows[end:hi]}


def adaptive_plan(recording, start, end, before, after, ordinary, *, references=()):
    """Use complete or reference-supported additional raw source coverage.

    The ordinary comparator and detailed local English stay unchanged.
    No extra comparison/expansion is implied by this opportunity.
    """
    if recording.mode != "bilingual" or ordinary["coverage"] == "complete":
        return None
    result = plan(recording, start, end, before, after)
    local = {r["id"] for r in recording.rows[max(0,start-before):end+after]}
    exposed = local | {row[0] for row in ordinary["dialogue"]}
    if len(exposed) == len(recording.rows):
        return None
    if result["initial"]["route"] == "source_complete":
        return result
    if result["expanded"] is None:
        return None
    additional = local | {row[0] for row in result["expanded_context"]["dialogue"]}
    # Do not discard previously exposed source rows. For a still-bounded
    # raw projection require an actual additional relevant source reference.
    if not exposed < additional or not (additional-exposed).intersection(references):
        return None
    return {**result,"initial":{**result["expanded"],"route":"adaptive_source_targeted"},
            "initial_context":result["expanded_context"],"expanded":None,"expanded_context":None}


def apply(messages, projection, *, expanded=False, preferred=True):
    result = [dict(m) for m in messages]
    payload = json.loads(result[-1]["content"])
    key = "expanded" if expanded else "initial"
    metadata, context = projection[key], projection[key+"_context"]
    if metadata is None:
        raise ValueError("Unavailable practical source expansion")
    payload.pop("recording_context", None)
    # Keep recording_context at key position 0 for prompt prefix-cache stability.
    payload = {
        **({"recording_context": context} if context is not None else {}),
        **payload,
        "practical_context": metadata,
    }
    result[-1]["content"] = encode(payload)
    result[0]["content"] += (GUIDANCE if preferred else
        " Read the detailed local dialogue first. The admitted raw source table supplies "
        "additional read-only source context, not final English or new decision owners. "
        "Distinguish unsupported interpretations from actual contradictions; retain the "
        "ordinary findings authority and do not invent a third rendering.")
    return result


def eligible(decision):
    # Explicit abstention is a nomination, not proof that wider text can
    # resolve the ambiguity. Never reconsider a veto or a malformed conflict.
    return (decision.get("selection_status") == "unresolved_preserved_primary"
            and decision.get("preferred") == "none" and not decision.get("vetoes")
            and not decision.get("issues")
            and not decision.get("preference_response",{}).get("fallbacks"))


def _check_rows(actual, expected):
    if len(actual) != len(expected):
        raise ValueError("Practical local source extent mismatch")
    for wire,row in zip(actual,expected,strict=True):
        fields={"utterance_id":row["id"],"speaker":row["speaker"],
                "start":row["interval"][0],"end":row["interval"][1],
                "source_text":row["source"],"machine_translation":row["english"]}
        if any(k not in wire or wire[k]!=v for k,v in fields.items()):
            raise ValueError("Practical source/primary binding mismatch")


def validate_record(record, projection, *, require_completed=False):
    """Validate actual recorded exposure, reservation and owner lineage.

    Shared by continuation and read-only delivery replay. A reserved but
    uncommitted expansion is never replayed, even if a model may have replied.
    """
    from nvidia_transcribe.review_execution import comparison_ownership, keyed_decisions
    requests = {}
    expanded_refs = []
    for ref,req in record["requests"].items():
        if req.get("stage") not in ("comparison","comparison_recovery"):
            continue
        if digest(req)!=ref:
            raise ValueError("Practical comparison request digest mismatch")
        payload=json.loads(req["messages"][-1]["content"])
        meta=payload.get("practical_context")
        expanded=isinstance(meta,dict) and meta.get("route")=="source_expanded"
        key="expanded" if expanded else "initial"
        context=projection[key+"_context"]
        if (projection[key] is None or meta!=projection[key]
                or ("recording_context" in payload)!=(context is not None)
                or payload.get("recording_context")!=context
                or (expanded and req["stage"]!="comparison")):
            raise ValueError("Practical source exposure mismatch")
        aliases,rows,members=comparison_ownership(payload,req["schema"])
        _check_rows(rows,projection["targets"])
        _check_rows(payload["context_before"],projection["before"])
        _check_rows(payload["context_after"],projection["after"])
        requests[ref]=(req,payload,aliases,rows,members)
        if expanded:
            expanded_refs.append(ref)
    reservation=record.get("practical_escalation")
    if reservation is None:
        if expanded_refs:
            raise ValueError("Unreserved practical expansion")
        if require_completed and projection["expanded"] is not None and any(
                item.get("comparison_request_sha256") and eligible(item.get("comparative_review",{}))
                for item in (record["entries"] or {}).values()):
            raise ValueError("Missing required practical expansion disposition")
        return
    if not isinstance(reservation,dict):
        raise ValueError("Invalid practical expansion reservation")
    status=reservation.get("status")
    if status=="reserved":
        raise ValueError("Unresolved practical expansion reservation; no replay")
    ref=reservation.get("request_sha256")
    initial=reservation.get("initial_refs")
    if (projection["expanded"] is None or not isinstance(initial,dict) or not initial
            or expanded_refs!=[ref] or ref not in requests):
        raise ValueError("Practical expansion lineage mismatch")
    req,payload,aliases,rows,members=requests[ref]
    if set(members)!=set(initial):
        raise ValueError("Practical expansion owner mismatch")
    def decode(value):
        q,p,a,_,_=value
        if q.get("transport_error"):
            return None
        try:
            return keyed_decisions({"choices":q["response"]},a,schema=q["schema"],payload=p)
        except (ValueError,TypeError,KeyError,IndexError):
            return None
    decoded=decode(requests[ref])
    final=decoded if decoded is not None else {}
    expected_status=("transport_deferred" if req.get("transport_error") else
                     "invalid" if decoded is None else
                     "complete" if set(final)==set(initial) else "partial")
    if status!=expected_status:
        raise ValueError("Practical expansion outcome mismatch")
    entries=record["entries"] or {}
    for owner,prior_ref in initial.items():
        prior=requests.get(prior_ref)
        if prior is None or prior_ref in expanded_refs or prior[4].get(owner)!=members[owner]:
            raise ValueError("Practical initial owner binding mismatch")
        decision=(decode(prior) or {}).get(owner)
        if not decision or not eligible(decision):
            raise ValueError("Practical expansion attempted an ineligible owner")
        old_rows={r["utterance_id"]:r for r in prior[3]}
        new_rows={r["utterance_id"]:r for r in rows}
        for uid in members[owner]:
            if old_rows[uid]!=new_rows[uid]:
                raise ValueError("Practical expansion changed frozen allocation")
            if entries[uid]["changed"]:
                expected=ref if owner in final else prior_ref
                if entries[uid].get("comparison_request_sha256")!=expected:
                    raise ValueError("Practical expansion final reference mismatch")


def replay_plan(rows, record, report, *, adaptive=False):
    """Reconstruct exposure from the actual contract, not a retained prompt."""
    from nvidia_transcribe.review_execution import comparison_ownership
    candidates=[q for q in record["requests"].values()
                if q.get("stage") in ("comparison","comparison_recovery")]
    if not candidates:
        if record.get("practical_escalation") is not None:
            raise ValueError("Practical reservation without comparison")
        return None
    first=candidates[0]
    _,targets,_=comparison_ownership(json.loads(first["messages"][-1]["content"]),first["schema"])
    limit = (report["adaptive_semantics"]["context_max_bytes"] if adaptive
             else report["practical_context_max_bytes"])
    context=RecordingContext(rows,"bilingual",limit)
    positions={r["id"]:i for i,r in enumerate(context.rows)}
    start=positions[targets[0]["utterance_id"]]
    settings=report["review_policy"]
    end = start + len(targets)
    if adaptive:
        from nvidia_transcribe.adaptive_semantics import source_references
        refs=source_references(rows,context,start,end,record["snapshot"]["discourse_terms"])
        return adaptive_plan(context,start,end,settings["context_before"],settings["context_after"],
                             context.for_targets(start,end),references=refs)
    return plan(context,start,end,settings["context_before"],settings["context_after"])

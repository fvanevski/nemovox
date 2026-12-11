"""Issue 83 research controls. Never selected by production CLI/Studio.
The canonical compositor is invoked with narrowly scoped in-process overrides.
No reference/rubric is consumed by either intervention.
"""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
import re

from nvidia_transcribe import subtitles as s


def contextual_penalty(words, split, *, temporal=False, budget=0):
    """Soft local linguistic cues, not a parser or semantic oracle.

    Distinguish paired tokens, names, quantities and likely modifiers from
    the earlier left-token-only score. Punctuation remains a strong break.
    All words remain eligible to appear; this never vetoes an allocation.
    """
    left, right = words[split-1], words[split]
    if left.rstrip("\"'»)]}”’")[-1:] in s._SENTENCE_END_CHARS | s._CLAUSE_END_CHARS:
        return 0
    l, r = (re.sub(r"^[^\w]+|[^\w]+$", "", x) for x in (left, right))
    a,b=l.casefold(),r.casefold()
    strength = 2 if s._weak_phrase_end(left) else 0
    if a in {"this","that","these","those","each","every","some","any","no","both","all",
             "another","such","many","few","several","either","neither","very","too","quite",
             "most","more","less","least","rather","almost","only"}:
        strength=max(strength,2)
    # Possessives, titles and contiguous capitalized names. Avoid
    # interpreting sentence-initial capitalization as conclusive syntax.
    if re.search(r"(?:['’]s|s['’])$",left,re.I) or a in {
            "mr","mrs","ms","dr","prof","sir","lady","lord","captain","general","doctor",
            "master","saint","king","queen","prince","princess","chief"}:
        strength=max(strength,3)
    if l[:1].isupper() and r[:1].isupper() and split>1:
        strength=max(strength,2)
    if re.search(r"\d$",l) or a in {
            "one","two","three","four","five","six","seven","eight","nine","ten","eleven",
            "twelve","twenty","thirty","forty","fifty","hundred","thousand","million","half"}:
        strength=max(strength,2)
    if a.endswith(("ous","ive","able","ible","less","ful","ical","ary","est")) and b.isalpha():
        strength=max(strength,1)
    if a in {"not","never","cannot","no"} or (a in {"do","does","did","is","are","was","were","have","has","had"} and b=="not"):
        strength=max(strength,3)
    # Common complete particles are ambiguous: unlike an absolute veto this
    # score permits a necessary break, and it can be wrong on protected tests.
    if temporal:
        return strength * 2 * budget
    return strength * 9.0


def optimal_ticks(weights, total, floors, caps):
    """Exact finite minimax for fixed character weights, integer display ticks.

    A threshold is feasible iff the sum of minimum feasible dwell values is
    at most total and all upper/lower bounds fit. Search actual rational rates.
    """
    if not weights or not (len(weights)==len(floors)==len(caps)):
        return None
    if (any(type(x) is not int or x<=0 for x in weights+floors+caps)
            or any(a>b for a,b in zip(floors,caps))
            or not sum(floors)<=total<=sum(caps)):
        return None
    rates=sorted({Fraction(w,d) for w,f,c in zip(weights,floors,caps)
                  for d in range(f,c+1)})
    def required(rate):
        return [max(f,(w*rate.denominator+rate.numerator-1)//rate.numerator)
                for w,f in zip(weights,floors)]
    lo,hi=0,len(rates)-1
    while lo<hi:
        mid=(lo+hi)//2
        q=required(rates[mid])
        if sum(q)<=total and all(v<=c for v,c in zip(q,caps)):
            hi=mid
        else:
            lo=mid+1
    result=required(rates[lo])
    if sum(result)>total or any(v>c for v,c in zip(result,caps)):
        return None
    while sum(result)<total:
        i=max((i for i in range(len(result)) if result[i]<caps[i]),
              key=lambda i:(Fraction(weights[i],result[i]),-i))
        result[i]+=1
    return result


def ticks(t):
    return round(t*100)


def _owner_groups(lineage, fmt):
    groups=defaultdict(list)
    for row in lineage[fmt]:
        if row["disposition"]=="displayed" and row.get("display_interval"):
            groups[row["occurrence_id"]].append(row)
    for group in groups.values():
        group.sort(key=lambda r:(r["display_interval"][0],r["display_event_id"]))
    return groups


def schedule_aware(original, contract, cfg, reference, decisions):
    """Test H3 against the ACTUAL preceding canonical schedule, not nominal dwell.

    Only unambiguous isolated coarse fragments with exact same physical
    partition and identical contiguous SRT/ASS exposure are eligible. Reuse
    a witnessed final display end, never add padding or change acoustic time.
    Later scheduler/placement/validator still execute and can falsify the
    intervention. This intentionally does not solve connected or concurrent
    allocation, or use a reference-language/gold boundary oracle.
    """
    rows={s.connected_units.uid(r):r for r in contract["utterances"]}
    by_owner=defaultdict(list)
    for cue in original:
        by_owner[cue.utterance_id].append(cue)
    refs={f:_owner_groups(reference,f) for f in ("ass","srt")}
    for uid,cues in by_owner.items():
        if len(cues)<2:
            continue
        item={"owner":uid,"state":"ineligible"}
        decisions.append(item)
        row=rows.get(uid)
        if row is None or row.get("source_lineage") or (row.get("timestamp_provenance") or {}).get("timing_source")=="viewing_validation_overlay":
            item["reason"]="unsupported_source_authority"
            continue
        ac=s.connected_units.interval(row)
        if not ac or any(c.display_occurrence_ids not in ([],[uid])
                  or len(c.unit_occurrence_ids)>1 or c.display_text_segments or c.unrenderable
                  or c.display_allocation_basis!="coarse_event_text_partition"
                  or c.source_intervals != [tuple(ac)] for c in cues):
            item["reason"]="not_isolated_coarse_partition"
            continue
        rr=[refs[f].get(uid,[]) for f in ("ass","srt")]
        if any(len(g)!=len(cues) or any(
                r["text"]!=c.text or r["display_occurrence_ids"]!=[uid]
                or r.get("display_text_segments") or r.get("effective_event_interval")!=list(ac)
                for r,c in zip(g,cues)) for g in rr):
            item["reason"]="partition_or_owner_differs"
            continue
        intervals=[[[ticks(v) for v in r["display_interval"]] for r in g] for g in rr]
        if intervals[0]!=intervals[1] or any(a[1]!=b[0] for a,b in zip(intervals[0],intervals[0][1:])):
            item["reason"]="format_specific_or_discontinuous_exposure"
            continue
        prior=intervals[0]
        start,end=prior[0][0],prior[-1][1]
        raw_end=ticks(ac[1])
        if start!=ticks(ac[0]) or end<raw_end or any(
                other!=uid and (other_ac:=s.connected_units.interval(r)) and
                ticks(other_ac[0])<end and ticks(other_ac[1])>start
                for other,r in rows.items()):
            item["reason"]="overlap_or_unsupported_end"
            continue
        # Also exclude physical padding from other owners within this span.
        if any(other!=uid and any(ticks(v["display_interval"][0])<end and
                ticks(v["display_interval"][1])>start for v in vals)
                for f in refs.values() for other,vals in f.items()):
            item["reason"]="other_display_occupancy"
            continue
        weights=[len(c.text) for c in cues]
        old=[e-b for b,e in prior]
        floor=max(1,min(ticks(cfg.min_display_s),min(old),(end-start)//len(cues)))
        cap=ticks(cfg.max_display_s)
        floors=[floor]*len(cues)
        floors[-1]=max(floor,end-raw_end+1)
        before=max(Fraction(w,d) for w,d in zip(weights,old))
        warning=Fraction(str(cfg.target_cps+4))/100
        if warning<=0:
            item["reason"]="invalid_warning"
            continue
        # Protect previously below-warning fragments in the feasible set,
        # rather than optimizing an unconstrained problem then rejecting
        # a useful constrained alternative.
        for i,(w,d) in enumerate(zip(weights,old)):
            if Fraction(w,d)<=warning:
                floors[i]=max(floors[i],(w*warning.denominator+warning.numerator-1)//warning.numerator)
        alloc=optimal_ticks(weights,end-start,floors,[cap]*len(cues))
        item.update({"state":"eligible","prior_ticks":old,"weights":weights,"available_ticks":end-start,
                     "acoustic_end_tick":raw_end,"proposed_ticks":alloc,"prior_peak_cps":float(before*100)})
        if alloc is None:
            item["reason"]="no_feasible_allocation"
            continue
        after=max(Fraction(w,d) for w,d in zip(weights,alloc))
        item["proposed_peak_cps"]=float(after*100)
        if before<=warning or after>=before or any(Fraction(w,b)<=warning<Fraction(w,a)
                for w,b,a in zip(weights,old,alloc)):
            item["reason"]="no_guarded_peak_improvement"
            continue
        cursor=start
        # Only estimated internal display allocations are moved. Last raw
        # acoustic end and original source_intervals are retained.
        for i,(c,d) in enumerate(zip(cues,alloc)):
            c.start=cursor/100
            if i:
                c.raw_start=cursor/100
            cursor+=d
            c.end=cursor/100
            if i+1<len(cues):
                c.raw_end=cursor/100
        item["state"]="proposed"
    return original

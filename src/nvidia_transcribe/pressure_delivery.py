"""Scoped physical preference for C2, separate from ordinary semantic selection.

No native requests, source rewrites, checkpoint overrides, or default activation.
A candidate is admitted only from an actual replayed, positively supported
singleton comparison and an exact pair of reconciled physical renders.
"""
from copy import deepcopy
from decimal import Decimal
import hashlib
import math
from collections import defaultdict

from nvidia_transcribe.schedule_dwell import PRESSURE_DERIVED, lead_in_seconds
from nvidia_transcribe import connected_units
from nvidia_transcribe.delivery_validation import physical_events, render_inventory
from nvidia_transcribe.sign_delivery import without_signs
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_execution import evaluate_findings

SCHEMA="nemovox-pressure-preference/v1"
MIN_CPS_GAIN=3.0
MIN_RELATIVE_GAIN=.15
CLAMP="display_clamped_before_next_cue"


def require(ok,message):
    if not ok:
        raise ValueError(message)


def _seconds(stamp):
    h,m,s=stamp.replace(",",".").split(":")
    return Decimal(h)*3600+Decimal(m)*60+Decimal(s)


def _onset(event):
    """Emitted onset before any bounded lead-in: the cue's scheduled anchor."""
    return _seconds(event["event"][0])+lead_in_seconds(event["conflicts"])


def physical_snapshot(contract,metadata,files):
    """Canonical delivery validation precedes any physical pressure measurement."""
    import json
    doc=json.loads(json.dumps(metadata,ensure_ascii=False,allow_nan=False))
    c=json.loads(json.dumps(contract,ensure_ascii=False,allow_nan=False))
    require(set(files)=={"srt","ass"},"Both emitted formats required")
    inventory=render_inventory(c,doc,files)
    result={}
    for fmt in ("ass","srt"):
        inv=inventory["formats"][fmt]
        require(inv["state"]=="physical_events_reconciled","Unreconciled physical delivery")
        groups=defaultdict(list)
        for row in inv["lineage"]:
            groups[row["display_event_id"]].append(row)
        displayed=sorted((v for v in groups.values() if v[0]["disposition"]=="displayed"),
                         key=lambda g:(g[0]["display_interval"][0],g[0]["display_event_id"]))
        observed=physical_events(without_signs(files[fmt],fmt,doc.get("sign_cues")),fmt)
        require(len(displayed)==len(observed),"Physical event count drift")
        out=[]
        for group,event in zip(displayed,observed,strict=True):
            row=group[0]
            start,end,lane,style,speaker,position,txt=event
            duration=_seconds(end)-_seconds(start)
            require(duration>0,"Invalid emitted duration")
            out.append({"ids":row["display_occurrence_ids"],"unit_ids":row["unit_occurrence_ids"],
                "event":list(event),"cps":float(Decimal(len(txt))/duration),
                "characters":len(txt),"seconds":float(duration),
                "conflicts":sorted({c for line in group for c in line.get("conflicts",[])})})
        nondisplay=[{"ids":g[0]["display_occurrence_ids"],"unit_ids":g[0]["unit_occurrence_ids"],
            "disposition":g[0]["disposition"],"conflicts":sorted({c for line in g for c in line.get("conflicts",[])})}
            for g in groups.values() if g[0]["disposition"]!="displayed"]
        rates=sorted(x["cps"] for x in out)
        result[fmt]={"events":out,"nondisplay":nondisplay,"sha256":hashlib.sha256(files[fmt]).hexdigest(),
            "metrics":{"count":len(rates),"above_22":sum(x>22 for x in rates),"above_25":sum(x>25 for x in rates),
                       "p90":rates[math.ceil(.90*len(rates))-1] if rates else None,
                       "p95":rates[math.ceil(.95*len(rates))-1] if rates else None,
                       "max":max(rates,default=None)}}
    return result


def semantic_tie(row, decision, budget):
    """No preference based on tied deficiency, uncertainty or missing coverage."""
    if "allocation_adequacy" in decision:
        # Historical C2 diagnostic cannot authorize an alternative outside the
        # successor canonical physical decision/reconciliation path.
        return False
    uid=connected_units.uid(row)
    from nvidia_transcribe.pressure_conditioning import qualification_eligible
    if (not qualification_eligible(row,budget)
        or (row.get("translation_unit") or {}).get("selection")!="independent"
        or (row.get("translation_unit") or {}).get("constituents")!=[connected_units.observation(row)]
        or row.get("translation_review_status")!="review_rejected_comparative_preserved_machine_translation"
        or row.get("translated_text")!=row.get("machine_translated_text")
        or row.get("translation_review_rejection_reason")
        or row.get("translation_review_polarity_nomination")
        or row.get("translation_review_uncertainty_nomination")
        or row.get("translation_review_budget_limited")
        or row.get("translation_review_evidence")
        or row.get("translation_review_passage")
        or any(row.get(k) for k in ("source_lineage","source_caption_evidence","source_semantic_resolution",
                                    "review_source_uncertainty","semantic_context","condensation_applied"))
        or not budget or budget.get("primary_sha256")!=digest(row["machine_translated_text"])):
        return False
    if (decision.get("atomic") is not False or decision.get("owner")!=uid
        or decision.get("request_sha256")!=row.get("translation_review_comparison_request_sha256")
        or decision.get("replayed_choice")!="original"
        or len(decision.get("allocation",[]))!=1):
        return False
    a=decision["allocation"][0]
    if (a.get("id")!=uid or a.get("primary")!=row["machine_translated_text"]
        or a.get("proposal")!=row.get("translation_reviewed_text")
        or a.get("selected")!=row["translated_text"]
        or not a["proposal"].strip() or a["proposal"].strip()==a["primary"].strip()):
        return False
    assessed=evaluate_findings({"findings":decision["findings"],"reason":decision["reason"]})
    if assessed["choice"]!="original":
        return False
    findings=assessed["findings"]
    coverage=[f for f in findings if f["criterion"]=="complete_material_meaning"
              and f["dimension"]=="meaning" and f.get("materiality","consequential")=="consequential"]
    if len(coverage)!=1 or coverage[0]["original"]!="supported" or coverage[0]["proposal"]!="supported":
        return False
    # Even explicit minor meaning defects may not be traded for speed here.
    return all(f["original"]==f["proposal"]=="supported" for f in findings
               if f["dimension"]=="meaning" or f.get("materiality","consequential")=="consequential")


def nonpressure_conflicts(event):
    return {x for x in event["conflicts"] if not x.startswith(PRESSURE_DERIVED)}


def physical_gain(before,after,uid,target_cps):
    """Strict first-class preference: actual target gain and no collateral change.

    The target's measured position can change with its text box, but no lane,
    style, onset, other event, disposition, or new nonpressure conflict can.
    The target may have a different end within its original interval; its CPS
    must improve on actual emitted duration in both formats.
    """
    gains={}
    for fmt in ("ass","srt"):
        a,b=before[fmt],after[fmt]
        if a["nondisplay"]!=b["nondisplay"]:
            return None
        aown=[x for x in a["events"] if uid in x["ids"]]
        bown=[x for x in b["events"] if uid in x["ids"]]
        if len(aown)!=1 or len(bown)!=1:
            return None
        x,y=aown[0],bown[0]
        if any(q["ids"]!=[uid] or q["unit_ids"]!=[uid] for q in (x,y)):
            return None
        if [z for z in a["events"] if uid not in z["ids"]]!=[z for z in b["events"] if uid not in z["ids"]]:
            return None
        if (_onset(x)!=_onset(y) or _seconds(y["event"][1])>_seconds(x["event"][1])
            or x["event"][2:5]!=y["event"][2:5] or nonpressure_conflicts(y)-nonpressure_conflicts(x)
            or x["cps"]<=target_cps+4 or y["characters"]>=x["characters"]
            or x["cps"]-y["cps"]<MIN_CPS_GAIN
            or (x["cps"]-y["cps"])/x["cps"]<MIN_RELATIVE_GAIN):
            return None
        gains[fmt]={"before":x["cps"],"after":y["cps"],"delta":x["cps"]-y["cps"]}
    return gains


def trial_allocation(row,decision,budget):
    """Build a separate experimental allocation; never relabel ordinary proof."""
    if not semantic_tie(row,decision,budget):
        return None
    from nvidia_transcribe.translation_review import _bad_joined_direction
    candidate=decision["allocation"][0]["proposal"].strip()
    if _bad_joined_direction(candidate) and not _bad_joined_direction(row["translated_text"]):
        return None
    result=deepcopy(row)
    result["translated_text"]=candidate
    result["translation_unit"]=connected_units.selected_unit([result],jointly_adjudicated=False)
    # The render-only experimental projection is NOT an ordinary reviewed
    # contract. Its separate receipt identifies the original comparison,
    # actual rejected incumbent and proposed physical preference.
    result["pressure_preference_trial"]={"schema":SCHEMA,"owner":connected_units.uid(row),
        "ordinary_status":row["translation_review_status"],
        "ordinary_request_sha256":decision["request_sha256"],
        "ordinary_response_sha256":decision["response_sha256"],
        "ordinary_choice":"original","source_sha256":digest(connected_units.observation(row)),
        "primary_sha256":digest(row["machine_translated_text"]),
        "candidate_sha256":digest(candidate),"budget_sha256":digest(budget)}
    return result

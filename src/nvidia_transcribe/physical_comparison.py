"""Bounded measured-pressure comparison advice; no new semantic authority.

Only a single-owner, same-interval, dual-format improvement with unchanged
other lineage is exposed to the existing comparator. A preview establishes
neither semantic equivalence nor final integrated delivery.
"""
from copy import deepcopy
from dataclasses import asdict
import json
import math

from nvidia_transcribe import connected_units, pressure_conditioning as pressure
from nvidia_transcribe.adaptive_admission import requested
from nvidia_transcribe.recording_context import digest

POLICY = "measured-pressure-comparison/v1"
MAX_TARGETS = 4
FIELD = "measured_physical_comparisons"
GUIDANCE = (
    " Measured physical comparisons are isolated dual-format preview evidence, "
    "not source evidence or a hard length cap. For each listed occurrence, first "
    "compare both exact alternatives for material source-supported meaning, "
    "naturalness, continuity and uncertainty. Preserve any genuine semantic "
    "preference and every material veto. Only if neither has a meaningful "
    "semantic or linguistic advantage, prefer the measured lower reading "
    "pressure. A defensible fallback is not necessarily equivalent. Do not "
    "choose a shorter rendering with consequential loss or infer equivalence "
    "from these metrics. Explain the concrete semantic basis and any physical "
    "tie-break in the existing reason. No new candidate or other owner change."
)


def _text(value):
    return " ".join(value.split())


def _eligible(row):
    return (connected_units.native(row) and not row.get("translation_unit_candidate")
            and not row.get("review_source_uncertainty") and not row.get("source_lineage")
            and not row.get("pre_overlay_translation_unit")
            and (row.get("timestamp_provenance") or {}).get("timing_source") != "viewing_validation_overlay"
            and len(_text(row.get("machine_translated_text", row.get("translated_text", "")))) > 12)


def _stable_owner(before, after, uid, original, proposal, interval):
    if (before.get("no_renderable_dialogue") or after.get("no_renderable_dialogue")
            or before["presentation"].get("status")=="measurement_unavailable"
            or after["presentation"].get("status")=="measurement_unavailable"):
        return False
    for field in ("srt_cue_lineage","cue_lineage"):
        if ([r for r in before[field] if r["occurrence_id"]!=uid]
                != [r for r in after[field] if r["occurrence_id"]!=uid]):
            return False
        old=[r for r in before[field] if r["occurrence_id"]==uid]
        new=[r for r in after[field] if r["occurrence_id"]==uid]
        if len(old)!=1 or len(new)!=1:
            return False
        a,b=old[0],new[0]
        if any(r.get("disposition")!="displayed"
               or r.get("display_occurrence_ids")!=[uid]
               or r.get("unit_occurrence_ids")!=[uid]
               or r.get("display_interval")!=interval
               or any(not c.startswith("high_reading_speed:") for c in r.get("conflicts",[]))
               for r in (a,b)):
            return False
        if _text(a["text"])!=_text(original) or _text(b["text"])!=_text(proposal):
            return False
        # Text, independent allocation hash and text extent may change, not
        # owner geometry, placement, timing or provenance.
        allowed={"text","translation_unit_id","conflicts","ass_bounds"}
        if ({k:v for k,v in a.items() if k not in allowed}
                != {k:v for k,v in b.items() if k not in allowed}):
            return False
    return True


def _seconds(interval):
    return (round(interval[1]*100)-round(interval[0]*100))/100


def _metric(uid, identity, original, proposal, interval, target):
    seconds=_seconds(interval)
    before,after=len(_text(original)),len(_text(proposal))
    if (seconds<=0 or before/seconds<=target+4 or not 0<after<before
            or (before-after)/seconds<1):
        return None
    return {"policy":POLICY,"preview_sha256":identity,"occurrence_id":uid,
            "interval_s":interval,"primary_sha256":digest(original),"proposal_sha256":digest(proposal),
            "primary_characters":before,"proposal_characters":after,
            "primary_cps":round(before/seconds,6),"proposal_cps":round(after/seconds,6),"target_cps":target}


class PhysicalComparison:
    def __init__(self,contract,rows,cfg,presentation,baseline,nominations):
        self.contract=deepcopy(contract)
        self.rows=deepcopy(rows)
        self.config=cfg
        self.presentation=deepcopy(presentation)
        self.baseline=baseline
        self.nominations=nominations
        self.cache={}
        self.by_id={connected_units.uid(r):i for i,r in enumerate(rows)}
        self.rows_sha256=digest(rows)
        self.identity=digest({"policy":POLICY,"primary_rows":self.rows_sha256,
            "source":contract.get("source"),"source_language":contract.get("source_language"),
            "target_language":contract.get("target_language"),"render_config":asdict(cfg),
            "presentation":presentation,"nominations":nominations,
            "lineage":[baseline["srt_cue_lineage"],baseline["cue_lineage"]]})

    def validate_rows(self,rows):
        if digest(pressure.primary_allocation(rows))!=self.rows_sha256:
            raise ValueError("Measured physical preview primary binding mismatch")

    def measure(self,uid,original,proposal):
        budget=self.nominations.get(uid)
        if budget is None:
            return None
        if digest(original)!=budget["primary_sha256"]:
            raise ValueError("Measured physical comparison original binding mismatch")
        if uid in self.cache:
            prior,value=self.cache[uid]
            if prior!=proposal:
                raise ValueError("Measured physical comparison changed frozen proposal")
            return value
        value=_metric(uid,self.identity,original,proposal,budget["interval_s"],budget["target_cps"])
        if value is not None:
            rows=[dict(r) for r in self.rows]
            row=rows[self.by_id[uid]]
            row["translated_text"]=proposal.strip()
            row["translation_unit"]=connected_units.selected_unit([row],jointly_adjudicated=False)
            candidate=pressure.render_allocation(self.contract,rows,self.config,self.presentation)
            if not _stable_owner(self.baseline,candidate,uid,original,proposal,budget["interval_s"]):
                value=None
        self.cache[uid]=(proposal,value)
        return value

    def project(self,payload):
        result={}
        for block in payload["ordered_passage"]:
            if block.get("context_only") or block["atomic"]:
                continue
            row,=block["constituents"]
            uid=row["utterance_id"]
            value=self.measure(uid,row["machine_translation"],row["proposed_translation"])
            if value is not None:
                result[uid]=value
        return result

    def report(self):
        return {"policy":POLICY,"mode":"auto","preview_sha256":self.identity,
                "nominated_occurrences":list(self.nominations),
                "projected_occurrences":[uid for uid,(_,value) in self.cache.items() if value is not None]}


def prepare(contract,rows,cfg,presentation=None):
    if (not rows or len(rows)>pressure.MAX_ROWS or not requested(cfg.schedule_aware_dwell)
            or not all(connected_units.native(r) for r in rows)
            or not any(_eligible(r) for r in rows)
            or (cfg.ass_layout=="auto" and presentation is None)):
        return None
    primary=pressure.primary_allocation(rows)
    baseline=pressure.render_allocation(contract,primary,cfg,presentation)
    if baseline["presentation"].get("status")=="measurement_unavailable":
        return None
    budgets=pressure.from_render([r for r in primary if _eligible(r)],baseline,cfg)
    nominations=dict(list(budgets.items())[:MAX_TARGETS])
    if not nominations:
        return None
    return PhysicalComparison(contract,primary,cfg,presentation,baseline,nominations)


def condition(messages,preview):
    if preview is None:
        return messages
    payload=json.loads(messages[-1]["content"])
    projection=preview.project(payload)
    if not projection:
        return messages
    result=[dict(m) for m in messages]
    payload[FIELD]=projection
    result[-1]["content"]=json.dumps(payload,ensure_ascii=False,separators=(",",":"))
    result[0]["content"]+=GUIDANCE
    return result


def validate_request(messages,*,preview=None,report=None):
    """Recompute on continuation; offline validate retained wire and metrics."""
    payload=json.loads(messages[-1]["content"])
    actual=payload.get(FIELD)
    if preview is not None:
        expected=preview.project(payload)
        if actual!=(expected or None):
            raise ValueError("Retained measured physical projection mismatch")
        report=preview.report()
    if actual is None:
        if FIELD in payload or GUIDANCE in messages[0]["content"]:
            raise ValueError("Unexpected empty measured physical projection")
        return {}
    if (not isinstance(actual,dict) or not actual or report is None
            or report.get("policy")!=POLICY or report.get("mode")!="auto"
            or messages[0]["content"].count(GUIDANCE)!=1):
        raise ValueError("Unexpected measured physical comparison")
    owned={b["constituents"][0]["utterance_id"]:b["constituents"][0]
           for b in payload["ordered_passage"] if not b.get("context_only") and not b["atomic"]}
    if not set(actual)<=set(owned) or not set(actual)<=set(report["nominated_occurrences"]):
        raise ValueError("Measured physical comparison ownership mismatch")
    for uid,value in actual.items():
        row=owned[uid]
        if not isinstance(value,dict):
            raise ValueError("Invalid measured physical comparison")
        interval=value.get("interval_s")
        target=value.get("target_cps")
        if (not isinstance(interval,list) or len(interval)!=2
                or not all(type(x) in (int,float) and math.isfinite(x) for x in interval)
                or not 0<=interval[0]<interval[1] or _seconds(interval)<=0
                or type(target) not in (int,float) or not math.isfinite(target) or target<=0):
            raise ValueError("Invalid measured physical interval")
        expected=_metric(uid,report["preview_sha256"],row["machine_translation"],
                         row["proposed_translation"],interval,target)
        if value!=expected:
            raise ValueError("Measured physical comparison metric mismatch")
    return actual

"""Bounded isolated physical contrast; no semantic or source authority.

One primary render and at most eight owner substitutions per invocation.
Actual final combined delivery remains a separate observation. Preview-only
allocations carry no semantic receipt and cannot pass the ordinary renderer.
"""
from copy import deepcopy
from dataclasses import asdict
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from nvidia_transcribe.schedule_dwell import PRESSURE_DERIVED
from nvidia_transcribe import connected_units
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_uncertainty import current_uncertainty
from nvidia_transcribe.semantic_context import current_row_context

from decimal import Decimal

FORMATS = ("ass", "srt")


def seconds(stamp):
    h, m, s = stamp.replace(",", ".").split(":")
    return Decimal(h)*3600 + Decimal(m)*60 + Decimal(s)


def merged_intervals(events):
    intervals = sorted((seconds(e["event"][0]), seconds(e["event"][1])) for e in events)
    out = []
    for lo, hi in intervals:
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(hi, out[-1][1]))
        else:
            out.append((lo, hi))
    return out


def conflicts(events):
    return {c for e in events for c in e["conflicts"] if not c.startswith(PRESSURE_DERIVED)}


def allocation_gain(before, after, members):
    """Pair actual physical events without averaging away a dense fragment.

    A selected group may split/merge its own events, but it cannot borrow
    another owner's text, introduce nonpressure conflicts, extend into new
    display time, or remove/change another owner's physical event. Position
    changes are reported; a new lane/style/speaker is not admitted here.
    """
    owners = set(members)
    if not owners or len(owners) != len(members):
        raise ValueError("Expected complete distinct owned members")
    result = {}
    for fmt in FORMATS:
        a, b = before[fmt], after[fmt]
        ax = [e for e in a["events"] if owners.intersection(e["ids"])]
        bx = [e for e in b["events"] if owners.intersection(e["ids"])]
        reasons = []
        if not ax or not bx:
            reasons.append("no_complete_display")
        if any(not set(e["ids"]) <= owners for e in ax+bx):
            reasons.append("cross_allocation_event")
        if any({i for e in group for i in e["ids"]} != owners for group in (ax, bx)):
            reasons.append("incomplete_displayed_owners")
        if a["nondisplay"] != b["nondisplay"]:
            reasons.append("nondisplay_changed")
        if [e for e in a["events"] if not owners.intersection(e["ids"])] != [
                e for e in b["events"] if not owners.intersection(e["ids"])]:
            reasons.append("other_owner_geometry_or_text_changed")
        if conflicts(bx) - conflicts(ax):
            reasons.append("new_nonpressure_conflict")
        if {tuple(e["event"][2:5]) for e in bx} - {tuple(e["event"][2:5]) for e in ax}:
            reasons.append("new_lane_style_or_speaker")
        intervals = merged_intervals(ax)
        if any(not any(lo <= seconds(e["event"][0]) <= seconds(e["event"][1]) <= hi
                       for lo, hi in intervals) for e in bx):
            reasons.append("new_display_time")
        x = max((e["cps"] for e in ax), default=None)
        y = max((e["cps"] for e in bx), default=None)
        gain = (x is not None and y is not None and x > 25 and
                ((x-y)/x >= .15 or (y <= 25 and x-y >= 2)))
        worse = (x is not None and y is not None and y-x >= 2
                 and (y > 1.1*x or x <= 25 < y))
        result[fmt] = {"before_peak": x, "after_peak": y, "gain": gain,
                       "material_worsening": worse, "protected": not reasons,
                       "reasons": reasons, "before_events": ax, "after_events": bx,
                       "positions_changed": [e["event"][5] for e in ax] !=
                                            [e["event"][5] for e in bx]}
    return {"members": list(members), "formats": result,
            "physical_gain": any(x["gain"] for x in result.values())
                and all(x["protected"] and not x["material_worsening"] for x in result.values()),
            "scope": "physical only; independently supported communicative adequacy required"}


POLICY = "isolated-allocation-physical-contrast/v1"
MAX_ROWS = 2000
MAX_OWNERS = 8
MEASURED_CRITERION = "application_measured_reading_burden"
MEANING_CRITERION = "complete_material_meaning"


def _hex(value):
    return isinstance(value,str) and len(value)==64 and all(c in "0123456789abcdef" for c in value)


def _alternatives(rows):
    return digest([[r["utterance_id"],r["machine_translation"],r["proposed_translation"]] for r in rows])


def _flags(x,y):
    gain=x>25 and ((x-y)/x>=.15 or (y<=25 and x-y>=2))
    worse=y-x>=2 and (y>1.1*x or x<=25<y)
    return gain,worse


def _proof_snapshot(events, neighbors, nondisplay):
    # Outside-owner commitments stand in for complete event sequences solely
    # for the equality comparison in allocation_gain.
    if not _hex(neighbors) or not _hex(nondisplay) or not isinstance(events,list):
        raise ValueError("Invalid physical proof inventory")
    for event in events:
        if (not isinstance(event,dict) or set(event)!={"ids","unit_ids","event","cps",
                "characters","seconds","conflicts"} or not isinstance(event["ids"],list)
                or not event["ids"] or not isinstance(event["event"],list) or len(event["event"])!=7
                or not isinstance(event["event"][-1],str) or not isinstance(event["conflicts"],list)
                or any(not isinstance(v,str) for v in event["conflicts"])):
            raise ValueError("Invalid physical proof event")
        duration=seconds(event["event"][1])-seconds(event["event"][0])
        if (duration<=0 or event["characters"]!=len(event["event"][-1])
                or event["seconds"]!=float(duration)
                or event["cps"]!=float(Decimal(event["characters"])/duration)):
            raise ValueError("Physical proof rate mismatch")
    return {"events":[*events,{"ids":[],"commitment":neighbors}],
            "nondisplay":[nondisplay]}


def validate_measurement(value, rows):
    """Authenticate the compact producer projection and its exact alternatives.

    The hashes bind the preview files; this is not an independent rerender
    or attestation of physical delivery after other selections.
    """
    if (not isinstance(value,dict) or set(value)!={"schema","context_sha256","alternatives_sha256",
            "formats","protected_gain"} or value["schema"]!=POLICY
            or not _hex(value["context_sha256"]) or value["alternatives_sha256"]!=_alternatives(rows)
            or not isinstance(value["formats"],dict) or set(value["formats"])!=set(FORMATS)):
        raise ValueError("Physical contrast binding mismatch")
    before,after={},{}
    for fmt,v in value["formats"].items():
        if (not isinstance(v,dict) or set(v)!={"before_peak","after_peak","gain","material_worsening",
                "protected","reasons","before_sha256","after_sha256","proof"}
                or not all(type(v[k]) in (int,float) and math.isfinite(v[k]) and v[k]>0
                           for k in ("before_peak","after_peak"))
                or not all(type(v[k]) is bool for k in ("gain","material_worsening","protected"))
                or not isinstance(v["reasons"],list) or any(not isinstance(x,str) for x in v["reasons"])
                or v["protected"]!= (not v["reasons"])
                or not _hex(v["before_sha256"]) or not _hex(v["after_sha256"])
                or (v["gain"],v["material_worsening"])!=_flags(v["before_peak"],v["after_peak"])):
            raise ValueError("Invalid physical contrast measurement")
        proof=v["proof"]
        if not isinstance(proof,dict) or set(proof)!={"before_events","after_events",
                "before_neighbors_sha256","after_neighbors_sha256","before_nondisplay_sha256",
                "after_nondisplay_sha256"}:
            raise ValueError("Invalid physical contrast proof")
        before[fmt]=_proof_snapshot(proof["before_events"],proof["before_neighbors_sha256"],
                                    proof["before_nondisplay_sha256"])
        after[fmt]=_proof_snapshot(proof["after_events"],proof["after_neighbors_sha256"],
                                   proof["after_nondisplay_sha256"])
    actual=allocation_gain(before,after,[r["utterance_id"] for r in rows])
    if (type(value["protected_gain"]) is not bool or value["protected_gain"]!=actual["physical_gain"]
            or any(value["formats"][fmt][k]!=actual["formats"][fmt][k] for fmt in FORMATS
                   for k in ("before_peak","after_peak","gain","material_worsening","protected","reasons"))):
        raise ValueError("Invalid physical contrast gain/protection")
    return value


def apply_measured_finding(item, measurement):
    """Add a factual readability finding only after positive semantic coverage.

    All model findings retain their binding authority. No prose inference,
    automatic minor downgrade, or gain from missing/uncertain meaning.
    """
    from nvidia_transcribe.review_execution import evaluate_findings, MAX_FINDINGS
    evaluate_findings(item)
    findings=item["findings"]
    if any(" ".join(f["criterion"].casefold().split())==MEASURED_CRITERION for f in findings):
        raise ValueError("reserved_application_physical_criterion")
    if measurement is None or not measurement["protected_gain"] or len(findings)>=MAX_FINDINGS:
        return item
    meaning=[f for f in findings if f["dimension"]=="meaning" and f["materiality"]=="consequential"]
    coverage=[f for f in meaning if f["criterion"]==MEANING_CRITERION]
    if (len(coverage)!=1 or coverage[0]["original"]!="supported" or coverage[0]["proposal"]!="supported"
            or any(f["proposal"]!="supported" for f in meaning)):
        return item
    values=measurement["formats"]
    basis="; ".join(f"{fmt}: {v['before_peak']:.2f} -> {v['after_peak']:.2f} CPS"
                    for fmt,v in values.items())
    return {**item,"findings":[*findings,{"dimension":"readability","criterion":MEASURED_CRITERION,
        "source_basis":basis+"; isolated protected preview "+digest(measurement),
        "original":"deficient","proposal":"supported","materiality":"consequential"}]}


def _eligible(row):
    return (connected_units.native(row) and connected_units.interval(row) is not None
            and not current_uncertainty(row) and not current_row_context(row)
            and not any(row.get(k) for k in ("source_lineage","source_caption_evidence",
                "source_semantic_resolution","review_source_uncertainty","source_quality_status",
                "semantic_context","condensation_applied","merged_into","fragment_suppressed",
                "overlay_suppressed","suppressed_duplicate_of","pre_overlay_translation_unit")))


class PhysicalContrast:
    """Private producer of exact counterfactual geometry for ordinary comparison."""
    def __init__(self,contract,rows,config,presentation):
        self.rows_sha256=digest(rows)
        self.contract=deepcopy(contract)
        self.contract.pop("translation_review",None)
        self.rows=deepcopy(rows)
        self.config=config
        self.presentation=deepcopy(presentation)
        from nvidia_transcribe.physical_authority import render_context_identity
        self.identity=digest({"policy":POLICY,"rows_sha256":self.rows_sha256,
            "render_context_sha256":render_context_identity(self.contract,config,presentation),
            "source":self.contract.get("source"),"source_interpretation":self.contract.get("source_interpretation"),
            "config":asdict(config),"presentation":presentation})
        self.groups=connected_units.groups(self.rows)
        for row in self.rows:
            row["translated_text"]=row.get("machine_translated_text",row.get("translated_text",""))
            row["translation_review_status"]="off"
            row.pop("translation_unit",None)
            row.pop("translation_review_passage",None)
        connected_units.bind_selected_units(self.rows,self.groups,{connected_units.uid(r) for r in self.rows})
        self.by_id={connected_units.uid(r):i for i,r in enumerate(self.rows)}
        self.admitted=None
        self.baseline=None
        self.cache={}
        self.attempted=0
        self.corrective_attempted=0
        self.abstentions={}

    def _snapshot(self,rows,members=(),presentation=None):
        try:
            return self._render_snapshot(rows,members,presentation)
        except (ValueError,OSError) as exc:
            # Optional physical evidence must fail closed, not turn a failed
            # measurement into a semantic selection or a new inference stage.
            key=("candidate" if members else "baseline")+":"+type(exc).__name__
            self.abstentions[key]=self.abstentions.get(key,0)+1
            return None

    def _render_snapshot(self,rows,members=(),presentation=None):
        from nvidia_transcribe.subtitles import _render_subtitles
        from nvidia_transcribe.pressure_delivery import physical_snapshot
        c={**self.contract,"utterances":rows}
        with TemporaryDirectory(prefix="nemovox-physical-contrast-") as d:
            rendered=_render_subtitles(c,output_dir=Path(d),episode_stem="preview",
                config=self.config,presentation_observations=self.presentation if presentation is None else presentation,
                hypothetical_members=members,delivery_relief=False)
            if (rendered["no_renderable_dialogue"]
                    or rendered["presentation"].get("status")=="measurement_unavailable"):
                return None
            files={fmt:Path(path).read_bytes() for fmt,path in rendered["outputs"].items()}
            return physical_snapshot(c,{**rendered,"files":rendered["outputs"],"subtitles":rendered["stats"]},files)

    def _admit(self):
        self.admitted=set()
        if len(self.rows)>MAX_ROWS or not self.rows:
            return
        self.baseline=self._snapshot(self.rows)
        if self.baseline is None:
            return
        ranked=[]
        for group in self.groups:
            chunk=[self.rows[i] for i in group]
            if not all(_eligible(r) for r in chunk):
                continue
            members=tuple(connected_units.uid(r) for r in chunk)
            rates=[e["cps"] for fmt in FORMATS for e in self.baseline[fmt]["events"]
                   if set(e["ids"]).intersection(members)]
            if rates and max(rates)>25:
                ranked.append((-max(rates),group[0],members))
        self.admitted={members for _,_,members in sorted(ranked)[:MAX_OWNERS]}

    def authority_measure(self,members,proposals):
        result=self.measure(members,proposals)
        if result is not None:
            return result
        members=tuple(members)
        # No known pressure opportunity => ordinary semantic comparison.
        # If the baseline failed, or an admitted owner could not be measured,
        # fail closed on physical preference, not on independent meaning repair.
        if (members not in self.admitted and self.baseline is not None) or not all(
                uid in self.by_id and _eligible(self.rows[self.by_id[uid]]) for uid in members):
            return None
        from nvidia_transcribe.physical_authority import unavailable_contrast
        wire=[{"utterance_id":uid,"machine_translation":self.rows[self.by_id[uid]]["machine_translated_text"],
               "proposed_translation":text} for uid,text in zip(members,proposals,strict=True)]
        return unavailable_contrast(self.identity,wire)

    def measure(self,members,proposals,*,corrective=False):
        members=tuple(members)
        if len(members)!=len(proposals) or any(not isinstance(v,str) or not v.strip() for v in proposals):
            raise ValueError("Invalid physical preview alternatives")
        key=(members,tuple(proposals))
        if key in self.cache:
            return deepcopy(self.cache[key])
        if self.admitted is None:
            self._admit()
        if members not in self.admitted or (self.corrective_attempted if corrective else self.attempted)>=MAX_OWNERS:
            return None
        rows=deepcopy(self.rows)
        chunk=[rows[self.by_id[uid]] for uid in members]
        if all(r["translated_text"].strip()==v.strip() for r,v in zip(chunk,proposals,strict=True)):
            return None
        if corrective:
            self.corrective_attempted+=1
        else:
            self.attempted+=1
        wire=[{"utterance_id":uid,"machine_translation":r["machine_translated_text"],
               "proposed_translation":v} for uid,r,v in zip(members,chunk,proposals,strict=True)]
        for row,proposal in zip(chunk,proposals,strict=True):
            row["translated_text"]=proposal.strip()
            row["translation_review_status"]="hypothetical_physical_preview"
        unit=connected_units.selected_unit(chunk,jointly_adjudicated=len(chunk)>1)
        for row in chunk:
            row["translation_unit"]=deepcopy(unit)
        after=self._snapshot(rows,members)
        if after is None:
            self.cache[key]=None
            return None
        self.cache[key]=measurement_from_snapshots(self.identity,wire,self.baseline,after)
        return deepcopy(self.cache[key])


def measurement_from_snapshots(context_identity,wire,before,after):
    """One canonical proof producer for isolated and combined admission."""
    members=[r["utterance_id"] for r in wire]
    result=allocation_gain(before,after,members)
    formats={}
    for fmt,v in result["formats"].items():
        if v["before_peak"] is None or v["after_peak"] is None:
            return None
        formats[fmt]={k:v[k] for k in ("before_peak","after_peak","gain","material_worsening","protected","reasons")}
        formats[fmt].update(before_sha256=before[fmt]["sha256"],after_sha256=after[fmt]["sha256"])
        formats[fmt]["proof"]={"before_events":v["before_events"],"after_events":v["after_events"],
            **{phase+"_neighbors_sha256":digest([e for e in snapshot[fmt]["events"]
                if not set(e["ids"]).intersection(members)])
               for phase,snapshot in (("before",before),("after",after))},
            **{phase+"_nondisplay_sha256":digest(snapshot[fmt]["nondisplay"])
               for phase,snapshot in (("before",before),("after",after))}}
    return validate_measurement({"schema":POLICY,"context_sha256":context_identity,
        "alternatives_sha256":_alternatives(wire),"formats":formats,
        "protected_gain":result["physical_gain"]},wire)


def physical_context_for(contract,rows,config,presentation):
    # Actual pipeline calls only after ordinary auto/dual-format/dwell admission.
    # Avoid guessing physical geometry in auto layout without measurements.
    from nvidia_transcribe.adaptive_admission import requested
    duration=(contract.get("source") or {}).get("duration_s")
    if (not rows or len(rows)>MAX_ROWS or not requested(config.schedule_aware_dwell)
            or type(duration) not in (int,float) or not math.isfinite(duration) or duration<=0
            or config.ass_layout=="auto" and presentation is None
            or not all(connected_units.native(r) for r in rows)
            or any(not isinstance(r.get("machine_translated_text"),str) for r in rows)):
        return None
    return PhysicalContrast(contract,rows,config,presentation)

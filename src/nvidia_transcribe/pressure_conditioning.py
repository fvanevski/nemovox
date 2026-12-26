"""Bounded one-pass primary-preview pressure nomination.

Only isolated, singly owned, single emitted SRT/ASS events with a common
physical interval are eligible. This is proposal conditioning, not an extra
review stage or permission to erase material meaning to achieve a budget.
"""
from collections import defaultdict
from dataclasses import replace
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from nvidia_transcribe.schedule_dwell import PRESSURE_DERIVED, lead_in_seconds
from nvidia_transcribe import connected_units
from nvidia_transcribe.adaptive_admission import requested
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.subtitles import render_subtitles

MAX_TARGETS=24
MAX_ROWS=2000
GUIDANCE=(" For targets with a physical_display_budget, prefer natural concise English "
          "that preserves all supported material propositions. The measured primary-display "
          "budget is an opportunity, not a hard semantic length cap. When a short 1-2 s "
          "clause significantly exceeds the budget (e.g., verbose multi-word titles, "
          "filler phrasing, or redundant modifiers), tighten wording into idiomatic "
          "concise English while preserving every material entity, polarity, condition, "
          "quantity, agency, relationship and uncertainty. If material meaning "
          "cannot fit, retain it. Do not drop polarity, conditions, quantity, agency, "
          "relationships or uncertainty to fit.")


def qualification_eligible(row,budget=None):
    """Initial text-only singleton stratum; a clamp may remove only display padding."""
    if budget is not None:
        source=connected_units.interval(row)
        physical=budget.get("interval_s") if isinstance(budget,dict) else None
        if (not isinstance(source,list) or not isinstance(physical,list) or len(physical)!=2
                or not all(type(x) in (int,float) and math.isfinite(x) for x in [*source,*physical])
                or round(physical[0]*100)>round(source[0]*100)
                or round(physical[1]*100)<round(source[1]*100)):
            return False
    return (connected_units.native(row) and not row.get("translation_unit_candidate")
            and not any(row.get(k) for k in ("source_lineage","source_caption_evidence",
                       "source_semantic_resolution","review_source_uncertainty",
                       "semantic_context","source_quality_status","condensation_applied",
                       "merged_into","fragment_suppressed","overlay_suppressed","suppressed_duplicate_of")))


def from_render(rows, render, cfg, *, permit_next_clamp=False):
    """Only actual emitted lineage establishes the physical opportunity."""
    if not requested(cfg.schedule_aware_dwell) or render.get("no_renderable_dialogue"):
        return {}
    by_format={}
    for fmt,key in (("srt","srt_cue_lineage"),("ass","cue_lineage")):
        groups=defaultdict(list)
        for line in render[key]:
            groups[line["occurrence_id"]].append(line)
        by_format[fmt]=groups
    candidates=[]
    for row_index, row in enumerate(rows):
        uid=connected_units.uid(row)
        if not connected_units.native(row) or row.get("translation_unit_candidate"):
            continue
        s=by_format["srt"].get(uid,[])
        a=by_format["ass"].get(uid,[])
        if len(s)!=1 or len(a)!=1:
            continue
        own=[s[0],a[0]]
        if any(x.get("disposition")!="displayed" or x.get("display_occurrence_ids")!=[uid]
               or x.get("unit_occurrence_ids")!=[uid]
               or x.get("translation_unit_id")!=(row.get("translation_unit") or {}).get("unit_id")
               or x.get("display_interval") is None
               or any(not c.startswith(PRESSURE_DERIVED)
                      and not (permit_next_clamp and c=="display_clamped_before_next_cue")
                      for c in x.get("conflicts",[]))
               for x in own):
            continue
        # Formats may differ only by their own bounded lead-in: same anchored
        # onset and end. The need is measured on the shorter (higher-pressure) one.
        anchors={(round(x["display_interval"][0]+float(lead_in_seconds(x.get("conflicts",[]))),2),
                  x["display_interval"][1]) for x in own}
        if len(anchors)!=1:
            continue
        interval=max((x["display_interval"] for x in own),key=lambda v:v[0])
        start,end=interval
        if not 0<=start<end:
            continue
        if any(x.get("display_interval") is not None and
               x["display_interval"][0]<end and start<x["display_interval"][1]
               for groups in by_format.values() for mid,lines in groups.items()
               if mid!=uid for x in lines):
            continue
        primary=row.get("machine_translated_text",row.get("translated_text",""))
        text=" ".join(primary.split())
        if not text or any(" ".join(x["text"].split())!=text for x in own):
            continue
        seconds=(round(end*100)-round(start*100))/100
        if seconds<=0 or len(text)/seconds<=cfg.target_cps+4:
            continue
        budget=min(cfg.max_chars*cfg.max_lines,math.floor(seconds*cfg.target_cps))
        if not 12<=budget<len(text):
            continue
        cps=len(text)/seconds
        candidates.append((cps,row_index,uid,{
            "schema":"primary-physical-display-budget/v1","interval_s":list(interval),
            "max_characters":budget,"primary_characters":len(text),
            "target_cps":cfg.target_cps,"primary_sha256":digest(primary)}))
    # Prioritize the highest-CPS outliers across the full episode rather than
    # truncating chronologically at early mild pressure, then return in row order.
    selected=sorted(sorted(candidates,key=lambda x:(-x[0],x[1]))[:MAX_TARGETS],key=lambda x:x[1])
    return {uid:entry for _,_,uid,entry in selected}


def preview(contract, rows, cfg, presentation=None, *, permit_next_clamp=False):
    if len(rows)>MAX_ROWS or not requested(cfg.schedule_aware_dwell):
        return {}
    if cfg.ass_layout=="auto" and presentation is None:
        return {}
    # Preview the independent primary allocation, not a previously reviewed
    # unit or an unbound pre-review MT row. This matches the qualified primary
    # render; the temporary bindings never modify the caller's rows.
    primary=[{**r,"translated_text":r.get("machine_translated_text",r.get("translated_text","")),
              "translation_review_status":"off"} for r in rows]
    for row in primary:
        row.pop("translation_unit",None)
    connected_units.bind_selected_units(primary,connected_units.groups(primary),
                                        {connected_units.uid(r) for r in primary})
    c={**contract,"utterances":primary}
    c.pop("translation_review",None)
    with TemporaryDirectory(prefix="nemovox-primary-pressure-") as directory:
        actual=render_subtitles(c,output_dir=Path(directory),episode_stem="preview",
            config=replace(cfg,constituent_srt_lines=False),formats=("srt","ass"),
            presentation_observations=presentation,delivery_relief=False)
        if actual["presentation"].get("status")=="measurement_unavailable":
            return {}
        return from_render(primary,actual,cfg,permit_next_clamp=True) if permit_next_clamp else from_render(primary,actual,cfg)


def validate(rows,budgets):
    by_id={connected_units.uid(r):r for r in rows}
    if not isinstance(budgets,dict) or len(budgets)>MAX_TARGETS:
        raise ValueError("Invalid physical display budget inventory")
    for uid,b in budgets.items():
        r=by_id.get(uid)
        if (r is None or not connected_units.native(r) or r.get("translation_unit_candidate")
                or not isinstance(b,dict)
                or set(b)!={"schema","interval_s","max_characters","primary_characters","target_cps","primary_sha256"}
                or b["schema"]!="primary-physical-display-budget/v1"
                or b["primary_sha256"]!=digest(r.get("machine_translated_text",r.get("translated_text","")))
                or b["primary_characters"]!=len(" ".join(r.get("machine_translated_text",r.get("translated_text","")).split()))
                or type(b["max_characters"]) is not int
                or not 12<=b["max_characters"]<b["primary_characters"]
                or type(b["target_cps"]) not in (float,int) or not math.isfinite(b["target_cps"])
                or b["target_cps"]<=0
                or not isinstance(b["interval_s"],list) or len(b["interval_s"])!=2
                or not all(type(x) in (int,float) and math.isfinite(x) for x in b["interval_s"])
                or not 0<=b["interval_s"][0]<b["interval_s"][1]
                or b["max_characters"]>math.floor(((round(b["interval_s"][1]*100)-round(b["interval_s"][0]*100))/100)*b["target_cps"])):
            raise ValueError("Physical display budget source binding mismatch")
    return budgets

"""A4 diagnostic source-only passage proposals and meaning-preserving display.

No reference imports, no production policy, no suppression from AED alone.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from nvidia_transcribe import connected_units, subtitles
from scripts import delivery_disposition as old
from scripts import evaluate_delivery_disposition as render

POLICIES = ("retain", "unit_mark", "passage_mark")
MAX_GAP = 2.0  # fixed exploratory coherence contrast, not an acoustic truth claim
EPS = 1e-9


def ownership(rows):
    """Closure over selected allocations, aliases, grouping and shared turn IDs."""
    ids = old.ids(rows)
    known = set(ids)
    parent = {i: i for i in ids}
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def join(a,b):
        if b not in known:
            raise ValueError("Unbound selected ownership edge: " + str(b))
        parent[root(b)] = root(a)
    turns = {}
    for row in rows:
        uid = row["id"]
        for other in ((row.get("grouped_utterance_ids") or []) +
                      [x["id"] for x in (row.get("translation_unit") or {}).get("constituents", [])]):
            join(uid, other)
        for k in ("merged_into","suppressed_duplicate_of"):
            if row.get(k):
                join(uid,row[k])
        refs = set(row.get("source_turn_ids") or [])
        if row.get("source_turn_id"):
            refs.add(row["source_turn_id"])
        for turn in refs:
            if turn in turns:
                join(uid,turns[turn])
            else:
                turns[turn] = uid
    groups=defaultdict(list)
    for i in ids:
        groups[root(i)].append(i)
    return list(groups.values())


def proposals(contract, native, tracks, duration):
    rows=contract["utterances"]
    connected_units.validate_selected_units(rows,require_complete=(
        (contract.get("translation_review") or {}).get("translation_unit_schema")==connected_units.SCHEMA))
    baseline=old.decisions(rows,tracks=tracks,duration=duration,native_rows=native)
    by_id={r["id"]:r for r in rows}
    led={r["occurrence_id"]:r for r in baseline}
    union=old.union_tracks(tracks,duration) if tracks is not None else None
    units=[]
    for members in ownership(rows):
        items=[led[i] for i in members]
        spans=[r["interval"] for r in items]
        span=[min(x[0] for x in spans),max(x[1] for x in spans)] if all(spans) else None
        veto=[]
        for r in items:
            veto.extend(x for x in r["structural_vetoes"] if x!="connected_or_grouped_owner")
            veto.extend(r["risk_vetoes"])
        # Joint closure is not permission to drop partially interpreted or
        # overlapping events. Do not use same speaker as modality evidence.
        speakers={by_id[i].get("speaker_id") for i in members}
        if len(speakers)!=1 or None in speakers or "SPK_UNK" in speakers:
            veto.append("uncertain_group_speaker")
        if not union or not span or span[0]<old.PAD_S or span[1]+old.PAD_S>duration:
            veto.append("unavailable_padded_audio")
        singing=width=0.
        if union and span:
            for r in items:
                act=r["activity"]
                if not act or act["singing_s"]<=EPS:
                    veto.append("owner_without_positive_singing")
                if act:
                    singing+=act["singing_s"]
                    width+=r["interval"][1]-r["interval"][0]
            if old.overlap(union["speech"],[span[0]-old.PAD_S,span[1]+old.PAD_S])>EPS:
                veto.append("speech_in_complete_unit_context")
            # Other native/selected occurrences inside the unit hull are
            # material competitors even if no event center overlaps.
            for other in baseline:
                if other["occurrence_id"] not in members and other["interval"] and old.overlap([other["interval"]],span)>EPS:
                    veto.append("external_owner_inside_unit")
        units.append({"owners":members,"interval":span,"speaker":next(iter(speakers)) if len(speakers)==1 else None,
                      "vetoes":sorted(set(veto)),"singing_s":singing,"owner_duration_s":width,
                      "singing_fraction":singing/width if width else None})
    units.sort(key=lambda u:(u["interval"] is None,u["interval"] or [0,0],u["owners"]))
    passages=[]
    current=[]
    for u in units:
        if u["vetoes"]:
            if current:
                passages.append(current)
                current=[]
            continue
        if current:
            prev=current[-1]
            gap=[prev["interval"][1],u["interval"][0]]
            # Only join adjacent complete units with actual singing or music
            # support across their gap; speech anywhere between vetoes joining.
            compatible=(prev["speaker"]==u["speaker"] and 0<=gap[1]-gap[0]<=MAX_GAP
                        and old.overlap(union["speech"],gap)<=EPS
                        and (gap[1]==gap[0] or old.overlap(union["music"],gap)>=gap[1]-gap[0]-EPS
                             or old.overlap(union["singing"],gap)>=gap[1]-gap[0]-EPS))
            if not compatible:
                passages.append(current)
                current=[]
        current.append(u)
    if current:
        passages.append(current)
    marked={name:set() for name in POLICIES}
    for u in units:
        if not u["vetoes"] and u["singing_fraction"]>=old.MIN_SINGING-EPS:
            marked["unit_mark"].update(u["owners"])
    records=[]
    for p in passages:
        owners=[i for u in p for i in u["owners"]]
        width=sum(u["owner_duration_s"] for u in p)
        singing=sum(u["singing_s"] for u in p)
        ratio=singing/width
        span=[p[0]["interval"][0],p[-1]["interval"][1]]
        # Fixed aggregate contrast with the existing 90% rule; no fitting.
        candidate=(ratio>=old.MIN_SINGING-EPS and
                   old.overlap(union["speech"],[span[0]-old.PAD_S,span[1]+old.PAD_S])<=EPS)
        if candidate:
            marked["passage_mark"].update(owners)
        records.append({"owners":owners,"units":[u["owners"] for u in p],
                        "interval":span,"singing_fraction":ratio,"marked":candidate})
    return {"legacy_decisions":baseline,"units":units,"passages":records,
            "marks":{k:sorted(v) for k,v in marked.items()},
            "interpretation":"Exploratory source-only modality proposals, not song-only or editorial authority."}


def event_owners(cue):
    return set(cue.display_occurrence_ids or [cue.utterance_id]) | set(cue.unit_occurrence_ids or [])


def render_mark(contract, config, observations, marked, output):
    """Decorate complete physical cues AFTER grouping/redistribution and BEFORE
    scheduling and measured placement. Never change selected text or token
    allocations. Marker itself is presentation metadata, not selected meaning.
    """
    marked=set(marked)
    known=set(old.ids(contract["utterances"]))
    if not marked<=known or any(marked.intersection(g) and not set(g)<=marked for g in ownership(contract["utterances"])):
        raise ValueError("Partial/unknown ownership marking")
    original=subtitles.assign_subtitle_lanes
    def scoped(cues,**kwargs):
        result=[]
        for cue in cues:
            owners=event_owners(cue)
            if owners and owners<=marked and not cue.unrenderable:
                result.append(replace(cue,text="♪ "+cue.text+" ♪",
                                      conflicts=[*cue.conflicts,"a4_song_marker"]))
            else:
                result.append(cue)
        return original(result,**kwargs)
    with patch.object(subtitles,"assign_subtitle_lanes",scoped):
        return render.render_arm(contract,config,observations,set(),Path(output),"a3")


def compare_mark(base,arm,marked,config):
    marked=set(marked)
    result={}
    for fmt,key in (("ass","cue_lineage"),("srt","srt_cue_lineage")):
        def inventory(report):
            events={}
            for row in report["result"][key]:
                if row["disposition"]=="displayed":
                    eid=row["display_event_id"]
                    if eid not in events:
                        events[eid]=row
            return events
        before,after=inventory(base),inventory(arm)
        missing=sorted(set(before)-set(after))
        added=sorted(set(after)-set(before))
        altered=[]
        unexpected_marks=[]
        incomplete_mark_events=[]
        new_material_conflicts=[]
        timing=[]
        marked_timing=[]
        width=[]
        actual=set()
        for eid in sorted(set(before)&set(after)):
            x,y=before[eid],after[eid]
            tagged="a4_song_marker" in y["conflicts"]
            owners=set(y["display_occurrence_ids"])
            text=y["text"]
            expected_owners=set(x["display_occurrence_ids"])|set(x["unit_occurrence_ids"] or [])
            if tagged != bool(expected_owners and expected_owners<=marked):
                incomplete_mark_events.append(eid)
            if any(k.startswith(("placement_","display_lane_saturation","split_fragment_display_saturation",
                                 "simultaneous_display_pressure","duplicate_display_replay"))
                   for k in set(y["conflicts"])-set(x["conflicts"])):
                new_material_conflicts.append(eid)
            if tagged:
                if not (text.startswith("♪ ") and text.endswith(" ♪")):
                    altered.append(eid)
                else:
                    text=text[2:-2]
                actual.update(owners)
                if not owners<=marked or not set(y["unit_occurrence_ids"] or [])<=marked:
                    unexpected_marks.append(eid)
                lines=subtitles.wrap_subtitle_lines(y["text"],config.max_chars,config.max_lines)
                original_lines=subtitles.wrap_subtitle_lines(x["text"],config.max_chars,config.max_lines)
                if (len(lines)>max(config.max_lines,len(original_lines)) or
                        max(map(len,lines))>max(config.max_chars,max(map(len,original_lines)))):
                    width.append(eid)
            if (text!=x["text"] or y["display_occurrence_ids"]!=x["display_occurrence_ids"] or
                    y.get("display_text_segments")!=x.get("display_text_segments") or
                    y["unit_occurrence_ids"]!=x["unit_occurrence_ids"]):
                altered.append(eid)
            if any(x[k]!=y[k] for k in ("display_interval","lane","ass_position","ass_bounds")):
                (marked_timing if tagged else timing).append(eid)
        delta=render.compare_arm(base,arm)[fmt]
        unmarked=sorted(marked.intersection(delta["baseline_displayed"])-actual)
        disposition_changes=[x["occurrence_id"] for x,y in zip(base["accounting"][fmt],arm["accounting"][fmt]) if x!=y]
        structural=(not(missing or added or altered or unexpected_marks or incomplete_mark_events or unmarked
                        or timing or width or disposition_changes or new_material_conflicts
                        or delta["unexpected_lost_display"] or delta["unexplained_missing"]))
        result[fmt]={"structural_pass":structural,"missing_events":missing,"new_events":added,
                     "meaning_or_ownership_changes":sorted(set(altered)),"unexpected_marks":unexpected_marks,
                     "incomplete_mark_events":incomplete_mark_events,"owner_disposition_changes":disposition_changes,
                     "new_material_conflicts":new_material_conflicts,
                     "marked_owners":sorted(actual),"proposed_displayed_but_unmarked":unmarked,
                     "unmarked_timing_or_geometry_changes":timing,"marked_timing_or_geometry_changes":marked_timing,
                     "new_wrap_limit_violations":width,"owner_delta":delta,
                     "baseline_cps_above_18_20_22":[sum(e["cps"]>v for e in base["physical"][fmt]) for v in (18,20,22)],
                     "marked_cps_above_18_20_22":[sum(e["cps"]>v for e in arm["physical"][fmt]) for v in (18,20,22)]}
    return result

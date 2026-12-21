"""C1 scratch primary-render preflight, using production serialized delivery semantics.

Research-only evidence producer. No native inference, job changes, or policy promotion.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import tarfile
from unittest.mock import patch

from nvidia_transcribe.schedule_dwell import PRESSURE_DERIVED
from nvidia_transcribe import connected_units, pressure_conditioning as pc
from nvidia_transcribe.adaptive_admission import requested
from nvidia_transcribe.delivery_validation import render_inventory
from nvidia_transcribe.studio_review import read_owned, parse_document, selected_snapshot, sha
from nvidia_transcribe.subtitles import SubtitleConfig

PRIOR_SHA = "f77d2d5652a583ef55bceead8743ceed686dfebbb01599105896ca0cff953f4c"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prior_projection(path):
    with Path(path).open("rb") as f:
        require(hashlib.file_digest(f,"sha256").hexdigest()==PRIOR_SHA,"wrong prior archive")
    with tarfile.open(path,"r:gz") as t:
        members=t.getmembers()
        require(len(members)==10 and all(x.isfile() for x in members)
                and len({x.name for x in members})==10,"bad prior archive inventory")
        data={x.name:t.extractfile(x).read() for x in members}
    manifest=json.loads(data["manifest.json"])
    require(set(data)=={"manifest.json"}|{x["path"] for x in manifest["members"]},"bad manifest inventory")
    require(all(len(data[x["path"]])==x["size"] and sha(data[x["path"]])==x["sha256"]
                for x in manifest["members"]),"bad manifest commitment")
    return json.loads(data["c1/c1-private.json"])


def validate_preview_delivery(contract, render, files):
    """Use the JSON representation consumed by the ordinary delivery validator.

    The renderer's in-memory ASS coordinates are tuples. Production writes
    metadata as JSON and its validator parses it as lists. Normalize only at
    that existing serialization boundary, not by weakening or editing any
    owner, position, interval, emitted text or physical output.
    """
    metadata={"files":render["outputs"],"subtitles":render["stats"],
              "srt_cue_lineage":render["srt_cue_lineage"],"cue_lineage":render["cue_lineage"]}
    persisted=json.loads(json.dumps(metadata,ensure_ascii=False,allow_nan=False))
    persisted_contract=json.loads(json.dumps(contract,ensure_ascii=False,allow_nan=False))
    return render_inventory(persisted_contract,persisted,files)


def pressure_reason(row, groups, rows, cfg, *, permit_clamp=False):
    uid=connected_units.uid(row)
    if not connected_units.native(row):
        return "non_native"
    if row.get("translation_unit_candidate"):
        return "connected_candidate"
    s,a=(groups[fmt].get(uid,[]) for fmt in ("srt","ass"))
    if len(s)!=1 or len(a)!=1:
        return "not_single_event_each_format"
    own=[s[0],a[0]]
    if any(x.get("disposition")!="displayed" or x.get("display_occurrence_ids")!=[uid]
           or x.get("unit_occurrence_ids")!=[uid]
           or x.get("translation_unit_id")!=(row.get("translation_unit") or {}).get("unit_id")
           or x.get("display_interval") is None for x in own):
        return "nonisolated_or_unbound_ownership"
    conflicts={v for x in own for v in x.get("conflicts",[]) if not v.startswith(PRESSURE_DERIVED)}
    # This is only a diagnostic alternative eligibility hypothesis; never permit
    # active-picture placement or unrelated conflict annotations here.
    allowed={"display_clamped_before_next_cue"} if permit_clamp else set()
    if conflicts-allowed:
        return "conflict:"+",".join(sorted(conflicts-allowed))
    interval=own[0]["display_interval"]
    if own[1]["display_interval"]!=interval:
        return "format_interval_disagreement"
    start,end=interval
    if not 0<=start<end:
        return "invalid_interval"
    if any(x.get("display_interval") is not None and x["display_interval"][0]<end and start<x["display_interval"][1]
           for f in groups.values() for other,lines in f.items() if other!=uid for x in lines):
        return "other_owner_overlap"
    primary=row.get("machine_translated_text",row.get("translated_text",""))
    text=" ".join(primary.split())
    if not text or any(" ".join(x["text"].split())!=text for x in own):
        return "primary_text_mismatch"
    seconds=(round(end*100)-round(start*100))/100
    if seconds<=0 or len(text)/seconds<=cfg.target_cps+4:
        return "not_material_pressure"
    budget=min(cfg.max_chars*cfg.max_lines,math.floor(seconds*cfg.target_cps))
    if not 12<=budget<len(text):
        return "no_admissible_budget"
    return "eligible"


def c1(root, old):
    require(root.name==old["job"],"wrong historical job")
    raw,c=selected_snapshot(root)
    require(sha(raw)==old["contract_sha256"],"historical contract changed")
    metadata=read_owned(root,"output/subtitles.metadata.json")
    require(sha(metadata)==old["metadata_sha256"],"historical metadata changed")
    cfg=SubtitleConfig(**old["render_config"])
    obs_raw=read_owned(root,"output/presentation.observations.json") if old["presentation_sha256"] else None
    require((sha(obs_raw) if obs_raw else None)==old["presentation_sha256"],"presentation changed")
    obs=parse_document(obs_raw) if obs_raw else None
    original=pc.render_subtitles
    capture={}
    def observe(contract,**kw):
        result=original(contract,**kw)
        if result.get("no_renderable_dialogue") or result["presentation"].get("status")=="measurement_unavailable":
            capture["preview_state"]="unavailable"
            return result
        rows=contract["utterances"]
        files={fmt:Path(result["outputs"][fmt]).read_bytes() for fmt in ("srt","ass")}
        inv=validate_preview_delivery(contract,result,files)
        require(all(inv["formats"][fmt]["state"]=="physical_events_reconciled" for fmt in files),"primary geometry not reconciled")
        groups={}
        for fmt,key in (("srt","srt_cue_lineage"),("ass","cue_lineage")):
            index=defaultdict(list)
            for line in result[key]:
                index[line["occurrence_id"]].append(line)
            groups[fmt]=index
        reasons={connected_units.uid(row):pressure_reason(row,groups,rows,cfg) for row in rows}
        clamp={connected_units.uid(row):pressure_reason(row,groups,rows,cfg,permit_clamp=True) for row in rows}
        expected=[uid for uid,reason in reasons.items() if reason=="eligible"][:pc.MAX_TARGETS]
        canonical=pc.from_render(rows,result,cfg)
        require(list(canonical)==expected,"diagnostic classifier disagrees with canonical")
        capture.update(preview_state="rendered",primary_physical={fmt:{"event_count":inv["formats"][fmt]["event_count"],"sha256":inv["formats"][fmt]["sha256"]} for fmt in files},
                       canonical_reasons=dict(Counter(reasons.values())),clamp_only_hypothesis_reasons=dict(Counter(clamp.values())),
                       new_clamp_only_owner_ids=[uid for uid,reason in clamp.items() if reason=="eligible" and reasons[uid]!="eligible"],
                       canonical_budget_count=len(canonical),per_owner_reasons=[{"id":uid,"canonical":reason,"clamp_only":clamp[uid]} for uid,reason in reasons.items()])
        return result
    # Interpose a read-only observer around the actual canonical scratch renderer.
    # No production module or output is edited. The original call still executes.
    with patch.object(pc,"render_subtitles",observe):
        budgets=pc.preview(c,c["utterances"],cfg,obs)
    require(budgets==old["primary_preview_budgets"],"primary nomination drift")
    require(sha(read_owned(root,"output/translated.contract.json"))==sha(raw),"historical contract changed")
    require(sha(read_owned(root,"output/subtitles.metadata.json"))==sha(metadata),"historical metadata changed")
    if obs_raw:
        require(sha(read_owned(root,"output/presentation.observations.json"))==sha(obs_raw),"historical presentation changed")
    return {"contract_sha256":sha(raw),"job":root.name,"schedule_requested":requested(cfg.schedule_aware_dwell),
            "canonical_budget_count":len(budgets),"inference_calls":0,
            "diagnostic_only":True,"diagnostic":capture or {"preview_state":"early_bypass"}}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--historical",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    require(not a.output.resolve().is_relative_to(a.historical.resolve()),"output inside historical job")
    old=prior_projection(a.archive)
    result=c1(a.historical,old)
    a.output.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(result,f,sort_keys=True,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()

"""Read-only paired report for actual archived baseline and final production bytes.

No inference, no reference subtitle access, no rerender. Semantic equivalence is
NOT inferred from ID, string equality, or a model's changed flag.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from evaluate_translation_challenger import (contract, digest, need, production_identity,
                                             read, sha, write, NAMES, MEDIA)
from scripts.evaluate_display_schedule import events, metrics


def projection(row):
    return {k: row.get(k) for k in ("id","source_text","speaker_id","source_start",
                                    "source_end","timestamp_provenance")}


def row_record(row):
    return {**projection(row), "primary": row.get("machine_translated_text"),
            "selected": row.get("translated_text"),
            "review_status": row.get("translation_review_status"),
            "source_lineage": row.get("source_lineage"),
            "translation_unit": row.get("translation_unit")}


def format_report(root, metadata, fmt, ids, *, final):
    file = root / Path(metadata["files"][fmt]).name
    result = {"sha256": sha(file), **metrics(events(file,fmt),fmt)}
    key = "cue_lineage" if fmt == "ass" else "srt_cue_lineage"
    lineage = metadata.get(key)
    if lineage is None:
        need(not final, "Current final metadata lacks format lineage")
        return {**result, "lineage": "unavailable_in_historical_artifact"}
    accounted = {x["occurrence_id"] for x in lineage}
    shown = {x["occurrence_id"] for x in lineage if x["disposition"]=="displayed"}
    if final:
        need(accounted == ids, "Final occurrence inventory not fully accounted")
        need(result["invalid_duration"] == 0, "Invalid final subtitle interval")
    shifts = [x["display_interval"][0]-x["effective_event_interval"][0]
              for x in lineage if x.get("display_interval") and x.get("effective_event_interval")
              and x["disposition"] == "displayed"]
    return {**result,"lineage_sha256":digest(lineage),"accounted":len(accounted),
            "displayed":len(shown),"unaccounted":sorted(ids-accounted),
            "unknown":sorted(accounted-ids),
            "dispositions":dict(Counter(x["disposition"] for x in lineage)),
            "min_constituent_onset_shift_s":min(shifts,default=None),
            "max_constituent_onset_shift_s":max(shifts,default=None)}


def report(root, c, *, final):
    root = Path(root)
    metadata = read(root/"subtitles.metadata.json")
    ids = {x["id"] for x in c["utterances"]}
    need(len(ids) == len(c["utterances"]), "Duplicate occurrence ID")
    review = c.get("translation_review") or {}
    return {"contract_sha256":sha(root/"translated.contract.json"),
            "metadata_sha256":sha(root/"subtitles.metadata.json"),
            "occurrences":len(ids),"review_status":review.get("status"),
            "review_counts":{k:review.get(k) for k in
                ("reviewed","changed","api_calls","comparative_calls","cache_hits","elapsed_s")},
            "review_errors":len(review.get("errors") or []),
            "deferred":len(review.get("deferred_comparison_ids") or []),
            "translation":{k:(c.get("translation") or {}).get(k) for k in
                ("total_utterances","cache_hits","elapsed_s","native_input_tokens","connected_input_tokens")},
            "total_wall_time_s":metadata.get("total_wall_time_s"),
            "subtitles":metadata.get("subtitles"),"presentation":metadata.get("presentation"),
            "conflict_records":len(metadata.get("subtitle_conflicts") or []),
            "formats":{fmt:format_report(root,metadata,fmt,ids,final=final) for fmt in ("srt","ass")}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-root",required=True)
    p.add_argument("--recording",choices=NAMES,required=True)
    p.add_argument("--baseline-dir",type=Path,required=True)
    p.add_argument("--final-dir",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    args=p.parse_args()
    identity=production_identity(args.source_root)
    b=read(args.baseline_dir/"translated.contract.json")
    f,_=contract(args.final_dir/"translated.contract.json",args.recording)
    need(b["source"]["content_sha256"]==MEDIA[args.recording],"Wrong baseline media")
    native=f.get("source_interpretation",{}).get("native_utterances",f["utterances"])
    origins={x["id"]:x for x in native}
    selected={}
    inserted=[]
    for row in f["utterances"]:
        lineage=row.get("source_lineage")
        ids=lineage["native_occurrence_ids"] if lineage else [row["id"]]
        if ids:
            for uid in ids:
                selected.setdefault(uid,[]).append(row_record(row))
        else:
            inserted.append(row_record(row))
    matches=[]
    unbound=[]
    for row in b["utterances"]:
        uid=row["id"]
        if uid in origins and projection(row)==projection(origins[uid]):
            matches.append({"native_id":uid,"baseline":row_record(row),
                            "final":selected.get(uid,[])})
        else:
            unbound.append(row_record(row))
    bound={x["native_id"] for x in matches}
    out=args.output_dir
    out.mkdir(parents=True,exist_ok=False)
    result={"identity":identity,"recording":args.recording,
            "baseline":report(args.baseline_dir,b,final=False),
            "final":report(args.final_dir,f,final=True),
            "exact_native_projection_matches":len(matches),
            "baseline_unbound":len(unbound),"final_native_unbound":len(set(origins)-bound),
            "originless_insertions":len(inserted),
            "decisions":f.get("source_interpretation",{}).get("decisions",[])}
    write(out/"metrics.json",result)
    write(out/"private-occurrence-pairs.json",{"exact_native_pairs":matches,
        "unbound_baseline":unbound,"unbound_final_native":[row_record(origins[x])
            for x in origins if x not in bound],"originless_insertions":inserted})
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()

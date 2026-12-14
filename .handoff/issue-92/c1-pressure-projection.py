"""Private C1 evidence projection; no inference, source edits, or historical rerender."""
import argparse
from collections import Counter
from decimal import Decimal
import json
import math
from pathlib import Path

from nvidia_transcribe import connected_units, pressure_conditioning
from nvidia_transcribe.delivery_validation import physical_events
from nvidia_transcribe.render_receipt import rendered_artifact_paths
from nvidia_transcribe.studio_review import read_owned, parse_document, selected_snapshot, validate_physical_delivery, sha
from nvidia_transcribe.subtitles import SubtitleConfig

EXPECTED = {
    "contract": "cb60558c8d375892e26f5af0c88d13bec52dd0ada91506bc411548ec1dddcf71",
    "ass": "16400ad0784a30ef16a5cd064d59184291898f2aa74447869affa8a52c8cd3cc",
    "srt": "99e4e0481294bc2fc09742ce92ceb955d07e20248c61f82032ca64bd700391e4",
}
JOB = "1989d67ac1114950b1960f179699c954"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def seconds(stamp):
    h, m, s = stamp.replace(",", ".").split(":")
    return Decimal(h)*3600 + Decimal(m)*60 + Decimal(s)


def project(root, out):
    require(root.name == JOB, "wrong historical job")
    require(not out.resolve().is_relative_to(root.resolve()), "output within historical job")
    raw, contract = selected_snapshot(root)
    require(sha(raw) == EXPECTED["contract"], "wrong selected contract identity")
    meta_raw = read_owned(root, "output/subtitles.metadata.json")
    meta = parse_document(meta_raw)
    validated = validate_physical_delivery(root, raw, contract)
    require(set(validated["formats"]) == {"ass", "srt"}, "missing physical format")
    paths = rendered_artifact_paths(root/"output", meta)
    files = {fmt: read_owned(root, str(paths[fmt].relative_to(root))) for fmt in ("ass","srt")}
    require(all(sha(data) == EXPECTED[fmt] for fmt,data in files.items()), "wrong physical output identity")
    metrics, geometry = {}, {}
    for fmt, data in files.items():
        events = physical_events(data, fmt)
        proof = validated["formats"][fmt]
        require(proof["state"] == "physical_events_reconciled" and len(events) == proof["event_count"], "unreconciled events")
        groups = {}
        for line in proof["lineage"]:
            if line["disposition"] == "displayed":
                groups.setdefault(line["display_event_id"], []).append(line)
        ordered = sorted(groups.items(), key=lambda pair: (pair[1][0]["display_interval"][0], pair[0]))
        require(len(ordered) == len(events), "lineage coverage mismatch")
        geom = []
        for (event_id, members), event in zip(ordered, events, strict=True):
            start, end, lane, style, speaker, position, txt = event
            duration = seconds(end)-seconds(start)
            require(duration > 0, "nonpositive physical duration")
            geom.append({"event_id":event_id, "ids":members[0]["display_occurrence_ids"],
                "unit_ids":members[0]["unit_occurrence_ids"], "interval":[start,end],
                "seconds":float(duration), "characters":len(txt), "cps":float(Decimal(len(txt))/duration),
                "lane":lane, "conflicts":sorted({c for row in members for c in row.get("conflicts",[])})})
        rates = sorted(e["cps"] for e in geom)
        require(bool(rates), "no physical events")
        metrics[fmt] = {"events":len(rates), "p50":rates[math.ceil(.50*len(rates))-1],
            "p90":rates[math.ceil(.90*len(rates))-1], "p95":rates[math.ceil(.95*len(rates))-1],
            "max":rates[-1], "above_22":sum(v>22 for v in rates), "above_25":sum(v>25 for v in rates),
            "conflicts":dict(Counter(c.split(":")[0] for e in geom for c in e["conflicts"])),
            "physical_sha256":sha(data)}
        geometry[fmt] = geom
    rows = contract["utterances"]
    cfg = SubtitleConfig(**meta["render_config"])
    try:
        obs_raw = read_owned(root, "output/presentation.observations.json")
    except FileNotFoundError:
        obs_raw = None
    expected_obs = meta.get("presentation",{}).get("observations_sha256")
    require(expected_obs == (sha(obs_raw) if obs_raw else None), "presentation identity mismatch")
    obs = parse_document(obs_raw) if obs_raw else None
    # Same production preview, temporary scratch output only. No semantic call.
    budgets = pressure_conditioning.preview(contract, rows, cfg, obs)
    pressure_conditioning.validate(rows, budgets)
    worst = sorted(geometry["ass"],key=lambda x:(-x["cps"],x["event_id"]))[:26]
    target = set(budgets)
    for e in worst:
        target.update(e["ids"])
        target.update(e["unit_ids"])
    groups = connected_units.groups(rows)
    blocks = [[connected_units.uid(rows[i]) for i in group] for group in groups]
    selected_blocks = [g for g in blocks if target.intersection(g)]
    target.update(uid for g in selected_blocks for uid in g)
    indices = {i for i,row in enumerate(rows) if connected_units.uid(row) in target}
    context = {j for i in indices for j in range(max(0,i-1),min(len(rows),i+2))}
    def projection(row):
        return {**connected_units.observation(row),
            **{k:row[k] for k in ("machine_translated_text","translation_reviewed_text","translated_text",
                                 "translation_review_status") if k in row}}
    packet = {"schema":"nemovox-c1-pressure-projection/v1","job":JOB,
        "contract_sha256":sha(raw),"metadata_sha256":sha(meta_raw),
        "presentation_sha256":expected_obs,"render_config":meta["render_config"],
        "geometry":geometry,"primary_preview_budgets":budgets,"diagnostic_blocks":selected_blocks,
        "rows":[projection(rows[i]) for i in sorted(context)],
        "scope":"exposed #88 output; no new semantic or acoustic truth; normalized physical event characters, not pixels"}
    require(sha(read_owned(root,"output/translated.contract.json")) == sha(raw), "source changed")
    require(sha(read_owned(root,"output/subtitles.metadata.json")) == sha(meta_raw), "metadata changed")
    for fmt,data in files.items():
        require(sha(read_owned(root,str(paths[fmt].relative_to(root)))) == sha(data), "physical bytes changed")
    if obs_raw is not None:
        require(sha(read_owned(root,"output/presentation.observations.json")) == expected_obs, "observations changed")
    out.mkdir(mode=0o700, parents=False, exist_ok=False)
    for name,value in (("c1-private.json",packet),("c1-summary.json",{
        "job":JOB,"contract_sha256":sha(raw),"metadata_sha256":sha(meta_raw),
        "metrics":metrics,"primary_budget_count":len(budgets),"diagnostic_blocks":len(selected_blocks),
        "diagnostic_owner_count":len(target),"context_row_count":len(context),
        "originals_unchanged":True,"inference_calls":0,"scope":packet["scope"]})):
        with (out/name).open("x",encoding="utf-8") as f:
            json.dump(value,f,ensure_ascii=False,allow_nan=False,sort_keys=True)
            f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--job",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    project(args.job,args.output)

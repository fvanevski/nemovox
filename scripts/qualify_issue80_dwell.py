#!/usr/bin/env python3
"""Frozen, CPU-only matched accepted-main/candidate physical delivery campaign.

Raw inputs, logs and output artifacts remain private. No discovery or model calls.
The operator-approved host retains at most one ordinary completed job before
results are observed. Synthetic fixtures are explicitly not natural evidence.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

from nvidia_transcribe.delivery_validation import render_inventory

BASE = "70e8387c740d637087a8520e2104c2af38210986"
FORMATS = ("srt", "ass")
FLAGS = {"max_chars":"--max-chars","max_lines":"--max-lines","min_display_s":"--min-display",
         "max_display_s":"--max-display","target_cps":"--target-cps","ass_layout":"--ass-layout",
         "raised_main_margin_v":"--ass-margin-v","ass_max_lanes":"--ass-max-lanes",
         "overlap_threshold_s":"--overlap-threshold"}


def digest(data):
    return sha256(data).hexdigest()


def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,sort_keys=True)+"\n")


def require(condition,message):
    if not condition:
        raise RuntimeError(message)


def row(uid,text,start,end,speaker="SPK_A"):
    return {"id":uid,"speaker_id":speaker,"source_text":text,"translated_text":text,
            "source_start":start,"source_end":end,
            "timestamp_provenance":{"timing_status":"full"}}


def synthetic(rows):
    return json.dumps({"source_language":"en","target_language":"en",
                       "source":{"duration_s":20},"utterances":rows}).encode()


def config_args(cfg):
    result=[]
    for k,flag in FLAGS.items():
        if k in cfg:
            result.extend([flag,str(cfg[k])])
    if cfg.get("ass_opaque_box"):
        result.append("--ass-opaque-box")
    return result


def head(root):
    return subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()


def run_case(root,work,raw,obs,cfg,enable,formats):
    work.mkdir()
    (work/"translated.contract.json").write_bytes(raw)
    if obs is not None:
        (work/"presentation.observations.json").write_bytes(obs)
    env=dict(os.environ,PYTHONPATH=f"{root}/src:{root}",PYTHONDONTWRITEBYTECODE="1")
    command=[sys.executable,"-m","nvidia_transcribe.cli","generate-subtitles","--re-render",
             "--output-dir",str(work),"--episode-stem","qualification","--formats",",".join(formats),
             "--target-language",json.loads(raw).get("target_language") or "en",*config_args(cfg)]
    if enable:
        command.append("--schedule-aware-dwell")
    t=monotonic()
    with (work/"stdout.log").open("wb") as stdout,(work/"stderr.log").open("wb") as stderr:
        result=subprocess.run(command,cwd=root,env=env,stdout=stdout,stderr=stderr,timeout=180)
    elapsed=monotonic()-t
    require(result.returncode==0,f"CLI failed: {work.name}; inspect private logs")
    require((work/"translated.contract.json").read_bytes()==raw,"selected input mutated")
    if obs is not None:
        require((work/"presentation.observations.json").read_bytes()==obs,"presentation input mutated")
    meta=json.loads((work/"subtitles.metadata.json").read_text())
    data={f:Path(meta["files"][f]).read_bytes() for f in formats}
    require(all(Path(meta["files"][f]).resolve().is_relative_to(work.resolve()) for f in formats),
            "unexpected output path")
    inv=render_inventory(json.loads(raw),meta,data,contract_sha256=digest(raw))
    require(all(inv["formats"][f]["state"]=="physical_events_reconciled" for f in formats),
            "physical reconciliation absent")
    return meta,data,{"elapsed_s":elapsed,"outputs":{f:digest(v) for f,v in data.items()},
                      "contract_sha256":digest(raw),"observations_sha256":digest(obs) if obs else None}


def owner_groups(meta,key):
    groups=defaultdict(list)
    for row in meta[key]:
        groups[row["occurrence_id"]].append(row)
    return groups


def validate_pair(old,new,formats,cfg):
    om,od,_=old
    nm,nd,_=new
    report=nm["schedule_aware_dwell"]
    applied={d["owner"] for d in report["decisions"] if d["state"]=="applied"}
    gains=[]
    for fmt in formats:
        key="srt_cue_lineage" if fmt=="srt" else "cue_lineage"
        before,after=owner_groups(om,key),owner_groups(nm,key)
        require(before.keys()==after.keys(),"owner set changed")
        for uid,prior in before.items():
            current=after[uid]
            require(len(prior)==len(current),"owner event count changed")
            if uid not in applied:
                require(prior==current,"unapplied owner changed")
                continue
            require(prior[0]["display_interval"][0]==current[0]["display_interval"][0]
                    and prior[-1]["display_interval"][1]==current[-1]["display_interval"][1],
                    "owner horizon changed")
            warning=cfg.get("target_cps",18)+4
            def rates(items):
                return [len(r["text"])/(r["display_interval"][1]-r["display_interval"][0]) for r in items]
            for a,b in zip(prior,current):
                require({k:v for k,v in a.items() if k not in ("display_interval","conflicts")}==
                        {k:v for k,v in b.items() if k not in ("display_interval","conflicts")},
                        "text, allocation, owner, position or source provenance changed")
            p,q=rates(prior),rates(current)
            require(max(p)-max(q)>=1-1e-8,"guarded peak gain absent")
            require(not any(a<=warning+1e-8 and b>warning+1e-8 for a,b in zip(p,q)),
                    "new warning crossing")
            require(all(a["display_interval"][1]==b["display_interval"][0]
                        for a,b in zip(current,current[1:])),"noncontiguous result")
            gains.append(max(p)-max(q))
        if not applied:
            require(od[fmt]==nd[fmt],"no-op bytes changed")
    return {"applied_owners":len(applied),"min_peak_gain_cps":min(gains) if gains else None,
            "state":report["state"],"examined":report["examined"],
            "budget_skipped":report["budget_skipped"]}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--control",type=Path,required=True)
    p.add_argument("--candidate",type=Path,required=True)
    p.add_argument("--expected",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--retained",type=Path,help="One preselected completed ordinary output directory")
    a=p.parse_args()
    control,candidate=a.control.resolve(),a.candidate.resolve()
    require(head(control)==BASE and head(candidate)==a.expected,"wrong comparison identities")
    out=a.output.resolve()
    out.mkdir()
    cfg={"max_chars":18,"max_lines":1,"min_display_s":.5,"target_cps":8,"ass_layout":"standard"}
    positive=row("a","Counterintuitive. Go.",1.,2.7)
    cases=[
        ("positive",synthetic([positive]),None,cfg,FORMATS,"apply"),
        ("overlap",synthetic([positive,row("b","No.",1.6,2.3,"SPK_B")]),None,cfg,FORMATS,"noop"),
        ("adequate",synthetic([row("a","Counterintuitive. Go.",1.,5.)]),None,cfg,FORMATS,"noop"),
        ("single-srt",synthetic([positive]),None,cfg,("srt",),"noop"),
        ("single-ass",synthetic([positive]),None,cfg,("ass",),"noop"),
    ]
    if a.retained is not None:
        r=a.retained.resolve()
        require(not (r/"translation.incomplete.json").exists(),"incomplete retained job")
        raw=(r/"translated.contract.json").read_bytes()
        meta=json.loads((r/"subtitles.metadata.json").read_text())
        require(meta.get("render_status") not in ("failed_no_renderable_dialogue","rendered_with_review_errors"),
                "retained job must be ordinary completed output")
        obs=(r/"presentation.observations.json").read_bytes() if (r/"presentation.observations.json").is_file() else None
        rcfg=meta["render_config"]
        require(not rcfg.get("schedule_aware_dwell"),"retained input is not ordinary")
        require(all(f in meta["files"] for f in FORMATS),"retained ordinary job must contain both formats")
        require(len(raw)<=20_000_000,"retained contract exceeds bounded campaign")
        # Reconcile retained files before comparison; no claim of historical runtime identity.
        data={f:(r/Path(meta["files"][f]).name).read_bytes() for f in FORMATS}
        inv=render_inventory(json.loads(raw),meta,data,contract_sha256=digest(raw))
        require(all(inv["formats"][f]["state"]=="physical_events_reconciled" for f in FORMATS),
                "retained artifact mismatch")
        cases.append(("ordinary-retained",raw,obs,rcfg,FORMATS,"observe"))
    dump(out/"plan.json",{"base":BASE,"candidate":a.expected,"cases":[
        {"case":n,"sha256":digest(raw),"observations":digest(obs) if obs else None,
         "config":cfg,"formats":fmts,"expect":expect} for n,raw,obs,cfg,fmts,expect in cases]})
    results=[]
    for name,raw,obs,cfg,fmts,expect in cases:
        work=out/name
        work.mkdir()
        base=run_case(control,work/"main",raw,obs,cfg,False,fmts)
        disabled=run_case(candidate,work/"disabled",raw,obs,cfg,False,fmts)
        require(base[1]==disabled[1],"disabled output differs from accepted main")
        for key in ("cue_lineage","srt_cue_lineage","render_config","subtitles","presentation"):
            require(base[0][key]==disabled[0][key],f"disabled {key} differs from main")
        enabled=run_case(candidate,work/"enabled",raw,obs,cfg,True,fmts)
        score=validate_pair(base,enabled,fmts,cfg)
        require(expect!="apply" or score["applied_owners"]>0,"positive control did not apply")
        require(expect!="noop" or not score["applied_owners"],"protected control changed")
        results.append({"case":name,"score":score,"main":base[2],"disabled":disabled[2],"enabled":enabled[2]})
        dump(out/"results.json",results)
    require(head(control)==BASE and head(candidate)==a.expected,"checkout changed during campaign")
    dump(out/"summary.json",{"base":BASE,"candidate":a.expected,"cases":results,
         "ordinary_workflow":"PASS" if a.retained else "BLOCKED_NO_RETAINED_JOB",
         "scope":"offline physical delivery; no independent natural efficacy or deployment claim"})
    return 0 if a.retained else 2


if __name__=="__main__":
    sys.exit(main())

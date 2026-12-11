"""Freeze and execute the bounded issue-83 final deterministic experiment.

The subprocess arm always uses the specified canonical source root. Actual
render outputs, lineage and failures are private; score keys are not passed
to an arm. This is a diagnostic runner, not a promotion gate.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
import time
from unittest.mock import patch

from nvidia_transcribe import subtitles as s, connected_units as cu, delivery_validation as dv
if __package__:
    from scripts import evaluate_display_schedule as evaluator
    from scripts import issue83_composition as mechanism
else:
    import evaluate_display_schedule as evaluator
    import issue83_composition as mechanism

BASE="70e8387c740d637087a8520e2104c2af38210986"
PRIOR="4295845360f7806a6745ab4ca3d7992a7e9d9de7"
ARCHIVE_SHA="dd51a65f067e665e9b8cc5cb9bacd4181a492b6fa35b57c4edbf9347d59f5f28"
ARCHIVE_MANIFEST_SHA="ac93d8d91d259b43808ac4f87b39dae941732b23f5a545a64817b507bfd04756"
EXPOSED=("audit-exposed","retained-caption","retained-exposed")
FIXTURES=Path("tests/fixtures/issue83-slice2")
MAX_ARMS=180
MAX_WALL=1800
MAX_ARM_S=60


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    return sha(Path(path).read_bytes())


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, data):
    with Path(path).open("x",encoding="utf-8") as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")


def git(root,*args):
    return subprocess.check_output(["git","-C",str(root),*args],text=True).strip()


def identity(root, commit, *, import_check=True):
    root=Path(root).resolve(strict=True)
    require(git(root,"rev-parse","HEAD")==commit,"Exact source mismatch")
    subprocess.run(["git","-C",str(root),"diff","--quiet","HEAD","--"],check=True)
    if import_check:
        require(Path(s.__file__).resolve()==root/"src/nvidia_transcribe/subtitles.py",
                "Wrong renderer import")
    return {"commit":commit,"tree":git(root,"rev-parse","HEAD^{tree}"),
            "renderer_sha256":file_sha(root/"src/nvidia_transcribe/subtitles.py")}


def arm(args):
    ident=identity(args.root,args.commit)
    require(args.arm!="A0" or args.commit==BASE,"A0 must use accepted main")
    require(args.arm=="A0" or args.commit!=BASE,"Candidate arm imported accepted main")
    require(Path(evaluator.__file__).resolve()==Path(__file__).with_name("evaluate_display_schedule.py").resolve(),
            "Wrong common evaluator")
    trials=[]
    old=s.build_display_cues
    contract=read(args.contract)
    ref=read(args.reference) if args.reference else None
    def build(*pos,**kw):
        decisions=[]
        result=mechanism.schedule_aware(old(*pos,**kw),contract,kw["config"],ref,decisions)
        trials.append(decisions)
        return result
    argv=["evaluate_display_schedule","--repo",str(args.root),"--contract",str(args.contract),
          "--config",str(args.config),"--episode-stem",args.stem,"--output",str(args.output)]
    if args.observations:
        argv+=["--observations",str(args.observations)]
    if args.arm=="A7":
        argv+=["--no-sequential-stacking"]
    with ExitStack() as stack:
        if args.arm=="A1":
            stack.enter_context(patch.object(s,"_pressure_balanced_dwell",lambda w,span,cfg,baseline:baseline))
        if args.arm=="A2":
            stack.enter_context(patch.object(s,"_phrase_boundary_penalty",lambda *p,**kw:0))
        if args.arm in ("A5","A6"):
            stack.enter_context(patch.object(s,"_phrase_boundary_penalty",mechanism.contextual_penalty))
        if args.arm in ("A4","A6"):
            require(ref is not None,"Missing witnessed schedule")
            stack.enter_context(patch.object(s,"build_display_cues",build))
        stack.enter_context(patch.object(sys,"argv",argv))
        evaluator.main()
    require(not trials or len(trials)==2 and trials[0]==trials[1],"Proposal repeat divergence")
    write(args.output/"trial.json",{"identity":ident,"arm":args.arm,
          "reference_sha256":file_sha(args.reference) if args.reference else None,
          "decisions":trials[0] if trials else [],"proposal_reproducible":True})


def arms(family):
    result=["A0","A3"]
    if family in ("S1","S2"):
        result+=["A1","A2"]
    if family in ("S1","S3","S4","S5","S6"):
        result+=["A4"]
    if family in ("S1","S2","S5"):
        result+=["A5"]
    if family=="S1":
        result+=["A6"]
    if family=="S4":
        result+=["A7"]
    return result


def _safe(name):
    p=PurePosixPath(name)
    return not p.is_absolute() and ".." not in p.parts and "." not in p.parts and str(p)==name


def prior_inputs(archive, root):
    """Authenticate every original payload before reading selected members."""
    require(Path(archive).stat().st_size==2379732 and file_sha(archive)==ARCHIVE_SHA,"Slice1 archive mismatch")
    with tarfile.open(archive,"r:gz") as t:
        members=t.getmembers()
        names=[m.name for m in members]
        require(len(names)==len(set(names))==313 and all(m.isfile() and _safe(m.name) for m in members),
                "Unsafe or incomplete slice1 archive")
        raw=t.extractfile("manifest.json").read()
        require(sha(raw)==ARCHIVE_MANIFEST_SHA,"Slice1 manifest mismatch")
        manifest=json.loads(raw)
        require(manifest["tested_source_sha"]==PRIOR and manifest["payload_count"]==312,"Wrong prior execution")
        require(set(names)=={"manifest.json",*(r["path"] for r in manifest["members"])},"Member inventory mismatch")
        for item in manifest["members"]:
            raw=t.extractfile(item["path"]).read()
            require(len(raw)==item["bytes"] and sha(raw)==item["sha256"],"Prior payload mismatch")
        freeze=json.load(t.extractfile("freeze-repair.json"))
        cases={r["key"]:r for r in freeze["cases"]}
        result=[]
        for key in EXPOSED:
            c=cases[key]
            dest=root/key
            dest.mkdir()
            # Original physical records retained as already adjudicated
            # history. Fresh A3 arm for these new comparisons is a matched
            # control under current runtime/seam, not a favorable retry.
            for name in names:
                if name.startswith("inputs/"+key+"/") or name.startswith("renders/"+key+"/candidate/"):
                    local=dest/("input" if name.startswith("inputs/") else "slice1-reference")/name.split("/",2)[2].removeprefix("candidate/")
                    local.parent.mkdir(parents=True,exist_ok=True)
                    local.write_bytes(t.extractfile(name).read())
            for k in ("contract","config","observations"):
                require(file_sha(dest/"input"/(k+".json"))==c["sha256"][k],"Prior frozen input mismatch")
            result.append({"key":key,"cohort":"exposed","family":"retained","stem":c["stem"],
                           "arms":["A3","A4","A5","A6"],"input":str(dest/"input")})
        return result


def synthetic_cases(root, dest):
    path=root/FIXTURES/"display.json"
    doc=read(path)
    require(doc["schema"]=="nemovox-83-controlled-display/v1" and len(doc["cases"])==36,
            "Wrong deterministic corpus")
    require(len({c["id"] for c in doc["cases"]})==36,"Duplicate case")
    result=[]
    for c in doc["cases"]:
        folder=dest/c["id"]/"input"
        folder.mkdir(parents=True)
        contract=deepcopy(c["contract"])
        if c.get("joint"):
            # Authored selected allocation using the canonical connected-unit
            # binding, not forged lineage. Two owned native occurrences.
            rows=contract["utterances"]
            groups=cu.nominate(rows)
            require(len(groups)==1 and len(groups[0])==len(rows),"Joint authored allocation not eligible")
            record={**cu.request_record(groups[0],[]),
                    "joint_mt":" ".join(r["translated_text"] for r in rows),"joint_input_tokens":20}
            # Bind the existing authored English and owners as one synthetic
            # proposal allocation. This fixture has no native model receipt.
            receipt = {
                "atomic_connected_allocation": True,
                "target_ids": [cu.uid(r) for r in rows],
                "proposal_allocation": [
                    {"id": cu.uid(r), "english": r["translated_text"].strip()}
                    for r in rows
                ],
                "verdict": {"choice": "proposal"},
            }
            for r in rows:
                r["translation_unit_candidate"]=deepcopy(record)
                r["translation_review_status"]="corrected"
                r["translation_review_passage"]=deepcopy(receipt)
            cu.bind_selected_units(rows,[list(range(len(rows)))],{cu.uid(r) for r in rows})
            cu.validate_selected_units(rows,require_complete=True)
        write(folder/"contract.json",contract)
        write(folder/"config.json",c["config"])
        if c.get("observations") is not None:
            write(folder/"observations.json",c["observations"])
        result.append({"key":c["id"],"cohort":"synthetic","family":c["family"],"stem":"trial",
                       "input":str(folder),"arms":arms(c["family"]),
                       "pixel_regions":c.get("pixel_regions",[]),"pixel_times":c.get("pixel_times",[])})
    require(sum(len(c["arms"]) for c in result)==156,"Arm inventory drift")
    return result


def natural_cases(inventory, dest, exposure_hashes):
    if not inventory:
        return [],{"state":"BLOCKED_NATURAL","reason":"no admissible new retained inventory"}
    doc=read(inventory)
    require(doc.get("schema")=="nemovox-83-natural-inventory/v1" and doc.get("exposure_inventory_complete") is True,
            "Incomplete natural exposure inventory")
    require(isinstance(doc.get("exposed_source_hashes"),list) and all(
            isinstance(v,str) and len(v)==64 for v in doc["exposed_source_hashes"]),"Missing exposure commitments")
    excluded=set(doc["exposed_source_hashes"])|exposure_hashes
    result=[]
    for c in sorted(doc["cases"],key=lambda x:x["source_sha256"]):
        if len(result)==2:
            break
        source=c["source_sha256"]
        require(len(source)==64 and source not in excluded,"Exposed/duplicate natural recording")
        require(c["independence_evidence"] and c["source_relative_evidence"],"Natural evidence not established")
        name="natural-"+str(len(result)+1)
        folder=dest/name/"input"
        folder.mkdir(parents=True)
        for k in ("contract","config","observations","source_relative_evidence","independence_evidence"):
            if k not in c.get("files",{}):
                require(k=="observations","Missing natural input")
                continue
            f=Path(c["files"][k])
            require(file_sha(f)==c["sha256"][k],"Natural input hash mismatch")
            (folder/(k+".json")).write_bytes(f.read_bytes())
        contract=read(folder/"contract.json")
        require(contract["source"]["content_sha256"]==source and len(contract["utterances"])<=2000,
                "Wrong recording identity or size")
        excluded.add(source)
        result.append({"key":name,"cohort":"natural_pending_central","family":"natural","stem":"trial",
                       "input":str(folder),"arms":["A0","A3","A4","A5","A6"]})
    return result,{"state":"PENDING_CENTRAL_INDEPENDENCE" if result else "BLOCKED_NATURAL",
                   "count":len(result),"inventory_sha256":file_sha(inventory)}


def pixel_probe(ass_path,t,regions,frame_path):
    """Actual ffmpeg/libass glyph occupancy on a black synthetic plate.
    Regions are authored mask truth, not evidence of natural captions.
    """
    w,h=960,540
    raw=subprocess.check_output(["ffmpeg","-nostdin","-v","error","-f","lavfi","-i",
        f"color=c=black:s={w}x{h}:r=100","-vf",
        f"setpts=PTS+{mechanism.ticks(t)}/100/TB,ass={ass_path.name}","-frames:v","1",
        "-fps_mode","passthrough","-f","rawvideo","-pix_fmt","gray","-threads","1","pipe:1"],
        cwd=ass_path.parent,timeout=20)
    require(len(raw)==w*h,"Wrong synthetic pixel frame size")
    with frame_path.open("xb") as f:
        f.write(raw)
    # Gray black may be 0 or 16 depending on native range. The lowest
    # value is the background for these authored plates.
    black=min(raw)
    pixels=[(i%w,i//w) for i,v in enumerate(raw) if v>black+8]
    overlap=sum(any(a*w<=x<c*w and b*h<=y<d*h for a,b,c,d in regions) for x,y in pixels)
    return {"time_s":t,"frame_sha256":sha(raw),"frame_file":frame_path.name,
            "frame_size":[w,h],"foreground_pixels":len(pixels),
            "mask_intersection_pixels":overlap,
            "bounds":[min(x for x,y in pixels),min(y for x,y in pixels),
                      max(x for x,y in pixels),max(y for x,y in pixels)] if pixels else None}


def run_arm(root,control,commit,case,label,dest,deadline):
    current=control if label=="A0" else root
    rev=BASE if label=="A0" else commit
    inp=Path(case["input"])
    out=dest/label
    argv=[sys.executable,str(Path(__file__).resolve()),"arm","--root",str(current),
          "--commit",rev,"--arm",label,"--contract",str(inp/"contract.json"),
          "--config",str(inp/"config.json"),"--stem",case["stem"],"--output",str(out)]
    if (inp/"observations.json").is_file():
        argv+=["--observations",str(inp/"observations.json")]
    if label in ("A4","A6"):
        ref_label="A3" if label=="A4" else "A5"
        ref=dest/ref_label/"private-lineage.json"
        ref_receipt=dest/(ref_label+".receipt.json")
        if not ref.is_file() or not (ref.parent/"trial.json").is_file() or not ref_receipt.is_file() or read(ref_receipt)["state"]!="COMPLETE":
            return {"arm":label,"state":"BLOCKED_REFERENCE"}
        argv+=["--reference",str(ref)]
    remaining=deadline-time.monotonic()
    if remaining<=0:
        return {"arm":label,"state":"BLOCKED_CEILING"}
    env={**os.environ,"PYTHONPATH":f"{current}/src:{current}","PYTHONDONTWRITEBYTECODE":"1"}
    start=time.monotonic()
    with (dest/(label+".log")).open("xb") as log:
        try:
            p=subprocess.run(argv,cwd=current,env=env,stdout=log,stderr=subprocess.STDOUT,
                             timeout=min(MAX_ARM_S,remaining))
            rc=p.returncode
        except subprocess.TimeoutExpired:
            rc=124
    receipt={"arm":label,"source":rev,"argv":argv,"exit":rc,"wall_s":time.monotonic()-start,
             "state":"COMPLETE" if rc==0 else "FAILED"}
    if rc==0:
        metrics=read(out/"metrics.json")
        receipt["reconciled"]=all(x=="physical_events_reconciled" for x in metrics["physical_reconciliation"].values())
        receipt["reproducible"]=metrics["lineage_reproducible"] and metrics["input_unchanged"] and all(
            x["byte_reproducible"] for x in metrics["formats"].values())
        if not receipt["reconciled"] or not receipt["reproducible"]:
            receipt["state"]="FAILED"
        if case.get("pixel_times"):
            try:
                receipt["pixels"]=[pixel_probe(out/"first"/(case["stem"]+".en.ass"),t,case["pixel_regions"],
                                                out/("pixel-%06d.gray"%mechanism.ticks(t)))
                                   for t in case["pixel_times"]]
            except (ValueError,OSError,subprocess.SubprocessError) as exc:
                receipt["pixel_error"]=type(exc).__name__
                receipt["state"]="FAILED"
    return receipt


def run(args):
    root,control=args.root.resolve(),args.control.resolve()
    ids={"candidate":identity(root,args.commit),"control":identity(control,BASE,import_check=False)}
    out=args.output
    out.mkdir(mode=0o700)
    inputs=out/"cases"
    inputs.mkdir()
    cases=synthetic_cases(root,inputs)
    prior_state={"state":"BLOCKED_PRIOR_ARCHIVE"}
    if args.prior_archive:
        try:
            retained=prior_inputs(args.prior_archive,inputs)
        except (ValueError,OSError,KeyError,tarfile.TarError) as exc:
            prior_state["reason"]=str(exc)
        else:
            cases+=retained
            prior_state={"state":"AUTHENTICATED","sha256":ARCHIVE_SHA}
    exposure={read(Path(c["input"])/"contract.json")["source"]["content_sha256"] for c in cases if c["cohort"]=="exposed"}
    # An absent/invalid inventory is a blocker for this evidence class only.
    try:
        natural,natural_state=natural_cases(args.natural_inventory,inputs,exposure)
    except (ValueError,OSError,KeyError,TypeError) as exc:
        natural,natural_state=[],{"state":"BLOCKED_NATURAL","reason":str(exc)}
    cases+=natural
    count=sum(len(c["arms"]) for c in cases)
    require(count<=MAX_ARMS,"Frozen display arm ceiling")
    frozen={str(p.relative_to(out)):file_sha(p) for p in sorted(inputs.rglob("*.json"))}
    plan={"source":ids,"fixture_sha256":file_sha(root/FIXTURES/"display.json"),
          "score_key_sha256":file_sha(root/FIXTURES/"boundary-keys.json"),
          "producer_sha256":file_sha(__file__),"mechanism_sha256":file_sha(mechanism.__file__),
          "evaluator_sha256":file_sha(evaluator.__file__),"prior":prior_state,"natural":natural_state,
          "cases":cases,"planned_arms":count,"input_hashes":frozen,"wall_ceiling_s":MAX_WALL,
          "inference_calls_requested":0}
    write(out/"freeze.json",plan)
    begin=time.monotonic()
    deadline=begin+MAX_WALL
    results=[]
    for case in cases:
        dest=inputs/case["key"]/"arms"
        dest.mkdir()
        for label in case["arms"]:
            r=run_arm(root,control,args.commit,case,label,dest,deadline)
            write(dest/(label+".receipt.json"),r)
            results.append({"key":case["key"],"cohort":case["cohort"],**r})
    unchanged=all(file_sha(out/p)==h for p,h in frozen.items())
    write(out/"campaign.json",{"input_unchanged":unchanged,"plan_sha256":file_sha(out/"freeze.json"),
          "results":results,"elapsed_s":time.monotonic()-begin,"inference_calls_requested":0,
          "natural":natural_state,"prior":prior_state,"all_complete":all(r["state"]=="COMPLETE" for r in results)})
    require(unchanged,"Frozen inputs mutated")
    require(time.monotonic()-begin<=MAX_WALL,"Deterministic campaign elapsed ceiling exceeded")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    for key in ("arm","run"):
        a=sub.add_parser(key)
        a.add_argument("--root",type=Path,required=True)
        a.add_argument("--commit",required=True)
        a.add_argument("--output",type=Path,required=True)
        if key=="arm":
            a.add_argument("--arm",choices=tuple("A"+str(i) for i in range(8)),required=True)
            for x in ("contract","config","observations","reference"):
                a.add_argument("--"+x,type=Path,required=x in ("contract","config"))
            a.add_argument("--stem",required=True)
        else:
            a.add_argument("--control",type=Path,required=True)
            a.add_argument("--prior-archive",type=Path)
            a.add_argument("--natural-inventory",type=Path)
    args=p.parse_args()
    os.umask(0o077)
    (arm if args.action=="arm" else run)(args)


if __name__=="__main__":
    main()

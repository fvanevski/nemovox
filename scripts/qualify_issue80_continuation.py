"""One continuation of the frozen #80 slice-3 campaign; no upstream replay.

Original production source and original qualification functions are unchanged.
Only the incomplete task inventory is executable here. Prior evidence is
read-only, and a durable exclusive claim prevents a second continuation.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import time
from unittest.mock import patch
from urllib.parse import urlsplit

from scripts import qualify_issue80_final as frozen
from scripts.reference_qc import require, read, sha_file, write_new
from scripts.semantic_evidence import admit_source

TESTED = "630439549dbece042ef22e969380d79e4d94a9cf"
TESTED_TREE = "c6c26bb850899ac705fababd058f6ed72b1ed0c0"
ARCHIVE_SHA = "90a37b803263eb99e560b3318377ef661d8041e5098afadd1234597724c930ee"
ARCHIVE_BYTES = 6169011
MANIFEST_SHA = "cd6522cfae390b66d6308b3aac762424531160be62653d9acc57705d4a4da641"
PLAN_SHA = "fbf0a83d5c5d1baec0f2e0cb5f722c2812143daf0f28f3237ac87fdacde5f635"
SUMMARY_SHA = "a2069b57aa21ca674108d2d9f763661a61bb6b0d0207f0cbfa296902ec6df6e2"
NATIVE_PLAN_SHA = "55842304d5c0379bf3f039bc2bc1e40c0c19dc70dc3273ccc1ab79fcc97d098a"
PRIOR_COST = {"reserved":48,"work_tokens":211269,"native_wall_s":215.1226963079971}
PRIOR_ELAPSED = 1828.9279034489882
PRIOR_IDENTITY = "0c2e2a7914b1e45594362f0356e1cd7107857f5fb94896449876b79bf3c36598"
PRIOR_COMPLETED = tuple(
    [f"c{i:02d}/{m}" for i in range(1,9) for m in frozen.MODES]
    + ["c09/off","c09/compact"])
PRESSURES = tuple(f"p{i:02d}" for i in range(1,9))
NATIVES = tuple(f"n{i:02d}" for i in range(1,7))
REMOTES = ("c10","c11","c12")
TASKS = tuple([f"{p}/{m}" for p in PRESSURES for m in ("pressure_off","pressure_on")]
    + [f"{n}/{m}" for n in NATIVES for m in ("acquisition","off","compact")]
    + [f"{c}/{m}" for c in REMOTES for m in ("off","compact")])
CLAIM = "issue80-slice3-continuation.claim.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def regular(path):
    path = Path(path).absolute()
    require(path.is_file() and not path.is_symlink() and path.resolve()==path,
            "Expected original regular file without symlink traversal")
    return path


class PriorArchive:
    """Authenticate the accepted private archive, never extract it."""
    def __init__(self, path):
        path=regular(path)
        require(path.stat().st_size==ARCHIVE_BYTES and sha_file(path)==ARCHIVE_SHA,
                "Prior archive identity mismatch")
        self.tar=tarfile.open(path,"r:gz")
        try:
            members=self.tar.getmembers()
            names=[m.name for m in members]
            require(len(names)==1325 and len(set(names))==len(names)
                    and all(m.isfile() and not PurePosixPath(m.name).is_absolute()
                        and ".." not in PurePosixPath(m.name).parts
                        and str(PurePosixPath(m.name))==m.name for m in members),
                    "Prior archive inventory mismatch")
            manifest=self.tar.extractfile("manifest.json").read()
            require(sha(manifest)==MANIFEST_SHA,"Prior manifest identity mismatch")
            entries=json.loads(manifest)["artifacts"]
            self.entries={item["path"]:item for item in entries}
            require(len(entries)==len(self.entries)==1324 and set(self.entries)==set(names)-{"manifest.json"},
                    "Prior manifest inventory mismatch")
        except BaseException:
            self.tar.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.tar.close()

    def bytes(self,name,expected=None):
        item=self.entries[name]
        b=self.tar.extractfile(name).read()
        require(len(b)==item["bytes"] and sha(b)==item["sha256"]
                and (expected is None or sha(b)==expected),"Prior payload identity mismatch: "+name)
        return b

    def json(self,name,expected=None):
        return json.loads(self.bytes(name,expected))

    def original(self,root,relative):
        entry=self.entries["final/"+relative]
        path=regular(root/relative)
        require(path.stat().st_size==entry["bytes"] and sha_file(path)==entry["sha256"],
                "Retained original changed: "+relative)
        return path


def absent(path):
    return not os.path.lexists(path)


def reconcile_startup(prior,archive,output):
    """Positive no-dispatch evidence, not simply absence of a terminal."""
    arm=prior/"c10/off"
    for name in ("cost.json","lifecycle.json","report.json","checkpoint.json",
                 "runtime.json","provider.json","call-001.fixture.json","call-001.request.json",
                 "call-002.intent.json","call-002.request.json"):
        archive.original(prior,"c10/off/"+name)
    cost=read(arm/"cost.json")
    lifecycle=read(arm/"lifecycle.json")
    report=read(arm/"report.json")
    require(cost["terminal"] is False and cost["attempts"]==[]
            and cost["cost"]=={"reserved":1,"work_tokens":0,"native_wall_s":0.0}
            and report["native_attempts"]==[] and report["status"]=="completed_with_errors"
            and len(lifecycle)==1 and lifecycle[0]["ready"] is False
            and lifecycle[0]["stage_completed"] is False and lifecycle[0]["gpu_restored"] is True,
            "Prior failed arm is not the admitted startup-only failure")
    journal_names=(".checkpoint.json.ninfer-inflight",".checkpoint.json.ninfer-terminal",
                   ".checkpoint.json.basalt-inflight")
    require(all(absent(arm/n) for n in journal_names)
            and not any(arm.glob("call-002.*.start.jsonl"))
            and not any(arm.glob("call-002.*.done.jsonl"))
            and absent(arm/"call-002.response.json") and absent(arm/"call-002.terminal.json")
            and not any(arm.glob("call-003*")),"Native attempt or later execution found")
    receipt=archive.json("failed-owned-startup.json")
    owned=Path(receipt["owned_scratch"])
    require(owned.is_absolute() and owned.is_dir() and not owned.is_symlink()
            and owned.resolve()==owned,"Original owned startup scratch unavailable")
    request=regular(owned/"requests-private.jsonl")
    worker=regular(owned/"worker-private.log")
    config=regular(owned/"selected.toml")
    r=receipt["request_log"]; w=receipt["startup_log"]
    require(request.stat().st_size==r["bytes"] and sha_file(request)==r["sha256"]
            and worker.stat().st_size==w["original_bytes"] and sha_file(worker)==w["original_sha256"]
            and sha_file(config)==receipt["verified_private_config_sha256"],
            "Original startup log/config commitment mismatch")
    rows=[json.loads(line) for line in request.read_bytes().splitlines()]
    require(len(rows)==1 and rows[0]["event"]=="startup_config","Original native log is not startup-only")
    require("Device budget cannot hold model weights and required execution resources" in
            worker.read_text(encoding="utf-8"),"Original device planning rejection absent")
    first=read(arm/"call-001.fixture.json")["request_sha256"]
    failed=read(arm/"call-002.intent.json")
    require(failed["reservation"]==1 and
            frozen.digest(read(arm/"call-001.request.json"))==first and
            frozen.digest(read(arm/"call-002.request.json"))==failed["request_sha256"],
            "Original wire/intent binding mismatch")
    result={"classification":"PROVEN_STARTUP_BEFORE_NATIVE_DISPATCH",
            "original_wrapper_terminal":False,"original_reservation_retained":1,
            "request_log":{"sha256":sha_file(request),"bytes":request.stat().st_size,
                           "events":[row["event"] for row in rows]},
            "worker_log":{"sha256":sha_file(worker),"bytes":worker.stat().st_size,
                          "device_budget_rejection":True},
            "config_sha256":sha_file(config),"journal_absent":list(journal_names),
            "original_release_verified":True,"expected_wire":[first,failed["request_sha256"]]}
    write_new(output/"startup-reconciliation.json",result)
    return result


def admit_prior(prior,archive,output):
    require(prior.is_dir() and prior.resolve()==prior.absolute()
            and not prior.is_symlink(),"Original campaign directory unavailable")
    plan=archive.json("final/plan.json",PLAN_SHA)
    summary=archive.json("final/summary.json",SUMMARY_SHA)
    native=archive.json("final/native-plan.json",NATIVE_PLAN_SHA)
    for path in ("plan.json","summary.json","controlled-input.json","pressure-input.json",
                 "references.json","native-plan.json","prepared/index.json","media/index.json",
                 "failure.json"):
        archive.original(prior,path)
    require(plan["source"]["commit"]==TESTED and plan["runtime"]["identity"]==PRIOR_IDENTITY
            and plan["limits"]==frozen.LIMITS and plan["arm_limits"]==frozen.ARM_LIMITS
            and summary["plan_sha256"]==PLAN_SHA and summary["state"]=="INCOMPLETE"
            and summary["cost"]==PRIOR_COST and summary["elapsed_s"]==PRIOR_ELAPSED
            and {k for k in summary["results"] if k.startswith("c")}==set(PRIOR_COMPLETED)
            and all(summary["results"][k]["state"]=="COMPLETE_FOR_CENTRAL_REVIEW"
                    and summary["results"][k]["zero_call_continuation"] for k in PRIOR_COMPLETED),
            "Prior plan, accounting or completion inventory mismatch")
    for key in TASKS:
        if key!="c10/off":
            require(absent(prior/key),"Unadjudicated later execution already present")
    controls=archive.json("final/controlled-input.json",plan["controlled_sha256"])
    pressures=archive.json("final/pressure-input.json",plan["pressure_sha256"])
    archive.bytes("final/references.json",plan["rubrics_sha256"])
    # Re-derive exact authored contracts from the unchanged producer, not
    # substitute inputs or score them; the stored bytes remain authoritative.
    require(controls==[{k:v for k,v in frozen.controlled(i).items() if k!="rubric"}
                       for i in range(len(frozen.CASES))],"Frozen controlled cases changed")
    def pressure_projection(i):
        p=frozen.pressure(i)
        return json.loads(json.dumps({**{k:v for k,v in p.items() if k not in ("rubric","config")},
                                      "config":asdict(p["config"])}))
    require(pressures==[pressure_projection(i) for i in range(len(frozen.PRESSURE))],
            "Frozen pressure cases changed")
    require(tuple(x["name"] for x in native)==NATIVES,"Frozen native cohort changed")
    inputs={}
    for item in native:
        name=item["name"]
        require(item["status"]=="PREPARED","Prepared native input unavailable")
        cpath=archive.original(prior,f"prepared/{name}/translated.json")
        media=archive.original(prior,f"media/{name}/media.mkv")
        contract=read(cpath)
        require(sha_file(cpath)==item["contract_sha256"] and sha_file(media)==item["media_sha256"]
                and contract["source"]["content_sha256"]==item["media_sha256"]
                and Path(contract["source"]["path"])==media
                and frozen.nominate(contract,frozen.RECIPES[name])==(item["target"],item["request"]),
                "Frozen native identity or nomination mismatch")
        # Never reconstruct ASR, MT or media. The actual original media path is retained.
        inputs[name]=(contract,media,item)
    recovery=reconcile_startup(prior,archive,output)
    return plan,controls,pressures,inputs,recovery


def check_source(root,commit):
    receipt=admit_source(root,commit)
    def git(*args):
        return subprocess.check_output(["git","-C",str(root),*args],text=True).strip()
    require(git("rev-parse",TESTED+"^{tree}")==TESTED_TREE,"Tested tree mismatch")
    require(not git("status","--porcelain"),"Continuation source not clean")
    paths=git("diff","--name-only",TESTED,commit,"--").splitlines()
    allowed={"scripts/qualify_issue80_continuation.py","tests/test_issue80_continuation.py"}
    require(all(p.startswith(".handoff/issue-80/") or p in allowed for p in paths),
            "Production or original producer changed")
    require(Path(frozen.__file__).resolve()==(root/"scripts/qualify_issue80_final.py").resolve()
            and Path(__file__).resolve()==(root/"scripts/qualify_issue80_continuation.py").resolve(),
            "Continuation producer import misbinding")
    return {**receipt,"tree":git("rev-parse","HEAD^{tree}"),"tested_source":TESTED,
            "tested_tree":TESTED_TREE,"changed_paths":paths}


def capacity(output,name,port):
    """Read-only observations. The ordinary owned lifecycle still admits capacity."""
    commands=[
        ["nvidia-smi","--query-gpu=index,name,memory.total,memory.free","--format=csv,noheader,nounits"],
        ["nvidia-smi","--query-compute-apps=pid,process_name,used_gpu_memory","--format=csv,noheader,nounits"],
        ["ss","-H","-ltn",f"sport = :{port}"],
    ]
    data=[]
    for command in commands:
        p=subprocess.run(command,capture_output=True,text=True,check=False,timeout=15)
        data.append({"command":command,"exit":p.returncode,"stdout":p.stdout,"stderr":p.stderr})
    write_new(output/name,data)
    require(all(x["exit"]==0 for x in data) and bool(data[0]["stdout"].strip())
            and not data[-1]["stdout"].strip(),"GPU observation or owned endpoint release unproved")


def bounds(total,started,*,before=False):
    require(all(total[k]>=PRIOR_COST[k] and total[k]<=frozen.LIMITS[k] for k in PRIOR_COST)
            and time.monotonic()-started<=frozen.LIMITS["elapsed_s"],"Cumulative original ceiling reached")
    if before:
        require(all(total[k]<frozen.LIMITS[k] for k in PRIOR_COST),"No residual dispatch budget")


def retry_wire(index,kwargs,expected):
    if index<len(expected):
        require(frozen.digest(kwargs)==expected[index],
                "Recovered c10/off would dispatch a different frozen request")


def run_reconciled_arm(*args,expected_wire,**kwargs):
    # Guard the first two logical calls *before* the original wrapper writes
    # a new fixture or reserves/dispatches inference. Other calls unchanged.
    class Guarded(frozen.MatchedClient):
        def complete(self,**wire):
            retry_wire(self.calls,wire,expected_wire)
            return super().complete(**wire)
    # Include the failed startup reservation in c10/off's original per-arm cap.
    with patch.object(frozen,"MatchedClient",Guarded), patch.dict(
            frozen.ARM_LIMITS,{"reserved":frozen.ARM_LIMITS["reserved"]-1}):
        return frozen.run_arm(*args,**kwargs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","registry","prior-root","prior-archive","output-dir"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--commit",required=True)
    args=p.parse_args()
    os.umask(0o077)
    start=time.monotonic()
    started=start-PRIOR_ELAPSED
    root=frozen.private_dir(args.output_dir.absolute())
    prior=args.prior_root.absolute()
    total=dict(PRIOR_COST); results={}; current="admission"; state="BLOCKED_ADMISSION"
    plan_hash=None; claimed=False
    try:
        source=check_source(args.root.resolve(),args.commit)
        with PriorArchive(args.prior_archive) as archive:
            plan,controls,pressures,native,recovery=admit_prior(prior,archive,root)
        registry_sha=sha_file(regular(args.registry))
        require(registry_sha==plan["registry_sha256"],"Frozen registry drift")
        registry=frozen.load_model_resources(args.registry)
        resource=registry.resolve("translation_review",require_local_paths=True)
        visual=registry.resolve("visual_inspection")
        acoustic=registry.resolve("asr")
        runtime=frozen.observe_runtime(resource,root/"runtime-observation.json")
        observed=read(root/"runtime-observation.json")
        require(runtime==plan["runtime"]
                and observed["observations"]==[plan["runtime"],plan["runtime"]]
                and observed["changed_components"]==[],"Frozen runtime drift")
        port=urlsplit(resource.endpoint).port
        require(type(port) is int,"Owned endpoint port unavailable")
        capacity(root,"capacity-before.json",port)
        time.sleep(2)
        capacity(root,"capacity-confirmation.json",port)
        bounds(total,started,before=True)
        # The original artifact tree is read-only. One durable sibling claim
        # is exclusively created and is never cleared, even on failure.
        claim=prior.parent.parent/CLAIM
        require(absent(claim),"Continuation already claimed; preserve and return existing evidence")
        write_new(root/"plan.json",{"source":source,"original_plan_sha256":PLAN_SHA,
            "original_summary_sha256":SUMMARY_SHA,"original_archive_sha256":ARCHIVE_SHA,
            "original_native_plan_sha256":NATIVE_PLAN_SHA,"registry_sha256":registry_sha,
            "runtime":runtime,"prior_cost":PRIOR_COST,"prior_elapsed_s":PRIOR_ELAPSED,
            "limits":frozen.LIMITS,"arm_limits":frozen.ARM_LIMITS,"schedule":TASKS,
            "order_reason":"independent M15 then native acquisition/reuse/advisory then remaining remote pairs",
            "startup_reconciliation_sha256":sha_file(root/"startup-reconciliation.json"),
            "no_upstream_replay":True,"no_completed_arm_replay":True})
        plan_hash=sha_file(root/"plan.json")
        write_new(claim,{"source":args.commit,"plan_sha256":plan_hash,
                         "output_dir":str(root),"original_archive_sha256":ARCHIVE_SHA})
        claimed=True; state="INCOMPLETE"
        write_new(root/"claim.json",read(claim))
        def begin(key,folder):
            nonlocal current
            current=key
            require(sha_file(args.registry)==registry_sha,"Frozen registry drift")
            bounds(total,started,before=True)
            capacity(folder,"capacity-before-"+key.split("/")[-1]+".json",port)
        def end(key,folder,result):
            results[key]=result
            capacity(folder,"capacity-after-"+key.split("/")[-1]+".json",port)
            cost_path=folder/key.split("/")[-1]/"cost.json"
            if cost_path.is_file():
                cost=read(cost_path)["cost"]
                extra=1 if key=="c10/off" else 0
                require(all(cost[k]+(extra if k=="reserved" else 0)<=v
                            for k,v in frozen.ARM_LIMITS.items()),"Original per-arm ceiling exceeded")
            bounds(total,started)
        def arm(folder,mode,c,o,first,matched,**kw):
            key=folder.name+"/"+mode
            begin(key,folder)
            params=(folder,mode,c,o,first,resource,visual,acoustic,runtime,total,started,matched)
            result=(run_reconciled_arm(*params,expected_wire=recovery["expected_wire"],**kw)
                    if key=="c10/off" else frozen.run_arm(*params,**kw))
            end(key,folder,result)
        for item in pressures:
            name=item["name"]; folder=frozen.private_dir(root/name); c=item["contract"]
            cfg=frozen.SubtitleConfig(**{**item["config"],"play_res":tuple(item["config"]["play_res"])})
            budgets=frozen.pressure_conditioning.preview(c,frozen.primary_rows(c),cfg)
            write_new(folder/"budgets.json",budgets)
            for mode in ("pressure_off","pressure_on"):
                arm(folder,mode,c,{},None,{},budgets=budgets,render_cfg=cfg)
        for name in NATIVES:
            c,media,item=native[name]; folder=frozen.private_dir(root/name)
            begin(name+"/acquisition",folder)
            require(sha_file(media)==item["media_sha256"],"Native media changed before acquisition")
            directory=frozen.private_dir(folder/"acquisition")
            obs=frozen.acquire(directory,c,media,item["target"],item["request"],resource,visual,
                               acoustic,runtime,total,started)
            end(name+"/acquisition",folder,{"status":obs["status"],
                    "observation_sha256":sha_file(directory/"observation.json")})
            if obs["status"]!="observed":
                for mode in ("off","compact"):
                    results[name+"/"+mode]={"state":"BLOCKED_ACQUISITION","status":obs["status"]}
                continue
            uid=item["target"]
            first=next(r["machine_translated_text"] for r in c["utterances"] if r["id"]==uid)
            matched={}
            for mode in ("off","compact"):
                arm(folder,mode,c,{uid:obs},{uid:first},matched,retained=(media,None))
        for item in controls:
            if item["name"] not in REMOTES:
                continue
            folder=frozen.private_dir(root/item["name"])
            matched={}
            for mode in item["modes"]:
                arm(folder,mode,item["contract"],item["observations"],item["initial"],matched)
        state="EXECUTION_FINISHED_FOR_CENTRAL_REVIEW"
        current=None
    except BaseException as exc:
        write_new(root/"failure.json",{"stage":current,"type":type(exc).__name__,"reason":str(exc)})
        raise
    finally:
        # Include the failure arm's reservation and any unresolved cost record
        # even when it never returned a result. Never infer a terminal attempt.
        arm_costs={}
        for key in TASKS:
            cost_path=root/key/"cost.json"
            if cost_path.is_file():
                arm_costs[key]={"sha256":sha_file(cost_path),**read(cost_path)}
        write_new(root/"summary.json",{"state":state,"current":current,"claimed":claimed,
            "prior_cost":PRIOR_COST,"cost":total,
            "incremental_cost":{k:total[k]-PRIOR_COST[k] for k in total},
            "prior_elapsed_s":PRIOR_ELAPSED,"elapsed_s":time.monotonic()-started,
            "incremental_elapsed_s":time.monotonic()-start,"results":results,"arm_costs":arm_costs,
            "not_reported":[k for k in TASKS if k not in results],"plan_sha256":plan_hash})


if __name__=="__main__":
    main()

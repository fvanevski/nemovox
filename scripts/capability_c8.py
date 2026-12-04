"""C8 scoped, exact-release developmental diagnostics; no qualification admission."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from scripts.capability_eval import (digest, keys, require, private_root, private_file, read_private,
    write_private, verify_git_source, verify_execution_source)
from scripts.capability_adapters import file_sha
from scripts.capability_c7 import riva_control, provisional_plan, execute_provisional
from scripts.capability_c7_runtime import preflight,sampler_factory
from scripts.capability_c6 import C6Adapter
from scripts.capability_acquisition import admitted_metadata
from scripts.capability_c8_runtime import (ROOT, CONTRACT, c8_contract, basalt_session, ninfer_session,
    check_basalt, require_free)
from scripts.capability_c8_evidence import (retained,reason_plan,qe_requests,store_row,control_cfg,
    translation_summary,reason_summary,authored,probe_rows)

def release_check(release,expected,code,c):
    keys(release,"schema code_sha contract_sha256 authored_requests_sha256 probe_requests_sha256")
    require(release=={"schema":"nemovox-issue59-c8-release/v1","code_sha":code,"contract_sha256":digest(c),
                     "authored_requests_sha256":digest(authored()),"probe_requests_sha256":digest(probe_rows())}
            and digest(release)==expected,"c8_release_binding")

def inventory_inputs(a,c):
    require(a.inventory and a.resources,"control_inputs_required")
    require(file_sha(private_file(a.inventory))==c["inventory_sha256"] and file_sha(a.resources)==c["resource_sha256"],
            "accepted_control_inputs_drift")
    return read_private(a.inventory)

def prepare(root,cohort,rows,code,sha):
    plan=reason_plan(cohort,rows,code,sha)
    write_private(root/"reason-plan-private.json",plan)
    # Freeze candidate evaluation inputs before evaluator outputs. Natural
    # packet stays private; no references or model identities in blind view.
    blind=[{"id":x["id"],"request":x["request"],"assessment":"NOT_ASSESSED"} for x in plan["requests"] if x["kind"]=="natural"]
    write_private(root/"natural-pair-review-private.json",blind)
    for name in ("riva","ninfer","basalt","metricx"):
        (root/name).mkdir(mode=0o700)
    return {"plan_sha256":digest(plan),"cohort_sha256":digest(cohort),"coverage":plan["coverage"],
            "probe_count":4,"authored_count":36,"natural_count":len(blind),"qe_count":2*len(blind),
            "natural_pair_review_sha256":digest(blind),"qualification":False}

def run_reasoning(arm,root,plan,session):
    d=root/arm
    require(not (d/"attempt.json").exists(),"no_replay")
    write_private(d/"attempt.json",{"plan_sha256":digest(plan),"arm":arm})
    failure=None;probe_ok=True;started=time.monotonic();counts={}
    try:
        with session as complete:
            for i in plan["requests"]:
                if i["kind"]=="natural" and not probe_ok:
                    continue
                # Exclusive record BEFORE transmission, so a transport failure
                # is never mistaken for a never-attempted item.
                write_private(d/(i["id"]+".attempt"),{"request_sha256":digest(i["request"])})
                row=store_row(d,i,complete(i["request"]))
                counts[row["state"]]=counts.get(row["state"],0)+1
                if i["kind"]=="probe":
                    probe_ok=probe_ok and row["state"]=="succeeded" and row["receipt"]["result"]["choice"]==i["expected"]
    except Exception as exc:
        failure=type(exc).__name__
        write_private(d/"failure-private.json",{"type":failure,"message":str(exc)})
    stage={"failure_kind":failure,"probe_gate_passed":probe_ok and all((d/(i["id"]+".json")).exists()
           for i in plan["requests"] if i["kind"]=="probe"),"counts":counts,"wall_s":time.monotonic()-started,
           "stage_completed":failure is None}
    write_private(d/"stage.json",stage)
    return 0 if failure is None and stage["probe_gate_passed"] and counts.get("invalid_receipt",0)==0 else 2

def run_qe(root,plan,c,a,factory):
    d=root/"metricx";items=qe_requests(plan)
    require(items and not (d/"attempt.json").exists(),"qe_scope_or_replay")
    adapter=C6Adapter(c["metricx"],admitted_metadata(a.metadata),d,False,sampler_factory=factory)
    verify_execution_source(plan,{"metricx":adapter})
    write_private(d/"attempt.json",{"plan_sha256":digest(plan),"work":len(items)})
    t=time.monotonic();failure=None;counts={}
    try:
        out=adapter.execute([(i["id"],i["request"]) for i in items])
        require(set(out)=={i["id"] for i in items},"qe_coverage")
        for i in items:
            row=store_row(d,i,out[i["id"]])
            counts[row["state"]]=counts.get(row["state"],0)+1
    except Exception as exc:
        failure=type(exc).__name__
        write_private(d/"failure-private.json",{"type":failure,"message":str(exc)})
    write_private(d/"stage.json",{"failure_kind":failure,"counts":counts,"wall_s":time.monotonic()-t,
                                "stage_completed":failure is None})
    return 0 if failure is None and counts.get("invalid_receipt",0)==0 else 2

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","run","summarize"])
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--prior-dev",type=Path,required=True)
    p.add_argument("--release",type=Path,required=True)
    p.add_argument("--release-sha",required=True)
    p.add_argument("--arm",choices=["riva","ninfer","basalt","metricx"])
    p.add_argument("--inventory",type=Path)
    p.add_argument("--resources",type=Path)
    p.add_argument("--metadata",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--live",action="store_true")
    a=p.parse_args()
    root=private_root(a.root);prior=private_root(a.prior_dev);c=c8_contract()
    require(root!=prior and not root.is_relative_to(prior) and not prior.is_relative_to(root),"separate_continuation_root")
    code=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    verify_git_source(ROOT,code,[Path(__file__).absolute(),CONTRACT,ROOT/"scripts/capability_c8_runtime.py",
        ROOT/"scripts/capability_c8_evidence.py",ROOT/"scripts/capability_specialist_worker.py",
        ROOT/"docs/capability-evaluation/ISSUE_59_AUTHORED.json"])
    fixture_blob=subprocess.check_output(["git","-C",str(ROOT),"rev-parse",
        "HEAD:docs/capability-evaluation/ISSUE_59_AUTHORED.json"],text=True).strip()
    require(fixture_blob==c["authored_fixture_blob"],"authored_fixture_drift")
    release_check(read_private(a.release),a.release_sha,code,c)
    cohort,rows=retained(prior,c)
    if a.action=="prepare":
        require(not a.live and a.arm is None and a.output is not None,"prepare_only")
        write_private(a.output,prepare(root,cohort,rows,code,a.release_sha))
        return 0
    plan=read_private(root/"reason-plan-private.json")
    require(plan==reason_plan(cohort,rows,code,a.release_sha),"fixed_diagnostic_plan")
    if a.action=="summarize":
        require(not a.live and a.arm is None and a.output is not None,"summary_only")
        write_private(a.output,{"schema":"nemovox-c8-summary/v1","code_sha":code,"release_sha256":a.release_sha,
            "translation":translation_summary(root,cohort,rows,code,a.release_sha),"reasoning":reason_summary(plan,root),
            "qualification":False,"test_content_read":False,"conversation_independence":"UNVERIFIED"})
        return 0
    require(a.live and a.arm is not None and a.output is None,"live_required")
    d=private_root(root/a.arm)
    require(not (d/"attempt.json").exists() and shutil.disk_usage(root).free>=22*2**30,"attempt_or_storage")
    if a.arm in {"riva","ninfer"}:
        inv=inventory_inputs(a,c)
    basalt_identity=None
    if a.arm=="basalt":
        # Full model hash once; retain file identities for immediate
        # pre-launch and post-run stat checks, avoiding a redundant 45GB read.
        basalt_identity=check_basalt(c["basalt"])
    if a.arm in {"ninfer","basalt"}:require_free(8001)
    _,baseline=preflight(d)
    if a.arm=="riva":
        cfg,adapter=riva_control(a.inventory,a.resources,d,sampler_factory(baseline))
        rplan=provisional_plan(cohort,cfg,code,a.release_sha)
        verify_execution_source(rplan,{"riva":adapter})
        if (d/"plan.json").exists():require(read_private(d/"plan.json")==rplan,"riva_plan_drift")
        else:write_private(d/"plan.json",rplan)
        return execute_provisional(rplan,adapter,d)
    if a.arm=="metricx":
        require(a.metadata,"metadata_required")
        return run_qe(root,plan,c,a,sampler_factory(baseline))
    verify_execution_source(plan,{})
    session=(basalt_session(c["basalt"],d,baseline,basalt_identity) if a.arm=="basalt"
             else ninfer_session(c["ninfer"],inv,a.resources,d,baseline,control_cfg("ninfer")))
    return run_reasoning(a.arm,root,plan,session)

if __name__=="__main__":
    raise SystemExit(main())

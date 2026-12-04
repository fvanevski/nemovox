"""C7 provisional private development and optional exact authored runtime diagnostics.

Separate from #58 evaluation admission: this scoped policy release explicitly
authorizes deterministic private Dev selection with no claimed parent
independence. No natural validation or holdout can use this entrypoint.
"""
from __future__ import annotations
import argparse
from collections import Counter
from copy import deepcopy
import json
import os
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from scripts.capability_eval import (digest,require,keys,hexid,private_root,private_file,
    read_private,write_private,verify_git_source,validate_receipt,verify_execution_source,run,METRICS)
from scripts.capability_development import (PinnedControl,admission_for,INVENTORY_SHA,RESOURCE_SHA)
from scripts.capability_adapters import (RivaAdapter,asset_identity,worker_runtime,file_sha,
    load_model_resources,gpu)
from scripts.capability_acquisition import admitted_metadata,contract,verify_tree
from scripts.capability_specialist_campaign import FIXTURE,owned_process,export
from scripts.capability_c5_runtime import ROOT,bootstrap_image,admitted_bootstrap,short_ipc,worker_env
from scripts.capability_c6 import C6Adapter,verify_release as verify_authored
from scripts.capability_c7_runtime import CONTRACT,c7_contract,preflight,sampler_factory
from scripts.capability_c7_corpus import prepare,request,reference_metrics,COUNTS
from nvidia_transcribe.resource_lifecycle import ModelLifecycle

MODELS=("riva","c7-hy-native-dev","c7-plamo-native-dev")

def verify_policy(release,expected,code,c):
    keys(release,"schema code_sha contract_sha256 authored")
    require(hexid(expected) and digest(release)==expected
            and release["schema"]=="nemovox-issue59-c7-release/v1"
            and release["code_sha"]==code and release["contract_sha256"]==digest(c),
            "c7_external_release_binding")
    # The nested exact authored plan/admission digests are part of the
    # externally authenticated release, not generated as local approvals.
    nested=release["authored"]
    return verify_authored(nested,digest(nested),json.loads(FIXTURE.read_text()),c,code)

def native_config(name,c):
    p=next(p for p in c["natural_profiles"] if p["id"]==name)
    old=contract()
    return {"id":name,"tasks":["direct"],"identity":{"manifests":[a for a in old["artifacts"] if a["id"]==p["model"]],
            "runtime":{**old["runtime"]["common"],**old["runtime"]["translation"]},
            "python":old["runtime"]["python"],"device":"cuda:0","profile":deepcopy(p)},
            "settings":deepcopy(p["settings"])}

def riva_control(inventory,resources,root,factory):
    require(file_sha(private_file(inventory))==INVENTORY_SHA and file_sha(resources)==RESOURCE_SHA,
            "riva_accepted_inventory_or_resource_drift")
    inv=read_private(inventory)
    resource=load_model_resources(resources).resolve("riva_translation",require_local_paths=True)
    require(resource.fingerprint()==inv["roles"]["riva_translation"]["fingerprint"]
            and resource.adapter=="riva_worker" and resource.device=="cuda:0","riva_resource_drift")
    asset=asset_identity(inv,"role-riva_translation")
    require(Path(resource.checkpoint_path).resolve()==Path(asset["path"]),"riva_asset_path")
    ident={"resource_fingerprint":resource.fingerprint(),"artifact":asset,
           "runtime":worker_runtime(resource.worker_python),"worker_python_sha256":file_sha(resource.worker_python),
           "engine":"transformers","device":"cuda:0","weight_precision":"bf16","activation_precision":None,
           "kv_precision":None,"context_capacity":8192}
    cfg=next(a for a in json.loads(FIXTURE.read_text())["plan"]["adapters"] if a["id"]=="riva")
    def process_runner(args,*,input,text,capture_output,env,timeout,check):
        require(text and capture_output and check,"riva_worker_contract")
        work=Path(tempfile.mkdtemp(prefix="worker-",dir=root))
        # Exact existing Riva worker; isolate its subprocess, no persistent
        # service or stdout/stderr mixing. The delegate holds the worker lease.
        write_private(work/"input.json",json.loads(input))
        ipc=short_ipc()
        clean=worker_env(work,ipc)
        sampler=factory(work/"gpu-samples.json")
        with sampler:
            owned_process(args,clean,work/"native.json",timeout=1200,on_start=sampler.set_group,
                          stdin_path=work/"input.json",stderr_path=work/"worker.log")
        write_private(work/"restoration.json",{"gpu_restored":sampler.summary["resource_restored"],
                     "sampler_summary":sampler.summary,"native_inference_start":"UNREPORTED_BY_EXISTING_WORKER"})
        return subprocess.CompletedProcess(args,0,(work/"native.json").read_text(encoding="utf-8"),"")
    return cfg,PinnedControl(cfg,RivaAdapter(resource,ident,cfg["settings"],ModelLifecycle(),process_runner=process_runner))

def verify_cohort(root,archives,registry,c):
    cohort=read_private(root/"cohort.json")
    require(cohort==prepare(archives,registry,c),"cohort_rederivation_mismatch")
    return cohort

def provisional_plan(cohort,cfg,code,release_sha):
    return {"schema":"nemovox-c7-provisional-plan/v1","code_sha":code,"policy_release_sha256":release_sha,
            "cohort_sha256":digest(cohort),"adapter":cfg,
            "requests":[{"id":r["id"],"request":request(r)} for r in cohort["records"]],
            "qualification":False,"parent_independence":"UNVERIFIED"}

def execute_provisional(plan,adapter,root):
    # Exactly one durable attempt. Preserve failure and uncertainty; no retry
    # on terminal/unknown attempt. Full private receipt validation is reused.
    require(adapter.identity==plan["adapter"]["identity"] and adapter.settings==plan["adapter"]["settings"],
            "provisional_adapter_binding")
    require(not (root/"attempt.json").exists() and not (root/"receipts.json").exists(),"provisional_attempt_exists")
    work=plan["requests"]
    require(0<len(work)<=120 and len({x["id"] for x in work})==len(work),"provisional_work_bound")
    require(all(x["request"]["task"]=="direct" for x in work),"provisional_direct_only")
    write_private(root/"attempt.json",{"plan_sha256":digest(plan),"work":len(work),
                 "state":"attempted_no_replay","started_monotonic_s":time.monotonic()})
    t=time.monotonic();out={};failure=None
    try:
        out=adapter.execute([(x["id"],x["request"]) for x in work])
        require(set(out)=={x["id"] for x in work},"provisional_result_coverage")
    except Exception as exc:
        failure=type(exc).__name__
        # Raw exception may contain natural text. Preserve only in private
        # diagnostic file; never put it into the shareable summary.
        write_private(root/"failure-private.json",{"type":failure,"message":str(exc)})
        out={}
    rows=[]
    for x in work:
        rid,req=x["id"],x["request"]
        row={"id":rid,"request_sha256":digest(req),"state":"not_returned","receipt":None}
        if rid in out:
            native=out[rid]
            try:
                validate_receipt(req,native)
                require(native["response_boundary"]!="mock","provisional_native_only")
                row.update(state="succeeded",receipt=native)
            except ValueError:
                row.update(state="invalid_receipt",receipt=native)
        row["receipt_sha256"]=digest(row)
        rows.append(row)
    result={"schema":"nemovox-c7-provisional-receipts/v1","plan_sha256":digest(plan),"work":rows,
            "batch_failure_kind":failure,"wall_s":time.monotonic()-t}
    write_private(root/"receipts.json",result)
    return 0 if all(r["state"]=="succeeded" for r in rows) else 2

def read_result(root,cohort,cfg,code,release_sha):
    plan=provisional_plan(cohort,cfg,code,release_sha)
    require(read_private(root/"plan.json")==plan,"provisional_plan_drift")
    if not (root/"receipts.json").exists():
        state="interrupted_or_unknown" if (root/"attempt.json").exists() else "not_attempted"
        return {},state,None
    require(read_private(root/"attempt.json")["plan_sha256"]==digest(plan),"attempt_binding")
    result=read_private(root/"receipts.json")
    require(result["plan_sha256"]==digest(plan),"provisional_receipt_plan")
    expected={x["id"]:x["request"] for x in plan["requests"]}
    rows=result["work"]
    require(len(rows)==len(expected) and {r["id"] for r in rows}==set(expected),"provisional_receipt_coverage")
    for r in rows:
        req=expected[r["id"]]
        require(r["request_sha256"]==digest(req) and r["receipt_sha256"]==digest({k:v for k,v in r.items() if k!="receipt_sha256"})
                and r["state"] in {"succeeded","not_returned","invalid_receipt"},"provisional_receipt_binding")
        if r["state"]=="succeeded":
            validate_receipt(req,r["receipt"])
            require(r["receipt"]["response_boundary"]!="mock","provisional_native_only")
    return {r["id"]:r for r in rows},"returned",result

def average(rows):
    return {k:(sum(v[k] for v in rows if v[k] is not None)/sum(v[k] is not None for v in rows)
               if any(v[k] is not None for v in rows) else None)
            for k in ("token_multiset_f1","character_ngram_multiset_f1")}

def numeric_summary(values,*,total=False):
    valid=sorted(x for x in values if type(x) in (int,float) and math.isfinite(x) and x>=0)
    n=len(valid)
    result={"reported":n,"missing":len(values)-n,"mean":sum(valid)/n if n else None,
            "p50":valid[(n-1)//2] if n else None,
            "p95":valid[math.ceil(.95*n)-1] if n else None,"max":valid[-1] if n else None}
    if total:
        result["total"]=sum(valid) if n else None
    return result

def operational_projection(rows):
    receipts=[r["receipt"] for r in rows if r["state"]=="succeeded"]
    stats={k:numeric_summary([x["metrics"].get(k) for x in receipts],
                            total=k in {"input_tokens","output_tokens","cache_tokens","thinking_tokens"})
           for k in METRICS}
    # Batch-level values repeat across per-item receipts. Report one observed
    # value only if all reported values agree; never sum repeated batch costs.
    batch={}
    for k in ("batch_load_s","batch_infer_s","batch_wall_s","batch_peak_alloc_mib",
              "peak_alloc_mib","configured_cpu_offload_gb"):
        values=[x["observed"].get(k) for x in receipts]
        present=[v for v in values if type(v) in (int,float) and math.isfinite(v) and v>=0]
        batch[k]={"value":present[0] if present and all(v==present[0] for v in present) else None,
                  "reported":len(present),"consistent":bool(present) and len(set(present))==1}
    # Only known, fixed non-content fields, never raw observations, paths,
    # native request/response bodies, or per-item scores.
    runtime={}
    for k in ("worker_sha256","device","dtype","compute_capability","torch_cuda",
              "quantization_config_sha256","kernel_route","offload"):
        values=[x["observed"].get(k) for x in receipts]
        if k in {"kernel_route","offload"}:
            # Existing workers report these unknown; actual native kernel
            # evidence belongs to screened engine diagnostics.
            runtime[k]=None
        elif values and all(v==values[0] for v in values) and (
                isinstance(values[0],str) or values[0] is None):
            runtime[k]=values[0]
        else:
            runtime[k]=None
    return {"receipt_count":len(receipts),"per_request_metrics":stats,
            "batch_metrics":batch,"runtime":runtime}

def summarize(root,cohort,c,code,release_sha):
    cfgs={"riva":next(a for a in json.loads(FIXTURE.read_text())["plan"]["adapters"] if a["id"]=="riva")}
    cfgs.update({name:native_config(name,c) for name in MODELS[1:]})
    results={};summary={};blind=[];source_review=[];keys_private=[]
    for name,cfg in cfgs.items():
        armroot=private_root(root/name)
        if not (armroot/"plan.json").exists():
            results[name]={};summary[name]={"state":"not_prepared"};continue
        rows,state,res=read_result(armroot,cohort,cfg,code,release_sha)
        results[name]=rows
        summary[name]={"state":state,"plan_sha256":digest(provisional_plan(cohort,cfg,code,release_sha)),
                       "receipt_set_sha256":digest(res) if res else None,
                       "batch_failure_kind":res["batch_failure_kind"] if res else None,
                       "wall_s":res["wall_s"] if res else None,
                       "operational":operational_projection(list(rows.values()))}
    groups={}
    for lang in COUNTS:
        records=[r for r in cohort["records"] if r["direction"]==lang+"-en"]
        matched=[r for r in records if all(results[m].get(r["id"],{}).get("state")=="succeeded" for m in MODELS)]
        g={"selected":len(records),"all_model_matched":len(matched),"models":{}}
        for m in MODELS:
            states=Counter(results[m].get(r["id"],{}).get("state",summary[m]["state"]) for r in records)
            success=[r for r in records if results[m].get(r["id"],{}).get("state")=="succeeded"]
            def scores(items):
                return [reference_metrics(results[m][r["id"]]["receipt"]["result"]["text"],r["reference"]) for r in items]
            g["models"][m]={"states":dict(states),"successful_metrics":average(scores(success)),
                            "common_subset_metrics":average(scores(matched)),
                            "operational":operational_projection([results[m][r["id"]] for r in success])}
        groups[lang]=g
        for r in records:
            opts=[m for m in MODELS if results[m].get(r["id"],{}).get("state")=="succeeded"]
            opts.sort(key=lambda m:digest(["c7-blind-v1",r["id"],m]))
            labels={chr(65+i):m for i,m in enumerate(opts)}
            source_review.append({"id":r["id"],"direction":r["direction"],"T1":r["t1"],"T2":r["source"],
                                  "status":"PENDING_INDEPENDENT_REVIEW"})
            blind.append({"id":r["id"],"direction":r["direction"],"source":r["source"],
                          "alternatives":{label:results[m][r["id"]]["receipt"]["result"]["text"] for label,m in labels.items()},
                          "adequacy":"NOT_ASSESSED"})
            keys_private.append({"id":r["id"],"mapping":labels,"publisher_reference":r["reference"]})
    # Local-only review packet; no natural source/reference/outputs in summary.
    write_private(root/"source-review-private.json",source_review)
    write_private(root/"candidate-review-private.json",blind)
    write_private(root/"reference-and-blind-key-private.json",keys_private)
    return {"schema":"nemovox-c7-provisional-summary/v1","code_sha":code,"policy_release_sha256":release_sha,
            "cohort_sha256":digest(cohort),"coverage":cohort["coverage"],"arms":summary,"groups":groups,
            "review_packet_sha256":digest(blind),"source_review_sha256":digest(source_review),
            "semantic_assessment":"NOT_ASSESSED","qualification":False,
            "conversation_independence":"UNVERIFIED","test_content_read":False,
            "metric_scope":"descriptive reference overlap only; no adequacy, calibrated threshold or significance claim"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare-dev","run-dev","summarize-dev","prepare-authored","bootstrap-authored","run-authored","export-authored"])
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--release",type=Path,required=True)
    p.add_argument("--release-sha",required=True)
    p.add_argument("--arm")
    p.add_argument("--archives",type=Path)
    p.add_argument("--registry",type=Path)
    p.add_argument("--metadata",type=Path)
    p.add_argument("--inventory",type=Path)
    p.add_argument("--resources",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--live",action="store_true")
    p.add_argument("--allow-plamo-publisher-code",action="store_true")
    a=p.parse_args()
    root=private_root(a.root);c=c7_contract()
    code=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    verify_git_source(ROOT,code,[Path(__file__).absolute(),CONTRACT,FIXTURE,
        ROOT/"scripts/capability_c7_corpus.py",ROOT/"scripts/capability_c7_runtime.py",
        ROOT/"scripts/capability_c6.py",ROOT/"scripts/capability_specialist_worker.py",
        ROOT/"scripts/capability_adapters.py",ROOT/"scripts/capability_specialist_campaign.py"])
    plans=verify_policy(read_private(a.release),a.release_sha,code,c)
    if a.action.endswith("-dev"):
        require(a.archives and a.registry,"private_dev_inputs")
        if a.action=="prepare-dev":
            require(not a.live and a.arm is None and a.output is not None,"prepare_dev_only")
            cohort=prepare(a.archives,a.registry,c)
            write_private(root/"cohort.json",cohort)
            for name in MODELS:
                (root/name).mkdir(mode=0o700)
            write_private(a.output,{"cohort_sha256":digest(cohort),"coverage":cohort["coverage"],
                                    "selected":len(cohort["records"]),"qualification":False,"test_content_read":False})
            return 0
        cohort=verify_cohort(root,a.archives,a.registry,c)
        if a.action=="summarize-dev":
            require(not a.live and a.arm is None and a.output is not None,"summary_dev_only")
            write_private(a.output,summarize(root,cohort,c,code,a.release_sha))
            return 0
        require(a.live and a.arm in MODELS and cohort["records"],"live_provisional_required")
        armroot=private_root(root/a.arm)
        require(not (armroot/"attempt.json").exists(),"provisional_attempt_exists")
        require(shutil.disk_usage(root).free>=22*2**30,"workspace_reserve")
        _,baseline=preflight(armroot)
        factory=sampler_factory(baseline)
        if a.arm=="riva":
            require(a.inventory and a.resources,"riva_control_inputs")
            cfg,adapter=riva_control(a.inventory,a.resources,armroot,factory)
        else:
            require(a.metadata,"specialist_metadata")
            cfg=native_config(a.arm,c)
            adapter=C6Adapter(cfg,admitted_metadata(a.metadata),armroot,a.allow_plamo_publisher_code,sampler_factory=factory)
        plan=provisional_plan(cohort,cfg,code,a.release_sha)
        verify_execution_source(plan,{a.arm:adapter})
        pp=armroot/"plan.json"
        if pp.exists():require(read_private(pp)==plan,"provisional_plan_drift")
        else:write_private(pp,plan)
        return execute_provisional(plan,adapter,armroot)
    require(a.arm in plans,"authored_arm")
    plan,approval=plans[a.arm];ps,ads=digest(plan),digest(approval)
    profile=plan["adapters"][0]["identity"]["profile"]
    if a.action=="prepare-authored":
        require(not a.live,"prepare_only")
        write_private(root/"plan.json",plan);write_private(root/"admission.json",approval)
        return 0
    require(read_private(root/"plan.json")==plan and read_private(root/"admission.json")==approval,"authored_plan_drift")
    if a.action=="export-authored":
        require(not a.live and a.output,"export_only")
        write_private(a.output,export(root,plan,ads))
        return 0
    require(a.metadata,"specialist_metadata")
    artifacts=admitted_metadata(a.metadata)
    if a.action=="bootstrap-authored":
        require(not a.live and profile["backend"]=="docker","bootstrap_only")
        asset=artifacts[profile["model"]];verify_tree(Path(asset["destination"]),asset)
        packages=sorted(set(contract()["runtime"]["common"])|set(contract()["runtime"]["translation"]))
        bootstrap_image(profile,root,[asset["destination"]],packages)
        return 0
    require(a.live and not (root/"journal.sqlite").exists() and not list(root.glob("worker-*")),"new_authored_attempt")
    if profile["backend"]=="docker":admitted_bootstrap(profile,root)
    _,baseline=preflight(root)
    adapter=C6Adapter(plan["adapters"][0],artifacts,root,a.allow_plamo_publisher_code,sampler_factory=sampler_factory(baseline))
    summary=run(plan,ps,root,{a.arm:adapter},admission=approval,admission_sha256=ads)
    print(json.dumps(summary,sort_keys=True))
    return 0 if all(g["states"]=={"succeeded":sum(g["states"].values())} for g in summary["groups"]) else 2

if __name__=="__main__":
    raise SystemExit(main())

"""Frozen #84 diagnostic on the accepted owned native resource, no retry."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import time

from scripts import issue84_scope as trial
from nvidia_transcribe.recording_context import digest
from scripts.reference_qc import sha_file

PRIOR_RUNTIME="0c2e2a7914b1e45594362f0356e1cd7107857f5fb94896449876b79bf3c36598"


def write(path,value):
    with Path(path).open("x",encoding="utf-8") as f:
        json.dump(value,f,ensure_ascii=False,sort_keys=True,indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def read(path):
    return json.loads(Path(path).read_bytes(),object_pairs_hook=trial.unique_object)


def source(args):
    from scripts.semantic_evidence import admit_source
    from nvidia_transcribe import recording_context
    root=Path(args.root).resolve(strict=True)
    identity=admit_source(root,args.commit)
    for module in (trial,recording_context):
        expected=root/("scripts" if module.__name__.startswith("scripts.") else "src")
        trial.require(Path(module.__file__).resolve().is_relative_to(expected),"Wrong mechanism import")
    trial.require(Path(__file__).resolve().is_relative_to(root/"scripts"),"Wrong driver import")
    trial.require(not subprocess.check_output(["git","-C",str(root),"status","--porcelain",
                 "--untracked-files=all"],text=True).strip(),"Candidate not clean")
    identity["tree"]=subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD^{tree}"],
                                              text=True).strip()
    return identity


def receipt(response):
    from scripts.native_cost_receipt import cost_receipt
    attempts=response["_client_request_diagnostics"]["completion_attempts"]
    trial.require(len(attempts)==1,"Physical request count")
    v=cost_receipt(attempts[0])
    for k in ("uncached_prompt_tokens","output_tokens","wall_s"):
        trial.require(type(v[k]) in (int,float) and math.isfinite(v[k]) and v[k]>=0,
                      "Invalid native cost")
    trial.require(bool(v["session_id"]) and bool(v["native_request_id"]),"Missing native identity")
    return v


def cost(attempts,elapsed):
    work=sum(a["uncached_prompt_tokens"]+a["output_tokens"] for a in attempts)
    wall=sum(a["wall_s"] for a in attempts)
    l=trial.LIMITS
    return {"physical_attempts":len(attempts),"uncached_work_tokens":work,
            "native_wall_s":wall,"elapsed_s":elapsed,
            "within_ceiling":len(attempts)<=l["physical_attempts"] and work<=l["uncached_work_tokens"]
                  and wall<=l["native_wall_s"] and 0<=elapsed<=l["elapsed_s"]}


def execute(plan,root,dispatch=None,on_attempt=None):
    """Dispatch once per distinct complete request; replay is read-only."""
    seen,attempts,results={},[],[]
    for job in plan["jobs"]:
        key=job["request_sha256"]
        trial.require(digest(job["request"])==key,"Frozen request mismatch")
        intent=root/"receipts"/(key+".intent.json")
        terminal=root/"receipts"/(key+".terminal.json")
        reused=key in seen
        if not reused:
            if dispatch is None:
                trial.require(read(intent)==job["request"],"Intent mismatch")
                response=read(terminal)
            else:
                write(intent,job["request"])
                response=dispatch(job["request"])
                write(terminal,response)
            native=receipt(response)
            trial.require((native["session_id"],native["native_request_id"]) not in
                          {(a["session_id"],a["native_request_id"]) for a in attempts},
                          "Duplicate native receipt")
            attempts.append(native)
            seen[key]=response
            if on_attempt is not None:
                on_attempt(attempts)
        results.append({"case":job["case"],"arm":job["arm"],"request_sha256":key,
                        "source_sha256":job["source_sha256"],"reused_exact_request":reused,
                        **trial.decode(seen[key],job["targets"])})
    return results,attempts


def run(args,identity,plan):
    from nvidia_transcribe.model_resources import load_model_resources
    from nvidia_transcribe.qwen4_runtime import Qwen4Snapshot
    from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
    from scripts.qualify_practical_review import (runtime_projection,require_campaign_runtime,
                                                   lifecycle_projection)
    trial.require(args.confirm_live and args.registry,"Scoped execution and registry required")
    root=Path(args.output)
    root.mkdir(mode=0o700,exist_ok=False)
    (root/"receipts").mkdir(mode=0o700)
    started=time.monotonic()
    manager=ModelLifecycle()
    attempts=[]
    state="BLOCKED_OR_INTERRUPTED"
    try:
        registry=Path(args.registry).resolve(strict=True)
        registry_sha=sha_file(registry)
        resource=load_model_resources(registry).resolve("translation_review",require_local_paths=True)
        snap=Qwen4Snapshot.observe(resource)
        snap.check(source=True)
        runtime=runtime_projection(snap)
        trial.require(runtime["identity"]==PRIOR_RUNTIME,"Previously admitted runtime changed")
        trial.require(runtime["binding"]==resource.fingerprint(),"Runtime resource mismatch")
        write(root/"admission.json",{"source":identity,"runtime":runtime,
              "registry_sha256":registry_sha,"plan_sha256":digest(plan)})
        write(root/"plan.json",plan)
        with managed_text_client(manager,resource,timeout_s=trial.LIMITS["timeout_s"],
                                 reasoning_effort="xhigh") as client:
            require_campaign_runtime(client,runtime)
            client.bind_native_attempt_journal(root/"native-campaign.json")

            def check():
                trial.require(sha_file(registry)==registry_sha,"Registry drift")
                require_campaign_runtime(client,runtime)
                client.check_execution_identity()

            def dispatch(kwargs):
                check()
                c=cost(attempts,time.monotonic()-started)
                l=trial.LIMITS
                trial.require(c["physical_attempts"]<l["physical_attempts"]
                              and c["uncached_work_tokens"]<l["uncached_work_tokens"]
                              and c["native_wall_s"]<l["native_wall_s"]
                              and c["elapsed_s"]<l["elapsed_s"],"Frozen ceiling reached")
                return client.complete(**kwargs)

            def observe(observed):
                attempts[:]=observed
                check()
                trial.require(cost(attempts,time.monotonic()-started)["within_ceiling"],
                              "Measured ceiling exceeded")
            results,_=execute(plan,root,dispatch,observe)
            write(root/"results.json",results)
            check()
        trial.require(len(manager.selected_stages)==1
                      and manager.selected_stages[0].get("gpu_restored") is True
                      and manager.selected_stages[0].get("stage_completed") is True,
                      "Owned resource release not proven")
        trial.require(cost(attempts,time.monotonic()-started)["within_ceiling"],
                      "Measured ceiling including release exceeded")
        state="DIAGNOSTIC_COMPLETE"
    finally:
        write(root/"lifecycle.json",lifecycle_projection(manager.selected_stages))
        write(root/"cost.json",{**cost(attempts,time.monotonic()-started),"attempts":attempts})
        write(root/"summary.json",{"status":state,"source":identity,"plan_sha256":digest(plan),
              "production_admission":False,"natural_controls":0,"assessment":"PENDING_CENTRAL",
              "settled":len(attempts),"intents":len(list((root/"receipts").glob("*.intent.json"))),
              "terminals":len(list((root/"receipts").glob("*.terminal.json")))})
    return 0


def replay(args,identity,plan):
    root=Path(args.output)
    admission=read(root/"admission.json")
    trial.require(admission["source"]==identity and admission["plan_sha256"]==digest(plan)
                  and admission["runtime"]["identity"]==PRIOR_RUNTIME
                  and read(root/"plan.json")==plan,"Replay admission mismatch")
    trial.require(read(root/"summary.json")["status"]=="DIAGNOSTIC_COMPLETE",
                  "Incomplete campaign; do not replay unknown attempts")
    results,attempts=execute(plan,root)
    expected={job["request_sha256"]+suffix for job in plan["jobs"]
              for suffix in (".intent.json",".terminal.json")}
    trial.require({p.name for p in (root/"receipts").iterdir()}==expected,"Receipt inventory mismatch")
    c=read(root/"cost.json")
    trial.require(read(root/"results.json")==results and c["attempts"]==attempts
                  and {k:v for k,v in c.items() if k!="attempts"}==cost(attempts,c["elapsed_s"])
                  and c["within_ceiling"],"Replay result/cost mismatch")
    print(json.dumps({"zero_calls":True,"source":identity,"plan_sha256":digest(plan),
                      "results_sha256":digest(results),"logical_arms":len(results),
                      "physical_attempts":len(attempts),
                      "invalid":sum(x["status"]!="diagnostic_candidate" for x in results)}))
    return 0


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("check","run","replay"))
    p.add_argument("--root",required=True)
    p.add_argument("--commit",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--registry")
    p.add_argument("--confirm-live",action="store_true")
    args=p.parse_args()
    identity=source(args)
    plan=trial.freeze()
    if args.action=="check":
        write(args.output,{"source":identity,"plan":plan,"plan_sha256":digest(plan),
                          "physical_requests_max":len({j["request_sha256"] for j in plan["jobs"]})})
        return 0
    if args.action=="run":
        return run(args,identity,plan)
    return replay(args,identity,plan)


if __name__=="__main__":
    raise SystemExit(main())

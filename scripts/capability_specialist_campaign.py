"""#59 specialist authored completion; externally released plans, one arm per journal."""
from __future__ import annotations
import argparse
from copy import deepcopy
import importlib.metadata as md
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from scripts.capability_eval import (digest, require, validate, verify_admission, verify_git_source,
    run, private_root, read_private, write_private, private_file, hexid, keys)
from scripts.capability_development import admission_for
from scripts.capability_acquisition import contract, admitted_metadata, verify_tree
from scripts.capability_adapters import gpu, metrics, file_sha
from scripts.capability_specialist_contracts import metricx_result
from nvidia_transcribe.resource_lifecycle import ModelLifecycle

ROOT=Path(__file__).resolve().parents[1]
FIXTURE=ROOT/"docs/capability-evaluation/ISSUE_59_AUTHORED.json"
COMPLETION=ROOT/"docs/capability-evaluation/ISSUE_59_C3_CONTRACT.json"

def completion_contract():
    c=contract()
    c3=json.loads(COMPLETION.read_text(encoding="utf-8"))
    require(c3["schema"]=="nemovox-issue59-c3/v1" and set(c3["arms"])==set(c["arms"]),
            "completion_contract")
    return {**c,"policy":c3["policy"],"arms":c3["arms"]}


def make_plan(fixture,c,code,arm):
    require(arm in c["arms"],"unknown_arm")
    plan=deepcopy(fixture["plan"])
    require(plan["phase"]=="development" and all(s["source_status"]=="authored" for s in plan["specimens"]),
            "authored_only")
    plan["code_sha"]=code
    plan["policy_sha256"]=digest(c["policy"])
    plan["selection_sha256"]=digest({"c1_selection_sha256":fixture["plan"]["selection_sha256"],
                                     "completion_policy":c["policy"],"arm":arm})
    qe=arm=="metricx-bf16"
    selected=[a for a in c["artifacts"] if a["id"]==arm or qe and a["id"]=="metricx-tokenizer"]
    runtime={**c["runtime"]["common"],**c["runtime"]["qe" if qe else "translation"]}
    settings=({"batch_size":4,"max_input_length":1536,"dtype":"bfloat16","score_token_id":250089}
              if qe else {"temperature":0,"max_tokens":128,"max_model_len":2048,
                          "max_num_seqs":4,"gpu_memory_utilization":0.65,"cpu_offload_gb":0,
                          "enforce_eager":True})
    plan["adapters"]=[{"id":arm,"tasks":["scalar_qe"] if qe else ["direct","contextual"],
                       "identity":{"manifests":selected,"runtime":runtime,
                                   "python":c["runtime"]["python"],"device":"cuda:0"},
                       "settings":settings}]
    rows=[]
    for w in fixture["plan"]["work"]:
        if qe and w["task"]=="pairwise" and w["repeat"]==0:
            for a in w["input"]["alternatives"]:
                rows.append({"id":arm+"-"+w["specimen"]+"-"+a["id"],"specimen":w["specimen"],
                             "adapter":arm,"task":"scalar_qe","repeat":0,
                             "input":{"hypothesis":deepcopy(a["allocation"])}})
        elif not qe and w["adapter"]=="riva":
            rows.append({**deepcopy(w),"id":arm+"-"+w["id"],"adapter":arm})
    plan["work"]=rows
    require(len(rows)==(36 if qe else 24),"fixed_work_coverage")
    return validate(plan)

def verify_release(release, expected, fixture, c, code):
    """External digest is operator/Central authority; local projection is not."""
    require(hexid(expected) and digest(release)==expected,"external_release_digest")
    keys(release,"schema code_sha contract_sha256 arms")
    require(release["schema"]=="nemovox-issue59-c3-release/v1"
            and release["code_sha"]==code and release["contract_sha256"]==digest(c),
            "release_source_binding")
    require(isinstance(release["arms"],dict) and set(release["arms"])==set(c["arms"]),
            "release_arm_coverage")
    plans={}
    for arm in c["arms"]:
        entry=release["arms"][arm]
        keys(entry,"plan_sha256 admission_sha256 work")
        require(hexid(entry["plan_sha256"]) and hexid(entry["admission_sha256"]),
                "release_sha256_shape")
        plan=make_plan(fixture,c,code,arm)
        require(digest(plan)==entry["plan_sha256"] and len(plan["work"])==entry["work"],
                "release_plan_mismatch")
        approval=admission_for(plan)
        verify_admission(plan,entry["plan_sha256"],approval,entry["admission_sha256"])
        plans[arm]=(plan,approval)
    return plans

def exact_plan(arm,release_path,release_sha):
    code=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    verify_git_source(ROOT,code,[Path(__file__).absolute(),FIXTURE,COMPLETION,
                                 ROOT/"docs/capability-evaluation/ISSUE_59_C2_CONTRACT.json"])
    release=read_private(release_path)
    return verify_release(release,release_sha,json.loads(FIXTURE.read_text()),
                          completion_contract(),code)[arm]

def owned_process(args,env,log,timeout=1200,*,on_start=None,stdin_path=None,stderr_path=None):
    # Dedicated process group, no manual systemd or external process control.
    from contextlib import ExitStack
    with ExitStack() as stack:
        f=stack.enter_context(log.open("xb"))
        stdin=stack.enter_context(stdin_path.open("rb")) if stdin_path else None
        stderr=stack.enter_context(stderr_path.open("xb")) if stderr_path else subprocess.STDOUT
        proc=subprocess.Popen(args,env=env,stdin=stdin,stdout=f,stderr=stderr,
                              cwd=ROOT,start_new_session=True)
        try:
            if on_start is not None:
                on_start(proc.pid)
            rc=proc.wait(timeout=timeout)
            require(rc==0,"specialist_worker_exit")
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait(timeout=15)
            # vLLM child can outlive parent; only this newly created group.
            try:
                os.killpg(proc.pid,0)
            except ProcessLookupError:
                pass
            else:
                os.killpg(proc.pid,signal.SIGTERM)
                time.sleep(1)
                try:
                    os.killpg(proc.pid,0)
                except ProcessLookupError:
                    pass
                else:
                    os.killpg(proc.pid,signal.SIGKILL)
                    time.sleep(1)
                try:
                    os.killpg(proc.pid,0)
                except ProcessLookupError:
                    pass
                else:
                    raise ValueError("specialist_process_group_not_released")

class SpecialistAdapter:
    def __init__(self,cfg,artifacts,root,allow_plamo):
        self.identity,self.settings=cfg["identity"],cfg["settings"]
        self.arm=cfg["id"]
        self.artifacts=artifacts
        self.root=root
        self.allow_plamo=allow_plamo
        self.lifecycle=ModelLifecycle()

    def execute(self,batch):
        require(sys.executable==self.identity["python"],"specialist_interpreter")
        python_sha=file_sha(sys.executable)
        worker_sha=file_sha(ROOT/"scripts/capability_specialist_worker.py")
        expected=self.identity["runtime"]
        require({k:md.version(k) for k in expected}==expected,"specialist_runtime_drift")
        for item in self.identity["manifests"]:
            artifact=self.artifacts[item["id"]]
            require(artifact["manifest_sha256"]==item["sha"],"specialist_manifest_drift")
            verify_tree(Path(artifact["destination"]),artifact)
        if self.arm=="plamo-nvfp4":
            require(self.allow_plamo,"publisher_code_approval_required")
        root=Path(tempfile.mkdtemp(prefix="worker-",dir=self.root))
        path=self.artifacts[self.arm]["destination"]
        payload={"arm":self.arm,"model_path":path,
                 "tokenizer_path":self.artifacts["metricx-tokenizer"]["destination"],
                 "publisher_code_approved":self.allow_plamo,"packages":sorted(expected),
                 "settings":deepcopy(self.settings),
                 "items":[{"id":rid,"request":req} for rid,req in batch]}
        write_private(root/"input.json",payload)
        # Existing environment only, no credentials passed to child. Private
        # HOME/cache for this execution; no remote service/network request.
        home=root/"home"
        home.mkdir(mode=0o700)
        env={k:os.environ[k] for k in ("PATH","LANG","LC_ALL","LD_LIBRARY_PATH","CUDA_HOME") if k in os.environ}
        env.update(HOME=str(home),HF_HOME=str(home/"hf"),HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1",PYTHONDONTWRITEBYTECODE="1",
                   PYTHONPATH=str(ROOT/"src")+":"+str(ROOT),CUDA_VISIBLE_DEVICES="0",
                   VLLM_NO_USAGE_STATS="1",DO_NOT_TRACK="1",TOKENIZERS_PARALLELISM="false")
        # Keep caches on workspace, not constrained /tmp, when operator
        # chooses a workspace scratch root. Never mutate existing caches.
        env["XDG_CACHE_HOME"]=str(home/"cache")
        env["TMPDIR"]=str(root)
        before=gpu(24000 if self.arm!="metricx-bf16" else 12000)
        t=time.monotonic()
        with self.lifecycle.worker(resource_name="issue59-"+self.arm,
                                   min_free_vram_mb=24000 if self.arm!="metricx-bf16" else 12000):
            before=gpu(24000 if self.arm!="metricx-bf16" else 12000)
            owned_process([sys.executable,"-B","-m","scripts.capability_specialist_worker",
                           "--input",str(root/"input.json"),"--output",str(root/"output.json")],
                          env,root/"worker.log")
            after=gpu(0)
            require(after["free_mib"]>=before["free_mib"]-512,"specialist_gpu_release_unverified")
        batch_wall_s=time.monotonic()-t
        native=read_private(root/"output.json")
        require(file_sha(sys.executable)==python_sha
                and file_sha(ROOT/"scripts/capability_specialist_worker.py")==worker_sha,
                "worker_source_or_interpreter_drift")
        require(native["input_sha256"]==digest(payload) and native["runtime"]==expected
                and native["device"]=="cuda:0" and native["compute_capability"]=="12.0"
                and native["submitted_settings"]==self.settings,
                "specialist_worker_binding")
        require([r["id"] for r in native["rows"]]==[r for r,_ in batch],"specialist_result_binding")
        outputs={}
        for (rid,req),row in zip(batch,native["rows"],strict=True):
            if self.arm=="metricx-bf16":
                result=metricx_result(req,row["score"])
            else:
                # Preserve incomplete result as invalid receipt, not an
                # accepted truncated translation or a silent retry.
                result=({"owners":[o["id"] for o in req["owners"]],"text":row["text"].strip()}
                        if row["finish_reason"]=="stop" and "<|plamo:" not in row["text"]
                        else {})
            observed={k:v for k,v in native.items() if k!="rows"}
            observed.update(batch_wall_s=batch_wall_s,gpu_before=before,gpu_after=after,
                manifest_identity_sha256=digest(self.identity["manifests"]),
                worker_sha256=worker_sha,
                python_sha256=python_sha,
                native_request_sha256=digest(row["native_request"]),
                prompt_ids_sha256=row["prompt_ids_sha256"])
            if self.arm=="metricx-bf16":
                observed["raw_score"]=row["raw_score"]
            outputs[rid]={"result":result,"response":{"row":row,"batch_sha256":digest(native)},
                          "response_boundary":"normalized",
                          "metrics":metrics(input_tokens=row["input_tokens"],
                                             output_tokens=row.get("output_tokens"),
                                             cache_tokens=row.get("cache_tokens")),
                          "observed":observed}
        return outputs

def export(root,plan,approval_sha):
    import sqlite3
    from scripts.capability_eval import request_for, validate_receipt
    db=sqlite3.connect(private_file(root/"journal.sqlite").as_uri()+"?mode=ro",uri=True)
    try:
        require(db.execute("SELECT plan FROM meta").fetchall()==[(digest(plan),)]
                and db.execute("SELECT sha256 FROM admission").fetchall()==[(approval_sha,)],"export_identity")
        data=db.execute("SELECT id,state,receipt FROM work ORDER BY id").fetchall()
    finally:
        db.close()
    work={w["id"]:w for w in plan["work"]}
    require(len(data)==len(work) and {x[0] for x in data}==set(work),"export_coverage")
    rows=[]
    for rid,state,raw in data:
        w=work[rid]
        req,mapping=request_for(plan,w)
        rec={"id":rid,"state":state,"specimen":w["specimen"],"task":w["task"],
             "direction":req["direction"],"request_sha256":digest(req)}
        require(state in {"pending","running","succeeded","failed","interrupted","ineligible"}
                and (raw is None)==(state in {"pending","running"}),"export_state")
        if raw:
            r=json.loads(raw)
            require(r["id"]==rid and r["state"]==state and r["plan_sha256"]==digest(plan)
                    and r["receipt_sha256"]==digest({k:v for k,v in r.items() if k!="receipt_sha256"}),
                    "export_receipt")
            rec["receipt_sha256"]=r["receipt_sha256"]
            if state=="succeeded":
                d=r["detail"]
                require(d["request"]==req and d["request_sha256"]==digest(req)
                        and d["adapter_sha256"]==digest(plan["adapters"][0])
                        and d["option_mapping"]==mapping
                        and d["response_sha256"]==digest(d["receipt"]["response"]),"export_binding")
                n=d["receipt"]
                validate_receipt(req,n)
                require(n["response_boundary"]=="normalized","export_boundary")
                rec.update(result=n["result"],response_sha256=d["response_sha256"],
                           metrics=n["metrics"],observed=n["observed"],
                           response_boundary=n["response_boundary"])
            else:
                rec["failure_kind"]=str(r["detail"].get("reason","unknown"))[:80]
        rows.append(rec)
    return {"schema":"nemovox-issue59-c3-results/v1","code_sha":plan["code_sha"],
            "plan_sha256":digest(plan),"admission_sha256":approval_sha,
            "adapter":plan["adapters"][0]["id"],"work":rows,"semantic_outcomes":"NOT_ASSESSED"}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","run","export"])
    parser.add_argument("--arm",choices=contract()["arms"],required=True)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--release",type=Path,required=True)
    parser.add_argument("--release-sha",required=True)
    parser.add_argument("--metadata",type=Path)
    parser.add_argument("--live",action="store_true")
    parser.add_argument("--allow-plamo-publisher-code",action="store_true")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    root=private_root(args.root)
    plan,approval=exact_plan(args.arm,args.release,args.release_sha)
    plan_sha,approval_sha=digest(plan),digest(approval)
    if args.action=="prepare":
        require(not args.live and args.output is None,"prepare_only")
        write_private(root/"plan.json",plan)
        write_private(root/"admission.json",approval)
        return 0
    require(read_private(root/"plan.json")==plan and read_private(root/"admission.json")==approval,
            "private_plan_identity")
    if args.action=="export":
        require(not args.live and args.output is not None,"export_only")
        write_private(args.output,export(root,plan,approval_sha))
        return 0
    require(args.live and args.metadata and args.output is None,"live_admission")
    if args.arm=="plamo-nvfp4":
        require(args.allow_plamo_publisher_code,"publisher_code_approval_required")
    artifacts=admitted_metadata(args.metadata)
    adapter=SpecialistAdapter(plan["adapters"][0],artifacts,root,args.allow_plamo_publisher_code)
    summary=run(plan,plan_sha,root,{args.arm:adapter},admission=approval,
                admission_sha256=approval_sha)
    print(json.dumps(summary,sort_keys=True))
    return 0 if all(g["states"]=={"succeeded":sum(g["states"].values())} for g in summary["groups"]) else 2

if __name__=="__main__":
    raise SystemExit(main())

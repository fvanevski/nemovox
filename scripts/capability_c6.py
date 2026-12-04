"""C6 exact release and desktop-compatible runtime closeout."""
from __future__ import annotations
import argparse
from copy import deepcopy
import importlib.metadata as md
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from scripts.capability_eval import (digest, require, validate, verify_admission, verify_git_source,
    run, private_root, read_private, write_private, hexid, keys)
from scripts.capability_development import admission_for
from scripts.capability_acquisition import contract, admitted_metadata, verify_tree
from scripts.capability_adapters import gpu, metrics, file_sha
from scripts.capability_specialist_contracts import metricx_result
from scripts.capability_specialist_campaign import make_plan as c3_plan, completion_contract, owned_process, export, FIXTURE
from scripts.capability_c4_runtime import runtime_identity, host_overlay
from scripts.capability_c5_runtime import (ROOT, bootstrap_image, admitted_bootstrap,
    short_ipc, worker_env, owned_container)
from scripts.capability_c6_runtime import CONTRACT, c6_contract, DesktopSampler, inspect_nightly
from nvidia_transcribe.resource_lifecycle import ModelLifecycle

def make_plan(fixture,c,code,name):
    p=next(x for x in c["profiles"] if x["id"]==name)
    arm=p["model"]
    parent=completion_contract()
    parent={**parent,"policy":c["policy"]}
    plan=c3_plan(fixture,parent,code,arm)
    plan["policy_sha256"]=digest(c["policy"])
    plan["selection_sha256"]=digest({"c1_selection_sha256":fixture["plan"]["selection_sha256"],
                                     "c4_profile":p,"policy":c["policy"]})
    a=plan["adapters"][0]
    a["id"]=name
    a["settings"]=deepcopy(p["settings"])
    a["identity"]["profile"]=deepcopy(p)
    if p["backend"]=="docker":
        a["identity"]["runtime"]={"selector":p["image"],"image_id":p["image_id"],
                                   "repo_digest":p["repo_digest"],"binding":"CPU bootstrap and live runtime identity"}
        a["identity"]["python"]="container:bootstrap-resolved"
    for w in plan["work"]:
        w["adapter"]=name
        w["id"]=name+w["id"][len(arm):]
    return validate(plan)

def verify_release(release,expected,fixture,c,code):
    require(hexid(expected) and digest(release)==expected,"external_release_digest")
    keys(release,"schema code_sha contract_sha256 arms")
    require(release["schema"]=="nemovox-issue59-c6-release/v1"
            and release["code_sha"]==code and release["contract_sha256"]==digest(c),"release_source_binding")
    names={p["id"] for p in c["profiles"]}
    require(set(release["arms"])==names,"release_arm_coverage")
    out={}
    for name in names:
        entry=release["arms"][name]
        keys(entry,"plan_sha256 admission_sha256 work")
        require(hexid(entry["plan_sha256"]) and hexid(entry["admission_sha256"]),"release_sha256_shape")
        plan=make_plan(fixture,c,code,name)
        require(digest(plan)==entry["plan_sha256"] and len(plan["work"])==entry["work"],"release_plan_mismatch")
        approval=admission_for(plan)
        verify_admission(plan,digest(plan),approval,entry["admission_sha256"])
        out[name]=(plan,approval)
    return out

class C6Adapter:
    def __init__(self,cfg,artifacts,root,allow_plamo,*,sampler_factory=DesktopSampler):
        self.identity,self.settings=cfg["identity"],cfg["settings"]
        self.p=self.identity["profile"]
        self.artifacts,self.root,self.allow_plamo=artifacts,root,allow_plamo
        self.lifecycle=ModelLifecycle()
        self.sampler_factory=sampler_factory

    def execute(self,batch):
        p=self.p
        arm=p["model"]
        qe=arm=="metricx-bf16"
        expected=self.identity["runtime"]
        host=p["backend"]=="host"
        require(sys.executable==contract()["runtime"]["python"],"orchestrator_identity")
        if host:
            require({k:md.version(k) for k in expected}==expected,"host_runtime_drift")
            packages=sorted(expected)
        else:
            packages=sorted(set(contract()["runtime"]["common"])|set(contract()["runtime"]["translation"]))
        roots=[]
        for item in self.identity["manifests"]:
            artifact=self.artifacts[item["id"]]
            require(artifact["manifest_sha256"]==item["sha"],"manifest_drift")
            verify_tree(Path(artifact["destination"]),artifact)
            roots.append(artifact["destination"])
        require(shutil.disk_usage(self.root).free>=22*2**30,"workspace_reserve")
        if arm=="plamo-nvfp4":
            require(self.allow_plamo,"publisher_code_approval_required")
        root=Path(tempfile.mkdtemp(prefix="worker-",dir=self.root))
        ipc=short_ipc() if host else None
        env=worker_env(root,ipc if host else "/tmp")
        boot=None
        image=None
        overlay=None
        if host and p.get("rope_fix"):
            dest,overlay=host_overlay(root)
            if dest:
                env["PYTHONPATH"]=str(dest)+":"+env["PYTHONPATH"]
        if not host:
            boot=admitted_bootstrap(p,self.root)
            image=boot["image"]
            require(boot["result"]["runtime_identity"]["packages"].keys()==set(packages),
                    "bootstrap_package_coverage")
            if boot["result"]["overlay_path"]:
                env["PYTHONPATH"]=boot["result"]["overlay_path"]+":"+env["PYTHONPATH"]
        payload={"arm":arm,"profile":p["id"],"settings":deepcopy(self.settings),
                 "model_path":self.artifacts[arm]["destination"],
                 "tokenizer_path":self.artifacts["metricx-tokenizer"]["destination"],
                 "publisher_code_approved":self.allow_plamo,"packages":packages,
                 "preflight_path":str(root/"preflight.json"),
                 "runtime_binding":{"image":image,"bootstrap":boot,"overlay":overlay},
                 "generation_marker":str(root/"generation-started.json"),
                 "items":[{"id":rid,"request":req} for rid,req in batch]}
        write_private(root/"input.json",payload)
        worker_sha=file_sha(ROOT/"scripts/capability_specialist_worker.py")
        # Bind actual host runtime or immutable image ID before execution.
        binding={"profile":p["id"],"image":image,"bootstrap":boot,"overlay":overlay,"short_ipc_path":str(ipc) if ipc else "/tmp",
                 "host_runtime":runtime_identity(packages) if host else None,
                 "worker_sha256":worker_sha}
        write_private(root/"runtime-binding.json",binding)
        t=time.monotonic()
        container=None
        restored=False
        with self.lifecycle.worker(resource_name="issue59-"+p["id"],min_free_vram_mb=24000):
            before=gpu(24000)
            sampler=self.sampler_factory(root/"gpu-samples.json")
            failure=None
            try:
                with sampler:
                    if host:
                        owned_process([sys.executable,"-B","-m","scripts.capability_specialist_worker",
                                       "--input",str(root/"input.json"),"--output",str(root/"output.json")],
                                      env,root/"worker.log",on_start=sampler.set_group)
                    else:
                        container=owned_container(image,root,roots,env,
                            interpreter=boot["result"]["interpreter"],
                            readonly_extra=[Path(boot["attempt"])],on_start=sampler.set_container)
            except BaseException as exc:
                failure=exc
                raise
            finally:
                try:
                    after=gpu(0)
                    restored=(sampler.summary is not None and sampler.summary["resource_restored"]
                              and after["free_mib"]>=before["free_mib"]-512)
                    write_private(root/"restoration.json",{"before":before,"after":after,
                        "gpu_restored":restored,"admitted":sampler.admitted,
                        "owned_workload_started":sampler.started,"owned_cleanup_proved":sampler.cleanup_proved,
                        "generation_started":(root/"generation-started.json").exists(),
                        "sampler_summary":sampler.summary})
                    require(restored,"specialist_gpu_release_unverified")
                except Exception as diagnostic:
                    if failure is None:
                        raise
                    failure.add_note("restoration evidence: "+type(diagnostic).__name__)
        wall=time.monotonic()-t
        # Retain short owned IPC directory for diagnostic provenance. Never
        # remove a path after an uncertain release; no shared cache cleanup.
        require(read_private(root/"generation-started.json")["input_sha256"]==digest(payload),"generation_marker_binding")
        native=read_private(root/"output.json")
        preflight=read_private(root/"preflight.json")
        require(preflight["input_sha256"]==digest(payload)
                and preflight["submitted_settings"]==self.settings
                and preflight["runtime_identity"]==native["runtime_identity"],"worker_preflight_binding")
        require(file_sha(ROOT/"scripts/capability_specialist_worker.py")==worker_sha
                and native["input_sha256"]==digest(payload) and native["device"]=="cuda:0"
                and native["compute_capability"]=="12.0" and native["submitted_settings"]==self.settings,
                "worker_binding")
        require(set(native["runtime"])==set(packages)
                and native["runtime_identity"]["packages"]==native["runtime"],"runtime_receipt")
        if host:
            require(native["runtime"]==expected
                    and native["runtime_identity"]["python_sha256"]==binding["host_runtime"]["python_sha256"],
                    "host_runtime_receipt")
        if qe:
            require(native["tokenizer_proof"]==preflight["tokenizer_proof"],"metricx_preflight_binding")
        if not host:
            require(native["runtime_identity"]==boot["result"]["runtime_identity"],"bootstrap_result_runtime_drift")
        if p.get("rope_fix"):
            proof=native["rope_proof"]
            require(proof==preflight["rope_proof"] and proof["tiny_hunyuan_frequency_and_output_equal"] is True and proof["overflow_guard"] is True,
                    "rope_proof_required")
            require(proof["base_sha256"]==native["runtime_identity"]["vllm_base_sha256"]
                    and proof["utils_sha256"]==native["runtime_identity"]["vllm_utils_sha256"],"rope_source_binding")
            if overlay:
                require(proof["base_sha256"]==overlay["base_sha256"]
                        and proof["utils_sha256"]==overlay["utils_sha256"],"overlay_source_binding")
        require([r["id"] for r in native["rows"]]==[rid for rid,_ in batch],"result_binding")
        outputs={}
        for (rid,req),row in zip(batch,native["rows"],strict=True):
            if qe:
                result=metricx_result(req,row["score"])
            else:
                result=({"owners":[o["id"] for o in req["owners"]],"text":row["text"].strip()}
                        if row["finish_reason"]=="stop" and "<|plamo:" not in row["text"] else {})
            observed={k:v for k,v in native.items() if k!="rows"}
            observed.update(batch_wall_s=wall,gpu_before=before,gpu_after=after,
                            runtime_binding=binding,container=container,gpu_sample_summary=sampler.summary,
                            native_request_sha256=digest(row["native_request"]),
                            prompt_ids_sha256=row["prompt_ids_sha256"])
            if qe:
                observed["raw_score"]=row["raw_score"]
            outputs[rid]={"result":result,"response":{"row":row,"batch_sha256":digest(native)},
                          "response_boundary":"normalized","metrics":metrics(input_tokens=row["input_tokens"],
                              output_tokens=row.get("output_tokens"),cache_tokens=row.get("cache_tokens")),
                          "observed":observed}
        return outputs

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","bootstrap","run","export","inspect-nightly"])
    parser.add_argument("--arm",choices=[p["id"] for p in c6_contract()["profiles"]])
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--release",type=Path,required=True)
    parser.add_argument("--release-sha",required=True)
    parser.add_argument("--metadata",type=Path)
    parser.add_argument("--live",action="store_true")
    parser.add_argument("--allow-plamo-publisher-code",action="store_true")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    root=private_root(args.root)
    code=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    verify_git_source(ROOT,code,[Path(__file__).absolute(),FIXTURE,CONTRACT,
        ROOT/"scripts/capability_c5_runtime.py",ROOT/"scripts/capability_c6_runtime.py",
        ROOT/"scripts/capability_specialist_worker.py"])
    plans=verify_release(read_private(args.release),args.release_sha,
                         json.loads(FIXTURE.read_text()),c6_contract(),code)
    if args.action=="inspect-nightly":
        require(args.arm is None and not args.live and args.output is not None,"nightly_diagnostic_only")
        packages=sorted(set(contract()["runtime"]["common"])|set(contract()["runtime"]["translation"]))
        write_private(args.output,inspect_nightly(root,packages))
        return 0
    require(args.arm in plans,"arm_required")
    plan,approval=plans[args.arm]
    ps,ads=digest(plan),digest(approval)
    p=plan["adapters"][0]["identity"]["profile"]
    if args.action=="prepare":
        require(not args.live and args.output is None,"prepare_only")
        write_private(root/"plan.json",plan);write_private(root/"admission.json",approval)
        return 0
    require(read_private(root/"plan.json")==plan and read_private(root/"admission.json")==approval,"private_plan_identity")
    if args.action=="export":
        require(not args.live and args.output is not None,"export_only")
        result=export(root,plan,ads)
        result["schema"]="nemovox-issue59-c6-results/v1"
        write_private(args.output,result)
        return 0
    require(args.metadata and args.output is None,"metadata_required")
    artifacts=admitted_metadata(args.metadata)
    if args.action=="bootstrap":
        require(not args.live and p["backend"]=="docker","bootstrap_only")
        a=artifacts[p["model"]]
        verify_tree(Path(a["destination"]),a)
        packages=sorted(set(contract()["runtime"]["common"])|set(contract()["runtime"]["translation"]))
        bootstrap_image(p,root,[a["destination"]],packages)
        return 0
    require(args.live and not (root/"journal.sqlite").exists()
            and not list(root.glob("worker-*")),"new_live_attempt_required")
    if p["backend"]=="docker":
        admitted_bootstrap(p,root)
    adapter=C6Adapter(plan["adapters"][0],artifacts,root,args.allow_plamo_publisher_code)
    summary=run(plan,ps,root,{args.arm:adapter},admission=approval,admission_sha256=ads)
    print(json.dumps(summary,sort_keys=True))
    return 0 if all(g["states"]=={"succeeded":sum(g["states"].values())} for g in summary["groups"]) else 2

if __name__=="__main__":
    raise SystemExit(main())

"""C4 exact external policy release, runtime-bound specialist profiles."""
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
from scripts.capability_c4_runtime import (ROOT, CONTRACT, c4_contract, profile, snapshot_images,
    pinned_image, host_overlay, seed_plamo_cache, owned_container, runtime_identity)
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
        a["identity"]["runtime"]={"selector":p["image"],"binding":"pre-run local immutable image ID; actual runtime receipt"}
        a["identity"]["python"]="container:python"
    for w in plan["work"]:
        w["adapter"]=name
        w["id"]=name+w["id"][len(arm):]
    return validate(plan)

def verify_release(release,expected,fixture,c,code):
    require(hexid(expected) and digest(release)==expected,"external_release_digest")
    keys(release,"schema code_sha contract_sha256 arms")
    require(release["schema"]=="nemovox-issue59-c4-release/v1"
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

class C4Adapter:
    def __init__(self,cfg,artifacts,root,images,allow_plamo):
        self.identity,self.settings=cfg["identity"],cfg["settings"]
        self.p=self.identity["profile"]
        self.artifacts,self.root,self.images,self.allow_plamo=artifacts,root,images,allow_plamo
        self.lifecycle=ModelLifecycle()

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
        home=root/"home";home.mkdir(mode=0o700)
        env={k:os.environ[k] for k in ("PATH","LANG","LC_ALL","LD_LIBRARY_PATH","CUDA_HOME") if k in os.environ}
        env.update(HOME=str(home),HF_HOME=str(home/"hf"),HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1",PYTHONDONTWRITEBYTECODE="1",
                   PYTHONPATH=str(ROOT/"src")+":"+str(ROOT),CUDA_VISIBLE_DEVICES="0",
                   VLLM_NO_USAGE_STATS="1",DO_NOT_TRACK="1",TOKENIZERS_PARALLELISM="false",
                   XDG_CACHE_HOME=str(home/"cache"),TMPDIR=str(root))
        overlay=None; image=None; cache=None
        if p.get("rope_fix") and host:
            dest,overlay=host_overlay(root)
            if dest:
                env["PYTHONPATH"]=str(dest)+":"+env["PYTHONPATH"]
        if not host:
            require(self.images is not None,"image_snapshot_required")
            image=pinned_image(self.images,p["image"])
        before=gpu(12000 if qe else 24000)
        if p.get("cache"):
            cache=seed_plamo_cache(home,before["driver"])
        payload={"arm":arm,"profile":p["id"],"settings":deepcopy(self.settings),
                 "model_path":self.artifacts[arm]["destination"],
                 "tokenizer_path":self.artifacts["metricx-tokenizer"]["destination"],
                 "publisher_code_approved":self.allow_plamo,"packages":packages,
                 "preflight_path":str(root/"preflight.json"),
                 "runtime_binding":{"image":image,"overlay":overlay,"cache":cache},
                 "items":[{"id":rid,"request":req} for rid,req in batch]}
        write_private(root/"input.json",payload)
        worker_sha=file_sha(ROOT/"scripts/capability_specialist_worker.py")
        # Bind actual host runtime or immutable image ID before execution.
        binding={"profile":p["id"],"image":image,"overlay":overlay,"cache":cache,
                 "host_runtime":runtime_identity(packages) if host else None,
                 "worker_sha256":worker_sha}
        write_private(root/"runtime-binding.json",binding)
        t=time.monotonic()
        container=None
        with self.lifecycle.worker(resource_name="issue59-"+p["id"],min_free_vram_mb=12000 if qe else 24000):
            before=gpu(12000 if qe else 24000)
            if host:
                owned_process([sys.executable,"-B","-m","scripts.capability_specialist_worker",
                               "--input",str(root/"input.json"),"--output",str(root/"output.json")],
                              env,root/"worker.log")
            else:
                container=owned_container(image,root,roots,env,root/"worker.log")
            after=gpu(0)
            require(after["free_mib"]>=before["free_mib"]-512,"specialist_gpu_release_unverified")
        wall=time.monotonic()-t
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
        if p.get("rope_fix"):
            proof=native["rope_proof"]
            require(proof==preflight["rope_proof"] and proof["tiny_hunyuan_frequency_and_output_equal"] is True and proof["overflow_guard"] is True,
                    "rope_proof_required")
            if overlay:
                require(proof["base_sha256"]==overlay["base_sha256"] and proof["utils_sha256"]==overlay["utils_sha256"],
                        "overlay_source_binding")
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
                            runtime_binding=binding,container=container,
                            native_request_sha256=digest(row["native_request"]),
                            prompt_ids_sha256=row["prompt_ids_sha256"])
            if qe:
                observed["raw_score"]=row["raw_score"]
            outputs[rid]={"result":result,"response":{"row":row,"batch_sha256":digest(native)},
                          "response_boundary":"normalized","metrics":metrics(input_tokens=row["input_tokens"],
                              output_tokens=row.get("output_tokens"),cache_tokens=row.get("cache_tokens")),
                          "observed":observed}
        return outputs

def fallback_allowed(root,plans):
    import sqlite3
    from scripts.capability_eval import private_file
    # Resource restoration is attested by the host; check actual journal
    # identity and absence of succeeded/running rows, not just summary prose.
    for name in ("hy-host-graph","hy-latest-graph","hy-nightly-graph"):
        armroot=root/name
        record=read_private(armroot/"disposition.json")
        require(record["profile"]==name and record["state"] in {"failed","blocked","duplicate_image"}
                and record["resource_restored"] is True,"fallback_not_eligible")
        path=armroot/"journal.sqlite"
        if path.exists() or path.is_symlink():
            plan,approval=plans[name]
            with sqlite3.connect(private_file(path).as_uri()+"?mode=ro",uri=True) as db:
                require(db.execute("SELECT plan FROM meta").fetchall()==[(digest(plan),)]
                        and db.execute("SELECT sha256 FROM admission").fetchall()==[(digest(approval),)],
                        "fallback_journal_identity")
                rows=db.execute("SELECT id,state FROM work").fetchall()
            require({rid for rid,_ in rows}=={w["id"] for w in plan["work"]}
                    and all(state in {"failed","pending","interrupted","ineligible"} for _,state in rows),
                    "fallback_graph_attempt_succeeded_or_running")
    record=read_private(root/"hy-host-graph"/"disposition.json")
    require(record.get("host_rope_fix_established") is True,"fallback_rope_fix_unverified")
    proofs=[]
    for f in (root/"hy-host-graph").glob("worker-*/preflight.json"):
        proof=read_private(f)
        payload=read_private(f.parent/"input.json")
        require(proof["input_sha256"]==digest(payload)
                and payload["profile"]=="hy-host-graph"
                and proof["submitted_settings"]==profile("hy-host-graph")["settings"],
                "fallback_preflight_binding")
        q=proof["rope_proof"]
        require(q["tiny_hunyuan_frequency_and_output_equal"] is True and q["overflow_guard"] is True,
                "fallback_rope_fix_unverified")
        proofs.append(q)
    require(len(proofs)==1,"fallback_rope_fix_unverified")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["snapshot","prepare","run","export"])
    parser.add_argument("--arm",choices=[p["id"] for p in c4_contract()["profiles"]])
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--release",type=Path,required=True)
    parser.add_argument("--release-sha",required=True)
    parser.add_argument("--metadata",type=Path)
    parser.add_argument("--images",type=Path)
    parser.add_argument("--live",action="store_true")
    parser.add_argument("--allow-plamo-publisher-code",action="store_true")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    root=private_root(args.root)
    code=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    verify_git_source(ROOT,code,[Path(__file__).absolute(),FIXTURE,CONTRACT,
        ROOT/"scripts/capability_c4_runtime.py",ROOT/"scripts/capability_specialist_worker.py"])
    plans=verify_release(read_private(args.release),args.release_sha,
                         json.loads(FIXTURE.read_text()),c4_contract(),code)
    if args.action=="snapshot":
        require(not args.live and args.output is not None and args.arm is None,"snapshot_only")
        snapshot_images(args.output)
        return 0
    require(args.arm in plans,"arm_required")
    plan,approval=plans[args.arm]
    ps,ads=digest(plan),digest(approval)
    if args.action=="prepare":
        require(not args.live and args.output is None,"prepare_only")
        write_private(root/"plan.json",plan);write_private(root/"admission.json",approval)
        return 0
    require(read_private(root/"plan.json")==plan and read_private(root/"admission.json")==approval,"private_plan_identity")
    if args.action=="export":
        require(not args.live and args.output is not None,"export_only")
        result=export(root,plan,ads)
        result["schema"]="nemovox-issue59-c4-results/v1"
        write_private(args.output,result)
        return 0
    require(args.live and args.metadata and args.output is None,"live_admission")
    if args.arm=="hy-host-compile":
        fallback_allowed(root.parent,plans)
    artifacts=admitted_metadata(args.metadata)
    adapter=C4Adapter(plan["adapters"][0],artifacts,root,args.images,args.allow_plamo_publisher_code)
    summary=run(plan,ps,root,{args.arm:adapter},admission=approval,admission_sha256=ads)
    print(json.dumps(summary,sort_keys=True))
    return 0 if all(g["states"]=={"succeeded":sum(g["states"].values())} for g in summary["groups"]) else 2

if __name__=="__main__":
    raise SystemExit(main())

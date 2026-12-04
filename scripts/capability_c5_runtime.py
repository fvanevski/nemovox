"""C5 owned container bootstrap, short IPC paths and GPU telemetry."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from scripts.capability_eval import require, digest, read_private, write_private
from scripts.capability_adapters import file_sha
from scripts.capability_c4_runtime import ROOT, docker_output, runtime_identity, host_overlay

CONTRACT=ROOT/"docs/capability-evaluation/ISSUE_59_C5_CONTRACT.json"
LABEL="nemovox.issue59.c5"
BOOTSTRAP_SHELL='p=$(command -v python3 || command -v python) || exit 127; test -x "$p" || exit 126; exec "$p" "$@"'

def c5_contract():
    return json.loads(CONTRACT.read_text(encoding="utf-8"))

def image_record(p):
    rows=json.loads(docker_output("image","inspect",p["image_id"]))
    require(len(rows)==1,"image_identity")
    r=rows[0]
    require(r["Id"]==p["image_id"] and r.get("Os")=="linux"
            and p["repo_digest"] in (r.get("RepoDigests") or []),"image_identity")
    return {"tag":p["image"],"id":r["Id"],"repo_digest":p["repo_digest"],
            "architecture":r["Architecture"],"created":r["Created"]}

def short_ipc():
    # Independent of durable worktree/cache hierarchy; workspace keeps large
    # temporary files off constrained /tmp. Fresh owner-private path.
    path=Path(tempfile.mkdtemp(prefix="nvx5-",dir="/workspace"))
    require(path.resolve()==path and len(os.fsencode(path))<=32
            and stat.S_IMODE(path.stat().st_mode)==0o700,"short_ipc_path")
    return path

def worker_env(root,tmp):
    home=root/"home"
    home.mkdir(mode=0o700)
    env={k:os.environ[k] for k in ("PATH","LANG","LC_ALL","LD_LIBRARY_PATH","CUDA_HOME") if k in os.environ}
    env.update(HOME=str(home),HF_HOME=str(home/"hf"),HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1",PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=str(ROOT/"src")+":"+str(ROOT),CUDA_VISIBLE_DEVICES="0",
               VLLM_NO_USAGE_STATS="1",DO_NOT_TRACK="1",TOKENIZERS_PARALLELISM="false",
               XDG_CACHE_HOME=str(home/"cache"),TMPDIR=str(tmp))
    return env

def container_args(record,root,assets,env,name,*,bootstrap=False,interpreter=None,readonly_extra=()):
    require(re.fullmatch(r"sha256:[a-f0-9]{64}",record["id"]),"container_image_id")
    if not bootstrap:
        require(isinstance(interpreter,str) and Path(interpreter).is_absolute()
                and not any(c.isspace() for c in interpreter),"container_interpreter")
    args=["docker","create","--pull=never","--name",name,"--label",LABEL+"="+name,
          "--network=none","--read-only","--cap-drop=ALL","--security-opt=no-new-privileges",
          "--user",f"{os.getuid()}:{os.getgid()}","--shm-size=4g",
          "--tmpfs","/tmp:rw,nosuid,nodev,size=4g","--init","--workdir",str(ROOT)]
    if not bootstrap:
        args+=["--gpus","device=0"]
    args+=["--entrypoint","/bin/sh" if bootstrap else interpreter]
    mounts=[(ROOT,True),(root,False),*[(Path(a),True) for a in assets],
            *[(Path(a),True) for a in readonly_extra]]
    require(len({str(x) for x,_ in mounts})==len(mounts),"duplicate_mount")
    for path,ro in mounts:
        s=str(path)
        require("," not in s and path.resolve()==path,"mount_path")
        args+=["--mount",f"type=bind,src={s},dst={s}"+(",readonly" if ro else "")]
    for key,value in env.items():
        if key not in {"PATH","LD_LIBRARY_PATH","CUDA_HOME","LANG","LC_ALL","TMPDIR","CUDA_VISIBLE_DEVICES"}:
            args+=["--env",key+"="+value]
    args+=["--env","TMPDIR=/tmp","--env","CUDA_VISIBLE_DEVICES="+("" if bootstrap else "0")]
    if bootstrap:
        args+=["--env","NVIDIA_VISIBLE_DEVICES=void"]
        return args+[record["id"],"-c",BOOTSTRAP_SHELL,"nemovox-bootstrap","-B","-m",
                     "scripts.capability_c5_runtime","--bootstrap-input",str(root/"input.json"),
                     "--bootstrap-output",str(root/"output.json")]
    return args+[record["id"],"-B","-m","scripts.capability_specialist_worker",
                 "--input",str(root/"input.json"),"--output",str(root/"output.json")]

def owned_container(record,root,assets,env,*,bootstrap=False,interpreter=None,readonly_extra=(),on_start=None):
    name="nemovox-c5-"+uuid.uuid4().hex
    cid=None
    rc=None
    start=time.monotonic()
    try:
        cid=subprocess.check_output(container_args(record,root,assets,env,name,bootstrap=bootstrap,
                       interpreter=interpreter,readonly_extra=readonly_extra),text=True,timeout=60).strip()
        require(re.fullmatch(r"[a-f0-9]{64}",cid),"container_id")
        if on_start:
            on_start(cid)
        info=json.loads(docker_output("container","inspect",cid))[0]
        require(info["Id"]==cid and info["Image"]==record["id"]
                and info["Config"]["Labels"][LABEL]==name,"container_binding")
        with (root/"worker.log").open("xb") as f:
            rc=subprocess.run(["docker","start","-a",cid],stdout=f,stderr=subprocess.STDOUT,
                              timeout=180 if bootstrap else 1200).returncode
        require(rc==0,"specialist_container_exit")
        end=json.loads(docker_output("container","inspect",cid))[0]
        require(not end["State"]["Running"] and end["State"]["ExitCode"]==0,"container_exit_state")
    finally:
        # List by our unique label even after create/attach timeout. A daemon
        # error is NOT proof of absence. Never remove anything not ours.
        ids=docker_output("ps","-aq","--no-trunc","--filter","label="+LABEL+"="+name).splitlines()
        require(len(ids)<=1,"container_cleanup_ambiguity")
        for owned in ids:
            info=json.loads(docker_output("container","inspect",owned))[0]
            require(info["Id"]==owned and info["Image"]==record["id"]
                    and info["Config"]["Labels"].get(LABEL)==name
                    and (cid is None or cid==owned),"container_cleanup_identity")
            docker_output("rm","-f",owned,timeout=60)
        require(not docker_output("ps","-aq","--no-trunc","--filter","label="+LABEL+"="+name),
                "container_release_unverified")
        write_private(root/"container-lifecycle.json",
                      {"image":record,"container_id":cid,"name":name,"removed":True,
                       "bootstrap":bootstrap,"exit_code":rc,"wall_s":time.monotonic()-start})
    return read_private(root/"container-lifecycle.json")

def bootstrap_child(inp,out):
    payload=read_private(inp)
    if payload.get("diagnostic")=="c6-nightly":
        from scripts.capability_c6_runtime import nightly_child
        return nightly_child(payload,out)
    require(payload["profile"].startswith(("c5-","c6-","c7-")),"bootstrap_profile")
    from scripts.capability_c4_runtime import profile
    p=profile(payload["profile"])
    require(p["backend"]=="docker" and payload["image"]["id"]==p["image_id"],"bootstrap_image")
    # No model load or GPU allocation. If necessary apply the exact known
    # two-file backport to a private package copy, never image files.
    dest,overlay=host_overlay(inp.parent)
    if dest:
        sys.path.insert(0,str(dest))
    from scripts import capability_specialist_worker as worker
    require(Path(worker.__file__).resolve()==ROOT/"scripts/capability_specialist_worker.py",
            "bootstrap_candidate_import")
    # Source identities and executable/package resolution are CPU-only.
    # The full Hunyuan numerical proof runs in the actual GPU worker before LLM().
    ident=runtime_identity(payload["packages"])
    require(Path(sys.executable).is_absolute(),"bootstrap_python_path")
    write_private(out,{"input_sha256":digest(payload),"interpreter":sys.executable,
                       "runtime_identity":ident,"overlay":overlay,
                       "overlay_path":str(dest) if dest else None,
                       "worker_sha256":file_sha(worker.__file__),"gpu_model_allocated":False})

def bootstrap_image(p,root,assets,packages):
    record=image_record(p)
    require(not (root/"bootstrap.json").exists(),"bootstrap_already_complete")
    # At most one retry for CPU-only setup/launcher friction, no inference
    # journal exists. Keep all earlier attempt directories and diagnostics.
    require(not (root/"journal.sqlite").exists() and len(list(root.glob("bootstrap-*")))<2,
            "bootstrap_attempt_limit")
    attempt=Path(tempfile.mkdtemp(prefix="bootstrap-",dir=root))
    env=worker_env(attempt,"/tmp")
    payload={"profile":p["id"],"image":record,"packages":packages}
    write_private(attempt/"input.json",payload)
    lifecycle=owned_container(record,attempt,assets,env,bootstrap=True)
    result=read_private(attempt/"output.json")
    require(result["input_sha256"]==digest(payload) and result["gpu_model_allocated"] is False
            and result["worker_sha256"]==file_sha(ROOT/"scripts/capability_specialist_worker.py"),
            "bootstrap_result_identity")
    write_private(root/"bootstrap.json",{"profile":p["id"],"image":record,"attempt":str(attempt),
                                         "result":result,"lifecycle":lifecycle})
    return read_private(root/"bootstrap.json")

def admitted_bootstrap(p,root):
    b=read_private(root/"bootstrap.json")
    require(b["profile"]==p["id"] and b["image"]==image_record(p),"bootstrap_image_drift")
    attempt=Path(b["attempt"])
    require(attempt.parent==root and attempt.name.startswith("bootstrap-")
            and attempt.resolve()==attempt,"bootstrap_attempt_path")
    result=read_private(attempt/"output.json")
    require(result==b["result"] and result["input_sha256"]==digest(read_private(attempt/"input.json"))
            and b["lifecycle"]==read_private(attempt/"container-lifecycle.json")
            and b["lifecycle"]["removed"] is True,"bootstrap_receipt_drift")
    if result["overlay_path"]:
        overlay=Path(result["overlay_path"])
        require(overlay==attempt/"overlay" and overlay.resolve()==overlay,"bootstrap_overlay_path")
        from scripts.capability_c4_runtime import vllm_sources
        a,u=vllm_sources(overlay/"vllm")
        require(file_sha(a)==result["overlay"]["base_sha256"]
                and file_sha(u)==result["overlay"]["utils_sha256"],"bootstrap_overlay_drift")
    return b

def verify_bootstrap_runtime(payload):
    b=payload["runtime_binding"]["bootstrap"]["result"]
    require(sys.executable==b["interpreter"]
            and runtime_identity(payload["packages"])==b["runtime_identity"]
            and file_sha(ROOT/"scripts/capability_specialist_worker.py")==b["worker_sha256"],
            "bootstrap_live_runtime_drift")

def smi(*args):
    return subprocess.check_output(["nvidia-smi",*args,"--format=csv,noheader,nounits"],
                                   text=True,timeout=5)

def owner_matches(pid,owner):
    if owner is None:
        return False
    kind,value=owner
    try:
        if kind=="group":
            tail=Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()
            return int(tail[2])==value
        if kind=="container":
            return value in Path(f"/proc/{pid}/cgroup").read_text()
    except (OSError,ValueError,IndexError):
        pass
    return False

def sample_gpu(owner):
    device=list(csv.reader(smi("--query-gpu=memory.used,memory.free,memory.total").splitlines()))
    require(len(device)==1 and len(device[0])==3,"single_gpu_sample")
    used,free,total=[int(v.strip()) for v in device[0]]
    apps=[]
    for row in csv.reader(smi("--query-compute-apps=pid,process_name,used_gpu_memory").splitlines()):
        require(len(row)==3,"compute_sample_shape")
        pid=int(row[0].strip())
        val=row[2].strip()
        apps.append({"pid":pid,"name":Path(row[1].strip()).name,
                     "used_mib":int(val) if val.isdigit() else None,
                     "owned":owner_matches(pid,owner)})
    return {"monotonic_s":time.monotonic(),"device_used_mib":used,"device_free_mib":free,
            "device_total_mib":total,"compute_apps":apps}

def summarize_samples(rows,errors):
    values=[r["device_used_mib"] for r in rows]
    owned=[a["used_mib"] for r in rows for a in r["compute_apps"]
           if a["owned"] and a["used_mib"] is not None]
    totals=[sum(a["used_mib"] for a in r["compute_apps"] if a["owned"])
            for r in rows if any(a["owned"] for a in r["compute_apps"])
            and all(a["used_mib"] is not None for a in r["compute_apps"] if a["owned"])]
    return {"sample_count":len(rows),"sample_errors":errors,"target_interval_s":1.0,
            "elapsed_s":rows[-1]["monotonic_s"]-rows[0]["monotonic_s"] if len(rows)>1 else None,
            "device_peak_used_mib":max(values,default=None),
            "owned_sampled_single_process_peak_mib":max(owned,default=None),
            "owned_sampled_sum_peak_mib":max(totals,default=None),
            "unattributed_compute_pids":sorted({a["pid"] for r in rows for a in r["compute_apps"] if not a["owned"]}),
            "not_pytorch_allocated":True}

class GPUSampler:
    def __init__(self,path):
        self.path=path
        self.rows=[]
        self.errors=[]
        self.stop=threading.Event()
        self.owner=None
        self.thread=None
        self.summary=None
    def set_group(self,pid):
        self.owner=("group",pid)
    def set_container(self,cid):
        self.owner=("container",cid)
    def _loop(self):
        while not self.stop.wait(1.0):
            try:
                self.rows.append(sample_gpu(self.owner))
            except (OSError,ValueError,subprocess.SubprocessError) as exc:
                self.errors.append(type(exc).__name__)
    def __enter__(self):
        self.rows.append(sample_gpu(None))
        require(not self.rows[0]["compute_apps"],"gpu_not_quiescent")
        self.thread=threading.Thread(target=self._loop,daemon=True)
        self.thread.start()
        return self
    def __exit__(self,*exc):
        self.stop.set()
        self.thread.join(timeout=15)
        require(not self.thread.is_alive(),"sampler_stop_unverified")
        final=None
        try:
            final=sample_gpu(self.owner)
            self.rows.append(final)
        except (OSError,ValueError,subprocess.SubprocessError) as err:
            self.errors.append(type(err).__name__)
        self.summary=summarize_samples(self.rows,self.errors)
        self.summary["final_compute_quiescent"]=final is not None and not final["compute_apps"]
        write_private(self.path,{"samples":self.rows,"summary":self.summary})
        require(self.summary["final_compute_quiescent"],"gpu_compute_release_unverified")
        return False

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bootstrap-input",type=Path,required=True)
    p.add_argument("--bootstrap-output",type=Path,required=True)
    a=p.parse_args()
    bootstrap_child(a.bootstrap_input,a.bootstrap_output)
    return 0

if __name__=="__main__":
    raise SystemExit(main())

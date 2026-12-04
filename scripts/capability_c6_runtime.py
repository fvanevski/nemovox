"""C6 protected desktop baseline and admission/restoration evidence."""
from __future__ import annotations
import ast
import importlib.metadata as md
import importlib.util
import os
from pathlib import Path
import stat
import sys
import threading
import time
import tempfile
import subprocess

from scripts.capability_eval import require, digest, read_private, write_private
from scripts.capability_adapters import file_sha
from scripts.capability_c5_runtime import (ROOT, image_record, worker_env, owned_container,
    sample_gpu, summarize_samples)
from scripts.capability_c4_runtime import vllm_sources, git_blob, has_fix

CONTRACT=ROOT/"docs/capability-evaluation/ISSUE_59_C6_CONTRACT.json"
DESKTOP_EXE="/usr/bin/kwin_wayland"
DESKTOP_MAX_MIB=1024

def c6_contract():
    import json
    return json.loads(CONTRACT.read_text(encoding="utf-8"))

def process_identity(pid):
    """Read start time twice to reject PID reuse during observation."""
    root=Path("/proc")/str(pid)
    def start():
        return int((root/"stat").read_text().rsplit(")",1)[1].split()[19])
    first=start()
    exe=os.readlink(root/"exe")
    uid=int(next(x for x in (root/"status").read_text().splitlines() if x.startswith("Uid:")).split()[1])
    require(first==start(),"process_identity_race")
    return {"pid":pid,"start_ticks":first,"exe":exe,"uid":uid}

def desktop_identity(app,identity,uid):
    return (identity is not None and identity["pid"]==app["pid"]
            and identity["uid"]==uid and identity["exe"]==DESKTOP_EXE
            and app["name"]=="kwin_wayland" and type(app["used_mib"]) is int
            and 0<=app["used_mib"]<=DESKTOP_MAX_MIB and not app["owned"])

def classify(row,baseline=None,*,identity_fn=process_identity,uid=None):
    uid=os.getuid() if uid is None else uid
    apps=[]
    for source in row["compute_apps"]:
        a=dict(source)
        try:
            ident=identity_fn(a["pid"])
        except (OSError,ValueError,KeyError,IndexError,StopIteration):
            ident=None
        a["identity"]=ident
        if a["owned"]:
            a["classification"]="owned"
        elif desktop_identity(a,ident,uid) and (baseline is None or baseline.get(a["pid"])==ident):
            a["classification"]="protected"
        else:
            a["classification"]="unknown"
        apps.append(a)
    return {**row,"compute_apps":apps}

def baseline_of(row):
    return {a["pid"]:a["identity"] for a in row["compute_apps"] if a["classification"]=="protected"}

def restoration(initial,final,baseline,started,cleanup_proved):
    if final is None or initial is None:
        return {"baseline_preserved":None,"owned_compute_released":None,
                "capacity_restored":None,"unknown_compute_present":None,"resource_restored":False}
    protected=baseline_of(final)==baseline
    no_owned=not any(a["classification"]=="owned" for a in final["compute_apps"])
    unknown=any(a["classification"]=="unknown" for a in final["compute_apps"])
    # Rejected admission: an unknown pre-existing process is not our leak.
    # It remains a blocker; do not call the host quiescent or authorize live.
    capacity=final["device_free_mib"]>=initial["device_free_mib"]-512
    released=no_owned and (not started or cleanup_proved)
    return {"baseline_preserved":protected,"owned_compute_released":released,
            "capacity_restored":capacity,"unknown_compute_present":unknown,
            "resource_restored":protected and released and capacity and not unknown}

class DesktopSampler:
    def __init__(self,path,*,sample_fn=sample_gpu,identity_fn=process_identity,uid=None):
        self.path=path
        self.sample_fn=sample_fn
        self.identity_fn=identity_fn
        self.uid=uid
        self.rows=[]
        self.errors=[]
        self.stop=threading.Event()
        self.owner=None
        self.thread=None
        self.baseline={}
        self.admitted=False
        self.started=False
        self.cleanup_proved=False
        self.summary=None

    def _sample(self,initial=False):
        row=classify(self.sample_fn(self.owner),None if initial else self.baseline,
                     identity_fn=self.identity_fn,uid=self.uid)
        self.rows.append(row)
        return row

    def set_group(self,pid):
        self.owner=("group",pid)
        self.started=True

    def set_container(self,cid):
        self.owner=("container",cid)
        self.started=True

    def _loop(self):
        while not self.stop.wait(1.0):
            try:
                self._sample()
            except (OSError,ValueError,subprocess.SubprocessError) as exc:
                self.errors.append(type(exc).__name__)

    def _cleanup_evidence(self):
        if not self.started:
            return True
        kind,value=self.owner
        if kind=="group":
            try:
                os.killpg(value,0)
            except ProcessLookupError:
                return True
            except OSError:
                return False
            return False
        try:
            record=read_private(self.path.parent/"container-lifecycle.json")
            return record["container_id"]==value and record["removed"] is True
        except (OSError,ValueError,KeyError):
            return False

    def _finish(self,reason):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=15)
            if self.thread.is_alive():
                self.errors.append("sampler_stop_unverified")
        final=None
        initial=self.rows[0] if self.rows else None
        try:
            final=self._sample()
        except (OSError,ValueError,subprocess.SubprocessError) as exc:
            self.errors.append(type(exc).__name__)
        self.cleanup_proved=self._cleanup_evidence()
        result=restoration(initial,final,self.baseline,self.started,self.cleanup_proved)
        if self.thread is not None and self.thread.is_alive():
            result["resource_restored"]=False
        self.summary=summarize_samples(self.rows,self.errors)
        self.summary["unattributed_compute_pids"]=sorted({a["pid"] for r in self.rows for a in r["compute_apps"]
                                                          if a["classification"]=="unknown"})
        self.summary.update(result,admitted=self.admitted,admission_or_exit_reason=reason,
                            owned_workload_started=self.started,owned_cleanup_proved=self.cleanup_proved,
                            protected_baseline=list(self.baseline.values()),
                            unknown_seen=any(a["classification"]=="unknown" for r in self.rows for a in r["compute_apps"]))
        write_private(self.path,{"samples":self.rows,"summary":self.summary})

    def __enter__(self):
        try:
            first=self._sample(initial=True)
            self.baseline=baseline_of(first)
            require(not any(a["classification"]!="protected" for a in first["compute_apps"]),
                    "competing_or_unknown_gpu_process")
            require(first["device_free_mib"]>=24000,"gpu_capacity")
            self.admitted=True
            self.thread=threading.Thread(target=self._loop,daemon=True)
            self.thread.start()
            return self
        except BaseException as exc:
            try:
                self._finish(str(exc) if isinstance(exc,ValueError) else type(exc).__name__)
            except Exception as diagnostic:
                exc.add_note("sampler diagnostic failure: "+type(diagnostic).__name__)
            raise

    def __exit__(self,typ,exc,tb):
        try:
            self._finish("completed" if exc is None else type(exc).__name__)
            require(self.summary["resource_restored"],"specialist_gpu_release_unverified")
        except Exception as diagnostic:
            if exc is None:
                raise
            exc.add_note("restoration/telemetry failure: "+type(diagnostic).__name__)
        return False

def nightly_child(payload,out):
    p=c6_contract()["nightly_diagnostic"]
    require(payload["image"]["id"]==p["image_id"],"nightly_image_identity")
    spec=importlib.util.find_spec("vllm")
    require(spec and spec.origin,"vllm_package")
    base,utils=vllm_sources(Path(spec.origin).resolve().parent)
    files=[]
    for path in (base,utils):
        data=path.read_bytes()
        require(len(data)<=512*1024,"nightly_source_bound")
        text=data.decode()
        tree=ast.parse(text)
        lines=text.splitlines()
        excerpt=set()
        for node in ast.walk(tree):
            if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and (
                "rope" in node.name.lower() or node.name=="can_enable_torch_compile"):
                excerpt.update(range(node.lineno-1,min(node.end_lineno,node.lineno+100)))
        for i,line in enumerate(lines):
            if any(x in line.lower() for x in ("dynamic_rope","noop_dynamic","pipeline_parallel()","can_enable_torch_compile")):
                excerpt.update(range(max(0,i-4),min(len(lines),i+5)))
        require(len(excerpt)<=400,"nightly_excerpt_bound")
        files.append({"name":path.name,"sha256":file_sha(path),"git_blob":git_blob(data),
                      "bytes":len(data),"excerpt":[{"line":i+1,"text":lines[i]} for i in sorted(excerpt)]})
    packages={}
    for k in payload["packages"]:
        try:packages[k]=md.version(k)
        except md.PackageNotFoundError:packages[k]=None
    write_private(out,{"input_sha256":digest(payload),"interpreter":sys.executable,
                       "python":sys.version,"packages":packages,"files":files,
                       "legacy_helper_detected":has_fix(base.read_bytes(),utils.read_bytes()),
                       "gpu_allocated":False,"source_modified":False})

def inspect_nightly(root,packages):
    p=c6_contract()["nightly_diagnostic"]
    record=image_record(p)
    attempt=Path(tempfile.mkdtemp(prefix="nightly-inspect-",dir=root))
    env=worker_env(attempt,"/tmp")
    payload={"diagnostic":"c6-nightly","image":record,"packages":packages}
    write_private(attempt/"input.json",payload)
    lifecycle=owned_container(record,attempt,[],env,bootstrap=True)
    result=read_private(attempt/"output.json")
    require(result["input_sha256"]==digest(payload) and result["gpu_allocated"] is False
            and result["source_modified"] is False,"nightly_diagnostic_binding")
    return {"result":result,"image":record,"lifecycle":lifecycle}

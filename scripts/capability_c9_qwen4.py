"""Owned Qwen4/NInfer comparison, with dedicated transient user-service containment."""
from __future__ import annotations
from contextlib import contextmanager
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
import tomllib
import urllib.request
import urllib.error
import uuid

from scripts.capability_eval import canonical,digest,require,read_private,write_private,private_root,private_file,_pairs
from scripts.capability_adapters import file_sha,gpu,metrics,CHOICE_SCHEMA,unit_argv
from scripts.capability_c8_runtime import (messages,choice_result,count,require_free,verify_listeners,
    listeners,stat_identity,NoRedirect,health_ready,local_http)
from scripts.capability_c8 import run_reasoning
from scripts.capability_c8_evidence import load_rows,reason_summary
from scripts.capability_c8_basalt_continuation import exclusive_bytes,public_rubric
from scripts.capability_c7_runtime import C7Sampler,preflight,classify,baseline_of
from scripts.capability_c5_runtime import sample_gpu
from nvidia_transcribe.resource_lifecycle import ModelLifecycle

def assets(c):
    out={}
    for k,v in c["files"].items():
        p=Path(v["path"]);st=stat_identity(p)
        require(p.is_file() and p.resolve(strict=True)==p and st[2]==v["bytes"]
                and file_sha(p)==v["sha256"] and stat_identity(p)==st,"qwen4_asset_drift:"+k)
        out[k]={**v,"stat_identity":st}
    return out

def unchanged(ident):
    require(all(Path(v["path"]).resolve(strict=True)==Path(v["path"])
                and stat_identity(v["path"])==v["stat_identity"] for v in ident.values()),"qwen4_asset_changed")

def config_bytes(raw,c,log):
    require(tomllib.loads(raw.decode())==c["config"],"qwen4_config_semantics")
    # Only redirect the exact existing request logging path; preserve all
    # actual ordinary vision, cache, PLE, MTP and generation configuration.
    old=c["config"]["logging"]["request_jsonl"]
    text=raw.decode()
    pattern=r'(?m)^([ \t]*request_jsonl[ \t]*=[ \t]*)"'+re.escape(old)+r'"([ \t]*)$'
    new,n=re.subn(pattern,lambda m:m[1]+json.dumps(str(log))+m[2],text)
    expected=deepcopy(c["config"]);expected["logging"]["request_jsonl"]=str(log)
    require(n==1 and tomllib.loads(new)==expected,"private_log_derivative")
    return new.encode()

def private_config(d,c,ident):
    raw=Path(ident["config"]["path"]).read_bytes()
    require(__import__("hashlib").sha256(raw).hexdigest()==ident["config"]["sha256"],"config_reread_identity")
    path=d/"evaluation.toml";log=d/"requests-private.jsonl"
    data=config_bytes(raw,c,log)
    if path.exists():require(private_file(path).read_bytes()==data,"private_config_drift")
    else:exclusive_bytes(path,data)
    require(not log.exists(),"request_log_exists")
    return path

def ctl(*args,check=True,timeout=45):
    r=subprocess.run(["systemctl","--user",*args],capture_output=True,text=True,timeout=timeout)
    if check:require(r.returncode==0,"systemctl_failed:"+args[0])
    return r

def unit_state(unit):
    props="LoadState,ActiveState,SubState,MainPID,InvocationID,ControlGroup,Description,Transient,KillMode,Result"
    r=ctl("show",unit,"--no-page","--property="+props,check=False,timeout=10)
    out=dict(l.split("=",1) for l in r.stdout.splitlines() if "=" in l)
    require(out.get("LoadState")=="not-found" or (r.returncode==0 and out.get("LoadState")=="loaded"),
            "transient_unit_inspection")
    return out

def cg_path(group):
    require(isinstance(group,str) and group.startswith("/") and ".." not in Path(group).parts,"cgroup_path")
    return Path("/sys/fs/cgroup")/group.lstrip("/")

def member(pid,group):
    if not group:return False
    try:
        paths=[l.split(":",2)[2] for l in Path(f"/proc/{pid}/cgroup").read_text().splitlines() if l.startswith("0::")]
        return len(paths)==1 and (paths[0]==group or paths[0].startswith(group+"/"))
    except (OSError,ValueError,IndexError):return False

def members(group):
    if not group:return []
    path=cg_path(group)
    if not path.exists():return []
    values=set()
    for f in [path/"cgroup.procs",*path.glob("*/**/cgroup.procs")]:
        try:values.update(int(x) for x in f.read_text().split())
        except FileNotFoundError:continue
    return sorted(values)

class OwnedUnit:
    def __init__(self,d,c,config):
        self.d=d;self.c=c
        self.unit="nemovox-issue59-qwen4-"+uuid.uuid4().hex+".service"
        self.description="Nemovox private #59 "+self.unit
        self.argv=[c["files"]["engine"]["path"],"--config",str(config)]
        self.invocation=None;self.group=None;self.lock=threading.RLock()
        self.submitted=False
    def owned(self,u):
        require(u.get("LoadState")=="loaded" and u.get("Transient")=="yes"
                and u.get("Description")==self.description and u.get("KillMode")=="control-group"
                and unit_argv(self.unit)==self.argv,"transient_unit_not_owned")
        require(self.invocation is None or u.get("InvocationID")==self.invocation
                or (u.get("ActiveState") in {"inactive","failed"} and not u.get("InvocationID","").strip("0")),
                "transient_invocation_changed")
    def attach(self):
        with self.lock:
            u=unit_state(self.unit);self.owned(u)
            pid=int(u["MainPID"]);group=u["ControlGroup"];inv=u["InvocationID"]
            require(u["ActiveState"] in {"active","activating"} and pid>0 and inv.strip("0")
                    and group.endswith("/"+self.unit) and member(pid,group)
                    and os.path.samefile(f"/proc/{pid}/exe",self.argv[0]),"qwen4_native_process_identity")
            argv=[os.fsdecode(x) for x in Path(f"/proc/{pid}/cmdline").read_bytes().rstrip(b"\0").split(b"\0")]
            require(argv==self.argv and self.group in {None,group} and self.invocation in {None,inv},
                    "qwen4_native_argv_or_cgroup")
            self.group=group;self.invocation=inv
            return u
    def launch_argv(self,log):
        return ["systemd-run","--user","--unit="+self.unit,"--description="+self.description,
              "--property=Type=exec","--property=KillMode=control-group","--property=Restart=no",
              "--property=TimeoutStopSec=30s","--property=UMask=0077",
              "--property=RuntimeMaxSec="+str(self.c["runtime_max_s"])+"s",
              "--property=MemoryAccounting=yes","--property=IOAccounting=yes",
              "--property=StandardOutput=append:"+str(log),"--property=StandardError=inherit",
              "--working-directory="+self.c["cwd"],"--",*self.argv]
    def start(self):
        require(unit_state(self.unit)["LoadState"]=="not-found","unit_name_collision")
        log=self.d/"server-private.log";exclusive_bytes(log,b"")
        argv=self.launch_argv(log)
        write_private(self.d/"unit-admission.json",{"unit":self.unit,"argv_sha256":digest(self.argv),
                      "launcher_argv_sha256":digest(argv),"containment":"transient_user_service"})
        self.submitted=True
        r=subprocess.run(argv,text=True,capture_output=True,timeout=45)
        exclusive_bytes(self.d/"systemd-run-private.log",(r.stdout+r.stderr).encode())
        require(r.returncode==0,"transient_launch_failed")
    def clean(self):
        u=unit_state(self.unit)
        if u["LoadState"]!="not-found":
            self.owned(u)
            require(u["ActiveState"] in {"inactive","failed"} and int(u["MainPID"])==0,"unit_still_active")
            if u.get("ControlGroup"):
                require(u["ControlGroup"].endswith("/"+self.unit)
                        and self.group in {None,u["ControlGroup"]},"cleanup_cgroup_drift")
                self.group=u["ControlGroup"]
        return not members(self.group) and not listeners(8001)
    def release(self):
        t=time.monotonic()
        u=unit_state(self.unit)
        if u["LoadState"]!="not-found":
            self.owned(u)
            if u.get("ControlGroup"):
                require(u["ControlGroup"].endswith("/"+self.unit) and self.group in {None,u["ControlGroup"]},"cleanup_cgroup_drift")
                self.group=u["ControlGroup"]
            ctl("stop",self.unit,timeout=60)
            u=unit_state(self.unit)
            if u["LoadState"]!="not-found" and u.get("ActiveState")=="failed":
                self.owned(u);require(not members(self.group),"failed_unit_members")
                ctl("reset-failed",self.unit)
        require(self.clean(),"owned_cgroup_release_unverified")
        write_private(self.d/"release.json",{"released":True,"port_free":True,"unit":self.unit,
                     "invocation":self.invocation,"cgroup_empty":True,"release_s":time.monotonic()-t})

def cgroup_stats(group):
    if not group:return None
    p=cg_path(group)
    def number(name):
        try:return int((p/name).read_text())
        except (OSError,ValueError):return None
    try:
        io=(p/"io.stat").read_text().splitlines()
        vals=[int(k.split("=")[1]) for l in io for k in l.split()[1:] if k.startswith("rbytes=")]
        read=sum(vals) if vals else None
    except (OSError,ValueError,IndexError):read=None
    try:n=len(members(group))
    except (OSError,ValueError):n=None
    return {"memory_current_bytes":number("memory.current"),"memory_peak_bytes":number("memory.peak"),
            "io_read_bytes":read,"members":n}

class QwenSampler(C7Sampler):
    def __init__(self,path,baseline,unit):
        self.unit=unit
        super().__init__(path,expected=baseline,sample_fn=self.sample_unit)
    def sample_unit(self,_):
        row=sample_gpu(None)
        if self.unit.submitted:
            try:self.unit.attach()
            except (OSError,ValueError,subprocess.SubprocessError,KeyError):pass
            for app in row["compute_apps"]:app["owned"]=member(app["pid"],self.unit.group)
        row["cgroup"]=cgroup_stats(self.unit.group)
        return row
    def _cleanup_evidence(self):
        try:return not self.unit.submitted or self.unit.clean()
        except (OSError,ValueError,subprocess.SubprocessError,KeyError):return False
    def _finish(self,reason):
        super()._finish(reason)
        values=[r["cgroup"] for r in self.rows if r.get("cgroup") is not None]
        def peak(key):
            return max((v[key] for v in values if v[key] is not None),default=None)
        write_private(self.path.parent/"host-telemetry.json",{"cgroup_samples":len(values),
            "total_samples":len(self.rows),
            "metric_sample_counts":{k:sum(v[k] is not None for v in values) for k in
                ("memory_current_bytes","memory_peak_bytes","io_read_bytes","members")},
            "sampled_memory_current_peak_bytes":peak("memory_current_bytes"),
            "kernel_cgroup_memory_peak_observed_bytes":peak("memory_peak_bytes"),
            "sampled_cgroup_read_bytes_peak":peak("io_read_bytes"),"sampled_member_count_peak":peak("members"),
            "memory_is_cgroup_charge_not_rss":True,"io_is_cgroup_accounting_not_physical_ssd_latency":True})

def payload(req,c):
    m=messages(req);s=c["settings"]
    return {"model":"chat","system":m[0]["content"],"messages":m[1:],"max_tokens":s["max_tokens"],
            "temperature":s["temperature"],"thinking":{"type":"enabled","budget_tokens":s["thinking_budget"]},
            "output_config":{"effort":s["effort"],"format":{"type":"json_schema","schema":CHOICE_SCHEMA}}}

def post(body):
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    req=urllib.request.Request("http://127.0.0.1:8001/v1/messages",data=canonical(body),
        headers={"Content-Type":"application/json","Accept":"application/json"})
    with opener.open(req,timeout=180) as r:
        require(r.status==200,"qwen4_http_status")
        raw=r.read(8*2**20+1);require(len(raw)<=8*2**20,"qwen4_response_bound")
    return json.loads(raw,object_pairs_hook=_pairs)

def receipt(req,body,native,elapsed,startup,inv,c):
    result={};u={};text=[]
    if isinstance(native,dict):
        usage=native.get("usage") or {}
        if isinstance(usage,dict):u=usage
        blocks=native.get("content")
        if (native.get("type")=="message" and native.get("model")=="chat"
                and native.get("stop_reason") in {"end_turn","stop_sequence"}
                and isinstance(blocks,list) and blocks):
            valid=True
            for b in blocks:
                if isinstance(b,dict) and b.get("type")=="text" and isinstance(b.get("text"),str):text.append(b["text"])
                elif not (isinstance(b,dict) and b.get("type")=="thinking" and isinstance(b.get("thinking"),str)):valid=False
            if valid:result=choice_result(req,"".join(text))
    details=u.get("output_tokens_details") or {}
    if not isinstance(details,dict):details={}
    out=count(u.get("output_tokens"));thinking=count(details.get("thinking_tokens"))
    if out is not None and thinking is not None and thinking>out:result={}
    return {"result":result,"response":native,"response_boundary":"native_parsed",
            "metrics":metrics(input_tokens=count(u.get("input_tokens")),output_tokens=out,
                    thinking_tokens=thinking,cache_tokens=count(u.get("cache_read_input_tokens")),wall_s=elapsed),
            "observed":{"startup_s":startup,"native_payload_sha256":digest(body),"schema_sha256":digest(CHOICE_SCHEMA),
                        "settings_submitted":c["settings"],"invocation":inv,
                        "stop_reason":native.get("stop_reason") if isinstance(native,dict) else None}}

@contextmanager
def session(c,d,baseline,ident,config):
    unit=OwnedUnit(d,c,config);sampler=QwenSampler(d/"gpu-samples.json",baseline,unit)
    with ModelLifecycle().worker(resource_name="issue59-qwen4",min_free_vram_mb=c["min_free_mib"]):
        require_free(8001);gpu(c["min_free_mib"]);unchanged(ident)
        with sampler:
            t=time.monotonic()
            try:
                try:
                    unit.start()
                finally:
                    sampler.started=unit.submitted
                deadline=t+900
                while time.monotonic()<deadline:
                    u=unit_state(unit.unit)
                    require(u.get("ActiveState") in {"active","activating"},"qwen4_exited_before_ready")
                    if listeners(8001):
                        u=unit.attach()
                        verify_listeners(listeners(8001),8001,lambda pid:member(pid,unit.group))
                        try:
                            models=local_http(8001,"/v1/models",timeout=3)
                            # Existing accepted NInfer readiness contract is
                            # exact /models identity. Health, if implemented,
                            # must be positive; a documented 404 is not readiness.
                            try:
                                health=local_http(8001,"/health",timeout=3)
                                healthy=health_ready(health)
                            except urllib.error.HTTPError as exc:
                                if exc.code!=404:raise
                                health=None;healthy=True
                            if (healthy and isinstance(models,dict)
                                    and any(isinstance(x,dict) and x.get("id")=="chat" for x in models.get("data",[]))):break
                        except (OSError,ValueError,urllib.error.URLError):pass
                    time.sleep(1)
                else:raise ValueError("qwen4_readiness_timeout")
                startup=time.monotonic()-t
                write_private(d/"ready.json",{"startup_s":startup,"unit":unit.unit,"invocation":unit.invocation,
                    "cgroup":unit.group,"model":"chat","models_sha256":digest(models),"health_sha256":digest(health) if health is not None else None,
                    "health_supported":health is not None,"owned_listener":True})
                def complete(req):
                    unit.attach()
                    verify_listeners(listeners(8001),8001,lambda pid:member(pid,unit.group))
                    row=classify(sampler.sample_unit(None),sampler.baseline,identity_fn=sampler.identity_fn,uid=sampler.uid)
                    require(not any(a["classification"]=="unknown" for a in row["compute_apps"])
                            and baseline_of(row)==sampler.baseline,"live_gpu_ownership_drift")
                    body=payload(req,c);start=time.monotonic()
                    native=post(body)
                    return receipt(req,body,native,time.monotonic()-start,startup,unit.invocation,c)
                yield complete
            finally:
                if unit.submitted:unit.release()
                unchanged(ident)
                require(file_sha(config)==read_private(d/"deployment.json")["evaluation_config_sha256"],"private_config_changed")

def prior_zero_requests(d,plan):
    require(read_private(d/"attempt.json")=={"arm":"qwen4","plan_sha256":digest(plan)}
            and not list(d.glob("*.attempt")) and not load_rows(d,plan["requests"],individual_attempts=True),"startup_retry_boundary")
    stage=read_private(d/"stage.json");gpu_summary=read_private(d/"gpu-samples.json")["summary"]
    require(stage["failure_kind"] is not None and not stage["stage_completed"] and not stage["counts"]
            and gpu_summary["resource_restored"] is True and gpu_summary["owned_cleanup_proved"] is True,
            "startup_retry_restoration")
    if gpu_summary["owned_workload_started"]:
        r=read_private(d/"release.json")
        require(r["released"] is True and r["port_free"] is True and r["cgroup_empty"] is True,"startup_retry_release")

def arm_root(root,plan):
    initial=root/"qwen4-initial"/"qwen4";retry=root/"qwen4-recovery"/"qwen4"
    if (retry/"attempt.json").exists():
        prior_zero_requests(initial,plan)
        require(read_private(retry/"recovery.json")["plan_sha256"]==digest(plan),"recovery_plan_binding")
        return retry
    return initial

def run_qwen4(root,plan,c,recover=False,reason=None):
    require(Counter(x["kind"] for x in plan["requests"])==c["work"] and shutil.disk_usage(root).free>=22*2**30,"qwen4_work_or_storage")
    parent=root/("qwen4-recovery" if recover else "qwen4-initial")
    if recover:
        require(isinstance(reason,str) and 0<len(reason.strip())<=500,"startup_retry_reason")
        prior_zero_requests(root/"qwen4-initial"/"qwen4",plan)
    else:require(reason is None and not (root/"qwen4-recovery").exists(),"initial_only")
    if not parent.exists():
        parent.mkdir(mode=0o700);(parent/"qwen4").mkdir(mode=0o700)
    d=private_root(parent/"qwen4")
    require(not (d/"attempt.json").exists(),"no_replay")
    require_free(8001);gpu(c["min_free_mib"])
    _,baseline=preflight(d)
    ident=assets(c);config=private_config(d,c,ident)
    unchanged(ident)
    if recover:
        record={"plan_sha256":digest(plan),"reason":reason}
        if (d/"recovery.json").exists():require(read_private(d/"recovery.json")==record,"recovery_reason_drift")
        else:write_private(d/"recovery.json",record)
    deployment={"files":ident,"evaluation_config_sha256":file_sha(config),"source_head_observed_in_c9ai":c["source_head"],
                "binary_source_binding":c["binary_source_binding"],"request_logging":"private_attempt_directory",
                "ordinary_config_unchanged":True}
    if (d/"deployment.json").exists():require(read_private(d/"deployment.json")==deployment,"deployment_drift")
    else:write_private(d/"deployment.json",deployment)
    return run_reasoning("qwen4",parent,plan,session(c,d,baseline,ident,config))

def summarize_qwen4(root,prior,plan):
    d=arm_root(root,plan)
    result=reason_summary(plan,prior,challenger="qwen4",challenger_root=d)
    rows=load_rows(d,plan["requests"],individual_attempts=True)
    attempts=[]
    for name in ("qwen4-initial","qwen4-recovery"):
        p=root/name/"qwen4"
        if not p.exists():continue
        a={"name":name,"attempt_recorded":(p/"attempt.json").exists()}
        for k in ("deployment","stage","release","recovery","host-telemetry"):
            if (p/(k+".json")).exists():a[k]=read_private(p/(k+".json"))
        attempts.append(a)
    return rows,{"comparison":result,"authored_rubric":public_rubric(result),"attempts":attempts,
                 "qualification":False,"source":"matched development diagnostic only"}

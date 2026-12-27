"""Strictly owned transient systemd user-model unit and local GPU admission.

No existing service is started, stopped, displaced or adopted. All operations
occur within the caller's cooperative Nemovox lease.
"""
from __future__ import annotations
import os
import json
import stat
import tempfile
from pathlib import Path
import re
import shlex
import subprocess
import time
import uuid

from nvidia_transcribe.selected_models import require,QWEN4_PORT

def ctl(*args,check=True,timeout=45):
    r=subprocess.run(["systemctl","--user",*args],capture_output=True,text=True,timeout=timeout)
    if check: require(r.returncode==0,"owned_unit_systemctl:"+args[0])
    return r

def capture(args,timeout=10):
    return subprocess.check_output(args,text=True,stderr=subprocess.PIPE,timeout=timeout).strip()

def unit_state(unit):
    props="LoadState,ActiveState,SubState,MainPID,InvocationID,ControlGroup,Description,Transient,KillMode,ExecMainCode,ExecMainStatus,Result"
    r=ctl("show",unit,"--no-page","--property="+props,check=False,timeout=10)
    out=dict(l.split("=",1) for l in r.stdout.splitlines() if "=" in l)
    require(out.get("LoadState")=="not-found" or (r.returncode==0 and out.get("LoadState")=="loaded"),
            "owned_unit_inspection")
    return out

def unit_argv(unit):
    raw=capture(["systemctl","--user","show",unit,"--property=ExecStart","--value"])
    require(raw.count("argv[]=")==1 and " ; ignore_errors=" in raw,"owned_unit_argv_shape")
    return shlex.split(raw.split("argv[]=",1)[1].split(" ; ignore_errors=",1)[0])

def cg_path(group):
    require(isinstance(group,str) and group.startswith("/") and ".." not in Path(group).parts,"owned_cgroup_path")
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

def listeners(port):
    raw=capture(["ss","-H","-ltnp",f"sport = :{port}"])
    return raw.splitlines() if raw else []

def verify_listeners(rows,port,owned):
    require(rows,"selected_listener_missing")
    for row in rows:
        cols=row.split()
        require(len(cols)>=5 and cols[3]==f"127.0.0.1:{port}","selected_listener_not_loopback")
        pids=[int(x) for x in re.findall(r"\bpid=(\d+)",row)]
        require(pids and all(owned(pid) for pid in pids),"selected_listener_not_owned")

def gpu_free():
    raw=capture(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"])
    vals=raw.splitlines()
    require(len(vals)==1 and vals[0].strip().isdigit(),"selected_gpu_telemetry")
    return int(vals[0])

def restored(before):
    # Allow delayed CUDA context teardown; never acquire the next stage
    # without positive readback under the same lease.
    deadline=time.monotonic()+30
    while True:
        after=gpu_free()
        if after>=before-512:return after
        require(time.monotonic()<deadline,"selected_gpu_restoration_unverified")
        time.sleep(.5)

class OwnedUnit:
    def __init__(self,root,kind,argv,cwd,*,runtime_max_s=18000,journal=None,baseline=None,port=None):
        self.root=Path(root);self.argv=list(argv);self.cwd=str(cwd)
        require(kind in {"hy","plamo","qwen4","basalt"},"selected_unit_kind")
        # The owned reasoning runtimes share one loopback port and never coexist.
        serves=kind in {"qwen4","basalt"}
        require((serves and type(port) is int and port==QWEN4_PORT)
                or (not serves and port is None),"selected_unit_port")
        self.port=port
        self.unit=f"nemovox-{kind}-{uuid.uuid4().hex}.service"
        self.description="Nemovox owned "+self.unit
        self.group=None;self.invocation=None;self.submitted=False
        self.runtime_max_s=runtime_max_s
        self.journal=Path(journal) if journal else None
        self.baseline=baseline
        self.owner_pid=os.getpid();self.owner_start=process_start(self.owner_pid)
        self.boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip()

    def owned(self,u):
        require(u.get("LoadState")=="loaded" and u.get("Transient")=="yes"
                and u.get("Description")==self.description and u.get("KillMode")=="control-group"
                and unit_argv(self.unit)==self.argv,"selected_unit_not_owned")
        inv=u.get("InvocationID","")
        require(self.invocation is None or inv==self.invocation
                or (u.get("ActiveState") in {"inactive","failed"} and not inv.strip("0")),
                "selected_unit_invocation_changed")
        if inv.strip("0"):self.invocation=inv
        group=u.get("ControlGroup")
        if group:
            require(group.endswith("/"+self.unit) and self.group in {None,group},"selected_unit_cgroup_changed")
            self.group=group

    def state(self):
        u=unit_state(self.unit)
        require(u.get("LoadState")!="not-found","selected_unit_disappeared")
        self.owned(u)
        return u

    def start(self):
        require(unit_state(self.unit)["LoadState"]=="not-found","selected_unit_collision")
        log=self.root/"worker-private.log"
        fd=os.open(log,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600);os.close(fd)
        argv=["systemd-run","--user","--unit="+self.unit,"--description="+self.description,
            "--property=Type=exec","--property=RemainAfterExit=yes","--property=KillMode=control-group",
            "--property=Restart=no","--property=TimeoutStopSec=30s","--property=UMask=0077",
            "--property=RuntimeMaxSec="+str(self.runtime_max_s)+"s","--property=MemoryAccounting=yes",
            "--property=IOAccounting=yes","--property=StandardOutput=append:"+str(log),
            "--property=StandardError=inherit","--working-directory="+self.cwd,"--",*self.argv]
        self.record(initial=True)
        self.submitted=True
        result=subprocess.run(argv,text=True,capture_output=True,timeout=45)
        require(result.returncode==0,"selected_unit_launch_failed")
        self.state()
        require(self.group and self.invocation,"selected_unit_admission_identity")
        self.record()

    def wait_worker(self,timeout=18000,guard=lambda:None):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            guard()
            u=self.state()
            if u.get("ActiveState") in {"failed","inactive"}:
                raise RuntimeError("selected_worker_failed")
            if u.get("SubState")=="exited":
                require(u.get("ExecMainCode") in {"1","exited"} and u.get("ExecMainStatus")=="0"
                        and u.get("Result")=="success","selected_worker_exit_status")
                return
            time.sleep(.4)
        raise RuntimeError("selected_worker_timeout")

    def assert_listener(self,port,exe):
        u=self.state();pid=int(u["MainPID"])
        require(u["ActiveState"]=="active" and pid>0 and self.group and member(pid,self.group)
                and os.path.samefile(f"/proc/{pid}/exe",exe),"selected_server_process")
        argv=[os.fsdecode(x) for x in Path(f"/proc/{pid}/cmdline").read_bytes().rstrip(b"\0").split(b"\0")]
        require(argv==self.argv,"selected_server_argv")
        verify_listeners(listeners(port),port,lambda p:member(p,self.group))
        return u

    def release(self,port=None):
        if not self.submitted:return
        u=unit_state(self.unit)
        if u["LoadState"]!="not-found":
            self.owned(u)
            require(self.group and self.invocation,"selected_unit_release_identity")
            if port is not None:
                from nvidia_transcribe.resource_lifecycle import _external_clients
                # The last completed HTTP request can leave a transient
                # server-side ESTABLISHED socket after the client closes.
                # Wait only for natural drain under the existing lease; an
                # unknown inspection is busy, never evidence of permission.
                deadline=time.monotonic()+3.0
                while _external_clients(port):
                    remaining=deadline-time.monotonic()
                    require(remaining>0,"selected_external_clients")
                    time.sleep(min(.1,remaining))
                    # Ownership may have changed while waiting. Reauthenticate
                    # before another socket observation or any stop mutation.
                    self.state()
                    require(time.monotonic()<deadline,"selected_external_clients")
            ctl("stop",self.unit,timeout=60)
            u=unit_state(self.unit)
            if u["LoadState"]!="not-found":
                self.owned(u)
                require(u["ActiveState"] in {"inactive","failed"} and int(u["MainPID"])==0,"selected_unit_still_active")
                if u["ActiveState"]=="failed":ctl("reset-failed",self.unit)
        require(self.group and self.invocation,"selected_unit_release_identity")
        require(not members(self.group),"selected_unit_members_remaining")
        if port is not None:require(not listeners(port),"selected_port_not_released")

    def record(self,initial=False):
        if self.journal is None:return
        doc={"schema":"nemovox-selected-unit/v2" if self.port is not None else "nemovox-selected-unit/v1","unit":self.unit,"description":self.description,
             "argv":self.argv,"cwd":self.cwd,"group":self.group,"invocation":self.invocation,
             "owner_pid":self.owner_pid,"owner_start":self.owner_start,"boot_id":self.boot_id,
             "baseline":self.baseline}
        if self.port is not None:doc["port"]=self.port
        if initial:
            fd=os.open(self.journal,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
            with os.fdopen(fd,"w") as f:
                json.dump(doc,f);f.flush();os.fsync(f.fileno())
        else:
            fd,name=tempfile.mkstemp(dir=self.journal.parent,prefix=".selected-")
            try:
                with os.fdopen(fd,"w") as f:
                    json.dump(doc,f);f.flush();os.fsync(f.fileno())
                os.replace(name,self.journal)
            finally:
                if os.path.exists(name):os.unlink(name)

    def finalize(self):
        if self.submitted and self.journal is not None:
            self.journal.unlink()

def process_start(pid):
    try:return Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[19]
    except (FileNotFoundError,ProcessLookupError):return None

def recover_selected(journal):
    """Caller holds the same cooperative lease; never adopt arbitrary units."""
    path=Path(journal)
    try:st=path.lstat()
    except FileNotFoundError:return False
    require(stat.S_ISREG(st.st_mode) and st.st_uid==os.getuid() and not st.st_mode&0o077
            and st.st_nlink==1,"selected_journal_permissions")
    doc=json.loads(path.read_text())
    require(doc["schema"] in ("nemovox-selected-unit/v1","nemovox-selected-unit/v2") and
            re.fullmatch(r"nemovox-(hy|plamo|qwen4|basalt)-[0-9a-f]{32}\.service",doc["unit"])
            and doc["description"]=="Nemovox owned "+doc["unit"],"selected_journal_identity")
    same_boot=doc["boot_id"]==Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    require(not same_boot or process_start(doc["owner_pid"])!=doc["owner_start"],"selected_owner_still_alive")
    # No inference or filesystem deletion. Recover only the uniquely recorded
    # unit with exact argv/marker/invocation/cgroup proof. An interrupted
    # launch with no provable invocation remains a visible resource blocker.
    u=object.__new__(OwnedUnit)
    u.unit=doc["unit"];u.description=doc["description"];u.argv=doc["argv"];u.cwd=doc["cwd"]
    u.group=doc["group"];u.invocation=doc["invocation"];u.submitted=True;u.journal=path
    if doc["schema"]=="nemovox-selected-unit/v2":
        require(u.unit.startswith(("nemovox-qwen4-","nemovox-basalt-")) and type(doc.get("port")) is int
                and doc["port"]==QWEN4_PORT,"selected_journal_port")
        port=doc["port"]
    else:
        require("port" not in doc,"selected_journal_port")
        # Historical journals must release their original endpoint, not the
        # current selected binding. Never start a historical transport.
        port=8001 if u.unit.startswith("nemovox-qwen4-") else (18081 if u.unit.startswith("nemovox-basalt-") else None)
    u.port=port
    from nvidia_transcribe.selected_gpu import sample, released_sample
    # Capture only positively associated GPU contexts before releasing the
    # exact owned unit. Even if telemetry fails, perform the existing safe
    # release; retain the journal unless release evidence succeeds.
    try:
        before = sample(u.group)
    finally:
        u.release(port=port)
    released_sample(u.group, before["owned_pids"])
    u.finalize()
    return True

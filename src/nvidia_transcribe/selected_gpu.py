"""Selected single-GPU admission, preserving the verified desktop instance."""
from __future__ import annotations
import csv
import errno
import os
from pathlib import Path
import stat
import subprocess
import threading
import time
from nvidia_transcribe.owned_model_unit import capture,member
from nvidia_transcribe.selected_models import require

DESKTOP_EXE="/usr/bin/kwin_wayland"
DESKTOP_MAX_MIB=1024
CAP_SYS_NICE=1<<23

def corroborated(e):
    """Corroboration only, explicitly not proof of the executing inode."""
    return (e["readlink_errno"] in {errno.EACCES,errno.EPERM}
            and e["proc_exe_uid"]==0 and e["uids"]==[e["caller_uid"]]*4
            and e["name"]=="kwin_wayland" and e["argv0"]==DESKTOP_EXE
            and e["cap_prm"]==CAP_SYS_NICE and e["cap_eff"]==CAP_SYS_NICE
            and e["file_uid"]==0 and stat.S_ISREG(e["file_mode"])
            and not e["file_mode"] & 0o022
            and e["file_caps"] in {DESKTOP_EXE+" cap_sys_nice=ep",DESKTOP_EXE+" = cap_sys_nice+ep"})

def process_identity(pid):
    root=Path("/proc")/str(pid)
    def start():
        return int((root/"stat").read_text().rsplit(")",1)[1].split()[19])
    first=start()
    fields=dict(line.split(":",1) for line in (root/"status").read_text().splitlines() if ":" in line)
    uids=[int(x) for x in fields["Uid"].split()]
    ident={"pid":pid,"start_ticks":first,"uid":uids[0],"mode":"direct_executable",
           "exe":None,"exe_verified":False}
    try:
        ident["exe"]=os.readlink(root/"exe")
        ident["exe_verified"]=True
    except PermissionError as exc:
        path=Path(DESKTOP_EXE)
        st=path.lstat()
        # Only the one already demonstrated host case. No sudo, ptrace, file
        # cap changes, fallback for arbitrary names, or inference from argv alone.
        caps=subprocess.check_output(["getcap",DESKTOP_EXE],text=True,timeout=3).strip()
        e={"readlink_errno":exc.errno,"proc_exe_uid":(root/"exe").lstat().st_uid,
           "uids":uids,"caller_uid":os.getuid(),"name":fields["Name"].strip(),
           "argv0":os.fsdecode((root/"cmdline").read_bytes().split(b"\0",1)[0]),
           "cap_prm":int(fields["CapPrm"],16),"cap_eff":int(fields["CapEff"],16),
           "file_uid":st.st_uid,"file_mode":st.st_mode,"file_caps":caps}
        require(corroborated(e),"desktop_corroboration_failed")
        ident.update(mode="operator_authorized_corroboration",evidence=e,
                     candidate_file_identity=[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns])
    require(first==start(),"process_identity_race")
    return ident


def sample(group=None,baseline=None):
    query=lambda arg:capture(["nvidia-smi",arg,"--format=csv,noheader,nounits"])
    device=list(csv.reader(query("--query-gpu=memory.used,memory.free,memory.total").splitlines()))
    require(len(device)==1 and len(device[0])==3,"selected_single_gpu_sample")
    used,free,total=[int(v.strip()) for v in device[0]]
    protected={};owned=0;unknown=False
    for row in csv.reader(query("--query-compute-apps=pid,process_name,used_gpu_memory").splitlines()):
        require(len(row)==3,"selected_compute_sample")
        pid=int(row[0].strip());name=Path(row[1].strip()).name;val=row[2].strip()
        if group and member(pid,group):
            require(val.isdigit(),"selected_owned_gpu_memory_unknown")
            owned+=int(val)
            continue
        try:ident=process_identity(pid)
        except (OSError,ValueError,KeyError,IndexError,subprocess.SubprocessError):
            ident=None
        if (ident and ident["pid"]==pid and ident["uid"]==os.getuid()
                and name=="kwin_wayland" and val.isdigit() and 0<=int(val)<=DESKTOP_MAX_MIB
                and ((ident["mode"]=="direct_executable" and ident["exe_verified"] and ident["exe"]==DESKTOP_EXE)
                     or (ident["mode"]=="operator_authorized_corroboration" and corroborated(ident["evidence"])))
                and (baseline is None or baseline.get(pid)==ident)):
            protected[pid]=ident
        else:unknown=True
    require(not unknown,"selected_unknown_compute")
    if baseline is not None:require(protected==baseline,"selected_desktop_identity_changed")
    return {"used_mib":used,"free_mib":free,"total_mib":total,"owned_mib":owned,"protected":protected}

class SampledGPU:
    """Samples device and owned allocation, not an allocator peak guarantee."""
    def __init__(self,min_free):
        self.before=sample();require(self.before["free_mib"]>=min_free,"selected_gpu_capacity")
        self.rows=[self.before];self.error=None;self.stop=threading.Event()
        self.thread=None
    def start(self,unit):
        def run():
            while not self.stop.is_set():
                try:self.rows.append(sample(unit.group,self.before["protected"]))
                except Exception as exc:
                    self.error=type(exc).__name__;return
                self.stop.wait(1.0)
        self.thread=threading.Thread(target=run,daemon=True);self.thread.start()
    def check(self):
        require(self.error is None,"selected_gpu_sample_or_competitor_failure")
    def finish_sampling(self):
        self.stop.set()
        if self.thread:self.thread.join(timeout=30)
        require(self.thread is None or not self.thread.is_alive(),"selected_gpu_sampler_not_stopped")
    def finish(self):
        self.finish_sampling()
        deadline=time.monotonic()+30
        while True:
            after=sample(None,self.before["protected"])
            if after["free_mib"]>=self.before["free_mib"]-512:break
            require(time.monotonic()<deadline,"selected_gpu_restoration_unverified")
            time.sleep(.5)
        self.check()
        return {"gpu_restored":True,"before_free_mib":self.before["free_mib"],"after_free_mib":after["free_mib"],
                "sampled_owned_peak_mib":max(x["owned_mib"] for x in self.rows),
                "sampled_device_peak_mib":max(x["used_mib"] for x in self.rows),
                "sample_count":len(self.rows),"sample_errors":0}

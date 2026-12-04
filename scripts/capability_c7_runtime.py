"""C7 operator-authorized, capability-aware protected desktop instance."""
from __future__ import annotations
import errno
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile

from scripts.capability_eval import require, read_private, write_private
from scripts.capability_adapters import gpu
from scripts.capability_c6_runtime import DesktopSampler, baseline_of, DESKTOP_EXE, DESKTOP_MAX_MIB
from scripts.capability_c5_runtime import ROOT
from nvidia_transcribe.resource_lifecycle import ModelLifecycle

CONTRACT=ROOT/"docs/capability-evaluation/ISSUE_59_C7_CONTRACT.json"
CAP_SYS_NICE=1<<23

def c7_contract():
    return json.loads(CONTRACT.read_text(encoding="utf-8"))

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

def classify(row,baseline=None,*,identity_fn=process_identity,uid=None):
    uid=os.getuid() if uid is None else uid
    apps=[]
    for source in row["compute_apps"]:
        a=dict(source)
        try:
            ident=identity_fn(a["pid"])
        except (OSError,ValueError,KeyError,IndexError,StopIteration,subprocess.SubprocessError):
            ident=None
        a["identity"]=ident
        if a["owned"]:
            a["classification"]="owned"
        else:
            approved=(ident is not None and ident["pid"]==a["pid"] and ident["uid"]==uid
                and a["name"]=="kwin_wayland" and type(a["used_mib"]) is int
                and 0<=a["used_mib"]<=DESKTOP_MAX_MIB
                and ((ident["mode"]=="direct_executable" and ident["exe_verified"] is True and ident["exe"]==DESKTOP_EXE)
                     or (ident["mode"]=="operator_authorized_corroboration" and ident["exe_verified"] is False
                         and ident["exe"] is None and corroborated(ident["evidence"])))
                and (baseline is None or baseline.get(a["pid"])==ident))
            a["classification"]="protected" if approved else "unknown"
        apps.append(a)
    return {**row,"compute_apps":apps}

class C7Sampler(DesktopSampler):
    def __init__(self,path,*,expected=None,identity_fn=process_identity,**kwargs):
        super().__init__(path,identity_fn=identity_fn,**kwargs)
        self.expected=expected

    def _sample(self,initial=False):
        row=classify(self.sample_fn(self.owner),self.expected if initial else self.baseline,
                     identity_fn=self.identity_fn,uid=self.uid)
        self.rows.append(row)
        if initial and self.expected is not None:
            require(baseline_of(row)==self.expected,"protected_instance_changed_since_preflight")
        return row

def preflight(root):
    # Per-attempt receipt, before any journal/attempt marker. Repeat live
    # admission under the actual worker lease with the same baseline identity.
    attempt=Path(tempfile.mkdtemp(prefix="admission-",dir=root))
    s=C7Sampler(attempt/"gpu-samples.json")
    try:
        with ModelLifecycle().worker(resource_name="issue59-c7-admission",min_free_vram_mb=24000):
            gpu(24000)
            with s:
                pass
        require(s.summary["admitted"] and s.summary["resource_restored"],"preflight_not_admitted")
    except Exception as exc:
        write_private(attempt/"preflight.json",{"admitted":False,"failure_kind":type(exc).__name__,
                      "sampler_record_present":(attempt/"gpu-samples.json").exists(),
                      "owned_workload_started":False})
        raise
    write_private(attempt/"preflight.json",{"admitted":True,"owned_workload_started":False,
                  "sampler_record_present":True})
    return attempt,s.baseline

def sampler_factory(expected):
    return lambda path:C7Sampler(path,expected=expected)

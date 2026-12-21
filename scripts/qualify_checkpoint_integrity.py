"""Bounded, read-only checkpoint integrity observations. Not hardware clearance.

Do not acquire a model, alter cache state, start a scrub or repair a device.
All checkpoint contents stay local. Output only scalar digests and stat identities.
"""
import argparse
import hashlib
import os
from pathlib import Path
import stat
import subprocess
import time

from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.qwen4_runtime import locations,Qwen4Snapshot
from scripts.qualify_practical_review import runtime_projection
from scripts.reference_qc import require,write_new,sha_file
from scripts.qualify_pressure_delivery import private_dir

EXPECTED="7bc003cc38e087cd948caba1e297236577c14c076fbd853503aee3589530c072"
BYTES=34205684228
CHUNK=64*1024*1024


def identity(s):
    return {"device":s.st_dev,"inode":s.st_ino,"bytes":s.st_size,
            "mtime_ns":s.st_mtime_ns,"ctime_ns":s.st_ctime_ns,"mode":s.st_mode}


def observe(path,block=4*1024*1024):
    require(CHUNK%block==0,"chunk alignment")
    whole=hashlib.sha256();piece=hashlib.sha256();chunks=[];total=0;within=0
    start=time.monotonic()
    with Path(path).open("rb",buffering=0) as fd:
        before=identity(os.fstat(fd.fileno()))
        require(stat.S_ISREG(before["mode"]),"regular checkpoint")
        while True:
            # Raw file reads may be short; read a bounded chunk and account
            # for the exact number of bytes, not assumed block length.
            buf=fd.read(min(block,CHUNK-within))
            if not buf:break
            whole.update(buf);piece.update(buf);within+=len(buf);total+=len(buf)
            if within==CHUNK:
                chunks.append(piece.hexdigest());piece=hashlib.sha256();within=0
        if within:chunks.append(piece.hexdigest())
        after=identity(os.fstat(fd.fileno()))
    resolved=identity(Path(path).stat())
    return {"stat_before":before,"stat_after":after,"stat_path_after":resolved,
            "bytes_read":total,"sha256":whole.hexdigest(),"chunks_sha256":chunks,
            "elapsed_s":time.monotonic()-start,
            "stable_stat":before==after==resolved and total==before["bytes"]}


def run(registry,out):
    root=private_dir(out);resource=load_model_resources(registry).resolve("translation_review",require_local_paths=True)
    registry_sha=sha_file(registry)
    path=Path(locations(resource)["checkpoint"]).resolve(strict=True)
    observations=[]
    for i,block in enumerate((4,16,4),1):
        receipt=observe(path,block*1024*1024);observations.append(receipt)
        write_new(root/("pass-%d.json"%i),receipt)
    before=identity(path.stat())
    # Independently implemented full-file hash; same host I/O path, not
    # independent hardware evidence.
    result=subprocess.run(["sha256sum","--",str(path)],capture_output=True,text=True,timeout=900,check=True)
    sha=result.stdout.split()[0]
    after=identity(path.stat())
    good=all(x["stable_stat"] and x["bytes_read"]==BYTES and x["sha256"]==EXPECTED for x in observations)
    good=good and all(x["stat_before"]==before and x["chunks_sha256"]==observations[0]["chunks_sha256"]
                      for x in observations) and before==after and sha==EXPECTED
    differing=[i for i in range(max(len(x["chunks_sha256"]) for x in observations))
        if len({x["chunks_sha256"][i] if i<len(x["chunks_sha256"]) else None for x in observations})!=1]
    # Retain every observation, including negative, without repeating to get
    # a good result. Runtime snapshot only after stable read test.
    snapshot=None
    if good:
        snap=Qwen4Snapshot.observe(resource);snap.check(content=True)
        snapshot=runtime_projection(snap)
        # The explicit diagnostic above measured content; the ordinary
        # snapshot only binds the same observed installation.
        good=good and snap.checkpoint.path==str(path) and snap.checkpoint.stat==tuple(
            before[k] for k in ("device","inode","bytes","mtime_ns","ctime_ns"))
        good=good and identity(path.stat())==before
    good=good and sha_file(registry)==registry_sha
    report={"schema":"nemovox-csu-integrity/v2","registry_sha256":registry_sha,
            "checkpoint_path_sha256":hashlib.sha256(os.fsencode(path)).hexdigest(),
            "known_checkpoint_sha256":EXPECTED,"known_bytes":BYTES,
            "pass_files":{f"pass-{i}.json":sha_file(root/f"pass-{i}.json") for i in range(1,4)},
            "independent_sha256sum":sha,"independent_stat_before":before,"independent_stat_after":after,
            "differing_chunk_indices":differing,"runtime":snapshot,"stable_read_observations":bool(good),
            "hardware_root_cause":"UNVERIFIED","native_execution_authorized":False}
    write_new(root/"integrity.json",report)
    return good


def diagnostics(registry,output):
    """Read-only host signals; absence of messages never means hardware healthy."""
    import json
    import re
    resource=load_model_resources(registry).resolve("translation_review",require_local_paths=True)
    path=Path(locations(resource)["checkpoint"]).resolve(strict=True)
    report={"schema":"nemovox-csu-host-diagnostics/v1","registry_sha256":sha_file(registry),
            "scope":"read_only_no_scrub_no_repair_no_stress","observations":{}}
    def command(argv,timeout=45):
        try:
            r=subprocess.run(argv,capture_output=True,text=True,errors="replace",timeout=timeout)
            receipt={"exit":r.returncode,"stdout_sha256":hashlib.sha256(r.stdout.encode()).hexdigest(),
                     "stderr_sha256":hashlib.sha256(r.stderr.encode()).hexdigest()}
            return receipt,r.stdout
        except (OSError,subprocess.TimeoutExpired) as exc:
            return {"status":"unavailable","error_type":type(exc).__name__},""
    m,raw=command(["findmnt","--json","--target",str(path),"-o","SOURCE,TARGET,FSTYPE"])
    devices=[];mount=None
    if m.get("exit")==0:
        fs=json.loads(raw)["filesystems"][0];mount=fs["target"];source=fs["source"].split("[")[0]
        m["fstype"]=fs["fstype"];m["mount_sha256"]=hashlib.sha256(mount.encode()).hexdigest()
        if fs["fstype"]=="btrfs":
            d,body=command(["btrfs","device","stats",mount])
            d["counters"]=[{"counter":x,"count":int(y)} for x,y in re.findall(
                r"\]\.(write_io_errs|read_io_errs|flush_io_errs|corruption_errs|generation_errs)\s+(\d+)",body)]
            report["observations"]["btrfs_device_stats"]=d
            d,body=command(["btrfs","filesystem","show","--raw",mount])
            devices=re.findall(r"\bpath\s+(/dev/\S+)",body)
            d["device_count"]=len(set(devices));report["observations"]["btrfs_filesystem_show"]=d
        elif source.startswith("/dev/"):devices=[source]
    report["observations"]["mount"]=m
    # Resolve device parents through lsblk, not an assumed nvme name.
    hardware=[]
    for dev in sorted(set(devices)):
        d,body=command(["lsblk","-ndo","PKNAME",dev])
        parent=body.strip().splitlines()
        disk="/dev/"+parent[0] if d.get("exit")==0 and len(parent)==1 and parent[0] else dev
        if disk not in hardware:hardware.append(disk)
    for i,disk in enumerate(hardware):
        d,body=command(["smartctl","-a","-j",disk])
        try:
            j=json.loads(body)
            nv=j.get("nvme_smart_health_information_log") or {}
            d["smart_passed"]=(j.get("smart_status") or {}).get("passed")
            d["nvme_health"]={k:nv[k] for k in ("critical_warning","media_errors","num_err_log_entries",
                       "unsafe_shutdowns","available_spare","percentage_used","temperature") if k in nv}
            table=(j.get("ata_smart_attributes") or {}).get("table",[])
            d["ata_relevant"]=[{"id":x.get("id"),"raw":(x.get("raw") or {}).get("value")}
                for x in table if x.get("id") in (5,187,188,197,198,199)]
        except (ValueError,TypeError,AttributeError):d["parsed_health"]="unavailable"
        report["observations"]["device_%d"%i]=d
    d,body=command(["journalctl","-k","--since","14 days ago","--no-pager","-o","cat"])
    patterns={"machine_check":r"\bmce\b|machine check|hardware error","edac":r"\bedac\b",
              "storage_io":r"I/O error|blk_update_request|buffer i/o|nvme.*(reset|timeout|abort)",
              "btrfs_corruption":r"btrfs.*(corrupt|checksum|csum|parent transid|read error)",
              "pcie_aer":r"\baer:|pcie.*error"}
    d["line_count"]=len(body.splitlines())
    d["matching_line_counts"]={k:sum(bool(re.search(v,line,re.I)) for line in body.splitlines()) for k,v in patterns.items()}
    report["observations"]["kernel_14d"]=d
    report["memory_cpu_stability"]="NOT_ESTABLISHED_BY_READ_ONLY_LOGS"
    report["hardware_root_cause"]="UNVERIFIED"
    report["native_execution_authorized"]=False
    write_new(output,report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registry",required=True);p.add_argument("--output",required=True)
    p.add_argument("--diagnostics",action="store_true")
    a=p.parse_args()
    if a.diagnostics:diagnostics(a.registry,a.output)
    else:raise SystemExit(0 if run(a.registry,a.output) else 2)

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
        snap=Qwen4Snapshot.observe(resource);snap.check(source=True)
        snapshot=runtime_projection(snap)
        good=good and snapshot["files"]["checkpoint"]=={"bytes":BYTES,"sha256":EXPECTED} and identity(path.stat())==before
    good=good and sha_file(registry)==registry_sha
    report={"schema":"nemovox-csu-integrity/v1","registry_sha256":registry_sha,
            "checkpoint_path_sha256":hashlib.sha256(os.fsencode(path)).hexdigest(),
            "known_checkpoint_sha256":EXPECTED,"known_bytes":BYTES,
            "pass_files":{f"pass-{i}.json":sha_file(root/f"pass-{i}.json") for i in range(1,4)},
            "independent_sha256sum":sha,"independent_stat_before":before,"independent_stat_after":after,
            "differing_chunk_indices":differing,"runtime":snapshot,"stable_read_observations":bool(good),
            "hardware_root_cause":"UNVERIFIED","native_execution_authorized":False}
    write_new(root/"integrity.json",report)
    return good


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registry",required=True);p.add_argument("--output",required=True)
    a=p.parse_args();raise SystemExit(0 if run(a.registry,a.output) else 2)

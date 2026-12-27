"""Exact selected model contracts, carried from #59/#60 diagnostic evidence.

No model acquisition, engine import or network access in this module.
Production qualification remains separate from diagnostic selection.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import stat
import os
import tempfile

# Fixed admitted model identities/settings; changes require fresh qualification.
_SPEC = json.loads(r'''{
  "schema": "nemovox-selected-models/v1",
  "research_head": "d9b6922d3a7616db0cfb12151591d7d84486a797",
  "metadata_sha256": "db374d20a26d6e688240d5d973ec034ab6a25b959a648531b9571fabbd08f62d",
  "worker_python": "/workspace/nvidia-transcribe/.venv/bin/python",
  "runtime": {
    "torch": "2.13.0",
    "transformers": "5.18.0",
    "vllm": "0.32.0",
    "compressed-tensors": "0.17.0",
    "flashinfer-python": "0.7.0.post1"
  },
  "mt": {
    "hy_mt3_worker": {
      "id": "hy-mt3-30b-nvfp4",
      "repo": "alpha-x-ai/Hy-MT3-30B-A3B-NVFP4",
      "revision": "029b8fabb5082c7621b8e4a1f091c0df87d04409",
      "destination": "/workspace/models/alpha-x-ai/Hy-MT3-30B-A3B-NVFP4/029b8fabb5082c7621b8e4a1f091c0df87d04409",
      "manifest": {
        "id": "hy-mt3-30b-nvfp4",
        "sha": "967035a37d4f518aa0b7433847cf39d7a77fd02f2a06e0302ae9353cddee0d1f",
        "bytes": 18181179020
      },
      "settings": {
        "temperature": 0,
        "max_tokens": 128,
        "max_model_len": 2048,
        "max_num_seqs": 4,
        "gpu_memory_utilization": 0.78,
        "cpu_offload_gb": 0,
        "enforce_eager": false,
        "max_num_batched_tokens": 2048,
        "compilation_config": {
          "cudagraph_mode": "FULL_AND_PIECEWISE",
          "cudagraph_capture_sizes": [
            1,
            2,
            4
          ]
        }
      },
      "publisher_code": false
    },
    "plamo_worker": {
      "id": "plamo-nvfp4",
      "repo": "pfnet/plamo-3-translate-8b-NVFP4",
      "revision": "ed1f11e7d18e99df250edf95efbb1b69a35fdec0",
      "destination": "/workspace/models/pfnet/plamo-3-translate-8b-NVFP4/ed1f11e7d18e99df250edf95efbb1b69a35fdec0",
      "manifest": {
        "id": "plamo-nvfp4",
        "sha": "80e0e38d3dec87de199b2419c0bc9c516484ce4d2583bac3141dd8f56c74b670",
        "bytes": 6069861940
      },
      "settings": {
        "temperature": 0,
        "max_tokens": 256,
        "max_model_len": 2048,
        "max_num_seqs": 4,
        "gpu_memory_utilization": 0.65,
        "cpu_offload_gb": 0,
        "enforce_eager": false
      },
      "publisher_code": true
    }
  },
  "qwen4": {
    "model": "neroued/Qwen4-35B-A3B-NInfer",
    "identity_policy": "ninfer_qwen4_installation/v5",
    "cwd": "/workspace/ninfer-qwen4",
    "engine_path": "/workspace/ninfer-qwen4/build/rtx5090-release/apps/ninfer-serve",
    "runtime_config_path": "/workspace/ninfer-qwen4/qwen4-d7-vl.toml",
    "speculative_backend": "dflash2",
    "checkpoint_path": "/workspace/models/neroued-Qwen4-35B-A3B-NInfer/qwen4_35b_a3b.ninfer",
    "min_free_mib": 27000,
    "runtime_max_s": 18000
  }
}''')
MT = _SPEC["mt"]
QWEN4 = _SPEC["qwen4"]
# The resident host LLM retains 8001. Never serve a selected session there.
QWEN4_PORT = 18082
QWEN4_ENDPOINT = f"http://127.0.0.1:{QWEN4_PORT}/v1"
PACKAGES = _SPEC["runtime"]
WORKER_PYTHON = _SPEC["worker_python"]
METADATA_SHA256 = _SPEC["metadata_sha256"]
DEFAULT_METADATA = "/workspace/nvidia-transcribe/configs/specialist-admission.local.json"
LANGUAGES = frozenset({"fr", "ja", "zh"})
MIN_MT_FREE_MIB = 26000

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def digest(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def hexid(value, size=64):
    return isinstance(value,str) and re.fullmatch(r"[0-9a-f]{%d}"%size,value) is not None

def stat_identity(path):
    path=Path(path)
    s=path.lstat()
    require(stat.S_ISREG(s.st_mode) and path.resolve(strict=True)==path.absolute(),"selected_asset_path")
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]

def private_read(path):
    path=Path(path)
    st=path.lstat()
    require(path.resolve(strict=True)==path.absolute() and stat.S_ISREG(st.st_mode)
            and st.st_uid==os.getuid() and not st.st_mode & 0o077 and st.st_nlink==1,"private_model_document")
    return json.loads(path.read_text(encoding="utf-8"))

BOOKKEEPING = ".cache"

def safe_name(name):
    return isinstance(name,str) and bool(name) and all(
        part not in {"",".","..",BOOKKEEPING} and "\\" not in part for part in name.split("/"))

def verify_file(path, row, *, content=True):
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink==1
            and path.stat().st_size == row["size_bytes"],
            "file_size_or_type")
    if not content:
        return
    sha = row["lfs_sha256"]
    if sha is not None:
        require(hexid(sha) and file_sha(path) == sha, "lfs_content_mismatch")
    else:
        require(hexid(row["git_blob_sha1"],40), "git_blob_identity")
        h = hashlib.sha1()
        h.update(("blob %d\0" % row["size_bytes"]).encode())
        with path.open("rb") as f:
            for chunk in iter(lambda:f.read(4*1024*1024), b""):
                h.update(chunk)
        require(h.hexdigest() == row["git_blob_sha1"], "git_blob_mismatch")

def verify_tree(root, artifact, *, content=True):
    root = Path(root)
    require(root.is_dir() and not root.is_symlink() and root.resolve()==root.absolute(), "artifact_root")
    expected = {f["path"]:f for f in artifact["files"]}
    actual = set()
    for f in root.rglob("*"):
        rel = f.relative_to(root).as_posix()
        require(not f.is_symlink(), "artifact_symlink")
        if f.is_dir():
            continue
        require(f.is_file() and rel in expected, "unexpected_artifact_file")
        actual.add(rel)
        verify_file(f,expected[rel],content=content)
    require(actual == set(expected), "artifact_incomplete")
    return {"id":artifact["id"],"manifest_sha256":artifact["manifest_sha256"],
            "selected_bytes":artifact["selected_bytes"],"path":str(root),"verified":True}


def admit_mt(adapter, checkpoint, metadata, record):
    """Authenticate only the selected artifact, not retired QE dependencies.

    The checkpoint's bytes are hashed once per installation. ``record`` keeps
    the exact file identities (device, inode, size, mtime, ctime) that were
    hashed; any difference hashes everything again. The file inventory, types
    and sizes are checked every time. Returns the identities and whether the
    bytes were hashed now.
    """
    spec=MT[adapter]
    path=Path(metadata)
    before=stat_identity(path)
    require(file_sha(path)==METADATA_SHA256,"selected_metadata_digest")
    meta=private_read(path)
    require(stat_identity(path)==before,"metadata_changed")
    rows=[a for a in meta["artifacts"] if a["id"]==spec["id"]]
    require(len(rows)==1,"selected_manifest_count")
    a=rows[0]; manifest=spec["manifest"]
    require(a["repo"]==spec["repo"] and a["revision"]==spec["revision"]
            and a["destination"]==spec["destination"]==checkpoint
            and a["status"]=="metadata_verified" and a["private"] is False and a["gated"] is False
            and digest(a["files"])==a["manifest_sha256"]==manifest["sha"]
            and sum(f["size_bytes"] for f in a["files"])==a["selected_bytes"]==manifest["bytes"],
            "selected_manifest_identity")
    names=[f["path"] for f in a["files"]]
    require(len(names)==len(set(names)) and all(safe_name(n) for n in names),"selected_manifest_path")
    root=Path(checkpoint)
    identities={str(root/n):stat_identity(root/n) for n in names}
    record=Path(record)
    proof={"schema":"nemovox-verified-checkpoint/v1","manifest_sha256":a["manifest_sha256"],"files":identities}
    try:known=private_read(record)==proof
    except (FileNotFoundError,ValueError):known=False
    verify_tree(root,a,content=not known)
    require(all(stat_identity(p)==s for p,s in identities.items()),"selected_mt_asset_changed")
    if not known:
        fd,name=tempfile.mkstemp(prefix="."+record.name+".",dir=record.parent)
        try:
            with os.fdopen(fd,"w",encoding="utf-8") as f:
                json.dump(proof,f);f.flush();os.fsync(f.fileno())
            os.replace(name,record)
        finally:
            if os.path.exists(name):os.unlink(name)
    return identities,not known

def selected_identity(adapter):
    if adapter in MT:
        return digest({"contract":MT[adapter],"runtime":PACKAGES,"metadata_sha256":METADATA_SHA256,
                       "worker_python":WORKER_PYTHON})
    if adapter=="ninfer_qwen4":
        return digest(QWEN4)
    raise ValueError("unknown selected model adapter")

def assert_unchanged(identities):
    require(all(stat_identity(p)==s for p,s in identities.items()),"selected_asset_changed")

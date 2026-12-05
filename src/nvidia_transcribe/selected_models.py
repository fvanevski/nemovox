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

# Fixed admitted model identities/settings; changes require fresh qualification.
_SPEC = json.loads(r'''{
  "schema": "nemovox-selected-models/v1",
  "research_head": "d9b6922d3a7616db0cfb12151591d7d84486a797",
  "metadata_sha256": "491873e8dd3c639119b8761fdf801b55f57ab3fd6dce5b1e944755ea78003cca",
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
      "id": "hy-mt3-fp8",
      "repo": "tencent/Hy-MT3-7B-FP8",
      "revision": "890a023b5ab94a5be510892d68ea2de81865fffd",
      "destination": "/workspace/models/tencent/Hy-MT3-7B-FP8/890a023b5ab94a5be510892d68ea2de81865fffd",
      "manifest": {
        "id": "hy-mt3-fp8",
        "sha": "3331da48c87a923ce1a640e6c1f41f82cfa9a80e0f3c87ca77bba23726388eb3",
        "bytes": 8046432989
      },
      "settings": {
        "temperature": 0,
        "max_tokens": 128,
        "max_model_len": 2048,
        "max_num_seqs": 4,
        "gpu_memory_utilization": 0.45,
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
      "rope_fix": true,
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
      "rope_fix": false,
      "publisher_code": true
    }
  },
  "qwen4": {
    "model": "neroued/Qwen4-35B-A3B-NInfer",
    "revision": "9d2d7d030a6266a15daec5eb447374420c244a95",
    "source_head": "7475be956c7e6e59875a955f49117318944a9d96",
    "revision_binding": "OPERATOR_REPORTED_PENDING_PUBLISHER_FILE_VERIFICATION",
    "admission_evidence_sha256": "7ca6037e8e8ed64cd902943783d9b73c77fab354babd4290211214053d081e80",
    "binary_source_binding": "UNVERIFIED",
    "cwd": "/workspace/ninfer-qwen4",
    "files": {
      "launcher": {
        "path": "/workspace/ninfer-qwen4/qwen4",
        "bytes": 232,
        "sha256": "a9ce4acf63b7a3bf163d15e115dd12af4175f51aceb45dfbfcb59cd82d662981"
      },
      "config": {
        "path": "/workspace/ninfer-qwen4/qwen4-n2-vl.toml",
        "bytes": 787,
        "sha256": "4f2af7e6234b329669f5b1d0038cc866b1eecaf8d61c0b199d2989969744e5e3"
      },
      "engine": {
        "path": "/workspace/ninfer-qwen4/build/rtx5090-release/apps/ninfer-serve",
        "bytes": 23614624,
        "sha256": "54f198db605ec314b4777a54de351baeda9f606d10ce94b0b242329b939ddb10"
      },
      "checkpoint": {
        "path": "/workspace/models/neroued-Qwen4-35B-A3B-NInfer/qwen4_35b_a3b.ninfer",
        "bytes": 33775378948,
        "sha256": "d099696fe05912e2b2b84a77f0e65f366e75c0879d91c25c3159b6a3f02d0e21"
      }
    },
    "config": {
      "context_cache": {
        "checkpoint_interval": 16384,
        "host_capacity": "0B",
        "prefix_reuse": true
      },
      "engine": {
        "context_capacity": "auto",
        "cuda_graph": true,
        "device": 0,
        "kv_dtype": "int8",
        "linear_state_dtype": "fp32",
        "max_concurrency": 1,
        "max_context": 262144,
        "memory_headroom": "3GiB",
        "ple_placement": "disk",
        "prefill_chunk": 2048
      },
      "generation": {
        "max_tokens": 32768,
        "preserve_thinking": "model",
        "thinking": "model",
        "thinking_budget": 16384
      },
      "logging": {
        "level": "info",
        "request_jsonl": "/workspace/ninfer-qwen4/qwen4-n2-requests.jsonl",
        "stats_interval": "5s"
      },
      "model": {
        "path": "/workspace/models/neroued-Qwen4-35B-A3B-NInfer/qwen4_35b_a3b.ninfer",
        "vision": true
      },
      "server": {
        "host": "127.0.0.1",
        "model_id": "chat",
        "port": 8001
      },
      "speculative": {
        "backend": "mtp",
        "draft_tokens": 2,
        "length_policy": "adaptive",
        "proposal_head": "optimized"
      }
    },
    "min_free_mib": 27000,
    "runtime_max_s": 18000
  }
}''')
MT = _SPEC["mt"]
QWEN4 = _SPEC["qwen4"]
PACKAGES = _SPEC["runtime"]
WORKER_PYTHON = _SPEC["worker_python"]
METADATA_SHA256 = _SPEC["metadata_sha256"]
DEFAULT_METADATA = "/workspace/nvidia-transcribe/configs/specialist-admission.local.json"
LANGUAGES = frozenset({"fr", "ja", "zh"})
MIN_MT_FREE_MIB = 24000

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

def verify_file(path, row):
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink==1
            and path.stat().st_size == row["size_bytes"],
            "file_size_or_type")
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

def verify_tree(root, artifact):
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
        verify_file(f,expected[rel])
    require(actual == set(expected), "artifact_incomplete")
    return {"id":artifact["id"],"manifest_sha256":artifact["manifest_sha256"],
            "selected_bytes":artifact["selected_bytes"],"path":str(root),"verified":True}


def admit_mt(adapter, checkpoint, metadata):
    """Authenticate only the selected artifact, not retired QE dependencies."""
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
    verify_tree(root,a)
    require(all(stat_identity(p)==s for p,s in identities.items()),"selected_mt_asset_changed")
    return identities

def selected_identity(adapter):
    if adapter in MT:
        return digest({"contract":MT[adapter],"runtime":PACKAGES,"metadata_sha256":METADATA_SHA256,
                       "worker_python":WORKER_PYTHON})
    if adapter=="ninfer_qwen4":
        return digest(QWEN4)
    raise ValueError("unknown selected model adapter")

def assert_unchanged(identities):
    require(all(stat_identity(p)==s for p,s in identities.items()),"selected_asset_changed")

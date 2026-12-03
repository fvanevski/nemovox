"""Public HF metadata only for the exact issue #59 proposed artifacts.

No download, login, remote code execution, or private content transmission.
"""
from __future__ import annotations

import argparse
from fnmatch import fnmatchcase
import json
from pathlib import Path

from scripts.capability_eval import digest, hexid, require, write_private

REGISTRY = Path(__file__).resolve().parents[1] / "docs/capability-evaluation/ISSUE_59_CANDIDATES.json"


def field(obj, name):
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def project(candidate, info):
    require(field(info, "id") == candidate["repo"] and
            field(info, "sha") == candidate["revision"], "upstream_revision_mismatch")
    files = []
    seen = set()
    for item in field(info, "siblings") or []:
        name = field(item, "rfilename")
        require(isinstance(name, str) and name and not name.startswith("/")
                and ".." not in name.split("/") and name not in seen, "upstream_file_identity")
        seen.add(name)
        if not any(fnmatchcase(name, pattern) for pattern in candidate["patterns"]):
            continue
        size = field(item, "size")
        lfs = field(item, "lfs")
        blob = field(item, "blob_id")
        sha = field(lfs, "sha256") if lfs else None
        require(type(size) is int and size >= 0 and (hexid(sha) or hexid(blob, 40)),
                "upstream_file_metadata_missing")
        require(not lfs or (hexid(sha) and field(lfs, "size") == size), "lfs_identity")
        if candidate["role"] == "tokenizer_only":
            require(not name.endswith((".bin", ".safetensors", ".h5", ".msgpack")),
                    "tokenizer_weight_forbidden")
        files.append({"path":name, "size_bytes":size, "lfs_sha256":sha, "git_blob_sha1":blob})
    selected = {f["path"] for f in files}
    require(set(candidate["required"]) <= selected, "required_file_missing")
    if candidate["id"] == "plamo-nvfp4":
        require(any(n == "LICENSE" or n.startswith("LICENSE/") for n in selected), "license_missing")
    files.sort(key=lambda f:f["path"])
    return {"id":candidate["id"],"repo":candidate["repo"],"revision":candidate["revision"],
            "files":files,"selected_bytes":sum(f["size_bytes"] for f in files),
            "manifest_sha256":digest(files), "gated":field(info,"gated"),
            "private":field(info,"private"), "destination":"/workspace/models/"+candidate["repo"]+"/"+candidate["revision"],
            "status":"metadata_verified", "acquisition_authorized":False}


def collect(registry, api):
    rows = []
    for c in registry["candidates"]:
        try:
            info = api.model_info(c["repo"], revision=c["revision"], files_metadata=True, token=False)
            rows.append(project(c, info))
        except Exception as exc:
            rows.append({"id":c["id"],"repo":c["repo"],"revision":c["revision"],
                         "status":"blocked", "failure_kind":type(exc).__name__,
                         "acquisition_authorized":False})
    return {"schema":"nemovox-issue59-acquisition-metadata/v1", "registry_sha256":digest(registry),
            "artifacts":rows,"selected_bytes_known":sum(r.get("selected_bytes",0) for r in rows),
            "complete":all(r["status"]=="metadata_verified" for r in rows),
            "acquisition_authorized":False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from huggingface_hub import HfApi
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    result = collect(registry, HfApi(endpoint="https://huggingface.co", token=False))
    write_private(args.output, result)
    return 0 if result["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

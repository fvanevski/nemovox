"""Exact selected-file acquisition for #59 C2; never import publisher code here."""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import ctypes
from scripts.capability_eval import digest, hexid, require, read_private, write_private, private_file
from scripts.capability_adapters import file_sha

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "docs/capability-evaluation/ISSUE_59_C2_CONTRACT.json"
REGISTRY = ROOT / "docs/capability-evaluation/ISSUE_59_CANDIDATES.json"
MODEL_ROOT = Path("/workspace/models")
BOOKKEEPING = ".cache"

def contract():
    return json.loads(CONTRACT.read_text(encoding="utf-8"))

def admitted_metadata(path):
    c = contract()
    require(file_sha(private_file(path)) == c["metadata_file_sha256"], "c1_metadata_identity")
    m = read_private(path)
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    require(m["complete"] is True and m["acquisition_authorized"] is False
            and m["registry_sha256"] == digest(reg), "c1_registry_binding")
    expected = {a["id"]:a for a in c["artifacts"]}
    rows = {a["id"]:a for a in m["artifacts"]}
    require(len(m["artifacts"]) == len(rows) and set(rows) == set(expected), "manifest_coverage")
    for item in reg["candidates"]:
        a = rows[item["id"]]
        require(a["repo"] == item["repo"] and a["revision"] == item["revision"]
                and a["destination"] == str(MODEL_ROOT / item["repo"] / item["revision"])
                and a["status"] == "metadata_verified" and a["gated"] is False
                and a["private"] is False, "manifest_identity")
        require(digest(a["files"]) == a["manifest_sha256"] == expected[a["id"]]["sha"]
                and sum(f["size_bytes"] for f in a["files"]) == a["selected_bytes"] == expected[a["id"]]["bytes"],
                "manifest_digest")
        names = [f["path"] for f in a["files"]]
        require(len(names) == len(set(names)) and all(safe_name(n) for n in names), "manifest_path")
        if item["role"] == "tokenizer_only":
            require(not any(n.endswith((".bin",".safetensors",".pt",".h5",".msgpack")) for n in names),
                    "tokenizer_weights_forbidden")
    require(sum(a["selected_bytes"] for a in rows.values()) == c["selected_bytes"], "total_bytes")
    return rows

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

def reserve(path, additional):
    c=contract()
    require(shutil.disk_usage(path).free >= c["minimum_free_bytes"] + c["staging_reserve_bytes"] + additional,
            "workspace_reserve")

def rename_new(source, target):
    """Linux no-replace promotion; never replace even an empty directory."""
    libc=ctypes.CDLL(None,use_errno=True)
    renameat2=getattr(libc,"renameat2",None)
    require(renameat2 is not None,"no_replace_rename_unavailable")
    renameat2.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint]
    renameat2.restype=ctypes.c_int
    if renameat2(-100,os.fsencode(source),-100,os.fsencode(target),1):
        error=ctypes.get_errno()
        raise OSError(error,os.strerror(error))

def staged_files(stage, artifact):
    st=stage.lstat()
    require(stat.S_ISDIR(st.st_mode) and st.st_uid==os.getuid()
            and not st.st_mode & 0o077 and stage.resolve()==stage,"partial_stage_identity")
    expected={f["path"]:f for f in artifact["files"]}
    complete=set()
    for f in stage.rglob("*"):
        rel=f.relative_to(stage).as_posix()
        require(not f.is_symlink(),"partial_stage_symlink")
        if rel.split("/")[0]==BOOKKEEPING:
            continue
        if f.is_dir():
            require(any(n.startswith(rel+"/") for n in expected),"unexpected_stage_directory")
            continue
        require(f.is_file() and rel in expected,"unexpected_stage_file")
        # A completed final-name member must authenticate. The HF client keeps
        # interrupted transfer bytes in its own bookkeeping directory.
        verify_file(f,expected[rel])
        complete.add(rel)
    return complete

def acquire(artifact, *, download, permit):
    require(permit, "explicit_acquisition_required")
    target=Path(artifact["destination"])
    require(target.is_relative_to(MODEL_ROOT) and MODEL_ROOT.resolve()==MODEL_ROOT,
            "model_root_identity")
    target.parent.mkdir(parents=True, exist_ok=True)
    require(target.parent.resolve()==target.parent, "model_parent_symlink")
    lock=target.parent / (".nemovox-c2-"+artifact["revision"]+".lock")
    fd=os.open(lock,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if target.exists() or target.is_symlink():
            return {**verify_tree(target,artifact),"reused":True}
        stage=target.parent / (".nemovox-c2-"+artifact["revision"]+".partial")
        if not stage.exists() and not stage.is_symlink():
            reserve(target.parent,artifact["selected_bytes"])
            stage.mkdir(mode=0o700)
        complete=staged_files(stage,artifact)
        # Resume only this exact content-verified stage. No deletion or
        # replacement of mismatched members.
        files=sorted(artifact["files"],key=lambda f:(f["size_bytes"]>32*1024*1024,f["path"]))
        remaining=sum(f["size_bytes"] for f in files if f["path"] not in complete)
        for row in files:
            if row["path"] in complete:
                continue
            reserve(target.parent,remaining)
            result=Path(download(repo_id=artifact["repo"],revision=artifact["revision"],
                                 filename=row["path"],local_dir=str(stage),token=False))
            require(result.absolute()==stage / row["path"] and result.resolve()==result.absolute(),
                    "download_destination")
            verify_file(result,row)
            remaining-=row["size_bytes"]
        # Only downloader bookkeeping in this newly-created stage is disposable.
        cache=stage / BOOKKEEPING
        if cache.exists():
            require(cache.is_dir() and not cache.is_symlink(), "download_cache_shape")
            shutil.rmtree(cache)
        verify_tree(stage,artifact)
        require(not target.exists() and not target.is_symlink(), "target_appeared")
        rename_new(stage,target)
        return {**verify_tree(target,artifact),"reused":False}
    finally:
        os.close(fd)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["inspect","acquire","verify"])
    parser.add_argument("--metadata",type=Path,required=True)
    parser.add_argument("--artifact",choices=[a["id"] for a in contract()["artifacts"]],required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--approved-manifest")
    args=parser.parse_args()
    artifact=admitted_metadata(args.metadata)[args.artifact]
    require(args.approved_manifest==artifact["manifest_sha256"], "operator_manifest_required")
    if args.action=="inspect":
        result={"id":artifact["id"],"manifest_sha256":artifact["manifest_sha256"],
                "selected_bytes":artifact["selected_bytes"],"destination":artifact["destination"],
                "acquisition_performed":False}
    elif args.action=="verify":
        result=verify_tree(Path(artifact["destination"]),artifact)
    else:
        os.environ["HF_HUB_DISABLE_XET"]="1"
        from huggingface_hub import hf_hub_download
        result=acquire(artifact,download=hf_hub_download,permit=True)
    write_private(args.output,result)
    return 0

if __name__=="__main__":
    raise SystemExit(main())

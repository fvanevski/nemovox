"""Package private #83 evidence without extracting or following symlinks."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import tarfile
from scripts.qualify_issue83_slice2 import require, file_sha, write

MAX_PAYLOAD=512*1024*1024


def regular_files(root):
    files=[]
    for dirpath,dirs,names in os.walk(root,followlinks=False):
        for name in dirs:
            require(not (Path(dirpath)/name).is_symlink(),"Unsafe evidence directory")
        for name in names:
            path=Path(dirpath)/name
            require(stat.S_ISREG(path.lstat().st_mode),"Unsafe evidence payload")
            files.append(path)
    return sorted(files)


def seal(root,archive,commit,tree,receipt):
    require(root.is_dir() and not root.is_symlink(),"Missing safe evidence root")
    require(not archive.exists() and not (root/"manifest.json").exists(),"Fresh archive required")
    require(not archive.resolve().is_relative_to(root.resolve()),"Archive cannot be payload")
    files=regular_files(root)
    require(files and sum(p.stat().st_size for p in files)<=MAX_PAYLOAD,"Private payload ceiling")
    rows=[{"path":p.relative_to(root).as_posix(),"bytes":p.stat().st_size,"sha256":file_sha(p),
           "criterion":p.relative_to(root).parts[0],"executing_identity":commit}
          for p in files]
    manifest=root/"manifest.json"
    write(manifest,{"schema":"nemovox-issue83-slice2-private-manifest/v1","tested_source_sha":commit,
                    "tested_tree":tree,"payload_count":len(rows),"members":rows})
    with archive.open("xb") as target:
        os.fchmod(target.fileno(),0o600)
        with tarfile.open(fileobj=target,mode="w:gz") as tar:
            for p in [*files,manifest]:
                data=p.read_bytes()
                info=tarfile.TarInfo(p.relative_to(root).as_posix())
                info.mode=0o600
                info.size=len(data)
                tar.addfile(info,io.BytesIO(data))
    with tarfile.open(archive,"r:gz") as tar:
        ms=tar.getmembers()
        expected={r["path"]:r for r in rows}
        expected["manifest.json"]={"bytes":manifest.stat().st_size,"sha256":file_sha(manifest)}
        require(len(ms)==len(expected) and {m.name for m in ms}==set(expected),"Archive inventory mismatch")
        for member in ms:
            require(member.isfile(),"Unsafe archive member")
            data=tar.extractfile(member).read()
            r=expected[member.name]
            require(len(data)==r["bytes"] and hashlib.sha256(data).hexdigest()==r["sha256"],
                    "Archive payload mismatch")
    write(receipt,{"archive_sha256":file_sha(archive),"archive_bytes":archive.stat().st_size,
          "manifest_sha256":file_sha(manifest),"payload_count":len(rows),"integrity":"PASS",
          "mode":oct(stat.S_IMODE(archive.stat().st_mode)),"tested_source_sha":commit,"tested_tree":tree})


def public(root,commit):
    names=("summary.json","checks.json","friction.yaml")
    require({p.name for p in root.iterdir()}==set(names),"Unexpected public evidence files")
    write(root/"manifest.json",{"schema":"nemovox-issue83-slice2-public-manifest/v1",
         "tested_source_sha":commit,"payloads":[{"path":name,"bytes":(root/name).stat().st_size,
          "sha256":file_sha(root/name)} for name in names]})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("seal","public"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--commit",required=True)
    p.add_argument("--tree")
    p.add_argument("--archive",type=Path)
    p.add_argument("--receipt",type=Path)
    a=p.parse_args()
    os.umask(0o077)
    if a.action=="seal":
        require(a.archive and a.receipt and a.tree,"Missing seal arguments")
        seal(a.root,a.archive,a.commit,a.tree,a.receipt)
    else:
        public(a.root,a.commit)


if __name__=="__main__":
    main()

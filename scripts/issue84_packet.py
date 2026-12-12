"""Seal a private final #84 evidence packet and a narrow public aggregate."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import tarfile

from scripts import issue84_grounding as g, issue84_media as m

ROOTS = {"identity", "checks", "media", "prepared", "controlled", "bridge", "freeze.json", "state.json", "friction.yaml"}
MAX_MEMBER = 64*1024*1024
MAX_TOTAL = 256*1024*1024


def inventory(root):
    out = []
    total = 0
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        parts = PurePosixPath(name).parts
        g.require(parts[0] in ROOTS and ".." not in parts, "unexpected private evidence path")
        if path.is_symlink():
            g.require(len(parts)==3 and parts[0]=="media" and parts[1] in m.LANGS and parts[2]=="font-local", "unexpected symlink")
            continue  # never export host font bytes
        if path.is_dir():
            continue
        g.require(path.is_file() and not any(x in {".venv",".venv-studio",".git",".env","private-config.json"} for x in parts)
                  and path.suffix not in {".safetensors",".gguf",".pt",".pth",".bin",".ttf",".otf",".ttc",".key",".pem"}, "unsafe evidence member")
        size = path.stat().st_size
        total += size
        g.require(size<=MAX_MEMBER and total<=MAX_TOTAL, "private evidence byte ceiling")
        out.append({"path":name,"bytes":size,"sha256":m.sha(path)})
    return out


def verified_seal(root, output, source, tree):
    root = Path(root).resolve(strict=True)
    output = Path(output).resolve()
    g.require(not output.is_relative_to(root), "archive must be outside private tree")
    members = inventory(root)
    g.require(members and len({x["path"] for x in members})==len(members), "member inventory")
    manifest = output.with_suffix(".manifest.json")
    m.write(manifest,{"schema":"issue84-final-private/v1","source":source,"tree":tree,"members":members})
    with output.open("xb") as f, tarfile.open(fileobj=f,mode="w:gz") as t:
        for row in members:
            t.add(root/row["path"],arcname=row["path"],recursive=False)
        t.add(manifest,arcname="manifest.json",recursive=False)
    os.chmod(output,0o600)
    expected = {r["path"]:r for r in members}
    expected["manifest.json"]={"bytes":manifest.stat().st_size,"sha256":m.sha(manifest)}
    with tarfile.open(output,"r:gz") as t:
        listed=t.getmembers()
        g.require(len(listed)==len(expected) and {r.name for r in listed}==set(expected),"archive membership")
        for entry in listed:
            g.require(entry.isfile() and entry.size==expected[entry.name]["bytes"],"archive regular member/size")
            with t.extractfile(entry) as f:
                g.require(hashlib.sha256(f.read()).hexdigest()==expected[entry.name]["sha256"], "archive digest mismatch")
    return {"sha256":m.sha(output),"bytes":output.stat().st_size,"manifest_sha256":m.sha(manifest),
            "payloads":len(members),"members":len(members)+1,"integrity":"VERIFIED_ON_REOPEN"}


def public_phase(root, name):
    path=root/name/"summary.json"
    if not path.is_file():
        return {"status":"NOT_EXECUTED_OR_INCOMPLETE"}
    v=m.read(path)
    out={k:v[k] for k in ("status","logical","reuses","formal_valid","semantic_available","payload_status","attempts") if k in v}
    if "matched_cost" in v:
        out["matched_cost"]={control:{"equal":x["equal"],"groups":x["groups"]} for control,x in v["matched_cost"].items()}
    cost=root/name/"cost.json"
    if cost.is_file():
        q=m.read(cost)
        out["measured_cost"]={k:q[k] for k in ("physical","work","native_s","elapsed_s","within")}
    life=root/name/"lifecycle.json"
    if life.is_file():
        out["owned_stage_count"]=len(m.read(life))
        out["owned_release"]=bool(m.read(life)) and all(x.get("gpu_restored") is True and x.get("stage_completed") is True for x in m.read(life))
    return out


def public_checks(root):
    out={}
    for p in sorted((root/"checks").glob("*.exit")):
        key=p.stem
        log=p.with_suffix(".log")
        item={"exit":int(p.read_text().strip()),"log_sha256":m.sha(log)}
        if key.endswith("full") or key.endswith("focused"):
            text=log.read_text(errors="replace")
            for count,label in re.findall(r"(\d+) (passed|failed|skipped|deselected|warnings?)\b",text):
                item["warnings" if label.startswith("warning") else label]=int(count)
        out[key]=item
    return out


def seal(args):
    root=Path(args.private).resolve(strict=True)
    public=Path(args.public).resolve()
    g.require(not public.is_relative_to(root),"public packet inside private root")
    for value in (args.source,args.tree,args.base):
        g.require(re.fullmatch(r"[0-9a-f]{40}",value) is not None,"Git identity")
    state=m.read(root/"state.json")
    g.require(state["status"] in ("DIAGNOSTIC_COMPLETE","PARTIAL_BLOCKED","FAIL","STALE"),"unknown handback status")
    archive=verified_seal(root,args.output,args.source,args.tree)
    public.mkdir(mode=0o700,exist_ok=False)
    phases={name:public_phase(root,name) for name in ("controlled","bridge")}
    bridges={}
    for name in ("media","prepared"):
        path=root/name/"index.json"
        if path.is_file():
            value=m.read(path)
            bridges[name]={"status":value["status"],"clips":[{k:r[k] for k in ("language","status")} for r in value["clips"]]}
    m.write(public/"summary.json",{"schema":"issue84-final-screened/v1","source":args.source,"tree":args.tree,"base":args.base,
            "status":state["status"],"production_admission":False,"central_assessment":"PENDING","natural":"BLOCKED_NATURAL",
            "exposed":"BLOCKED_EXPOSED","plan_sha256":state["plan_sha256"],"phases":phases,"bridge_admission":bridges,"private_archive":archive})
    m.write(public/"checks.json",public_checks(root))
    (public/"friction.yaml").write_bytes((root/"friction.yaml").read_bytes())
    members=[{"path":p.name,"bytes":p.stat().st_size,"sha256":m.sha(p)} for p in sorted(public.iterdir())]
    m.write(public/"manifest.json",{"schema":"issue84-final-public/v1","source":args.source,"tree":args.tree,"members":members})
    print(archive)


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("private","public","source","tree","base","output"):
        p.add_argument("--"+key,required=True)
    seal(p.parse_args())


if __name__=="__main__":
    main()

"""#84 final retained synthetic bridge; no construction or acquisition path."""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import math
import os
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import time

from scripts import issue84_grounding as g, issue84_media as m, qualify_issue84_final as q

OLD_SOURCE = "f658b99df478a7c19da2e5dc2784003e47c94c77"
OLD_TREE = "88a2bbfd0f22d0b445767dbbbbc1052722e3f611"
ARCHIVE = "0cf17a22ba4e9e80936ea04b4c9a9505ef5c9e554189e1c4471510c708b0a695"
MANIFEST = "20807c46954b29801030083c9b75d012deabbaa11d2240e1ac864eaf9317d816"
VISION_PLAN = "d60a80bd693e01f48652349c364141fded00325e9854f0fe8277a1bc0eb74dca"
VISION_RESULTS = "aec0e2d174060407a3427636249c635c73ddf0d50ca0cf7a3903ae9c26a19dbc"
OLD_GROUNDING = "f1df45189a117d2335399c4c5446b988017ffc79044e2d7c11f692908b1a34f1"
RUNTIME = "0c2e2a7914b1e45594362f0356e1cd7107857f5fb94896449876b79bf3c36598"
LIMITS = {"physical": 6, "work": 40000, "native_s": 600, "elapsed_s": 900}
RATE, SEGMENT, COUNT = 16000, 96000, 288000
PLAN_SHA = "b4a1b23d0a9e5c2ed887c16b26568597edb6a58df3417492da183b4dd7418260"


def retained(archive, root, *, create=False):
    """Authenticate every member; materialize only retained bridge inputs, no tar extraction."""
    archive, root = Path(archive), Path(root)
    g.require(archive.stat().st_size == 2356413 and m.sha(archive) == ARCHIVE, "retained archive identity")
    import json
    with tarfile.open(archive, "r:gz") as t:
        members = t.getmembers()
        names = [e.name for e in members]
        g.require(len(names) == len(set(names)) == 494, "archive inventory")
        raw = t.extractfile("manifest.json").read()
        g.require(q.sha_bytes(raw) == MANIFEST, "retained manifest identity")
        manifest = json.loads(raw, object_pairs_hook=g.unique_object)
        g.require(manifest["source"] == OLD_SOURCE and manifest["tree"] == OLD_TREE, "retained execution identity")
        by = {r["path"]: r for r in manifest["members"]}
        g.require(len(by) == len(manifest["members"]) == 493 and set(names) == set(by)|{"manifest.json"}, "retained manifest inventory")
        if create:
            root.mkdir(mode=0o700, exist_ok=False)
        g.require(root.is_dir() and not root.is_symlink(), "retained root")
        expected = set()
        for e in members:
            p = PurePosixPath(e.name)
            g.require(e.isfile() and p.as_posix() == e.name and not p.is_absolute() and ".." not in p.parts, "unsafe retained member")
            if e.name == "manifest.json":
                continue
            r = by[e.name]
            data = t.extractfile(e).read()
            g.require(e.size == len(data) == r["bytes"] and q.sha_bytes(data) == r["sha256"], "retained member drift")
            if p.parts[0] not in {"media", "prepared", "bridge"}:
                continue
            dest = root.joinpath(*p.parts)
            expected.add(e.name)
            if create:
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("xb") as f:
                    f.write(data)
            g.require(dest.resolve().is_relative_to(root.resolve()) and not dest.is_symlink()
                      and dest.is_file() and dest.read_bytes() == data, "materialized input drift")
        g.require({p.relative_to(root).as_posix() for p in root.rglob("*") if not p.is_dir()} == expected, "retained tree inventory")
    g.require(m.sha(archive) == ARCHIVE, "archive changed")


def packet_alignment(probe, pcm):
    """PCM packet sample counts and quantized PTS prove the fixed synthetic timeline."""
    stream, = probe["streams"]
    tick = Fraction(stream["time_base"])
    g.require(stream["codec_name"] == "pcm_s16le" and stream["codec_type"] == "audio"
              and stream["sample_rate"] == str(RATE) and stream["channels"] == 1
              and stream["start_pts"] == 0 and 0 < tick <= Fraction(1,1000), "unsupported audio geometry")
    g.require(len(pcm) == COUNT*2, "decoded sample count")
    n, cuts, max_pts, max_duration = 0, {}, Fraction(0), Fraction(0)
    for p in probe["packets"]:
        size = int(p["size"])
        g.require(p["stream_index"] == stream["index"] and type(p["pts"]) is int
                  and type(p["duration"]) is int and p["duration"] > 0 and size > 0 and size % 2 == 0, "invalid PCM packet")
        pts, duration = p["pts"]*tick, p["duration"]*tick
        err = abs(pts-Fraction(n,RATE))
        durerr = abs(duration-Fraction(size//2,RATE))
        # Two mux/concat quantizations; no arbitrary timestamp tolerance for owners.
        g.require(err <= 2*tick and durerr <= tick, "packet/sample misalignment")
        if n in (0, SEGMENT, 2*SEGMENT):
            g.require(Fraction(n,RATE) <= pts <= Fraction(n,RATE)+2*tick, "cut packet alignment")
            cuts[n] = p["pts"]
        max_pts, max_duration = max(max_pts,err), max(max_duration,durerr)
        n += size//2
    g.require(n == COUNT and set(cuts) == {0, SEGMENT, 2*SEGMENT} and cuts[0] == 0, "packet count or cut geometry")
    return {"sample_count":n,"time_base":str(tick),"cut_pts":{str(k):v for k,v in cuts.items()},
            "max_pts_error_s":str(max_pts),"max_duration_error_s":str(max_duration),"pcm_sha256":q.sha_bytes(pcm)}


def assign(rows, pcm):
    """Retain entire owners; accept only one signal-bearing interval, no overlapping owners."""
    g.require(len(pcm) == COUNT*2 and 1 <= len(rows) <= 12, "owner/sample geometry")
    groups, audit = [[],[],[]], []
    end_previous = Fraction(0)
    ids = set()
    for row in rows:
        g.require(row["id"] not in ids and all(type(row[k]) in (int,float) and math.isfinite(row[k]) for k in ("start","end")), "invalid owner timing")
        ids.add(row["id"])
        a,b = (Fraction(str(row[k]))*RATE for k in ("start","end"))
        g.require(end_previous <= a < b <= COUNT, "ambiguous or out-of-range owner")
        end_previous = b
        lo,hi = math.floor(a),math.ceil(b)
        counts, occupied = [], []
        for i in range(3):
            l,h = max(lo,i*SEGMENT), min(hi,(i+1)*SEGMENT)
            v = pcm[2*l:2*h] if l<h else b""
            signal = sum(v[j:j+2] != b"\0\0" for j in range(0,len(v),2))
            counts.append({"section":i,"samples":len(v)//2,"nonzero":signal})
            if signal:
                occupied.append(i)
        g.require(len(occupied) == 1, "zero or cross-section signal occupancy")
        groups[occupied[0]].append(row)
        audit.append({"id":row["id"],"start":row["start"],"end":row["end"],"section":occupied[0],"counts":counts})
    g.require(all(groups), "missing owner in constructed interval")
    return groups,audit


def decode_media(path):
    import json
    probe = json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","a:0","-show_packets","-show_streams",
        "-show_entries","stream=index,codec_name,codec_type,sample_rate,channels,time_base,start_pts:packet=stream_index,pts,duration,size",
        "-of","json",str(path)],timeout=30),object_pairs_hook=g.unique_object)
    pcm = subprocess.check_output(["ffmpeg","-nostdin","-v","error","-i",str(path),"-map","0:a:0","-c:a","copy","-f","s16le","pipe:1"],timeout=30)
    return pcm,probe,packet_alignment(probe,pcm)


def derive(root):
    root = Path(root)
    media, prepared, bridge = (root/k for k in ("media","prepared","bridge"))
    admission = m.read(bridge/"admission.json")
    old = admission["source"]
    g.require(old["commit"] == OLD_SOURCE and old["tree"] == OLD_TREE and admission["runtime"]["identity"] == RUNTIME
              and m.read(prepared/"index.json")["source"] == old, "retained bridge lineage")
    vp, vr = (m.read(bridge/"vision"/f) for f in ("plan.json","results.json"))
    g.require(g.digest(vp)==VISION_PLAN and g.digest(vr)==VISION_RESULTS and len(vr)==6
              and all(r["terminal_valid"] for r in vr), "retained vision identity")
    g.require(g.digest(m.read(bridge/"grounding/plan.json"))==OLD_GROUNDING
              and m.read(bridge/"grounding/results.json")==[], "original grounding not empty")
    before,gaps = m.bridge_cases(media,prepared,vr)
    g.require(not before and len(gaps)==2 and g.digest(g.plan(before))==OLD_GROUNDING, "original gate changed")
    audit = {}
    def grouping(c, rows):
        lang = c["language"]
        path = media/lang/"media.mkv"
        pcm,probe,alignment = decode_media(path)
        g.require(m.sha(path)==c["media_sha256"], "media changed")
        groups, owners = assign(rows,pcm)
        audit[lang] = {"media_sha256":c["media_sha256"],"rows_sha256":g.digest(rows),"alignment":alignment,"probe":probe,"owners":owners}
        return groups
    cases,new_gaps = m.bridge_cases(media,prepared,vr,group_rows=grouping)
    plan = g.plan(cases)
    g.require(set(audit)=={"fr","zh"} and not new_gaps and len(plan["jobs"])==6 and plan["physical_count"]==6, "bridge opportunity inventory")
    return plan,audit,admission


def freeze(args, identity, *, create=False):
    retained(args.archive,args.retained,create=create)
    plan,audit,old = derive(args.retained)
    g.require(g.digest(plan)==PLAN_SHA, "prospective plan digest mismatch")
    value = {"source":identity,"archive_sha256":ARCHIVE,"manifest_sha256":MANIFEST,"retained_source":old["source"],
             "plan_sha256":PLAN_SHA,"plan":plan,"limits":LIMITS,"alignment":audit,"runtime":old["runtime"],"registry_sha256":old["registry_sha256"]}
    if create:
        m.write(args.freeze,value)
    else:
        g.require(m.read(args.freeze)==value,"freeze parity")
    return value


def run(args, identity, frozen):
    from nvidia_transcribe.model_resources import load_model_resources
    from nvidia_transcribe.qwen4_runtime import Qwen4Snapshot
    from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
    from scripts.qualify_practical_review import runtime_projection, require_campaign_runtime, lifecycle_projection
    g.require(args.confirm_live and args.registry,"explicit live admission")
    registry = Path(args.registry).resolve(strict=True)
    g.require(m.sha(registry)==frozen["registry_sha256"],"registry drift")
    resource = load_model_resources(registry).resolve("translation_review",require_local_paths=True)
    snapshot = Qwen4Snapshot.observe(resource)
    snapshot.check(source=True)
    runtime = runtime_projection(snapshot)
    g.require(runtime==frozen["runtime"] and runtime["identity"]==RUNTIME,"runtime drift")
    root = Path(args.output)
    root.mkdir(mode=0o700,exist_ok=False)
    raw = root/"native-logs"
    raw.mkdir(mode=0o700)
    m.write(root/"admission.json",{"source":identity,"runtime":runtime,"plan_sha256":PLAN_SHA,"limits":LIMITS,"archive_sha256":ARCHIVE})
    manager, attempts, results = ModelLifecycle(), [], []
    started = time.monotonic()
    status = "BLOCKED_OR_INTERRUPTED"
    try:
        with managed_text_client(manager,resource,timeout_s=180,reasoning_effort="xhigh") as client:
            require_campaign_runtime(client,runtime)
            client.bind_native_attempt_journal(root/"native-campaign.json")
            def check():
                g.require(m.sha(registry)==frozen["registry_sha256"],"registry drift")
                require_campaign_runtime(client,runtime)
                client.check_execution_identity()
            def dispatch(req):
                check()
                g.require(q.within(attempts,time.monotonic()-started,LIMITS,before=True),"pre-dispatch bound")
                return client.complete(**req)
            def after(job,response,receipt):
                check()
                q.capture_raw(raw,client,job,receipt)
                g.require(q.within(attempts,time.monotonic()-started,LIMITS),"measured bound")
            results = q.run_phase(frozen["plan"],root/"grounding",attempts,dispatch=dispatch,after=after)
            check()
            q.check_raw_inventory(raw,[frozen["plan"]],results)
        stages = manager.selected_stages
        g.require(len(stages)==1 and stages[0].get("gpu_restored") is True and stages[0].get("stage_completed") is True,"owned release missing")
        g.require(q.within(attempts,time.monotonic()-started,LIMITS),"elapsed through release")
        status = "DIAGNOSTIC_COMPLETE"
    finally:
        elapsed = time.monotonic()-started
        m.write(root/"lifecycle.json",lifecycle_projection(manager.selected_stages))
        m.write(root/"cost.json",{"attempts":attempts,**q.costs(attempts),"elapsed_s":elapsed,"within":q.within(attempts,elapsed,LIMITS)})
        m.write(root/"summary.json",{"status":status,"source":identity,"results_sha256":g.digest(results),
                "assessment":"CENTRAL_PENDING","production_admission":False,**q.summary(results)})


def replay(args, identity, frozen):
    root = Path(args.output)
    record = m.read(root/"summary.json")
    g.require(record["status"]=="DIAGNOSTIC_COMPLETE" and m.read(root/"admission.json")==
              {"source":identity,"runtime":frozen["runtime"],"plan_sha256":PLAN_SHA,"limits":LIMITS,"archive_sha256":ARCHIVE},"replay admission")
    attempts = []
    results = q.run_phase(frozen["plan"],root/"grounding",attempts)
    q.check_raw_inventory(root/"native-logs",[frozen["plan"]],results)
    cost = m.read(root/"cost.json")
    g.require(cost["attempts"]==attempts and all(cost[k]==v for k,v in q.costs(attempts).items())
              and cost["within"] is True and q.within(attempts,cost["elapsed_s"],LIMITS),"cost replay mismatch")
    g.require(record=={"status":"DIAGNOSTIC_COMPLETE","source":identity,"results_sha256":g.digest(results),
              "assessment":"CENTRAL_PENDING","production_admission":False,**q.summary(results)},"summary replay mismatch")
    print({"zero_calls":True,"results_sha256":g.digest(results),"physical":len(attempts)})


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run","replay"))
    for k in ("root","commit","archive","retained","freeze"):
        p.add_argument("--"+k,required=True)
    p.add_argument("--output")
    p.add_argument("--registry")
    p.add_argument("--confirm-live",action="store_true")
    a = p.parse_args()
    identity = q.source(a)
    g.require(Path(__file__).resolve().is_relative_to(Path(a.root).resolve()/"scripts"),"wrong continuation import")
    frozen = freeze(a,identity,create=a.action=="freeze")
    if a.action=="run":
        run(a,identity,frozen)
    elif a.action=="replay":
        replay(a,identity,frozen)


if __name__ == "__main__":
    main()

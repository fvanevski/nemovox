"""#114 integrated refinement qualification: no synthetic redispatch.
Private input preparation and ordinary native review; Central grades delivery.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
import tarfile
import subprocess
import time
from dataclasses import asdict

import qualification as q
import requalification as prior

SCHEMA = "nemovox-114-refinement-acceptance/v1"
PREVIOUS = "a2bb0ab3012d61205b92ff4c067488e0fbf0decf40c8fc3af70061f4b714ed0f"
PREVIOUS_MANIFEST = "37c5ff608bd2f54d5b7b164dbf4f1a0730e2858dc41895e418786e89d2b6c570"
PREVIOUS_SOURCE = "17a84aabf6cd39d8982898167c5ab6627c211dc8"
SIX = "d565e056b4cd938bf4c52948e3bda8ce4b3c0f091c670d5657f1d57d58c0d27b"
LIMITS = {"original":250,"synthetic":0,"natural":200,"calls":450,
          "context":117964800,"output":3686400,"call_output":8192,
          "wall_s":10800,"session_s":3600,"timeout_s":180,"sessions":5,
          "visual_original":64,"visual_natural":48}
GATES = {"original":deepcopy(q.GATES["original"]),"natural":deepcopy(q.GATES["natural"]),
         "structural":deepcopy(q.GATES["structural"]),
         "slice6":"accepted scoped automatic utility; no synthetic redispatch",
         "physical":"no protected consequential physical loss; measured tradeoffs separately adjudicated",
         "natural_denominator":"12 pre-outcome complete timed owners per family; no replacement"}
PREP = {"max_recordings":2,"max_duration_s":1800,"max_occurrences":600,
        "max_per_recording_s":3600,"max_total_s":7200}


def verify_packet(path, size, digest, manifest_digest, count):
    path = Path(path)
    q.require(path.stat().st_size == size and q.sha_file(path) == digest, "Prior packet identity")
    with tarfile.open(path,"r:gz") as a:
        members = a.getmembers()
        q.require(len(members)==count and len({m.name for m in members})==count
                  and all(m.isfile() and not PurePosixPath(m.name).is_absolute()
                          and ".." not in PurePosixPath(m.name).parts for m in members)
                  and sum(m.size for m in members)<=q.MAX_PRIVATE,"Prior packet bounds")
        raw=a.extractfile("manifest.json").read()
        q.require(q.sha(raw)==manifest_digest,"Prior manifest identity")
        manifest=q.json_bytes(raw)
        entries=manifest["entries"]
        q.require(len(entries)==count-1 and len({e["name"] for e in entries})==count-1
                  and {m.name for m in members}=={"manifest.json",*(e["name"] for e in entries)},
                  "Prior packet inventory")
        for e in entries:
            raw=a.extractfile(e["name"]).read()
            q.require(len(raw)==e["size"] and q.sha(raw)==e["sha256"],"Prior member identity")
        return manifest


def previous_original(path, private):
    m=verify_packet(path,27866365,PREVIOUS,PREVIOUS_MANIFEST,847)
    with tarfile.open(path,"r:gz") as a:
        raw_plan=a.extractfile("plan.json").read()
        q.require(q.sha(raw_plan)=="ee52d79f6857eee66def67360dc26839e7dfc335f846dd920e91abf860c0ac79","Prior integrated frozen plan")
        plan=q.json_bytes(raw_plan)
        terminal=m["terminal"]
        q.require(plan["source"]["commit"]==PREVIOUS_SOURCE and terminal["error_type"] is None
                  and "original" in terminal["completed"]
                  and terminal["accounting"]["settled"]==terminal["accounting"]["calls"]==213,
                  "Prior original executed identity")
        selected=q.json_bytes(a.extractfile("original/selected.json").read())
        args=SimpleNamespace(diagnostic=plan["diagnostic"],
             original_job=str(Path(plan["original"]["commitments"]["selected"]["path"]).parent.parent),
             media=plan["original"]["media"])
        # The caller may recover byte-identical paths through explicit overrides.
        old=plan["original"]
        for label in ("original/selected-contract.json","original/physical.json",
                      "original/replay.json","original/report.json"):
            q.private_write(private/("retained-integrated-"+Path(label).name),a.extractfile(label).read())
    return args,old,selected,plan["natural"]


def natural_selection(path,previous_natural):
    """Freeze eligible paths by metadata, never by prior English quality."""
    doc=q.read(path)
    q.require(doc.get("schema")=="nemovox-114-integrated-natural/v1"
              and doc.get("exposure_inventory_complete") is True
              and isinstance(doc.get("exposure_basis"),str) and doc["exposure_basis"].strip(),
              "Natural exposure screening missing")
    specs=doc["specimens"]
    q.require(isinstance(specs,list) and len(specs)<=12,"Bounded natural inventory")
    seen=set(); eligible=[]
    excluded_families={s["family"].strip().casefold() for s in previous_natural}
    excluded_media={s["media_sha256"] for s in previous_natural}
    for s in specs:
        fields={"family","media","media_sha256","exposure_basis","kind"}
        extra={"job_root"} if s.get("kind")=="retained" else {"language","audio_stream"}
        q.require(set(s)==fields|extra and s["kind"] in ("retained","fresh")
                  and isinstance(s["family"],str) and s["family"].strip()
                  and isinstance(s["exposure_basis"],str) and s["exposure_basis"].strip(),
                  "Natural specimen schema")
        family=s["family"].strip().casefold()
        q.require(family not in excluded_families and s["media_sha256"] not in excluded_media,
                  "Previously exposed integrated family or media")
        q.require(not any(x in family for x in ("threads of fate","a war untold","a will eternal")),
                  "Known exposed family")
        q.require(q.is_sha(s["media_sha256"]) and s["media_sha256"]!=q.MEDIA
                  and s["media_sha256"] not in seen and q.sha_file(s["media"])==s["media_sha256"],
                  "Natural media identity/duplicate")
        seen.add(s["media_sha256"])
        record={**s,"family":family,"media":str(Path(s["media"]).resolve(strict=True))}
        if s["kind"]=="retained":
            cohort,_,_,_=q.admitted_job(s["job_root"],record["media"])
            cohort["targets"]=q.spread_groups(cohort["rows"])
            record["cohort"]=cohort
        else:
            from nvidia_transcribe.media import probe_media
            q.require(s["language"] in ("zh","ja","fr") and type(s["audio_stream"]) is int
                      and s["audio_stream"]>=0,"Explicit supported source language/audio stream")
            probe=probe_media(record["media"],audio_stream_index=s["audio_stream"])
            q.require(0<probe.duration_s<=PREP["max_duration_s"],"Fresh input duration bound")
            record["duration_s"]=probe.duration_s
        eligible.append(record)
    selected=[]
    for s in sorted(eligible,key=lambda x:(x["kind"]!="retained",x["media_sha256"],x["family"])):
        if s["family"] not in {x["family"] for x in selected}:
            selected.append(s)
            if len(selected)==2: break
    if len(selected)<2:
        q.require(isinstance(doc.get("unavailability_reason"),str) and doc["unavailability_reason"].strip(),
                  "Missing independent-natural unavailability explanation")
        return []
    return selected


def prepare(args):
    root=q.safe_root(args.root)
    private=root/"private"; private.mkdir(mode=0o700)
    public=root/"public"; public.mkdir(mode=0o700)
    identity=q.source(args.head)
    prior_args,old,selected,previous_natural=previous_original(args.previous,private)
    for name in ("diagnostic","original_job","media"):
        if getattr(args,name,None): setattr(prior_args,name,getattr(args,name))
    original=q.original_input(prior_args,private)
    q.require(original["rows"]==old["rows"] and original["targets"]==old["targets"]
              and original["render_config"]==old["render_config"] and original["observations"]==old["observations"]
              and all(q.immutable(a)==q.immutable(b) for a,b in zip(original["rows"],selected,strict=True)),
              "Original source/MT/render drift")
    original["retained_observations"]=prior.retained_union(
        old["retained_observations"],selected,original["rows"])
    q.require(len(original["retained_observations"])==57,
              "Prior exact observed receipt union must not lose evidence")
    verify_packet(args.slice6,663377,SIX,"926ac497681198f1f589208f38bc1560d025562de671eb50319fa970397b91d2",147)
    natural=natural_selection(args.inventory,previous_natural)
    plan={"schema":SCHEMA,"source":identity,"limits":LIMITS,"gates":GATES,"prep":PREP,
          "previous":str(Path(args.previous).resolve()),"previous_sha256":PREVIOUS,
          "slice6":str(Path(args.slice6).resolve()),"slice6_sha256":SIX,
          "diagnostic":str(Path(prior_args.diagnostic).resolve()),
          "inventory":str(Path(args.inventory).resolve()),"inventory_sha256":q.sha_file(args.inventory),
          "original":original,"natural":natural}
    q.write_new(private/"plan.json",plan)
    q.write_new(public/"freeze.json",{"schema":SCHEMA,"source":identity,"limits":LIMITS,"gates":GATES,
        "prep":PREP,"plan_sha256":q.sha_file(private/"plan.json"),"prior_sha256":PREVIOUS,
        "slice6_sha256":SIX,"inventory_sha256":plan["inventory_sha256"],
        "original_findings":19,"original_occurrences":238,"cached_observations":len(original["retained_observations"]),
        "natural_media_commitments":[s["media_sha256"] for s in natural],
        "natural_preparation_count":sum(s["kind"]=="fresh" for s in natural),
        "natural_state":"SELECTED" if natural else "UNAVAILABLE","state":"FROZEN_PRE_INFERENCE"})


def check_inputs(plan):
    for name,expected in (("previous",PREVIOUS),("slice6",SIX),("diagnostic",q.AUDIT),
                          ("inventory",plan["inventory_sha256"])):
        q.require(q.sha_file(plan[name])==expected,"Frozen input drift: "+name)
    for cohort in [plan["original"],*(s["cohort"] for s in plan["natural"] if s["kind"]=="retained")]:
        q.require(q.sha_file(cohort["media"])==cohort["media_sha256"],"Media drift")
        for v in cohort["commitments"].values():
            q.require(q.sha_file(v["path"])==v["sha256"],"Retained evidence drift")
    for s in plan["natural"]:
        q.require(q.sha_file(s["media"])==s["media_sha256"],"Frozen natural media drift")


def gpu_observation():
    from nvidia_transcribe.resource_lifecycle import _free_vram_mb
    free=_free_vram_mb()
    raw=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_gpu_memory",
                                 "--format=csv,noheader,nounits"],text=True,timeout=10)
    pids=sorted({int(line.split(",")[0].strip()) for line in raw.splitlines() if line.strip()})
    q.require(type(free) is int,"GPU telemetry unavailable")
    return {"free_mib":free,"compute_pids":pids}


def prepare_fresh(s, directory, resources, campaign_start):
    """One native source and specialist MT preparation; no reasoning review."""
    from nvidia_transcribe.moss_recording import process_moss_media,validate_moss_contract
    from nvidia_transcribe.refinement import preserve_source_utterances
    from nvidia_transcribe.review_uncertainty import bind_review_uncertainty
    from nvidia_transcribe.translation import TranslationConfig,translate_utterances
    from nvidia_transcribe.presentation import observe_media
    from scripts.qualify_practical_review import admitted
    start=time.monotonic()
    directory.mkdir(mode=0o700)
    q.require(start-campaign_start<PREP["max_total_s"],"Preparation deadline")
    binding={k:resources[k].fingerprint() for k in ("asr","primary_translation","fallback_translation")}
    q.write_new(directory/"preparation-intent.json",{"media_sha256":s["media_sha256"],
        "duration_s":s["duration_s"],"language":s["language"],"audio_stream":s["audio_stream"],
        "resources":binding,"state":"RESERVED_NO_REPLAY"})
    lifecycle=q.ModelLifecycle()
    before=gpu_observation()
    result=process_moss_media(s["media"],output_dir=directory/"asr",resource=resources["asr"],
            lifecycle=lifecycle,source_language=s["language"],audio_stream_index=s["audio_stream"],resume=False)
    contract=result["contract"]
    validate_moss_contract(contract,media_path=s["media"],source_language=s["language"])
    q.require(result["resume"]=="computed" and contract["source"]["content_sha256"]==s["media_sha256"]
              and 0<contract["native_dialogue"]["decoded_duration_s"]<=PREP["max_duration_s"],
              "Fresh native source identity")
    q.require(0<len(contract["utterances"])<=PREP["max_occurrences"],"Fresh occurrence bound")
    after=gpu_observation()
    q.write_new(directory/"asr-terminal.json",{"state":"SETTLED","before_gpu":before,"after_gpu":after,"recording_sha256":q.sha_file(result["contract_path"]),
        "manifest_sha256":q.sha_file(result["manifest_path"]),
        "native_generation_sha256":q.sha_file(result["native_generation_path"]),
        "wall_s":result["total_wall_time_s"]})
    q.require(set(after["compute_pids"])<=set(before["compute_pids"]),
              "New compute context after synchronous ASR; release needs adjudication")
    q.require(time.monotonic()-start<PREP["max_per_recording_s"] and
              time.monotonic()-campaign_start<PREP["max_total_s"],"Preparation deadline before MT")
    rows,refinement=preserve_source_utterances(contract["utterances"])
    rows=bind_review_uncertainty(rows,contract.get("source_quality"))
    mt_path=directory/"translation.checkpoint.json"
    q.write_new(directory/"mt-intent.json",{"recording_sha256":q.sha_file(result["contract_path"]),
                                          "connected_hypotheses":True})
    rows,translation=translate_utterances(rows,source_language=s["language"],
         config=TranslationConfig(backend="specialist",target_language="en",style="natural",
             connected_hypotheses=True,resource_fingerprint=binding["primary_translation"]),
         lifecycle=lifecycle,specialist_resources=resources,checkpoint_path=mt_path,resume=False)
    q.require(all(a["id"]==b["id"] and all(a.get(k)==b.get(k) for k in
                 ("source_text","source_start","source_end","speaker_id"))
                 for a,b in zip(contract["utterances"],rows,strict=True)),"Preparation owner drift")
    batches=translation["batches"]
    q.require(translation["cache_hits"]==0 and [b["adapter"] for b in batches] in
              (["hy_mt3_worker"],["hy_mt3_worker","plamo_worker"])
              and all(b["gpu_restored"] is True for b in batches),"Fresh MT release/batches")
    final={**contract,"utterances":rows,"refinement":refinement,"translation":translation,
           "target_language":"en","translation_review":{"status":"disabled"}}
    cp=directory/"translated.contract.json"; q.write_new(cp,final)
    final,mt=admitted({"contract":str(cp),"contract_sha256":q.sha_file(cp),
        "checkpoint":str(mt_path),"checkpoint_sha256":q.sha_file(mt_path),"language":s["language"],
        "media":s["media"],"media_sha256":s["media_sha256"],"parent_media_sha256":s["media_sha256"],
        "lineage":"original_recording"})
    rows=q.primary_rows(final); targets=q.spread_groups(rows)
    observations=observe_media(s["media"],final["source"])
    obs=directory/"presentation.observations.json"; q.write_new(obs,observations)
    final_gpu=gpu_observation()
    q.require(set(final_gpu["compute_pids"])<=set(before["compute_pids"]),
              "New compute context after specialist preparation; release needs adjudication")
    release=q.lifecycle_projection(lifecycle.selected_stages)
    q.require(all(x.get("gpu_restored") is True and x.get("stage_completed") is True for x in release),
              "Preparation owned release")
    q.write_new(directory/"preparation-terminal.json",{"state":"PREPARED","source_sha256":q.sha_file(result["contract_path"]),
        "asr_manifest_sha256":q.sha_file(result["manifest_path"]),
        "native_generation_sha256":q.sha_file(result["native_generation_path"]),
        "mt_inventory_sha256":q.digest(mt),"batches":batches,"review_calls":0,
        "lifecycle":release,"before_gpu":before,"after_gpu":final_gpu,"elapsed_s":time.monotonic()-start})
    q.require(time.monotonic()-start<=PREP["max_per_recording_s"] and
              time.monotonic()-campaign_start<=PREP["max_total_s"],"Preparation measured elapsed bound")
    final={**final,"utterances":rows}; final.pop("translation_review",None)
    return {"contract":final,"rows":rows,"targets":targets,"media":s["media"],"media_sha256":s["media_sha256"],
        "language":s["language"],"observations":observations,"render_config":asdict(q.SubtitleConfig()),
        "commitments":{k:{"path":str(p),"sha256":q.sha_file(p)} for k,p in
                       (("selected",cp),("mt_checkpoint",mt_path),("presentation",obs))}}


def job_list(original,natural):
    jobs=[("original",original,None,"original")]
    if natural:
        q.require(len(natural)==2,"Natural pair count")
        for i,c in enumerate(natural,1):
            modes=[("control",0),("candidate",None)]
            if i==2: modes.reverse()
            jobs.extend((f"natural-{i}-{mode}",c,limit,"natural") for mode,limit in modes)
    return jobs


def execute(args):
    root=Path(args.root); private=root/"private"; public=root/"public"
    freeze=q.read(public/"freeze.json"); plan=q.stable_read(private/"plan.json",freeze["plan_sha256"])
    q.require(plan["schema"]==freeze["schema"]==SCHEMA and plan["source"]==freeze["source"]==q.source(args.head)
              and plan["limits"]==freeze["limits"]==LIMITS and plan["gates"]==freeze["gates"]==GATES
              and plan["prep"]==freeze["prep"]==PREP,"Exact frozen campaign admission")
    q.require(not (public/"campaign-intent.json").exists(),"Campaign reserved: no replay")
    check_inputs(plan)
    registry=q.load_model_resources()
    resource=registry.resolve("translation_review",require_local_paths=True)
    q.require(resource.adapter=="ninfer_qwen4" and resource.fingerprint()==q.FINGERPRINT,"Review resource drift")
    runtime=q.observe_runtime(resource,private/"runtime.json")
    q.require(runtime["identity"]==q.RUNTIME and runtime["declared_context_limit"]==262144,"Review runtime drift")
    acoustic=registry.resolve("asr",require_local_paths=True)
    prep_resources={k:registry.resolve(k,require_local_paths=True) for k in
                    ("asr","primary_translation","fallback_translation","translation_review")}
    q.write_new(public/"campaign-intent.json",{"plan_sha256":freeze["plan_sha256"],"source":args.head,
        "runtime_identity":q.RUNTIME,"state":"RESERVED_NO_REPLAY"})
    results=[]; jobs=[]; natural=[]; error=None; ledger=q.Ledger(LIMITS)
    planned=["original"] + (["natural-1-control","natural-1-candidate","natural-2-candidate","natural-2-control"] if plan["natural"] else [])
    try:
        # Preserve the original result before undertaking independent natural preparation.
        jobs=job_list(plan["original"],[])
        result=q.canonical_run(private,plan["original"],"original",None,"original",
                               resource,acoustic,runtime,ledger)
        results.append(result); q.write_new(public/"original.json",result)
        start=time.monotonic()
        for i,s in enumerate(plan["natural"],1):
            if s["kind"]=="retained": c=s["cohort"]
            else:
                c=prepare_fresh(s,private/f"natural-preparation-{i}",prep_resources,start)
            natural.append(c)
        q.write_new(private/"natural-frozen.json",natural)
        q.write_new(public/"natural-freeze.json",{"natural_state":"ADMITTED" if natural else "UNAVAILABLE",
            "owner_counts":[12 for c in natural],"target_rows":[len(c["targets"]) for c in natural],
            "private_sha256":q.sha_file(private/"natural-frozen.json"),"state":"FROZEN_BEFORE_REVIEW"})
        check_inputs(plan)
        jobs=job_list(plan["original"],natural)
        for label,c,limit,stratum in jobs[1:]:
            result=q.canonical_run(private,c,label,limit,stratum,resource,acoustic,runtime,ledger)
            results.append(result); q.write_new(public/(label+".json"),result)
    except BaseException as exc:
        error=type(exc).__name__
        raise
    finally:
        preserved=False
        try:
            check_inputs(plan)
            for c in natural:
                for v in c["commitments"].values():
                    q.require(q.sha_file(v["path"])==v["sha256"],"Natural preparation drift")
            preserved=True
        finally:
            q.write_new(public/"terminal.json",{"state":"CENTRAL_ASSESSMENT_REQUIRED"
                if error is None and preserved and len(results)==5 and not ledger.stopped and
                all(r["state"]=="CENTRAL_ASSESSMENT_REQUIRED" for r in results) else "FAILED_OR_PARTIAL",
                "natural_state":"ADMITTED" if len(natural)==2 else "UNAVAILABLE",
                "error_type":error,"input_preserved":preserved,"completed":[r["label"] for r in results],
                "uncompleted":[label for label in planned if label not in {r["label"] for r in results}],
                "accounting":ledger.report(),"plan_sha256":freeze["plan_sha256"],
                "semantic_disposition":"CENTRAL_ASSESSMENT_REQUIRED"})


def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="action",required=True)
    p=sub.add_parser("prepare")
    for key in ("head","root","previous","slice6","inventory"): p.add_argument("--"+key,required=True)
    for key in ("diagnostic","original-job","media"): p.add_argument("--"+key)
    p=sub.add_parser("execute")
    for key in ("head","root"): p.add_argument("--"+key,required=True)
    p=sub.add_parser("pack"); p.add_argument("--root",required=True)
    args=parser.parse_args()
    {"prepare":prepare,"execute":execute,"pack":q.pack}[args.action](args)


if __name__=="__main__":
    main()

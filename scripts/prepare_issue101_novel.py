"""One-use source/MT preparation for the frozen #101 natural shortlist.

No semantic review or new visual/acoustic model inference. Host paths are
private inputs, authenticated against the original admission archive.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import time
from unittest.mock import patch

from nvidia_transcribe import connected_units, specialist_translation
from nvidia_transcribe.media import probe_media
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.moss_recording import (ADAPTER as MOSS_ADAPTER, process_moss_media,
    validate_moss_contract, _token_budget)
from nvidia_transcribe.presentation import observe_media, admit_observations
from nvidia_transcribe.refinement import load_glossary, preserve_source_utterances
from nvidia_transcribe.resource_lifecycle import ModelLifecycle
from nvidia_transcribe.review_uncertainty import bind_review_uncertainty
from nvidia_transcribe.subtitles import SubtitleConfig, render_subtitles
from nvidia_transcribe.translation import TranslationConfig, translate_utterances
from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances
from scripts import qualify_issue101_novel as trial
from scripts.qualify_issue101_retained import checkout
from scripts.reference_qc import read, require, sha_file, write_new
from scripts.semantic_evidence import admit_source, mt_inventory

ARCHIVE_SHA="cbd67cafc02c5c1cf4c648f12c693af4f0792d8b5a9b00d8f6f9d4c87733e44d"
MANIFEST_SHA="3560ee7dfeb6f112cfe88dc693a52447f615380f1268706c2a2ecf32ff14ea10"
EXPOSURE_SHA="81577aa70dd5bbdb3abcf643829734189f18c8e6d3248b9d48695aefdabc6c2d"
SHORTLIST_SHA="d4073990fdbed99bfbd9bf9e14eccbb77b084768f6f22e51b56a3acefff8d6e3"
SCHEMA="nemovox-101-source-preparation/v1"
SLOTS=("parent-zh-01","parent-ja-01","parent-fr-01")
LIMITS={"clips":3,"requested_seconds":270,"max_clip_seconds":120,
        "asr_attempts":3,"asr_output_cap":12288,"mt_batches":6,
        "mt_row_attempts":720,"rows_per_clip":80,"new_dispatch_elapsed_s":1800}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def admit_archive(path):
    raw=Path(path).read_bytes()
    require(len(raw)==10095 and sha(raw)==ARCHIVE_SHA,"Admission archive identity")
    with tarfile.open(fileobj=io.BytesIO(raw),mode="r:gz") as t:
        members=t.getmembers()
        require(len(members)==11 and len({m.name for m in members})==11 and
                all(m.isfile() and not PurePosixPath(m.name).is_absolute() and
                    ".." not in PurePosixPath(m.name).parts for m in members),
                "Unsafe admission archive")
        files={m.name:t.extractfile(m).read() for m in members}
    require(sha(files["manifest.json"])==MANIFEST_SHA,"Admission manifest identity")
    manifest=json.loads(files["manifest.json"])
    entries=manifest["files"]
    require(len(entries)==10 and {v["path"] for v in entries}==set(files)-{"manifest.json"}
            and all(len(files[v["path"]])==v["bytes"] and sha(files[v["path"]])==v["sha256"]
                    for v in entries),"Admission payload commitments")
    return {k:json.loads(v) for k,v in files.items()}


def choose(parents,exposure):
    require(len(parents)==6 and len({p["family_sha256"] for p in parents})==6
            and len({p["parent_media_sha256"] for p in parents})==6,
            "Frozen independent parent inventory")
    excluded_media=trial.EXPOSED_MEDIA|set(exposure["media_sha256s"])
    excluded_families=trial.EXPOSED_FAMILIES|set(exposure["family_sha256s"])
    require(all(p["parent_media_sha256"] not in excluded_media and
                p["family_sha256"] not in excluded_families and
                p["exposure_status"]=="unseen_independently_screened" for p in parents),
            "Exposed parent or family")
    ordered=sorted(parents,key=lambda p:trial.rank(p["family_sha256"],p["parent_media_sha256"]))
    selected=ordered[:3]
    require(tuple(p["slot_id"] for p in selected)==SLOTS and
            {p["source_language"] for p in selected}=={"ja","zh","fr"},
            "Prospectively selected slots changed")
    return selected


def probe(path):
    return json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams",
        "-show_format","-of","json",str(path)],timeout=30))


def parent_preflight(item,mapping):
    path=Path(mapping["path"]).resolve(strict=True)
    require(path.is_file() and path.stat().st_size==item["parent_size_bytes"] and
            sha_file(path)==item["parent_media_sha256"] and
            trial.family_id(mapping["source_family"])==item["family_sha256"],
            "Original parent bytes/family mismatch")
    doc=probe(path)
    spec=item["audio_stream_eligibility"]
    matching=[s for s in doc["streams"] if s["index"]==spec["stream_index"]]
    require(len(matching)==1,"Selected parent stream unavailable")
    s=matching[0]
    require(s["codec_type"]=="audio" and s["codec_name"]==spec["codec_name"]
            and s["channels"]==spec["channels"] and s["sample_rate"]==spec["sample_rate"]
            and s.get("tags",{}).get("language")==spec["language_tag"]
            and float(doc["format"]["duration"])>=290,
            "Parent stream or duration drift")
    window=item["proposed_clip_window_s"]
    require(window["requested_start_s"]==200 and window["requested_duration_s"]==90,
            "Frozen clip window changed")
    return path


def clip_parent(item,path,directory):
    media=directory/"clip.mkv"
    argv=["ffmpeg","-nostdin","-v","error","-n","-ss","200","-i",str(path),
          "-t","90","-map","0:V:0","-map",f'0:{item["audio_stream_eligibility"]["stream_index"]}',
          "-c","copy","-sn","-dn","-map_metadata","-1","-map_chapters","-1",
          "-avoid_negative_ts","make_zero",str(media)]
    write_new(directory/"clip-intent.json",{"argv":argv,"parent_sha256":item["parent_media_sha256"]})
    subprocess.run(argv,check=True,timeout=300)
    d=probe(media)
    audio=[s for s in d["streams"] if s["codec_type"]=="audio"]
    require(len(audio)==1 and audio[0]["codec_name"]==item["audio_stream_eligibility"]["codec_name"]
            and audio[0]["channels"]==item["audio_stream_eligibility"]["channels"]
            and audio[0]["sample_rate"]==item["audio_stream_eligibility"]["sample_rate"]
            and len([s for s in d["streams"] if s["codec_type"]=="video"])==1,
            "Clip stream mapping mismatch")
    info=probe_media(media,audio_stream_index=0)
    require(45<=info.duration_s<=LIMITS["max_clip_seconds"],"Clip duration outside frozen bound")
    require(sha_file(path)==item["parent_media_sha256"],"Parent changed during copy")
    clip_sha=sha_file(media)
    lineage={"kind":"excerpt","parent_media_sha256":item["parent_media_sha256"],
        "family_sha256":item["family_sha256"],"media_sha256":clip_sha,
        "requested_start_s":200,"requested_duration_s":90,
        "basis":"Exact parent hash and explicit container-index audio stream; stream-copy requested seek, not independently measured parent PTS",
        "actual_clip_duration_s":info.duration_s,"parent_audio_container_index":item["audio_stream_eligibility"]["stream_index"],
        "clip_audio_ordinal":0,"probe_sha256":trial.digest(d)}
    write_new(directory/"clip-probe.json",d)
    write_new(directory/"lineage.json",lineage)
    return media,lineage


class Budget:
    def __init__(self):
        self.started=time.monotonic()
        self.asr=0
        self.mt=0
        self.rows=0
        self.asr_cap=0

    def before(self):
        require(time.monotonic()-self.started<LIMITS["new_dispatch_elapsed_s"],
                "No new dispatch after preparation elapsed boundary")

    def asr_admit(self,duration):
        self.before()
        cap=_token_budget(duration)
        require(self.asr<LIMITS["asr_attempts"] and
                self.asr_cap+cap<=LIMITS["asr_output_cap"],"ASR reservation ceiling")
        self.asr+=1
        self.asr_cap+=cap

    def mt_admit(self,count):
        self.before()
        require(type(count) is int and 1<=count<=120 and self.mt<LIMITS["mt_batches"]
                and self.rows+count<=LIMITS["mt_row_attempts"],"MT reservation ceiling")
        self.mt+=1
        self.rows+=count

    def report(self):
        return {"asr_reserved":self.asr,"asr_output_cap_reserved":self.asr_cap,
                "mt_batches_reserved":self.mt,"mt_row_attempts_reserved":self.rows,
                "elapsed_s":time.monotonic()-self.started}


def resources(registry):
    return {role:registry.resolve(role,require_local_paths=True)
            for role in ("asr","primary_translation","fallback_translation")}


def resource_bindings(r):
    require(r["asr"].adapter==MOSS_ADAPTER,"Unexpected ASR adapter")
    require(r["primary_translation"].adapter=="hy_mt3_worker" and
            r["fallback_translation"].adapter=="plamo_worker","Unexpected MT adapters")
    return {k:{"fingerprint":v.fingerprint(),"worker_sha256":sha_file(v.worker_python),
               **({"manifest_sha256":sha_file(v.manifest_path)} if k!="asr" else {})}
            for k,v in r.items()}


def require_batch_sequence(resource, resources, count):
    require(count in (0,1) and resource is resources["primary_translation" if count==0 else "fallback_translation"],
            "Unexpected specialist batch sequence")


def prepare_one(item,mapping,media,lineage,directory,r,guard,budget):
    lang=item["source_language"]
    life=ModelLifecycle()
    guard()
    budget.asr_admit(lineage["actual_clip_duration_s"])
    write_new(directory/"asr-intent.json",{"media_sha256":lineage["media_sha256"],
              "source_language":lang,"audio_stream_index":0,"budget":budget.report()})
    result=process_moss_media(media,output_dir=directory/"asr",resource=r["asr"],
                lifecycle=life,source_language=lang,audio_stream_index=0,resume=False)
    c=result["contract"]
    validate_moss_contract(c,media_path=media,source_language=lang)
    duration=c["native_dialogue"]["decoded_duration_s"]
    require(result["resume"]=="computed" and 45<=duration<=120 and
            _token_budget(duration)==_token_budget(lineage["actual_clip_duration_s"]) and
            c["source"]["content_sha256"]==lineage["media_sha256"] and
            2<=len(c["utterances"])<=LIMITS["rows_per_clip"],"Native recording admission")
    write_new(directory/"asr-receipt.json",{"recording_sha256":sha_file(result["contract_path"]),
              "manifest_sha256":sha_file(result["manifest_path"]),
              "generation_sha256":sha_file(result["native_generation_path"]),
              "decoded_duration_s":duration,"rows":len(c["utterances"]),
              "wall_s":result["total_wall_time_s"],"resume":result["resume"]})
    rows,refinement=preserve_source_utterances(c["utterances"])
    rows=bind_review_uncertainty(rows,c.get("source_quality"))
    require(len(rows)+len(connected_units.nominate(rows))<=120,"MT row ceiling")
    gl=load_glossary(None)
    original=specialist_translation.run_mt
    receipts=[]
    def bounded(resource,items,lifecycle):
        guard()
        require_batch_sequence(resource,r,len(receipts))
        budget.mt_admit(len(items))
        prefix=directory/f"mt-{len(receipts)+1}"
        write_new(prefix.with_suffix(".intent.json"),{"adapter":resource.adapter,
            "row_count":len(items),"items_sha256":trial.digest(items),"budget":budget.report()})
        native,batch=original(resource,items,lifecycle)
        require(batch["gpu_restored"] is True,"Specialist release not verified")
        write_new(prefix.with_suffix(".terminal.json"),{"batch_sha256":trial.digest(batch),
            "row_count":len(native),"adapter":resource.adapter,"gpu_restored":True})
        receipts.append(batch)
        return native,batch
    mt_path=directory/"translation.checkpoint.json"
    with patch.object(specialist_translation,"run_mt",bounded):
        rows,summary=translate_utterances(rows,source_language=lang,
            config=TranslationConfig(backend="specialist",target_language="en",style="natural",
                connected_hypotheses=True,resource_fingerprint=r["primary_translation"].fingerprint()),
            glossary=gl,lifecycle=life,specialist_resources=r,checkpoint_path=mt_path,resume=False)
    rows=bind_review_uncertainty(rows,c.get("source_quality"))
    rows,review=review_translated_utterances(rows,source_language=lang,
                config=TranslationReviewConfig(profile="off"),glossary=gl)
    require(review["status"]=="disabled" and not life.selected_stages and summary["cache_hits"]==0
            and len(summary["batches"])==len(receipts) in (1,2),"Unexpected preparation work")
    require(all(all(a.get(k)==b.get(k) for k in ("id","source_text","source_start","source_end","speaker_id"))
                for a,b in zip(c["utterances"],rows,strict=True)),"Source ownership changed")
    final={**c,"utterances":rows,"refinement":refinement,"translation":summary,
           "translation_review":review,"target_language":"en"}
    cp=directory/"translated.contract.json"
    write_new(cp,final)
    inv=mt_inventory(final,read(mt_path))
    require(inv["state"]=="validated_with_checkpoint","MT inventory not authenticated")
    obs=observe_media(media,c["source"])
    require(admit_observations(obs,c["source"]) is not None,"Presentation identity")
    obs_path=directory/"presentation.observations.json"
    write_new(obs_path,obs)
    rc=SubtitleConfig(ass_layout="auto")
    rendered=render_subtitles(final,output_dir=directory/"render",episode_stem="preparation",
        config=rc,formats=("ass","srt"),presentation_observations=obs,require_reconciled_delivery=True)
    require(not rendered["no_renderable_dialogue"],"No baseline physical delivery")
    meta=directory/"subtitles.metadata.json"
    write_new(meta,{"render_config":asdict(rc),"presentation":{"observations_sha256":sha_file(obs_path)},
        "files":rendered["outputs"],"subtitles":rendered["stats"],
        "cue_lineage":rendered.get("cue_lineage",[]),"srt_cue_lineage":rendered.get("srt_cue_lineage",[])})
    write_new(directory/"mt-receipt.json",{"checkpoint_sha256":sha_file(mt_path),
        "contract_sha256":sha_file(cp),"inventory_sha256":trial.digest(inv),
        "attempt_counts":inv["attempt_counts"],"batches":summary["batches"],
        "review_status":review["status"],"connected_candidate_count":summary["connected_candidate_count"]})
    return {"exposure_status":item["exposure_status"],"exposure_basis":item["exposure_basis"],
        "source_family":mapping["source_family"],"media":str(media),"media_sha256":lineage["media_sha256"],
        "parent_media":mapping["path"],"parent_media_sha256":item["parent_media_sha256"],
        "lineage":str(directory/"lineage.json"),"lineage_sha256":sha_file(directory/"lineage.json"),
        "contract":str(cp),"contract_sha256":sha_file(cp),"mt_checkpoint":str(mt_path),
        "mt_checkpoint_sha256":sha_file(mt_path),"metadata":str(meta),"metadata_sha256":sha_file(meta),
        "observations":str(obs_path),"observations_sha256":sha_file(obs_path),
        "glossary":None,"glossary_digest":gl.digest()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("archive","raw-shortlist","exposure","mapping","registry","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--commit",required=True)
    p.add_argument("--confirm-source-preparation",action="store_true")
    args=p.parse_args()
    os.umask(0o077)
    require(args.confirm_source_preparation,"Separate explicit preparation authority required")
    root=Path.cwd()
    tree=checkout(root,args.commit)
    admit_source(root,args.commit)
    data=admit_archive(args.archive)
    require(sha_file(args.raw_shortlist)==SHORTLIST_SHA and sha_file(args.exposure)==EXPOSURE_SHA,
            "Original private input commitments")
    exposure=read(args.exposure)
    screened=data["exposure_inventory.screened.json"]["exposure_inventory"]
    require(all(exposure[k]==screened[k] for k in ("media_sha256s","family_sha256s","coverage_attested")),
            "Exposure projection mismatch")
    selected=choose(data["unused_parent_shortlist.screened.json"]["parents"],exposure)
    mapping=read(args.mapping)
    require(set(mapping)==set(SLOTS) and all(set(m)=={"path","source_family"} for m in mapping.values()),
            "Exact selected slot mapping required")
    paths=[parent_preflight(item,mapping[item["slot_id"]]) for item in selected]
    registry_sha=sha_file(args.registry)
    r=resources(load_model_resources(args.registry))
    bindings=resource_bindings(r)
    def guard():
        require(sha_file(args.registry)==registry_sha and resource_bindings(r)==bindings,
                "Registry or worker binding drift")
    out=trial.safe_root(args.output)
    budget=Budget()
    write_new(out/"preparation-plan.json",{"schema":SCHEMA,"commit":args.commit,"tree":tree,
        "archive_sha256":ARCHIVE_SHA,"exposure_sha256":EXPOSURE_SHA,
        "slots":selected,"mapping_sha256":sha_file(args.mapping),"limits":LIMITS,
        "registry_sha256":registry_sha,"bindings":bindings})
    items=[]
    status="blocked"
    try:
        clips=[]
        # All CPU-only media admission completes before any model dispatch.
        for item,path in zip(selected,paths,strict=True):
            directory=trial.private_dir(out/item["slot_id"])
            media,lineage=clip_parent(item,path,directory)
            clips.append((item,media,lineage,directory))
        require(len({v[2]["media_sha256"] for v in clips})==3,"Duplicate clip")
        for item,media,lineage,directory in clips:
            spec=prepare_one(item,mapping[item["slot_id"]],media,lineage,directory,r,guard,budget)
            trial.admit_case(spec,trial.EXPOSED_MEDIA|set(exposure["media_sha256s"]),
                                  trial.EXPOSED_FAMILIES|set(exposure["family_sha256s"]))
            items.append(spec)
            write_new(directory/"admitted-spec.json",spec)
        guard()
        require(checkout(root,args.commit)==tree,"Final source drift")
        inv_path=out/"inventory.json"
        write_new(inv_path,{"schema":trial.SCHEMA,"exposure_inventory":str(args.exposure.resolve()),
            "exposure_inventory_sha256":EXPOSURE_SHA,"items":items})
        plan=trial.freeze(root,args.commit,inv_path)
        require(plan["status"]=="prepared","Incomplete fixed cohort")
        plan_dir=trial.private_dir(out/"plan")
        write_new(plan_dir/"plan.json",plan)
        write_new(plan_dir/"source-only.json",{"schema":trial.SCHEMA,
            "plan_sha256":sha_file(plan_dir/"plan.json"),"status":plan["status"],
            "cases":[{k:c[k] for k in ("family_sha256","language","source_sha256","source_rows","pair","duration_s")}
                     for c in plan["cases"]]})
        status="prepared"
    finally:
        write_new(out/"preparation-result.json",{"schema":SCHEMA,"status":status,
            "source_commit":args.commit,"source_tree":tree,"registry_sha256":registry_sha,
            "budget":budget.report(),"admitted_slots":[v["parent_media_sha256"] for v in items],
            "live_review_authorized":False,"native_review_calls":0})


if __name__=="__main__":
    main()

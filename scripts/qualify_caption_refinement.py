"""Issue 81 refinement qualification: retain original evidence, no blind replay.

Only the existing CLI/Studio paths perform inference. The archived stage
receipts are immutable inputs; relocated supplementary caches are explicitly
derived from the original raw generation and revalidated by production.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import time

from nvidia_transcribe import source_captions as captions, source_recovery as policy
from nvidia_transcribe import moss_recording as moss
from nvidia_transcribe.caption_context import static_context
from nvidia_transcribe.media import probe_media, visual_stream_index
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.qwen4_runtime import Qwen4Snapshot
from nvidia_transcribe.specialist_translation import direction
from scripts import qualify_caption_source as q

ARCHIVE_SHA="c067bfede17ab9a3ed0cf469fad709e9edc646801426e5a3cad06939d682bf72"
MANIFEST_SHA="2053cb35f4ed4f23f50a93f13e90c96e739aa82713f850e924368905e41dc318"
OLD_HEAD="7b65818183ab5a91922b5b457cf62bfd21b6eb6f"
ROLES=("exposed","novel_caption","novel_no_caption")
HOLDOUT="heldout_caption"
ARM_ORDER=(("novel_no_caption","auto"),("exposed","multimodal"),
           ("novel_caption","multimodal"),("novel_no_caption","multimodal"),
           (HOLDOUT,"auto"),(HOLDOUT,"multimodal"))
HEX=re.compile(r"[0-9a-f]{64}\Z")
RUN_ID=re.compile(r"[0-9a-f]{32}\Z")
CROP_ID=re.compile(r"crop-[0-9a-f]{16}\Z")
require=q.require
read=q.read
save=q.save
sha=q.sha


def authenticate_extract(archive, dest):
    require(sha(archive)==ARCHIVE_SHA,"Slice-2 archive identity mismatch")
    dest.mkdir(mode=0o700,exist_ok=False)
    with tarfile.open(archive,"r:gz") as archive_file:
        members=archive_file.getmembers()
        names=[m.name for m in members]
        require(len(names)==len(set(names))==523 and all(m.isfile() for m in members),
                "Invalid retained archive inventory")
        raw=archive_file.extractfile("manifest.json").read()
        require(hashlib.sha256(raw).hexdigest()==MANIFEST_SHA,"Slice-2 manifest identity mismatch")
        manifest=json.loads(raw)
        expected={m["path"]:m for m in manifest["members"]}
        require(len(expected)==522 and set(expected)|{"manifest.json"}==set(names),
                "Slice-2 payload inventory mismatch")
        for member in members:
            path=PurePosixPath(member.name)
            require(not path.is_absolute() and ".." not in path.parts
                    and str(path)==member.name and bool(path.parts),"Unsafe retained member path")
            data=archive_file.extractfile(member).read()
            if member.name!="manifest.json":
                record=expected[member.name]
                require(len(data)==record["bytes"] and hashlib.sha256(data).hexdigest()==record["sha256"],
                        "Retained payload identity mismatch")
            target=dest.joinpath(*path.parts)
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open("xb") as f:
                f.write(data)
    return {"archive_sha256":ARCHIVE_SHA,"manifest_sha256":MANIFEST_SHA,
            "payload_count":len(expected),"execution_head":OLD_HEAD}


def old_output(retained, role, mode):
    arm=retained/"qualification"/role/mode
    candidates=[p for p in [arm/"output",*sorted((arm/"jobs").glob("*/output"))]
                if (p/"translated.contract.json").is_file()]
    require(len(candidates)==1,"Completed retained output inventory")
    result=read(arm/"result.json")
    require(sha(candidates[0]/"translated.contract.json")==result["translated_sha256"],
            "Retained translated contract mismatch")
    return candidates[0],result


def native_input(retained, frozen, role):
    item=frozen["items"][role]
    specimen=retained/"qualification"/role
    path=Path(item["contract"]) if role=="exposed" else specimen/"native"/"recording.contract.json"
    expected=read(specimen/"native-binding.json")["contract_sha256"]
    require(path.is_file() and sha(path)==expected,"Frozen native contract identity mismatch")
    native=read(path)
    moss.validate_moss_contract(native,source_language=item["language"])
    require(native["source"]["content_sha256"]==item["media_sha256"],"Frozen native media mismatch")
    return path,native


def candidate_projection(native, retained_doc, cases, speech, overlaps, advice):
    # Reproject original observations, not a current-version caption document.
    # An old document is not a current cache or new inference receipt.
    body=retained_doc["body"]
    require(captions.digest(body)==retained_doc["sha256"],"Retained caption document digest")
    projection=captions.project(native,body["records"],body["binding"]["stream"])
    candidates=projection["candidates"]
    rows,decisions=policy.reconcile(native,cases,speech,overlaps,caption_candidates=candidates)
    rows,voice=policy.apply_voice_advice(native,rows,advice)
    decisions.extend(voice)
    rows,lexical=captions.lexical_corrections(native,rows,decisions,cases,speech,candidates)
    decisions.extend(lexical)
    rows=captions.bind_rows(rows,candidates,cases)
    return projection,rows,decisions


def offline(retained, prior_archive, old, root):
    inventory,_,records=q.prior(prior_archive)
    _,native=native_input(retained,old,"exposed")
    save(root/"slice1-reprojection.json",captions.project(
        native,records,old["items"]["exposed"]["video_stream_index"]))
    report={"roles":{},"new_model_calls":0,"new_full_asr":0}
    incomplete=0
    retained_alternatives=0
    for role in ROLES:
        native_path,native=native_input(retained,old,role)
        out,_=old_output(retained,role,"multimodal")
        canonical=read(out/"canonical-source.contract.json")
        ledger=canonical["source_interpretation"]
        require(ledger["native_utterances"]==native["utterances"],"Retained native ledger mismatch")
        acquisition=ledger["acquisition"]
        doc=acquisition["caption_document"]
        cases=acquisition["caption_case_observations"]
        require(policy.digest(cases)==acquisition["case_observations_sha256"],
                "Retained acoustic case digest mismatch")
        speech=acquisition["caption_speech_intervals"]
        overlaps=acquisition["overlap_intervals"]
        projection,rows,decisions=candidate_projection(
            native,doc,cases,speech,overlaps,acquisition["voice_advice"])
        require(decisions==ledger["decisions"],"Offline refinement unexpectedly changes canonical decisions")
        old_candidates=doc["body"]["projection"]["candidates"]
        by_points={captions.digest(c["points"]):c for c in projection["candidates"]}
        old_rows={r["id"]:r for r in native["utterances"]}
        mt=captions.mt_alternatives(rows)
        mt_ids={binding["candidate_id"] for _,_,binding in mt}
        changes=[]
        for previous in old_candidates:
            current=by_points.get(captions.digest(previous["points"]))
            require(current is not None,"Refinement lost a retained literal cluster")
            if previous["kind"]=="lexical_alternative" and len(previous["overlapping_native_ids"])==1:
                owner=old_rows[previous["overlapping_native_ids"][0]]
                literal=policy.normalized(previous["literal"])
                text=policy.normalized(owner["source_text"])
                if literal!=text and literal in text:
                    require(current["kind"]=="incomplete_literal" and current["id"] not in mt_ids,
                            "Incomplete literal admitted as competing MT")
                    incomplete+=1
                elif current["kind"]=="lexical_alternative":
                    retained_alternatives+=1
            changes.append({"prior_id":previous["id"],"new_id":current["id"],
                            "before":previous["kind"],"after":current["kind"],
                            "mt_eligible":current["id"] in mt_ids})
        quality=read(out/"source-quality.json")
        presentation=static_context(read(out/"presentation.observations.json"))
        plan=captions.plan_windows(native,quality,presentation)
        ordinary,_=policy.windows(native,quality,overlaps,speech)
        selected,deferred=policy.windows(native,quality,overlaps,speech,
                                        caption_candidates=projection["candidates"])
        ordinary_ids={w["id"] for w in ordinary}
        removed=sorted(ordinary_ids-{w["id"] for w in selected})
        require(len(removed)<=1,"More than one ordinary acoustic crop displaced")
        require(len(selected)<=policy.MAX_WINDOWS and
                sum(w["end_sample"]-w["start_sample"] for w in selected)<=policy.MAX_SECONDS*policy.RATE,
                "Reprojected acoustic budget exceeded")
        save(root/(role+"-offline.json"),{"native_sha256":sha(native_path),"projection":projection,
             "changes":changes,"prior_plan":doc["body"]["binding"]["plan"],"proposed_plan":plan,
             "retained_case_sha256":acquisition["case_observations_sha256"],
             "decisions":decisions,"advisory_mt_bindings":mt,"selected":selected,"deferred":deferred,
             "ordinary_displaced":removed,
             "note":"Reprojection only; proposed windows not acquired by this offline run"})
        report["roles"][role]={"prior_candidates":len(old_candidates),
             "new_kinds":dict(Counter(x["kind"] for x in projection["candidates"])),
             "advisory_requests":len(mt),"ordinary_displaced":len(removed),
             "canonical_decisions":len(decisions)}
    require(incomplete>=1 and retained_alternatives>=1,
            "Frozen positive/fragment discrimination control failed")
    report.update(incomplete_alternatives_withheld=incomplete,
                  retained_distinct_alternatives=retained_alternatives,
                  status="PASS_OFFLINE_DISCRIMINATION")
    save(root/"offline-summary.json",report)
    return inventory,report


def seed_recovery(retained, role, output):
    """Seed only actual acquisition receipts, not old selection or review state."""
    if role==HOLDOUT:
        return
    old_modes=("multimodal",) if role=="novel_no_caption" else ("auto","multimodal")
    dest=output/"source-recovery"
    dest.mkdir(parents=True,exist_ok=True)
    for index,mode in enumerate(old_modes):
        old,_=old_output(retained,role,mode)
        recovery=old/"source-recovery"
        activity=recovery/"speech-activity.raw.json"
        if index==0:
            shutil.copyfile(activity,dest/activity.name)
            save(output/"presentation.observations.json",
                 static_context(read(old/"presentation.observations.json")))
        for run in sorted(recovery.iterdir()):
            if not run.is_dir() or not RUN_ID.fullmatch(run.name):
                continue
            target=dest/f"retained-{index}-{mode}-{run.name}"
            target.mkdir()
            for name in ("inputs.json","overlap.json","independent.json","voice.json"):
                if (run/name).is_file():
                    shutil.copyfile(run/name,target/name)
            for crop in sorted(run.iterdir()):
                if not crop.is_dir() or not CROP_ID.fullmatch(crop.name):
                    continue
                prior=crop/"recognition"
                if not (prior/"manifest.json").is_file():
                    continue
                copied=target/crop.name/"recognition"
                copied.mkdir(parents=True)
                for name in ("manifest.json","recording.contract.json","native-dialogue.raw.json"):
                    shutil.copyfile(prior/name,copied/name)


def seed_supplementary(media_path, kwargs):
    """Relocate an exact cached crop without altering the prior raw response.

    Called only by the qualification wrapper before the unchanged production
    cache validator. The resulting checkpoint is a derived replay input, not
    a claimed new observation. No resource fingerprint is rewritten.
    """
    out=Path(kwargs["output_dir"])
    if (not kwargs.get("supplementary") or not kwargs.get("resume",True)
            or out.name!="recognition" or not CROP_ID.fullmatch(out.parent.name)
            or out.parents[2].name!="source-recovery"
            or any((out/name).exists() for name in
                   ("manifest.json","recording.contract.json","native-dialogue.raw.json"))):
        return None
    root=out.parents[2]
    for prior in sorted(root.glob("retained-*/"+out.parent.name+"/recognition")):
        manifest_path=prior/"manifest.json"
        if not manifest_path.is_file():
            continue
        manifest=read(manifest_path)
        raw_path=prior/"native-dialogue.raw.json"
        cp=prior/"recording.contract.json"
        key=manifest["key"]
        media=probe_media(media_path,audio_stream_index=kwargs.get("audio_stream_index",0))
        source={**media.to_dict(),"content_sha256":sha(media_path)}
        require(key["media_sha256"]==source["content_sha256"],
                "Retained same-role crop bytes changed")
        require(key["observation_policy"]=="nemovox-supplementary-moss/v1"
                and key["stream"]==kwargs.get("audio_stream_index",0)
                and key["language"]==kwargs["source_language"]
                and sha(cp)==manifest["recording_sha256"]
                and sha(raw_path)==manifest["generation_file_sha256"],
                "Retained supplementary checkpoint identity mismatch")
        old=read(cp)
        generation=read(raw_path)
        moss.validate_moss_contract(old,source_language=key["language"],supplementary=True)
        old_source=old["source"]
        require({k:v for k,v in old_source.items() if k!="path"}==
                {k:v for k,v in source.items() if k!="path"},"Retained crop source metadata mismatch")
        expected=moss.build_native_recording(old_source,key["language"],key["resource"],generation,
                    manifest["decoded_duration_s"],manifest["audio_sha256"],supplementary=True)
        require(old==expected,"Retained raw generation does not reproduce observation")
        relocated=moss.build_native_recording(source,key["language"],key["resource"],generation,
                    manifest["decoded_duration_s"],manifest["audio_sha256"],supplementary=True)
        moss.validate_moss_contract(relocated,source_language=key["language"],supplementary=True)
        provenance={"manifest_sha256":sha(manifest_path),"recording_sha256":sha(cp),
                    "generation_file_sha256":sha(raw_path),"source_media_sha256":source["content_sha256"]}
        out.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(raw_path,out/raw_path.name)
        moss._atomic(out/cp.name,moss._encode(relocated))
        moss._atomic(out/manifest_path.name,moss._encode({**manifest,
            "recording_sha256":sha(out/cp.name),"relocated_from":provenance}))
        # process_moss_media still checks current exact runtime/model identity,
        # the current crop bytes, generation and reconstructed contract.
        return provenance
    return None


def freeze(retained, old, inventory, holdout_plan, registry, root):
    require(old["settings"]==q.SETTINGS and sha(registry)==old["registry_sha256"],
            "Frozen settings or registry changed")
    resources=load_model_resources(registry)
    bindings={role:resources.resolve(role).fingerprint() for role in old["bindings"]}
    require(bindings==old["bindings"],"Frozen resource binding changed")
    runtime=Qwen4Snapshot.observe(resources.resolve("translation_review"))
    require(runtime.identity==old["qwen_runtime_identity"],"Frozen Qwen runtime changed")
    items={k:dict(v) for k,v in old["items"].items()}
    require(set(items)==set(ROLES),"Frozen role inventory")
    for role,item in items.items():
        media=Path(item["media"]).resolve(strict=True)
        require(sha(media)==item["media_sha256"],"Frozen original media changed")
        p,native=native_input(retained,old,role)
        moss.validate_moss_contract(native,media_path=media,source_language=item["language"])
        require(sha(p)==read(retained/"qualification"/role/"native-binding.json")["contract_sha256"],
                "Frozen contract changed")
    proposal=read(holdout_plan)
    require(isinstance(proposal,dict) and proposal.get("status") in ("selected","unavailable"),
            "Invalid holdout plan")
    if proposal["status"]=="selected":
        x=proposal["item"]
        require(set(x)=={"media","media_sha256","parent_media_sha256","lineage","language",
                         "audio_stream","selection_reason","exposure_exclusions"},
                "Invalid held-out original fields")
        excluded=set(inventory["exposed_parent_sha256"])
        excluded.update(v["media_sha256"] for v in items.values())
        excluded.update(re.findall(r"[0-9a-f]{64}",json.dumps(read(retained/"cohort.json")["exclusions"])))
        require(isinstance(x["exposure_exclusions"],list) and bool(x["exposure_exclusions"])
                and bool(x["selection_reason"]) and x["lineage"]=="original_recording"
                and x["media_sha256"]==x["parent_media_sha256"]
                and HEX.fullmatch(x["media_sha256"]) and x["media_sha256"] not in excluded,
                "Held-out original exposure or lineage conflict")
        media=Path(x["media"]).resolve(strict=True)
        require(sha(media)==x["media_sha256"],"Held-out original media hash mismatch")
        direction(x["language"],"en")
        info=probe_media(media,audio_stream_index=x["audio_stream"])
        stream=visual_stream_index(media)
        require(stream is not None and 0<info.duration_s<=q.LIMITS["max_media_duration_s"],
                "Held-out caption specimen video/duration")
        items[HOLDOUT]={**x,"role":HOLDOUT,"media":str(media),"duration_s":info.duration_s,
                        "video_stream_index":stream}
    else:
        require(isinstance(proposal.get("reason"),str) and bool(proposal["reason"].strip()),
                "Missing held-out availability explanation")
    frozen={**old,"items":items,"schema":"nemovox-81-refinement-campaign/v1",
            "prior_archive_sha256":ARCHIVE_SHA,"holdout_plan_sha256":sha(holdout_plan),
            "holdout_status":proposal["status"],"started_unix":time.time(),
            "limits":{**q.LIMITS,"fresh_full_asr":1,"max_arms":6},
            "arm_order":[list(x) for x in ARM_ORDER if x[0] in items],
            "retained_controls":[["exposed","auto"],["novel_caption","auto"]]}
    save(root/"frozen.json",frozen)
    return frozen


def compare(root, retained, role, native):
    def arm(mode):
        fresh=root/role/mode/"result.json"
        if fresh.is_file():
            result=read(fresh)
            return read(Path(result["output"])/"translated.contract.json"),result,"new"
        out,result=old_output(retained,role,mode)
        return read(out/"translated.contract.json"),result,"retained_slice2"
    a,b=arm("auto"),arm("multimodal")
    order=(b,a) if role in ("novel_caption",HOLDOUT) else (a,b)
    def project(row):
        return {k:row.get(k) for k in ("id","source_text","speaker_id","source_start","source_end",
             "machine_translated_text","translated_text","translation_status")}
    projected=[{r["id"]:project(r) for r in x[0]["utterances"]} for x in order]
    ids=list(dict.fromkeys([r["id"] for r in native["utterances"]]+list(projected[0])+list(projected[1])))
    save(root/role/"paired-assessment.json",{"role":role,"native":[project(r) for r in native["utterances"]],
         "pairs":[{"id":uid,"A":projected[0].get(uid),"B":projected[1].get(uid)} for uid in ids]})
    save(root/role/"arm-key.json",{"A":"multimodal" if order[0] is b else "auto",
                                    "B":"auto" if order[0] is b else "multimodal"})
    costs={key:{"baseline":a[1][key],"intervention":b[1][key],
                "delta":b[1][key]-a[1][key]}
           for key in ("native_attempts","native_wall_s","native_work_tokens","total_wall_time_s")}
    costs.update(baseline_identity=a[2],intervention_identity=b[2],
                 cache_conditions=("cold_both" if role==HOLDOUT else
                    "seeded_both" if role=="novel_no_caption" else "historical_cold_vs_seeded"),
                 cold_bound_eligible=role==HOLDOUT)
    save(root/role/"cost-comparison.json",costs)


def campaign(args):
    root=args.run_root.resolve()
    root.mkdir(mode=0o700,exist_ok=False)
    retained=root/"retained"
    save(root/"archive-authentication.json",authenticate_extract(args.slice2_archive,retained))
    old=read(retained/"qualification"/"frozen.json")
    status=read(retained/"qualification"/"status.json")
    require(all(status[r].get("multimodal")=="COMPLETE_PENDING_CENTRAL_ADJUDICATION" for r in ROLES)
            and all(status[r].get("auto")=="COMPLETE_PENDING_CENTRAL_ADJUDICATION"
                    for r in ("exposed","novel_caption"))
            and "auto" not in status["novel_no_caption"],"Unexpected prior arm inventory")
    failed=retained/"qualification"/"novel_no_caption"/"auto"
    require(not (failed/"meter.json").exists(),"Missing control had an actual inference meter")
    jobs=list((failed/"jobs").glob("*/job.json"))
    require(len(jobs)==1 and read(jobs[0])["state"]=="cancelled",
            "Prior zero-inference control cancellation not established")
    inventory,_=offline(retained,args.slice1_archive,old,root)
    if args.offline_only:
        return
    require(args.registry is not None and args.holdout_plan is not None,
            "Live refinement requires registry and prospective holdout plan")
    frozen=freeze(retained,old,inventory,args.holdout_plan,args.registry,root)
    outcome={"retained_controls":frozen["retained_controls"],"arms":{}}
    prepared={}
    native={}
    try:
        for role in ROLES:
            path,contract=native_input(retained,old,role)
            native[role]=(path,contract)
            if role!="exposed":
                prepared[role]=path.parent
            (root/role).mkdir()
        for role,mode in ARM_ORDER:
            if role not in frozen["items"]:
                continue
            item=frozen["items"][role]
            require(time.time()-frozen["started_unix"]<q.LIMITS["campaign_admission_s"],
                    "Refinement campaign budget reached")
            if role==HOLDOUT and role not in native:
                specimen=root/role
                specimen.mkdir()
                prepared[role]=specimen/"native"
                q.run_cli(["process-media",item["media"],"--output-dir",str(prepared[role]),
                         "--source-language",item["language"],"--audio-stream",str(item["audio_stream"])],
                        q.env_for(root,args.registry,specimen/"prepare-meter.json","prepare"),
                        specimen/"prepare.log")
                path=prepared[role]/"recording.contract.json"
                native[role]=(path,read(path))
                moss.validate_moss_contract(native[role][1],media_path=item["media"],
                                            source_language=item["language"])
            path,contract=native[role]
            require(len(contract["utterances"])<=q.LIMITS["max_native_rows"],"Native occurrence ceiling")
            native_sha=sha(path)
            arm=root/role/mode
            arm.mkdir()
            save(arm/"intent.json",{"native_sha256":native_sha,"mode":mode,"started":time.time()})
            if role=="exposed":
                output=arm/"output"
                seed_recovery(retained,role,output)
                q.run_cli(["generate-subtitles",item["media"],"--recording-contract",str(path),
                    "--output-dir",str(output),"--source-language",item["language"],
                    "--source-quality",mode,"--translator","specialist","--translation-review","balanced",
                    "--review-evidence","auto","--review-context","bilingual","--review-evidence-per-batch","1",
                    "--style","natural","--target-language","en","--formats","srt,ass"],
                    q.env_for(root,args.registry,arm/"meter.json","refinement"),arm/"execution.log")
            else:
                output=q.studio_arm(root,item,prepared[role],mode,arm,args.registry,
                            seed=lambda dest:seed_recovery(retained,role,dest),phase="refinement")
            require(sha(path)==native_sha and sha(item["media"])==item["media_sha256"],
                    "Frozen source changed during arm")
            q.verify_output(output,contract,mode,arm)
            result=read(arm/"result.json")
            require(result["native_attempts"]<=q.LIMITS["native_attempts_per_arm"]
                    and result["native_wall_s"]<=q.LIMITS["native_wall_s_per_arm"]
                    and result["native_work_tokens"]<=q.LIMITS["native_work_tokens_per_arm"],
                    "Terminal arm native budget exceeded")
            if mode=="multimodal":
                canonical=read(output/"canonical-source.contract.json")
                doc=canonical["source_interpretation"]["acquisition"]["caption_document"]
                attempts=[a for r in doc["body"]["records"]
                          for a in r["observation"].get("model_receipt",{}).get("completion_attempts",[])]
                early={"attempts":len(attempts),"wall_s":sum(a["wall_s"] for a in attempts),
                       "work_tokens":sum(a["uncached_prompt_tokens"]+a["output_tokens"] for a in attempts)}
                save(arm/"early-cost.json",early)
                require(early["attempts"]<=captions.MAX_WINDOWS
                        and early["wall_s"]<=captions.MAX_NATIVE_WALL
                        and early["work_tokens"]<=captions.MAX_WORK,
                        "Terminal early-caption budget exceeded")
            outcome["arms"][role+"/"+mode]="COMPLETE_PENDING_CENTRAL_ADJUDICATION"
            save(root/"status.json",outcome)
            if mode=="multimodal":
                compare(root,retained,role,contract)
        outcome["status"]=("COMPLETE_PENDING_CENTRAL_ADJUDICATION" if HOLDOUT in frozen["items"]
                           else "PARTIAL_BLOCKED_HOLDOUT")
    except BaseException as exc:
        outcome["status"]="PARTIAL_BLOCKED"
        outcome["terminal_error"]={"type":type(exc).__name__,"detail":str(exc),"no_replay":True}
        raise
    finally:
        save(root/"status.json",outcome)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--slice1-archive",type=Path,required=True)
    parser.add_argument("--slice2-archive",type=Path,required=True)
    parser.add_argument("--run-root",type=Path,required=True)
    parser.add_argument("--offline-only",action="store_true")
    parser.add_argument("--registry",type=Path)
    parser.add_argument("--holdout-plan",type=Path)
    args=parser.parse_args()
    for key in ("slice1_archive","slice2_archive","registry","holdout_plan"):
        value=getattr(args,key)
        if value is not None:
            setattr(args,key,value.resolve(strict=True))
    campaign(args)

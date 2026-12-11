"""Frozen issue-81 qualification campaign; never deploys or modifies live Studio jobs.

Only the actual CLI/Studio paths produce model output. Instrument the physical
native attempt boundary for prospective cost admission and receipts, not replies.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import threading
import time

from nvidia_transcribe import source_captions as captions
from nvidia_transcribe.media import probe_media, visual_stream_index, compute_file_sha256
from nvidia_transcribe.moss_recording import validate_moss_contract
from nvidia_transcribe.source_recovery_runtime import validate_interpretation
from nvidia_transcribe.specialist_translation import validate_translated_rows
from nvidia_transcribe.delivery_validation import render_inventory

SLICE1_SHA="483ffa26fcba679d99af1be669dc0c9252162bd664b1bcbd76245768f8eebc7b"
SLICE1_MANIFEST="5150d7cbf9f5af17e670663e6638015864791ae94ee97de0671b9e365694efa2"
ROLES=("exposed","novel_caption","novel_no_caption")
LIMITS={"native_attempts_per_arm":150,"native_wall_s_per_arm":900,
        "native_work_tokens_per_arm":2000000,"elapsed_admission_s_per_arm":3600,
        "campaign_admission_s":14400,"max_native_rows":300,"max_media_duration_s":1800,
        "fresh_full_asr":2,"acoustic_recovery_windows_per_arm":12,
        "acoustic_recovery_seconds_per_arm":180,"supplementary_moss_per_arm":42,
        "supplementary_seconds_per_arm":1080,"max_arms":6}
SETTINGS={"translator":"specialist","target_language":"en","style":"natural",
          "translation_review":"balanced","review_evidence":"auto",
          "review_context":"bilingual","review_evidence_per_batch":1,
          "formats":["srt","ass"]}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return compute_file_sha256(Path(path))


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def save(path, value):
    captions.atomic(path,value)


def prior(archive):
    require(sha(archive)==SLICE1_SHA,"Prior archive identity mismatch")
    with tarfile.open(archive,"r:gz") as t:
        entries=t.getmembers()
        require(all(m.isfile() for m in entries) and len({m.name for m in entries})==len(entries),
                "Unsafe or duplicate archive member")
        raw=t.extractfile("manifest.json").read()
        require(hashlib.sha256(raw).hexdigest()==SLICE1_MANIFEST,"Prior manifest mismatch")
        manifest=json.loads(raw)
        expected={r["path"]:r for r in manifest["members"]}
        require(set(expected)|{"manifest.json"}=={m.name for m in entries},"Prior payload inventory")
        for m in entries:
            if m.name=="manifest.json":
                continue
            data=t.extractfile(m).read()
            require(len(data)==expected[m.name]["bytes"] and hashlib.sha256(data).hexdigest()==expected[m.name]["sha256"],
                    "Prior payload mismatch")
        inv=json.load(t.extractfile("inventory.json"))
        exposed=next(x for x in inv["items"] if x["role"]=="exposed")
        records=[{"window":w,"observation":json.load(t.extractfile(
            f"probe/exposed-diagnostic-window-{i:02}.json"))}
                 for i,w in enumerate(exposed["exposed_windows"],1)]
    return inv,exposed,records


def freeze(plan_path, archive, registry, root):
    inventory,exposed,records=prior(archive)
    p=read(plan_path)
    require(set(p)=={"schema","items","exclusions","selection_basis"}
            and p["schema"]=="nemovox-81-qualification-inputs/v1"
            and isinstance(p["exclusions"],list) and bool(p["selection_basis"]),
            "Invalid prospective cohort plan")
    selected={}
    known=set(inventory["exposed_parent_sha256"])
    for x in p["items"]:
        role=x["role"]
        require(role in ROLES and role not in selected,"Duplicate or unexpected role")
        media=Path(x["media"]).resolve(strict=True)
        require(sha(media)==x["media_sha256"],"Original media hash mismatch")
        duration=probe_media(media,audio_stream_index=x["audio_stream"]).duration_s
        require(0<duration<=LIMITS["max_media_duration_s"],"Media duration ceiling")
        from nvidia_transcribe.specialist_translation import direction
        direction(x["language"],"en")
        require(x.get("lineage")=="original_recording" and bool(x.get("selection_reason")),
                "Natural original and prospective selection reason required")
        require(x["parent_media_sha256"]==x["media_sha256"],"Derived input not admitted")
        stream=visual_stream_index(media)
        if role=="exposed":
            require(x["media_sha256"]==exposed["media_sha256"] and
                    sha(x["contract"])==exposed["contract_sha256"],"Exposed control binding")
        else:
            require(x["media_sha256"] not in known and not x.get("contract"),"Previously exposed or preexisting novel input")
            require(role!="novel_caption" or stream is not None,"Caption specimen requires video")
            known.add(x["media_sha256"])
        selected[role]={**x,"media":str(media),"duration_s":duration,"video_stream_index":stream}
    require("exposed" in selected,"Accepted exposed input required")
    from nvidia_transcribe.model_resources import load_model_resources
    from nvidia_transcribe.qwen4_runtime import Qwen4Snapshot
    resources=load_model_resources(registry)
    bindings={role:resources.resolve(role).fingerprint() for role in
              ("asr","translation_review","visual_inspection","primary_translation","fallback_translation",
               "speech_activity","source_overlap","source_challenger","source_voice") if role in resources.roles}
    from nvidia_transcribe.source_recovery_runtime import REQUIRED_ROLES
    require(all(r in bindings or r=="source_voice" and r in resources.roles for r in REQUIRED_ROLES),
            "Configured source-recovery resources required")
    runtime=Qwen4Snapshot.observe(resources.resolve("translation_review"))
    frozen={"schema":"nemovox-81-frozen-campaign/v1","items":selected,
            "missing_roles":[r for r in ROLES if r not in selected],
            "input_sha256":sha(plan_path),"slice1_archive_sha256":SLICE1_SHA,
            "registry_sha256":sha(registry),"bindings":bindings,
            "qwen_runtime_identity":runtime.identity,"qwen_receipt":runtime.receipt(),
            "limits":LIMITS,"settings":SETTINGS,"started_unix":time.time(),
            "arm_order":{"exposed":["auto","multimodal"],"novel_caption":["auto","multimodal"],
                         "novel_no_caption":["multimodal","auto"]}}
    save(root/"frozen.json",frozen)
    n=read(selected["exposed"]["contract"])
    validate_moss_contract(n,media_path=selected["exposed"]["media"])
    save(root/"exposed-reprojection.json",captions.project(n,records,selected["exposed"]["video_stream_index"]))
    return frozen


def child(argv, *, entrypoint=None):
    # Called by the real CLI launcher. The physical attempt hook is below any
    # retry/fallback logic; no model output or semantic decision is synthesized.
    from nvidia_transcribe.resource_lifecycle import ResourceLifecycleError, _DeferredTextClient
    from nvidia_transcribe.ninfer_messages_client import NInferMessagesTextClient
    import nvidia_transcribe.moss_recording as moss
    import nvidia_transcribe.source_recovery_runtime as recovery
    import nvidia_transcribe.review_evidence as review
    import nvidia_transcribe.cli as cli
    from nvidia_transcribe import subtitle_pipeline as pipeline
    path=Path(os.environ["NEMOVOX_81_METER"])
    frozen=read(os.environ["NEMOVOX_81_FROZEN"])
    controlled=frozen.get("schema")=="nemovox-81-controlled/v1"
    continuation=controlled and frozen.get("continuation_role") in ("held-fr-correct","held-zh-correct")
    limits=dict(LIMITS)
    if controlled:
        for key in ("native_attempts_per_arm","native_wall_s_per_arm","native_work_tokens_per_arm",
                    "elapsed_admission_s_per_arm","campaign_admission_s","max_native_rows",
                    "supplementary_moss_per_arm","supplementary_seconds_per_arm"):
            v=frozen["limits"][key]
            lower=0 if continuation and key=="native_attempts_per_arm" else 1
            require(type(v) is int and lower<=v<=LIMITS[key],"Invalid controlled limit")
            limits[key]=v
    expected_registry=Path(os.environ["NEMOVOX_MODEL_RESOURCES"])
    require(sha(expected_registry)==frozen["registry_sha256"],"Registry changed")
    meter=read(path) if path.exists() else {"started":time.time(),"attempts":[],"moss_crops":[],"mt_batches":[]}
    require(not any(x["state"]=="unknown" for x in meter["attempts"]+meter["moss_crops"]+meter.get("mt_batches",[])+meter.get("whole_moss",[])),
            "Unknown attempt; no automatic replay")
    def admission():
        if (time.time()-meter["started"]>=limits["elapsed_admission_s_per_arm"]
                or time.time()-frozen["started_unix"]>=limits["campaign_admission_s"]):
            raise ResourceLifecycleError("qualification_elapsed_budget")
    original_complete=_DeferredTextClient.complete
    def complete(self,**kw):
        if self.execution_fingerprint!=frozen["qwen_runtime_identity"]:
            raise ResourceLifecycleError("qualification_runtime_changed")
        return original_complete(self,**kw)
    _DeferredTextClient.complete=complete
    original_attempt=NInferMessagesTextClient._attempt
    def attempt(self,*args,**kw):
        admission()
        attempts=meter["attempts"]
        cost=[x["receipt"] for x in attempts if x["state"]=="terminal"]
        if (len(attempts)>=limits["native_attempts_per_arm"]
                or sum(x["wall_s"] for x in cost)>=limits["native_wall_s_per_arm"]
                or sum(x["uncached_prompt_tokens"]+x["output_tokens"] for x in cost)>=limits["native_work_tokens_per_arm"]):
            raise ResourceLifecycleError("qualification_native_budget")
        entry={"ordinal":len(attempts)+1,"state":"unknown"}
        attempts.append(entry);save(path,meter)
        result=original_attempt(self,*args,**kw)
        entry.update(state="terminal",receipt=result[2]);save(path,meter)
        return result
    NInferMessagesTextClient._attempt=attempt
    original_moss=moss.process_moss_media
    def checked_moss(media_path,**kw):
        admission()
        if not kw.get("supplementary"):
            require(not continuation,"No whole recording acquisition during oracle continuation")
            # Whole-input fresh acquisition is restricted to the separate
            # preparation phase. Studio must use the complete admitted cache.
            out=Path(kw["output_dir"])
            if os.environ.get("NEMOVOX_81_PHASE")!="prepare":
                require(kw.get("resume",True) and all((out/f).is_file() for f in ("manifest.json","recording.contract.json","native-dialogue.raw.json")),
                        "Whole recording preparation not authorized in arm")
                result=original_moss(media_path,**kw)
                require(result["resume"]=="reused","Unexpected fresh native acquisition")
                return result
            if not controlled:
                return original_moss(media_path,**kw)
            entries=meter.setdefault("whole_moss",[])
            require(not entries,"Exactly one fresh whole recording per preparation")
            entry={"state":"unknown","media_sha256":sha(media_path)}
            entries.append(entry);save(path,meter)
            result=original_moss(media_path,**kw)
            entry.update(state="terminal",resume=result["resume"],
                         contract_sha256=sha(Path(kw["output_dir"])/"recording.contract.json"))
            save(path,meter)
            return result
        seconds=probe_media(media_path,audio_stream_index=kw.get("audio_stream_index",0)).duration_s
        crops=meter["moss_crops"]
        if len(crops)>=limits["supplementary_moss_per_arm"] or sum(x["duration_s"] for x in crops)+seconds>limits["supplementary_seconds_per_arm"]:
            raise ResourceLifecycleError("qualification_acoustic_budget")
        entry={"state":"unknown","duration_s":seconds}
        crops.append(entry);save(path,meter)
        if os.environ.get("NEMOVOX_81_PHASE")=="refinement":
            from scripts.qualify_caption_refinement import seed_supplementary
            entry["retained_relocation"]=seed_supplementary(media_path,kw)
            save(path,meter)
        result=original_moss(media_path,**kw)
        entry.update(state="terminal",resume=result["resume"]);save(path,meter)
        return result
    moss.process_moss_media=checked_moss
    recovery.process_moss_media=checked_moss
    review.process_moss_media=checked_moss
    cli.process_moss_media=checked_moss
    if hasattr(pipeline,"process_moss_media"):
        pipeline.process_moss_media=checked_moss
    from nvidia_transcribe import specialist_translation as specialist
    original_mt=specialist.run_mt
    def checked_mt(resource,items,lifecycle):
        admission()
        item_limit=3 if continuation else 2*(limits["max_native_rows"]+12)+12
        if len(meter["mt_batches"])>=2 or len(items)>item_limit:
            raise ResourceLifecycleError("qualification_specialist_budget")
        entry={"adapter":resource.adapter,"requests":len(items),"state":"unknown"}
        meter["mt_batches"].append(entry);save(path,meter)
        result=original_mt(resource,items,lifecycle)
        entry.update(state="terminal",batch=result[1]);save(path,meter)
        return result
    specialist.run_mt=checked_mt
    save(path,meter)
    # argv is the ordinary CLI argv; Studio invokes the same executable path.
    return cli.main(argv) if entrypoint is None else entrypoint(argv)


def run_cli(args, env, log):
    with Path(log).open("xb") as output:
        result=subprocess.run([sys.executable,"-m","scripts.qualify_caption_source","child",*args],
                              env=env,stdout=output,stderr=subprocess.STDOUT,check=False)
    require(result.returncode==0,f"CLI failed: {result.returncode}; retain original log, no replay")


def env_for(root,registry,meter,phase):
    return {**os.environ,"NEMOVOX_MODEL_RESOURCES":str(registry),
            "NEMOVOX_81_FROZEN":str(root/"frozen.json"),
            "NEMOVOX_81_METER":str(meter),"NEMOVOX_81_PHASE":phase}


def studio_arm(root, item, prepared, mode, arm, registry, *, seed=None, phase="arm"):
    from fastapi.testclient import TestClient
    from nvidia_transcribe.studio_api import create_app, StudioConfig, STUDIO_MUTATION_HEADER
    # Use the actual admitted HTTP route, queue and subprocess runner in an
    # isolated scratch job root. Only seed the verified native checkpoint
    # before the queued job starts; no production worker is mocked.
    launcher=arm/"qualified-python"
    launcher.write_text('#!/bin/sh\n[ "$1" = "-m" ] && [ "$2" = "nvidia_transcribe.cli" ] || exit 97\nshift 2\nexec "$NEMOVOX_81_PYTHON" -m scripts.qualify_caption_source child "$@"\n')
    launcher.chmod(0o700)
    env=env_for(root,registry,arm/"meter.json",phase)
    keys={k:v for k,v in env.items() if k.startswith("NEMOVOX_81_") or k=="NEMOVOX_MODEL_RESOURCES"}
    keys["NEMOVOX_81_PYTHON"]=sys.executable
    previous={k:os.environ.get(k) for k in keys}
    os.environ.update(keys)
    try:
        app=create_app(StudioConfig(job_root=arm/"jobs",upload_root=arm/"uploads",
                                    media_roots=(Path(item["media"]).parent,),python=str(launcher)))
        runner=app.state.runner
        gate=threading.Event()
        with TestClient(app,base_url="http://127.0.0.1") as api:
            runner.executor.submit(gate.wait)
            job_id=None
            try:
                response=api.post("/api/jobs",headers={STUDIO_MUTATION_HEADER:"1"},json={
                    "source":{"kind":"path","value":item["media"]},"task":"subtitles",
                    "options":{**SETTINGS,"source_language":item["language"],
                               "audio_stream":item["audio_stream"],"source_quality":mode}})
                require(response.status_code==202,f"Studio admission {response.status_code}: {response.text}")
                job_id=response.json()["id"]
                job=arm/"jobs"/job_id
                shutil.copytree(prepared,job/"asr")
                if seed is not None:
                    seed(job/"output")
            except BaseException:
                if job_id:
                    runner.cancel(job_id)
                raise
            finally:
                gate.set()
            while True:
                response=api.get(f"/api/jobs/{job_id}")
                response.raise_for_status()
                state=response.json()
                if state["state"] not in ("queued","running"):
                    break
                time.sleep(2)
            save(arm/"studio-terminal.json",state)
            require(state["state"]=="complete","Studio job not complete; preserve terminal receipt")
            require(sha(job/"asr"/"recording.contract.json")==sha(prepared/"recording.contract.json"),
                    "Studio native input changed")
            require(sha(job/"asr"/"manifest.json")==sha(prepared/"manifest.json"),
                    "Studio unexpectedly regenerated native input")
            return job/"output"
    finally:
        for k,v in previous.items():
            if v is None: os.environ.pop(k,None)
            else: os.environ[k]=v


def verify_output(out,native,mode,arm):
    cp=out/"translated.contract.json"
    translated=read(cp)
    validate_interpretation(translated)
    validate_translated_rows(translated["utterances"],translated.get("translation") or {})
    source=translated["source_interpretation"]
    require(source["native_utterances"]==native["utterances"],"Native observation ledger changed")
    acquired=source["acquisition"]
    require(("caption_document" in acquired)==(mode=="multimodal"),"Mode/receipt mismatch")
    require(len(acquired["windows"])<=12 and sum((w["end_sample"]-w["start_sample"])/16000 for w in acquired["windows"])<=180,
            "Source recovery budget")
    meta=read(out/"subtitles.metadata.json")
    media_files={fmt:Path(meta["files"][fmt]).read_bytes() for fmt in ("srt","ass")}
    delivery=render_inventory(translated,meta,media_files,contract_sha256=sha(cp))
    require(all(media_files.values()),"Missing physical delivery")
    meter=read(arm/"meter.json")
    require(not any(x["state"]!="terminal" for x in meter["attempts"]+meter["moss_crops"]+meter.get("mt_batches",[])),
            "Unknown attempt at terminal")
    costs=[x["receipt"] for x in meter["attempts"]]
    save(arm/"result.json",{"output":str(out),"mode":mode,"translated_sha256":sha(cp),
        "delivery":delivery,"native_attempts":len(costs),"native_wall_s":sum(x["wall_s"] for x in costs),
        "native_work_tokens":sum(x["uncached_prompt_tokens"]+x["output_tokens"] for x in costs),
        "supplementary_moss":meter["moss_crops"],"mt_batches":meter.get("mt_batches",[]),"decisions":source["decisions"],
        "caption":(translated.get("source_quality") or {}).get("caption_evidence"),
        "total_wall_time_s":meta["total_wall_time_s"]})


def pair(specimen,role):
    arms={m:read(specimen/m/"result.json") for m in ("auto","multimodal")}
    order=("multimodal","auto") if role=="novel_caption" else ("auto","multimodal")
    docs={m:read(Path(arms[m]["output"])/"translated.contract.json") for m in arms}
    def project(row):
        return {k:row.get(k) for k in ("id","source_text","speaker_id","source_start","source_end",
             "machine_translated_text","translated_text","translation_status")}
    a,b=(docs[m] for m in order)
    native=a["source_interpretation"]["native_utterances"]
    by={label:{r["id"]:project(r) for r in d["utterances"]} for label,d in (("A",a),("B",b))}
    ids=list(dict.fromkeys([r["id"] for r in native]+list(by["A"])+list(by["B"])))
    save(specimen/"paired-assessment.json",{"role":role,"native":[project(r) for r in native],
         "pairs":[{"id":uid,"A":by["A"].get(uid),"B":by["B"].get(uid)} for uid in ids]})
    save(specimen/"arm-key.json",{"A":order[0],"B":order[1]})
    save(specimen/"cost-comparison.json",{
        key:{"baseline":arms["auto"][key],"intervention":arms["multimodal"][key],
             "delta":arms["multimodal"][key]-arms["auto"][key]}
        for key in ("native_attempts","native_wall_s","native_work_tokens","total_wall_time_s")})


def campaign(plan,archive,registry,root):
    root.mkdir(mode=0o700,parents=False,exist_ok=False)
    frozen=freeze(plan,archive,registry,root)
    status={}
    try:
        for role in ROLES:
            if role not in frozen["items"]:
                status[role]={"state":"BLOCKED_MISSING_NOVELTY"}
                continue
            item=frozen["items"][role]
            specimen=root/role
            specimen.mkdir(mode=0o700)
            prepared=None
            if role=="exposed":
                native_path=Path(item["contract"])
            else:
                require(time.time()-frozen["started_unix"]<LIMITS["campaign_admission_s"],"Campaign budget")
                prepared=specimen/"native"
                run_cli(["process-media",item["media"],"--output-dir",str(prepared),
                         "--source-language",item["language"],"--audio-stream",str(item["audio_stream"])],
                        env_for(root,registry,specimen/"prepare-meter.json","prepare"),specimen/"prepare.log")
                native_path=prepared/"recording.contract.json"
            native=read(native_path)
            validate_moss_contract(native,media_path=item["media"],source_language=item["language"])
            require(len(native["utterances"])<=LIMITS["max_native_rows"],"Native occurrence ceiling")
            native_sha=sha(native_path)
            save(specimen/"native-binding.json",{"contract_sha256":native_sha,"media_sha256":item["media_sha256"],
                                                "row_count":len(native["utterances"])})
            status[role]={}
            for mode in frozen["arm_order"][role]:
                require(time.time()-frozen["started_unix"]<LIMITS["campaign_admission_s"],"Campaign budget")
                arm=specimen/mode
                arm.mkdir(mode=0o700)
                save(arm/"intent.json",{"native_sha256":native_sha,"mode":mode,"started":time.time()})
                if prepared is not None:
                    out=studio_arm(root,item,prepared,mode,arm,registry)
                else:
                    out=arm/"output"
                    run_cli(["generate-subtitles",item["media"],"--recording-contract",str(native_path),
                        "--output-dir",str(out),"--source-language",item["language"],"--source-quality",mode,
                        "--translator","specialist","--translation-review","balanced","--review-evidence","auto",
                        "--review-context","bilingual","--review-evidence-per-batch","1","--style","natural",
                        "--target-language","en","--formats","srt,ass"],
                        env_for(root,registry,arm/"meter.json","arm"),arm/"execution.log")
                require(sha(native_path)==native_sha and sha(item["media"])==item["media_sha256"],"Frozen input changed")
                verify_output(out,native,mode,arm)
                status[role][mode]="COMPLETE_PENDING_CENTRAL_ADJUDICATION"
                save(root/"status.json",status)
            pair(specimen,role)
    except BaseException as exc:
        status["terminal_error"]={"type":type(exc).__name__,"detail":str(exc),"no_replay":True}
        raise
    finally:
        save(root/"status.json",status)


if __name__=="__main__":
    if sys.argv[1:2]==["child"]:
        sys.exit(child(sys.argv[2:]))
    parser=argparse.ArgumentParser()
    parser.add_argument("--plan",type=Path,required=True)
    parser.add_argument("--prior-archive",type=Path,required=True)
    parser.add_argument("--registry",type=Path,required=True)
    parser.add_argument("--run-root",type=Path,required=True)
    args=parser.parse_args()
    campaign(args.plan.resolve(strict=True),args.prior_archive.resolve(strict=True),
             args.registry.resolve(strict=True),args.run_root.resolve())

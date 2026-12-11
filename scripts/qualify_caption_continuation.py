"""Finish the interrupted issue-81 controlled oracle, not the six completed arms.

The prior packet is immutable evidence, not a production checkpoint to rekey.
Only the original unexecuted geometry/lexical diagnostics are admitted. No
whole ASR, source-quality pipeline, review, new specimen or natural search.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import sys
import tarfile
import time
from types import SimpleNamespace

from nvidia_transcribe import source_recovery as policy
from nvidia_transcribe import source_recovery_runtime as rt
from nvidia_transcribe.media import probe_media, visual_stream_index
from nvidia_transcribe.moss_recording import validate_moss_contract, _resource_identity
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.qwen4_runtime import Qwen4Snapshot
from nvidia_transcribe.resource_lifecycle import ModelLifecycle
from nvidia_transcribe.specialist_profiles import execution_identity
from scripts import qualify_caption_controlled as c
from scripts import qualify_caption_source as q

ARCHIVE_SHA = "114b18d7d7f9becb5fb3cd35e278a44741748856abf53de4bccfed50cc154d5d"
MANIFEST_SHA = "8bfa298cf89e2226e370c1c2b694f7b50042597df419b66b6b588b54f85096d8"
PRIOR_HEAD = "9f6662d3ce27f9e223867cefdca2a3a18bc1afad"
PRIOR_EVIDENCE = "2d5b1c7d6fb25928f1e7614172b6c36f2677cee2"
FR, ZH = c.HELD
FRESH = {FR: ("localized",), ZH: ("context", "localized")}
require, read, save, sha = q.require, q.read, q.save, q.sha


def authenticate(archive, dest):
    require(sha(archive)==ARCHIVE_SHA,"Slice-4 archive identity")
    dest.mkdir(mode=0o700,exist_ok=False)
    with tarfile.open(archive,"r:gz") as stream:
        members=stream.getmembers()
        names=[m.name for m in members]
        require(len(names)==len(set(names))==470 and all(m.isfile() for m in members),
                "Slice-4 member inventory")
        manifest_raw=stream.extractfile("manifest.json").read()
        require(hashlib.sha256(manifest_raw).hexdigest()==MANIFEST_SHA,"Slice-4 manifest identity")
        manifest=json.loads(manifest_raw)
        index={m["path"]:m for m in manifest["members"]}
        require(len(index)==469 and set(index)|{"manifest.json"}==set(names),"Slice-4 manifest inventory")
        for member in members:
            path=PurePosixPath(member.name)
            require(bool(path.parts) and not path.is_absolute() and ".." not in path.parts
                    and str(path)==member.name,"Unsafe retained path")
            data=stream.extractfile(member).read()
            if member.name!="manifest.json":
                expected=index[member.name]
                require(len(data)==expected["bytes"] and hashlib.sha256(data).hexdigest()==expected["sha256"],
                        "Slice-4 payload identity")
            target=dest.joinpath(*path.parts)
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open("xb") as out:
                out.write(data)
    return manifest


def role_limits(old, role, previous, previous_end, previous_elapsed):
    """Never reset the original total campaign or per-oracle allowances."""
    base=old["limits"]
    require(base==c.LIMITS and role in FRESH,"Unexpected original budget")
    require(previous_elapsed>=0 and previous_elapsed<base["campaign_admission_s"],
            "Original campaign ceiling exhausted")
    receipts=[x["receipt"] for x in previous["attempts"]]
    old_wall=sum(x["wall_s"] for x in receipts)
    old_work=sum(x["uncached_prompt_tokens"]+x["output_tokens"] for x in receipts)
    old_crop_s=sum(x["duration_s"] for x in previous["moss_crops"])
    elapsed=max(0.,previous_end-previous["started"]) if role==FR else 0.
    limits={**base,
            "campaign_admission_s":base["campaign_admission_s"]-previous_elapsed,
            "elapsed_admission_s_per_arm":math.floor(base["elapsed_admission_s_per_arm"]-elapsed),
            "native_attempts_per_arm":0 if role==FR else min(8,base["native_attempts_per_arm"]),
            "native_wall_s_per_arm":min(300,math.floor(base["native_wall_s_per_arm"]-old_wall)),
            "native_work_tokens_per_arm":min(120000,base["native_work_tokens_per_arm"]-old_work),
            "supplementary_moss_per_arm":len(FRESH[role]),
            "supplementary_seconds_per_arm":min(2 if role==FR else 6,
                                                 math.floor(base["supplementary_seconds_per_arm"]-old_crop_s)),
            "fresh_full_asr":0,"max_arms":0}
    require(limits["elapsed_admission_s_per_arm"]>0
            and limits["native_wall_s_per_arm"]>0 and limits["native_work_tokens_per_arm"]>0
            and limits["supplementary_seconds_per_arm"]>0
            and len(previous["moss_crops"])+len(FRESH[role])<=base["supplementary_moss_per_arm"]
            and len(receipts)+limits["native_attempts_per_arm"]<=base["native_attempts_per_arm"],
            "Insufficient original oracle budget")
    return limits


def retained_output(specimen):
    arm=specimen/"multimodal"
    result=read(arm/"result.json")
    outputs=[p for p in (arm/"output",*sorted((arm/"jobs").glob("*/output")))
             if (p/"canonical-source.contract.json").is_file()]
    require(len(outputs)==1 and sha(outputs[0]/"translated.contract.json")==result["translated_sha256"],
            "Original positive output identity")
    return outputs[0]


def freeze(args, root, retained, manifest, started):
    old=read(retained/"qualification/frozen.json")
    expected_arms=[[FR,"auto","cli"],[FR,"multimodal","cli"],
                   [ZH,"multimodal","studio"],[ZH,"auto","studio"],
                   ["held-fr-control","multimodal","studio"],["held-zh-control","multimodal","studio"]]
    status=read(retained/"qualification/status.json")
    require(old["schema"]=="nemovox-81-controlled/v1" and old["arms"]==expected_arms
            and old["natural"]["status"]=="unavailable" and not old["stage_controls"]
            and status["status"]=="PARTIAL_BLOCKED" and not status["oracle"]
            and status["terminal_error"]["no_replay"] is True
            and status["arms"]=={role+"/"+mode:"COMPLETE_PENDING_CENTRAL" for role,mode,_ in expected_arms},
            "Unexpected original campaign state")
    require(sha(retained/"corpus/inventory.json")==old["corpus_inventory_sha256"]
            and sha(Path(c.controls.__file__))==old["generator_sha256"],"Frozen corpus producer identity")
    start=int((retained/"campaign.start").read_text())
    end=int((retained/"campaign.end").read_text())
    require(start<=old["started_unix"]<=end,"Original campaign clock")
    elapsed=end-start
    resources=load_model_resources(args.registry)
    bindings={role:resources.resolve(role,require_local_paths=True).fingerprint()
              for role in c.ROLES if role in resources.roles}
    runtime=Qwen4Snapshot.observe(resources.resolve("translation_review"))
    require(sha(args.registry)==old["registry_sha256"] and bindings==old["bindings"]
            and runtime.identity==old["qwen_runtime_identity"],"Frozen owned registry/resource identity")
    prior_resources=read(retained/"resource-preflight.json")
    require(prior_resources["bindings"]==bindings and prior_resources["qwen_identity"]==runtime.identity,
            "Original resource preflight identity")
    moss_identity=_resource_identity(resources.resolve("asr"))
    independent_identity=rt.worker_identity(resources.resolve("source_challenger"))
    require(moss_identity==prior_resources["moss_resource"]
            and independent_identity==prior_resources["workers"]["source_challenger"],
            "Acoustic model/worker identity changed")
    specialist={role:execution_identity(resources.resolve(role).adapter,None)
                for role in ("primary_translation","fallback_translation")}
    prior_specialist=read(retained/"supplemental-resource-preflight.json")
    require(all(prior_specialist[role]==identity for role,identity in specialist.items()),
            "Specialist execution identity changed")
    save(root/"resource-binding.json",{"registry_sha256":old["registry_sha256"],"bindings":bindings,
         "qwen_runtime_identity":runtime.identity,"qwen_receipt":runtime.receipt(),
         "moss_resource":moss_identity,"source_challenger":independent_identity,"specialist":specialist})

    orig=retained/"qualification"
    fr_oracle=orig/FR/"oracle"
    old_meter=c.terminal_meter(fr_oracle/"meter.json")
    require(len(old_meter["attempts"])==2 and len(old_meter["moss_crops"])==1
            and not old_meter.get("mt_batches") and not old_meter.get("whole_moss")
            and old_meter["moss_crops"][0]["resume"]=="computed"
            and not (fr_oracle/"context/observations.json").exists()
            and not (fr_oracle/"localized").exists()
            and not (orig/ZH/"oracle").exists(),"Unexpected executed oracle stage inventory")
    require("Primary and supplementary MOSS contracts are not interchangeable"
            in (fr_oracle/"execution.log").read_text(),"Original producer failure mismatch")
    context_manifest=read(fr_oracle/"context/recognition/manifest.json")
    context_independent=read(fr_oracle/"context/independent.json")
    original_crop=manifest["excluded_generated_media"]["qualification/held-fr-correct/oracle/context/crop.wav"]
    require(context_manifest["key"]["media_sha256"]==original_crop["sha256"]
            and list(context_independent["key"]["pcm_sha256"].values())==[original_crop["sha256"]]
            and context_manifest["decoded_duration_s"]==old_meter["moss_crops"][0]["duration_s"],
            "Original context crop/physical receipt identity")
    # Bind all previously completed arms, but never run or seed them again.
    retained_arms=[]
    for role,mode,route in expected_arms:
        specimen=orig/role
        native_path=specimen/"native/recording.contract.json"
        arm=specimen/mode
        result=read(arm/"result.json")
        outputs=[p for p in (arm/"output",*sorted((arm/"jobs").glob("*/output")))
                 if (p/"translated.contract.json").is_file()]
        require(len(outputs)==1 and sha(outputs[0]/"translated.contract.json")==result["translated_sha256"]
                and sha(native_path)==read(specimen/"native-binding.json")["contract_sha256"],
                "Completed arm input/output identity")
        c.terminal_meter(arm/"meter.json")
        retained_arms.append({"role":role,"mode":mode,"route":route,
              "native_sha256":sha(native_path),"translated_sha256":result["translated_sha256"],
              "meter_sha256":sha(arm/"meter.json")})
    plans={}
    for role in c.HELD:
        item=old["items"][role]
        relative=Path("corpus")/item["scene"]/(item["variant"]+".mkv")
        media=(args.media_root/relative if args.media_root else Path(item["media"])).resolve(strict=True)
        expected=manifest["excluded_generated_media"][relative.as_posix()]
        require(media.is_file() and media.stat().st_size==expected["bytes"]
                and sha(media)==expected["sha256"]==item["media_sha256"],
                "Original generated media unavailable or changed; no regeneration")
        reference=retained/"corpus"/item["scene"]/"reference.json"
        require(sha(reference)==item["reference_sha256"],"Original reference identity")
        specimen=orig/role
        native_path=specimen/"native/recording.contract.json"
        native=read(native_path)
        validate_moss_contract(native,media_path=media,source_language=item["language"])
        require(probe_media(media,audio_stream_index=0).duration_s==item["duration_s"]
                and visual_stream_index(media) is not None,"Original media geometry")
        output=retained_output(specimen)
        canonical=read(output/"canonical-source.contract.json")
        rt.validate_interpretation(canonical)
        require(canonical["source_interpretation"]["native_utterances"]==native["utterances"],
                "Original canonical native identity")
        previous=old_meter if role==FR else {"attempts":[],"moss_crops":[],"mt_batches":[]}
        limits=role_limits(old,role,previous,end,elapsed)
        prior_role=fr_oracle if role==FR else None
        # Persist the original reference/native/projection bindings; paths are
        # read-only archive copies, not relabeled production caches.
        plans[role]={"role":role,"media":str(media),"media_sha256":sha(media),
             "native":str(native_path),"native_sha256":sha(native_path),
             "reference":str(reference),"reference_sha256":sha(reference),
             "prior_output":str(output),"canonical_sha256":sha(output/"canonical-source.contract.json"),
             "retained_oracle":str(prior_role) if prior_role else None,
             "fresh_geometries":list(FRESH[role]),"limits":limits}
    frozen={"schema":"nemovox-81-oracle-continuation/v1","archive_sha256":ARCHIVE_SHA,
            "manifest_sha256":MANIFEST_SHA,"prior_execution_head":PRIOR_HEAD,
            "prior_evidence_head":PRIOR_EVIDENCE,"prior_frozen_sha256":sha(orig/"frozen.json"),
            "prior_elapsed_s":elapsed,"started_unix":started,"natural_status":"PARTIAL_BLOCKED_NATURAL",
            "retained_arms":retained_arms,"plans":plans}
    save(root/"continuation-plan.json",frozen)
    for role,plan in plans.items():
        folder=root/role
        folder.mkdir()
        save(folder/"frozen.json",{**old,"started_unix":started,"continuation_role":role,
             "continuation_plan_sha256":sha(root/"continuation-plan.json"),
             "limits":plan["limits"]})
    return frozen


def assert_inputs(plan):
    require(all(sha(plan[name])==plan[key] for name,key in
                (("media","media_sha256"),("native","native_sha256"),("reference","reference_sha256")))
            and sha(Path(plan["prior_output"])/"canonical-source.contract.json")==plan["canonical_sha256"],
            "Continuation input identity changed")


def child_stage(argv):
    parser=argparse.ArgumentParser()
    parser.add_argument("--role",choices=c.HELD,required=True)
    args=parser.parse_args(argv)
    frozen_path=Path(os.environ["NEMOVOX_81_FROZEN"])
    frozen=read(frozen_path)
    role=args.role
    root=frozen_path.parent.parent
    require(frozen["continuation_role"]==role and frozen_path.parent.name==role
            and sha(root/"continuation-plan.json")==frozen["continuation_plan_sha256"],
            "Continuation child authority binding")
    plan=read(root/"continuation-plan.json")["plans"][role]
    require(plan["limits"]==frozen["limits"] and plan["fresh_geometries"]==list(FRESH[role]),
            "Continuation child budget/geometry")
    dest=root/role/"oracle"
    require(dest.is_dir() and set(p.name for p in dest.iterdir())<={"execution.log","meter.json"},
            "Nonfresh continuation oracle directory")
    assert_inputs(plan)
    native=read(plan["native"])
    validate_moss_contract(native,media_path=plan["media"])
    resources=c.get_resources()
    require({r:v.fingerprint() for r,v in resources.items()}==frozen["bindings"],
            "Continuation child resource identity")
    life=ModelLifecycle()
    # Fail closed on unexpected calls even if the common meter would have
    # capacity. In particular FR context is never submitted to a worker.
    seen={"independent":set(),"moss":set()}
    original_worker=rt.worker
    original_moss=rt.process_moss_media
    def check(name,kind,crop):
        require(name in FRESH[role] and name not in seen[kind] and Path(crop)==dest/name/"crop.wav",
                "Unadmitted or replayed oracle geometry")
        require(time.time()-frozen["started_unix"]<frozen["limits"]["campaign_admission_s"],
                "Continuation campaign admission time")
        meter=read(Path(os.environ["NEMOVOX_81_METER"]))
        require(time.time()-meter["started"]<frozen["limits"]["elapsed_admission_s_per_arm"],
                "Continuation arm admission time")
        seen[kind].add(name)
    def worker(resource,identity,inputs,output,resume,**kwargs):
        folder=Path(output).parent
        require(folder.parent==dest and Path(output).name=="independent.json"
                and resource==resources["source_challenger"] and resume is False
                and len(inputs.get("items",[]))==1,"Unadmitted independent oracle route")
        check(folder.name,"independent",inputs["items"][0]["path"])
        return original_worker(resource,identity,inputs,output,resume,**kwargs)
    def moss(media_path,**kwargs):
        folder=Path(kwargs["output_dir"]).parent
        require(folder.parent==dest and Path(kwargs["output_dir"]).name=="recognition"
                and kwargs.get("supplementary") is True and kwargs.get("resume") is False
                and folder.name in seen["independent"],"Unadmitted supplementary oracle route")
        check(folder.name,"moss",media_path)
        return original_moss(media_path,**kwargs)
    rt.worker=worker
    rt.process_moss_media=moss
    if role==FR:
        presentation=read(Path(plan["retained_oracle"])/"presentation.json")
    else:
        from nvidia_transcribe.presentation import observe_media
        presentation=observe_media(plan["media"],native["source"])
    save(dest/"presentation.json",presentation)
    c.oracle(SimpleNamespace(root=dest,media=Path(plan["media"]),native=Path(plan["native"]),
                             reference=Path(plan["reference"]),prior_output=Path(plan["prior_output"])),
             native,resources,life,presentation,
             retained=Path(plan["retained_oracle"]) if plan["retained_oracle"] else None)
    require(all(v==set(FRESH[role]) for v in seen.values()),"Missing admitted fresh geometry")
    assert_inputs(plan)
    return 0


def capture_owned(proc, root):
    """Bounded private copy of only this child PID's journal-owned logs."""
    lock=ModelLifecycle().lock_path
    journal=lock.with_name(lock.name+".selected.json")
    try:
        doc=json.loads(journal.read_bytes())
        if doc["owner_pid"]!=proc.pid:
            return
        fields=Path(f"/proc/{proc.pid}/stat").read_text().rsplit(")",1)[1].split()
        if str(doc["owner_start"])!=fields[19] or Path(f"/proc/{proc.pid}/cwd").resolve()!=Path.cwd():
            return
        unit=doc["unit"]
        if not re.fullmatch(r"nemovox-(?:hy|plamo|qwen4)-[a-f0-9]{32}\.service",unit):
            return
        source=None
        for arg in doc["argv"]:
            p=Path(arg)
            if p.is_absolute():
                source=next((v for v in (p,*p.parents) if v.parent==Path("/workspace")
                             and re.fullmatch(r"nv(?:q4|mt)-[a-z0-9_]+",v.name)
                             and v.is_dir() and v.resolve()==v and v.stat().st_uid==os.getuid()),None)
                if source:
                    break
        if source is None:
            return
        dest=root/unit
        def copy(path,target):
            try:
                st=path.lstat()
                if not stat.S_ISREG(st.st_mode) or st.st_uid!=os.getuid() or st.st_size>64*1024*1024:
                    return
                with path.open("rb") as stream:
                    data=stream.read(64*1024*1024+1)
                if len(data)>64*1024*1024 or len(data)!=st.st_size or (target.exists() and target.read_bytes()==data):
                    return
                target.parent.mkdir(parents=True,exist_ok=True)
                temp=target.with_name("."+target.name+".tmp")
                temp.write_bytes(data)
                os.replace(temp,target)
            except FileNotFoundError:
                return
        for name in ("requests-private.jsonl","worker-private.log"):
            copy(source/name,dest/name)
        for sub in source.glob("request-*"):
            if re.fullmatch(r"request-[0-9]{6}",sub.name) and sub.is_dir() and not sub.is_symlink():
                for name in ("receipt.json","failed-request.json","failed-response.json","failure.json"):
                    copy(sub/name,dest/sub.name/name)
        if dest.exists():
            save(dest/"capture-identity.json",{k:doc[k] for k in ("unit","invocation","owner_pid","owner_start")})
    except (FileNotFoundError, ProcessLookupError, json.JSONDecodeError):
        return


def terminal(root,role,plan):
    dest=root/role/"oracle"
    meter=c.terminal_meter(dest/"meter.json")
    limits=plan["limits"]
    attempts=[a["receipt"] for a in meter["attempts"]]
    require(not meter.get("whole_moss") and len(meter["moss_crops"])==len(FRESH[role])
            and all(x["resume"]=="computed" for x in meter["moss_crops"])
            and len(attempts)<=limits["native_attempts_per_arm"]
            and sum(x["wall_s"] for x in attempts)<=limits["native_wall_s_per_arm"]
            and sum(x["uncached_prompt_tokens"]+x["output_tokens"] for x in attempts)<=limits["native_work_tokens_per_arm"]
            and sum(x["duration_s"] for x in meter["moss_crops"])<=limits["supplementary_seconds_per_arm"]
            and len(meter["mt_batches"])<=2 and all(x["requests"]<=3 for x in meter["mt_batches"]),
            "Continuation terminal physical bounds")
    status=read(dest/"diagnostic-status.json")
    require(status["status"]=="COMPLETE_PENDING_CENTRAL" and status["geometry_cases"]==2,
            "Incomplete oracle diagnostic")
    ref=read(plan["reference"])
    target=next(e for e in ref["events"] if e["speaker"]==0 and e["slot"]==2)
    span=[target["start_s"],target["end_s"]]
    literal=policy.normalized(target["source"])
    def match(row):
        return policy.normalized(row["source_text"])==literal and policy.overlap(policy.interval(row),span)>0
    results=[]
    for name in ("context","localized"):
        folder=dest/name
        case=read(folder/"observations.json")
        disposition="fresh_once" if name in FRESH[role] else "retained_no_worker"
        require(case["acquisition"]==disposition,"Oracle acquisition disposition")
        if disposition=="fresh_once":
            independent=read(folder/"independent-state.json")
            require(independent["state"]=="terminal"
                    and independent["receipt_sha256"]==case["receipt_binding"]["independent_receipt_sha256"],
                    "Independent terminal receipt")
        else:
            require(not (folder/"independent-state.json").exists() and not (folder/"recognition").exists(),
                    "Retained context accidentally acquired")
        admission=folder/"test-only-admission.json"
        decision=read(admission) if admission.is_file() else None
        if status["omission_testable"]:
            require(decision is not None,"Missing omission diagnostic")
        results.append({"geometry":name,"acquisition":disposition,
            "case_sha256":sha(folder/"observations.json"),
            "moss_exact_reference":any(match(r) for r in case["moss"]),
            "independent_exact_reference":any(match(r) for r in case["independent"]),
            "test_only_admission_sha256":sha(admission) if decision is not None else None,
            "caption_decision_count":len(decision["caption_decisions"]) if decision is not None else None,
            "ordinary_decision_count":len(decision["ordinary_decisions"]) if decision is not None else None})
    # Separate original acquisition reuse from actual new visual calls and
    # retain independently hash-bound native start/done rows when captured.
    records=read(dest/"oracle-visual.json")
    old_records=read(Path(plan["prior_output"])/"canonical-source.contract.json")[
        "source_interpretation"]["acquisition"]["caption_document"]["body"]["records"]
    new_visual=[] if role==FR else [r for r in records if r not in old_records]
    visual_receipts=[a for r in new_visual for a in r["observation"]["model_receipt"]["completion_attempts"]]
    require(visual_receipts==attempts,"New visual/physical attempt inventory mismatch")
    native_rows={}
    for path in (dest/"volatile-owned").glob("*/requests-private.jsonl"):
        for line in path.read_bytes().splitlines():
            try:
                event=json.loads(line)["event"]
            except (json.JSONDecodeError,KeyError,TypeError):
                continue
            native_rows[hashlib.sha256(line).hexdigest()]=event
    log_coverage=sum(native_rows.get(a["native_start_sha256"])=="request_start"
                     and native_rows.get(a["native_log_sha256"])=="request_done" for a in attempts)
    summary={"role":role,"scope":"oracle_locations_test_only_rows_not_production",
             "geometries":results,"omission_testable":status["omission_testable"],
             "lexical_mt_produced":status["lexical_mt_produced"],
             "new_visual_windows":len(new_visual),
             "new_native_attempts_both_log_rows_hash_bound":log_coverage,
             "native_attempts_new":len(attempts),
             "native_wall_s_new":sum(x["wall_s"] for x in attempts),
             "native_work_tokens_new":sum(x["uncached_prompt_tokens"]+x["output_tokens"] for x in attempts),
             "supplementary_moss_new":len(meter["moss_crops"]),
             "supplementary_seconds_new":sum(x["duration_s"] for x in meter["moss_crops"]),
             "specialist_batches_new":len(meter["mt_batches"])}
    save(dest/"continuation-result.json",summary)
    return summary


def run_role(root,role,plan,registry):
    assert_inputs(plan)
    folder=root/role
    dest=folder/"oracle"
    dest.mkdir()
    env=q.env_for(folder,registry,dest/"meter.json","diagnostic")
    argv=[sys.executable,"-m","scripts.qualify_caption_continuation","child","--role",role]
    start=time.time()
    save(dest/"launch-intent.json",{"role":role,"argv":argv,"started_unix":start})
    # Child sees only the actual oracle directory; launch intent is stored
    # beside it rather than changing the child-stage fresh-root inventory.
    os.replace(dest/"launch-intent.json",folder/"launch-intent.json")
    errors=set()
    with (dest/"execution.log").open("xb") as log:
        proc=subprocess.Popen(argv,env=env,stdout=log,stderr=subprocess.STDOUT)
        while proc.poll() is None:
            try:
                capture_owned(proc,dest/"volatile-owned")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors.add(type(exc).__name__)
            time.sleep(.1)
        code=proc.wait()
    save(folder/"launch-terminal.json",{"exit_code":code,"elapsed_s":time.time()-start,
                                         "capture_error_types":sorted(errors)})
    require(code==0,"Oracle continuation stopped; preserve terminal evidence, no replay")
    require(time.time()-start<=plan["limits"]["elapsed_admission_s_per_arm"],"Terminal continuation elapsed ceiling")
    return terminal(root,role,plan)


def campaign(args):
    started=time.time()
    root=args.run_root.resolve()
    root.mkdir(mode=0o700,exist_ok=False)
    state={"status":"PARTIAL_BLOCKED","roles":{},"natural_status":"PARTIAL_BLOCKED_NATURAL",
           "original_arms_replayed":0}
    save(root/"status.json",state)
    try:
        retained=root/"retained"
        manifest=authenticate(args.archive,retained)
        save(root/"archive-authentication.json",{"archive_sha256":ARCHIVE_SHA,
             "manifest_sha256":MANIFEST_SHA,"payload_count":469})
        plan=freeze(args,root,retained,manifest,started)
        for role in c.HELD:
            require(time.time()-started<plan["plans"][role]["limits"]["campaign_admission_s"],
                    "Continuation remaining campaign time")
            state["roles"][role]=run_role(root,role,plan["plans"][role],args.registry)
            save(root/"status.json",state)
        require(time.time()-started<=plan["plans"][FR]["limits"]["campaign_admission_s"],
                "Terminal campaign elapsed ceiling")
        require(sum(v["supplementary_moss_new"] for v in state["roles"].values())==3
                and sum(v["native_attempts_new"] for v in state["roles"].values())<=8
                and sum(v["specialist_batches_new"] for v in state["roles"].values())<=4,
                "Continuation aggregate budget")
        state["status"]="COMPLETE_ORACLE_PENDING_CENTRAL"
    except BaseException as exc:
        state["terminal_error"]={"type":type(exc).__name__,"detail":str(exc),"no_replay":True}
        raise
    finally:
        save(root/"status.json",state)


if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="child":
        raise SystemExit(q.child(sys.argv[2:],entrypoint=child_stage))
    parser=argparse.ArgumentParser()
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--registry",type=Path,required=True)
    parser.add_argument("--run-root",type=Path,required=True)
    parser.add_argument("--media-root",type=Path,
                        help="Optional exact-byte relocation of original scratch root, not a new corpus")
    args=parser.parse_args()
    for key in ("archive","registry","media_root"):
        value=getattr(args,key)
        if value is not None:
            setattr(args,key,value.resolve(strict=True))
    campaign(args)

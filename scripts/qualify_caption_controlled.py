"""Bounded issue-81 controlled discrimination, using real native resources.

No experiment-reference material enters ordinary CLI/Studio inference.
The separately labeled oracle diagnostic uses fixture locations and a
test-only copy of genuine native rows; it cannot authorize production output.
No model replies, media identity, native observations or receipts are mocked.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tarfile
import time
import wave

from nvidia_transcribe import source_captions as captions, source_recovery as policy
from nvidia_transcribe import source_recovery_runtime as rt
from nvidia_transcribe.media import probe_media, visual_stream_index, extract_wav_segment
from nvidia_transcribe.moss_recording import (validate_moss_contract, _resource_identity,
    build_native_recording, SCHEMA as MOSS_SCHEMA, _token_budget)
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.qwen4_runtime import Qwen4Snapshot
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from scripts import qualify_caption_source as q
from scripts import build_caption_controls as controls

require, read, save, sha = q.require, q.read, q.save, q.sha
ARCHIVES = (
    ("483ffa26fcba679d99af1be669dc0c9252162bd664b1bcbd76245768f8eebc7b",
     "5150d7cbf9f5af17e670663e6638015864791ae94ee97de0671b9e365694efa2",39),
    ("c067bfede17ab9a3ed0cf469fad709e9edc646801426e5a3cad06939d682bf72",
     "2053cb35f4ed4f23f50a93f13e90c96e739aa82713f850e924368905e41dc318",522),
    ("ebcd50d5f41e575816e2586a83523361a29ad97229c163177de7b314b2eecddc",
     "0f979744394d728613bb3f3f244761b40d4b9a934f04e2f9cdd9d7fe225ce1ee",517),
)
LIMITS = {**q.LIMITS,"native_attempts_per_arm":80,"native_wall_s_per_arm":600,
          "native_work_tokens_per_arm":1000000,"elapsed_admission_s_per_arm":1800,
          "max_native_rows":90,"supplementary_moss_per_arm":24,
          "supplementary_seconds_per_arm":360,"fresh_full_asr":5,
          "max_media_duration_s":90,"max_arms":6}
HELD = ("held-fr-correct","held-zh-correct")
VARIANTS = ("held-fr-control","held-zh-control")
ROLES = ("asr","translation_review","visual_inspection","primary_translation",
         "fallback_translation","speech_activity","source_overlap","source_challenger","source_voice")


def authenticate(path, expected):
    archive_sha, manifest_sha, count = expected
    require(sha(path)==archive_sha,"Predecessor archive hash mismatch")
    selected={}
    with tarfile.open(path,"r:gz") as archive:
        members=archive.getmembers()
        names=[m.name for m in members]
        require(len(names)==len(set(names))==count+1 and all(m.isfile() for m in members),
                "Predecessor archive inventory")
        raw=archive.extractfile("manifest.json").read()
        require(hashlib.sha256(raw).hexdigest()==manifest_sha,"Predecessor manifest hash mismatch")
        index={x["path"]:x for x in json.loads(raw)["members"]}
        require(len(index)==count and set(index)|{"manifest.json"}==set(names),"Predecessor manifest inventory")
        for m in members:
            posix=PurePosixPath(m.name)
            require(not posix.is_absolute() and ".." not in posix.parts and str(posix)==m.name,
                    "Unsafe predecessor member")
            payload=archive.extractfile(m).read()
            if m.name!="manifest.json":
                require(len(payload)==index[m.name]["bytes"] and hashlib.sha256(payload).hexdigest()==index[m.name]["sha256"],
                        "Predecessor payload hash mismatch")
            if m.name in ("inventory.json","cohort.json","qualification/frozen.json"):
                selected[m.name]=json.loads(payload)
    return selected


def freeze(args, root):
    previous=[authenticate(p,e) for p,e in zip(args.prior,ARCHIVES)]
    exposed=set(previous[0]["inventory.json"]["exposed_parent_sha256"])
    for p in previous[1:]:
        exposed.update(i["media_sha256"] for i in p["qualification/frozen.json"]["items"].values())
    exposed.update(re.findall(r"[0-9a-f]{64}",json.dumps(previous[1]["cohort.json"]["exclusions"])))
    inventory=read(args.corpus/"inventory.json")
    require(set(inventory)=={f"{role}-{variant}" for role in controls.SCENES for variant in ("correct","control")},
            "Synthetic inventory mismatch")
    items={}
    for name,item in inventory.items():
        ref=args.corpus/item["scene"]/"reference.json"
        reference=read(ref)
        require(sha(ref)==item["reference_sha256"] and sha(item["media"])==item["media_sha256"]
                and item["media_sha256"]==reference["variants"][item["variant"]]["media_sha256"],
                "Synthetic frozen binding mismatch")
        require(reference["variants"]["correct"]["pcm_sha256"]==reference["variants"]["control"]["pcm_sha256"],
                "Synthetic counterfactual PCM mismatch")
        info=probe_media(item["media"],audio_stream_index=0)
        require(0<info.duration_s<=90 and visual_stream_index(Path(item["media"])) is not None,
                "Synthetic media admission")
        if name in HELD+VARIANTS:
            items[name]={**item,"duration_s":info.duration_s,"reference":str(ref)}
    natural={"status":"unavailable","reason":"No independently annotated unexposed natural excerpt admitted"}
    if args.natural_plan:
        plan=read(args.natural_plan)
        require(plan.get("status") in ("selected","unavailable"),"Natural plan status")
        if plan["status"]=="selected":
            # Original parent, not a renamed derivative. Reference is private
            # source-relative human annotation with explicit independence limits.
            parent=Path(plan["parent"]).resolve(strict=True)
            ref=Path(plan["reference"]).resolve(strict=True)
            require(sha(parent)==plan["parent_sha256"] and plan["parent_sha256"] not in exposed
                    and sha(ref)==plan["reference_sha256"] and bool(plan["exposure_basis"])
                    and bool(plan["annotation_basis"]) and plan["source_only_captions_verified"] is True
                    and plan["reference_independent_of_candidate"] is True and plan["audio_stream"]==0,
                    "Natural parent/reference admission")
            from nvidia_transcribe.specialist_translation import direction
            direction(plan["language"],"en")
            start,duration=plan["start_s"],plan["duration_s"]
            require(type(start) in (int,float) and type(duration) in (int,float)
                    and 0<=start and 20<=duration<=90
                    and start+duration<=probe_media(parent,audio_stream_index=0).duration_s,
                    "Natural excerpt bounds")
            media=root/"natural.mkv"
            controls.run(["ffmpeg","-nostdin","-v","error","-ss",str(start),"-i",str(parent),
                          "-t",str(duration),"-map","0:V:0","-map","0:a:0","-c:v","libx264",
                          "-threads","2","-c:a","pcm_s16le",str(media)])
            require(visual_stream_index(media) is not None and sha(parent)==plan["parent_sha256"],
                    "Natural derived media binding")
            natural={**plan,"media_sha256":sha(media),"reference":str(ref),"media":str(media),
                     "lineage":"unexposed_parent_bounded_natural_excerpt"}
            items["natural"]={"media":str(media),"media_sha256":sha(media),"language":plan["language"],
                              "audio_stream":0,"reference":str(ref),"duration_s":probe_media(media,audio_stream_index=0).duration_s,
                              "lineage":natural["lineage"]}
        else:
            require(isinstance(plan.get("reason"),str) and plan["reason"].strip(),"Natural absence reason")
            natural=plan
    registry=load_model_resources(args.registry)
    bindings={role:registry.resolve(role,require_local_paths=True).fingerprint()
              for role in ROLES if role in registry.roles}
    require(set(ROLES[:-1])<=set(bindings),"Missing selected resource")
    runtime=Qwen4Snapshot.observe(registry.resolve("translation_review"))
    prior=previous[2]["qualification/frozen.json"]
    require(bindings==prior["bindings"] and runtime.identity==prior["qwen_runtime_identity"]
            and sha(args.registry)==prior["registry_sha256"],"Prior admitted resource identity changed")
    arms=[[HELD[0],"auto","cli"],[HELD[0],"multimodal","cli"],
          [HELD[1],"multimodal","studio"],[HELD[1],"auto","studio"]]
    if natural["status"]=="selected":
        arms.extend([["natural","auto","studio"],["natural","multimodal","studio"]])
        stage_controls=list(VARIANTS)
    else:
        arms.extend([[v,"multimodal","studio"] for v in VARIANTS])
        stage_controls=[]
    frozen={"schema":"nemovox-81-controlled/v1","items":items,"arms":arms,
            "stage_controls":stage_controls,"natural":natural,
            "corpus_inventory_sha256":sha(args.corpus/"inventory.json"),
            "generator_sha256":sha(Path(controls.__file__)),
            "archive_identities":[list(a) for a in ARCHIVES],
            "registry_sha256":sha(args.registry),"bindings":bindings,
            "qwen_runtime_identity":runtime.identity,"qwen_receipt":runtime.receipt(),
            "limits":LIMITS,"settings":q.SETTINGS,"started_unix":time.time()}
    save(root/"frozen.json",frozen)
    return frozen


def admitted(root, frozen, item=None):
    require(time.time()-frozen["started_unix"]<LIMITS["campaign_admission_s"],"Campaign admission time")
    require(read(root/"frozen.json")==frozen,"Frozen campaign changed")
    if item:
        require(sha(item["media"])==item["media_sha256"],"Media changed")
        if "reference_sha256" in item:
            require(sha(item["reference"])==item["reference_sha256"],"Reference changed")


def terminal_meter(path):
    meter=read(path)
    records=meter["attempts"]+meter["moss_crops"]+meter.get("mt_batches",[])+meter.get("whole_moss",[])
    require(all(x["state"]=="terminal" for x in records),"Unknown physical attempt")
    cost=[x["receipt"] for x in meter["attempts"]]
    require(len(cost)<=LIMITS["native_attempts_per_arm"]
            and sum(x["wall_s"] for x in cost)<=LIMITS["native_wall_s_per_arm"]
            and sum(x["uncached_prompt_tokens"]+x["output_tokens"] for x in cost)<=LIMITS["native_work_tokens_per_arm"]
            and len(meter["moss_crops"])<=LIMITS["supplementary_moss_per_arm"]
            and sum(x["duration_s"] for x in meter["moss_crops"])<=LIMITS["supplementary_seconds_per_arm"]
            and len(meter.get("mt_batches",[]))<=2,"Terminal physical budget exceeded")
    return meter


def early_cost(doc):
    attempts=[a for r in doc["body"]["records"] for a in
              r["observation"].get("model_receipt",{}).get("completion_attempts",[])]
    result={"attempts":len(attempts),"wall_s":sum(x["wall_s"] for x in attempts),
            "work_tokens":sum(x["uncached_prompt_tokens"]+x["output_tokens"] for x in attempts)}
    require(result["attempts"]<=captions.MAX_WINDOWS and result["wall_s"]<=captions.MAX_NATIVE_WALL
            and result["work_tokens"]<=captions.MAX_WORK,"Early caption terminal ceiling")
    return result


def prep(root, role, item, registry):
    specimen=root/role
    specimen.mkdir()
    path=specimen/"native"
    q.run_cli(["process-media",item["media"],"--output-dir",str(path),"--source-language",
               item["language"],"--audio-stream",str(item["audio_stream"])],
              q.env_for(root,registry,specimen/"prepare-meter.json","prepare"),specimen/"prepare.log")
    n=read(path/"recording.contract.json")
    validate_moss_contract(n,media_path=item["media"],source_language=item["language"])
    require(len(n["utterances"])<=LIMITS["max_native_rows"],"Native row ceiling")
    meter=terminal_meter(specimen/"prepare-meter.json")
    require(len(meter["whole_moss"])==1 and meter["whole_moss"][0]["resume"]!="reused"
            and meter["whole_moss"][0]["contract_sha256"]==sha(path/"recording.contract.json"),
            "Fresh whole MOSS receipt mismatch")
    save(specimen/"native-binding.json",{"contract_sha256":sha(path/"recording.contract.json"),
                                        "media_sha256":item["media_sha256"]})
    return path,n


def run_arm(root, role, mode, route, item, prepared, native, registry):
    arm=root/role/mode
    arm.mkdir()
    path=prepared/"recording.contract.json"
    native_sha=sha(path)
    save(arm/"intent.json",{"native_sha256":native_sha,"media_sha256":item["media_sha256"],"mode":mode,"route":route})
    if route=="cli":
        out=arm/"output"
        q.run_cli(["generate-subtitles",item["media"],"--recording-contract",str(path),
                   "--output-dir",str(out),"--source-language",item["language"],"--source-quality",mode,
                   "--translator","specialist","--translation-review","balanced","--review-evidence","auto",
                   "--review-context","bilingual","--review-evidence-per-batch","1","--style","natural",
                   "--target-language","en","--formats","srt,ass"],
                  q.env_for(root,registry,arm/"meter.json","arm"),arm/"execution.log")
    else:
        out=q.studio_arm(root,item,prepared,mode,arm,registry)
    require(sha(path)==native_sha and sha(item["media"])==item["media_sha256"],"Frozen inputs changed")
    q.verify_output(out,native,mode,arm)
    terminal_meter(arm/"meter.json")
    result=read(arm/"result.json")
    require(result["total_wall_time_s"]<=LIMITS["elapsed_admission_s_per_arm"],"Terminal elapsed ceiling")
    if mode=="multimodal":
        doc=read(out/"canonical-source.contract.json")["source_interpretation"]["acquisition"]["caption_document"]
        save(arm/"early-cost.json",early_cost(doc))
    return result


def stage_process(root, role, kind, item, prepared, registry, positive_output=None):
    dest=root/role/kind
    dest.mkdir()
    env=q.env_for(root,registry,dest/"meter.json","diagnostic")
    args=[sys.executable,"-m","scripts.qualify_caption_controlled","child",kind,
          "--root",str(dest),"--media",item["media"],"--native",str(prepared/"recording.contract.json")]
    if kind=="oracle":
        args+=["--reference",item["reference"],"--prior-output",str(positive_output)]
    with (dest/"execution.log").open("xb") as log:
        proc=subprocess.run(args,env=env,stdout=log,stderr=subprocess.STDOUT)
    require(proc.returncode==0,"Controlled stage failed; preserve evidence, no replay")
    terminal_meter(dest/"meter.json")


def get_resources():
    registry=load_model_resources(os.environ["NEMOVOX_MODEL_RESOURCES"])
    return {r:registry.resolve(r,require_local_paths=True) for r in ROLES if r in registry.roles}


def validated_oracle_case(receipts, crop, window, language, moss_identity,
                          independent_identity, check_path):
    """Read genuine supplementary receipts without invoking either recognizer.

    The original recording source metadata and raw generation must reproduce
    the exact archived contract. Validate the *supplementary* type, never
    relax primary admission and never rekey a retained checkpoint.
    """
    recognition=receipts/"recognition"
    cp=recognition/"recording.contract.json"
    raw_path=recognition/"native-dialogue.raw.json"
    manifest_path=recognition/"manifest.json"
    manifest=read(manifest_path)
    observed=read(cp)
    raw=read(raw_path)
    crop_sha=sha(crop)
    seconds=(window["end_sample"]-window["start_sample"])/policy.RATE
    key={"schema":MOSS_SCHEMA,"media_sha256":crop_sha,"stream":0,
         "language":language,"resource":moss_identity,"geometry":"whole_recording",
         "observation_policy":"nemovox-supplementary-moss/v1"}
    require(manifest["key"]==key and sha(cp)==manifest["recording_sha256"]
            and sha(raw_path)==manifest["generation_file_sha256"]
            and manifest["decoded_duration_s"]==round(seconds,6)
            and raw.get("device")=="cuda:0" and raw.get("dtype")=="torch.bfloat16"
            and raw.get("max_new_tokens")==_token_budget(manifest["decoded_duration_s"]),
            "Oracle supplementary generation/manifest identity")
    validate_moss_contract(observed,media_path=crop,source_language=language,supplementary=True)
    require(observed==build_native_recording(observed["source"],language,moss_identity,raw,
                manifest["decoded_duration_s"],manifest["audio_sha256"],supplementary=True),
            "Oracle raw generation does not reproduce supplementary contract")
    independent_path=receipts/"independent.json"
    independent_receipt=read(independent_path)
    independent_key={"identity":independent_identity,"inputs":{"language":language},
                     "pcm_sha256":{window["id"]:crop_sha},"item_ids":[window["id"]]}
    independent_raw=independent_receipt["raw"]
    require(independent_receipt["key"]==independent_key
            and independent_receipt["digest"]==policy.digest(independent_raw)
            and independent_raw["device"]=="cpu"
            and set(independent_raw["result"])=={window["id"]},
            "Oracle independent receipt identity")
    independent=independent_raw["result"][window["id"]]
    require(extract_wav_segment(crop,start_s=0,duration_s=seconds,out_wav=check_path,audio_stream_index=0)==round(seconds,6)
            and sha(check_path)==observed["native_dialogue"]["audio_sha256"]==manifest["audio_sha256"]
            and observed["model_provenance"]["resource_identity"]==moss_identity
            and independent["duration_s"]==round(seconds,6)
            and independent["language"]==language,"Oracle crop receipt identity")
    with wave.open(str(crop),"rb") as x,wave.open(str(check_path),"rb") as y:
        require((x.getnchannels(),x.getsampwidth(),x.getframerate(),x.getnframes())==
                (y.getnchannels(),y.getsampwidth(),y.getframerate(),y.getnframes())
                and x.readframes(x.getnframes())==y.readframes(y.getnframes()),"Oracle worker PCM mismatch")
    m,mi=rt.project(observed["utterances"],window)
    p,pi=rt.project(independent["segments"],window,independent=True)
    return {"window":window,"crop_sha256":crop_sha,"moss":m,"independent":p,
            "invalid_moss":mi,"invalid_independent":pi,
            "receipt_binding":{"moss_manifest_sha256":sha(manifest_path),
                               "moss_recording_sha256":sha(cp),
                               "moss_generation_file_sha256":sha(raw_path),
                               "independent_receipt_sha256":sha(independent_path),
                               "decoded_audio_sha256":sha(check_path),
                               "supplementary_type_validated":True}}


def retained_visual_records(retained,native,planned,stream,runtime):
    from nvidia_transcribe.review_evidence import visual_seeks
    records=read(retained/"oracle-visual.json")
    require([r["window"] for r in records]==planned and len(records)==2,
            "Retained oracle window inventory")
    meter=terminal_meter(retained/"meter.json")
    require(len(meter["attempts"])==2 and len(meter["moss_crops"])==1
            and not meter.get("mt_batches") and not meter.get("whole_moss"),
            "Unexpected original oracle execution boundary")
    attempts=[]
    for record in records:
        o=record["observation"]
        require(o["status"]=="observed" and o["provider"]["visual_resource"]==runtime
                and [f["requested_seek_s"] for f in o["frames"]]==
                [round(x,3) for x in visual_seeks(*record["window"],
                    native["native_dialogue"]["decoded_duration_s"],6,captions.CAPTION_FOCUS)],
                "Retained oracle frame/runtime identity")
        attempts.extend(o["model_receipt"]["completion_attempts"])
    require(attempts==[x["receipt"] for x in meter["attempts"]],
            "Retained oracle visual attempt receipts")
    require(captions.project(native,records,stream)==read(retained/"oracle-projection-native.json"),
            "Retained oracle native projection changed")
    return records


def oracle(args,native,resources,life,presentation,*,retained=None):
    """Fixed-location capability challenge, explicitly not production routing."""
    from nvidia_transcribe.review_evidence import ReviewEvidenceProvider, visual_seeks
    from nvidia_transcribe.translation import translate_utterances, TranslationConfig
    from nvidia_transcribe.specialist_translation import validate_translated_rows
    root=args.root
    ref=read(args.reference)
    duration=native["native_dialogue"]["decoded_duration_s"]
    old=read(args.prior_output/"canonical-source.contract.json")["source_interpretation"]["acquisition"]
    stream=visual_stream_index(args.media)
    records=[]
    events={e["slot"]:e for e in ref["events"] if e["speaker"]==0}
    # Two predeclared locations: lexical and short reaction; no reference
    # characters, English or synthetic fault data enter the visual request.
    planned=[[max(0.,events[slot]["start_s"]-.15),min(duration,events[slot]["end_s"]+.5)]
             for slot in (1,2)]
    intent={"kind":"oracle_locations_not_production_routing","windows":planned,
            "native_sha256":sha(args.native),"reference_sha256":sha(args.reference)}
    save(root/"oracle-intent.json",intent)
    if retained is not None:
        require(intent==read(retained/"oracle-intent.json"),"Original oracle intent changed")
        runtime=old["caption_document"]["body"]["binding"]["runtime"]
        records=retained_visual_records(retained,native,planned,stream,runtime)
        save(root/"oracle-visual.json",records)
        save(root/"retained-visual-binding.json",{"original_visual_sha256":sha(retained/"oracle-visual.json"),
            "original_meter_sha256":sha(retained/"meter.json"),"physical_calls_new":0})
    else:
        with managed_text_client(life,resources["translation_review"],timeout_s=180,
                                reasoning_effort="xhigh",wire_protocol="ninfer_messages") as client:
            client.bind_native_attempt_journal(root/"oracle-visual.json")
            provider=ReviewEvidenceProvider(media_path=args.media,contract=native,lifecycle=life,
                        review_resource=resources["translation_review"],visual_resource=resources["visual_inspection"],
                        acoustic_resource=None,review_client=client,presentation_observations=presentation)
            for w in planned:
                wanted=[round(x,3) for x in visual_seeks(*w,duration,provider.max_frames,captions.CAPTION_FOCUS)]
                matches=[r for r in old["caption_document"]["body"]["records"]
                         if r["observation"]["status"]=="observed" and r["window"]==w
                         and [f["requested_seek_s"] for f in r["observation"]["frames"]]==wanted]
                if matches:
                    record=matches[0]
                else:
                    obs=provider.inspect_caption_window(w)
                    record={"window":w,"observation":{**obs,"provider":provider.identity}}
                records.append(record)
                save(root/"oracle-visual.json",records)
    # Authenticate observations against the *unmodified* recording before any
    # experimental fault. Reference metadata is absent from the receipts.
    save(root/"oracle-projection-native.json",captions.project(native,records,stream))
    target=events[2]
    span=[target["start_s"],target["end_s"]]
    def intersect(row,event):
        return policy.overlap(policy.interval(row),[event["start_s"],event["end_s"]])>.05
    def owned(slot):
        selected=[r for r in native["utterances"] if intersect(r,events[slot])]
        return [r for r in selected if not any(intersect(r,e) for i,e in events.items() if i!=slot)]
    # Separate deliberately altered row inventory from the genuine contract.
    # Never pass it to MOSS, production ledger validation or CLI.
    fault=deepcopy(native)
    rows=owned(2)
    hit=[r for r in native["utterances"] if intersect(r,target)]
    omission_ok=len(rows)==len(hit)
    if omission_ok:
        ids={r["id"] for r in rows}
        fault["utterances"]=[r for r in fault["utterances"] if r["id"] not in ids]
        save(root/"fault-omission.json",{"type":"test_only_omission","removed_ids":sorted(ids),
             "actual_native_omission":not ids,"native_sha256":sha(args.native),"test_rows":fault["utterances"]})
    projected=captions.project(fault,records,stream)
    save(root/"fault-omission-projection.json",projected)
    if retained is not None:
        require(omission_ok and read(root/"fault-omission.json")==read(retained/"fault-omission.json")
                and projected==read(retained/"fault-omission-projection.json"),
                "Original test-only omission/projection changed")
    # Two fixed margins, no outcome-conditioned recrop. Both actual acoustic
    # models receive PCM only. The known timing is an oracle diagnostic.
    parent=root/"parent.wav"
    got=extract_wav_segment(args.media,start_s=0,duration_s=probe_media(args.media,audio_stream_index=0).duration_s,
                            out_wav=parent,audio_stream_index=0)
    require(got==duration and sha(parent)==native["native_dialogue"]["audio_sha256"],"Oracle parent PCM mismatch")
    independent_identity=rt.worker_identity(resources["source_challenger"])
    moss_identity=_resource_identity(resources["asr"])
    cases=[]
    for name,pad in (("context",1.75),("localized",.25)):
        lo=max(0,round((span[0]-pad)*policy.RATE));hi=min(round(duration*policy.RATE),round((span[1]+pad)*policy.RATE))
        w={"id":"crop-"+policy.digest([lo,hi])[:16],"start_sample":lo,"end_sample":hi,
           "reasons":[{"kind":"caption","interval":span,"native_ids":[],"caption_candidate_id":c["id"]}
                      for c in projected["candidates"] if c["kind"] in ("uncovered","adjacent_unresolved")
                      and any(lo/policy.RATE<=p["seek_s"]<=hi/policy.RATE for p in c["points"])]}
        folder=root/name
        folder.mkdir()
        crop=folder/"crop.wav";rt.pcm_slice(parent,crop,lo,hi)
        retained_context=retained is not None and name=="context"
        receipt_root=retained/"context" if retained_context else folder
        save(folder/"acoustic-intent.json",{"window":w,"crop_sha256":sha(crop),
             "acquisition":"retained_no_worker" if retained_context else "fresh_once"})
        if not retained_context:
            # Persist the independent worker intent before the physical call.
            # Any interrupted intent remains unknown; never repeat the crop.
            save(folder/"independent-state.json",{"state":"unknown","crop_sha256":sha(crop)})
            rt.worker(resources["source_challenger"],independent_identity,
                   {"items":[{"id":w["id"],"path":str(crop)}],"language":native["source_language"]},
                   folder/"independent.json",False)
            save(folder/"independent-state.json",{"state":"terminal","crop_sha256":sha(crop),
                   "receipt_sha256":sha(folder/"independent.json")})
            result=rt.process_moss_media(crop,output_dir=folder/"recognition",resource=resources["asr"],
                       lifecycle=life,source_language=native["source_language"],audio_stream_index=0,
                       resume=False,supplementary=True)
            require(result["resume"]=="computed","Unexpected oracle supplementary reuse")
        case=validated_oracle_case(receipt_root,crop,w,native["source_language"],
                                   moss_identity,independent_identity,folder/"check.wav")
        case["acquisition"]="retained_no_worker" if retained_context else "fresh_once"
        cases.append(case);save(folder/"observations.json",case)
        if omission_ok:
            speech=old["caption_speech_intervals"]
            overlap=old["overlap_intervals"]
            ordinary,od=policy.reconcile(fault,[case],speech,overlap,caption_candidates=[])
            candidate,cd=policy.reconcile(fault,[case],speech,overlap,caption_candidates=projected["candidates"])
            save(folder/"test-only-admission.json",{"ordinary_rows":ordinary,"ordinary_decisions":od,
                    "caption_rows":candidate,"caption_decisions":cd,"fixture_omission":True,
                    "scope":"oracle_geometry_and_test_rows_not_production"})
    # Forced lexical fault only on a uniquely isolated genuine native owner.
    # Both the baseline primary and optional literal are translated by actual
    # specialist MT. This is a controlled component test, not delivered output.
    selected=owned(1)
    if len(selected)==1 and len([r for r in native["utterances"] if intersect(r,events[1])])==1:
        fault=deepcopy(native)
        owner=next(r for r in fault["utterances"] if r["id"]==selected[0]["id"])
        owner["source_text"]=ref["fault_text"]
        fault_projection=captions.project(fault,records,stream)
        bound=captions.bind_rows(fault["utterances"],fault_projection["candidates"],cases)
        row=next(r for r in bound if r["id"]==owner["id"])
        save(root/"test-only-lexical-input.json",{"native_sha256":sha(args.native),"owner":owner["id"],
                "injected_row":owner,"projection":fault_projection,"bound_row":row})
        if captions.mt_alternatives([row]):
            translated,summary=translate_utterances([row],source_language=native["source_language"],
                     config=TranslationConfig(),lifecycle=life,specialist_resources=resources,
                     checkpoint_path=root/"oracle-mt.json",resume=False)
            validate_translated_rows(translated,summary)
            save(root/"test-only-lexical-mt.json",{"rows":translated,"summary":summary})
    else:
        save(root/"test-only-lexical-unavailable.json",{"reason":"No isolated genuine native owner"})
    save(root/"diagnostic-status.json",{"status":"COMPLETE_PENDING_CENTRAL","omission_testable":omission_ok,
                                        "oracle_windows":planned,"geometry_cases":2,
                                        "retained_context":retained is not None,
                                        "lexical_mt_produced":(root/"test-only-lexical-mt.json").is_file()})


def child_stage(argv):
    parser=argparse.ArgumentParser()
    parser.add_argument("kind",choices=("stage-control","oracle"))
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--media",type=Path,required=True)
    parser.add_argument("--native",type=Path,required=True)
    parser.add_argument("--reference",type=Path)
    parser.add_argument("--prior-output",type=Path)
    args=parser.parse_args(argv)
    native=read(args.native)
    validate_moss_contract(native,media_path=args.media)
    resources=get_resources()
    life=ModelLifecycle()
    from nvidia_transcribe.presentation import observe_media
    presentation=observe_media(args.media,native["source"])
    save(args.root/"presentation.json",presentation)
    if args.kind=="stage-control":
        contract,report,resume=rt.recover_source(native,media_path=args.media,resources=resources,
                        lifecycle=life,output_dir=args.root,resume=False,
                        caption_options={"presentation":presentation,"max_frames":6,"thinking_budget":1024})
        rt.validate_interpretation(contract)
        require(contract["source_interpretation"]["native_utterances"]==native["utterances"],"Native ledger changed")
        save(args.root/"canonical-source.contract.json",contract)
        save(args.root/"source-quality.json",report)
        save(args.root/"early-cost.json",early_cost(contract["source_interpretation"]["acquisition"]["caption_document"]))
    else:
        oracle(args,native,resources,life,presentation)
    return 0


def campaign(args):
    root=args.run_root.resolve()
    root.mkdir(mode=0o700,exist_ok=False)
    outcome={"status":"PARTIAL_BLOCKED","arms":{},"stage_controls":{},"oracle":{}}
    save(root/"status.json",outcome)
    try:
        frozen=freeze(args,root)
        prepared={}
        for role,item in frozen["items"].items():
            admitted(root,frozen,item)
            prepared[role]=prep(root,role,item,args.registry)
        require(len(prepared)<=LIMITS["fresh_full_asr"],"Fresh whole recording ceiling")
        for role,mode,route in frozen["arms"]:
            item=frozen["items"][role];admitted(root,frozen,item)
            path,native=prepared[role]
            run_arm(root,role,mode,route,item,path,native,args.registry)
            outcome["arms"][role+"/"+mode]="COMPLETE_PENDING_CENTRAL"
            save(root/"status.json",outcome)
        for role in frozen["stage_controls"]:
            item=frozen["items"][role];admitted(root,frozen,item)
            stage_process(root,role,"stage-control",item,prepared[role][0],args.registry)
            outcome["stage_controls"][role]="COMPLETE_PENDING_CENTRAL"
            save(root/"status.json",outcome)
        for role in HELD+tuple(["natural"] if frozen["natural"]["status"]=="selected" else []):
            q.pair(root/role, "novel_caption" if role==HELD[1] else role)
        for role in HELD:
            item=frozen["items"][role];admitted(root,frozen,item)
            output=Path(read(root/role/"multimodal"/"result.json")["output"])
            stage_process(root,role,"oracle",item,prepared[role][0],args.registry,positive_output=output)
            outcome["oracle"][role]="COMPLETE_PENDING_CENTRAL"
            save(root/"status.json",outcome)
        for role,item in frozen["items"].items():
            require(sha(item["media"])==item["media_sha256"],"Media changed")
            require(sha(prepared[role][0]/"recording.contract.json")==read(root/role/"native-binding.json")["contract_sha256"],
                    "Prepared native changed")
        outcome["status"]="COMPLETE_PENDING_CENTRAL" if frozen["natural"]["status"]=="selected" else "PARTIAL_BLOCKED_NATURAL"
    except BaseException as exc:
        outcome.update(status="PARTIAL_BLOCKED",terminal_error={"type":type(exc).__name__,"detail":str(exc),"no_replay":True})
        raise
    finally:
        save(root/"status.json",outcome)


if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="child":
        raise SystemExit(q.child(sys.argv[2:],entrypoint=child_stage))
    parser=argparse.ArgumentParser()
    parser.add_argument("--prior",type=Path,nargs=3,required=True)
    parser.add_argument("--corpus",type=Path,required=True)
    parser.add_argument("--registry",type=Path,required=True)
    parser.add_argument("--run-root",type=Path,required=True)
    parser.add_argument("--natural-plan",type=Path)
    args=parser.parse_args()
    args.prior=[p.resolve(strict=True) for p in args.prior]
    for key in ("corpus","registry","natural_plan"):
        value=getattr(args,key)
        if value is not None:
            setattr(args,key,value.resolve(strict=True))
    campaign(args)

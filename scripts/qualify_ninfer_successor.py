"""Bounded #67 live engineering qualification of the selected native route.

Synthetic input, real proposal/comparison/visual acquisition, no fake provider
responses. This is not a comparative model evaluation or production activation.
The production transport and lifecycle retain control of admission, native
terminal reconciliation and release. Raw observations stay private.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from unittest.mock import patch

from nvidia_transcribe import connected_units as cu
from nvidia_transcribe import ninfer_messages_client as native
from nvidia_transcribe import review_execution as re
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.selected_models import QWEN4_PORT
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, ResourceLifecycleError, managed_text_client
from nvidia_transcribe.review_evidence import ReviewEvidenceProvider
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig, StageInference
from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances
from nvidia_transcribe.subtitles import SubtitleConfig, render_subtitles

BASE_REGISTRY="830d942b63bec5bb2832790a493284c4ceedc0bc536140f95147b1ad2afcb0af"
LIFECYCLE="801694bacc872457a91688e091a5c2dc001f5e2765a26f2d31d973c0d845392f"
ASSETS={
    "engine":"d6937ec4494504271832f45ed94e07230dcc6cfb43d1fab55da2936795913184",
    "config":"3e0fa315796ea0874836ff4d745d900af0026907b616a81cd234a11528cc4332",
    "checkpoint":"7bc003cc38e087cd948caba1e297236577c14c076fbd853503aee3589530c072",
}
SERVER_SOURCE="dc60e8e94c3562386389b3ded024223e7000ffd1"
MAX_POSTS=6
MAX_REVIEW_POSTS=4
MAX_OUTPUT=4*8192+512+3072
ADMISSION_S=600


def need(condition, code):
    if not condition:
        raise ValueError(code)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes(),object_pairs_hook=re._unique)


def write(path, obj):
    data=obj if isinstance(obj,bytes) else json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False).encode()+b"\n"
    fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,"wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def git(root,*args):
    return subprocess.check_output(["git","-C",str(root),*args],text=True).strip()


def fixture():
    # The MOSS-shaped timings and joined MT are fabricated test inputs, not
    # observations of an audio recording. Atomic owner precedes singleton.
    examples=[
        ("Le médecin a appelé","The pharmacist called",1.,2.),
        ("le pharmacien.","the doctor.",2.1,3.),
        ("La clé est sous le tapis.","The key is on the mat.",5.,6.),
        ("Elle a fermé la porte.","She closed the door.",8.,9.),
    ]
    rows=[]
    for i,(source,primary,start,end) in enumerate(examples):
        uid=f"event-{i:05d}"
        rows.append({"id":uid,"source_text":source,"speaker_id":"S01",
            "source_start":start,"source_end":end,"translated_text":primary,
            "machine_translated_text":primary,"grouped_utterance_ids":[uid],
            "timestamp_provenance":{"backend":"moss_events","native_event_index":i,
                                    "timing_status":"observed_segment"}})
    groups=cu.nominate(rows)
    need(len(groups)==1 and [r["id"] for r in groups[0]]==[r["id"] for r in rows[:2]],"synthetic_geometry")
    record={**cu.request_record(groups[0],[]),"joint_mt":"The doctor called the pharmacist.","joint_input_tokens":20}
    for r in groups[0]:
        r["translation_unit_candidate"]=deepcopy(record)
    need(cu.groups(rows)==[[0,1],[2],[3]],"synthetic_partition")
    return rows


def no_review_recovery_or_retry(report):
    """Check actual recovery receipt collections and their execution counters."""
    return (report["completion_retries"] == 0
            and report["comparison_recoveries"] == []
            and report["proposal_recoveries"] == []
            and report["review_execution"]["recovery_comparison_requests"] == 0
            and report["review_execution"]["evidence_proposal_recovery_requests"] == 0)


def lineage_matches(selected, lineage):
    """Exact unsplit synthetic witness allocation, including grouped continuations.

    This qualification fixture has short English allocations and no overlay.
    Require exactly one lineage row per occurrence and exactly one display event
    per admitted group. Do not use this as a general renderer validator for
    split/redistributed or overflow cues.
    """
    by_id = {r["id"]: r for r in selected}
    if len(by_id) != len(selected) or len(lineage) != len(by_id):
        return False
    if {r["occurrence_id"] for r in lineage} != set(by_id):
        return False
    position = {r["id"]: i for i, r in enumerate(selected)}
    events = {}
    for r in lineage:
        events.setdefault(r["display_event_id"], []).append(r)
    for records in events.values():
        ids = records[0]["display_occurrence_ids"]
        if (not isinstance(ids, list) or not ids or len(ids) != len(records)
                or len(set(ids)) != len(ids) or not set(ids) <= set(by_id)
                or {r["occurrence_id"] for r in records} != set(ids)):
            return False
        indices = [position[uid] for uid in ids]
        if indices != list(range(indices[0], indices[0] + len(ids))):
            return False
        unit = by_id[ids[0]].get("translation_unit")
        if not isinstance(unit, dict):
            return False
        unit_ids = [x["id"] for x in unit["constituents"]]
        if not set(ids) <= set(unit_ids):
            return False
        if any(by_id[uid].get("translation_unit") != unit for uid in ids):
            return False
        if len(ids) > 1 and unit["selection"] != "jointly_adjudicated":
            return False
        allocation = [by_id[ids[0]]["source_start"], by_id[ids[-1]]["source_end"]]
        text = " ".join(" ".join(by_id[uid]["translated_text"].split()) for uid in ids)
        for r in records:
            row = by_id[r["occurrence_id"]]
            interval = [row["source_start"], row["source_end"]]
            if (r["disposition"] != "displayed" or r["display_occurrence_ids"] != ids
                    or r["translation_unit_id"] != unit["unit_id"]
                    or r["unit_occurrence_ids"] != unit_ids
                    or r["actual_event_interval"] != interval
                    or r["effective_event_interval"] != interval
                    or r["display_allocation_interval"] != allocation
                    or r["display_interval"] != records[0]["display_interval"]
                    or ("display_grouped_continuation" in r["conflicts"]) != (len(ids) > 1)
                    or r.get("display_text_segments")
                    or " ".join(r["text"].split()) != text):
                return False
    return True


def prepare_registry(source,template,dest):
    raw=Path(source).read_bytes()
    need(sha(raw)==BASE_REGISTRY,"deployed_registry_drift")
    original=read_json(source)
    candidate=deepcopy(original)
    candidate["resources"]["qwen4_local"]=read_json(template)["resources"]["qwen4_local"]
    need(candidate["roles"]["translation_review"]=="qwen4_local","unexpected_review_binding")
    write(dest,candidate)
    return sha(Path(dest).read_bytes())


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--expected-commit",required=True)
    p.add_argument("--registry",required=True)
    p.add_argument("--lifecycle",required=True)
    p.add_argument("--lock",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--execute",action="store_true")
    args=p.parse_args()
    os.umask(0o077)
    root=Path(__file__).resolve().parents[1]
    need(git(root,"rev-parse","HEAD")==args.expected_commit,"candidate_identity")
    subprocess.run(["git","-C",str(root),"diff","--quiet","HEAD","--"],check=True)
    out=Path(args.output).absolute()
    parent=out.parent.resolve(strict=True)
    need(not any((q/".git").exists() for q in (parent,*parent.parents)),"private_output_outside_git")
    out=parent/out.name
    out.mkdir(mode=0o700)
    need(sha(Path(args.lifecycle).read_bytes())==LIFECYCLE,"lifecycle_drift")
    lock=Path(args.lock).resolve(strict=True)
    need(lock.is_file() and lock.stat().st_uid==os.getuid() and not lock.stat().st_mode&0o077,"shared_lock_identity")
    manager=ModelLifecycle(config_path=args.lifecycle,lock_path=lock)
    need(not manager.selected_journal.exists(),"existing_owned_journal")
    from nvidia_transcribe.owned_model_unit import listeners
    need(not listeners(QWEN4_PORT) and not listeners(18081),"existing_listener")
    registry=out/"candidate-registry.json"
    registry_sha=prepare_registry(args.registry,root/"configs/model-resources.example.json",registry)
    resources=load_model_resources(registry)
    resource=resources.resolve("translation_review",require_local_paths=True)
    visual=resources.resolve("visual_inspection",require_local_paths=True)
    need(resource.adapter=="ninfer_qwen4" and visual.fingerprint()==resource.fingerprint(),"selected_role_binding")
    rows=fixture()
    write(out/"synthetic-input.json",{"synthetic":True,"rows":rows})
    # A generated, non-user-media clip, no ASR/MT service involved.
    video=out/"synthetic.mp4"
    subprocess.run(["ffmpeg","-nostdin","-v","error","-n","-f","lavfi","-i",
        "color=c=red:s=320x240:r=10:d=10","-an","-c:v","libx264","-pix_fmt","yuv420p",str(video)],check=True,timeout=60)
    media_sha=sha(video.read_bytes())
    contract={"source":{"path":str(video),"content_sha256":media_sha,"duration_s":10.},
              "native_dialogue":{"decoded_duration_s":10.},"source_language":"fr","utterances":rows}
    cfg=TranslationReviewConfig(profile="balanced",wire_protocol="ninfer_messages",
        thinking_budget=2048,reasoning_effort="xhigh",max_tokens=8192,
        timeout_s=120.,base_url=resource.endpoint,model=resource.model,
        max_evidence_requests_per_batch=0,
        semantic_processing=SemanticProcessingConfig(
            proposal=StageInference("xhigh",2048,8192),
            comparison=StageInference("xhigh",1024,8192)))
    checkpoint=out/"translation-review.checkpoint.json"
    checks={};physical=[];logical=[];stage="review";selected=None;report=None
    started=time.monotonic()
    original_read=native.read_response

    def observed_read(http,method,path,**kw):
        need(method=="POST" and path=="/v1/messages","unexpected_transport")
        body=kw["content"];payload=json.loads(body)
        cap=payload["max_tokens"]
        need(len(physical)<MAX_POSTS and (stage!="review" or sum(r["stage"]=="review" for r in physical)<MAX_REVIEW_POSTS)
             and sum(r["cap"] for r in physical)+cap<=MAX_OUTPUT
             and time.monotonic()-started<ADMISSION_S,"physical_admission_ceiling")
        # Observe the actual wire buffer, without substituting a response or
        # reading past the production transport's bounded response reader.
        rec={"sequence":len(physical)+1,"stage":stage,"cap":cap,"request_sha256":sha(body)}
        physical.append(rec)
        dest=out/f"physical-{rec['sequence']:02d}"
        dest.mkdir(mode=0o700)
        write(dest/"request.http.json",body)
        pending=client.attempt_journal.pending
        intent=read_json(pending)
        need(intent["request_sha256"]==rec["request_sha256"],"intent_wire_binding")
        write(dest/"intent.json",pending.read_bytes())
        status,reply=original_read(http,method,path,**kw)
        write(dest/"response.http.json",reply)
        rec.update(status=status,response_sha256=sha(reply))
        return status,reply

    try:
        with managed_text_client(manager,resource,timeout_s=120.,reasoning_effort="xhigh",
                                 wire_protocol="ninfer_messages") as client:
            runtime=client.execution_receipt
            # This historical #67 protocol explicitly froze content hashes.
            # Do not reinterpret installation continuity as that authority.
            need(all(runtime["files"][k].get("sha256")==v for k,v in ASSETS.items()),
                 "historical_content_bound_protocol_requires_original_producer")
            need(runtime["observed_source"] and runtime["observed_source"]["commit"]==SERVER_SOURCE,"server_source_drift")
            write(out/"preflight.json",{"commit":args.expected_commit,"tree":git(root,"rev-parse","HEAD^{tree}"),
                "runtime":runtime,"registry_sha256":registry_sha,"media_sha256":media_sha,
                "max_posts":MAX_POSTS,"max_review_posts":MAX_REVIEW_POSTS,"max_output":MAX_OUTPUT,
                "admission_s":ADMISSION_S,"synthetic":True,"execute":args.execute})
            if not args.execute:
                return 0
            actual_complete=client.complete
            def observe_complete(**kw):
                # Before the native client can acquire a resource or create
                # an intent. No retry allowance in this diagnostic envelope.
                limit=MAX_REVIEW_POSTS if stage=="review" else MAX_POSTS
                need(len(physical)<limit and kw.get("retry_max_tokens") is None
                     and time.monotonic()-started<ADMISSION_S,"logical_admission_ceiling")
                reply=actual_complete(**kw)
                diag=reply["_client_request_diagnostics"]
                attempts=diag["completion_attempts"]
                need(len(attempts)==1 and len(physical)==len(logical)+1,"physical_logical_cardinality")
                rec=physical[-1];att=attempts[0]
                need(att["request_sha256"]==rec["request_sha256"] and att["response_sha256"]==rec["response_sha256"]
                     and not client.attempt_journal.pending.exists(),"terminal_wire_binding")
                terminal=client.attempt_journal.terminal
                term=read_json(terminal)["receipt"]
                need(all(term[k]==att[k] for k in ("request_sha256","response_sha256","response_id","native_log_sha256")),"durable_terminal_binding")
                write(out/f"physical-{rec['sequence']:02d}"/"terminal.json",terminal.read_bytes())
                logical.append({"stage":stage,"sequence":rec["sequence"],"receipt":att,
                                "input_image_count":diag["input_image_count"]})
                write(out/f"physical-{rec['sequence']:02d}"/"normalized.json",reply)
                return reply

            try:
                with patch.object(native,"read_response",observed_read),patch.object(client,"complete",observe_complete):
                    selected,report=review_translated_utterances(rows,source_language="fr",config=cfg,
                        text_client=client,checkpoint_path=checkpoint,resume=False)
                    write(out/"selected.json",selected);write(out/"review-summary.json",report)
                    checks["review_complete"]=report["status"]=="completed" and report["reviewed"]==len(rows)
                    checks["primary_source_preserved"]=len(selected)==len(rows) and all(
                        all(x[k]==y[k] for k in ("id","source_text","source_start","source_end","speaker_id","machine_translated_text"))
                        for x,y in zip(rows,selected))
                    cu.validate_selected_units(selected,require_complete=True)
                    checks["selected_units"]=True
                    comparisons=[]
                    for wrapped in read_json(checkpoint)["records"].values():
                        for request in wrapped["record"]["requests"].values():
                            if request["stage"] not in ("comparison","comparison_recovery"):continue
                            payload=json.loads(request["messages"][-1]["content"])
                            aliases,_,members=re.comparison_ownership(payload,request["schema"])
                            comparisons.append({"owners":list(aliases.values()),"members":members})
                    checks["actual_mixed_ordered_comparison"]=any(
                        len(members)>1 and len(next(iter(members.values())))>1 and
                        any(len(v)==1 for v in members.values()) for members in (x["members"] for x in comparisons))
                    write(out/"comparison-geometry.json",comparisons)
                    checks["no_review_recovery_or_retry"]=no_review_recovery_or_retry(report)
                    # Do not continue after unknown or failed canonical review.
                    need(checks["review_complete"] and checks["primary_source_preserved"],"canonical_review_not_complete")
                    stage="disabled"
                    reply=client.complete(messages=[{"role":"user","content":"Return the JSON field state with value ready."}],
                        max_tokens=512,thinking_budget=0,reasoning_effort="none",temperature=0.,
                        strict_reasoning_effort=True,response_format={"type":"json_schema","schema":{
                            "type":"object","properties":{"state":{"type":"string","enum":["ready"]}},
                            "required":["state"],"additionalProperties":False}})
                    checks["disabled_thinking"]=(reply["choices"][0]["finish_reason"]=="stop" and
                        json.loads(reply["choices"][0]["message"]["content"])=={"state":"ready"} and
                        logical[-1]["receipt"]["model_thinking_tokens"]==logical[-1]["receipt"]["thinking_control_tokens"]==0)
                    need(checks["disabled_thinking"],"disabled_thinking_not_qualified")
                    stage="vision"
                    provider=ReviewEvidenceProvider(media_path=video,contract=contract,lifecycle=manager,
                        review_resource=resource,visual_resource=visual,acoustic_resource=None,
                        review_client=client,max_frames=3,visual_thinking_budget=1024)
                    evidence=provider.collect(rows[0]["id"],{"kind":"visual","reference_id":rows[0]["id"],
                        "question":"Describe the visible picture and its dominant color.","focus":"scene"})
                    write(out/"visual-observation.json",evidence)
                    checks["visual_binding"]=(evidence["status"]=="observed" and
                        len(evidence["frames"])==3 and logical[-1]["input_image_count"]==3 and
                        evidence["independently_confirmed"] is False)
                    if evidence["status"]=="observed":
                        provider.validate_retained_visual(evidence)
            finally:
                # Successful owned scope deletes its scratch; preserve original
                # raw native evidence before that cleanup. Never remove it.
                guard=getattr(client,"_guard",None)
                if guard is not None:
                    log=Path(guard.root)/"requests-private.jsonl"
                    if log.is_file() and not log.is_symlink():
                        write(out/"native-requests-private.jsonl",log.read_bytes())
                    else:
                        checks["native_log_retained"]=False
        checks["owned_release"]=(len(manager.selected_stages)==1 and all(
            s.get("stage_completed") and s.get("gpu_restored") for s in manager.selected_stages)
            and not manager.selected_journal.exists() and not listeners(QWEN4_PORT))
        if checks["review_complete"] and checks["owned_release"]:
            stage="offline_resume"
            before=checkpoint.read_bytes()
            count=len(physical);n=len(manager.selected_stages)
            # Refuse a new native acquisition/physical dispatch. Do not return
            # synthetic success in place of an actual resumed result.
            def forbidden(*args,**kwargs):
                raise AssertionError("offline continuation attempted model acquisition")
            with patch.object(manager,"endpoint",forbidden),patch.object(native,"read_response",forbidden):
                with managed_text_client(manager,resource,timeout_s=120.,reasoning_effort="xhigh",
                                         wire_protocol="ninfer_messages") as resumed_client:
                    resumed,resume=review_translated_utterances(rows,source_language="fr",config=cfg,
                        text_client=resumed_client,checkpoint_path=checkpoint,resume=True)
            write(out/"resume-summary.json",resume)
            checks["offline_resume"]=(resumed==selected and resume["status"]=="completed" and resume["api_calls"]==0
                and len(physical)==count and len(manager.selected_stages)==n and checkpoint.read_bytes()==before)
            rendered={**contract,"utterances":selected,"translation_review":report}
            for name in ("render-first","render-second"):
                result=render_subtitles(rendered,output_dir=out/name,episode_stem="synthetic",
                                       config=SubtitleConfig(ass_layout="standard"))
                write(out/(name+".json"),result)
            first=read_json(out/"render-first.json");second=read_json(out/"render-second.json")
            checks["offline_delivery"]=(first["cue_lineage"]==second["cue_lineage"] and
                first["srt_cue_lineage"]==second["srt_cue_lineage"] and
                all(Path(first["outputs"][fmt]).read_bytes()==Path(second["outputs"][fmt]).read_bytes()
                    for fmt in ("srt","ass")))
            for key in ("cue_lineage","srt_cue_lineage"):
                checks[key+"_ownership"]=lineage_matches(selected,first[key])
    finally:
        if args.execute:
            checks["native_log_retained"]=(out/"native-requests-private.jsonl").is_file()
            checks["physical_correlation"]=(len(physical)==len(logical) and 4<=len(physical)<=MAX_POSTS)
            write(out/"engineering-summary.json",{"checks":checks,"physical":physical,"logical":logical,
                "selected_stages":manager.selected_stages,"synthetic":True,"production_activation":False,
                "wall_s":time.monotonic()-started,"independent_semantic_qualification":False})
    return 0 if checks and all(checks.values()) else 1


if __name__=="__main__":
    raise SystemExit(main())

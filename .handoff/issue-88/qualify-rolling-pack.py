"""#88 narrowly requalify the observed operator-managed rolling pack, not the old job.

Reuse the merged producer's frozen native cases and actual startup validator.
This private, branch-only controller is not a production change.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import time
from unittest.mock import patch
import zlib

from scripts.qualify_native_error_recovery import (
    INCIDENT_SHA, REGISTRY_SHA, LIFECYCLE_SHA, ENGINE_SOURCE, ENGINE_TREE,
    frozen_cases, wire, actual_startup, private_read, write, git,
)
from nvidia_transcribe import ninfer_messages_client as native
from nvidia_transcribe.ninfer_native_contract import NInferAttemptJournal, require, sha, private_stat
from nvidia_transcribe.ninfer_request_log import parse
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.qwen4_runtime import Qwen4Snapshot
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, ResourceLifecycleError
from nvidia_transcribe.owned_model_unit import listeners
from nvidia_transcribe.selected_models import QWEN4_PORT

HEAD = "a63b64fb97020a869511f3f3d077126c1bcd298e"
TREE = "88b32b8f143371d5a66ea296a66b62dc3b157df5"
RUNTIME = "127010d0cec73c12f4ad6e51d4c5fe78a919d318c9a2414b4feced850e960f42"
ASSETS = {
    "checkpoint": {"bytes": 34205684228, "sha256": "82da16a1027ad8fec3b834cedf0e6fd902c039c4b54fd446cea5f0d6113f91da"},
    "engine": {"bytes": 23997928, "sha256": "d6937ec4494504271832f45ed94e07230dcc6cfb43d1fab55da2936795913184"},
    "config": {"bytes": 789, "sha256": "3e0fa315796ea0874836ff4d745d900af0026907b616a81cd234a11528cc4332"},
}
MAX_POSTS = 5
MAX_OUTPUT = 22016
ADMISSION_S = 1800

def png(rgb):
    # Deterministic authored 224x224 RGB image; no media or embedded reference.
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff))
    return (b"\x89PNG\r\n\x1a\n" +
            chunk(b"IHDR", struct.pack(">IIBBBBB",224,224,8,2,0,0,0)) +
            chunk(b"IDAT", zlib.compress((b"\0"+bytes(rgb)*224)*224)) +
            chunk(b"IEND", b""))

def choice_case(content, options, expected, cap):
    schema = {"type":"object","properties":{"choice":{"type":"string","enum":options}},
              "required":["choice"],"additionalProperties":False}
    kw = dict(messages=[{"role":"user","content":content}], max_tokens=cap,
        temperature=0., response_format={"type":"json_schema","schema":schema},
        thinking_budget=1024, reasoning_effort="xhigh", strict_reasoning_effort=True)
    def validate(reply):
        return (reply["choices"][0]["finish_reason"]=="stop"
                and parse(reply["choices"][0]["message"]["content"])=={"choice":expected})
    return kw, validate

def cases(raw):
    result = frozen_cases(raw)
    semantic, validate = choice_case(
        "Select the English sentence that preserves the Mandarin meaning, including "
        "negation and the relationship: 他不是我师兄，而是我师弟。 "
        "A: He is not my junior martial brother, but my senior. "
        "B: He is not my senior martial brother, but my junior. "
        "C: He is my senior martial brother. Return only the choice object.",
        ["A","B","C"], "B", 2048)
    vision, check_image = choice_case([
        {"type":"text","text":"Identify the dominant color of the image. Choose red, green, or blue."},
        native.image_content_block(png((0,0,255)))],
        ["red","green","blue"],"blue",3072)
    # Fixed order; both fresh controls precede the exposed failure specimen.
    return [*result[:2], ("mandarin_meaning_control",semantic,validate),
            ("visual_color_control",vision,check_image), result[2]]

def main(argv=None):
    p=argparse.ArgumentParser()
    for key in ("owner","incident-request","registry","lifecycle","lock","output"):
        p.add_argument("--"+key,required=True)
    p.add_argument("--execute",action="store_true")
    args=p.parse_args(argv)
    os.umask(0o077)
    root=Path(args.owner).resolve(strict=True)
    require(git(root,"rev-parse","HEAD")==HEAD and git(root,"rev-parse","HEAD^{tree}")==TREE,
            "exact_merged_source")
    subprocess.run(["git","-C",str(root),"diff","--quiet","HEAD","--"],check=True)
    require(Path(native.__file__).resolve().is_relative_to(root/"src"),"native_import_identity")
    out=Path(args.output).absolute()
    require(out.parent.resolve(strict=True)==out.parent and not any((q/".git").exists()
            for q in (out.parent,*out.parent.parents)),"private_output_outside_git")
    out.mkdir(mode=0o700)
    raw=private_read(args.incident_request)
    require(sha(raw)==INCIDENT_SHA,"incident_request_identity")
    require(sha(private_read(args.registry))==REGISTRY_SHA and
            sha(Path(args.lifecycle).read_bytes())==LIFECYCLE_SHA,"configuration_drift")
    lock=Path(args.lock)
    require(lock.is_file() and not lock.is_symlink() and private_stat(lock.stat()),"canonical_lock_identity")
    manager=ModelLifecycle(config_path=args.lifecycle,lock_path=lock)
    require(not manager.selected_journal.exists() and not listeners(QWEN4_PORT),"owned_not_idle")
    reg=load_model_resources(args.registry)
    resource=reg.resolve("translation_review",require_local_paths=True)
    require(resource.fingerprint()=="1a890d710f0256989f15302e439f50b70c21ff736dbedab692301952a650a0c6"
            and resource.fingerprint()==reg.resolve("visual_inspection").fingerprint(),"role_binding")
    snapshot=Qwen4Snapshot.observe(resource)
    observed=snapshot.receipt()
    require(snapshot.identity==RUNTIME and observed["files"]==ASSETS
            and snapshot.observed_source["commit"]==ENGINE_SOURCE
            and snapshot.observed_source["tree"]==ENGINE_TREE
            and snapshot.observed_source["tracked_diff_sha256"]==sha(b""),"runtime_drift")
    frozen=cases(raw)
    commitments={name:sha(wire(kw)) for name,kw,_ in frozen}
    require(commitments["incident"]==INCIDENT_SHA and len(frozen)==MAX_POSTS
            and sum(kw["max_tokens"] for _,kw,_ in frozen)==MAX_OUTPUT,"frozen_case_identity")
    write(out/"plan.json",{"head":HEAD,"tree":TREE,"runtime":observed,"profile":"dflash2",
        "cases":[{"name":name,"request_sha256":commitments[name],"cap":kw["max_tokens"]}
                 for name,kw,_ in frozen],"max_posts":MAX_POSTS,"max_output":MAX_OUTPUT,
        "admission_s":ADMISSION_S,"execution_authorized":args.execute,
        "publisher_revision_binding":"UNVERIFIED_OPERATOR_MANAGED",
        "semantic_scope":"authored smoke only; incident structure only"})
    if not args.execute:
        return 0
    journal=NInferAttemptJournal(out/"diagnostic-checkpoint.json")
    started=time.monotonic()
    physical=[]
    record={"state":"started","cases":[],"runtime":observed}
    original=native.read_response
    try:
        with manager.endpoint(resource,qwen_snapshot=snapshot) as guard:
            client=native.NInferMessagesTextClient(base_url=resource.endpoint,model=resource.model,
                owner_guard=guard,context_limit=snapshot.context_limit,timeout_s=600,attempt_journal=journal)
            try:
                record["startup"]=actual_startup(guard,"dflash2")
                write(out/"startup-projection.json",record["startup"])
                for name,kw,validate in frozen:
                    require(time.monotonic()-started<ADMISSION_S,"diagnostic_admission_wall")
                    rec={"name":name,"request_sha256":commitments[name],"cap":kw["max_tokens"]}
                    record["cases"].append(rec)
                    dest=out/name
                    dest.mkdir(mode=0o700)
                    def observed_read(http,method,path,**kwargs):
                        request=kwargs["content"]
                        require(method=="POST" and path=="/v1/messages"
                                and sha(request)==commitments[name] and len(physical)<MAX_POSTS
                                and sum(r["cap"] for r in physical)+rec["cap"]<=MAX_OUTPUT,"wire_or_budget")
                        intent=private_read(journal.pending)
                        require(parse(intent)["request_sha256"]==sha(request),"intent_wire_binding")
                        write(dest/"request.json",request)
                        write(dest/"intent.json",intent)
                        physical.append(rec)
                        status,response=original(http,method,path,**kwargs)
                        write(dest/"response.json",response)
                        rec.update(http_status=status,response_sha256=sha(response))
                        return status,response
                    try:
                        with patch.object(native,"read_response",observed_read):
                            reply=client.complete(**kw)
                        diag=reply["_client_request_diagnostics"]
                        receipts=diag["completion_attempts"]
                        require(len(receipts)==1 and receipts[0]["request_sha256"]==commitments[name]
                                and receipts[0]["response_sha256"]==rec["response_sha256"],"terminal_binding")
                        journal.check_clear()
                        terminal=private_read(journal.terminal)
                        require(all(parse(terminal)["receipt"][k]==receipts[0][k]
                                    for k in ("request_sha256","response_sha256","native_log_sha256","session_id")),
                                "durable_terminal_binding")
                        write(dest/"terminal.json",terminal)
                        rec.update(state="verified_success",receipt=receipts[0],
                                   input_image_count=diag["input_image_count"])
                        try:
                            rec["control_valid"]=bool(validate(reply)) and (
                                rec["input_image_count"]== (1 if name=="visual_color_control" else 0))
                        except (ValueError,TypeError,KeyError,IndexError):
                            rec["control_valid"]=False
                        if name in ("mandarin_meaning_control","visual_color_control","disabled"):
                            rec["visible_control_answer"]=reply["choices"][0]["message"]["content"]
                        write(dest/"result.json",rec)
                        require(rec["control_valid"],"control_failed:"+name)
                    except native.VerifiedNativeError as exc:
                        rec.update(state="verified_error",receipt=exc.receipt)
                        write(dest/"result.json",rec)
                        raise
                record["state"]="completed"
            finally:
                log=Path(guard.root)/"requests-private.jsonl"
                if log.is_file():
                    data=private_read(log)
                    write(out/"native-private.jsonl",data)
                    record["native_log_sha256"]=sha(data)
        journal.check_clear()
        require(len(manager.selected_stages)==1 and manager.selected_stages[0].get("stage_completed")
                and manager.selected_stages[0].get("gpu_restored")
                and not manager.selected_journal.exists() and not listeners(QWEN4_PORT),"release_unverified")
        snapshot.check(source=True)
        require(Qwen4Snapshot.observe(resource).receipt()==observed
                and sha(private_read(args.registry))==REGISTRY_SHA
                and sha(Path(args.lifecycle).read_bytes())==LIFECYCLE_SHA
                and sha(private_read(args.incident_request))==INCIDENT_SHA,"postflight_drift")
        require(len(physical)==MAX_POSTS and all(r.get("control_valid") for r in record["cases"])
                and sum(r["cap"] for r in physical)==MAX_OUTPUT,"incomplete_qualification")
        record["state"]="qualified_scoped"
    except (ResourceLifecycleError,ValueError,OSError,KeyError,TypeError) as exc:
        record["state"]="blocked_or_failed"
        record["exception_type"]=type(exc).__name__
        record["resource_status"]=getattr(exc,"status",None)
    finally:
        record.update(pending=journal.pending.exists(),lifecycle=manager.selected_stages,
                      selected_journal_present=manager.selected_journal.exists(),
                      physical=physical,elapsed_s=time.monotonic()-started,
                      engine_fix_established=False,production_mutated=False)
        write(out/"summary.json",record)
    return 0 if record["state"]=="qualified_scoped" else 1

if __name__=="__main__":
    raise SystemExit(main())

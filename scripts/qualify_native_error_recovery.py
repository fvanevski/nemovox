"""Issue 88: bounded actual native A/B, not old-job recovery or semantic qualification."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import tomllib
from unittest.mock import patch

from nvidia_transcribe import ninfer_messages_client as native
from nvidia_transcribe.ninfer_native_contract import NInferAttemptJournal, require, sha, private_stat
from nvidia_transcribe.ninfer_request_log import parse
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.qwen4_runtime import Qwen4Snapshot
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, ResourceLifecycleError
from nvidia_transcribe.owned_model_unit import listeners
from nvidia_transcribe.selected_models import QWEN4_PORT
from nvidia_transcribe.review_execution import keyed_schema, keyed_decisions, comparison_ownership

INCIDENT_SHA = "acb6d28ed2d0c9189c9e0d142285de038b5d5a27fa09100df3d41bf4fdaecf73"
REGISTRY_SHA = "21cb005482b2d28fd894cc971e897c239d1a0a60b92b4fa6ae47803c01e50351"
LIFECYCLE_SHA = "801694bacc872457a91688e091a5c2dc001f5e2765a26f2d31d973c0d845392f"
BASE_RUNTIME = "48e41ab10114527dc2193915b9e005e1ac41dcf32b1efa677b0632682e456a2f"
ENGINE_SOURCE = "dc60e8e94c3562386389b3ded024223e7000ffd1"
ENGINE_TREE = "ef2251a80380402970e2b5b63dbd22d453d953fb"
MAX_POSTS = 6
MAX_OUTPUT = 2 * (512 + 8192 + 8192)
ADMISSION_S = 1800

def write(path, value):
    native.private_write(path, value)

def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

def private_read(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as f:
        require(private_stat(os.fstat(f.fileno())), "private_input_identity")
        return f.read()

def kwargs_from_wire(raw):
    body = parse(raw)
    messages = ([{"role":"system","content":body["system"]}] if "system" in body else []) + body["messages"]
    kwargs = dict(messages=messages, max_tokens=body["max_tokens"],
        temperature=body["temperature"], response_format=body["output_config"]["format"],
        thinking_budget=body["thinking"].get("budget_tokens",0),
        reasoning_effort=body["output_config"].get("effort","none"),
        strict_reasoning_effort=True)
    rebuilt,_ = native.wire_body(messages, kwargs["max_tokens"], kwargs["thinking_budget"],
                              kwargs["reasoning_effort"], kwargs["response_format"], kwargs["temperature"])
    require(native.wire_bytes(rebuilt)==raw, "incident_wire_roundtrip")
    return kwargs

def frozen_cases(raw):
    incident = kwargs_from_wire(raw)
    schema = incident["response_format"]["schema"]
    payload = parse(incident["messages"][-1]["content"])
    aliases, _, members = comparison_ownership(payload,schema)
    require(len(aliases)==11 and sum(map(len,members.values()))==12, "incident_geometry")
    def fmt(schema):
        return {"type":"json_schema","schema":schema}
    simple = dict(messages=[{"role":"user","content":"Return the field state with value ready."}],
        max_tokens=512,temperature=0.,response_format=fmt({"type":"object",
        "properties":{"state":{"type":"string","enum":["ready"]}},
        "required":["state"],"additionalProperties":False}),thinking_budget=0,reasoning_effort="none",
        strict_reasoning_effort=True)
    # Authored, prospective structural control using an 11-owner keyed
    # schema. Exercise Unicode, escaping, arrays and optional materiality;
    # not a new subtitle-quality or independent semantic study.
    keys, control_schema = keyed_schema([f"control-{i}" for i in range(11)])
    expected = {"decisions":{key:{"findings":[{"dimension":"meaning",
        "criterion":"Quoted \"word\" and Unicode 汉字", "source_basis":"A\\B\nC",
        "materiality":"minor","original":"supported","proposal":"supported"}],
        "reason":"Equivalent."} for key in keys}}
    complex_control = dict(messages=[{"role":"user","content":"Return this JSON object exactly: "+
            json.dumps(expected,ensure_ascii=False,separators=(",",":"))}],
        max_tokens=8192,temperature=0.,response_format=fmt(control_schema),
        thinking_budget=1024,reasoning_effort="xhigh",strict_reasoning_effort=True)
    return [("disabled",simple,lambda reply: reply["choices"][0]["finish_reason"]=="stop" and
                 parse(reply["choices"][0]["message"]["content"])=={"state":"ready"}),
            ("structured_control",complex_control,lambda reply: reply["choices"][0]["finish_reason"]=="stop" and
                 parse(reply["choices"][0]["message"]["content"])==expected),
            ("incident",incident,lambda reply: len(keyed_decisions(reply,aliases,schema=schema,payload=payload))==len(aliases))]

def wire(kwargs):
    body,_=native.wire_body(kwargs["messages"],kwargs["max_tokens"],kwargs["thinking_budget"],
                            kwargs["reasoning_effort"],kwargs["response_format"],kwargs["temperature"])
    return native.wire_bytes(body)

def non_speculative(text):
    expected=deepcopy(tomllib.loads(text))
    require(expected["speculative"]["backend"]=="dflash2","baseline_speculative_profile")
    expected["speculative"]={"backend":"none"}
    pattern=r"(?ms)^[ \t]*\[speculative\][ \t]*(?:#[^\n]*)?\n.*?(?=^[ \t]*\[|\Z)"
    candidate,count=re.subn(pattern,'[speculative]\nbackend = "none"\n\n',text)
    require(count==1 and tomllib.loads(candidate)==expected,"profile_derivative")
    return candidate

def actual_startup(guard, profile):
    log=Path(guard.root)/"requests-private.jsonl"
    deadline=time.monotonic()+5
    while True:
        guard()
        if log.is_file():
            lines=private_read(log).splitlines(keepends=True)
            rows=[(parse(line),line) for line in lines if line.endswith(b"\n")]
            start=[(row,line) for row,line in rows if row["event"]=="server_start"]
            if start:
                require(len(start)==1 and all(row["event"] in
                    ("startup_config","server_start","throughput") for row,_ in rows),
                    "startup_not_fresh")
                row,line=start[0]
                engine=row["engine"];server=row["server"]
                require(engine["speculative_backend"]==profile
                        and (engine["speculative_draft_window"]==0 if profile=="none"
                             else engine["speculative_draft_window"]==7)
                        and engine["device"]==0 and engine["max_context"]==262144
                        and engine["max_concurrency"]==1 and engine["vision"] is True
                        and server["port"]==QWEN4_PORT and server["host"]=="127.0.0.1"
                        and server["api_key_configured"] is True,"actual_startup_profile")
                guard()
                return {"server_instance_id":row["server_instance_id"],
                    "timestamp_unix_ms":row["timestamp_unix_ms"],"raw_line_sha256":sha(line),
                    "engine":{k:engine[k] for k in ("speculative_backend","speculative_draft_window",
                        "speculative_length_policy","proposal_head","device","max_context",
                        "max_concurrency","vision","kv_cache","linear_state_dtype","cuda_graph")},
                    "server":{k:server[k] for k in ("host","port","public_model_id","api_key_configured")}}
        require(time.monotonic()<deadline,"startup_log_missing")
        time.sleep(.05)

def main(argv=None):
    p=argparse.ArgumentParser()
    for key in ("expected-commit","incident-request","registry","lifecycle","lock","output"):
        p.add_argument("--"+key,required=True)
    p.add_argument("--execute",action="store_true")
    args=p.parse_args(argv)
    os.umask(0o077)
    root=Path(__file__).resolve().parents[1]
    require(git(root,"rev-parse","HEAD")==args.expected_commit,"candidate_identity")
    subprocess.run(["git","-C",str(root),"diff","--quiet","HEAD","--"],check=True)
    out=Path(args.output).absolute()
    require(out.parent.resolve(strict=True)==out.parent and not any((q/".git").exists()
            for q in (out.parent,*out.parent.parents)),"private_output_outside_git")
    out.mkdir(mode=0o700)
    raw=private_read(args.incident_request)
    require(sha(raw)==INCIDENT_SHA,"incident_request_identity")
    require(sha(private_read(args.registry))==REGISTRY_SHA and
            sha(Path(args.lifecycle).read_bytes())==LIFECYCLE_SHA,"deployed_configuration_drift")
    lock=Path(args.lock)
    require(lock.is_file() and not lock.is_symlink() and private_stat(lock.stat()),"shared_lock_identity")
    manager=ModelLifecycle(config_path=args.lifecycle,lock_path=lock)
    require(not manager.selected_journal.exists() and not listeners(QWEN4_PORT),"existing_owned_journal_or_listener")
    reg=load_model_resources(args.registry)
    base=reg.resolve("translation_review",require_local_paths=True)
    require(base.fingerprint()==reg.resolve("visual_inspection").fingerprint(),"selected_role_binding")
    baseline=Qwen4Snapshot.observe(base)
    require(baseline.identity==BASE_RUNTIME and baseline.observed_source["commit"]==ENGINE_SOURCE
            and baseline.observed_source["tree"]==ENGINE_TREE
            and baseline.observed_source["tracked_diff_sha256"]==hashlib.sha256(b"").hexdigest(),
            "installed_runtime_drift")
    config=out/"candidate.toml"
    write(config,non_speculative(baseline.config_text).encode())
    candidate_resource=replace(base,runtime_config_path=str(config))
    candidate=Qwen4Snapshot.observe(candidate_resource)
    require(candidate.engine.sha256==baseline.engine.sha256 and candidate.checkpoint.public_identity()==baseline.checkpoint.public_identity()
            and candidate.observed_source==baseline.observed_source,"candidate_runtime_delta")
    cases=frozen_cases(raw)
    commitments={name:sha(wire(kw)) for name,kw,_ in cases}
    require(commitments["incident"]==INCIDENT_SHA,"incident_commitment")
    write(out/"plan.json",{"head":args.expected_commit,"tree":git(root,"rev-parse","HEAD^{tree}"),
        "baseline":baseline.receipt(),"candidate":candidate.receipt(),"request_sha256":commitments,
        "order":["dflash2","none"],"case_order":[x[0] for x in cases],"max_posts":MAX_POSTS,
        "max_output_reservation":MAX_OUTPUT,"admission_wall_s":ADMISSION_S,
        "execution_authorized":args.execute,"source_binary_binding":"UNVERIFIED"})
    if not args.execute:return 0
    physical=[];arms=[];started=time.monotonic();stop="complete"
    original=native.read_response
    try:
        for label,resource,snapshot in (("dflash2",base,baseline),("none",candidate_resource,candidate)):
            # No new dispatch after an unknown outcome or unverified release.
            arm=out/label;arm.mkdir(mode=0o700)
            record={"profile":label,"runtime":snapshot.receipt(),"cases":[],"state":"started"}
            arms.append(record)
            journal=NInferAttemptJournal(arm/"diagnostic-checkpoint.json")
            stage_offset=len(manager.selected_stages)
            try:
                with manager.endpoint(resource,qwen_snapshot=snapshot) as guard:
                    client=native.NInferMessagesTextClient(base_url=resource.endpoint,model=resource.model,
                        owner_guard=guard,context_limit=snapshot.context_limit,timeout_s=600,attempt_journal=journal)
                    try:
                        record["actual_startup"]=actual_startup(guard,label)
                        write(arm/"startup-projection.json",record["actual_startup"])
                        for name,kw,validate in cases:
                            require(time.monotonic()-started<ADMISSION_S,"diagnostic_wall_admission")
                            rec={"case":name,"request_sha256":commitments[name],"cap":kw["max_tokens"]}
                            record["cases"].append(rec)
                            dest=arm/name;dest.mkdir(mode=0o700)
                            def observed(http,method,path,**kwargs):
                                request=kwargs["content"]
                                require(method=="POST" and path=="/v1/messages"
                                        and sha(request)==commitments[name]
                                        and len(physical)<MAX_POSTS
                                        and sum(x["cap"] for x in physical)+rec["cap"]<=MAX_OUTPUT,
                                        "diagnostic_wire_or_reservation")
                                intent=private_read(journal.pending)
                                require(parse(intent)["request_sha256"]==sha(request),"diagnostic_intent_binding")
                                write(dest/"request.json",request);write(dest/"intent.json",intent)
                                physical.append(rec)
                                status,response=original(http,method,path,**kwargs)
                                write(dest/"response.json",response)
                                rec.update(http_status=status,response_sha256=sha(response))
                                return status,response
                            try:
                                with patch.object(native,"read_response",observed):
                                    reply=client.complete(**kw)
                                receipt=reply["_client_request_diagnostics"]["completion_attempts"]
                                require(len(receipt)==1 and receipt[0]["request_sha256"]==commitments[name]
                                        and receipt[0]["response_sha256"]==rec["response_sha256"],
                                        "diagnostic_terminal_binding")
                                journal.check_clear()
                                rec.update(state="verified_success",receipt=receipt[0])
                                try:
                                    rec["application_structure_valid"]=bool(validate(reply))
                                except (ValueError,TypeError,KeyError,IndexError):
                                    rec["application_structure_valid"]=False
                                write(dest/"terminal.json",private_read(journal.terminal))
                                write(dest/"result.json",rec)
                                if not rec["application_structure_valid"]:
                                    record["state"]="structural_control_failed";break
                            except native.VerifiedNativeError as exc:
                                journal.check_clear()
                                rec.update(state="verified_error",receipt=exc.receipt)
                                write(dest/"result.json",rec)
                                record["state"]="verified_error"
                                break
                        else:record["state"]="completed"
                    finally:
                        # Persist raw log before successful owned cleanup.
                        log=Path(guard.root)/"requests-private.jsonl"
                        if log.is_file():
                            data=private_read(log)
                            write(arm/"native-private.jsonl",data)
                            record["native_log_sha256"]=sha(data)
            except (ResourceLifecycleError,ValueError,OSError,KeyError,TypeError) as exc:
                record["state"]="blocked_or_unknown"
                record["exception_type"]=type(exc).__name__
                record["resource_status"]=getattr(exc,"status",None)
                stop="blocked_or_unknown"
            record["pending"]=journal.pending.exists()
            record["lifecycle"]=manager.selected_stages[stage_offset:]
            record["idle_after"]=not manager.selected_journal.exists() and not listeners(QWEN4_PORT)
            write(arm/"summary.json",record)
            if (stop!="complete" or record["pending"] or not record["idle_after"]
                or len(record["lifecycle"])!=1 or not record["lifecycle"][0].get("gpu_restored")):
                stop="blocked_or_unknown";break
            baseline.check(content=True)
            require(sha(private_read(args.incident_request))==INCIDENT_SHA
                    and sha(private_read(args.registry))==REGISTRY_SHA,"input_changed")
    finally:
        write(out/"summary.json",{"plan_sha256":sha((out/"plan.json").read_bytes()),
            "arms":arms,"physical":physical,"stop":stop,
            "elapsed_s":time.monotonic()-started,"historical_job_recovered":False,
            "production_mutated":False,"engine_fix_established":False})
    return 0 if stop=="complete" else 1

if __name__=="__main__":
    raise SystemExit(main())

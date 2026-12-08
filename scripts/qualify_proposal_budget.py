"""#69 final developmental experiment: actual canonical review, two positive budgets.

No ASR/MT/evidence acquisition, no replacement pipeline, no production edit.
Prepare captures the exact initial wire by stopping the real review function
before complete() can dispatch. Execution uses the real managed client and
ordinary comparison/selection, with bounded canonical recovery and no retries.
Raw native and checkpoint files remain host-private; only allowlisted
projections and the exact approved plan are transferred.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import time
from unittest.mock import patch

from scripts import qualify_reasoning_budget as prior
from nvidia_transcribe import connected_units as cu
from nvidia_transcribe import ninfer_messages_client as native
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.moss_recording import validate_moss_contract
from nvidia_transcribe.ninfer_native_contract import correlate_native
from nvidia_transcribe.ninfer_request_log import parse, project
from nvidia_transcribe.owned_model_unit import gpu_free, listeners
from nvidia_transcribe.qwen4_runtime import Qwen4Snapshot
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.refinement import GlossaryConfig
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.review_execution import comparison_ownership, keyed_decisions
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig, StageInference
from nvidia_transcribe.specialist_translation import validate_translated_rows
from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances

need, sha, encode, write, git = prior.need, prior.sha, prior.encode, prior.write, prior.git
LANGS = ("fr","ja","zh")
SOURCE_PRIMARY = {
    "fr": ("6cfe38b0bb92ea0845b621107cbfdec0d42a36bc9f077c7053cfd483844d5d86",
           "5fd18625aaf4696f40168e0019ec2610d4df549c2dfd1d9f0b53ca69ec83508f"),
    "ja": (prior.NOVEL["ja"]["original-contract.json"],prior.NOVEL["ja"]["primary.contract.json"]),
    "zh": (prior.NOVEL["zh"]["original-contract.json"],prior.NOVEL["zh"]["primary.contract.json"]),
}
CAP = 8192
MAX_JOBS = 12
MAX_POSTS_PER_JOB = 4
MAX_POSTS = MAX_JOBS * MAX_POSTS_PER_JOB
MAX_CAP = MAX_POSTS * CAP
ADMISSION_S = 3600
TIMEOUT_S = 120
MIN_FREE_MIB = 27000
PEAK_MIB = 30000
STARTUP = {"context_cache.prefix_reuse":True, "context_cache.checkpoint_interval":16384,
           "context_cache.host_capacity":0, "engine.max_concurrency":1,
           "engine.max_context":262144, "speculative.backend":"dflash2",
           "speculative.draft_tokens":7, "model.vision":True}
RECEIPT_KEYS = ("session_id","client_request_id","response_id","http_request_id",
    "native_request_id","engine_request_id","server_instance_id","request_sha256",
    "response_sha256","native_log_sha256","native_start_sha256","stop_reason",
    "native_finish_reason","max_tokens","thinking_budget_sent","reasoning_effort_sent",
    "prompt_tokens","uncached_prompt_tokens","cached_prompt_tokens","computed_prefill_tokens",
    "output_tokens","model_thinking_tokens","thinking_control_tokens","reported_thinking_tokens",
    "thinking_control_applied","constraint_complete","constraint_terminated",
    "application_validity_assessed","declared_context_limit","wall_s")
RELEASE_KEYS = ("stage_completed","gpu_restored","startup_s","wall_s","sampled_owned_peak_mib",
    "sampled_device_peak_mib","sample_errors","before_free_mib","after_free_mib",
    "device_free_delta_mib","sample_count")
REPORT_KEYS = ("status","reviewed","changed","comparative_calls","comparative_rejections",
    "rejected_polarity","dependent_passage_rejections","direction_grammar_rejections",
    "unresolved_source_rejections","joined_passage_rejections","completion_retries",
    "api_calls","elapsed_s","review_execution","effective_proposal","effective_comparison",
    "subdivisions","deferred_comparison_ids","recording_context_sha256")
FORBIDDEN = {"generated_token_ids","reasoning_content","hidden_thought","thinking_content",
             "raw_log","raw_response","api_key","authorization","access_token","password"}


def private_dir(path):
    path=Path(path).absolute()
    parent=path.parent.resolve(strict=True)
    need(not any((p/".git").exists() for p in (parent,*parent.parents))
         and not parent.stat().st_mode & 0o077,"private_outside_git")
    return parent/path.name


def safe_projection(obj):
    """Reject forbidden fields even in nested projected documents."""
    if isinstance(obj,dict):
        need(not (set(obj)&FORBIDDEN),"prohibited_transfer_field")
        for v in obj.values():
            safe_projection(v)
    elif isinstance(obj,list):
        # Native generated-token vectors are forbidden even under another key.
        need(not (len(obj)>32 and all(type(x) is int for x in obj)),"prohibited_token_vector")
        for v in obj:
            safe_projection(v)
    return obj


def transfer_write(path,obj):
    write(path,safe_projection(obj))


def target_ids(rows):
    """Same prospective first-complete-batch rule as #67; not output selection."""
    selected=[]
    for group in cu.groups(rows):
        if len(selected)+len(group)>12:
            break
        selected.extend(group)
    need(bool(selected) and selected==list(range(len(selected))),"first_complete_batch")
    return [cu.uid(rows[i]) for i in selected]


def source_row(row):
    return {"id":cu.uid(row),"source":row["source_text"],"speaker":row.get("speaker_id"),
            "start":row.get("source_start"),"end":row.get("source_end")}


def admit_inputs(directory,lang):
    source_sha,primary_sha=SOURCE_PRIMARY[lang]
    original=parse(prior.exact(directory/"source.contract.json",source_sha))
    primary=parse(prior.exact(directory/"primary.contract.json",primary_sha))
    need(not any(k in original for k in ("translation","translation_review","source_interpretation",
                                         "validation_overlay"))
         and not any(k in primary for k in ("translation_review","source_interpretation",
                                           "validation_overlay")),"pre_review_input_required")
    validate_moss_contract(original,source_language=lang)
    validate_moss_contract(primary,source_language=lang)
    rows=primary["utterances"]
    need(original["source"]==primary["source"]
         and original["native_dialogue"]==primary["native_dialogue"]
         and original["model_provenance"]==primary["model_provenance"]
         and 0 < primary["native_dialogue"]["decoded_duration_s"] <= 180
         and 1 <= len(rows) <= 48
         and [source_row(r) for r in original["utterances"]]==[source_row(r) for r in rows],
         "immutable_source_binding")
    mt=primary["translation"]
    need(mt["backend"]=="specialist" and mt["lang_pair"]==lang+"-en"
         and all(cu.native(r) and isinstance(r.get("machine_translated_text"),str)
                 and r["machine_translated_text"].strip()
                 and r.get("translated_text")==r["machine_translated_text"]
                 and not any(k.startswith("translation_review") or k.startswith("translation_comparison")
                             or k=="translation_comparative_review" or k=="translation_unit" for k in r)
                 for r in rows),"primary_not_reviewed")
    validate_translated_rows(rows,mt)
    ids=target_ids(rows)
    expected={"fr":4,"ja":12,"zh":12}[lang]
    need(len(ids)==expected,"retained_first_batch_geometry")
    return rows,{"language":lang,"original_sha256":source_sha,"primary_sha256":primary_sha,
                 "media_sha256":primary["source"]["content_sha256"],"selected_ids":ids,
                 "groups":[[cu.uid(rows[i]) for i in g] for g in cu.groups(rows)
                           if cu.uid(rows[g[0]]) in ids],
                 "context_rows":len(rows),"duration_s":primary["native_dialogue"]["decoded_duration_s"],
                 "exposure":"previously_exposed_recording_family_not_independent"}


def config(resource,arm):
    need(arm in ("A","B"),"arm")
    return TranslationReviewConfig(profile="balanced",style="natural",
        target_language="en",context_utterances_before=5,context_utterances_after=4,
        batch_size=12,base_url=resource.endpoint,model=resource.model,
        resource_fingerprint=resource.fingerprint(),wire_protocol="ninfer_messages",
        thinking_budget=2048,reasoning_effort="xhigh",max_tokens=CAP,timeout_s=TIMEOUT_S,
        use_json_schema=True,temperature=0.0,context_mode="bilingual",context_max_bytes=160000,
        max_evidence_requests_per_batch=0,
        semantic_processing=SemanticProcessingConfig(
            proposal=StageInference("xhigh",2048 if arm=="A" else 1024,CAP),
            comparison=StageInference("xhigh",1024,CAP)))


def wire_for(kwargs,arm):
    fmt=kwargs.get("response_format") or {}
    need(set(fmt)=={"type","schema"} and fmt["type"]=="json_schema"
         and kwargs.get("strict_reasoning_effort") is True
         and kwargs.get("retry_max_tokens") is None
         and kwargs.get("temperature")==0.0 and kwargs.get("max_tokens")==CAP
         and kwargs.get("reasoning_effort")=="xhigh","canonical_call_controls")
    fields=set(fmt["schema"]["properties"])
    need(fields in ({"reviews"},{"decisions"}),"unexpected_stage")
    stage="proposal" if fields=={"reviews"} else "comparison"
    need(kwargs.get("thinking_budget")==(2048 if stage=="proposal" and arm=="A" else 1024),
         "stage_budget_drift")
    body,images=native.wire_body(kwargs["messages"],CAP,kwargs["thinking_budget"],
                               kwargs["reasoning_effort"],fmt,kwargs["temperature"])
    need(not images and all(isinstance(m["content"],str) for m in body["messages"]),
         "nontext_request")
    payload=parse(body["messages"][-1]["content"])
    if stage=="comparison":
        comparison_ownership(payload,fmt["schema"])
        need(payload.get("supplementary_observations")==[],"unexpected_supplement")
    else:
        need("Acquisition is disabled: return kind none" in body["system"],
             "evidence_disabled_prompt")
    return stage,body


class InitialCaptured(BaseException):
    pass


class AdmissionStop(BaseException):
    """Prospectively bounded stop before any native intent or new dispatch."""


class IntegrityStop(BaseException):
    """Never let the canonical review error handler swallow research guard failure."""


class CaptureInitial:
    def __init__(self,snapshot,arm):
        self.execution_receipt=snapshot.receipt()
        self.execution_fingerprint=snapshot.identity
        self.arm=arm
        self.wire=None

    def complete(self,**kwargs):
        stage,body=wire_for(kwargs,self.arm)
        need(stage=="proposal" and self.wire is None,"initial_capture")
        self.wire=body
        raise InitialCaptured()


def initial_wire(rows,item,resource,snapshot,arm):
    capture=CaptureInitial(snapshot,arm)
    # No journal path, no managed client, no provider, no returned fake answer.
    try:
        review_translated_utterances(deepcopy(rows),source_language=item["language"],
            config=config(resource,arm),glossary=GlossaryConfig(),text_client=capture,
            target_utterance_ids=set(item["selected_ids"]),resume=False)
    except InitialCaptured:
        pass
    need(capture.wire is not None,"initial_proposal_not_captured")
    payload=parse(capture.wire["messages"][-1]["content"])
    need([r["utterance_id"] for r in payload["target_utterances"]]==item["selected_ids"],
         "frozen_proposal_targets")
    return capture.wire


def pair_wires(a,b):
    x,y=deepcopy(a),deepcopy(b)
    need(x.pop("thinking")=={"type":"enabled","budget_tokens":2048}
         and y.pop("thinking")=={"type":"enabled","budget_tokens":1024}
         and native.wire_bytes(x)==native.wire_bytes(y),"proposal_pair_non_budget_drift")


def schedule_for(items):
    result=[]
    for lang in LANGS:
        if lang not in items:
            continue
        order=("B","A","A","B") if lang=="ja" else ("A","B","B","A")
        for i,arm in enumerate(order):
            result.append({"language":lang,"arm":arm,"rep":1 if i<2 else 2})
    need(any(j["language"] in ("ja","zh") for j in result)
         and len(result)<=MAX_JOBS,"no_new_language_coverage")
    return result


def runtime_admit(args):
    need(sha(args.registry.read_bytes())==prior.REGISTRY
         and sha(args.lifecycle.read_bytes())==prior.LIFECYCLE,"registry_lifecycle_drift")
    lock=args.lock.resolve(strict=True)
    st=lock.stat()
    need(lock.is_file() and st.st_uid==os.getuid() and not st.st_mode & 0o077,"actual_shared_lock")
    resources=load_model_resources(args.registry,environ={})
    resource=resources.resolve("translation_review",require_local_paths=True)
    vision=resources.resolve("visual_inspection",require_local_paths=True)
    need(resource.adapter=="ninfer_qwen4" and resource.fingerprint()==vision.fingerprint(),
         "selected_role_binding")
    snapshot=Qwen4Snapshot.observe(resource)
    need(snapshot.identity==prior.RUNTIME,"accepted_runtime_drift")
    return resource,snapshot,lock,[st.st_dev,st.st_ino]


def freeze(args):
    root=Path(__file__).resolve().parents[1]
    need(git(root,"rev-parse","HEAD")==args.expected_commit,"candidate_source")
    subprocess.run(["git","-C",str(root),"diff","--quiet","HEAD","--"],check=True)
    resource,snapshot,lock,lock_id=runtime_admit(args)
    items={}
    rows_by_lang={}
    gaps={}
    media=set()
    for lang in LANGS:
        try:
            rows,item=admit_inputs(getattr(args,lang),lang)
        except (OSError,ValueError,TypeError,KeyError,IndexError) as exc:
            gaps[lang]={"type":type(exc).__name__,"detail":str(exc)[:240]}
            continue
        need(item["media_sha256"] not in media,"duplicate_recording")
        media.add(item["media_sha256"])
        a=initial_wire(rows,item,resource,snapshot,"A")
        b=initial_wire(rows,item,resource,snapshot,"B")
        pair_wires(a,b)
        item["initial_wires"]={"A":a,"B":b}
        item["initial_wire_sha256"]={k:sha(native.wire_bytes(v)) for k,v in item["initial_wires"].items()}
        items[lang]=item
        rows_by_lang[lang]=rows
    order=schedule_for(items)
    plan={"schema":"nemovox-69-integrated-proposal-budget/v1","commit":args.expected_commit,
          "tree":git(root,"rev-parse","HEAD^{tree}"),"operational_control":prior.MAIN,
          "runtime":snapshot.receipt(),"registry_sha256":prior.REGISTRY,
          "lifecycle_sha256":prior.LIFECYCLE,"lock_dev_inode":lock_id,"shared_lock":str(lock),
          "cohorts":items,"gaps":gaps,"schedule":order,"max_jobs":len(order),
          "max_posts_per_job":MAX_POSTS_PER_JOB,"max_posts":len(order)*MAX_POSTS_PER_JOB,
          "max_requested_completion_tokens":len(order)*MAX_POSTS_PER_JOB*CAP,
          "call_timeout_s":TIMEOUT_S,"admission_s":ADMISSION_S,
          "min_free_mib":MIN_FREE_MIB,"sampled_owned_ceiling_mib":PEAK_MIB,
          "scope":"developmental_canonical_selected_output_no_media_acquisition_no_render",
          "recovery":"canonical_only_up_to_four_posts_per_job_no_completion_retry"}
    safe_projection(plan)
    return plan,resource,snapshot,lock,rows_by_lang


def projection_receipt(receipt):
    return {k:receipt[k] for k in RECEIPT_KEYS}


def correlate_job(log_path,attempts,dest):
    """Independently correlate original LF-inclusive rows; no raw result copy."""
    raw=log_path.read_bytes()
    lines=raw.splitlines(keepends=True)
    need(lines and all(r.endswith(b"\n") for r in lines),"native_log_partial")
    rows=[(parse(line),line) for line in lines]
    events=[(o,line) for o,line in rows if o["event"]!="throughput"]
    expected=["startup_config","server_start"]+["request_start","request_done"]*len(attempts)
    need([o["event"] for o,_ in events]==expected,"physical_log_cardinality")
    sessions={o["server_instance_id"] for o,_ in rows}
    need(len(sessions)==1 and all(o.get("artifact_type")=="ninfer_serve_request_log"
         and o.get("schema_version")==33 and o["event"] in
            ("startup_config","server_start","throughput","request_start","request_done") for o,_ in rows),
         "native_log_session_envelope")
    startup=events[0][0]["configuration"]
    startup_settings={k:startup[k] for k in STARTUP}
    need(startup_settings==STARTUP,"effective_startup_drift")
    engine=events[1][0]["engine"]
    need(engine["prefix_reuse"] is True and engine["max_concurrency"]==1
         and engine["max_context"]==262144 and engine["context_cache"]["host_capacity_bytes"]==0,
         "effective_server_start_drift")
    correlations=[]
    for i,attempt in enumerate(attempts):
        r=attempt["receipt"]
        start,start_bytes=events[2+i*2]
        done,done_bytes=events[3+i*2]
        need(sha(start_bytes)==r["native_start_sha256"] and sha(done_bytes)==r["native_log_sha256"]
             and done["server_instance_id"]==r["server_instance_id"]
             and done["request"]["request_id"]==r["native_request_id"]
             and done["request"]["engine_request_id"]==r["engine_request_id"],
             "lf_native_identity")
        p=project(start,done,r["response_id"])
        http=(dest/f"call-{i+1:02d}"/"response.http.json").read_bytes()
        need(sha(http)==r["response_sha256"],"original_http_identity")
        verified=correlate_native(answer=parse(http),log=p,cap=r["max_tokens"],
            budget=r["thinking_budget_sent"],effort=r["reasoning_effort_sent"],
            context_limit=r["declared_context_limit"])
        need(all(r[k]==v for k,v in verified.items()),"native_recorrelation")
        # project() is the production allowlist; never copy native result rows.
        correlations.append({"sequence":i+1,"start_sha256":sha(start_bytes),
            "done_sha256":sha(done_bytes),"start_bytes":len(start_bytes),"done_bytes":len(done_bytes),
            "native_request_id":r["native_request_id"],"engine_request_id":r["engine_request_id"],
            "server_instance_id":r["server_instance_id"],"projection":p,
            "production_contract_recorrelated":True})
    for key in ("native_request_id","engine_request_id","response_id","http_request_id","client_request_id"):
        need(len({a["receipt"][key] for a in attempts})==len(attempts),"duplicate_native_identity")
    need(attempts and len({a["receipt"]["session_id"] for a in attempts})==1
         and len({a["receipt"]["server_instance_id"] for a in attempts})==1
         and attempts[0]["receipt"]["cached_prompt_tokens"]==0,"fresh_session_cold_first_request")
    return safe_projection({"native_log_sha256":sha(raw),"native_log_bytes":len(raw),
        "startup":[{"event":o["event"],"sha256_lf_inclusive":sha(line),"bytes":len(line)}
                   for o,line in events[:2]],"effective_startup":startup_settings,
        "correlations":correlations})


def selected_projection(before,after,ids):
    need(len(before)==len(after),"occurrence_count")
    selected=[]
    for old,new in zip(before,after,strict=True):
        uid=cu.uid(old)
        need(cu.uid(new)==uid,"occurrence_order")
        if uid not in ids:
            need(old==new,"nonselected_changed")
            continue
        def immutable(r):
            return {k:v for k,v in r.items() if k not in ("translated_text","translation_unit")
                    and not k.startswith(("translation_review","translation_comparison"))
                    and k!="translation_comparative_review"}
        need(immutable(old)==immutable(new),"immutable_source_primary")
        comp=new.get("translation_comparative_review")
        passage=new.get("translation_review_passage")
        selected.append({**source_row(old),"primary":old["machine_translated_text"],
            "proposal":new.get("translation_reviewed_text"),"selected":new["translated_text"],
            "status":new.get("translation_review_status"),"reason":new.get("translation_review_reason"),
            "comparison":None if comp is None else {k:comp[k] for k in
                ("choice","reason","findings") if k in comp},
            "atomic_passage":None if passage is None else {k:passage[k] for k in
                ("utterance_id","target_ids","atomic_connected_allocation","proposal_allocation",
                 "verdict") if k in passage},
            "selected_unit":new.get("translation_unit"),
            "proposal_request_ref":new.get("translation_review_proposal_request_sha256"),
            "comparison_request_ref":new.get("translation_review_comparison_request_sha256"),
            "evidence_request":new.get("translation_review_evidence_assessment"),
            "admitted_terms":new.get("translation_review_discourse_terms",[])})
    need([x["id"] for x in selected]==list(ids),"selected_coverage")
    cu.validate_selected_units([r for r in after if cu.uid(r) in ids],require_complete=True)
    return safe_projection(selected)


def checkpoint_projection(path,attempts,require_complete):
    if not path.is_file():
        need(not require_complete,"missing_completed_checkpoint")
        return {"checkpoint_present":False,"requests":[],"unbound_attempts":list(range(1,len(attempts)+1))}
    raw=path.read_bytes()
    doc=parse(raw)
    need(doc["schema"]=="native-review-progress/v6","current_checkpoint_schema")
    by_wire={}
    for i,a in enumerate(attempts,1):
        by_wire.setdefault(a["receipt"]["request_sha256"],[]).append((i,a))
    records=[]
    bound=set()
    for key,wrapped in doc["records"].items():
        rec=wrapped["record"]
        need(digest(rec)==wrapped["sha256"] and rec["base_sha256"]==key,"checkpoint_record_digest")
        for ref,request in rec["requests"].items():
            need(digest(request)==ref,"checkpoint_request_digest")
            physical=request["diagnostics"].get("completion_attempts",[])
            need(len(physical)==1,"checkpoint_physical_cardinality")
            r=physical[0]
            candidates=[(i,a) for i,a in by_wire.get(r["request_sha256"],[])
                        if a["receipt"]["response_id"]==r["response_id"]]
            need(len(candidates)==1,"checkpoint_physical_binding")
            i,a=candidates[0]
            body,images=native.wire_body(request["messages"],r["max_tokens"],
                r["thinking_budget_sent"],r["reasoning_effort_sent"],
                {"type":"json_schema","schema":request["schema"]},0.0)
            need(not images and native.wire_bytes(body)==native.wire_bytes(a["wire"])
                 and sha(native.wire_bytes(body))==r["request_sha256"],
                 "checkpoint_actual_wire_binding")
            need(i not in bound and projection_receipt(r)==a["receipt"],"checkpoint_attempt_duplicate_or_drift")
            response=request["response"][0]
            need(response["message"]["content"]==a["visible_text"]
                 and response["finish_reason"]==a["finish_reason"],"checkpoint_visible_response_binding")
            stage=request["stage"]
            need(stage in ("proposal","proposal_recovery","comparison","comparison_recovery")
                 and stage.startswith(a["stage"]),"checkpoint_stage_binding")
            payload=parse(request["messages"][-1]["content"])
            record={"stage":stage,"sequence":i,"logical_request_sha256":ref,
                    "record_sha256":wrapped["sha256"],"context_sha256":rec["context_sha256"]}
            if a["stage"]=="comparison":
                aliases,_,members=comparison_ownership(payload,request["schema"])
                record["owners"]=members
                if a["finish_reason"]=="stop":
                    try:
                        record["derived_decisions"]=keyed_decisions({"choices":[
                            {"finish_reason":"stop","message":{"content":a["visible_text"]}}]},aliases)
                    except (ValueError,TypeError,KeyError,IndexError):
                        record["derived_decisions"]=None
            records.append(record)
            bound.add(i)
    missing=sorted(set(range(1,len(attempts)+1))-bound)
    need(not require_complete or not missing,"completed_checkpoint_missing_attempt")
    return safe_projection({"checkpoint_present":True,"checkpoint_sha256":sha(raw),
                            "checkpoint_bytes":len(raw),"requests":records,"unbound_attempts":missing})


def run_job(spec,item,rows,resource,snapshot,lock,manager,plan,args,dest,began):
    dest.mkdir(mode=0o700)
    ck=dest/"translation-review.checkpoint.json"
    attempts=[]
    physical=[]
    selected=None
    report=None
    cap_stop=False
    before=len(manager.selected_stages)
    original=native.read_response
    client=None
    expected=None
    stage=None
    try:
        with managed_text_client(manager,resource,timeout_s=TIMEOUT_S,
                                 reasoning_effort="xhigh",wire_protocol="ninfer_messages") as client:
            need(client.execution_fingerprint==snapshot.identity,"managed_snapshot_drift")
            actual=client.complete

            def observed_read(http,method,path,**kw):
                need(method=="POST" and path=="/v1/messages" and expected is not None
                     and kw["content"]==expected and len(physical)==len(attempts),
                     "actual_wire_or_attempt_drift")
                d=dest/f"call-{len(physical)+1:02d}"
                d.mkdir(mode=0o700)
                journal=client.attempt_journal
                intent=journal.pending.read_bytes()
                need(parse(intent)["request_sha256"]==sha(expected),"intent_wire_binding")
                write(d/"request.http.json",expected)
                write(d/"intent.json",intent)
                physical.append({"sequence":len(physical)+1,"request_sha256":sha(expected)})
                status,raw=original(http,method,path,**kw)
                write(d/"response.http.json",raw)
                physical[-1].update(status=status,response_sha256=sha(raw))
                return status,raw

            def observed_complete(**kwargs):
                nonlocal expected,stage
                if len(physical)>=MAX_POSTS_PER_JOB or time.monotonic()-began>=ADMISSION_S:
                    raise AdmissionStop()
                stage,body=wire_for(kwargs,spec["arm"])
                expected=native.wire_bytes(body)
                if not physical:
                    need(stage=="proposal" and sha(expected)==item["initial_wire_sha256"][spec["arm"]],
                         "initial_wire_drift")
                reply=actual(**kwargs)
                di=reply["_client_request_diagnostics"]["completion_attempts"]
                need(len(di)==1 and len(physical)==len(attempts)+1,"one_native_attempt")
                r=di[0]
                obs=physical[-1]
                need(r["request_sha256"]==obs["request_sha256"]==sha(expected)
                     and r["response_sha256"]==obs["response_sha256"],"response_wire_binding")
                journal=client.attempt_journal
                terminal=journal.terminal.read_bytes()
                term=parse(terminal)["receipt"]
                need(not journal.pending.exists() and all(r[k]==term[k] for k in
                    ("session_id","client_request_id","request_sha256","response_sha256",
                     "response_id","http_request_id","native_log_sha256","max_tokens","stop_reason")),
                     "durable_terminal_binding")
                d=dest/f"call-{len(physical):02d}"
                write(d/"terminal.json",terminal)
                choice=reply["choices"][0]
                a={"sequence":len(physical),"stage":stage,"wire":body,
                   "receipt":projection_receipt(r),"finish_reason":choice["finish_reason"],
                   "visible_text":choice["message"]["content"]}
                transfer_write(d/"attempt-projection.json",a)
                attempts.append(a)
                expected=None
                return reply

            def checked_complete(**kwargs):
                try:
                    return observed_complete(**kwargs)
                except (ValueError, TypeError, KeyError, IndexError, OSError) as exc:
                    raise IntegrityStop(type(exc).__name__) from exc

            try:
                with patch.object(native,"read_response",observed_read),patch.object(client,"complete",checked_complete):
                    try:
                        selected,report=review_translated_utterances(deepcopy(rows),
                            source_language=spec["language"],config=config(resource,spec["arm"]),
                            glossary=GlossaryConfig(),text_client=client,checkpoint_path=ck,
                            target_utterance_ids=set(item["selected_ids"]),resume=False)
                    except AdmissionStop:
                        cap_stop=True
            finally:
                guard=getattr(client,"_guard",None)
                if guard is not None:
                    log=Path(guard.root)/"requests-private.jsonl"
                    if log.is_file() and not log.is_symlink():
                        write(dest/"native-requests-private.jsonl",log.read_bytes())
                if client.attempt_journal is not None and client.attempt_journal.pending.exists():
                    write(dest/"unresolved-intent.json",client.attempt_journal.pending.read_bytes())
    finally:
        # This receipt is written even on unexpected exception; no raw response included.
        releases=manager.selected_stages[before:]
        release={k:releases[0][k] for k in RELEASE_KEYS} if len(releases)==1 else None
        transfer_write(dest/"job-execution.json",{**spec,"physical":physical,
            "completed_attempts":len(attempts),"cap_stop":cap_stop,"release":release,
            "release_observed":not manager.selected_journal.exists() and not listeners(8001),
            "unresolved_intent":(dest/"unresolved-intent.json").exists()})
    need(release is not None and release["gpu_restored"] is True and release["sample_errors"]==0
         and release["sampled_owned_peak_mib"]<=PEAK_MIB
         and not manager.selected_journal.exists() and not listeners(8001)
         and not (dest/"unresolved-intent.json").exists()
         and len(physical)==len(attempts) and 1<=len(attempts)<=MAX_POSTS_PER_JOB,
         "release_or_attempt_integrity")
    complete=report is not None and report["status"]=="completed" and report["reviewed"]==len(item["selected_ids"])
    if complete:
        need(release["stage_completed"] is True and report["completion_retries"]==0
             and len(report["native_attempts"])==len(attempts)
             and [projection_receipt(r) for r in report["native_attempts"]]==[a["receipt"] for a in attempts]
             and len(report["evidence_assessments"])==len(item["selected_ids"])
             and {x["target_id"] for x in report["evidence_assessments"]}==set(item["selected_ids"])
             and all(x["kind"]=="none" and x["focus"]=="none" and not x["reference_id"]
                     and not x["question"] for x in report["evidence_assessments"])
             and not report["supplementary_evidence"],
             "completed_canonical_receipts")
    correlation=correlate_job(dest/"native-requests-private.jsonl",attempts,dest)
    cp=checkpoint_projection(ck,attempts,complete)
    selection=None if selected is None else selected_projection(rows,selected,item["selected_ids"])
    if complete:
        reqs={r["logical_request_sha256"]:r for r in cp["requests"]}
        for row in selection:
            prop=reqs.get(row["proposal_request_ref"])
            need(prop is not None and prop["stage"].startswith("proposal"),"selected_proposal_binding")
            if row["comparison_request_ref"] is not None:
                comp=reqs.get(row["comparison_request_ref"])
                need(comp is not None and comp["stage"].startswith("comparison")
                     and any(row["id"] in members for members in comp["owners"].values()),
                     "selected_comparison_owner_binding")
    # A cap stop has no actual returned selected result; do not invent one.
    data={**spec,"status":"COMPLETE" if complete else "CAPPED" if cap_stop else "REVIEW_NOT_COMPLETE",
          "review_report":None if report is None else {k:report[k] for k in REPORT_KEYS},
          "selection":selection,"checkpoint":cp,"correlation":correlation,"release":release,
          "attempts":[{"sequence":a["sequence"],"stage":a["stage"],"receipt":a["receipt"]}
                      for a in attempts],
          "error_count":None if report is None else len(report["errors"]),
          "proposal_recovery_count":None if report is None else len(report["proposal_recoveries"]),
          "comparison_recovery_count":None if report is None else len(report["comparison_recoveries"])}
    transfer_write(dest/"job-transfer.json",data)
    return data


def cost_screens(jobs,plan):
    screens=[]
    for lang in plan["cohorts"]:
        arms={arm:[j for j in jobs if j["language"]==lang and j["arm"]==arm] for arm in ("A","B")}
        if any(len(v)!=2 or {j["rep"] for j in v}!={1,2} for v in arms.values()):
            screens.append({"language":lang,"screen":"INCOMPLETE"})
            continue
        def total(js):
            receipts=[a["receipt"] for j in js for a in j["attempts"]]
            return {"request_wall_s":sum(r["wall_s"] for r in receipts),
                    "output_tokens":sum(r["output_tokens"] for r in receipts),
                    "prompt_tokens":sum(r["prompt_tokens"] for r in receipts),
                    "cached_prompt_tokens":sum(r["cached_prompt_tokens"] for r in receipts),
                    "computed_prefill_tokens":sum(r["computed_prefill_tokens"] for r in receipts),
                    "model_thinking_tokens":sum(r["model_thinking_tokens"] for r in receipts),
                    "thinking_control_tokens":sum(r["thinking_control_tokens"] for r in receipts),
                    "session_wall_s":sum(j["release"]["wall_s"] for j in js),
                    "peak_mib":max(j["release"]["sampled_owned_peak_mib"] for j in js),
                    "posts":len(receipts),"complete_jobs":sum(j["status"]=="COMPLETE" for j in js),
                    "proposal_posts":sum(a["stage"]=="proposal" for j in js for a in j["attempts"]),
                    "comparison_posts":sum(a["stage"]=="comparison" for j in js for a in j["attempts"]),
                    "recovery_overhead":sum((j.get("proposal_recovery_count") or 0)
                        +(j.get("comparison_recovery_count") or 0)
                        +len((j.get("review_report") or {}).get("subdivisions",[])) for j in js),
                    "stage_costs":{stage:{
                        "request_wall_s":sum(a["receipt"]["wall_s"] for j in js for a in j["attempts"] if a["stage"]==stage),
                        "output_tokens":sum(a["receipt"]["output_tokens"] for j in js for a in j["attempts"] if a["stage"]==stage),
                        "cached_prompt_tokens":sum(a["receipt"]["cached_prompt_tokens"] for j in js for a in j["attempts"] if a["stage"]==stage),
                        "computed_prefill_tokens":sum(a["receipt"]["computed_prefill_tokens"] for j in js for a in j["attempts"] if a["stage"]==stage)}
                        for stage in ("proposal","comparison")}}
        a,b=total(arms["A"]),total(arms["B"])
        ratios={k:b[k]/a[k] if a[k]>0 else None for k in
                ("request_wall_s","output_tokens","session_wall_s")}
        guards={"request_wall":ratios["request_wall_s"] is not None and ratios["request_wall_s"]<=.9,
                "output":ratios["output_tokens"] is not None and ratios["output_tokens"]<=.9,
                "session_wall":ratios["session_wall_s"] is not None and ratios["session_wall_s"]<=1.05,
                "owned_peak":b["peak_mib"]<=a["peak_mib"]+512,
                "no_extra_recovery":b["recovery_overhead"]<=a["recovery_overhead"],
                "complete":a["complete_jobs"]==b["complete_jobs"]==2}
        screens.append({"language":lang,"A":a,"B":b,"ratios":ratios,"guards":guards,
                        "screen":"PASS" if all(guards.values()) else "FAIL"})
    return screens


def blinded(jobs,plan,rows_by_lang):
    cases=[]
    mapping={}
    for lang,item in plan["cohorts"].items():
        rows=rows_by_lang[lang]
        context=[source_row(r) for r in rows]
        for rep in (1,2):
            outputs=[]
            for arm in ("A","B"):
                key=sha(encode([plan["commit"],lang,rep,arm,"blind-s3"]))[:24]
                job=next((j for j in jobs if (j["language"],j["rep"],j["arm"])==(lang,rep,arm)),None)
                selection=None if job is None else job["selection"]
                outputs.append({"id":key,"rows":None if selection is None else
                    [{k:r[k] for k in ("id","proposal","selected")} for r in selection]})
                mapping[key]={"language":lang,"rep":rep,"arm":arm}
            cases.append({"language":lang,"rep":rep,"source_context":context,
                          "groups":item["groups"],"primary":[{"id":cu.uid(r),"english":r["machine_translated_text"]}
                               for r in rows if cu.uid(r) in item["selected_ids"]],
                          "outputs":sorted(outputs,key=lambda v:v["id"])})
    return {"scope":"text_relative_developmental","cases":cases},mapping


def execute(plan,resource,snapshot,lock,rows,args):
    marker=args.plan.with_name(args.plan.name+".execution-started")
    with marker.open("xb") as f:
        f.write(encode({"commit":plan["commit"],"plan_sha256":args.plan_sha})+b"\n")
        f.flush()
        os.fsync(f.fileno())
    out=private_dir(args.output)
    out.mkdir(mode=0o700)
    manager=ModelLifecycle(config_path=args.lifecycle,lock_path=lock)
    jobs=[]
    seen=set()
    seen_owners=set()
    began=time.monotonic()
    try:
        for i,spec in enumerate(plan["schedule"],1):
            need(time.monotonic()-began<ADMISSION_S,"campaign_admission")
            snapshot.check(source=True)
            st=lock.stat()
            need([st.st_dev,st.st_ino]==plan["lock_dev_inode"]
                 and sha(args.registry.read_bytes())==prior.REGISTRY
                 and sha(args.lifecycle.read_bytes())==prior.LIFECYCLE
                 and not manager.selected_journal.exists() and not listeners(8001)
                 and gpu_free()>=MIN_FREE_MIB,"host_admission")
            lang=spec["language"]
            job=run_job(spec,plan["cohorts"][lang],rows[lang],resource,snapshot,lock,manager,
                        plan,args,out/f"job-{i:02d}",began)
            server={a["receipt"]["server_instance_id"] for a in job["attempts"]}
            owners={a["receipt"]["session_id"] for a in job["attempts"]}
            need(len(server)==len(owners)==1 and not server.intersection(seen)
                 and not owners.intersection(seen_owners),"distinct_owned_session")
            seen.update(server)
            seen_owners.update(owners)
            jobs.append(job)
    finally:
        transfer_write(out/"campaign.json",{"plan_sha256":args.plan_sha,
            "jobs":[{"language":j["language"],"arm":j["arm"],"rep":j["rep"],"status":j["status"]}
                    for j in jobs],"completed_job_records":len(jobs),"wall_s":time.monotonic()-began,
            "release_verified":not manager.selected_journal.exists() and not listeners(8001),
            "cost_screens":cost_screens(jobs,plan),"semantic_acceptance":"NOT_ADJUDICATED",
            "production_integration":False})
        blind,mapping=blinded(jobs,plan,rows)
        transfer_write(out/"blinded-assessment.json",blind)
        transfer_write(out/"blind-mapping.json",mapping)
    return 0 if len(jobs)==len(plan["schedule"]) and all(j["status"]=="COMPLETE" for j in jobs) else 1


def inventory_file(path):
    return {"bytes":path.stat().st_size,"sha256":sha(path.read_bytes())}


def package(args):
    """Exact allowlisted payload paths, no recursive tar of scratch or native logs."""
    plan_raw=args.plan.read_bytes()
    need(sha(plan_raw)==args.plan_sha,"package_plan_identity")
    plan=parse(plan_raw)
    need(plan["schema"]=="nemovox-69-integrated-proposal-budget/v1"
         and plan["commit"]==args.expected_commit,"package_source")
    dest=private_dir(args.bundle)
    need(not dest.exists(),"archive_exists")
    payloads={"frozen-plan.json":plan_raw}
    omitted=[]
    def add(path,name):
        need(path.is_file() and not path.is_symlink(),"unsafe_transfer_file")
        raw=path.read_bytes()
        if name.endswith(".json"):
            safe_projection(parse(raw))
        payloads[name]=raw
    for path,name in ((args.approval,"approval.json"),(args.checks,"checks.json"),
                      (args.preservation,"preservation.json"),(args.friction,"friction.yaml")):
        if path is not None:
            add(path,name)
    if args.output is not None and args.output.is_dir():
        for name in ("campaign.json","blinded-assessment.json","blind-mapping.json"):
            path=args.output/name
            if path.is_file():
                add(path,name)
        for i in range(1,len(plan["schedule"])+1):
            job=args.output/f"job-{i:02d}"
            if not job.is_dir():
                continue
            need(not job.is_symlink(),"unsafe_job_dir")
            for name in ("job-transfer.json","job-execution.json"):
                if (job/name).is_file():
                    add(job/name,f"job-{i:02d}/{name}")
            for name in ("translation-review.checkpoint.json","native-requests-private.jsonl",
                         "unresolved-intent.json",".translation-review.checkpoint.json.ninfer-terminal",
                         ".translation-review.checkpoint.json.ninfer-inflight"):
                if (job/name).is_file():
                    omitted.append({"path":f"job-{i:02d}/{name}",**inventory_file(job/name)})
            for n in range(1,MAX_POSTS_PER_JOB+1):
                d=job/f"call-{n:02d}"
                if not d.is_dir():
                    continue
                need(not d.is_symlink(),"unsafe_call_dir")
                if (d/"attempt-projection.json").is_file():
                    add(d/"attempt-projection.json",f"job-{i:02d}/call-{n:02d}/attempt-projection.json")
                for name in ("request.http.json","response.http.json","intent.json","terminal.json"):
                    if (d/name).is_file():
                        omitted.append({"path":f"job-{i:02d}/call-{n:02d}/{name}",**inventory_file(d/name)})
    payloads["omitted-host-inventory.json"]=encode(omitted)+b"\n"
    # The full exact plan is permitted private text input, not hidden model output.
    safe_projection(plan)
    manifest={"schema":"nemovox-69-s3-private-manifest/v1","commit":plan["commit"],
              "tree":plan["tree"],"plan_sha256":args.plan_sha,
              "members":[{"path":n,"bytes":len(raw),"sha256":sha(raw)}
                         for n,raw in sorted(payloads.items())]}
    manifest_raw=encode(manifest)+b"\n"
    payloads["private-manifest.json"]=manifest_raw
    with dest.open("xb") as f:
        with tarfile.open(fileobj=f,mode="w:gz") as tf:
            for name,raw in sorted(payloads.items()):
                info=tarfile.TarInfo(name)
                info.size=len(raw)
                info.mode=0o600
                tf.addfile(info,io.BytesIO(raw))
        f.flush()
        os.fsync(f.fileno())
    with tarfile.open(dest,"r:gz") as tf:
        members=tf.getmembers()
        need(len(members)==len(payloads) and {m.name for m in members}==set(payloads)
             and all(m.isfile() and tf.extractfile(m).read()==payloads[m.name] for m in members),
             "archive_readback")
    print(json.dumps({"archive":str(dest),"bytes":dest.stat().st_size,"sha256":sha(dest.read_bytes()),
                      "manifest_sha256":sha(manifest_raw),"members":len(payloads)}))
    return 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("prepare","execute","package"))
    p.add_argument("--expected-commit",required=True)
    for name in ("fr","ja","zh","registry","lifecycle","lock","plan","approval","output",
                 "bundle","checks","preservation","friction"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--plan-sha")
    args=p.parse_args()
    os.umask(0o077)
    need(args.plan is not None,"plan_required")
    args.plan=private_dir(args.plan)
    if args.phase=="package":
        need(args.bundle is not None and args.plan_sha is not None,"package_arguments")
        return package(args)
    need(all(getattr(args,k) is not None for k in ("fr","ja","zh","registry","lifecycle","lock")),
         "input_arguments")
    if args.phase=="prepare":
        need(not args.plan.exists() and args.plan_sha is None and args.approval is None
             and args.output is None,"fresh_prepare")
    else:
        need(args.output is not None and not private_dir(args.output).exists()
             and args.approval is not None and args.plan_sha is not None
             and not args.plan.with_name(args.plan.name+".execution-started").exists()
             and sha(args.plan.read_bytes())==args.plan_sha,"approved_fresh_execution")
        approval=parse(args.approval.read_bytes())
        need(approval.get("plan_sha256")==args.plan_sha and approval.get("commit")==args.expected_commit
             and isinstance(approval.get("operator_verbatim"),str) and approval["operator_verbatim"].strip(),
             "operator_approval_receipt")
    plan,resource,snapshot,lock,rows=freeze(args)
    raw=encode(plan)+b"\n"
    if args.phase=="prepare":
        write(args.plan,raw)
        print(json.dumps({"status":"PREPARED_NO_INFERENCE","plan_sha256":sha(raw),
                          "commit":plan["commit"],"languages":list(plan["cohorts"]),
                          "excluded_languages":list(plan["gaps"]),"jobs":plan["max_jobs"],
                          "max_posts":plan["max_posts"],"max_requested_completion_tokens":plan["max_requested_completion_tokens"]}))
        return 0
    need(raw==args.plan.read_bytes() and sha(raw)==args.plan_sha,"frozen_plan_drift")
    return execute(plan,resource,snapshot,lock,rows,args)


if __name__=="__main__":
    raise SystemExit(main())

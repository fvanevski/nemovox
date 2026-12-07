"""Phase B: frozen exposed screening, not promotion or a second subtitle pipeline.

freeze is CPU/read-only except private output. admit uses three synthetic
requests. run requires a separately reviewed release binding the exact plan,
admission receipt and source head. Never read holdout/reference answers here.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from unittest.mock import patch

import httpx

from scripts import basalt_review_client as b
from scripts import qualify_basalt_protocol as probe
from scripts.evaluate_semantic_review import admit_baseline_contract, request_audit, verify
from nvidia_transcribe import connected_units, review_execution, translation_review as review
from nvidia_transcribe.caption_context import static_context
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.presentation import admit_observations
from nvidia_transcribe.qwen4_runtime import Qwen4Snapshot
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.refinement import GlossaryConfig
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, ResourceLifecycleError
from nvidia_transcribe.ninfer_messages_client import NInferMessagesTextClient
from nvidia_transcribe.review_evidence import ReviewEvidenceProvider
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig, StageInference
from nvidia_transcribe.specialist_translation import validate_translated_rows
from nvidia_transcribe.subtitle_pipeline import validate_deferred_review

BASE="0ce7b9090ab4982a17c530f9eaae772b4bba3be7"
NINFER_ID="e5d07f1f4229cb7c053e9ed853e38db12c9b4903ba8da6a970ef2af625bbe1f4"
ARMS=("N0","B0","N1","B1")
ORDERS=(
    ("N0","B0","B1","N1"),("B1","N1","N0","B0"),
    ("B0","N1","N0","B1"),("N1","B0","B1","N0"),
    ("N0","B1","B0","N1"),("B1","N0","N1","B0"),
)
LIMITS={"cell_posts":40,"cell_reserved_output_tokens":262144,"cell_seconds":1200,
        "campaign_seconds":14400,"cells":24,"campaign_posts":960,
        "campaign_reserved_output_tokens":6291456}
ROOT=Path(__file__).resolve().parents[1]
PLAN_SCHEMA="nemovox-basalt-screening/v1"


def require(ok,reason):
    if not ok:raise ValueError(reason)


def read(path):
    return json.loads(Path(path).read_bytes(),object_pairs_hook=probe.unique)


def new_root(path):
    p=Path(path)
    require(p.is_absolute() and not p.exists(),"fresh absolute output path required")
    b.private_dir(p.parent)
    p.mkdir(mode=0o700);return p


def source_identity(expected):
    require(re.fullmatch(r"[0-9a-f]{40}",expected) is not None,"exact source commit required")
    require(b.git(ROOT,"rev-parse","HEAD")==expected and
            not b.git(ROOT,"status","--porcelain","--untracked-files=no"),"candidate source drift")
    require(Path(review.__file__).resolve().is_relative_to(ROOT/"src") and
            Path(review_execution.__file__).resolve().is_relative_to(ROOT/"src"),"wrong imports")
    return {"commit":expected,"tree":b.git(ROOT,"rev-parse","HEAD^{tree}"),
            "native_prompt":review._NATIVE_PROMPT_VERSION,"review_schema":review_execution.SCHEMA}


def artifact(spec):
    require(isinstance(spec,dict) and set(spec)=={"path","sha256"} and
            Path(spec["path"]).is_absolute() and re.fullmatch(r"[0-9a-f]{64}",spec["sha256"]),
            "invalid file identity")
    p=Path(spec["path"])
    require(p.is_file(),"missing retained artifact")
    verify(p,spec["sha256"])
    return p


def owned_complete(ids,rows):
    chosen=set(ids)
    require(len(chosen)==len(ids) and chosen and chosen<={connected_units.uid(r) for r in rows},
            "invalid target selection")
    for group in connected_units.groups(rows):
        owned={connected_units.uid(rows[i]) for i in group}
        require(not (owned&chosen) or owned<=chosen,"split atomic group")


def checkpoint_requests(path):
    doc=read(path)
    require(doc.get("schema")==review_execution.SCHEMA,"current native checkpoint required")
    requests={}
    for key,wrapped in doc["records"].items():
        record=wrapped["record"]
        require(digest(record)==wrapped["sha256"] and record["base_sha256"]==key,
                "checkpoint record digest")
        for rid,entry in record["requests"].items():
            require(digest(entry)==rid and rid not in requests,"checkpoint request digest/uniqueness")
            if entry["stage"] in ("proposal","comparison"):
                requests[rid]=entry
    return requests


def request_owners(entry,rows):
    require(entry["stage"] in ("proposal","comparison") and not entry.get("transport_error"),
            "not an initial native request")
    messages=entry["messages"];schema=entry["schema"]
    require(isinstance(messages,list) and messages and isinstance(messages[-1]["content"],str),
            "native text request required")
    payload=json.loads(messages[-1]["content"],object_pairs_hook=probe.unique)
    by_id={connected_units.uid(r):r for r in rows}
    if entry["stage"]=="proposal":
        targets=payload["target_utterances"]
        ids=[r["utterance_id"] for r in targets]
        item=schema["properties"]["reviews"]["items"]
        require(set(item["properties"]["utterance_id"]["enum"])==set(ids),
                "proposal schema owner mismatch")
    else:
        _,targets,owners=review_execution.comparison_ownership(payload,schema)
        ids=[uid for members in owners.values() for uid in members]
    require(len(ids)==len(set(ids)) and ids,"empty or duplicate fixed owners")
    for t in targets:
        r=by_id[t["utterance_id"]]
        require(t["source_text"]==r["source_text"],"fixed source mismatch")
        if "machine_translation" in t:
            require(t["machine_translation"]==r["machine_translated_text"],"fixed primary mismatch")
    owned_complete(ids,rows)
    return ids


def admit_record(record,*,check_media=True):
    require(set(record)=={"id","language","recording_group","exposure","rationale",
                "contract","media","presentation","checkpoint","selected_ids","fixed_proposal","fixed_comparison"},
            "unknown/missing corpus fields")
    require(re.fullmatch(r"[a-zA-Z0-9_-]{1,48}",record["id"]) and record["language"] in ("fr","ja","zh")
            and isinstance(record["recording_group"],str) and record["recording_group"].strip()
            and record["exposure"]=="exposed_development"
            and isinstance(record["rationale"],str) and record["rationale"].strip(),"record metadata")
    contract=read(artifact(record["contract"])); rows=contract["utterances"]
    media=artifact(record["media"]) if check_media else Path(record["media"]["path"])
    require(contract["source_language"]==record["language"] and
            contract["source"]["content_sha256"]==record["media"]["sha256"],"media/language identity")
    admit_baseline_contract(contract,media if check_media else None)
    require(all(connected_units.native(r) for r in rows),"native occurrence contract required")
    mt=contract["translation"]; prior=contract["translation_review"]
    require(mt.get("backend")=="specialist" and mt["lang_pair"]==record["language"]+"-en"
            and mt["primary_failures"]==0 and mt["fallback_occurrences"]==0,
            "selected Hy-MT3 primary-only retained input required")
    require(prior["status"]=="completed" and prior["glossary_digest"]==GlossaryConfig().digest(),
            "ordinary complete empty-glossary baseline required")
    validate_translated_rows(rows,mt)
    validate_deferred_review(rows,prior,mt)
    connected_units.validate_selected_units(rows,require_complete=True)
    observations=admit_observations(read(artifact(record["presentation"])),contract["source"])
    owned_complete(record["selected_ids"],rows)
    require(8<=len(record["selected_ids"])<=24,"recording selection 8..24 occurrences")
    reqs=checkpoint_requests(artifact(record["checkpoint"]))
    fixed={}
    for stage,key in (("proposal","fixed_proposal"),("comparison","fixed_comparison")):
        rid=record[key]
        entry=reqs[rid]
        require(entry["stage"]==stage,"wrong fixed request stage")
        ids=request_owners(entry,rows)
        require(set(ids)<=set(record["selected_ids"]),"fixed request not inside sealed selection")
        # Only request inputs are used, never historical provider answers.
        fixed[stage]={"historical_request_sha256":rid,"messages":entry["messages"],
                      "schema":entry["schema"],"owner_ids":ids}
    return contract,media,observations,fixed


def validate_records(records):
    require(isinstance(records,list) and len(records)==6,"six development recordings required")
    require(Counter(r["language"] for r in records)=={"fr":2,"ja":2,"zh":2},
            "two recordings per supported language")
    for key in ("id","recording_group"):
        require(len({r[key] for r in records})==6,"duplicate recording identity/group")
    require(len({r["media"]["sha256"] for r in records})==6,"duplicate media")
    require(60<=sum(len(r["selected_ids"]) for r in records)<=100,"60..100 occurrences required")


def matrix(records):
    ordered=sorted(records,key=lambda r:(r["language"],r["id"]))
    return [{"recording":record["id"],"arm":arm} for record,order in zip(ordered,ORDERS) for arm in order]


def controls(arm):
    require(arm in ARMS,"unknown arm")
    if arm.endswith("0"):
        return SemanticProcessingConfig()
    return SemanticProcessingConfig(
        proposal=StageInference("xhigh",8192,16384,32768),
        comparison=StageInference("xhigh",4096,16384))


def policy(arm,identity,endpoint):
    return review.TranslationReviewConfig(profile="balanced",style="natural",target_language="en",
        base_url=endpoint,model="chat",resource_fingerprint=identity,timeout_s=600.,
        max_tokens=8192,temperature=0.,wire_protocol="ninfer_messages",
        reasoning_effort="xhigh",thinking_budget=2048,semantic_processing=controls(arm))


def install_for(args):
    return b.Install.observe(args.basalt_root,args.basalt_python,args.pack,args.port,args.lock)


def resources_for(args):
    reg=load_model_resources(args.model_resources)
    review_resource=reg.resolve("translation_review",require_local_paths=True)
    visual=reg.resolve("visual_inspection",require_local_paths=True)
    acoustic=reg.resolve("asr",require_local_paths=True)
    require(visual.fingerprint()==review_resource.fingerprint(),"selected visual resource must inherit review")
    require(acoustic.adapter=="moss_events","actual acoustic resource mismatch")
    snapshot=Qwen4Snapshot.observe(review_resource)
    require(snapshot.identity==NINFER_ID,"accepted NInfer identity drift; Central re-admission required")
    return review_resource,visual,acoustic,snapshot


def runtime_binding(args,install,resources=None):
    res,visual,acoustic,snapshot=resources or resources_for(args)
    return {"basalt":install.receipt,"basalt_identity":install.identity,
            "ninfer":snapshot.receipt(),"ninfer_identity":snapshot.identity,
            "registry_sha256":probe.file_digest(args.model_resources),
            "lifecycle_sha256":probe.file_digest(args.lifecycle_config),
            "visual_resource":visual.fingerprint(),"acoustic_resource":acoustic.fingerprint()}


def catalog(args):
    source_identity(args.expected_commit)
    rows=read(args.contract)["utterances"]
    reqs=checkpoint_requests(args.checkpoint)
    eligible=[]
    for key,entry in reqs.items():
        try:ids=request_owners(entry,rows)
        except (ValueError,KeyError,TypeError):continue
        eligible.append({"sha256":key,"stage":entry["stage"],"owner_ids":ids})
    print(json.dumps({"contract_sha256":probe.file_digest(args.contract),
        "checkpoint_sha256":probe.file_digest(args.checkpoint),
        "row_count":len(rows),"requests":eligible},ensure_ascii=False,indent=2))


def freeze(args):
    identity=source_identity(args.expected_commit)
    inventory=read(args.inventory)
    require(set(inventory)=={"schema","records","assessment_plan"} and
            inventory["schema"]=="nemovox-basalt-screening-inventory/v1","inventory schema")
    require(isinstance(inventory["assessment_plan"],str) and inventory["assessment_plan"].strip(),
            "prospective assessment and reference isolation plan")
    records=inventory["records"];validate_records(records)
    install=install_for(args)
    runtime=runtime_binding(args,install)
    owners=[]
    for record in records:
        contract,_,obs,fixed=admit_record(record)
        owners.append({"recording":record["id"],"rows":len(contract["utterances"]),
            "selected_ids":record["selected_ids"],"fixed":{stage:{
                "request_sha256":doc["historical_request_sha256"],"owner_ids":doc["owner_ids"],
                "input_sha256":digest({"messages":doc["messages"],"schema":doc["schema"]})}
                for stage,doc in fixed.items()},
            "static_presentation_sha256":digest(static_context(obs))})
    plan={"schema":PLAN_SCHEMA,"source":identity,"control":BASE,
          "runtime":runtime,"inventory":inventory,"owners":owners,"matrix":matrix(records),
          "limits":LIMITS,"arms":{arm:controls(arm).as_dict() for arm in ARMS}}
    b.private_dir(Path(args.output).parent)
    probe.write(Path(args.output),plan)
    print(json.dumps({"plan":args.output,"sha256":probe.file_digest(args.output),
                      "recordings":len(records),"selected":sum(len(r["selected_ids"]) for r in records)}))


class AuditedNInfer:
    """Use the existing managed client unchanged; capture every actual POST.

    Only this sequential research process patches its own httpx send call.
    Never substitute a provider, suppress a failed attempt or replay unknown work.
    """
    def __init__(self,manager,resource,snapshot,output,budget):
        self.manager=manager;self.resource=resource;self.snapshot=snapshot
        self.output=Path(output);self.output.mkdir(mode=0o700)
        self.budget=budget;self.client=None;self.scope=None;self.guard=None

    @property
    def execution_receipt(self):return self.snapshot.receipt()
    @property
    def execution_fingerprint(self):return self.snapshot.identity
    def close(self,*args):
        if self.scope is not None:
            scope,self.scope=self.scope,None
            self.client=None;self.guard=None
            scope.__exit__(*(args or (None,None,None)))
        self.snapshot.check()
    def mark_review_failed(self):
        self.budget.poison(RuntimeError("canonical review marked failed"))
        if self.guard is not None:self.guard.mark_failed()

    def _open(self):
        self.budget.check();self.snapshot.check()
        if self.scope is None:
            scope=self.manager.endpoint(self.resource,qwen_snapshot=self.snapshot)
            self.guard=scope.__enter__();self.scope=scope
            self.client=NInferMessagesTextClient(base_url=self.resource.endpoint,model=self.resource.model,
                api_key=self.resource.credential(),timeout_s=600.,reasoning_effort="xhigh",
                owned_local_model=True,owner_guard=self.guard,context_limit=self.snapshot.context_limit)
        self.guard()

    def complete(self,**kwargs):
        native_send=httpx.Client.send
        def send(http,req,*args,**kw):
            require(str(req.url)=="http://127.0.0.1:8001/v1/messages" and req.method=="POST",
                    "unexpected control transport route")
            raw=req.content;body=json.loads(raw,object_pairs_hook=probe.unique)
            self.budget.charge(body["max_tokens"])
            out=self.output/f"request-{self.budget.posts:04d}";out.mkdir(mode=0o700)
            probe.write(out/"request.json",raw)
            began=time.monotonic()
            probe.write(out/"attempt.json",{"request_sha256":probe.digest(raw),
                "cap":body["max_tokens"],"started_epoch":time.time()})
            remaining=max(.1,self.budget.deadline-time.monotonic())
            req.extensions["timeout"]={k:min(remaining,v if v is not None else remaining)
                for k,v in req.extensions.get("timeout",{"connect":600.,"read":600.,"write":600.,"pool":600.}).items()}
            try:
                response=native_send(http,req,*args,**kw)
                data=response.read()
            except BaseException as exc:
                probe.write(out/"transport-failure.json",{"outcome":"UNKNOWN_NO_REPLAY",
                    "error":type(exc).__name__})
                raise
            probe.write(out/"response.json",data)
            probe.write(out/"http.json",{"status":response.status_code,"wall_s":time.monotonic()-began,
                        "response_sha256":probe.digest(data)})
            if response.status_code!=200:
                raise ResourceLifecycleError("research_control_transport_failure",str(response.status_code))
            return response
        try:
            self._open()
            self.budget.check()
            before=self.budget.posts
            with patch.object(httpx.Client,"send",send):
                result=self.client.complete(**kwargs)
            self.guard()
            require(self.budget.posts>before,"no physical control POST captured")
            self.budget.check()
            return result
        except BaseException as exc:
            self.budget.poison(exc);self.mark_review_failed()
            if isinstance(exc,(KeyboardInterrupt,SystemExit,ResourceLifecycleError)):raise
            raise ResourceLifecycleError("research_control_attempt_unverified",type(exc).__name__) from exc


@contextmanager
def client_for(arm,install,manager,resource,snapshot,output,budget):
    client=(AuditedNInfer(manager,resource,snapshot,output,budget) if arm.startswith("N")
            else b.BasaltClient(install,output,budget))
    try:yield client
    except BaseException as exc:
        budget.poison(exc);client.mark_review_failed()
        client.close(type(exc),exc,exc.__traceback__)
        raise
    finally:client.close()


def fixed_run(client,cfg,fixed,rows,out):
    results={}
    by_id={connected_units.uid(row):row for row in rows}
    for stage in ("proposal","comparison"):
        doc=fixed[stage]
        c=review._proposal_controls(cfg) if stage=="proposal" else review._comparison_controls(cfg)
        # First delivery diagnostics. Canonical recovery is measured only in
        # integrated review. Both arms get the same one attempt here.
        reply=client.complete(messages=doc["messages"],max_tokens=c.max_tokens,temperature=0.,
             response_format={"type":"json_schema","schema":doc["schema"]},
             **c.wire(include_retry=False),stop_on_whitespace_loop=True)
        record={**doc,"response":reply,"validation":"INCOMPLETE"}
        try:
            choice=reply["choices"][0]
            require(choice["finish_reason"]=="stop","incomplete first delivery")
            parsed=json.loads(choice["message"]["content"],object_pairs_hook=probe.unique)
            probe.check_schema(parsed,doc["schema"])
            payload=json.loads(doc["messages"][-1]["content"])
            if stage=="comparison":
                aliases,_,_=review_execution.comparison_ownership(payload,doc["schema"])
                record["decisions"]=review_execution.keyed_decisions(reply,aliases)
            else:
                # The historical proposer was source-first; restore primary
                # only for local validation, never in the wire request.
                targets=[{**t,"machine_translation":by_id[t["utterance_id"]]["machine_translated_text"]}
                         for t in payload["target_utterances"]]
                item=doc["schema"]["properties"]["reviews"]["items"]["properties"]
                evidence_schema=item.get("evidence_request",{})
                choices=evidence_schema.get("anyOf",[])
                allow_evidence=bool(choices)
                allow_visual=any(x["properties"]["kind"].get("enum")==["visual"] for x in choices)
                record["proposals"]=review._native_proposals(reply,targets,
                    require_advisory="evidence_request" in item,allow_evidence=allow_evidence,
                    allow_visual=allow_visual,reference_ids=frozenset(by_id))
            record["validation"]="STRUCTURE_VALID"
        except (ValueError,TypeError,KeyError,IndexError) as exc:
            record["validation"]="FIRST_DELIVERY_REJECTED";record["reason"]=str(exc)[:500]
        probe.write(out/(stage+".json"),record)
        results[stage]=record["validation"]
    return results


def verify_selection(original,result,selection,translation,report):
    require(len(original)==len(result),"source row count changed")
    chosen=set(selection); emitted=[]
    for old,new in zip(original,result):
        uid=connected_units.uid(old)
        require(connected_units.observation(old)==connected_units.observation(new) and
                all(old.get(k)==new.get(k) for k in ("timestamp_provenance","source_unit_ids",
                     "machine_translated_text","mt_receipt","mt_receipt_sha256","translation_unit_candidate")),
                "source or MT lineage changed")
        if uid not in chosen:require(old==new,"nonselected row changed")
        else:
            require(isinstance(new.get("translated_text"),str) and new["translated_text"].strip(),
                    "missing selected English")
            emitted.append({"id":uid,"before":old,"after":new})
    require(len(emitted)==len(chosen),"selection membership mismatch")
    validate_translated_rows(result,translation)
    validate_deferred_review(result,report,translation)
    connected_units.validate_selected_units(result,require_complete=True)
    return emitted


def run_cell(args,install,record,arm,output,campaign_deadline,resources,prepared,runtime):
    contract,media,observations,fixed=deepcopy(prepared)
    res,visual,acoustic,snapshot=resources
    install.check(source=True);snapshot.check()
    require(probe.file_digest(args.model_resources)==runtime["registry_sha256"] and
            probe.file_digest(args.lifecycle_config)==runtime["lifecycle_sha256"],"host config drift")
    for name in ("contract","presentation","checkpoint"):
        artifact(record[name])
    # ReviewEvidenceProvider reauthenticates actual media before acquisition.
    manager=ModelLifecycle(config_path=args.lifecycle_config,lock_path=args.lock)
    budget=b.Budget(LIMITS["cell_posts"],LIMITS["cell_reserved_output_tokens"],
                    LIMITS["cell_seconds"],campaign_deadline=campaign_deadline)
    chosen=set(record["selected_ids"]);rows=contract["utterances"]
    output.mkdir(mode=0o700); started=time.monotonic()
    fixed_out=output/"fixed";fixed_out.mkdir(mode=0o700)
    live_out=output/"integrated";live_out.mkdir(mode=0o700)
    status={"recording":record["id"],"arm":arm,"status":"INCOMPLETE"}
    identity=snapshot.identity if arm.startswith("N") else install.identity
    endpoint=res.endpoint if arm.startswith("N") else f"http://127.0.0.1:{install.port}/v1"
    cfg=policy(arm,identity,endpoint)
    probe.write(output/"binding.json",{"record":record,"arm":arm,"engine_identity":identity,
          "actual_protocol":"ninfer_anthropic_messages" if arm.startswith("N") else "basalt_anthropic_messages",
          "semantic_controls":cfg.semantic_processing.as_dict()})
    try:
        t=time.monotonic()
        with client_for(arm,install,manager,res,snapshot,fixed_out/"wire",budget) as client:
            status["fixed"]=fixed_run(client,cfg,fixed,rows,fixed_out)
        status["fixed_wall_s"]=time.monotonic()-t
        budget.check();stage_offset=len(manager.selected_stages)
        t=time.monotonic()
        with client_for(arm,install,manager,res,snapshot,live_out/"wire",budget) as client:
            # Same production visual/acoustic provider; the resource object is
            # only the existing equal-role selector for same-client vision.
            # Candidate execution identity is supplied by BasaltClient.
            provider=ReviewEvidenceProvider(media_path=media,contract=contract,lifecycle=manager,
                review_resource=res,visual_resource=visual,acoustic_resource=acoustic,
                review_client=client,max_frames=6,visual_thinking_budget=1024,
                presentation_observations=static_context(observations))
            result,summary=review.review_translated_utterances(rows,
                source_language=record["language"],config=cfg,glossary=GlossaryConfig(),
                text_client=client,checkpoint_path=live_out/"translation-review.checkpoint.json",
                resume=False,target_utterance_ids=chosen,evidence_provider=provider)
        status["integrated_wall_s"]=time.monotonic()-t
        summary["owned_selected_stages"]=manager.selected_stages[stage_offset:]
        probe.write(live_out/"review-summary.json",summary)
        probe.write(live_out/"all-results.json",result)
        selected=verify_selection(rows,result,chosen,contract["translation"],summary)
        probe.write(live_out/"selected-results.json",selected)
        checkpoint=live_out/"translation-review.checkpoint.json"
        if checkpoint.is_file():
            probe.write(live_out/"request-audit.json",request_audit(checkpoint,chosen))
        status["review_status"]=summary["status"];status["reviewed"]=summary["reviewed"]
        require(summary["status"]!="completed_with_errors" and budget.failed is None,
                "required integrated review failed")
        status["status"]="COMPLETE" if summary["status"]=="completed" and summary["reviewed"]==len(chosen) else "DEFERRED"
        budget.check()
    except BaseException as exc:
        budget.poison(exc);status["status"]="FAILED";status["error"]=str(exc)[:500]
        raise
    finally:
        status.update(budget=budget.receipt(),wall_s=time.monotonic()-started,
                      selected_stages=manager.selected_stages)
        probe.write(output/"cell.json",status)
    return status


def admit(args):
    source=source_identity(args.expected_commit);install=install_for(args)
    root=new_root(args.output)
    budget=b.Budget(3,17408,600)
    client=b.BasaltClient(install,root/"wire",budget)
    schema={"type":"object","properties":{"label":{"type":"string","enum":["ok"]}},
            "required":["label"],"additionalProperties":False}
    fmt={"type":"json_schema","schema":schema}
    # Long synthetic shared prefix (not an actual recording or answer key).
    prefix="\n".join(f"Context entry {i:05d}: a fictional speaker describes an ordinary book, table and window."
                     for i in range(1800))
    results=[]
    try:
        for suffix in ("First independent check.","Second independent check."):
            answer=client.complete(messages=[{"role":"system","content":prefix},
                    {"role":"user","content":suffix+" Return the required JSON."}],
                    max_tokens=8192,temperature=0.,response_format=fmt,
                    reasoning_effort="xhigh",thinking_budget=2048)
            attempt=answer["_client_request_diagnostics"]["completion_attempts"][-1]
            require(answer["choices"][0]["finish_reason"]=="stop","prefix admission incomplete")
            probe.check_schema(json.loads(answer["choices"][0]["message"]["content"],object_pairs_hook=probe.unique),schema)
            results.append(attempt)
        answer=client.admission_probe(messages=[{"role":"system","content":
                "Reason in detail about this combinatorial question before answering the schema."},
            {"role":"user","content":"Enumerate and explain a systematic proof of the number of distinct "
                "arrangements of the multiset AAABBBCCCDDD avoiding all adjacent equal letters. "
                "Analyze competing counting methods in detail, then return the required label."}],
            max_tokens=512,response_format=fmt,thinking_budget=2048)
        attempt=answer["_client_request_diagnostics"]["completion_attempts"][-1]
        require(answer["choices"][0]["finish_reason"]=="stop","binding budget admission incomplete")
        probe.check_schema(json.loads(answer["choices"][0]["message"]["content"],object_pairs_hook=probe.unique),schema)
        results.append(attempt)
    except BaseException as exc:
        budget.poison(exc);raise
    finally:
        client.close()
        probe.write(root/"admission.json",{"schema":"nemovox-basalt-targeted-admission/v1",
            "source":source,"basalt_identity":install.identity,"attempts":results,
            "budget":budget.receipt(),"cache_hit_observed":len(results)>=2 and
                results[1]["native_history"]["reused"]>0,
            "binding_budget_observed":len(results)==3 and
                results[2]["controls"]["effective_cap_basis"]=="native_clamp_log" and
                results[2]["controls"]["budget_reached_tokens"]==
                    results[2]["controls"]["effective_thinking_cap"]})
    print(json.dumps({"admission":str(root/"admission.json"),
                      "sha256":probe.file_digest(root/"admission.json")}))


def validate_release(plan,admission,release,plan_sha,admission_sha):
    require(set(release)=={"schema","plan_sha256","admission_sha256","source_commit","decision",
                "criteria","central_record"} and release["schema"]=="nemovox-basalt-screening-release/v1"
            and release["decision"]=="AUTHORIZED_FROZEN_SCREENING"
            and release["plan_sha256"]==plan_sha and release["admission_sha256"]==admission_sha
            and release["source_commit"]==plan["source"]["commit"]
            and isinstance(release["central_record"],str) and release["central_record"].strip(),
            "separate Central release required")
    require(release["criteria"]=={"quality_cost_ceiling_ratio":1.25,
                                  "efficiency_max_ratio":0.8,
                                  "hard_integrity_required":True},"prospective criteria changed")
    require(admission.get("schema")=="nemovox-basalt-targeted-admission/v1" and admission["source"]==plan["source"] and admission["basalt_identity"]==plan["runtime"]["basalt_identity"]
            and admission["cache_hit_observed"] is True and admission["binding_budget_observed"] is True
            and admission["budget"]["failed"] is None and admission["budget"]["posts"]==3,
            "targeted admission not accepted")


def run(args):
    identity=source_identity(args.expected_commit)
    verify(args.plan,args.plan_sha256);plan=read(args.plan)
    verify(args.admission,args.admission_sha256);admission=read(args.admission)
    verify(args.release,args.release_sha256);release=read(args.release)
    require(plan["schema"]==PLAN_SCHEMA and plan["source"]==identity and plan["control"]==BASE
            and plan["limits"]==LIMITS and plan["arms"]=={arm:controls(arm).as_dict() for arm in ARMS},
            "sealed plan/control drift")
    validate_release(plan,admission,release,args.plan_sha256,args.admission_sha256)
    records=plan["inventory"]["records"];validate_records(records)
    require(plan["matrix"]==matrix(records),"sealed matrix changed")
    admission_start=time.monotonic()
    install=install_for(args);resources=resources_for(args)
    require(runtime_binding(args,install,resources)==plan["runtime"],"frozen serving identity drift")
    by_id={r["id"]:r for r in records}
    # Validate all originals once before scored inference; reuse admitted
    # bytes/snapshots, not asymmetric full model hashing in timed cells.
    prepared={record["id"]:admit_record(record) for record in records}
    admission_wall_s=time.monotonic()-admission_start
    root=new_root(args.output)
    probe.write(root/"release-binding.json",{"plan_sha256":args.plan_sha256,
        "admission_sha256":args.admission_sha256,"release_sha256":args.release_sha256,
        "source":identity,"matrix":plan["matrix"],"preflight_authentication_wall_s":admission_wall_s})
    results=[];start=time.monotonic();deadline=start+LIMITS["campaign_seconds"]
    try:
        for cell in plan["matrix"]:
            require(time.monotonic()<deadline,"campaign deadline")
            result=run_cell(args,install,by_id[cell["recording"]],cell["arm"],
                root/(cell["recording"]+"-"+cell["arm"]),deadline,resources,
                prepared[cell["recording"]],plan["runtime"])
            results.append(result)
    finally:
        probe.write(root/"campaign.json",{"completed_cells":results,"planned_cells":plan["matrix"],
                    "wall_s":time.monotonic()-start,"complete":len(results)==len(plan["matrix"])})
    # Generation completion is not independent semantic acceptance.
    print(json.dumps({"status":"COLLECTED_FOR_BLIND_ASSESSMENT","cells":len(results)}))


def main(argv=None):
    os.umask(0o077)
    def cancel(signum,frame):raise KeyboardInterrupt("research execution cancelled")
    signal.signal(signal.SIGTERM,cancel)
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="command",required=True)
    cat=sub.add_parser("catalog")
    for k in ("contract","checkpoint","expected-commit"):cat.add_argument("--"+k,required=True)
    for name in ("freeze","admit","run"):
        cmd=sub.add_parser(name)
        for key in ("expected-commit","basalt-root","basalt-python","pack","lock","output"):
            cmd.add_argument("--"+key,required=True)
        cmd.add_argument("--port",type=int,default=18081)
        if name!="admit":
            for key in ("model-resources","lifecycle-config"):cmd.add_argument("--"+key,required=True)
        if name=="freeze":cmd.add_argument("--inventory",required=True)
        if name=="run":
            for key in ("plan","plan-sha256","admission","admission-sha256","release","release-sha256"):
                cmd.add_argument("--"+key,required=True)
    args=p.parse_args(argv)
    {"catalog":catalog,"freeze":freeze,"admit":admit,"run":run}[args.command](args)


if __name__=="__main__":
    main()

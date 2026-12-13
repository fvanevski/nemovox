"""#91 A2R: bounded new natural pools and one prospective symmetric study.

The first A2 archive is immutable. No prior diagnostic cell is redispatched.
Canonical source/MT/proposal producers are reused, stopping before comparison
dispatch. All four scored arms receive the exact frozen alternatives.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tarfile
import time

from nvidia_transcribe import connected_units, practical_context, selection_contrast as contrast
from nvidia_transcribe.media import probe_media, extract_wav_segment
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.moss_recording import process_moss_media, validate_moss_contract
from nvidia_transcribe.ninfer_messages_client import VerifiedNativeError
from nvidia_transcribe.ninfer_native_contract import NInferAttemptJournal
from nvidia_transcribe.recording_context import RecordingContext, digest
from nvidia_transcribe.refinement import preserve_source_utterances
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.review_execution import comparison_ownership, keyed_schema
from nvidia_transcribe.review_uncertainty import bind_review_uncertainty
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig, StageInference, unique_object
from nvidia_transcribe.translation import TranslationConfig, translate_utterances
from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances
from scripts import qualify_uncertainty_selection as q
from scripts.native_cost_receipt import cost_receipt
from scripts.qualify_practical_review import (window, observe_runtime, require_campaign_runtime,
                                             lifecycle_projection)
from scripts.reference_qc import read, require, sha_file, write_new, is_sha
from scripts.semantic_evidence import mt_inventory

SCHEMA = "nemovox-91-a2-refinement/v1"
PRIOR_ARCHIVE = "cf517c24f568fe2efd2bbf0f6035e4f2296f9c475833fc3d9da8642d44964ad1"
PRIOR_MANIFEST = "394491d8d9e50e50100d7ac102740050a6c71d7eb9aebe4b6ff1efc80fc5ab02"
PRIOR_PLAN = "deb48de00f21002eb47600c30a9ac94fb4a6648ac9398100bbadb04526eafd54"
PRIOR_INVENTORY = "c4c8c59389600eb9cbb57a9245878239b7389610811f153bd3c029866b4800f4"
PRIOR_EXECUTION = "26cefd5b11a772112568e0fe4ab12982602e1f51"
PRIOR_EXPOSURE = "5ac64639e2a8fd12e069950b8fba26df734a431e16b8ec85f286427bb3f655e7"
FAMILIES = ("zh", "zh", "ja")
ROLES = ("asr", "primary_translation", "fallback_translation", "translation_review")
PREP = {"excerpt_seconds":120, "max_occurrences":90, "min_occurrences":6,
        "max_parents":3, "max_moss":3, "max_mt_primary":3, "max_mt_fallback":3,
        "max_proposal_calls":3, "proposal_work_per_call":80000, "proposal_wall_per_call":180,
        "elapsed_per_pool":1200, "elapsed_total":3600}
PROPOSAL = StageInference("xhigh",2048,8192)
LIMITS = {**q.LIMITS,"initial_per_arm":8,"expansion_per_practical_arm":8,
          "physical_total":48,"verified_failure_continuations":1}
# Same quality/cost gates as A2; the new cohort and new budgets are prospective.
SCREEN = deepcopy(q.SCREEN)


def prior_archive(path):
    require(Path(path).stat().st_size==273664 and sha_file(path)==PRIOR_ARCHIVE,
            "Original A2 attachment mismatch")
    with tarfile.open(path,"r:gz") as tar:
        members=tar.getmembers()
        require(len(members)==27 and all(m.isfile() for m in members)
                and len({m.name for m in members})==27,"Prior archive inventory")
        blob=tar.extractfile("manifest.json").read()
        require(hashlib.sha256(blob).hexdigest()==PRIOR_MANIFEST,"Prior manifest mismatch")
        manifest=json.loads(blob,object_pairs_hook=unique_object)
        require({x["path"] for x in manifest["members"]}|{"manifest.json"}=={m.name for m in members}
                and len(manifest["members"])==26,"Prior manifest coverage")
        for x in manifest["members"]:
            data=tar.extractfile(x["path"]).read()
            require(len(data)==x["bytes"] and hashlib.sha256(data).hexdigest()==x["sha256"],
                    "Prior payload mismatch")
        raw=tar.extractfile("plan.json").read()
        require(hashlib.sha256(raw).hexdigest()==PRIOR_PLAN,"Prior plan mismatch")
        plan=json.loads(raw,object_pairs_hook=unique_object)
        result=json.load(tar.extractfile("results.json"))
        require(plan["source"]["commit"]==PRIOR_EXECUTION and plan["exposure_sha256"]==PRIOR_EXPOSURE
                and result["status"]=="incomplete" and result["physical_calls_reserved"]==6,
                "Unexpected prior execution disposition")
    return plan


def choose_parents(inventory, previous):
    """Freeze exactly one hash-ordered original per slot, never rank output."""
    require(inventory.get("schema")==SCHEMA and inventory.get("exposure_inventory_complete") is True
            and isinstance(inventory.get("scope"),str) and inventory["scope"].strip(),
            "New exposure search not established")
    exposed=inventory["exposed"]
    require(digest(previous["exposed"])==PRIOR_EXPOSURE,"Original exposure inventory drift")
    require(all(x in exposed for x in previous["exposed"]),"Original exclusion missing")
    require(all(is_sha(x.get(k)) for x in exposed for k in
                ("parent_media_sha256","family_sha256","evidence_sha256")),"Invalid exposure entry")
    excluded_parent={x["parent_media_sha256"] for x in exposed}
    excluded_family={x["family_sha256"] for x in exposed}
    candidates=inventory["inputs"]
    require(isinstance(candidates,list) and len(candidates)<=24,"Bounded metadata inventory")
    accepted=[]; rejected=[]
    seen_parents=set()
    for item in candidates:
        parent=item.get("parent_media_sha256")
        require(parent not in seen_parents,"Duplicate or conflicting parent inventory")
        seen_parents.add(parent)
        valid=(item.get("language") in FAMILIES and item.get("lineage")=="original_recording"
               and all(is_sha(item.get(k)) for k in
                       ("parent_media_sha256","family_sha256","lineage_evidence_sha256"))
               and item.get("reference_exposed") is False and item.get("candidate_exposed") is False
               and item.get("reference_conditioned") is False
               and type(item.get("audio_stream")) is int and item["audio_stream"]>=0
               and item.get("parent_media_sha256") not in excluded_parent
               and item.get("family_sha256") not in excluded_family)
        if valid:
            accepted.append(item)
        else:
            rejected.append({"language":item.get("language"),
                             "parent_media_sha256":item.get("parent_media_sha256"),
                             "reason":"not_independent_or_metadata_invalid"})
    selected=[]
    for lang in FAMILIES:
        available=sorted((i for i in accepted if i["language"]==lang
                          and i["parent_media_sha256"] not in excluded_parent
                          and i["family_sha256"] not in excluded_family),
                         key=lambda i:(i["parent_media_sha256"],i["family_sha256"]))
        if available:
            item=available[0]; selected.append(item)
            excluded_parent.add(item["parent_media_sha256"]); excluded_family.add(item["family_sha256"])
    return selected,rejected


def parent_admission(item):
    media=Path(item["media"]).resolve(strict=True)
    identity=q.file_identity(media)
    require(identity["sha256"]==item["parent_media_sha256"],"Parent bytes mismatch")
    proof_path=Path(item["lineage_evidence"])
    require(proof_path.stat().st_size<=16384,"Lineage evidence exceeds bounded record")
    proof=q.stable_read(proof_path,item["lineage_evidence_sha256"])
    require(set(proof)=={"parent_media_sha256","family_sha256","language","family_basis","exposure_basis"}
            and proof.get("parent_media_sha256")==identity["sha256"]
            and proof.get("family_sha256")==item["family_sha256"]
            and proof.get("language")==item["language"]
            and isinstance(proof.get("family_basis"),str) and 0<len(proof["family_basis"])<=2000
            and isinstance(proof.get("exposure_basis"),str) and 0<len(proof["exposure_basis"])<=2000,
            "Missing family/exposure proof")
    probe=probe_media(media,audio_stream_index=item["audio_stream"])
    require(math.isfinite(probe.duration_s) and probe.duration_s>=60,"Original must be at least 60 seconds")
    length=min(PREP["excerpt_seconds"],probe.duration_s)
    start=round((probe.duration_s-length)/2,6)
    return {"item":item,"parent_identity":identity,"duration_s":probe.duration_s,
            "source_offset_s":start,"requested_duration_s":length,
            "lineage":{"family_basis":proof["family_basis"],"exposure_basis":proof["exposure_basis"],
                       "sha256":item["lineage_evidence_sha256"]}}


def resource_state(registry_path, expected):
    require(sha_file(registry_path)==expected,"Registry drift")
    registry=load_model_resources(registry_path)
    resources={role:registry.resolve(role,require_local_paths=True) for role in ROLES}
    require([resources[k].adapter for k in ROLES]==
            ["moss_events","hy_mt3_worker","plamo_worker","ninfer_qwen4"],
            "Unexpected selected resource adapter")
    identity={role:{"binding":res.fingerprint(),
                    "manifest_sha256":sha_file(res.manifest_path) if res.manifest_path else None}
              for role,res in resources.items()}
    return resources,identity


class PoolBoundary(BaseException):
    """Intentional capture before any native comparison is dispatched."""


class ProposalOnlyClient:
    """Only one physical proposal, then capture the canonical ordinary wire.

    BaseException sentinel bypasses review's ordinary failure handler. Catch
    inside the owned lifecycle so this intentional boundary releases normally.
    Never manufacture a reply or modify the canonical proposal/owner machinery.
    """
    def __init__(self,client,directory,runtime):
        self.client=client; self.directory=directory; self.runtime=runtime
        self.proposals=0; self.wire=None; self.receipt=None
    def __getattr__(self,name):
        return getattr(self.client,name)
    def complete(self,**kwargs):
        payload=json.loads(kwargs["messages"][-1]["content"])
        schema=kwargs["response_format"]["schema"]
        if "ordered_passage" in payload:
            require(self.proposals==1 and self.receipt is not None and self.wire is None,
                    "Comparison capture before admitted proposal or duplicate capture")
            aliases,_,_=comparison_ownership(payload,schema)
            require(schema==keyed_schema(list(aliases.values()))[1],"Expected ordinary comparison")
            require(kwargs["max_tokens"]==q.CONTROLS.max_tokens
                    and kwargs.get("reasoning_effort")==q.CONTROLS.effort
                    and kwargs.get("thinking_budget")==q.CONTROLS.thinking_budget,
                    "Unexpected comparison controls")
            self.wire={"messages":deepcopy(kwargs["messages"]),"schema":deepcopy(schema),
                       "request_sha256":digest(kwargs)}
            write_new(self.directory/"comparison-wire.json",self.wire)
            raise PoolBoundary()
        require(self.proposals==0 and kwargs.get("retry_max_tokens") is None
                and "reviews" in schema["properties"]
                and kwargs["max_tokens"]==PROPOSAL.max_tokens
                and kwargs.get("thinking_budget")==PROPOSAL.thinking_budget
                and kwargs.get("reasoning_effort")==PROPOSAL.effort,
                "Proposal-only boundary refuses recovery, extra call or noncanonical schema")
        self.client.check_execution_identity()
        require_campaign_runtime(self.client,self.runtime)
        self.proposals+=1
        write_new(self.directory/"proposal-intent.json",{"request":kwargs,"request_sha256":digest(kwargs)})
        try:
            reply=self.client.complete(**kwargs)
        except VerifiedNativeError as exc:
            fields=("outcome","error_code","http_status","session_id","client_request_id",
                    "native_request_id","engine_request_id","request_sha256","response_sha256",
                    "native_start_sha256","native_log_sha256","runtime_identity","wall_s","usage")
            write_new(self.directory/"proposal-failure.json",{
                "verified_native_error":{k:exc.receipt.get(k) for k in fields},"work_tokens":None})
            raise
        except BaseException as exc:
            write_new(self.directory/"proposal-failure.json",{"type":type(exc).__name__,
                     "outcome":"unverified_or_not_dispatched","work_tokens":None})
            raise
        attempts=[cost_receipt(x) for x in reply["_client_request_diagnostics"]["completion_attempts"]]
        require(len(attempts)==1,"Unexpected proposal retry")
        self.receipt=attempts[0]
        projected={"choices":[{"finish_reason":x.get("finish_reason"),
                    "message":{"content":(x.get("message") or {}).get("content")}} for x in reply["choices"]]}
        write_new(self.directory/"proposal-terminal.json",{"attempt":self.receipt,
                  "response":projected,"response_commitment":digest(reply["choices"])})
        require(all(type(self.receipt[k]) in (int,float) and math.isfinite(self.receipt[k])
                    and self.receipt[k]>=0 for k in ("wall_s","uncached_prompt_tokens","output_tokens")),
                "Invalid proposal cost")
        require(self.receipt["wall_s"]<=PREP["proposal_wall_per_call"]
                and self.receipt["uncached_prompt_tokens"]+self.receipt["output_tokens"]
                    <=PREP["proposal_work_per_call"],"Proposal budget exceeded")
        return reply


def bind_capture(wire,checkpoint,rows,indices,*,intent=None,terminal=None):
    """Verify canonical saved proposal identity, exact allocations and context."""
    payload=json.loads(wire["messages"][-1]["content"])
    aliases,targets,members=comparison_ownership(payload,wire["schema"])
    require([r["utterance_id"] for r in targets]==[connected_units.uid(rows[i]) for i in indices],
            "Captured target geometry mismatch")
    records=checkpoint["records"]
    require(len(records)==1,"Expected one proposal-only batch")
    batch,wrapped=next(iter(records.items())); record=wrapped["record"]
    require(digest(record)==wrapped["sha256"] and record["base_sha256"]==batch,
            "Preparation progress digest mismatch")
    ref=record["proposal_request_sha256"]; req=record["requests"][ref]
    require(set(record["requests"])=={ref} and digest(req)==ref and req["stage"]=="proposal",
            "Unexpected comparative/recovery progress")
    if intent is not None or terminal is not None:
        require(intent is not None and terminal is not None
                and intent["request_sha256"]==digest(intent["request"])
                and req["messages"]==intent["request"]["messages"]
                and req["schema"]==intent["request"]["response_format"]["schema"]
                and digest(req["response"])==terminal["response_commitment"],
                "Proposal request/response receipt mismatch")
        projected={"choices":[{"finish_reason":x.get("finish_reason"),
                   "message":{"content":(x.get("message") or {}).get("content")}}
                   for x in req["response"]]}
        require(projected==terminal["response"],"Proposal final JSON mismatch")
    entries=record["entries"]
    require(set(entries)=={r["utterance_id"] for r in targets},"Proposal ownership mismatch")
    for row in targets:
        item=entries[row["utterance_id"]]
        require(row["proposed_translation"]==item["corrected_text"]
                and item["changed"]==(row["proposed_translation"].strip()!=row["machine_translation"].strip()),
                "Frozen proposal mismatch")
    owned={uid for ids in members.values() for uid in ids}
    require(all(not item["changed"] or uid in owned for uid,item in entries.items()),
            "Changed proposal lacks whole owner")
    recording=RecordingContext(rows,"bilingual",160000)
    start,end=indices[0],indices[-1]+1
    p=practical_context.plan(recording,start,end,5,4)
    practical_context._check_rows(targets,p["targets"])
    practical_context._check_rows(payload["context_before"],p["before"])
    practical_context._check_rows(payload["context_after"],p["after"])
    require(payload["recording_context"]==recording.for_targets(start,end),"Recording projection mismatch")
    contrast.wire(wire["messages"],wire["schema"],"contrast_practical",p)
    return {"messages":wire["messages"],"schema":wire["schema"],"projection":p,
            "owners":list(members),"proposal_request_sha256":ref,
            "proposal_progress_sha256":wrapped["sha256"],"captured_comparison_sha256":wire["request_sha256"],
            "start":start,"end":end,"total_occurrences":len(rows)}


def prepare_pool(admitted, directory, resources, runtime, registry_path, registry_sha,
                 bindings, campaign_started):
    item=admitted["item"]; started=time.monotonic()
    def boundary():
        require(time.monotonic()-started<PREP["elapsed_per_pool"]
                and time.monotonic()-campaign_started<PREP["elapsed_total"],"Preparation elapsed ceiling")
        require(resource_state(registry_path,registry_sha)[1]==bindings,"Preparation binding drift")
    boundary()
    write_new(directory/"pool-intent.json",{
        "parent_sha256":item["parent_media_sha256"],"family_sha256":item["family_sha256"],
        "language":item["language"],"source_offset_s":admitted["source_offset_s"],
        "requested_duration_s":admitted["requested_duration_s"],"audio_stream":item["audio_stream"],
        "lineage_evidence_sha256":item["lineage_evidence_sha256"],"bindings":bindings})
    proof=Path(item["lineage_evidence"]).read_bytes()
    require(len(proof)<=16384 and hashlib.sha256(proof).hexdigest()==item["lineage_evidence_sha256"],
            "Lineage evidence drift")
    with (directory/"lineage.json").open("xb") as out:
        out.write(proof)
    clip=directory/"excerpt.wav"
    actual=extract_wav_segment(item["media"],start_s=admitted["source_offset_s"],
        duration_s=admitted["requested_duration_s"],out_wav=clip,audio_stream_index=item["audio_stream"])
    require(0<actual<=PREP["excerpt_seconds"]+0.01,"Excerpt duration invalid")
    clip_sha=sha_file(clip)
    life=ModelLifecycle()
    boundary()
    write_new(directory/"asr-intent.json",{"excerpt_sha256":clip_sha,"duration_s":actual})
    result=process_moss_media(clip,output_dir=directory/"asr",resource=resources["asr"],
                lifecycle=life,source_language=item["language"],audio_stream_index=0,resume=False)
    contract=result["contract"]
    validate_moss_contract(contract,media_path=clip,source_language=item["language"])
    require(result["resume"]=="computed" and contract["source"]["content_sha256"]==clip_sha,
            "MOSS fresh excerpt identity mismatch")
    raw=read(result["native_generation_path"]); manifest=read(result["manifest_path"])
    asr={"recording_sha256":sha_file(result["contract_path"]),
         "manifest_sha256":sha_file(result["manifest_path"]),
         "generation_file_sha256":sha_file(result["native_generation_path"]),
         "resource_identity_sha256":digest(manifest["key"]["resource"]),
         "generated_tokens":raw["generated_tokens"],"max_new_tokens":raw["max_new_tokens"],
         "device":raw["device"],"dtype":raw["dtype"],"wall_s":result["total_wall_time_s"],
         "native_events":len(contract["utterances"])}
    write_new(directory/"asr-evidence.json",asr)
    require(PREP["min_occurrences"]<=len(contract["utterances"])<=PREP["max_occurrences"],
            "Excerpt occurrence bound")
    # This is a fixed geometry rule; no selection by primary/proposal quality.
    window(contract["utterances"])
    boundary()
    rows,refinement=preserve_source_utterances(contract["utterances"])
    rows=bind_review_uncertainty(rows,contract.get("source_quality"))
    write_new(directory/"mt-intent.json",{"asr_sha256":asr["recording_sha256"],"owners":len(rows)})
    mt_path=directory/"translation.checkpoint.json"
    rows,translation=translate_utterances(rows,source_language=item["language"],
        config=TranslationConfig(backend="specialist",target_language="en",style="natural",
             connected_hypotheses=True,resource_fingerprint=bindings["primary_translation"]["binding"]),
        lifecycle=life,specialist_resources=resources,checkpoint_path=mt_path,resume=False)
    rows=bind_review_uncertainty(rows,contract.get("source_quality"))
    rows,off=review_translated_utterances(rows,source_language=item["language"],
                                         config=TranslationReviewConfig(profile="off"))
    require(off["status"]=="disabled" and not life.selected_stages,
            "Unexpected live review during MT preparation")
    require(all(a["id"]==b["id"] and all(a.get(k)==b.get(k) for k in
                ("source_text","source_start","source_end","speaker_id"))
                for a,b in zip(contract["utterances"],rows,strict=True)),"Source changed during MT")
    full={**contract,"utterances":rows,"refinement":refinement,"translation":translation,
          "translation_review":off,"target_language":"en"}
    cp=directory/"translated.contract.json"; write_new(cp,full)
    mt=mt_inventory(full,read(mt_path))
    batches=translation["batches"]
    require(mt["state"]=="validated_with_checkpoint" and translation["cache_hits"]==0
            and [b["adapter"] for b in batches] in (["hy_mt3_worker"],["hy_mt3_worker","plamo_worker"])
            and all(b["gpu_restored"] is True for b in batches),"MT batch/release not admitted")
    mt_evidence={"contract_sha256":sha_file(cp),"checkpoint_sha256":sha_file(mt_path),
                 "inventory_sha256":digest(mt),"attempt_counts":mt["attempt_counts"],
                 "batch_commitments":[digest(b) for b in batches],
                 "adapters":[b["adapter"] for b in batches],"gpu_restored":True}
    write_new(directory/"mt-evidence.json",mt_evidence)
    indices=window(rows); targets={connected_units.uid(rows[i]) for i in indices}
    boundary()
    lifecycle=ModelLifecycle(); capture=None; result_review=None
    review_cp=directory/"proposal.checkpoint.json"
    try:
        with managed_text_client(lifecycle,resources["translation_review"],timeout_s=180,
                                 reasoning_effort="xhigh") as client:
            require_campaign_runtime(client,runtime)
            capture=ProposalOnlyClient(client,directory,runtime)
            cfg=TranslationReviewConfig(profile="balanced",style="natural",batch_size=12,
                max_tokens=8192,max_evidence_requests_per_batch=0,
                semantic_processing=SemanticProcessingConfig(proposal=PROPOSAL,comparison=q.CONTROLS))
            try:
                _,result_review=review_translated_utterances(deepcopy(rows),source_language=item["language"],
                    config=cfg,text_client=capture,checkpoint_path=review_cp,resume=False,
                    target_utterance_ids=targets,recording_media_sha256=clip_sha)
            except PoolBoundary:
                require(capture.wire is not None,"Missing captured comparator")
    finally:
        write_new(directory/"proposal-lifecycle.json",lifecycle_projection(lifecycle.selected_stages))
    require(capture is not None and capture.proposals==1 and capture.receipt is not None
            and len(lifecycle.selected_stages)==1
            and lifecycle.selected_stages[0].get("gpu_restored") is True
            and lifecycle.selected_stages[0].get("stage_completed") is True,
            "Proposal lifecycle or terminal not admitted")
    NInferAttemptJournal(review_cp).check_clear()
    boundary()
    require(q.file_identity(item["media"])==admitted["parent_identity"]
            and sha_file(clip)==clip_sha,"Original or excerpt changed")
    summary={"parent_sha256":item["parent_media_sha256"],"family_sha256":item["family_sha256"],
             "lineage":admitted["lineage"],"language":item["language"],
             "source_offset_s":admitted["source_offset_s"],"duration_s":actual,
             "excerpt_sha256":clip_sha,"parent_duration_s":admitted["duration_s"],
             "source_time_basis":"excerpt_relative_add_source_offset_for_parent",
             "asr":asr,"mt":mt_evidence,"proposal_checkpoint_sha256":sha_file(review_cp),
             "target_indices":indices,"target_ids":sorted(targets),
             "elapsed_s":time.monotonic()-started,"native_intent_clear":True,
             "parent_identity":admitted["parent_identity"]}
    if capture.wire is None:
        require(result_review is not None and result_review["status"]=="completed"
                and not result_review["errors"] and result_review["comparative_calls"]==0,
                "No comparator captured without proved no-op")
        summary["status"]="no_changed_candidates"
        write_new(directory/"pool-summary.json",summary)
        return None,summary
    group=bind_capture(capture.wire,read(review_cp),rows,indices,
                       intent=read(directory/"proposal-intent.json"),
                       terminal=read(directory/"proposal-terminal.json"))
    summary["status"]="frozen"
    summary["group_sha256"]=digest(group)
    write_new(directory/"pool-summary.json",summary)
    return {**group,"cohort":"held_out","language":item["language"],
            "parent_media_sha256":item["parent_media_sha256"],"family_sha256":item["family_sha256"],
            "excerpt_sha256":clip_sha,"source_offset_s":admitted["source_offset_s"],
            "lineage_evidence_sha256":item["lineage_evidence_sha256"]},summary


POOL_FILES=("excerpt.wav","lineage.json","asr/recording.contract.json","asr/manifest.json",
            "asr/native-dialogue.raw.json","translated.contract.json","translation.checkpoint.json",
            "proposal.checkpoint.json","proposal-intent.json","proposal-terminal.json",
            "proposal-lifecycle.json","comparison-wire.json","pool-summary.json","asr-evidence.json",
            "mt-evidence.json")


def pool_file_map(directory,summary):
    require(summary["status"] in ("frozen","no_changed_candidates"),"Pool terminal state")
    names=[name for name in POOL_FILES
           if name!="comparison-wire.json" or summary["status"]=="frozen"]
    return {name:q.file_identity(directory/name) for name in names}


def prepared_file_map(directory,preparation):
    return {f"pool-{i:02d}":pool_file_map(directory/f"pool-{i:02d}",summary)
            for i,summary in enumerate(preparation["pools"],1)}


def prepare(a):
    require(a.confirm_live,"Explicit bounded pool preparation required")
    root=Path(a.root).resolve()
    src=q.source(root,a.commit)
    require(Path(__file__).resolve().is_relative_to(root/"scripts"),"Wrong refinement runner import")
    prior=prior_archive(a.prior_archive)
    previous=q.stable_read(a.prior_inventory,PRIOR_INVENTORY)
    inventory=q.stable_read(a.inventory,a.inventory_sha256)
    selected,rejected=choose_parents(inventory,previous)
    admitted=[parent_admission(x) for x in selected]
    resources,bindings=resource_state(a.registry,a.registry_sha256)
    directory=q.private_dir(a.output)
    runtime=observe_runtime(resources["translation_review"],directory/"runtime-observation.json")
    write_new(directory/"preparation-plan.json",{
        "schema":SCHEMA,"source":src,"prior_archive_sha256":PRIOR_ARCHIVE,
        "prior_inventory_sha256":PRIOR_INVENTORY,"inventory_sha256":a.inventory_sha256,
        "exposure_sha256":digest(inventory["exposed"]),"registry_sha256":a.registry_sha256,
        "bindings":bindings,"runtime":runtime,"limits":PREP,
        "exposed":inventory["exposed"],"selected":[
            {k:v for k,v in x.items() if k!="item"} | {k:x["item"][k] for k in
            ("language","parent_media_sha256","family_sha256","audio_stream","lineage_evidence_sha256")}
            for x in admitted],"rejections":rejected})
    groups=[]; pool_summaries=[]; started=time.monotonic()
    try:
        for i,item in enumerate(admitted,1):
            pool=q.private_dir(directory/f"pool-{i:02d}")
            group,summary=prepare_pool(item,pool,resources,runtime,a.registry,a.registry_sha256,bindings,started)
            pool_summaries.append(summary)
            if group is not None:
                groups.append({**group,"id":f"natural-{i:02d}"})
    except BaseException as exc:
        write_new(directory/"preparation-failure.json",{"type":type(exc).__name__,
                 "completed_pool_count":len(pool_summaries),"elapsed_s":time.monotonic()-started})
        raise
    require(resource_state(a.registry,a.registry_sha256)[1]==bindings
            and sha_file(a.prior_archive)==PRIOR_ARCHIVE
            and all(q.file_identity(x["item"]["media"])==x["parent_identity"] for x in admitted),
            "Preparation preservation failure")
    # Exactly the previously undispatched authored requests; do not rerun
    # either exposed diagnostic group, including the failed practical cell.
    authored=[deepcopy(g) for g in prior["groups"] if g["cohort"]=="authored"]
    require(len(authored)==4 and sum(len(g["owners"]) for g in authored)==16,
            "Prior authored control inventory")
    novel=q.authored_groups(root,prior["groups"][0]["messages"][0]["content"],
                              fixture_path=root/".handoff/issue-91/a2r-fixtures.json")
    require(len(novel)==1 and len(novel[0]["owners"])==6,"Symmetric fixture inventory")
    # Protected and capacity controls before natural groups; alternate order
    # within each group, no outcome-driven change after freeze.
    groups=authored+novel+groups
    require(len(groups)<=8 and len({g["id"] for g in groups})==len(groups),"Group limit")
    for i,g in enumerate(groups):
        g["arm_order"]=list(contrast.ARMS[i%4:]+contrast.ARMS[:i%4])
        g["route"]=contrast.prospective_route(g["messages"],g["schema"],g["projection"])
        require(g["route"]["arm"] in contrast.ARMS,"Unexpected no-op in scored group")
    blind,mapping=q.blind_packet(groups)
    write_new(directory/"blind-input.json",blind)
    preparation={"pools":pool_summaries,"selected_count":len(selected),
                 "elapsed_s":time.monotonic()-started,
                 "natural_full":tuple(g["language"] for g in groups if g["cohort"]=="held_out")==FAMILIES,
                 "no_comparisons_dispatched":True}
    preparation["pool_files"]=prepared_file_map(directory,preparation)
    write_new(directory/"preparation-summary.json",preparation)
    write_new(directory/"plan.json",{"schema":q.SCHEMA,"refinement_schema":SCHEMA,"policy":contrast.POLICY,
        "source":src,"runtime":runtime,"bindings":bindings,"registry_sha256":a.registry_sha256,
        "inventory_sha256":a.inventory_sha256,"prior_archive_sha256":PRIOR_ARCHIVE,
        "prior_plan_sha256":PRIOR_PLAN,"preparation_plan_sha256":sha_file(directory/"preparation-plan.json"),
        "preparation_summary_sha256":sha_file(directory/"preparation-summary.json"),
        "natural_full":tuple(g["language"] for g in groups if g["cohort"]=="held_out")==FAMILIES,
        "groups":groups,"blind_input_sha256":sha_file(directory/"blind-input.json"),"blind_mapping":mapping,
        "fixture_sha256":sha_file(root/".handoff/issue-91/a2r-fixtures.json"),
        "controls":q.CONTROLS.wire()|{"max_tokens":q.CONTROLS.max_tokens,"temperature":0},
        "limits":LIMITS,"screen":SCREEN})


def scored_plan(a):
    root=Path(a.root).resolve()
    q.source(root,a.commit)
    plan=q.stable_read(a.plan,a.plan_sha256); pdir=Path(a.plan).parent
    require(plan["refinement_schema"]==SCHEMA and plan["source"]["commit"]==a.commit
            and plan["policy"]==contrast.POLICY and plan["prior_archive_sha256"]==PRIOR_ARCHIVE
            and plan["prior_plan_sha256"]==PRIOR_PLAN and plan["limits"]==LIMITS
            and plan["screen"]==SCREEN
            and plan["controls"]==q.CONTROLS.wire()|{"max_tokens":q.CONTROLS.max_tokens,"temperature":0},
            "Scored plan identity drift")
    for name,key in (("preparation-plan.json","preparation_plan_sha256"),
                     ("preparation-summary.json","preparation_summary_sha256"),
                     ("blind-input.json","blind_input_sha256")):
        require(sha_file(pdir/name)==plan[key],"Frozen preparation artifact drift")
    require(sha_file(root/".handoff/issue-91/a2r-fixtures.json")==plan["fixture_sha256"],
            "Symmetry fixture drift")
    require(sha_file(a.prior_archive)==PRIOR_ARCHIVE
            and sha_file(a.prior_inventory)==PRIOR_INVENTORY,"Prior A2 artifact drift")
    inventory=q.stable_read(a.inventory,plan["inventory_sha256"])
    pp=read(pdir/"preparation-plan.json")
    preparation=read(pdir/"preparation-summary.json")
    require(prepared_file_map(pdir,preparation)==preparation["pool_files"],
            "Prepared source/MT/proposal artifacts changed")
    parents=[]
    for item in pp["selected"]:
        matches=[x for x in inventory["inputs"] if x["parent_media_sha256"]==item["parent_media_sha256"]
                 and x["family_sha256"]==item["family_sha256"]]
        require(len(matches)==1,"Selected parent inventory mismatch")
        parents.append((matches[0]["media"],item["parent_identity"]))
    require(all(q.file_identity(path)==identity for path,identity in parents),"Parent drift")
    return plan,parents,preparation


def dispatch_cells(plan):
    groups=plan["groups"]
    require(len(groups)<=8 and len({g["id"] for g in groups})==len(groups)
            and all(g["cohort"] in ("authored","held_out")
                    and len(g["arm_order"])==len(contrast.ARMS)
                    and set(g["arm_order"])==set(contrast.ARMS) for g in groups),
            "Invalid or exposed scored cell schedule")
    return [(g,arm) for g in groups for arm in g["arm_order"]]


def assert_budget(campaign,arm,expanded):
    counts=campaign.cost[arm]
    require(campaign.calls<LIMITS["physical_total"]
            and counts["expansion" if expanded else "initial"]<
                LIMITS["expansion_per_practical_arm" if expanded else "initial_per_arm"],
            "Refinement physical reservation limit")


def execute_cell(campaign,g,arm):
    assert_budget(campaign,arm,False)
    initial=campaign.call(g,arm)
    final=q.select_view(initial,arm)
    invalid=list(initial["invalid_owners"])
    invalid_admissions=list(initial["canonical_invalid_admissions"]) if arm=="practical" else []
    expanded=False
    if arm in ("practical","contrast_practical") and g["projection"]["expanded"] is not None:
        eligible=contrast.expansion_owners(initial)
        if eligible:
            assert_budget(campaign,arm,True)
            expansion=campaign.call(g,arm,eligible)
            view=q.select_view(expansion,arm)
            for owner in eligible:
                if owner not in expansion["invalid_owners"]:
                    final[owner]=view[owner]
            invalid+=expansion["invalid_owners"]
            if arm=="practical":
                invalid_admissions+=expansion["canonical_invalid_admissions"]
            expanded=True
    return {"final":final,"invalid_owners":invalid,"invalid_admissions":invalid_admissions,
            "expanded":expanded}


def run(a):
    require(a.confirm_live,"Explicit prospective scored execution required")
    plan,parents,preparation=scored_plan(a)
    grades=q.grades_for(plan,a.grades,a.grades_sha256)
    resources,bindings=resource_state(a.registry,plan["registry_sha256"])
    require(bindings==plan["bindings"],"Scored resource drift")
    directory=q.private_dir(a.output)
    cells=dispatch_cells(plan)
    completed={g["id"]:{} for g in plan["groups"]}
    failures=[]; sessions=[]; cursor=0; campaign=None; status="incomplete"
    journals=[]
    try:
        while cursor<len(cells):
            life=ModelLifecycle()
            session=q.private_dir(directory/f"session-{len(sessions)+1:02d}")
            checkpoint=session/"qualification.checkpoint.json"
            journals.append(checkpoint)
            error=None
            try:
                with managed_text_client(life,resources["translation_review"],timeout_s=LIMITS["timeout_s"],
                                         reasoning_effort="xhigh") as client:
                    client.bind_native_attempt_journal(checkpoint)
                    require_campaign_runtime(client,plan["runtime"])
                    if campaign is None:
                        campaign=q.Campaign(client,directory,plan)
                    else:
                        campaign.client=client
                    while cursor<len(cells):
                        g,arm=cells[cursor]
                        require(resource_state(a.registry,plan["registry_sha256"])[1]==bindings,
                                "Scored resource drift")
                        try:
                            completed[g["id"]][arm]=execute_cell(campaign,g,arm)
                        except VerifiedNativeError:
                            # Preserve this failed cell, never retry it or impute
                            # its initial/expanded verdict. Independent unattempted
                            # cells may proceed only in one freshly admitted session.
                            failures.append({"group":g["id"],"arm":arm,"call":campaign.calls,
                                             "outcome":"verified_error_no_replay"})
                            cursor+=1
                            raise
                        cursor+=1
            except VerifiedNativeError as exc:
                error=exc
            finally:
                record={"session":len(sessions)+1,"stages":lifecycle_projection(life.selected_stages),
                        "pending":any(p.exists() for p in (
                            NInferAttemptJournal(checkpoint).pending,
                            NInferAttemptJournal(checkpoint).retired_pending))}
                sessions.append(record)
                write_new(session/"lifecycle.json",record)
            NInferAttemptJournal(checkpoint).check_clear()
            require(len(life.selected_stages)==1 and life.selected_stages[0].get("gpu_restored") is True,
                    "Owned release not proved")
            if error is None:
                require(life.selected_stages[0].get("stage_completed") is True,"Scored session incomplete")
            elif len(failures)>LIMITS["verified_failure_continuations"]:
                break
        status=("executed" if cursor==len(cells) and not failures else
                "executed_with_failed_cells" if cursor==len(cells) else "incomplete")
    finally:
        preservation={"parents_unchanged":all(q.file_identity(path)==identity for path,identity in parents),
                      "registry_unchanged":sha_file(a.registry)==plan["registry_sha256"],
                      "plan_unchanged":sha_file(a.plan)==a.plan_sha256,
                      "prior_archive_unchanged":sha_file(a.prior_archive)==PRIOR_ARCHIVE,
                      "prior_inventory_unchanged":sha_file(a.prior_inventory)==PRIOR_INVENTORY,
                      "prepared_artifacts_unchanged":prepared_file_map(Path(a.plan).parent,preparation)
                          ==preparation["pool_files"],
                      "grades_unchanged":sha_file(a.grades)==a.grades_sha256}
        pending=[any(p.exists() for p in (NInferAttemptJournal(cp).pending,
                                        NInferAttemptJournal(cp).retired_pending)) for cp in journals]
        result={"status":status,"groups":completed,"failed_cells":failures,"cells_dispatched_or_failed":cursor,
                "total_cells":len(cells),"cost":campaign.cost if campaign else {},
                "physical_calls_reserved":campaign.calls if campaign else 0,
                "native_terminal_ids":len(campaign.ids) if campaign else 0,
                "elapsed_s":time.monotonic()-campaign.started if campaign else 0,
                "plan_sha256":a.plan_sha256,"grades_sha256":a.grades_sha256,
                "runtime_identity":plan["runtime"]["identity"],"pending_native_intent":pending,
                "sessions":sessions}
        write_new(directory/"results.json",result)
        write_new(directory/"preservation.json",preservation)
        write_new(directory/"score.json",q.score(plan,grades,completed))
        require(all(preservation.values()),"Refinement original preservation failed")
        require(not any(pending),"Unresolved native intent; no replay")


def seal(a):
    """Allowlisted bounded private evidence; no media, checkpoints or raw traces."""
    prep=Path(a.prepared); live=Path(a.run) if a.run else None
    allow={}
    for name in ("preparation-plan.json","preparation-summary.json","preparation-failure.json",
                 "runtime-observation.json","plan.json","blind-input.json"):
        if (prep/name).is_file():
            allow[name]=prep/name
    for i in range(1,PREP["max_parents"]+1):
        pool=prep/f"pool-{i:02d}"
        for name in ("pool-intent.json","lineage.json","asr-intent.json","asr-evidence.json","mt-intent.json",
                     "mt-evidence.json","proposal-intent.json","proposal-terminal.json",
                     "proposal-failure.json","comparison-wire.json","proposal-lifecycle.json","pool-summary.json"):
            path=pool/name
            if path.is_file():
                allow[f"pool-{i:02d}/{name}"]=path
    if a.grades:
        allow["grades.json"]=Path(a.grades)
    result=None
    if live:
        for name in ("results.json","preservation.json","score.json"):
            require((live/name).is_file(),"Missing scored terminal evidence")
            allow["live/"+name]=live/name
        result=read(live/"results.json")
        require(sha_file(prep/"plan.json")==result["plan_sha256"]
                and a.grades and sha_file(a.grades)==result["grades_sha256"],"Scored evidence binding")
        for i in range(1,result["physical_calls_reserved"]+1):
            prefix=f"call-{i:03d}"
            for suffix in (".intent.json",".terminal.json",".decision.json",".failure.json"):
                path=live/(prefix+suffix)
                if path.is_file():
                    allow["live/"+prefix+suffix]=path
            require("live/"+prefix+".intent.json" in allow and
                    ("live/"+prefix+".terminal.json" in allow or "live/"+prefix+".failure.json" in allow),
                    "Missing reserved scored attempt")
        for i in range(1,len(result["sessions"])+1):
            name=f"session-{i:02d}/lifecycle.json"
            allow["live/"+name]=live/name
    require("preparation-plan.json" in allow,"Missing preparation admission")
    pp=read(prep/"preparation-plan.json")
    manifest={"schema":SCHEMA,"source":pp["source"]["commit"],"runtime":pp["runtime"]["identity"],
              "prior_archive_sha256":PRIOR_ARCHIVE,"members":[]}
    for name,path in sorted(allow.items()):
        require(path.is_file() and not path.is_symlink(),"Unsafe archive member")
        manifest["members"].append({"path":name,"bytes":path.stat().st_size,"sha256":sha_file(path)})
    blob=json.dumps(manifest,ensure_ascii=False,sort_keys=True,indent=2).encode()
    archive=Path(a.archive)
    with tarfile.open(archive,"x:gz") as tar:
        for name,path in sorted(allow.items()):
            tar.add(path,arcname=name,recursive=False)
        info=tarfile.TarInfo("manifest.json"); info.size=len(blob); info.mode=0o600
        tar.addfile(info,io.BytesIO(blob))
    with tarfile.open(archive,"r:gz") as tar:
        members=tar.getmembers()
        require(len(members)==len(allow)+1 and all(m.isfile() for m in members)
                and {m.name for m in members}==set(allow)|{"manifest.json"},"Archive member inventory")
        for item in manifest["members"]:
            data=tar.extractfile(item["path"]).read()
            require(len(data)==item["bytes"] and hashlib.sha256(data).hexdigest()==item["sha256"],
                    "Archive payload digest mismatch")
        require(tar.extractfile("manifest.json").read()==blob,"Archive manifest mismatch")
    public={"schema":SCHEMA,"source":pp["source"]["commit"],"runtime":pp["runtime"]["identity"],
            "prior_archive_sha256":PRIOR_ARCHIVE,"prepared_count":sum(
                name.endswith("/pool-summary.json") for name in allow),
            "selected_count":len(pp["selected"]),"status":result["status"] if result else "preparation_only",
            "private_attachment":{"bytes":archive.stat().st_size,"sha256":sha_file(archive),
                                  "manifest_sha256":hashlib.sha256(blob).hexdigest(),
                                  "regular_members":len(allow)+1},
            "assessment":"PENDING_CENTRAL_ADJUDICATION_PRE_GUARD_ONLY"}
    if result:
        score=read(live/"score.json")
        public.update(cost=result["cost"],physical_calls_reserved=result["physical_calls_reserved"],
                      native_terminal_ids=result["native_terminal_ids"],elapsed_s=result["elapsed_s"],
                      failed_cells_count=len(result["failed_cells"]),pending_native_intent=result["pending_native_intent"],
                      natural_full=score["natural_full"],counts=score["counts"],
                      plan_sha256=result["plan_sha256"],grades_sha256=result["grades_sha256"],
                      preservation=read(live/"preservation.json"))
    write_new(a.public_summary,public)


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    prep=sub.add_parser("prepare")
    for k in ("root","commit","prior-archive","prior-inventory","inventory","inventory-sha256",
              "registry","registry-sha256","output"):
        prep.add_argument("--"+k,required=True)
    prep.add_argument("--confirm-live",action="store_true")
    runp=sub.add_parser("run")
    for k in ("root","commit","prior-archive","prior-inventory","inventory","registry",
              "plan","plan-sha256","grades","grades-sha256","output"):
        runp.add_argument("--"+k,required=True)
    runp.add_argument("--confirm-live",action="store_true")
    sealp=sub.add_parser("seal")
    for k in ("prepared","archive","public-summary"):
        sealp.add_argument("--"+k,required=True)
    sealp.add_argument("--run"); sealp.add_argument("--grades")
    args=p.parse_args()
    {"prepare":prepare,"run":run,"seal":seal}[args.mode](args)


if __name__=="__main__":
    main()

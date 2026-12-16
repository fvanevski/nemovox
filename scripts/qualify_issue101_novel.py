"""Finite #101 independent natural integrated qualification.

Preparation is CPU-only. The live stage requires the exact frozen private
plan, independently frozen assessment-key commitment and explicit budget
authorization. The only experimental intervention is the private binary
selection control, not a production switch. No fresh ASR/MT/acoustic work.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

from nvidia_transcribe import adaptive_semantics as adaptive, connected_units
from nvidia_transcribe import translation_review as tr
from nvidia_transcribe.allocation_physics import physical_context_for
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.ninfer_messages_client import wire_body, wire_bytes, QUALITY_RETRY_TOKENS
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.presentation import admit_observations
from nvidia_transcribe.caption_context import merge_frame_observations
from nvidia_transcribe.review_execution import comparison_ownership
from nvidia_transcribe.source_interpretation import SCHEMA as SOURCE_INTERPRETATION_SCHEMA
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.review_evidence import ReviewEvidenceProvider
from nvidia_transcribe.review_projection import replay_comparisons
from nvidia_transcribe.refinement import load_glossary
from nvidia_transcribe.subtitles import SubtitleConfig
from scripts.evaluate_semantic_review import admit_baseline_contract
from scripts.native_cost_receipt import cost_receipt
from scripts.qualify_issue97 import render_snapshot, safe_root
from scripts.qualify_issue101_retained import checkout
from scripts.qualify_practical_review import (immutable, lifecycle_projection, observe_runtime,
    primary_rows, private_dir, require_campaign_runtime, stable_read)
from scripts.reference_qc import is_sha, read, require, sha_file, write_new
from scripts.semantic_evidence import admit_source, mt_inventory

SCHEMA = "nemovox-101-independent-integrated/v1"
SEED = "nemovox-101-natural-prospective-2026-12-16/v1"
FAMILIES = 3
MAX_POOL = 12
FROZEN_PREPARATION_HEAD = "d7b4fe264f067678584752931505d5c0a09162be"
FROZEN_PREPARATION_TREE = "ca506762281b8f4a639bbb395bf196e9260d3a01"
FROZEN_PLAN_SHA = "1271560fd7a38c20c786d86587a34f40a9d9875665ad73e3ae73d0f3388c4cc2"
FROZEN_KEY_SHA = "19096e6dcac894f62f37220568ce459b3edf004ab6fdfd5f2d26321e2283fc59"
LIMITS = {"attempts":36,"visual_attempts":9,"known_work_tokens":450000,
          "reserved_tokens":3000000,"native_wall_s":1200,"elapsed_s":1800,
          "timeout_s":180,"image_reservation":262144}
# Known previous #98 exposure commitments. Additional host historical
# exposure inventory (including prior families/crops) is mandatory.
EXPOSED_MEDIA = frozenset((
    "60ba1c538f212143f9111c436a3c10e1f7bad406ce589cfd3ad7f4d6cd4cc09d",
    "be7038164f4280e2fcd355f17d9ebad8195afdaffd891998c462e309d53bf766",
    "c0e9d20778c6e4dc61d51c2ccf50329b9723ef1ed784fef29aa499ebd1c2950c",
    "e5a9f68205a2c2147da8c82a29ae0e633ed673265bf2bac147aab3cc1d961273",
    "a36aac0d9ab54f284ed4fcfa0f46d79583db1e58108683f0c3eda0bcfb0fed1a",
))
EXPOSED_FAMILIES = frozenset((
    "315dbc2a4aaba82d004f1d7b57b884c8d32301b323f6da2ed8efd8b4d4b2953d",
    "0dea99475d6e06a4eee311d7a843377f432e4624105142514940a54f4ef1f5e0",
    "eb3e20ee67bf93e7a839dbf9d80cbff4d4282eba40b1e62c137d0d2de433a159",
    "01f0d5340dbe17f225b457b172b8c0edac79afe64e8c4dc6883df098eeaba8b7",
    "82c17aa8e5669b77e08f8cbc879d5d5ba7507b5282180ed94e175e3e82d9b4b0",
))


def family_id(label):
    require(isinstance(label,str) and bool(label.strip()),"Missing family identity")
    return hashlib.sha256(label.strip().casefold().encode()).hexdigest()


def source_view(rows):
    # No MT, proposals, previously selected English or answer keys.
    return [{"id":connected_units.uid(r),"source":r["source_text"],
             "speaker":r.get("speaker_id") or r.get("global_speaker_id"),
             "start":r.get("source_start"),"end":r.get("source_end"),
             "source_quality_status":r.get("source_quality_status"),
             "source_caption_evidence":r.get("source_caption_evidence"),
             "source_semantic_resolution":r.get("source_semantic_resolution"),
             "source_lineage":r.get("source_lineage")} for r in rows]


def rank(*values):
    return digest([SEED,*values])


def owner_pair(rows,media):
    """Outcome-independent selection over complete adjacent canonical owners."""
    groups=connected_units.groups(rows)
    candidates=[]
    for a,b in zip(groups,groups[1:]):
        if a[-1]+1!=b[0] or not 1<=len(a)<=3 or not 1<=len(b)<=3:
            continue
        ids=[connected_units.uid(rows[i]) for i in a+b]
        candidates.append({"targets":ids,"owners":[[connected_units.uid(rows[i]) for i in g]
            for g in (a,b)],"connected":max(len(a),len(b))>1})
    require(candidates,"No complete adjacent allocation pair")
    # One connected opportunity where naturally available, otherwise
    # deterministic hash-ranked ordinary pair. No target English inspected.
    return min(candidates,key=lambda c:(not c["connected"],rank(media,c["targets"])))


def admit_case(spec, excluded_media, excluded_families):
    require(spec.get("exposure_status")=="unseen_independently_screened"
            and isinstance(spec.get("exposure_basis"),str) and spec["exposure_basis"].strip(),
            "Unknown natural exposure")
    family=family_id(spec["source_family"])
    require(family not in excluded_families and all(is_sha(spec.get(k)) for k in
        ("media_sha256","parent_media_sha256","contract_sha256","mt_checkpoint_sha256",
         "metadata_sha256","observations_sha256","lineage_sha256")), "Exposed or unbound family")
    require(not {spec["media_sha256"],spec["parent_media_sha256"]}&excluded_media,
            "Previously exposed media or parent")
    lineage=stable_read(spec["lineage"],spec["lineage_sha256"])
    require(lineage["media_sha256"]==spec["media_sha256"] and
            lineage["parent_media_sha256"]==spec["parent_media_sha256"] and
            lineage["family_sha256"]==family and lineage["kind"] in ("original","excerpt"),
            "Original/excerpt lineage mismatch")
    media=Path(spec["media"]).resolve(strict=True)
    require(sha_file(media)==spec["media_sha256"],"Media changed")
    parent=Path(spec["parent_media"]).resolve(strict=True)
    require(sha_file(parent)==spec["parent_media_sha256"],"Parent bytes changed")
    if lineage["kind"]=="original":
        require(spec["media_sha256"]==spec["parent_media_sha256"],"Original lineage mismatch")
    else:
        require(spec["media_sha256"]!=spec["parent_media_sha256"] and
                type(lineage.get("requested_start_s")) in (int,float) and
                math.isfinite(lineage["requested_start_s"]) and lineage["requested_start_s"]>=0 and
                type(lineage.get("requested_duration_s")) in (int,float) and
                0<lineage["requested_duration_s"]<=180 and
                isinstance(lineage.get("basis"),str) and lineage["basis"].strip(),
                "Unbound excerpt geometry")
    c=stable_read(spec["contract"],spec["contract_sha256"])
    require(c["source"]["content_sha256"]==spec["media_sha256"] and
            c["source_language"] in ("fr","ja","zh") and
            (c.get("translation_review") or {}).get("status") in (None,"disabled"),
            "Require pre-review current specialist source/MT")
    duration=c["native_dialogue"]["decoded_duration_s"]
    require(type(duration) in (int,float) and 0<duration<=180 and
            2<=len(c["utterances"])<=80,"Bounded natural clip required")
    require(all(r.get("translation_review_status") in (None,"off","disabled") and
        not any(k.startswith(("translation_review_proposal","translation_review_comparison",
                              "translation_comparative_review","translation_reviewed_text")) for k in r)
        and r.get("translated_text")==r.get("machine_translated_text") for r in c["utterances"]),
        "Previously reviewed row cannot enter novel cohort")
    admit_baseline_contract(c,media)
    mt=stable_read(spec["mt_checkpoint"],spec["mt_checkpoint_sha256"])
    require(mt_inventory(c,mt)["state"]=="validated_with_checkpoint","MT admission failed")
    rows=primary_rows(c)
    require(all(connected_units.native(r) for r in rows),"Native source required")
    metadata=stable_read(spec["metadata"],spec["metadata_sha256"])
    obs=stable_read(spec["observations"],spec["observations_sha256"])
    require((metadata.get("presentation") or {}).get("observations_sha256")==spec["observations_sha256"],
            "Presentation evidence mismatch")
    admit_observations(obs,c["source"])
    render_config=metadata["render_config"]
    SubtitleConfig(**render_config)
    gl=load_glossary(spec.get("glossary"))
    if spec.get("glossary"):
        require(sha_file(spec["glossary"])==spec["glossary_sha256"],"Glossary bytes changed")
    require(gl.digest()==spec["glossary_digest"],"Glossary semantics changed")
    pair=owner_pair(rows,spec["media_sha256"])
    return {"spec":deepcopy(spec),"family_sha256":family,
            "language":c["source_language"],"source_sha256":digest(source_view(rows)),
            "source_rows":source_view(rows),"pair":pair,
            "duration_s":duration}


def select_pool(pool):
    # One representative per distinct family AND parent. Connected geometry
    # is the only targeted stratum; all selection ranks are frozen hashes.
    ordered=sorted(pool,key=lambda c:(not c["pair"]["connected"],
        rank(c["family_sha256"],c["spec"]["media_sha256"])))
    chosen=[]
    families=set()
    parents=set()
    for item in ordered:
        parent=item["spec"]["parent_media_sha256"]
        family=item["family_sha256"]
        if family in families or parent in parents:
            continue
        chosen.append(item)
        families.add(family)
        parents.add(parent)
        if len(chosen)==FAMILIES:
            break
    return chosen


def freeze(root,commit,inventory_path):
    tree=checkout(root,commit)
    admit_source(root,commit)
    inventory=read(inventory_path)
    require(inventory.get("schema")==SCHEMA and isinstance(inventory["items"],list)
            and len(inventory["items"])<=MAX_POOL,"Invalid bounded inventory")
    evidence=stable_read(inventory["exposure_inventory"],inventory["exposure_inventory_sha256"])
    require(evidence.get("coverage_attested") is True and
            isinstance(evidence.get("basis"),str) and evidence["basis"].strip(),
            "Missing historical exposure inventory")
    for field in ("media_sha256s","family_sha256s"):
        require(isinstance(evidence[field],list) and evidence[field]
                and all(is_sha(v) for v in evidence[field]),"Malformed exposure commitments")
    excluded_media=EXPOSED_MEDIA|set(evidence["media_sha256s"])
    excluded_families=EXPOSED_FAMILIES|set(evidence["family_sha256s"])
    admitted=[]
    rejected=[]
    for index,spec in enumerate(inventory["items"]):
        try:
            admitted.append(admit_case(spec,excluded_media,excluded_families))
        except (ValueError,KeyError,TypeError,OSError,AssertionError) as exc:
            # The private admission report preserves the exact rejection,
            # not a fabricated negative model-quality result.
            rejected.append({"index":index,"error_type":type(exc).__name__,"reason":str(exc)})
    chosen=select_pool(admitted)
    plan={"schema":SCHEMA,"commit":commit,"tree":tree,"limits":LIMITS,
          "inventory_sha256":sha_file(inventory_path),"exposure_inventory_sha256":inventory["exposure_inventory_sha256"],
          "admitted":len(admitted),"rejected":rejected,"cases":chosen,
          "status":"prepared" if len(chosen)==FAMILIES else "blocked_insufficient_novel_pool"}
    return plan


def admit_frozen_execution(plan, current):
    """Permit the execution-only successor, not a replacement frozen cohort."""
    require(plan.get("commit")==FROZEN_PREPARATION_HEAD and
            plan.get("tree")==FROZEN_PREPARATION_TREE and plan.get("status")=="prepared",
            "Unexpected preparation identity")
    require(current=={**plan,"commit":current["commit"],"tree":current["tree"]},
            "Frozen cohort or protocol changed")


def stage(wire):
    value=wire["messages"][-1]["content"]
    if isinstance(value,list):
        return "visual"
    payload=json.loads(value)
    if "ordered_passage" in payload:
        return "comparison"
    if payload.get("schema")==SOURCE_INTERPRETATION_SCHEMA and isinstance(payload.get("owned_keys"),dict):
        return "source_advisory"
    if "target_utterances" in payload:
        return "supplement" if "supplementary_observations" in payload else "proposal"
    raise ValueError("Unexpected native stage in frozen protocol")


class Ledger:
    def __init__(self):
        self.started=time.monotonic()
        self.attempts=self.visual=self.reservations=self.work=0
        self.wall=0.
        self.pending=0
        self.identities=set()
        self.stopped=False

    def reserve(self,visual,n):
        require(not self.stopped and self.pending==0 and
                self.attempts<LIMITS["attempts"] and self.visual+int(visual)<=LIMITS["visual_attempts"] and
                self.reservations+n<=LIMITS["reserved_tokens"] and self.work+n<=LIMITS["known_work_tokens"] and
                self.wall+LIMITS["timeout_s"]<=LIMITS["native_wall_s"] and
                time.monotonic()-self.started+LIMITS["timeout_s"]<=LIMITS["elapsed_s"],
                "Prospective native ceiling")
        self.attempts+=1
        self.visual+=int(visual)
        self.reservations+=n
        self.pending=n

    def settle(self,receipt,expected):
        identity=(receipt["session_id"],receipt["native_request_id"])
        work=receipt["uncached_prompt_tokens"]+receipt["output_tokens"]
        wall=receipt["wall_s"]
        require(self.pending>0 and receipt["request_sha256"]==expected and identity not in self.identities and
                type(work) is int and work>=0 and type(wall) in (int,float) and
                math.isfinite(wall) and wall>=0,"Native terminal mismatch")
        self.identities.add(identity)
        self.work+=work
        self.wall+=wall
        self.pending=0

    def report(self):
        return {"attempts":self.attempts,"visual_attempts":self.visual,"reserved_tokens":self.reservations,
            "known_work_tokens":self.work,"native_wall_s":self.wall,
            "elapsed_s":time.monotonic()-self.started,"settled":len(self.identities),
            "unknown_attempts":self.attempts-len(self.identities),"unsettled_reservation_charge":self.pending,
            "stopped":self.stopped}


class Bounded:
    """Exact response reuse in the binary control; no unplanned generation."""
    def __init__(self,client,directory,ledger,runtime,shared=None):
        self.client,self.directory,self.ledger,self.runtime=client,directory,ledger,runtime
        self.shared=shared
        self.records=[]

    def __getattr__(self,name):
        return getattr(self.client,name)

    def complete(self,**wire):
        try:
            return self._complete(wire)
        except BaseException:
            self.ledger.stopped=True
            raise

    def _complete(self,wire):
        l=self.ledger
        require(not l.stopped and wire.get("retry_max_tokens") is None,"Stopped or implicit retry")
        kind=stage(wire)
        key=digest(wire)
        prefix=self.directory/f"call-{len(self.records)+1:03d}"
        if self.shared is not None:
            matches=[r for r in self.shared if r["wire_sha256"]==key]
            require(len(matches)<=1,"Ambiguous shared native wire")
            if matches:
                prior=matches[0]
                require(prior["wire"]==wire and prior["stage"]==kind,"Matched wire mismatch")
                record={**deepcopy(prior),"reused":True}
                write_new(prefix.with_suffix(".reused.json"),record)
                self.records.append(record)
                return deepcopy(record["response"])
            require(kind=="comparison","Control changed noncomparison work")
        require_campaign_runtime(self.client,self.runtime)
        body,images=wire_body(wire["messages"],wire["max_tokens"],wire["thinking_budget"],
                             wire["reasoning_effort"],wire["response_format"],wire["temperature"])
        raw=wire_bytes(body)
        require(bool(images)==(kind=="visual"),"Unexpected image wire")
        reservation=LIMITS["image_reservation"] if images else len(raw)+8192+wire["max_tokens"]
        native_sha=hashlib.sha256(raw).hexdigest()
        l.reserve(bool(images),reservation)
        write_new(prefix.with_suffix(".intent.json"),{"wire":wire,"wire_sha256":key,"stage":kind,
            "native_wire_sha256":native_sha,"reservation":reservation})
        try:
            response=self.client.complete(**wire)
            attempts=response["_client_request_diagnostics"]["completion_attempts"]
            require(len(attempts)==1,"Physical attempt count mismatch")
            receipt=cost_receipt(attempts[0])
            l.settle(receipt,native_sha)
            record={"wire":deepcopy(wire),"wire_sha256":key,"stage":kind,
                    "receipt":receipt,"response":response,"reused":False,
                    "body_bytes":len(raw),"schema_bytes":len(wire_bytes(wire["response_format"]["schema"]))}
            write_new(prefix.with_suffix(".terminal.json"),record)
            self.records.append(record)
            require(l.work<=LIMITS["known_work_tokens"] and l.wall<=LIMITS["native_wall_s"] and
                    time.monotonic()-l.started<=LIMITS["elapsed_s"],"Actual ceiling exceeded")
            return response
        except BaseException as exc:
            write_new(prefix.with_suffix(".failure.json"),{"error_type":type(exc).__name__,
                "verified_error_receipt":getattr(exc,"receipt",None),"pending_reservation":l.pending})
            raise


class Provider(ReviewEvidenceProvider):
    def __init__(self,*,ledger,shared=None,**kwargs):
        super().__init__(**kwargs)
        self.ledger=ledger
        self.shared=shared
        self.actual=[]
        self.no_new=False
        if shared is not None:
            for r in shared:
                if r["status"]=="observed":
                    require(r["provider"]==self.identity,"Observation provider mismatch")
                    self.restore(r)

    def collect(self,target_id,request):
        if self.no_new or request.get("kind")!="visual":
            self.ledger.stopped=True
            raise ValueError("No new acquisition authorized at this boundary")
        if self.shared is not None:
            matches=[r for r in self.shared if r["target_id"]==target_id and r["request"]==request]
            require(len(matches)==1 and matches[0]["provider"]==self.identity,
                    "Control observation nomination mismatch")
            # Re-admit successful receipts through canonical restore and
            # collect. Nonobserved settled outcomes are reused exactly, not
            # transformed into positive evidence or reacquired.
            if matches[0]["status"]!="observed":
                receipt=deepcopy(matches[0])
            else:
                receipt=super().collect(target_id,request)
                require(receipt==matches[0],"Control observation changed")
        else:
            receipt=super().collect(target_id,request)
        self.actual.append(deepcopy(receipt))
        return receipt

    def _visual(self,*args,**kwargs):
        if self.shared is not None or self.no_new:
            self.ledger.stopped=True
            raise ValueError("Unexpected visual reacquisition")
        return super()._visual(*args,**kwargs)


def binary_only(original):
    """Private control: still validate all admitted alternatives, expose none."""
    def select(*args,**kwargs):
        original(*args,**kwargs)
        return {}
    return select


def shared_visual_records(control, actual_observations):
    """Count original acquisition terminals once per counterfactual arm.

    Restoring an observation does not invoke Bounded.complete. Join the
    original physical receipts, including settled application rejections.
    Do not duplicate a physical receipt for multiple cached observations.
    """
    require(actual_observations==control["observations"],"Control observations changed")
    records=[r for r in control["records"] if r["stage"]=="visual"]
    by_identity={(r["receipt"]["session_id"],r["receipt"]["native_request_id"]):r for r in records}
    require(len(by_identity)==len(records),"Duplicate candidate visual terminal")
    matched=set()
    for observation in actual_observations:
        model_receipt=observation.get("model_receipt") or {}
        attempts=model_receipt.get("completion_attempts",[])
        for attempt in attempts:
            key=(attempt["session_id"],attempt["native_request_id"])
            require(key in by_identity and
                    cost_receipt(attempt)==by_identity[key]["receipt"],"Visual terminal/observation mismatch")
            matched.add(key)
    require(matched==set(by_identity),"Missing shared visual terminal accounting")
    return [{**deepcopy(r),"reused":True} for r in records]


def final_presentation(contract, observations, report):
    return admit_observations(merge_frame_observations(
        observations,report.get("supplementary_evidence",[]),contract["source"]),contract["source"])


def realize(case,directory,arm,registry,runtime,ledger,control=None):
    spec=case["spec"]
    c=stable_read(spec["contract"],spec["contract_sha256"])
    rows=primary_rows(c)
    targets=set(case["pair"]["targets"])
    obs=stable_read(spec["observations"],spec["observations_sha256"])
    render_config=stable_read(spec["metadata"],spec["metadata_sha256"])["render_config"]
    rc=SubtitleConfig(**render_config)
    gl=load_glossary(spec.get("glossary"))
    require(gl.digest()==spec["glossary_digest"],"Glossary changed")
    resource=registry.resolve("translation_review",require_local_paths=True)
    visual=registry.resolve("visual_inspection",require_local_paths=True) if "visual_inspection" in registry.roles else resource
    acoustic=registry.resolve("asr",require_local_paths=True)
    cfg=tr.TranslationReviewConfig(profile="balanced",max_tokens=QUALITY_RETRY_TOKENS,
                                  batch_size=12,max_evidence_requests_per_batch=3)
    budgets={}
    def physical():
        return physical_context_for(c,rows,rc,obs) if adaptive.pressure_allowed(cfg,rc,("ass","srt")) else None
    if adaptive.pressure_allowed(cfg,rc,("ass","srt")):
        budgets={uid:b for uid,b in adaptive.pressure_budgets(c,rows,rc,obs).items() if uid in targets}
    life=ModelLifecycle()
    cp=directory/"review.json"
    bounded=None
    policy=patch.object(tr,"comparison_alternative_sets",binary_only(tr.comparison_alternative_sets)) if control is not None else nullcontext()
    try:
        with policy, managed_text_client(life,resource,timeout_s=LIMITS["timeout_s"],
                reasoning_effort="xhigh",recover_verified_errors=False) as client:
            require_campaign_runtime(client,runtime)
            bounded=Bounded(client,directory,ledger,runtime,shared=control["records"] if control else None)
            provider=Provider(ledger=ledger,shared=control["observations"] if control else None,
                media_path=spec["media"],contract=c,lifecycle=life,review_resource=resource,
                visual_resource=visual,acoustic_resource=acoustic,review_client=bounded,
                presentation_observations=obs)
            kwargs=dict(source_language=c["source_language"],config=cfg,glossary=gl,
                checkpoint_path=cp,target_utterance_ids=targets,recording_media_sha256=spec["media_sha256"],
                adaptive_semantics=True,evidence_provider=provider,physical_display_budgets=budgets or None)
            selected,report=tr.review_translated_utterances(deepcopy(rows),text_client=bounded,
                resume=False,physical_context=physical(),**kwargs)
            write_new(directory/"selected.json",selected)
            write_new(directory/"report.json",report)
            write_new(directory/"observations.json",provider.actual)
            require(not ledger.stopped and report["status"]=="completed" and not report["errors"],
                    "Incomplete ordinary review")
            require(len(rows)==len(selected) and all(immutable(a)==immutable(b) for a,b in zip(rows,selected,strict=True)),
                    "Source/MT/timing changed")
            require(all(a==b for a,b in zip(rows,selected,strict=True) if connected_units.uid(a) not in targets),
                    "Unowned row changed")
            connected_units.validate_selected_units(selected,require_complete=True)
            checkpoint=read(cp)
            # One batch keeps candidate choice from changing downstream
            # generation context in the paired diagnostic.
            require(len(checkpoint["records"])==1,"Matched two-owner cohort split across batches")
            require([cost_receipt(v) for v in report["native_attempts"] if v.get("stage") not in
                ("visual","acoustic")]==[r["receipt"] for r in bounded.records if r["stage"]!="visual"],
                "Native review receipt disagreement")
            if control:
                require(provider.actual==control["observations"] and
                    [r["wire_sha256"] for r in bounded.records if r["stage"] not in ("comparison","visual")]==
                    [r["wire_sha256"] for r in control["records"] if r["stage"] not in ("comparison","visual")] and
                    all(r["reused"] for r in bounded.records if r["stage"]!="comparison"),
                    "Noncomparison isolation failed")
                visuals=shared_visual_records(control,provider.actual)
                for n,record in enumerate(visuals,1):
                    write_new(directory/f"shared-visual-{n:03d}.json",record)
                bounded.records.extend(visuals)
            else:
                # Verify acquisition-to-terminal accounting for both arms,
                # not merely equality of their observation lists.
                shared_visual_records({"records":bounded.records,"observations":provider.actual},provider.actual)
            result={**c,"utterances":selected,"translation_review":report}
            replay=replay_comparisons(result,checkpoint)
            write_new(directory/"replay.json",replay)
            identity=client.execution_fingerprint
            runtime_receipt=client.execution_receipt
            class NoCalls:
                execution_fingerprint=identity
                execution_receipt=runtime_receipt
                def complete(self,**kwargs):
                    raise AssertionError("Completed continuation attempted native work")
            provider.no_new=True
            provider.review_client=NoCalls()
            before=sha_file(cp)
            again,again_report=tr.review_translated_utterances(deepcopy(rows),text_client=NoCalls(),
                resume=True,physical_context=physical(),**kwargs)
            require(again==selected and again_report["api_calls"]==0 and sha_file(cp)==before,
                    "Zero-call continuation mismatch")
            merged=final_presentation(c,obs,report)
            write_new(directory/"presentation.final.json",merged)
            cohort={"contract":c,"render_config":render_config,"observations":merged}
            delivery=render_snapshot(directory/"render",cohort,selected,report)
            offline=render_snapshot(directory/"offline",cohort,selected,report)
            require(delivery==offline,"Inference-free rendering changed delivery")
            write_new(directory/"delivery.json",delivery)
            write_new(directory/"continuation.json",{"zero_calls":True,"checkpoint_sha256":before,
                "render_equal":True,"delivery_sha256":digest(delivery)})
            return {"records":bounded.records,"observations":provider.actual,"replay":replay,
                    "selected":selected,"report":report,"delivery":delivery,"checkpoint_bytes":cp.stat().st_size}
    finally:
        write_new(directory/"lifecycle.json",lifecycle_projection(life.selected_stages))
        if life.selected_stages:
            require(all(x.get("gpu_restored") is True and x.get("stage_completed") is True
                        for x in life.selected_stages),"Owned stage release unproved")


def cost_projection(records):
    """Counterfactual arm accounting; shared receipts are logical, not new spend."""
    logical={"calls":0,"known_work":0,"prompt_output":0,"output":0,"cached":0,"wall_s":0.}
    comparisons=[]
    for record in records:
        receipt=record["receipt"]
        work=receipt["uncached_prompt_tokens"]+receipt["output_tokens"]
        total=receipt["prompt_tokens"]+receipt["output_tokens"]
        logical["calls"]+=1
        logical["known_work"]+=work
        logical["prompt_output"]+=total
        logical["output"]+=receipt["output_tokens"]
        logical["cached"]+=receipt["cached_prompt_tokens"]
        logical["wall_s"]+=receipt["wall_s"]
        if record["stage"]=="comparison":
            payload=json.loads(record["wire"]["messages"][-1]["content"])
            aliases,_,members=comparison_ownership(payload,record["wire"]["response_format"]["schema"])
            active=[aliases[b["key"]] for b in payload["ordered_passage"]
                    if "key" in b and "alternative_set" in b]
            comparisons.append({"wire_sha256":record["wire_sha256"],
                "owners":members,"active":active,"reused":record["reused"],
                "known_work":work,"prompt_output":total,"output":receipt["output_tokens"],
                "cached":receipt["cached_prompt_tokens"],"wall_s":receipt["wall_s"],
                "body_bytes":record["body_bytes"],"schema_bytes":record["schema_bytes"]})
    return {"logical":logical,"comparisons":comparisons,
            "physical_calls":sum(not r["reused"] for r in records)}


def execute(args):
    require(args.confirm_live and args.assessment_key_sha256==FROZEN_KEY_SHA and
            sha_file(args.plan)==args.plan_sha256==FROZEN_PLAN_SHA,
            "Exact frozen plan and private Central key commitment required")
    plan=read(args.plan)
    current=freeze(Path.cwd(),args.commit,args.inventory)
    admit_frozen_execution(plan,current)
    out=safe_root(args.output)
    registry_hash=sha_file(args.registry)
    registry=load_model_resources(args.registry)
    runtime=observe_runtime(registry.resolve("translation_review",require_local_paths=True),out/"runtime.json")
    ledger=Ledger()
    pairs=[]
    status="blocked"
    try:
        for index,case in enumerate(plan["cases"],1):
            require(not ledger.stopped and sha_file(args.registry)==registry_hash,"Registry drift or prior stop")
            directory=private_dir(out/f"natural-{index:02d}")
            # Candidate first obtains actual ordinary source-first proposals
            # and evidence once; control reuses exact compatible terminals.
            candidate=realize(case,private_dir(directory/"candidate"),"candidate",registry,runtime,ledger)
            binary=realize(case,private_dir(directory/"binary"),"binary",registry,runtime,ledger,control=candidate)
            summary={"case":index,"family_sha256":case["family_sha256"],
                "target_ids":case["pair"]["targets"],"candidate_checkpoint_bytes":candidate["checkpoint_bytes"],
                "binary_checkpoint_bytes":binary["checkpoint_bytes"],
                "candidate_comparisons":sum(r["stage"]=="comparison" for r in candidate["records"]),
                "binary_comparisons":sum(r["stage"]=="comparison" for r in binary["records"]),
                "physical_calls":sum(not r["reused"] for r in candidate["records"]+binary["records"]),
                "candidate_delivery_sha256":digest(candidate["delivery"]),
                "binary_delivery_sha256":digest(binary["delivery"]),
                "candidate_active":sum("alternative_set" in d for d in candidate["replay"]["decisions"]),
                "candidate_cost":cost_projection(candidate["records"]),
                "binary_cost":cost_projection(binary["records"])}
            write_new(directory/"pair.json",summary)
            pairs.append(summary)
        require(sha_file(args.registry)==registry_hash and checkout(Path.cwd(),args.commit)==current["tree"],
                "Final execution identity drift")
        status="completed_integrated_diagnostic"
    finally:
        write_new(out/"campaign.json",{"schema":SCHEMA,"status":status,"source_commit":args.commit,
            "source_tree":current["tree"],"plan_sha256":args.plan_sha256,
            "preparation_commit":plan["commit"],"preparation_tree":plan["tree"],
            "assessment_key_sha256":args.assessment_key_sha256,"runtime_identity":runtime["identity"],
            "registry_sha256":registry_hash,"ledger":ledger.report(),"pairs":pairs,
            "qualification":"Central adjudication required; no automatic promotion"})


def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="command",required=True)
    for name in ("prepare","run"):
        q=sub.add_parser(name)
        q.add_argument("--commit",required=True)
        q.add_argument("--inventory",type=Path,required=True)
        q.add_argument("--output",type=Path,required=True)
        if name=="run":
            q.add_argument("--registry",type=Path,required=True)
            q.add_argument("--plan",type=Path,required=True)
            q.add_argument("--plan-sha256",required=True)
            q.add_argument("--assessment-key-sha256",required=True)
            q.add_argument("--confirm-live",action="store_true")
    args=p.parse_args()
    os.umask(0o077)
    if args.command=="prepare":
        out=safe_root(args.output)
        plan=freeze(Path.cwd(),args.commit,args.inventory)
        write_new(out/"plan.json",plan)
        # Independent assessment receives source-first text, no generated
        # alternatives or references and no host paths in this projection.
        write_new(out/"source-only.json",{"schema":SCHEMA,"plan_sha256":sha_file(out/"plan.json"),
            "status":plan["status"],"cases":[{k:c[k] for k in
                ("family_sha256","language","source_sha256","source_rows","pair","duration_s")}
                for c in plan["cases"]]})
    else:
        execute(args)


if __name__=="__main__":
    main()

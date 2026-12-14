"""#92 B2: paired source-aware realization using canonical review, research only."""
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

from nvidia_transcribe import connected_units
from nvidia_transcribe.media import probe_media, extract_wav_segment
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.moss_recording import process_moss_media, validate_moss_contract
from nvidia_transcribe.ninfer_messages_client import VerifiedNativeError
from nvidia_transcribe.ninfer_native_contract import NInferAttemptJournal
from nvidia_transcribe.recording_context import RecordingContext, digest
from nvidia_transcribe.source_interpretation import ADVISORY_NOTE
from nvidia_transcribe.refinement import preserve_source_utterances
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.review_projection import replay_comparisons
from nvidia_transcribe.review_uncertainty import bind_review_uncertainty, current_uncertainty
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig, StageInference, unique_object
from nvidia_transcribe.translation import TranslationConfig, translate_utterances
from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances
from scripts.native_cost_receipt import cost_receipt
from scripts.qualify_practical_review import (window, observe_runtime, require_campaign_runtime,
    lifecycle_projection, primary_rows, immutable, admitted as retained_admitted, stable_read)
from scripts.reference_qc import read, require, sha_file, write_new, is_sha
from scripts.semantic_evidence import admit_source, mt_inventory

SCHEMA="nemovox-92-b2-realization/v1"
PRIOR_A2R="f833e0990d7fcedb5050fe552f4a895e9cc1ab48cb610032678ea46cd2f89028"
PRIOR_A2R_MANIFEST="7ad92028b04a7add5d31e60f48a8041d893e01fee889f3ca29c4ba2b0a6a9314"
PRIOR_PREP_PLAN="d8e31404229c4b4267ab81895d1e2565851a43a596b8d65d62f58fda97b58930"
PRIOR_B1="4ed48535ff19df0a146fc69974a772ab3711d2b35d0db45fa33cf26627682e7b"
PRIOR_B1_MEDIA="b0ffac39c3f6a638808d8c2829e70e855ef1399caf5b36c11c917daa5bb7ccdb"
FIXTURE=".handoff/issue-92/b2-fixtures.json"
FAMILIES=("zh","zh","ja")
ROLES=("asr","primary_translation","fallback_translation","translation_review")
PREP={"excerpt_seconds":120,"max_occurrences":90,"min_occurrences":6,
      "max_parents":3,"max_moss":3,"max_mt_primary":3,"max_mt_fallback":3,
      "elapsed_per_pool":1200,"elapsed_total":3600}
LIMITS={"physical_per_cell":8,"physical_total":64,"work_per_cell":180000,
        "work_total":1800000,"native_wall_per_cell":360,"native_wall_total":1800,
        "elapsed_total":3600,"timeout_s":180,"verified_error_continuations":1}
SCREEN={"natural_families_required":3,"triggered_natural_families_min":2,
        "triggered_mandarin_families_min":1,"protected_deteriorations_max":0,
        "invalid_cells_max":0,"quality_gain_work_ratio_max":1.5,
        "quality_gain_native_wall_ratio_max":2.0,"equal_quality_work_ratio_max":0.8,
        "equal_quality_native_wall_ratio_max":1.1,
        "minimum_net_adequate_repairs":1,"require_authored_positive_and_bypass":True}
CONTROL_PROPOSAL=StageInference("xhigh",2048,8192)
CONTROL_COMPARISON=StageInference("xhigh",1024,8192)
INTERPRETATION=StageInference("xhigh",2048,8192)
GRADES=("adequate","defective","uncertain","ungradable")

def sha(data):
    return hashlib.sha256(data).hexdigest()

def file_identity(path):
    p=Path(path)
    before=p.stat()
    value={"sha256":sha_file(p),"bytes":before.st_size,"mtime_ns":before.st_mtime_ns,
           "device":before.st_dev,"inode":before.st_ino}
    after=p.stat()
    require((before.st_size,before.st_mtime_ns,before.st_dev,before.st_ino)==
            (after.st_size,after.st_mtime_ns,after.st_dev,after.st_ino),"File changed")
    return value

def private_dir(path):
    p=Path(path).absolute()
    require(not any((x/".git").exists() for x in (p.parent,*p.parent.parents)),
            "Private scratch outside checkout required")
    p.mkdir(mode=0o700)
    return p

def exact_source(root,commit):
    out=admit_source(root,commit)
    from nvidia_transcribe import translation_review,source_interpretation,review_evidence
    root=Path(root).resolve()
    require(Path(__file__).resolve().is_relative_to(root/"scripts"),"Wrong runner import")
    require(all(Path(m.__file__).resolve().is_relative_to(root/"src") for m in
                (translation_review,source_interpretation,review_evidence)),"Wrong canonical import")
    return out

def prior_exposures(a2r,b1):
    require(Path(a2r).stat().st_size==397725 and sha_file(a2r)==PRIOR_A2R,
            "Accepted A2R archive identity")
    require(Path(b1).stat().st_size==197442 and sha_file(b1)==PRIOR_B1,
            "Accepted B1 archive identity")
    with tarfile.open(a2r,"r:gz") as t:
        ms=t.getmembers()
        require(len(ms)==143 and all(m.isfile() for m in ms)
                and len({m.name for m in ms})==143,"A2R member inventory")
        blob=t.extractfile("manifest.json").read()
        require(sha(blob)==PRIOR_A2R_MANIFEST,"A2R manifest identity")
        manifest=json.loads(blob,object_pairs_hook=unique_object)
        require(len(manifest["members"])==142
                and {x["path"] for x in manifest["members"]}|{"manifest.json"}=={m.name for m in ms},
                "A2R manifest coverage")
        for x in manifest["members"]:
            data=t.extractfile(x["path"]).read()
            require(len(data)==x["bytes"] and sha(data)==x["sha256"],"A2R payload mismatch")
        raw=t.extractfile("preparation-plan.json").read()
        require(sha(raw)==PRIOR_PREP_PLAN,"A2R preparation plan identity")
        plan=json.loads(raw,object_pairs_hook=unique_object)
    with tarfile.open(b1,"r:gz") as t:
        require(json.load(t.extractfile("plan.json"))["media_sha256"]==PRIOR_B1_MEDIA,"B1 parent")
    exposure=deepcopy(plan["exposed"])
    for item in plan["selected"]:
        exposure.append({"parent_media_sha256":item["parent_media_sha256"],
                         "family_sha256":item["family_sha256"],"evidence_sha256":PRIOR_A2R})
    require(any(x["parent_media_sha256"]==PRIOR_B1_MEDIA for x in exposure),"B1 parent missing")
    return exposure

def choose(inventory,prior):
    require(inventory["schema"]==SCHEMA and inventory["exposure_inventory_complete"] is True
            and isinstance(inventory["scope"],str) and inventory["scope"].strip(),
            "Unestablished exposure search")
    exposed=inventory["exposed"]
    require(all(x in exposed for x in prior),"Prior exposure omission")
    require(all(is_sha(x.get(k)) for x in exposed for k in
                ("parent_media_sha256","family_sha256","evidence_sha256")),"Invalid exposure")
    parents={x["parent_media_sha256"] for x in exposed}
    families={x["family_sha256"] for x in exposed}
    require(isinstance(inventory["inputs"],list) and len(inventory["inputs"])<=24,
            "Bounded candidate inventory")
    eligible=[]; rejected=[]; seen=set()
    for x in inventory["inputs"]:
        p=x["parent_media_sha256"]
        require(p not in seen,"Duplicate candidate parent")
        seen.add(p)
        good=(x["language"] in FAMILIES and x["lineage"]=="original_recording"
              and all(is_sha(x.get(k)) for k in ("parent_media_sha256","family_sha256",
                    "lineage_evidence_sha256"))
              and x.get("reference_exposed") is False and x.get("candidate_exposed") is False
              and x.get("reference_conditioned") is False and p not in parents
              and x["family_sha256"] not in families and type(x["audio_stream"]) is int
              and x["audio_stream"]>=0 and x.get("input_kind") in ("retained","fresh"))
        if good: eligible.append(x)
        else: rejected.append({"parent_media_sha256":p,"reason":"not_independent_or_incomplete"})
    chosen=[]
    for lang in FAMILIES:
        options=sorted((x for x in eligible if x["language"]==lang
                       and x["parent_media_sha256"] not in parents and x["family_sha256"] not in families),
                       key=lambda x:(x["input_kind"]!="retained",x["parent_media_sha256"],x["family_sha256"]))
        if options:
            x=options[0];chosen.append(x)
            parents.add(x["parent_media_sha256"]);families.add(x["family_sha256"])
    return chosen,rejected

def parent_admission(item):
    media=Path(item["media"]).resolve(strict=True)
    identity=file_identity(media)
    require(identity["sha256"]==item["parent_media_sha256"],"Parent bytes mismatch")
    proof_path=Path(item["lineage_evidence"])
    require(proof_path.stat().st_size<=16384,"Lineage evidence exceeds bounded record")
    proof=stable_read(proof_path,item["lineage_evidence_sha256"])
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
    indices=window(rows)
    boundary()
    require(file_identity(item["media"])==admitted["parent_identity"]
            and sha_file(clip)==clip_sha,"Original or excerpt changed")
    summary={"parent_media_sha256":item["parent_media_sha256"],"family_sha256":item["family_sha256"],
             "lineage":admitted["lineage"],"language":item["language"],
             "source_offset_s":admitted["source_offset_s"],"duration_s":actual,
             "excerpt_sha256":clip_sha,"parent_duration_s":admitted["duration_s"],
             "asr":asr,"mt":mt_evidence,"indices":indices,
             "elapsed_s":time.monotonic()-started,"status":"frozen_source_mt_only"}
    write_new(directory/"pool-summary.json",summary)
    return full,summary

def normalize(text):
    return "".join(c.casefold() for c in text if c.isalnum())

def route(rows,indices,*,enabled=True,bilingual_native=True,force_off=False,incompatible=False):
    """Pre-proposal opportunity hypothesis, not a semantic verdict."""
    require(isinstance(indices,list) and indices==sorted(set(indices)) and indices
            and all(type(i) is int and 0<=i<len(rows) for i in indices),"Bad target geometry")
    chosen=set(indices)
    if not enabled:
        return {"arm":None,"reason":"review_disabled","signals":[]}
    if force_off or incompatible or not bilingual_native or not all(connected_units.native(r) for r in rows):
        return {"arm":"A","reason":"protected_bypass","signals":[]}
    blocks=connected_units.groups(rows)
    require(all(not (chosen&set(g)) or set(g)<=chosen for g in blocks),"Partial atomic allocation")
    signals=[]
    for g in blocks:
        if not set(g)<=chosen: continue
        chunk=[rows[i] for i in g]
        ids=[connected_units.uid(r) for r in chunk]
        bound=[connected_units.uid(r) for r in chunk if current_uncertainty(r) is not None]
        if bound:
            signals.append({"kind":"bound_source_uncertainty","ids":bound})
        if len(g)>1:
            joint=chunk[0]["translation_unit_candidate"]["joint_mt"]
            separate=" ".join(r["machine_translated_text"] for r in chunk)
            if normalize(joint)!=normalize(separate):
                signals.append({"kind":"connected_mt_lexical_disagreement","ids":ids,
                    "joint_sha256":digest(joint),"separate_sha256":digest(separate)})
    return {"arm":"B" if signals else "A",
            "reason":"existing_preproposal_signal" if signals else "no_signal","signals":signals}

def configuration(arm):
    require(arm in ("A","B"),"Unknown arm")
    return TranslationReviewConfig(profile="balanced",style="natural",batch_size=12,
        max_tokens=8192,max_evidence_requests_per_batch=0,
        semantic_processing=SemanticProcessingConfig(
            proposal=CONTROL_PROPOSAL,comparison=CONTROL_COMPARISON,
            **({"interpretation":"source","hypotheses":2,"realization_use_interpretation":True,
                "interpretation_inference":INTERPRETATION} if arm=="B" else {})))

def fixture_groups(root):
    fixture=read(Path(root)/FIXTURE)
    require(fixture["schema"]==SCHEMA,"Fixture schema")
    result=[]
    for group in fixture["groups"]:
        rows=[]
        for i,(speaker,src,mt) in enumerate(group["rows"]):
            row={"id":"event-%05d"%i,"source_text":src,"machine_translated_text":mt,
                 "translated_text":mt,"speaker_id":speaker,
                 "source_start":1.+i*2.2,"source_end":3.+i*2.2,
                 "timestamp_provenance":{"backend":"moss_events","native_event_index":i,
                                         "timing_status":"authored_fixture"}}
            if i in group.get("uncertain_indices",[]): row["source_quality_status"]="unresolved_wording"
            rows.append(row)
        rows=bind_review_uncertainty(rows,{"schema":"nemovox-current-source-quality/v1"})
        for spec in group.get("joint",[]):
            chunk=[rows[i] for i in spec["indices"]]
            candidate={**connected_units.request_record(chunk,[]),
                       "joint_mt":spec["joint_mt"],"joint_input_tokens":20}
            for row in chunk: row["translation_unit_candidate"]=deepcopy(candidate)
        connected_units.groups(rows)
        contract={"source":{"content_sha256":digest(["authored_no_media",group["id"]])},
                  "source_language":group["language"],"utterances":rows}
        result.append((group["id"],contract,list(range(len(rows))),group["requirements"]))
    return result

def source_packet(group,contract,indices,requirements=None):
    rows=contract["utterances"]
    blocks=[g for g in connected_units.groups(rows) if set(g)<=set(indices)]
    context=RecordingContext(rows,"bilingual",160000).for_targets(indices[0],indices[-1]+1)
    require(context["coverage"]=="complete","Source-relative qualification requires complete context")
    return {"group":group,"language":contract["source_language"],
            "source":[connected_units.observation(r) for r in rows],
            "owners":[{"ids":[connected_units.uid(rows[i]) for i in g]} for g in blocks],
            **({"authored_requirements":requirements} if requirements is not None else {})}

def prepare(args):
    src=exact_source(args.root,args.commit)
    require(args.confirm_preparation,"Explicit bounded preparation authorization required")
    inv=stable_read(args.inventory,args.inventory_sha256)
    prior=prior_exposures(args.a2r,args.b1)
    chosen,rejected=choose(inv,prior)
    root=private_dir(args.output)
    regsha=sha_file(args.registry)
    resources,bindings=resource_state(args.registry,regsha)
    runtime=observe_runtime(resources["translation_review"],root/"runtime-observation.json")
    admissions=[parent_admission(x) for x in chosen]
    write_new(root/"preparation-plan.json",{"schema":SCHEMA,"source":src,
        "inventory_sha256":args.inventory_sha256,"exposed":inv["exposed"],
        "selected":admissions,"rejections":rejected,"registry_sha256":regsha,
        "prior_archives":{"a2r":str(Path(args.a2r).resolve()),"b1":str(Path(args.b1).resolve())},
        "bindings":bindings,"runtime":runtime,"limits":PREP,
        "scope":"retained native MT preferred; fresh source/MT only for novel baseline pools"})
    prepared=[]; packets=[]; started=time.monotonic()
    for gid,c,idx,requirements in fixture_groups(args.root):
        rows=primary_rows(c)
        p=root/(gid+".json");write_new(p,{**c,"utterances":rows})
        prepared.append({"id":gid,"cohort":"authored","contract":p.name,
            "contract_sha256":sha_file(p),"indices":idx,"route":route(rows,idx)})
        packets.append(source_packet(gid,c,idx,requirements))
    failed=None
    try:
        for i,ad in enumerate(admissions,1):
            gid="natural-%02d"%i; d=private_dir(root/gid); item=ad["item"]
            if item["input_kind"]=="retained":
                contract,mt=retained_admitted(item)
                require(len(contract["utterances"])<=600,"Retained context bound")
                require((contract.get("translation_review") or {}).get("status")=="disabled",
                        "Retained inputs must be pre-review MT")
                idx=window(contract["utterances"])
                require(file_identity(item["media"])==ad["parent_identity"],"Retained media drift")
                summary={"parent_media_sha256":item["parent_media_sha256"],"family_sha256":item["family_sha256"],
                    "language":item["language"],"status":"retained_source_mt",
                    "mt_inventory_sha256":digest(mt),"contract_sha256":item["contract_sha256"],
                    "checkpoint_sha256":item["checkpoint_sha256"],"indices":idx}
                proof=Path(item["lineage_evidence"]).read_bytes()
                require(sha(proof)==item["lineage_evidence_sha256"],"Retained lineage drift")
                with (d/"lineage.json").open("xb") as out:out.write(proof)
                write_new(d/"pool-summary.json",summary)
            else:
                contract,summary=prepare_pool(ad,d,resources,runtime,args.registry,regsha,bindings,started)
                idx=summary["indices"]
            rows=primary_rows(contract)
            p=root/(gid+".json");write_new(p,{**contract,"utterances":rows})
            prepared.append({"id":gid,"cohort":"natural","language":item["language"],"contract":p.name,
                "contract_sha256":sha_file(p),"indices":idx,"route":route(rows,idx),
                "parent_media_sha256":item["parent_media_sha256"],"family_sha256":item["family_sha256"],
                "pool_summary_sha256":sha_file(d/"pool-summary.json")})
            packets.append(source_packet(gid,contract,idx))
    except Exception as exc:
        failed=type(exc).__name__
        write_new(root/"preparation-failure.json",{"error_type":failed,"status":"stopped_no_substitution"})
        raise
    finally:
        write_new(root/"source-packet.json",{"schema":SCHEMA,"groups":packets,
                  "scope":"source_relative_no_reference_no_treatment_output"})
        write_new(root/"plan.json",{"schema":SCHEMA,"source":src,"groups":prepared,
            "source_packet_sha256":sha_file(root/"source-packet.json"),
            "preparation_plan_sha256":sha_file(root/"preparation-plan.json"),
            "fixture_sha256":sha_file(Path(args.root)/FIXTURE),"registry_sha256":regsha,
            "bindings":bindings,"runtime":runtime,"limits":LIMITS,"screen":SCREEN,
            "natural_full":sum(g["cohort"]=="natural" for g in prepared)==len(FAMILIES),
            "preparation_failure":failed,
            "order":{g["id"]:(["A","B"] if i%2==0 else ["B","A"]) for i,g in enumerate(prepared)}})

def keys_for(packet):
    result={}
    for g in packet["groups"]:
        for owner in g["owners"]:
            key=g["group"]+":"+":".join(owner["ids"])
            require(key not in result,"Duplicate assessment key")
            result[key]=(g,owner)
    return result

def source_labels(packet,labels,packet_sha):
    require(labels["schema"]==SCHEMA and labels["source_packet_sha256"]==packet_sha
            and labels.get("before_treatment") is True
            and isinstance(labels.get("assessor"),str) and labels["assessor"].strip(),
            "Source-only assessment authority")
    expected=keys_for(packet)
    require(isinstance(labels["owners"],dict) and set(labels["owners"])==set(expected),
            "Source label coverage")
    for k,x in labels["owners"].items():
        require(set(x)=={"gradable","supported_core","material_uncertainty","protected"}
                and type(x["gradable"]) is bool and type(x["protected"]) is bool
                and all(isinstance(x[v],str) and len(x[v])<=4000 for v in ("supported_core","material_uncertainty"))
                and (not x["gradable"] or x["supported_core"].strip()),"Bad pre-assessment")
        if expected[k][0].get("authored_requirements") is not None:
            require(x["gradable"] and x["protected"],"Authored denominator/protection")
    return expected

class StopCampaign(BaseException):
    """Budget/unknown outcome cannot be converted to ordinary review success."""

class Ledger:
    def __init__(self):
        self.calls=0;self.work=0;self.wall=0.;self.started=time.monotonic();self.identities=set()

class Bounded:
    def __init__(self,client,directory,total,*,limits=None):
        self.client=client;self.directory=directory;self.total=total
        self.limits=LIMITS if limits is None else limits
        self.calls=0;self.work=0;self.wall=0.;self.receipts=[];self.verified_error=False
    def __getattr__(self,name):
        return getattr(self.client,name)
    def complete(self,**kw):
        if self.verified_error and self.limits.get("verified_error_continuations",1)==0:
            raise StopCampaign("Verified native failure: no subsequent dispatch")
        if (kw.get("retry_max_tokens") is not None or self.calls>=self.limits["physical_per_cell"]
            or self.total.calls>=self.limits["physical_total"] or self.work>=self.limits["work_per_cell"]
            or self.total.work>=self.limits["work_total"] or self.wall>=self.limits["native_wall_per_cell"]
            or self.total.wall>=self.limits["native_wall_total"]
            or time.monotonic()-self.total.started>=self.limits["elapsed_total"]):
            raise StopCampaign("physical/cost/elapsed ceiling")
        self.calls+=1;self.total.calls+=1
        prefix=self.directory/("call-%02d"%self.calls)
        write_new(prefix.with_suffix(".intent.json"),{"reservation":1,"request_sha256":digest(kw),"kwargs":kw})
        try:
            reply=self.client.complete(**kw)
        except VerifiedNativeError as exc:
            self.verified_error=True
            receipt=exc.receipt
            self.wall+=receipt["wall_s"];self.total.wall+=receipt["wall_s"]
            write_new(prefix.with_suffix(".failure.json"),{"status":"verified_native_error",
                "receipt":receipt,"work_tokens":None})
            raise
        except BaseException as exc:
            write_new(prefix.with_suffix(".failure.json"),{"status":"unverified_no_replay",
                "error_type":type(exc).__name__})
            raise StopCampaign("Unknown physical outcome") from exc
        try:
            attempts=reply["_client_request_diagnostics"]["completion_attempts"]
            require(len(attempts)==1,"Unexpected physical attempt count")
            a=cost_receipt(attempts[0])
            ident=(a["session_id"],a["native_request_id"])
            require(ident not in self.total.identities,"Duplicate physical terminal")
            self.total.identities.add(ident)
            work=a["uncached_prompt_tokens"]+a["output_tokens"];wall=a["wall_s"]
            require(type(work) is int and work>=0 and math.isfinite(wall) and wall>=0,"Invalid native cost")
            self.work+=work;self.total.work+=work;self.wall+=wall;self.total.wall+=wall
            self.receipts.append(a)
            choices=[{"finish_reason":c["finish_reason"],
                      "message":{"role":c["message"]["role"],"content":c["message"]["content"]}}
                     for c in reply["choices"]]
            write_new(prefix.with_suffix(".terminal.json"),{"attempt":a,"response_sha256":digest(reply),
                "choices":choices,"full_response_private_host_only":True})
        except BaseException as exc:
            write_new(prefix.with_suffix(".failure.json"),{"status":"returned_but_accounting_unverified",
                "error_type":type(exc).__name__})
            raise StopCampaign("Returned response accounting incomplete") from exc
        return reply

def check_budget(total,budget):
    limits=budget.limits
    require(total.calls<=limits["physical_total"] and total.work<=limits["work_total"]
            and total.wall<=limits["native_wall_total"]
            and time.monotonic()-total.started<=limits["elapsed_total"]
            and budget.calls<=limits["physical_per_cell"] and budget.work<=limits["work_per_cell"]
            and budget.wall<=limits["native_wall_per_cell"],"Measured ceiling exceeded")

def projection(contract,output,indices):
    rows=contract["utterances"];selected=set(indices)
    require(len(output)==len(rows) and all(immutable(a)==immutable(b) for a,b in zip(rows,output)),
            "Source/MT mutation")
    require(all(a==b for i,(a,b) in enumerate(zip(rows,output)) if i not in selected),
            "Unowned row changed")
    connected_units.validate_selected_units(output,require_complete=True)
    result=[]
    for block in connected_units.groups(rows):
        if not set(block)<=selected:continue
        out=[output[i] for i in block]
        require(all(isinstance(r.get("translation_reviewed_text"),str)
                    and r["translation_reviewed_text"].strip()
                    and is_sha(r.get("translation_review_proposal_request_sha256")) for r in out),
                "Missing actual canonical proposal allocation")
        result.append({"ids":[connected_units.uid(r) for r in out],
            "primary":[rows[i]["machine_translated_text"] for i in block],
            "proposal":[r["translation_reviewed_text"] for r in out],
            "selected":[r["translated_text"] for r in out],
            "status":[r.get("translation_review_status") for r in out],
            "advisory":[r.get("translation_review_interpretation") for r in out],
            "proposal_refs":[r.get("translation_review_proposal_request_sha256") for r in out],
            "comparison_refs":[r.get("translation_review_comparison_request_sha256") for r in out]})
    return result

def wire_commitments(doc,targets,arm):
    """Require actual canonical parity after stripping only the B advisory."""
    actual_requests=[]; initial_proposals=[]
    for wrapped in doc["records"].values():
        record=wrapped["record"]
        require(digest(record)==wrapped["sha256"],"Checkpoint record digest")
        for ref,req in record["requests"].items():
            require(digest(req)==ref,"Checkpoint request digest")
            payload=json.loads(req["messages"][-1]["content"])
            if req["stage"] in ("comparison","comparison_recovery"):
                require("source_interpretation_advisory" not in payload,"Unexpected comparison conditioning")
            if req["stage"] in ("proposal","proposal_recovery"):
                if arm=="B":
                    require("source_interpretation_advisory" in payload,"Missing realization advisory")
                else:
                    require("source_interpretation_advisory" not in payload,"Unexpected A advisory")
                if req["stage"]=="proposal" and set(t["utterance_id"] for t in payload["target_utterances"])==targets:
                    initial_proposals.append(req)
            if req["stage"] in ("interpretation","interpretation_recovery"):
                require(arm=="B" and set(payload)=={"schema","source_language","coverage",
                        "total_occurrences","source_rows","owned_keys","max_hypotheses"}
                        and all(set(row)=={"id","source_text","speaker_id","interval",
                            "native_event_index","source_unit_ids","source_anchor_sha256"}
                            for row in payload["source_rows"]),"Interpretation wire authority")
            actual_requests.append({"stage":req["stage"],"sha256":ref,
                "messages_sha256":digest(req["messages"]),"schema_sha256":digest(req["schema"]),
                "response_sha256":digest(req["response"])})
    require(len(initial_proposals)==1,"Missing full-owner initial proposal")
    initial=initial_proposals[0]
    initial_messages=deepcopy(initial["messages"])
    payload=json.loads(initial_messages[-1]["content"])
    if arm=="B":
        require(initial_messages[0]["content"].endswith(ADVISORY_NOTE),"Advisory guidance mismatch")
        initial_messages[0]["content"]=initial_messages[0]["content"][:-len(ADVISORY_NOTE)]
        payload.pop("source_interpretation_advisory")
    initial_messages[-1]["content"]=payload
    return actual_requests,digest({"messages":initial_messages,"schema":initial["schema"]})


def cell(directory,g,contract,arm,resource,runtime,total):
    root=private_dir(directory/arm); cfg=configuration(arm)
    rows=contract["utterances"];indices=g["indices"];targets={connected_units.uid(rows[i]) for i in indices}
    checkpoint=root/"review.checkpoint.json"; life=ModelLifecycle();budget=None
    try:
        with managed_text_client(life,resource,timeout_s=LIMITS["timeout_s"],
                                 reasoning_effort="xhigh",recover_verified_errors=False) as client:
            require_campaign_runtime(client,runtime)
            identity=client.execution_fingerprint;receipt=client.execution_receipt
            budget=Bounded(client,root,total)
            output,report=review_translated_utterances(deepcopy(rows),source_language=contract["source_language"],
                config=cfg,text_client=budget,checkpoint_path=checkpoint,resume=False,
                target_utterance_ids=targets,recording_media_sha256=contract["source"]["content_sha256"])
    finally:
        write_new(root/"lifecycle.json",lifecycle_projection(life.selected_stages))
        if budget is not None:
            write_new(root/"cost.json",{"physical":budget.calls,"work_tokens":budget.work,
                "native_wall_s":budget.wall,"verified_error":budget.verified_error,"attempts":budget.receipts})
    NInferAttemptJournal(checkpoint).check_clear()
    require(budget is not None and len(life.selected_stages)==1
            and life.selected_stages[0].get("gpu_restored") is True,"Owned release unproved")
    check_budget(total,budget)
    if report["status"]!="completed" or report["errors"] or budget.verified_error:
        write_new(root/"incomplete.json",{"status":report["status"],"error_count":len(report["errors"]),
            "verified_error":budget.verified_error,"checkpoint_sha256":sha_file(checkpoint) if checkpoint.is_file() else None})
        return {"status":"verified_error" if budget.verified_error else "invalid_cell"}
    require(life.selected_stages[0].get("stage_completed") is True,"Owned stage incomplete")
    require([cost_receipt(x) for x in report["native_attempts"]]==budget.receipts,
            "Application/native receipt mismatch")
    projected=projection(contract,output,indices)
    require(all(all((isinstance(a,dict) and a["source_truth_accepted"] is False) if arm=="B"
                    else a is None for a in p["advisory"]) for p in projected),"Advisory admission mismatch")
    doc=read(checkpoint)
    replay=replay_comparisons({**contract,"utterances":output,"translation_review":report},doc)
    actual_requests,parity=wire_commitments(doc,targets,arm)
    before=sha_file(checkpoint)
    class NoInference:
        execution_fingerprint=identity
        execution_receipt=receipt
        def complete(self,**kw):raise AssertionError("Offline replay attempted inference")
    again,rep=review_translated_utterances(deepcopy(rows),source_language=contract["source_language"],
        config=cfg,text_client=NoInference(),checkpoint_path=checkpoint,resume=True,
        target_utterance_ids=targets,recording_media_sha256=contract["source"]["content_sha256"])
    require(again==output and rep["api_calls"]==0 and sha_file(checkpoint)==before,
            "Exact offline continuation mismatch")
    evidence={"status":"complete","arm":arm,"projection":projected,
        "requests":actual_requests,"checkpoint_sha256":before,"zero_call_continuation":True,
        "initial_proposal_without_advisory_sha256":parity,
        "replay":[{k:v for k,v in d.items() if k in ("owner","atomic","request_sha256","response_sha256",
                    "replayed_choice","findings","allocation","reason")} for d in replay["decisions"]],
        "cost":{"physical":budget.calls,"work_tokens":budget.work,"native_wall_s":budget.wall},
        "runtime_identity":identity}
    write_new(root/"result.json",evidence)
    return evidence

def blind_group(g,results,labels):
    require(results["A"]["initial_proposal_without_advisory_sha256"]==
            results["B"]["initial_proposal_without_advisory_sha256"],"Matched proposal input drift")
    a,b=(results[k]["projection"] for k in ("A","B"))
    require([x["ids"] for x in a]==[x["ids"] for x in b],"Owner partition changed")
    packet={};mapping={}
    for x,y in zip(a,b,strict=True):
        require(x["primary"]==y["primary"],"Primary changed across arms")
        key=g["id"]+":"+":".join(x["ids"])
        order=sorted(("A","B"),key=lambda arm:digest([g["contract_sha256"],key,arm]))
        mapping[key]=dict(zip(("left","right"),order))
        by={"A":x,"B":y}
        packet[key]={"ids":x["ids"],"preassessment":labels["owners"][key],
            "primary":x["primary"],"alternatives":{side:{k:by[arm][k] for k in ("proposal","selected")}
                    for side,arm in mapping[key].items()}}
    return packet,mapping

def run(args):
    require(args.confirm_live,"Explicit scored execution required")
    src=exact_source(args.root,args.commit)
    plan=stable_read(args.plan,args.plan_sha256);pdir=Path(args.plan).parent
    require(plan["schema"]==SCHEMA and plan["source"]["commit"]==src["commit"]
            and plan["limits"]==LIMITS and plan["screen"]==SCREEN and not plan["preparation_failure"]
            and sha_file(pdir/"source-packet.json")==plan["source_packet_sha256"]
            and sha_file(pdir/"preparation-plan.json")==plan["preparation_plan_sha256"]
            and sha_file(Path(args.root)/FIXTURE)==plan["fixture_sha256"],"Frozen plan mismatch")
    labels=stable_read(args.source_labels,args.source_labels_sha256)
    packet=read(pdir/"source-packet.json");source_labels(packet,labels,plan["source_packet_sha256"])
    resources,bindings=resource_state(args.registry,plan["registry_sha256"])
    require(bindings==plan["bindings"],"Frozen resource binding drift")
    root=private_dir(args.output);total=Ledger();done={};blind={};mapping={};verified_failures=0
    status="incomplete"
    prep=read(pdir/"preparation-plan.json")
    try:
        for g in plan["groups"]:
            directory=private_dir(root/g["id"])
            contract=stable_read(pdir/g["contract"],g["contract_sha256"])
            require(route(contract["utterances"],g["indices"])==g["route"],"Prospective route drift")
            group_results={};done[g["id"]]={}
            for arm in plan["order"][g["id"]]:
                require(resource_state(args.registry,plan["registry_sha256"])[1]==bindings,"Resource binding drift")
                result=cell(directory,g,contract,arm,resources["translation_review"],plan["runtime"],total)
                done[g["id"]][arm]=result["status"];group_results[arm]=result
                if result["status"]=="verified_error":
                    verified_failures+=1
                    require(verified_failures<=LIMITS["verified_error_continuations"],
                            "Second verified failure; stop undispatched cells")
            if all(x["status"]=="complete" for x in group_results.values()):
                bp,bm=blind_group(g,group_results,labels);blind.update(bp);mapping.update(bm)
        # Revalidate the actual source/MT and admitted parent artifacts, not
        # just the selected outputs. Do not open reference streams.
        for g in plan["groups"]:
            require(sha_file(pdir/g["contract"])==g["contract_sha256"],"Frozen source/MT drift")
            if g["cohort"]=="natural":
                require(sha_file(pdir/g["id"]/"pool-summary.json")==g["pool_summary_sha256"],
                        "Preparation summary drift")
        for ad in prep["selected"]:
            item=ad["item"]
            require(file_identity(item["media"])==ad["parent_identity"],"Original media drift")
            if item["input_kind"]=="retained":
                require(sha_file(item["contract"])==item["contract_sha256"]
                        and sha_file(item["checkpoint"])==item["checkpoint_sha256"],"Retained MT drift")
        prior_exposures(prep["prior_archives"]["a2r"],prep["prior_archives"]["b1"])
        require(sha_file(args.registry)==plan["registry_sha256"]
                and sha_file(args.source_labels)==args.source_labels_sha256
                and sha_file(args.plan)==args.plan_sha256
                and sha_file(pdir/"source-packet.json")==plan["source_packet_sha256"]
                and sha_file(pdir/"preparation-plan.json")==plan["preparation_plan_sha256"],
                "Frozen input drift")
        write_new(root/"preservation.json",{"original_media_and_retained_mt_unchanged":True,
            "prior_archives_unchanged":True,"frozen_inputs_unchanged":True,
            "scope":"actual host artifact identities; original historical job not opened"})
        status="complete" if all(v=="complete" for g in done.values() for v in g.values()) else "incomplete"
    finally:
        write_new(root/"blind.json",{"schema":SCHEMA,"plan_sha256":args.plan_sha256,
            "source_labels_sha256":args.source_labels_sha256,"owners":blind,
            "source_context":{g["group"]:g["source"] for g in packet["groups"]}})
        write_new(root/"mapping.json",mapping)
        write_new(root/"run-summary.json",{"schema":SCHEMA,"source":src,"plan_sha256":args.plan_sha256,
            "source_labels_sha256":args.source_labels_sha256,"status":status,"cells":done,
            "physical_reserved":total.calls,"known_work_tokens":total.work,"known_native_wall_s":total.wall,
            "verified_native_errors":verified_failures,"elapsed_s":time.monotonic()-total.started,
            "blind_sha256":sha_file(root/"blind.json"),"mapping_sha256":sha_file(root/"mapping.json"),
            "preservation":(root/"preservation.json").is_file(),
            "source_truth_accepted":False})
    require(status=="complete","Incomplete campaign: retain completed/failed cells, no replay")

def evaluate(plan,blind,mapping,labels,grades,blind_sha,run_summary,costs):
    require(grades["schema"]==SCHEMA and grades["blind_sha256"]==blind_sha
            and grades.get("assessed_without_mapping") is True
            and isinstance(grades.get("assessor"),str) and grades["assessor"].strip(),"Blind grading identity")
    require(set(grades["owners"])==set(blind["owners"])==set(mapping),"Grade coverage")
    groups={g["id"]:g for g in plan["groups"]}
    by_group={g:Counter() for g in groups}; all_counts=Counter(); authored_fail=0
    for key,value in grades["owners"].items():
        require(set(value)=={"primary","left","right","basis","left_new_material_defect","right_new_material_defect"}
                and all(type(value[k]) is bool for k in ("left_new_material_defect","right_new_material_defect"))
                and value["primary"] in GRADES and isinstance(value["basis"],str)
                and 0<len(value["basis"])<=4000,"Bad grade")
        for side in ("left","right"):
            require(set(value[side])=={"proposal","selected"}
                    and all(v in GRADES for v in value[side].values()),"Bad arm grade")
            require(not value[side+"_new_material_defect"] or value[side]["selected"]=="defective",
                    "Directional defect contradicts selected grade")
        gid=key.split(":",1)[0];g=groups[gid]; counts=by_group[gid]
        pre=labels["owners"][key]
        sides={arm:value[side] for side,arm in mapping[key].items()}
        require(set(sides)=={"A","B"},"Arm mapping")
        if not pre["gradable"]:
            require(all(x=="ungradable" for v in sides.values() for x in v.values())
                    and value["primary"]=="ungradable","Prospective ungradable owner reclassified")
        a,b=sides["A"]["selected"],sides["B"]["selected"]
        new_defect=next(value[side+"_new_material_defect"] for side,arm in mapping[key].items() if arm=="B")
        if not pre["gradable"]:
            require(not value["left_new_material_defect"] and not value["right_new_material_defect"],
                    "Ungradable owner cannot establish a material defect")
        if pre["gradable"]:
            require(all(x!="ungradable" for v in sides.values() for x in v.values())
                    and value["primary"]!="ungradable","Gradable owner omitted")
            counts["gradable"]+=1
            counts["repairs"]+=int(a=="defective" and b=="adequate")
            counts["uncertain_to_adequate"]+=int(a=="uncertain" and b=="adequate")
            counts["regressions"]+=int(new_defect or (a=="adequate" and b=="defective"))
            counts["protected_deteriorations"]+=int(new_defect or (a=="adequate" and b!="adequate"))
            counts["grade_changes"]+=int(a!=b)
            counts["candidate_proposal_repairs"]+=int(sides["A"]["proposal"]!="adequate"
                                                        and sides["B"]["proposal"]=="adequate")
            counts["candidate_proposal_deteriorations"]+=int(sides["A"]["proposal"]=="adequate"
                                                        and sides["B"]["proposal"]!="adequate")
            if g["cohort"]=="authored" and pre["protected"] and b!="adequate":authored_fail+=1
        counts["owners"]+=1
        all_counts.update({"grade_A_"+a:1,"grade_B_"+b:1})
    triggered=[g for g in plan["groups"] if g["cohort"]=="natural" and g["route"]["arm"]=="B"]
    natural=Counter();all_natural=Counter()
    for g in triggered:natural.update(by_group[g["id"]])
    for g in plan["groups"]:
        if g["cohort"]=="natural":all_natural.update(by_group[g["id"]])
    complete=(run_summary["status"]=="complete" and run_summary.get("preservation") is True
              and set(costs)==set(groups))
    auto_work=sum(costs[g["id"]][g["route"]["arm"]]["work_tokens"] for g in plan["groups"]
                  if g["cohort"]=="natural" and g["id"] in costs)
    base_work=sum(costs[g["id"]]["A"]["work_tokens"] for g in plan["groups"]
                  if g["cohort"]=="natural" and g["id"] in costs)
    auto_wall=sum(costs[g["id"]][g["route"]["arm"]]["native_wall_s"] for g in plan["groups"]
                  if g["cohort"]=="natural" and g["id"] in costs)
    base_wall=sum(costs[g["id"]]["A"]["native_wall_s"] for g in plan["groups"]
                  if g["cohort"]=="natural" and g["id"] in costs)
    work=auto_work/base_work if base_work else None
    wall=auto_wall/base_wall if base_wall else None
    safe=(natural["protected_deteriorations"]==0 and authored_fail==0
          and sum(by_group[g["id"]]["protected_deteriorations"] for g in plan["groups"]
                  if g["cohort"]=="authored")==0)
    gain=natural["repairs"]-natural["regressions"]>=SCREEN["minimum_net_adequate_repairs"]
    tw=sum(costs[g["id"]]["A"]["work_tokens"] for g in triggered if g["id"] in costs)
    tv=sum(costs[g["id"]]["A"]["native_wall_s"] for g in triggered if g["id"] in costs)
    triggered_work=(sum(costs[g["id"]]["B"]["work_tokens"] for g in triggered if g["id"] in costs)/tw if tw else None)
    triggered_wall=(sum(costs[g["id"]]["B"]["native_wall_s"] for g in triggered if g["id"] in costs)/tv if tv else None)
    gain_cost=(None not in (work,wall,triggered_work,triggered_wall)
               and max(work,triggered_work)<=SCREEN["quality_gain_work_ratio_max"]
               and max(wall,triggered_wall)<=SCREEN["quality_gain_native_wall_ratio_max"])
    equal_cost=(None not in (work,wall,triggered_work,triggered_wall)
                and max(work,triggered_work)<=SCREEN["equal_quality_work_ratio_max"]
                and max(wall,triggered_wall)<=SCREEN["equal_quality_native_wall_ratio_max"])
    eligible=(complete and plan["natural_full"] and len(triggered)>=SCREEN["triggered_natural_families_min"]
              and sum(g["language"]=="zh" for g in triggered)>=SCREEN["triggered_mandarin_families_min"]
              and all(by_group[g["id"]]["gradable"]>0 for g in triggered) and safe
              and any(g["cohort"]=="authored" and g["route"]["arm"]=="A" for g in plan["groups"])
              and any(g["cohort"]=="authored" and g["route"]["arm"]=="B" for g in plan["groups"]))
    return {"cohort_counts":{k:dict(v) for k,v in by_group.items()},"all_grades":dict(all_counts),
        "triggered_natural":dict(natural),"forced_all_natural":dict(all_natural),
        "triggered_families":len(triggered),"authored_protected_failures":authored_fail,
        "prospective_route_work_ratio":work,"prospective_route_native_wall_ratio":wall,
        "triggered_class_work_ratio":triggered_work,"triggered_class_native_wall_ratio":triggered_wall,
        "prospective_route_costs":{"baseline_work":base_work,"route_work":auto_work,
                                   "baseline_native_wall":base_wall,"route_native_wall":auto_wall},
        "screen_pass":bool(eligible and ((gain and gain_cost) or
                  (natural["grade_changes"]==0 and natural["regressions"]==0 and equal_cost))),
        "source_truth_accepted":False,"promotion":"PENDING_CENTRAL_REVIEW_NOT_DEPLOYMENT"}

def score(args):
    plan=stable_read(args.plan,args.plan_sha256);root=Path(args.run)
    blind=stable_read(root/"blind.json",args.blind_sha256)
    labels=stable_read(args.source_labels,args.source_labels_sha256)
    require(blind["plan_sha256"]==args.plan_sha256 and blind["source_labels_sha256"]==args.source_labels_sha256,
            "Assessment binding")
    grades=stable_read(args.grades,args.grades_sha256)
    summary=read(root/"run-summary.json")
    require(summary["plan_sha256"]==args.plan_sha256 and summary["source_labels_sha256"]==args.source_labels_sha256
            and summary["blind_sha256"]==args.blind_sha256
            and summary["mapping_sha256"]==sha_file(root/"mapping.json"),"Run binding")
    costs={}
    for g in plan["groups"]:
        p=root/g["id"]
        if all((p/arm/"result.json").is_file() for arm in ("A","B")):
            costs[g["id"]]={arm:read(p/arm/"result.json")["cost"] for arm in ("A","B")}
    result=evaluate(plan,blind,read(root/"mapping.json"),labels,grades,args.blind_sha256,summary,costs)
    write_new(args.output,result)

def seal(args):
    p=Path(args.prepared);r=Path(args.run);plan=read(p/"plan.json");files={}
    def add(name,path):
        path=Path(path)
        if path.is_file():
            require(not path.is_symlink() and path.stat().st_size<=8_000_000,"Private member bound")
            files[name]=path.read_bytes()
    for n in ("preparation-plan.json","runtime-observation.json","source-packet.json","plan.json",
              "preparation-failure.json"):add(n,p/n)
    for g in plan["groups"]:
        c=stable_read(p/g["contract"],g["contract_sha256"])
        projection={"contract_sha256":g["contract_sha256"],
            "rows":[{"id":connected_units.uid(x),"source":x["source_text"],"primary":x["machine_translated_text"],
                "speaker":x.get("speaker_id"),"interval":connected_units.interval(x),
                "candidate":({k:v for k,v in x["translation_unit_candidate"].items() if k!="mt_receipt"}
                    if x.get("translation_unit_candidate") else None),
                "uncertainty":current_uncertainty(x)} for x in c["utterances"]]}
        files[g["id"]+"/source-mt-projection.json"]=json.dumps(projection,ensure_ascii=False).encode()
    for i in range(1,4):
        gid="natural-%02d"%i
        for n in ("lineage.json","pool-intent.json","asr-intent.json","asr-evidence.json",
                  "mt-intent.json","mt-evidence.json","pool-summary.json"):
            add(gid+"/"+n,p/gid/n)
    for g in plan["groups"]:
        for arm in ("A","B"):
            for n in ("lifecycle.json","cost.json","result.json","incomplete.json"):
                add(g["id"]+"/"+arm+"/"+n,r/g["id"]/arm/n)
            for i in range(1,LIMITS["physical_per_cell"]+1):
                for suffix in ("intent","terminal","failure"):
                    n="call-%02d.%s.json"%(i,suffix);add(g["id"]+"/"+arm+"/"+n,r/g["id"]/arm/n)
    for n in ("blind.json","mapping.json","run-summary.json","preservation.json"):add(n,r/n)
    if args.source_labels:add("source-labels.json",args.source_labels)
    if args.grades:add("grades.json",args.grades)
    if args.score:add("score.json",args.score)
    require(sum(len(x) for x in files.values())<=48_000_000,"Archive aggregate bound")
    manifest={"schema":SCHEMA,"source":plan["source"]["commit"],
              "members":[{"path":k,"bytes":len(v),"sha256":sha(v)} for k,v in sorted(files.items())]}
    blob=json.dumps(manifest,indent=2).encode();files["manifest.json"]=blob
    dest=Path(args.archive)
    with tarfile.open(dest,"x:gz") as t:
        for k,v in sorted(files.items()):
            info=tarfile.TarInfo(k);info.size=len(v);info.mode=0o600;t.addfile(info,io.BytesIO(v))
    with tarfile.open(dest,"r:gz") as t:
        members=t.getmembers()
        require(len(members)==len(files) and all(m.isfile() for m in members)
                and {m.name for m in members}==set(files),"Archive inventory")
        require(all(t.extractfile(m).read()==files[m.name] for m in members),"Archive bytes")
    run_summary=read(r/"run-summary.json") if (r/"run-summary.json").is_file() else {"status":"not_run"}
    public={"schema":SCHEMA,"source":plan["source"]["commit"],"natural_full":plan["natural_full"],
        "run":{k:v for k,v in run_summary.items() if k!="source"},
        "score":read(args.score) if args.score else None,
        "private_attachment":{"bytes":dest.stat().st_size,"sha256":sha_file(dest),
            "manifest_sha256":sha(blob),"regular_members":len(files)}}
    write_new(args.public_summary,public)

def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="mode",required=True)
    shapes={"prepare":("root","commit","a2r","b1","inventory","inventory-sha256","registry","output"),
            "run":("root","commit","plan","plan-sha256","source-labels","source-labels-sha256","registry","output"),
            "score":("plan","plan-sha256","run","blind-sha256","source-labels","source-labels-sha256",
                      "grades","grades-sha256","output"),
            "seal":("prepared","run","archive","public-summary")}
    for mode,fields in shapes.items():
        s=sub.add_parser(mode)
        for f in fields:s.add_argument("--"+f,required=True)
        if mode=="prepare":s.add_argument("--confirm-preparation",action="store_true")
        if mode=="run":s.add_argument("--confirm-live",action="store_true")
        if mode=="seal":
            s.add_argument("--source-labels");s.add_argument("--grades");s.add_argument("--score")
    a=p.parse_args()
    {"prepare":prepare,"run":run,"score":score,"seal":seal}[a.mode](a)

if __name__=="__main__":
    main()

"""#114 integrated qualification, no live work at prepare/import/pack.

Uses actual retained native source/MT, canonical review, owned Qwen4 and
canonical dual-format delivery. Authored fixed candidates/observations are
explicit test inputs, not model outputs or speech. Never read grading keys
during execution; never substitute a failed/unavailable case.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tarfile
import time

from nvidia_transcribe import adaptive_semantics as adaptive, connected_units
from nvidia_transcribe import corrective_realization, review_literal_context
from nvidia_transcribe.allocation_physics import physical_context_for
from nvidia_transcribe.execution_provenance import input_reference
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.ninfer_messages_client import wire_body, wire_bytes, private_write
from nvidia_transcribe.pressure_delivery import physical_snapshot
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.reasoning_uses import ReasoningUses
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, ResourceLifecycleError, managed_text_client
from nvidia_transcribe.review_evidence import ReviewEvidenceProvider
from nvidia_transcribe.review_projection import replay_comparisons
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig, unique_object
from nvidia_transcribe.studio_review import selected_snapshot, review_page
from nvidia_transcribe.subtitles import SubtitleConfig, render_subtitles
from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances, _entry
from scripts.evaluate_semantic_review import admit_baseline_contract
from scripts.native_cost_receipt import cost_receipt
from scripts.qualify_issue97 import safe_root
from scripts.qualify_practical_review import (primary_rows, immutable, observe_runtime,
    require_campaign_runtime, lifecycle_projection, stable_read)
from scripts.reference_qc import read, require, sha_file, write_new, is_sha
from scripts.semantic_evidence import admit_source, mt_inventory

HERE=Path(__file__).resolve().parent
SCHEMA="nemovox-114-integrated-qualification/v1"
AUDIT="7985e2b17ee57a5e7bee7771dd99bed236f18d1cede783da80c014e27d250abc"
AUDIT_MANIFEST="e1b89f02b72374d732762887e153a55b539192e54ad2aa1798a24dcef32010da"
MEDIA="40405e22a6ec5227f5ae0fe03bd53daa6319ce24dd6d542e16c0e77c3cd857c8"
BASE="40b305b51c8b5fbac7102e677ebcb83995ee3bd1"
RUNTIME="ed4d17684e349b43c4499c5df6d7f32e62b31907a55c8b5566c9bc07bd291e23"
FINGERPRINT="ceada64a7c79a953dce32eb44866e36cff16ff97fba583137ebc0199f9d49828"
LIMITS={"original":140,"synthetic":90,"natural":70,"calls":300,"context":78643200,
        "output":2457600,"call_output":8192,"wall_s":10800,"session_s":2400,
        "timeout_s":180,"sessions":15,"visual_original":32,"visual_natural":16}
AUTH="114-integrated-v1:300:78643200:2457600:10800:2400"
MAX_PRIVATE=512*1024*1024
MAX_WIRE_BYTES=256*1024*1024
PATHS={"selected":"translated.contract.json","mt_checkpoint":"translation.checkpoint.json",
       "review_checkpoint":"translation-review.checkpoint.json",
       "render_metadata":"subtitles.metadata.json","presentation":"presentation.observations.json"}
PRIORITY=("F02","F08","F09","F17")
POSITIVE=("F01","F11","F13","F15","F16")
GATES={"original":{"all_findings":19,"priority_supported_repairs":4,"protected":5,"new_consequential":0,
                  "unresolved":["F14","F18","F19"],"other_material":"improve_or_explicit_residual"},
       "pools":{"owners":16,"adequate_min":15,"net_repairs_min":3,"new_consequential":0,
                "both_defective_pair_repairs":2,"earlier_retained":1,"legitimate_supersession":1,
                "exactly_one_pair_correct":2,"adequate_pair_protected":2,"no_op_violations":0},
       "contexts":{"targets":8,"adequate_min":7,"new_consequential":0,
                   "source_pair_correct":2,"relevant_prior_or_same_batch_benefit_min":1,
                   "wrong_context_authority_violations":0},
       "natural":{"families":2,"owners_per_family":12,"adequate_total_min":22,
                  "adequate_family_min":10,"net_repairs_min":3,"net_repairs_family_min":1,
                  "new_consequential":0},
       "structural":{"unknown":0,"integrity_failures":0,"unverified_release":0,
                     "unowned_changes":0,"unreconciled_delivery":0,"replay_calls":0}}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def json_bytes(raw):
    return json.loads(raw,object_pairs_hook=unique_object)


def audit_packet(path):
    require(Path(path).stat().st_size==846304 and sha_file(path)==AUDIT,"Historical audit byte identity")
    with tarfile.open(path,"r:gz") as archive:
        members=archive.getmembers()
        require(len(members)==39 and len({m.name for m in members})==39
                and all(m.isfile() and "/" not in m.name and m.name not in (".","..")
                        for m in members)
                and sum(m.size for m in members)<=8*1024*1024,"Historical archive member admission")
        data={m.name:archive.extractfile(m).read() for m in members}
    require(sha(data["manifest.json"])==AUDIT_MANIFEST,"Historical manifest identity")
    manifest=json_bytes(data["manifest.json"])
    entries=manifest["entries"]
    require(len(entries)==38 and len({x["name"] for x in entries})==38
            and set(data)=={"manifest.json",*(x["name"] for x in entries)}
            and all(len(data[x["name"]])==x["size"] and sha(data[x["name"]])==x["sha256"]
                    for x in entries),"Historical member integrity")
    require(manifest["source_sha256"]==MEDIA and manifest["audit_source"]["commit"]==BASE
            and manifest["status"]=="PARTIAL","Historical evidence scope")
    findings=[json_bytes(x) for x in data["findings.jsonl"].splitlines()]
    require([x["id"] for x in findings]==[f"F{i:02d}" for i in range(1,20)],"Complete original findings")
    return data,findings


def source(head):
    root=HERE.parents[1]
    result=admit_source(root,head)
    for module in (corrective_realization,review_literal_context):
        require(Path(module.__file__).resolve().is_relative_to(root/"src"),"Candidate module drift")
    result["tree"]=subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD^{tree}"],text=True).strip()
    return result


def admitted_job(root,media,*,expected=None):
    root=Path(root).absolute()
    require(root.is_dir() and not root.is_symlink(),"Owned retained job root")
    output=root/"output"
    raw,contract=selected_snapshot(root)
    require(not contract.get("validation_overlay") or
            contract["validation_overlay"].get("status")!="applied","Viewing overlay is not qualification input")
    require(contract["target_language"]=="en" and contract["source_language"]!="en",
            "Native source to English only")
    require(sha_file(media)==contract["source"]["content_sha256"],"Retained media identity")
    admit_baseline_contract(contract,media=media)
    commitments={}
    for role,name in PATHS.items():
        path=output/name
        require(path.is_file() and not path.is_symlink(),"Missing retained input "+role)
        actual=sha_file(path)
        if expected is not None:
            require(actual==expected[role]["artifact_sha256"],"Historical input drift "+role)
        proof=input_reference(path,role,expected_sha=actual,expected_job=root.name)
        require(proof.get("state")=="verified","Retained provenance unverified "+role)
        commitments[role]={"path":str(path),"sha256":actual,"receipt_sha256":proof["receipt_sha256"]}
    require(sha(raw)==commitments["selected"]["sha256"],"Selected snapshot changed")
    mt=stable_read(output/PATHS["mt_checkpoint"],commitments["mt_checkpoint"]["sha256"])
    require(mt_inventory(contract,mt)["state"]=="validated_with_checkpoint","Retained specialist MT identity")
    checkpoint=stable_read(output/PATHS["review_checkpoint"],commitments["review_checkpoint"]["sha256"])
    metadata=stable_read(output/PATHS["render_metadata"],commitments["render_metadata"]["sha256"])
    presentation=stable_read(output/PATHS["presentation"],commitments["presentation"]["sha256"])
    SubtitleConfig(**metadata["render_config"])
    rows=primary_rows(contract)
    require(all(connected_units.native(r) for r in rows) and len(rows)<=1200,
            "Retained native owner population")
    generation={**deepcopy(contract),"utterances":rows}
    generation.pop("translation_review",None)
    generation.pop("validation_overlay",None)
    return {"contract":generation,"media":str(Path(media).absolute()),"media_sha256":sha_file(media),
            "commitments":commitments,"render_config":metadata["render_config"],"observations":presentation,
            "rows":rows,"language":contract["source_language"]},contract,checkpoint,metadata


def original_input(args,private):
    data,findings=audit_packet(args.diagnostic)
    identity=json_bytes(data["audit-identity.json"])
    expected=json_bytes(data["execution-provenance-audit.json"])["artifacts"]["output"]
    cohort,old,checkpoint,metadata=admitted_job(args.original_job,args.media,expected=expected)
    require(cohort["media_sha256"]==MEDIA and len(cohort["rows"])==238
            and metadata["render_config"]==identity["render_config"],"Original recording and render identity")
    by_id={connected_units.uid(r):r for r in old["utterances"]}
    index=[json_bytes(x) for x in data["occurrence-index.jsonl"].splitlines()]
    require([x["id"] for x in index]==list(by_id),"Original native owner inventory")
    # Exact selected and checkpoint file digests authenticate all original
    # rows; additionally bind every finding to the actual native owners.
    for finding in findings:
        require(set(finding["occurrence_ids"])<=set(by_id),"Unbound original finding")
        require(bool(finding["occurrence_ids"]) or finding["id"] in ("F18","F19"),
                "Missing original native owners")
    baseline=private/"original-baseline"
    baseline.mkdir(mode=0o700)
    for fmt in ("srt","ass"):
        raw=data["delivered."+fmt]
        require(sha(raw)==expected[fmt]["artifact_sha256"],"Original delivery digest "+fmt)
        private_write(baseline/("delivered."+fmt),raw)
    write_new(baseline/"selected.json",old)
    write_new(baseline/"checkpoint.json",checkpoint)
    write_new(baseline/"metadata.json",metadata)
    write_new(baseline/"replay.json",replay_comparisons(old,checkpoint))
    write_new(baseline/"physical.json",physical_snapshot(old,metadata,
              {fmt:data["delivered."+fmt] for fmt in ("srt","ass")}))
    # Diagnostic projection of actual historical observation availability.
    # Never pass old findings, old English or embedded reference strings to
    # the candidate. Native acquisition is fresh, except exact matched
    # observed receipts accepted by the canonical provider.
    rows=[_entry(r,i) for i,r in enumerate(cohort["rows"])]
    projection=[]
    for wrapped in checkpoint["records"].values():
        record=wrapped["record"]
        require(digest(record)==wrapped["sha256"],"Historical progress commitment")
        entries=record.get("entries") or {}
        observations=[v["supplementary_observation"] for v in entries.values()
                      if isinstance(v.get("supplementary_observation"),dict)]
        for finding in findings:
            owned=[uid for uid in entries if uid in finding["occurrence_ids"]]
            if not owned:
                continue
            for provider in {digest(x["provider"]) for x in observations
                             if review_literal_context.active(x.get("provider"))}:
                projection.append({"finding":finding["id"],"batch":record["context_sha256"],
                    "context":review_literal_context.freeze(observations,rows,owned,provider,excluded=owned)})
    write_new(baseline/"historical-literal-projection.json",projection)
    write_new(private/"original-assessment-keys.json",{"findings":findings,"occurrences":index,
              "scope":"exposed reference-relative; no direct acoustic adjudication"})
    cohort.update(label="original",targets=[connected_units.uid(r) for r in cohort["rows"]],
                  finding_members=[{"id":f["id"],"owners":f["occurrence_ids"],
                                    "interval_s":f["interval_s"]} for f in findings])
    # Include only authenticated observations, NOT old English or grading keys.
    cohort["retained_observations"]=[r["translation_review_evidence"] for r in old["utterances"]
                                       if isinstance(r.get("translation_review_evidence"),dict)]
    return cohort


def spread_groups(rows):
    groups=[g for g in connected_units.groups(rows) if all(
        connected_units.interval(rows[i]) is not None
        and rows[i]["source_text"].strip() and rows[i]["machine_translated_text"].strip() for i in g)]
    require(len(groups)>=12,"Natural family needs 12 complete timed owners")
    selected=[groups[round(i*(len(groups)-1)/11)] for i in range(12)]
    require(len({tuple(g) for g in selected})==12,"Natural owner selection")
    return [connected_units.uid(rows[i]) for group in selected for i in group]


def natural_inputs(inventory):
    doc=read(inventory)
    require(doc.get("schema")=="nemovox-114-natural-inventory/v1"
            and isinstance(doc.get("jobs"),list) and len(doc["jobs"])<=12,
            "Bounded prospective natural inventory")
    if len(doc["jobs"])<2:
        require(isinstance(doc.get("unavailability_reason"),str) and doc["unavailability_reason"].strip(),
                "Explicit natural population unavailability required")
        return []
    candidates=[]
    for spec in doc["jobs"]:
        require(set(spec)=={"family","job_root","media","exposure_status","exposure_basis"}
                and spec["exposure_status"]=="unseen_independently_screened"
                and isinstance(spec["exposure_basis"],str) and spec["exposure_basis"].strip()
                and isinstance(spec["family"],str) and spec["family"].strip(),
                "Natural exposure attestation required")
        family=spec["family"].strip().casefold()
        require(not any(x in family for x in ("threads of fate","a war untold","a will eternal")),
                "Known exposed media family")
        cohort,_,_,_=admitted_job(spec["job_root"],spec["media"])
        require(cohort["media_sha256"]!=MEDIA,"Original media is exposed")
        cohort["targets"]=spread_groups(cohort["rows"])
        candidates.append((family,cohort["media_sha256"],cohort,spec["exposure_basis"]))
    # Prospective order, independent of selected-English or prior quality.
    selected=[]
    for family,media,cohort,basis in sorted(candidates,key=lambda x:(x[1],x[0])):
        if any(family==x["family"] or media==x["media_sha256"] for x in selected):
            continue
        selected.append({**cohort,"family":family,"exposure_basis":basis,
                         "label":f"natural-{len(selected)+1}"})
        if len(selected)==2:
            break
    require(len(selected)==2,"Two distinct prospective natural families required")
    return selected


def authored_row(uid,source,primary,index,start,end,speaker):
    return {"id":uid,"source_text":source,"machine_translated_text":primary,"translated_text":primary,
            "speaker_id":speaker,"source_start":start,"source_end":end,
            "timestamp_provenance":{"backend":"moss_events","native_event_index":index,
                                    "timing_status":"observed_segment"}}


def authored_cohort(label,rows,targets,fixed,literals,*,batch=8):
    for group in connected_units.nominate(rows):
        request=connected_units.request_record(group,[])
        record={**request,"joint_mt":" ".join(r["machine_translated_text"] for r in group),
                "joint_input_tokens":1}
        for row in group:
            row["translation_unit_candidate"]=deepcopy(record)
    connected_units.bind_selected_units(rows,connected_units.groups(rows),{r["id"] for r in rows})
    identity=digest({"label":label,"rows":rows,"literals":literals})
    return {"label":label,"language":"zh","rows":rows,"targets":targets,"fixed":fixed,
            "literals":literals,"media":None,"media_sha256":identity,"batch":batch,
            "contract":{"utterances":rows,"source_language":"zh","target_language":"en",
                        "source":{"content_sha256":identity,"duration_s":max(r["source_end"] for r in rows)+5}},
            "render_config":asdict(SubtitleConfig(ass_layout="standard")),"observations":None,
            "commitments":{},"scope":"authored source/MT/candidate/observation fixture; NOT native audio or visual generation"}


def synthetic_inputs(controls, *, pool_count=16, context_count=8):
    require(controls["schema"]=="nemovox-114-fresh-controls/v1"
            and len(controls["pools"])==pool_count and len(controls["contexts"])==context_count,
            "Frozen synthetic population")
    rows=[]; fixed={}; literals={}; cases=[]
    for i,spec in enumerate(controls["pools"]):
        members=[]
        n=len(spec["source"])
        require(n==len(spec["primary"])==len(spec["initial"]),"Authored complete allocation")
        for j,(text,primary,proposal) in enumerate(zip(spec["source"],spec["primary"],spec["initial"],strict=True)):
            uid=f"pool-{i+1:02d}-{j+1}"
            start=1.+40*i+1.8*j
            rows.append(authored_row(uid,text,primary,len(rows),start,start+1.7,f"S{i}"))
            fixed[uid]={"initial":proposal}
            if "supplement" in spec:
                fixed[uid]["supplement"]=spec["supplement"][j]
                literals[uid]=spec["literal"]
            members.append(uid)
        cases.append({"id":spec["id"],"owners":members})
    pool=authored_cohort("pools",rows,[r["id"] for r in rows],fixed,literals)
    require(len(connected_units.groups(rows))==pool_count,"Authored pool owner inventory")
    pool["cases"]=cases
    contexts=[]
    for spec in controls["contexts"]:
        label=spec["id"]
        target="target"; anchor="anchor"; literal=spec.get("literal")
        mode=spec["mode"]
        if mode=="source":
            rows=[authored_row(anchor,spec["context"],spec["context_en"],0,1,3,"S0"),
                  authored_row(target,spec["source"],spec["primary"],1,4,7,"S1")]
            if "context_after" in spec:
                rows.append(authored_row("after",spec["context_after"],spec["context_after_en"],2,7.2,10,"S2"))
            targets=[target]; fixed={}; literals={}; batch=1
        else:
            anchor_time=1. if mode=="prior" else 7.
            target_time=6. if mode=="prior" else 1.
            if spec.get("distant"):
                anchor_time=70.
            rr=[authored_row(anchor,"看那边的字。","Look at the writing.",0,anchor_time,anchor_time+2,"S0"),
                authored_row(target,spec["source"],spec["primary"],1,target_time,target_time+2,"S1")]
            rows=sorted(rr,key=lambda r:r["source_start"])
            for i,row in enumerate(rows):
                row["timestamp_provenance"]["native_event_index"]=i
            targets=[r["id"] for r in rows]
            fixed={anchor:{"initial":"Look at that writing.","supplement":"Look at that writing."}}
            literals={anchor:literal}
            if mode=="same":
                fixed[target]={"initial":spec["primary"],"live_supplement":True}
                literals[target]="装饰纹样"
            batch=1 if mode=="prior" else 2
        c=authored_cohort(label,rows,targets,fixed,literals,batch=batch)
        c["grade_target"]=target
        c["cases"]=[{"id":label,"owners":[target]}]
        contexts.append(c)
    return pool,contexts


def make_plan(args):
    root=safe_root(args.root)
    private=root/"private"; private.mkdir(mode=0o700)
    public=root/"public"; public.mkdir(mode=0o700)
    identity=source(args.head)
    controls=read(HERE/"qualification-controls.json")
    keys=read(HERE/"qualification-keys.json")
    require(keys["schema"]=="nemovox-114-source-first-commitment/v1"
            and is_sha(keys["sha256"]) and type(keys["bytes"]) is int
            and keys["pools"]==[x["id"] for x in controls["pools"]]
            and keys["contexts"]==[x["id"] for x in controls["contexts"]],
            "Separate predeclared assessment key commitment")
    original=original_input(args,private)
    pool,contexts=synthetic_inputs(controls)
    natural=natural_inputs(args.natural_inventory)
    write_new(private/"synthetic-assessment-key-commitment.json",keys)
    plan={"schema":SCHEMA,"source":identity,"limits":LIMITS,"authorization":AUTH,"gates":GATES,
          "audit_sha256":AUDIT,"audit_manifest_sha256":AUDIT_MANIFEST,
          "diagnostic":str(Path(args.diagnostic).absolute()),
          "controls_sha256":sha_file(HERE/"qualification-controls.json"),
          "keys_sha256":keys["sha256"],"key_commitment_sha256":sha_file(HERE/"qualification-keys.json"),
          "natural_state":"ADMITTED" if natural else "UNAVAILABLE",
          "inventory":str(Path(args.natural_inventory).absolute()),
          "inventory_sha256":sha_file(args.natural_inventory),
          "original":original,"pools":pool,"contexts":contexts,"natural":natural}
    plan_path=private/"plan.json"
    write_new(plan_path,plan)
    write_new(public/"freeze.json",{"schema":SCHEMA,"source":identity,
        "plan_sha256":sha_file(plan_path),"audit_sha256":AUDIT,"audit_manifest_sha256":AUDIT_MANIFEST,
        "controls_sha256":plan["controls_sha256"],"keys_sha256":plan["keys_sha256"],
        "key_commitment_sha256":plan["key_commitment_sha256"],"natural_state":plan["natural_state"],
        "inventory_sha256":plan["inventory_sha256"],"gates":GATES,"limits":LIMITS,
        "original_occurrences":len(original["rows"]),"original_findings":19,
        "synthetic_pool_owners":16,"context_targets":8,"natural_owner_counts":[12 for _ in natural],
        "natural_media_commitments":[x["media_sha256"] for x in natural],
        "state":"FROZEN_PRE_INFERENCE"})
    print(json.dumps({"state":"FROZEN_PRE_INFERENCE","plan_sha256":sha_file(plan_path),
                      "authorization":AUTH,"source":identity["commit"]}))


def revalidate_inputs(plan):
    require(sha_file(plan["diagnostic"])==AUDIT and sha_file(plan["inventory"])==plan["inventory_sha256"],
            "Frozen historical/inventory drift")
    for cohort in [plan["original"],*plan["natural"]]:
        require(sha_file(cohort["media"])==cohort["media_sha256"],"Media changed")
        for value in cohort["commitments"].values():
            require(sha_file(value["path"])==value["sha256"],"Retained input changed")


class Ledger:
    def __init__(self, limits=None):
        self.limits=deepcopy(LIMITS if limits is None else limits)
        self.start=time.monotonic()
        self.reserved={k:0 for k in ("original","synthetic","natural")}
        self.context=0; self.output=0; self.known_prompt=0; self.known_output=0
        self.known_wall=0.; self.identities=set(); self.unknown=0
        self.verified_errors=0; self.wire_bytes=0
        self.visual={"original":0,"natural":0}; self.sessions=0; self.stopped=False
    def report(self):
        return {"reserved":self.reserved,"calls":sum(self.reserved.values()),"context_reserved":self.context,
                "output_reserved":self.output,"known_prompt_tokens":self.known_prompt,
                "known_output_tokens":self.known_output,"native_wall_s":self.known_wall,
                "settled":len(self.identities),"verified_native_errors":self.verified_errors,
                "unknown":self.unknown,"visual":self.visual,"wire_bytes":self.wire_bytes,
                "sessions":self.sessions,"stopped":self.stopped,"elapsed_s":time.monotonic()-self.start}


class BoundClient:
    """Charge every actual managed dispatch before sending it, including vision."""
    def __init__(self,client,directory,ledger,stratum):
        self.client=client; self.directory=directory; self.ledger=ledger; self.stratum=stratum
        self.start=time.monotonic(); self.calls=0; self.receipts=[]; self.visual_receipts=[]
    def __getattr__(self,name):
        return getattr(self.client,name)
    def complete_without_recovery(self,**kwargs):
        return self.complete(**kwargs)
    def complete(self,**kwargs):
        ledger=self.ledger
        try:
            return self._dispatch(**kwargs)
        except BaseException:
            ledger.stopped=True
            raise
    def _dispatch(self,**kwargs):
        l=self.ledger; cat=self.stratum; limits=l.limits
        cap=kwargs["max_tokens"]
        require(not l.stopped and kwargs.get("retry_max_tokens") is None
                and type(cap) is int and 0<cap<=limits["call_output"],"Unplanned retry or completion bound")
        body,images=wire_body(kwargs["messages"],cap,kwargs.get("thinking_budget"),
            kwargs.get("reasoning_effort"),kwargs["response_format"],kwargs["temperature"])
        raw=wire_bytes(body)
        require(len(raw)<=24*1024*1024 and
                (images or len(raw)+8192+cap<=262144),"Exact native wire capacity")
        require(l.reserved[cat]<limits[cat] and sum(l.reserved.values())<limits["calls"]
                and l.context+262144<=limits["context"] and l.output+cap<=limits["output"]
                and l.wire_bytes+len(raw)<=MAX_WIRE_BYTES
                and time.monotonic()-l.start+limits["timeout_s"]<limits["wall_s"]
                and time.monotonic()-self.start+limits["timeout_s"]<limits["session_s"],
                "Prospective native budget exhausted")
        if images:
            require(cat in l.visual and l.visual[cat]<limits["visual_"+cat],"Visual budget exhausted")
            l.visual[cat]+=1
        l.reserved[cat]+=1; l.context+=262144; l.output+=cap; self.calls+=1
        l.wire_bytes+=len(raw)
        dest=self.directory/f"native-{self.calls:03d}"
        dest.mkdir(mode=0o700)
        private_write(dest/"wire.json",raw)
        write_new(dest/"intent.json",{"request_sha256":sha(raw),"reserved_context":262144,
                  "reserved_output":cap,"images":len(images),"state":"unknown_until_settled"})
        settled=False
        try:
            reply=self.client.complete_without_recovery(**kwargs)
            diag=reply["_client_request_diagnostics"]
            attempts=diag["completion_attempts"]
            require(len(attempts)==1 and "verified_error_recovery" not in diag,"Native dispatch count")
            receipt=cost_receipt(attempts[0])
            identity=(receipt["session_id"],receipt["native_request_id"])
            require(receipt["request_sha256"]==sha(raw) and identity not in l.identities
                    and all(type(receipt[k]) is int and receipt[k]>=0 for k in ("prompt_tokens","output_tokens"))
                    and receipt["output_tokens"]<=cap and receipt["prompt_tokens"]+cap<=262144
                    and type(receipt["wall_s"]) in (int,float) and math.isfinite(receipt["wall_s"])
                    and receipt["wall_s"]>=0,"Native terminal binding and budget")
            write_new(dest/"terminal.json",{"receipt":receipt,"response":reply})
            l.identities.add(identity); l.known_prompt+=receipt["prompt_tokens"]
            l.known_output+=receipt["output_tokens"]; l.known_wall+=receipt["wall_s"]
            self.receipts.append(receipt)
            if images:
                self.visual_receipts.append(receipt)
            settled=True
            return reply
        except BaseException as exc:
            from nvidia_transcribe.ninfer_messages_client import VerifiedNativeError
            verified=isinstance(exc,VerifiedNativeError) and isinstance(exc.receipt,dict) and (
                exc.receipt.get("request_sha256")==sha(raw))
            write_new(dest/"failure.json",{"error_type":type(exc).__name__,
                       "known_terminal_durable":settled,"verified_native_error":verified,
                       "state":"STOP_NO_REPLAY",
                       **({"verified_error_receipt":exc.receipt} if verified else {})})
            if verified:
                l.verified_errors+=1
            elif not settled:
                l.unknown+=1
            raise


def accounting_join(report,bounded,retained=()):
    """Reconcile distinct review and visual receipt producers without charging cache hits."""
    def key(x):
        return (x["session_id"],x["native_request_id"])
    def visual_receipts(items):
        for observation in items:
            if observation.get("kind")=="visual" or (observation.get("request") or {}).get("kind")=="visual":
                for raw in (observation.get("model_receipt") or {}).get("completion_attempts",[]):
                    yield cost_receipt(raw)
    physical={key(x):x for x in bounded.receipts}
    vision={key(x):x for x in bounded.visual_receipts}
    text={key(x):x for x in map(cost_receipt,report["native_attempts"])}
    require(len(physical)==len(bounded.receipts) and len(text)==len(report["native_attempts"])
            and not set(text)&set(vision) and text=={k:v for k,v in physical.items() if k not in vision},
            "Canonical text native accounting mismatch")
    old={key(x):x for x in visual_receipts(retained)}
    seen=set(); historical=set(); repeated=0
    for item in visual_receipts(report.get("supplementary_evidence",[])):
        ident=key(item)
        if ident in vision:
            require(vision[ident]==item,"Native visual terminal mismatch")
            repeated+=int(ident in seen); seen.add(ident)
        else:
            require(old.get(ident)==item,"Unbound retained visual terminal")
            repeated+=int(ident in historical); historical.add(ident)
    require(seen==set(vision),"Unjoined actual native visual terminal")
    return {"text_native":len(text),"visual_native":len(vision),
            "historical_visual_reused":len(historical),"repeated_visual_references":repeated}


class FixtureProvider:
    """Authored observation inputs; never claimed as actual acquired images."""
    def __init__(self,cohort):
        self.identity={"policy":"authored-fixture/v1","available":True,
                       "media_sha256":cohort["media_sha256"],"source_language":"zh"}
        self.rows={r["id"]:r for r in cohort["rows"]}
        self.literals=cohort["literals"]
        self.admitter=ReviewEvidenceProvider.__new__(ReviewEvidenceProvider)
        self.admitter.rows=self.rows; self.admitter.media_sha=self.identity["media_sha256"]
        self.admitter.contract={"source_language":"zh"}; self.admitter.max_frames=6
    def collect(self,uid,request):
        base={"target_id":uid,"request":request,"provider":self.identity}
        ref=request["reference_id"]
        if uid not in self.literals or ref!=uid or request["kind"]!="visual":
            return {**base,"status":"visual_resource_unavailable" if request["kind"]=="visual"
                    else "acoustic_resource_unavailable"}
        row=self.rows[uid]
        frames=[{"id":"frame-1","requested_seek_s":(row["source_start"]+row["source_end"])/2,
                 "sha256":digest({"synthetic":self.identity,"id":uid,"literal":self.literals[uid]})}]
        result=self.admitter._admit_visual_response(fixture_reply({"observations":[],
            "visible_text":[{"frame_ids":["frame-1"],"literal_text":self.literals[uid],
                             "text_kind":"other_text","language":"zh","uncertainty":"Authored visible text fixture."}]}),
            frames,ref,request["focus"],0)
        return {**base,**result}


def fixture_reply(value):
    return {"choices":[{"finish_reason":"stop","message":{"content":json.dumps(value,ensure_ascii=False)}}]}


class FixtureClient:
    """Only fixed authored proposal responses are substituted, explicitly logged.

    Every real generation, comparison and repair reaches the bound native
    client. There are no synthetic native receipts.
    """
    def __init__(self,bounded,cohort,directory):
        self.bound=bounded; self.cohort=cohort; self.directory=directory; self.count=0
    def __getattr__(self,name):
        return getattr(self.bound,name)
    def complete_without_recovery(self,**kwargs):
        return self.complete(**kwargs)
    def complete(self,**kwargs):
        content=kwargs["messages"][-1]["content"]
        if not isinstance(content,str):
            return self.bound.complete(**kwargs)
        payload=json.loads(content)
        targets=payload.get("target_utterances")
        if not targets or "reviews" not in kwargs["response_format"]["schema"].get("properties",{}):
            return self.bound.complete(**kwargs)
        supplied=self.cohort["fixed"]
        supplemented="supplementary_observations" in payload
        values=[]
        # The fixture intercepts only complete nominated fixed batches. A
        # mixed fixed/live supplementary connected allocation is inadmissible.
        for row in targets:
            uid=row["utterance_id"]; spec=supplied.get(uid)
            if spec is None or (supplemented and spec.get("live_supplement")):
                require(not any(t["utterance_id"] in supplied and
                            not (supplemented and supplied[t["utterance_id"]].get("live_supplement"))
                            for t in targets),"Mixed authored/live proposal batch")
                return self.bound.complete(**kwargs)
            field="supplement" if supplemented else "initial"
            require(field in spec,"Unplanned authored proposal stage")
            item={"utterance_id":uid,"corrected_text":spec[field],
                  "reason":"Authored fixed candidate fixture; not native model output.","discourse_terms":[]}
            if supplemented:
                item["caption_evidence_ids"]=[]
            else:
                nominated=uid in self.cohort["literals"]
                item["evidence_request"]={"kind":"visual" if nominated else "none",
                    "reference_id":uid if nominated else "",
                    "question":"What visible writing is present?" if nominated else "",
                    "reason":"Authored fixture nomination." if nominated else "No acquisition.",
                    "focus":"text" if nominated else "none"}
            values.append(item)
        aliases=payload.get("response_keys")
        response=fixture_reply({"reviews":{key:{k:v for k,v in next(x for x in values if
                        x["utterance_id"]==uid).items() if k!="utterance_id"} for key,uid in aliases.items()}
                        if aliases else values})
        self.count+=1
        write_new(self.directory/f"fixture-{self.count:03d}.json",{"scope":"AUTHORED_NOT_NATIVE",
                         "request":kwargs,"response":response})
        return response


class RetainedVisualOnly(ReviewEvidenceProvider):
    """Reuse exact admitted historical observations; no new acoustic inference."""
    def _acoustic(self,*args):
        return {"status":"acoustic_resource_unavailable"}


# This campaign's own review envelope, for all three review steps.
REVIEW_USES=ReasoningUses.from_mapping({use:{"effort":"xhigh","thinking_budget":2048,"max_tokens":8192}
    for use in ("proposal","evidence_proposal","comparison")},{})


def config(limit,batch,evidence):
    sem=SemanticProcessingConfig(corrective_realization_limit=limit)
    # Ordinary adaptive admission stays active; SingleAttempt suppresses
    # the optional physical completion retry for both matched arms.
    return TranslationReviewConfig(profile="balanced",style="natural",batch_size=batch,
         max_evidence_requests_per_batch=3 if evidence else 0,
         semantic_processing=sem)


def canonical_run(root,cohort,label,limit,stratum,resource,acoustic,runtime,ledger):
    directory=root/label
    directory.mkdir(mode=0o700)
    require(not ledger.stopped and ledger.sessions<ledger.limits["sessions"],"Native campaign stop/session bound")
    ledger.sessions+=1
    rows=deepcopy(cohort["rows"]); targets=set(cohort["targets"])
    config_=config(limit,cohort.get("batch",12),bool(cohort["media"] or cohort.get("literals")))
    # SingleAttempt preserves the ordinary configuration and explicitly suppresses optional length retry.
    render_cfg=SubtitleConfig(**cohort["render_config"])
    use_auto=adaptive.ordinary(config_,rows)
    require(use_auto,"Expected ordinary adaptive route")
    budgets=None; physical=None
    if adaptive.pressure_allowed(config_,render_cfg,("srt","ass")):
        raw=adaptive.pressure_budgets(cohort["contract"],rows,render_cfg,cohort["observations"])
        budgets={uid:b for uid,b in raw.items() if uid in targets} or None
        physical=physical_context_for(cohort["contract"],rows,render_cfg,cohort["observations"])
    life=ModelLifecycle(); bounded=None; provider=None; client=None
    checkpoint=directory/"review.json"
    result=None
    try:
        with managed_text_client(life,resource,timeout_s=ledger.limits["timeout_s"],
                                 reasoning_effort="xhigh",recover_verified_errors=False,
                                 uses=REVIEW_USES) as owned:
            require_campaign_runtime(owned,runtime)
            bounded=SingleAttempt(owned,directory,ledger,stratum)
            if cohort["media"]:
                provider=RetainedVisualOnly(media_path=cohort["media"],contract=cohort["contract"],
                    lifecycle=life,review_resource=resource,visual_resource=resource,
                    acoustic_resource=acoustic,review_client=bounded,
                    presentation_observations=cohort["observations"])
                # Restore only exact current provider identity and original
                # receipt; never rebind a different question/media/owner.
                for obs in cohort.get("retained_observations",[]):
                    if obs.get("status")=="observed" and obs.get("provider")==provider.identity:
                        provider.restore(obs)
            elif cohort.get("literals"):
                provider=FixtureProvider(cohort)
            client=FixtureClient(bounded,cohort,directory) if "fixed" in cohort else bounded
            kwargs={"source_language":cohort["language"],"config":config_,"text_client":client,
                    "checkpoint_path":checkpoint,"resume":False,"target_utterance_ids":targets,
                    "recording_media_sha256":cohort["media_sha256"],"adaptive_semantics":True,
                    **({"evidence_provider":provider} if provider is not None else {}),
                    **({"physical_display_budgets":budgets} if budgets else {}),
                    **({"physical_context":physical} if physical is not None else {})}
            selected,report=review_translated_utterances(rows,**kwargs)
            write_new(directory/"selected.json",selected)
            write_new(directory/"report.json",report)
            require(not ledger.stopped,"Native campaign halted")
            complete=report["status"]=="completed"
            require(complete or report["status"] in ("completed_with_deferred_comparisons",
                    "completed_with_deferred_evidence"),"Canonical review failed: "+report["status"])
            require(len(selected)==len(rows) and all(immutable(a)==immutable(b)
                    for a,b in zip(rows,selected,strict=True)),"Source/MT identity changed")
            require(all(a==b for a,b in zip(rows,selected,strict=True)
                        if connected_units.uid(a) not in targets),"Unowned row changed")
            connected_units.validate_selected_units(selected,require_complete=True)
            join=accounting_join(report,bounded,cohort.get("retained_observations",[]))
            write_new(directory/"accounting-join.json",join)
            if complete:
                # Completed current-version resume using exactly the same receipt
                # identity and provider; a hard call guard, never acquisition.
                class NoCalls:
                    execution_fingerprint=owned.execution_fingerprint
                    execution_receipt=owned.execution_receipt
                    def complete(self,**kw):
                        raise AssertionError("Completed continuation attempted inference")
                before=sha_file(checkpoint)
                replay_physical=(physical_context_for(cohort["contract"],rows,render_cfg,cohort["observations"])
                                 if physical is not None else None)
                if provider is not None:
                    class NoAcquisition:
                        def __getattr__(self,name):
                            return getattr(provider,name)
                        def collect(self,*a,**kw):
                            raise AssertionError("Completed continuation attempted acquisition")
                    kwargs["evidence_provider"]=NoAcquisition()
                kwargs.update(text_client=NoCalls(),resume=True)
                if physical is not None:
                    kwargs["physical_context"]=replay_physical
                again,again_report=review_translated_utterances(deepcopy(rows),**kwargs)
                require(again==selected and again_report["api_calls"]==0 and sha_file(checkpoint)==before,
                        "Current-version zero-call continuation mismatch")
                write_new(directory/"resume.json",{"equal":True,"api_calls":0,"checkpoint_sha256":before})
            else:
                write_new(directory/"resume.json",{"state":"NOT_RUN_DEFERRED_NO_REPLAY"})
            result=(selected,report)
    finally:
        write_new(directory/"lifecycle.json",lifecycle_projection(life.selected_stages))
        write_new(directory/"cost.json",ledger.report())
        if bounded is not None and bounded.calls:
            require(len(life.selected_stages)==1 and life.selected_stages[0].get("gpu_restored") is True
                    and life.selected_stages[0].get("stage_completed") is True,
                    "Owned release or stage completion unproved")
    require(result is not None,"Missing canonical result")
    selected,report=result
    contract={**cohort["contract"],"utterances":selected,"translation_review":report}
    write_new(directory/"selected-contract.json",contract)
    checkpoint_doc=read(checkpoint)
    replay=replay_comparisons(contract,checkpoint_doc)
    write_new(directory/"replay.json",replay)
    if cohort["media"]:
        from nvidia_transcribe.subtitle_pipeline import validate_deferred_review
        if targets=={connected_units.uid(r) for r in rows} or report["status"]=="completed":
            validate_deferred_review(selected,report,contract["translation"])
        else:
            # Selective experiment is not the full-recording producer's
            # completion denominator. Validate actual pending selected owners.
            pending=set(report.get("deferred_comparison_ids",[]))|{x["target_id"] for x in report.get("supplementary_proposal_errors",[])}
            require(bool(pending) and pending<=targets and all(
                r["translated_text"]==r["machine_translated_text"] for r in selected
                if connected_units.uid(r) in pending),"Selective deferred primary preservation")
        # Exercise the actual Studio review projection on admitted native data.
        pages=[]; offset=0
        while offset is not None:
            page=review_page(contract,checkpoint_doc,offset=offset,limit=50)
            pages.append(page); offset=page["next_offset"]
            require(len(pages)<=30,"Studio review projection pagination")
        write_new(directory/"studio-review.json",pages)
    from nvidia_transcribe.caption_context import merge_frame_observations
    presentation=(merge_frame_observations(cohort["observations"],report.get("supplementary_evidence",[]),
                      cohort["contract"].get("source") or {}) if cohort["media"] else None)
    rendered=render_subtitles(contract,output_dir=directory/"render",episode_stem="qualification",
             config=render_cfg,formats=("srt","ass"),presentation_observations=presentation,
             require_reconciled_delivery=True)
    require(not rendered["no_renderable_dialogue"],"No physical delivery")
    files={fmt:Path(path).read_bytes() for fmt,path in rendered["outputs"].items()}
    snapshot=physical_snapshot(contract,{**rendered,"files":rendered["outputs"],
                                       "subtitles":rendered["stats"]},files)
    write_new(directory/"physical.json",snapshot)
    return {"label":label,"stratum":stratum,"state":("CENTRAL_ASSESSMENT_REQUIRED"
                if report["status"]=="completed" else "KNOWN_DEFERRED_NONPASS"),
            "review_status":report["status"],"accounting_join":join,
            "target_rows":len(targets),"api_calls":report["api_calls"],
            "actual_native_calls":bounded.calls,"fixture_calls":getattr(client,"count",0),
            "corrective":{k:v for k,v in (report.get("corrective_realization") or {}).items()
                           if k in ("policy","routing","owner_limit","admitted_owners","calls_this_invocation")},
            "srt_sha256":snapshot["srt"]["sha256"],"ass_sha256":snapshot["ass"]["sha256"],
            "selected_sha256":sha_file(directory/"selected-contract.json"),
            "checkpoint_sha256":sha_file(checkpoint),"replay_sha256":sha_file(directory/"replay.json")}


class SingleAttempt(BoundClient):
    """The campaign has no physical retry authorization, including length retry.

    This is a prospective inference-budget restriction, not a change to the
    production default. Record its requested/effective envelope explicitly.
    """
    def complete(self,**kwargs):
        retry=kwargs.pop("retry_max_tokens",None)
        if retry is not None:
            write_new(self.directory/f"retry-suppression-{self.calls+1:03d}.json",
                      {"requested_retry_max_tokens":retry,"effective":None,
                       "policy":"campaign_single_physical_attempt"})
        return super().complete(**kwargs)


def run(args):
    root=Path(args.root); private=root/"private"; public=root/"public"
    freeze=read(public/"freeze.json")
    plan=stable_read(private/"plan.json",freeze["plan_sha256"])
    require(args.authorize_budget==AUTH and plan["authorization"]==AUTH and plan["limits"]==LIMITS
            and plan["gates"]==GATES and freeze["gates"]==GATES and freeze["limits"]==LIMITS
            and plan["source"]==freeze["source"] and plan["source"]==source(args.head)
            and plan["controls_sha256"]==sha_file(HERE/"qualification-controls.json")
            and plan["keys_sha256"]==freeze["keys_sha256"]
            and plan["key_commitment_sha256"]==freeze["key_commitment_sha256"]==sha_file(HERE/"qualification-keys.json")
            and plan["natural_state"]==freeze["natural_state"]
            and (len(plan["natural"])==2 if plan["natural_state"]=="ADMITTED"
                 else not plan["natural"] and plan["natural_state"]=="UNAVAILABLE"),
            "Exact frozen campaign authorization")
    require(not (public/"campaign-intent.json").exists(),"Campaign already reserved; no replay")
    revalidate_inputs(plan)
    resources=load_model_resources()
    resource=resources.resolve("translation_review",require_local_paths=True)
    require(resource.adapter=="ninfer_qwen4" and resource.fingerprint()==FINGERPRINT,"Review resource drift")
    runtime=observe_runtime(resource,private/"runtime.json")
    require(runtime["identity"]==RUNTIME and runtime["declared_context_limit"]==262144,"Review runtime drift")
    acoustic=None
    # Retained historical acoustic receipts may be reused only if the exact
    # provider identity is reproduced. No new acoustic request is dispatched.
    try:
        acoustic=resources.resolve("asr",require_local_paths=True)
    except (ValueError,KeyError,FileNotFoundError):
        acoustic=None
    jobs=[("original",plan["original"],8,"original"),
          ("pools-control",plan["pools"],0,"synthetic"),
          ("pools-candidate",plan["pools"],8,"synthetic")]
    jobs.extend((c["label"],c,4,"synthetic") for c in plan["contexts"])
    for c in plan["natural"]:
        jobs.extend(((c["label"]+"-control",c,0,"natural"),
                     (c["label"]+"-candidate",c,4,"natural")))
    require(len(jobs)==(LIMITS["sessions"] if plan["natural"] else LIMITS["sessions"]-4)
            and len({x[0] for x in jobs})==len(jobs),"Campaign job inventory")
    write_new(public/"campaign-intent.json",{"plan_sha256":freeze["plan_sha256"],
              "source":args.head,"runtime_identity":RUNTIME,"budget":AUTH,
              "jobs":[x[0] for x in jobs],"state":"RESERVED_NO_REPLAY"})
    results=[]; ledger=Ledger(); error=None
    try:
        for label,cohort,limit,stratum in jobs:
            # No reference keys or historical selected English enter this loop.
            result=canonical_run(private,cohort,label,limit,stratum,resource,acoustic,runtime,ledger)
            results.append(result)
            write_new(public/(label+".json"),result)
    except BaseException as exc:
        error=type(exc).__name__
        raise
    finally:
        preserved=False
        try:
            revalidate_inputs(plan)
            preserved=True
        finally:
            write_new(public/"terminal.json",{"state":"CENTRAL_ASSESSMENT_REQUIRED" if
                error is None and preserved and not ledger.stopped and len(results)==len(jobs)
                and plan["natural_state"]=="ADMITTED"
                and all(r["state"]=="CENTRAL_ASSESSMENT_REQUIRED" for r in results)
                else "FAILED_OR_PARTIAL","error_type":error,"input_preserved":preserved,
                "natural_state":plan["natural_state"],"known_deferred":[r["label"] for r in results
                    if r["state"]=="KNOWN_DEFERRED_NONPASS"],
                "completed":[x["label"] for x in results],
                "uncompleted":[x[0] for x in jobs if x[0] not in {r["label"] for r in results}],
                "accounting":ledger.report(),"plan_sha256":freeze["plan_sha256"],
                "semantic_disposition":"CENTRAL_ASSESSMENT_REQUIRED"})


def pack(args):
    root=Path(args.root)
    private=root/"private"; public=root/"public"
    require(private.is_dir() and public.is_dir(),"Missing campaign evidence root")
    archive=root/"central-114-review.tar.gz"
    require(not archive.exists() and not (private/"manifest.json").exists(),"Immutable private packet")
    inventory=[]; total=0
    for path in sorted(private.rglob("*")):
        require(not path.is_symlink(),"Private evidence symlink")
        if path.is_dir():
            continue
        require(path.is_file() and path.stat().st_nlink==1,"Private evidence regular file")
        size=path.stat().st_size; total+=size
        require(total<=MAX_PRIVATE,"Private packet exceeds bounded size")
        inventory.append({"name":path.relative_to(private).as_posix(),"size":size,"sha256":sha_file(path)})
    write_new(private/"manifest.json",{"schema":"nemovox-114-private-packet/v1",
              "entries":inventory,"terminal":read(public/"terminal.json") if
              (public/"terminal.json").is_file() else {"state":"PREPARE_ONLY_OR_INTERRUPTED"}})
    with archive.open("xb") as file:
        os.fchmod(file.fileno(),0o600)
        with tarfile.open(fileobj=file,mode="w:gz") as out:
            for name in [x["name"] for x in inventory]+["manifest.json"]:
                path=private/name
                out.add(path,arcname=name,recursive=False)
    with tarfile.open(archive,"r:gz") as check:
        members=check.getmembers()
        require(len(members)==len(inventory)+1 and len({x.name for x in members})==len(members)
                and all(x.isfile() for x in members),"Private packet member integrity")
        for entry in inventory:
            raw=check.extractfile(entry["name"]).read()
            require(len(raw)==entry["size"] and sha(raw)==entry["sha256"],"Private packet payload integrity")
    write_new(public/"private-packet.json",{"bytes":archive.stat().st_size,"sha256":sha_file(archive),
        "manifest_sha256":sha_file(private/"manifest.json"),"members":len(inventory)+1,
        "payloads":len(inventory),"state":"PRIVATE_ATTACHMENT_REQUIRED"})


def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="action",required=True)
    p=sub.add_parser("prepare")
    for name in ("head","root","diagnostic","original-job","media","natural-inventory"):
        p.add_argument("--"+name,required=True)
    p=sub.add_parser("execute")
    for name in ("head","root","authorize-budget"):
        p.add_argument("--"+name,required=True)
    p=sub.add_parser("pack"); p.add_argument("--root",required=True)
    args=parser.parse_args()
    {"prepare":make_plan,"execute":run,"pack":pack}[args.action](args)


if __name__=="__main__":
    main()

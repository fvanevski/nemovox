"""#93 C2R matched multi-alternative pressure qualification; no activation.

Reuse authenticated C1 and unexposed primary geometry. Freeze the updated
runtime before both arms. B retains ordinary selection with an optional
compact side alternative; C is the bound, inference-free physical trial.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from contextlib import contextmanager
import io
import json
import math
import os
from pathlib import Path
import tarfile
import time
from unittest.mock import patch

from nvidia_transcribe import connected_units, presentation, pressure_conditioning as pc, pressure_delivery as pd
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.ninfer_native_contract import NInferAttemptJournal
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.render_receipt import rendered_artifact_paths
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.review_projection import replay_comparisons
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig, StageInference
from nvidia_transcribe.subtitles import SubtitleConfig, render_subtitles
from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances
from scripts import qualify_pressure_applicability as c1
from scripts import pressure_alternatives as pa
from scripts.qualify_practical_review import runtime_projection
from scripts.qualify_practical_review import (admitted, stable_read, private_dir, primary_rows,
    immutable, observe_runtime, require_campaign_runtime, lifecycle_projection, window)
from scripts.semantic_evidence import admit_source
from scripts.native_cost_receipt import cost_receipt
from scripts.reference_qc import read, require, sha_file, write_new, is_sha

SCHEMA="nemovox-c2r/v1"
FIXTURE_SCHEMA="nemovox-c2/v1"
PRIOR_C2_SHA="3c95233df2001a3c41e4b0ac13cd5260d9d7d8fd407984759ce2315e97e288ee"
PRIOR_C2_MANIFEST="90f6efd0827d483a78a670bb67679fad835539ab84a2212fdb3d1944b7c791e5"
RUNTIME_HEAD="10fed7e83b7c219f5c94af41de441cf2ad24c608"
RUNTIME_TREE="4c0b05f32e68018aaaca3229e6468b0f48402c8b"
EXPOSED_GROUPS={"zh-lock","ja-condition"}
FIXTURE=".handoff/issue-93/c2-fixtures.json"
B2R_SHA="67a78aec6d1223b97343de040d12fae1606060a82309fae92576a944d90dc2d3"
B2R_MANIFEST="b3cebc0bcc01dba700ae2a0b103506419d08e070969f2a85fcf75d7329e201c8"
LIMITS={"physical_per_arm":16,"physical_total":144,"work_per_arm":360000,
        "work_total":2200000,"native_wall_per_arm":420,"native_wall_total":2400,
        "elapsed_total":5400,"timeout_s":180,"verified_error_continuations":0,
        "max_natural_families":2,"max_natural_inventory":24,"max_natural_rows":600,
        "physical_preference_cpu_wall_per_recording":120}
SCREEN={"minimum_synthetic_eligible_groups":2,"minimum_synthetic_gain_groups":2,
        "minimum_gain_owners":2,"minimum_gain_cps_both_formats":pd.MIN_CPS_GAIN,
        "minimum_relative_gain_both_formats":pd.MIN_RELATIVE_GAIN,
        "protected_pressure_tolerance_cps":.5,"new_material_defects_max":0,
        "natural_minimum":0,"maximum_additional_native_stage_calls":0,
        "preference_requires_incremental_selected_gain_over_B":True,
        "source_truth_accepted":False,"qualification_class":"clamp_limited_singleton",
        "requires_compact_selected_incremental_gain":True,"ordinary_B_diagnostic_only":True}
ARMS=("A","B","C")


def source_identity(root,commit):
    result=admit_source(root,commit)
    root=Path(root).resolve()
    for m in (pc,pd,c1,pa):
        require(Path(m.__file__).resolve().is_relative_to(root),"Wrong qualification import")
    require(Path(__file__).resolve().is_relative_to(root/"scripts"),"Wrong runner import")
    return result


def prior_exposures(path):
    require(Path(path).stat().st_size==860228 and sha_file(path)==B2R_SHA,"B2R prior archive identity")
    with tarfile.open(path,"r:gz") as t:
        members=t.getmembers()
        require(len(members)==430 and all(m.isfile() for m in members)
                and len({m.name for m in members})==430,"B2R archive inventory")
        raw=t.extractfile("manifest.json").read()
        require(c1.sha(raw)==B2R_MANIFEST,"B2R manifest identity")
        manifest=json.loads(raw)
        require(len(manifest["members"])==429 and
                {x["path"] for x in manifest["members"]}|{"manifest.json"}==
                {m.name for m in members},"B2R manifest coverage")
        for m in manifest["members"]:
            data=t.extractfile(m["path"]).read()
            require(len(data)==m["bytes"] and c1.sha(data)==m["sha256"],"B2R payload commitment")
        prep=json.load(t.extractfile("prepared/preparation-plan.json"))
        plan=json.load(t.extractfile("prepared/plan.json"))
    exposures=deepcopy(prep["exposed"])
    for group in plan["groups"]:
        if group["cohort"]=="natural":
            exposures.append({k:group[k] for k in ("parent_media_sha256","family_sha256")}
                             |{"evidence_sha256":B2R_SHA})
    require(len(exposures)>=16 and all(is_sha(x[k]) for x in exposures
            for k in ("parent_media_sha256","family_sha256","evidence_sha256")),"Prior exposure inventory")
    return exposures


def authored(root):
    doc=read(Path(root)/FIXTURE)
    require(doc["schema"]==FIXTURE_SCHEMA and len(doc["groups"])==12,"Authored fixture schema")
    for g in doc["groups"]:
        rows=[];checks=[]
        for i,(speaker,start,end,source,mt,criteria) in enumerate(g["rows"]):
            require(0<=start<end and source and mt and criteria,"Authored occurrence")
            rows.append({"id":"event-%05d"%i,"source_text":source,"source_start":start,"source_end":end,
                "speaker_id":speaker,"machine_translated_text":mt,"translated_text":mt,
                "timestamp_provenance":{"backend":"moss_events","native_event_index":i,"timing_status":"authored_fixture"}})
            checks.append(criteria)
        if g.get("joint"):
            spec=g["joint"];chunk=[rows[i] for i in spec["indices"]]
            candidate={**connected_units.request_record(chunk,[]),"joint_mt":spec["joint_mt"],"joint_input_tokens":20}
            for row in chunk:row["translation_unit_candidate"]=deepcopy(candidate)
        source={"fingerprint_sha256":digest(["authored_geometry",g["id"]]),
                "content_sha256":digest(["authored_source",g["id"]]),"duration_s":12.}
        contract={"source":source,"source_language":g["language"],"target_language":"en",
                  "translation":{"backend":"specialist"},"utterances":rows}
        # Authored geometry only; no assertion of observed visual or acoustic
        # content. Actual libass measurement and rendered bytes are mandatory.
        obs={"schema":presentation.SCHEMA,"media_fingerprint_sha256":source["fingerprint_sha256"],
             "media_content_sha256":source["content_sha256"],"duration_s":12.,"frame_size":[1920,1080],
             "active_picture":[0.,0.,1.,1.],"samples":[],"known_scene_boundaries_s":[],
             "status":"authored_geometry","caption_status":"unknown"}
        labels={}
        for group in connected_units.groups(rows):
            uid=":".join(connected_units.uid(rows[i]) for i in group)
            labels[g["id"]+":"+uid]={"gradable":True,
                 "protected":g["family"].startswith("protected") or all(i>0 for i in group),
                 "checks":[c for i in group for c in checks[i]]}
        yield g["id"],g["family"],contract,obs,list(range(len(rows))),labels


def cfg():
    return SubtitleConfig()  # actual ordinary auto layout, dwell and line policies


def native_cfg():
    return TranslationReviewConfig(profile="balanced",style="natural",batch_size=12,max_tokens=8192,
        max_evidence_requests_per_batch=0,semantic_processing=SemanticProcessingConfig(
            proposal=StageInference("xhigh",2048,8192),comparison=StageInference("xhigh",1024,8192)))


def capture_primary(contract,obs,directory):
    """One canonical scratch preview, old/new opportunity map on same render."""
    capture={};original=pc.render_subtitles
    def observer(c,**kw):
        result=original(c,**kw)
        if result.get("no_renderable_dialogue") or result["presentation"].get("status")=="measurement_unavailable":
            capture.update(state="unavailable")
            return result
        files={fmt:Path(result["outputs"][fmt]).read_bytes() for fmt in ("ass","srt")}
        meta={"files":result["outputs"],"subtitles":result["stats"],"cue_lineage":result["cue_lineage"],
              "srt_cue_lineage":result["srt_cue_lineage"]}
        actual=pd.physical_snapshot(c,meta,files)
        for fmt,blob in files.items():
            with (directory/("primary."+fmt)).open("xb") as handle:
                handle.write(blob)
        write_new(directory/"primary-render.json",meta)
        # Verify both maps against the same actual rendered physical allocation.
        old=pc.from_render(c["utterances"],result,cfg())
        expanded=pc.from_render(c["utterances"],result,cfg(),permit_next_clamp=True)
        capture.update(state="rendered",old_budgets=old,expanded_budgets=expanded,physical=actual,
                       presentation=result["presentation"],schedule=result.get("schedule_aware_dwell"),
                       lineage={"ass":result["cue_lineage"],"srt":result["srt_cue_lineage"]})
        return result
    with patch.object(pc,"render_subtitles",observer):
        budgets=pc.preview(contract,contract["utterances"],cfg(),obs,permit_next_clamp=True)
    require(budgets==capture.get("expanded_budgets",{}),"Primary preview map mismatch")
    rows={connected_units.uid(r):r for r in contract["utterances"]}
    # Initial class is specifically the newly admitted measured clamp, not
    # an implicit promotion of the earlier ordinary M15 opt-in class.
    clamp_only=set(budgets)-set(capture.get("old_budgets",{}))
    admitted_budgets={k:v for k,v in budgets.items() if k in clamp_only and pc.qualification_eligible(rows[k],v)}
    pc.validate(contract["utterances"],admitted_budgets)
    return {"state":capture.get("state","early_bypass"),"capture":capture,
            "budgets":admitted_budgets,"stratum_excluded":sorted(set(budgets)-set(admitted_budgets)),
            "clamp_only":sorted(clamp_only),
            "primary_render_sha256":sha_file(directory/"primary-render.json") if capture.get("state")=="rendered" else None}


def natural_window(rows,budgets):
    """Applicability enrichment before outcomes, complete owner window only."""
    groups=connected_units.groups(rows);ranked=[]
    for a in range(len(groups)):
        indices=[]
        for group in groups[a:]:
            if len(indices)+len(group)>12:
                break
            indices.extend(group)
            if len(indices)>=6 and all(connected_units.interval(rows[i]) is not None for i in indices):
                n=sum(connected_units.uid(rows[i]) in budgets for i in indices)
                ranked.append((-n,abs(indices[0]+indices[-1]-(len(rows)-1)),-len(indices),tuple(indices)))
    require(ranked,"No complete timed natural window")
    return list(min(ranked)[-1])


def natural_inputs(inventory,prior):
    require(inventory["schema"]==SCHEMA and inventory["exposure_inventory_complete"] is True
            and isinstance(inventory["scope"],str) and inventory["scope"].strip()
            and len(inventory["inputs"])<=LIMITS["max_natural_inventory"],"Inventory scope")
    exposures=inventory["exposed"]
    require(all(is_sha(x[k]) for x in exposures for k in ("parent_media_sha256","family_sha256","evidence_sha256"))
            and all(x in exposures for x in prior),"Prior exposures omitted")
    known_parents={x["parent_media_sha256"] for x in exposures}
    known_families={x["family_sha256"] for x in exposures}
    rejected=[];selected=[];used=set()
    # Retained-only supplemental route: no new ASR/MT preparation campaign.
    for lang in ("zh","ja"):
        options=sorted((x for x in inventory["inputs"] if x.get("language")==lang),
                       key=lambda x:(x.get("family_sha256",""),x.get("parent_media_sha256","")))
        for item in options:
            try:
                require(item.get("input_kind")=="retained" and item.get("reference_exposed") is False
                    and item.get("candidate_exposed") is False and item.get("reference_conditioned") is False,
                    "Not novel retained primary")
                parent,family=item["parent_media_sha256"],item["family_sha256"]
                require(is_sha(parent) and is_sha(family) and parent not in known_parents
                    and family not in known_families and family not in used,"Exposed or duplicate family")
                proof=stable_read(item["lineage_evidence"],item["lineage_evidence_sha256"])
                require(Path(item["lineage_evidence"]).stat().st_size<=16384
                    and set(proof)=={"parent_media_sha256","family_sha256","language","family_basis","exposure_basis"}
                    and proof["parent_media_sha256"]==parent and proof["family_sha256"]==family
                    and proof["language"]==lang and all(isinstance(proof[k],str) and proof[k].strip()
                    for k in ("family_basis","exposure_basis")),"Lineage proof")
                contract,mt=admitted(item)
                require((contract.get("translation_review") or {}).get("status")=="disabled"
                    and len(contract["utterances"])<=LIMITS["max_natural_rows"],"Not bounded unreviewed primary")
                obs=stable_read(item["presentation"],item["presentation_sha256"])
                presentation.admit_observations(obs,contract["source"])
                selected.append((item,contract,obs,digest(mt),proof))
                used.add(family)
                break
            except (ValueError,KeyError,TypeError,OSError) as exc:
                rejected.append({"parent_media_sha256":item.get("parent_media_sha256"),
                                 "family_sha256":item.get("family_sha256"),"error_type":type(exc).__name__})
    return selected,rejected


def historical_commitments(root,old):
    root=Path(root)
    require(root.name==old["job"],"Historical job identity")
    meta=c1.read_owned(root,"output/subtitles.metadata.json")
    require(c1.sha(meta)==old["metadata_sha256"],"Historical metadata identity")
    raw=c1.read_owned(root,"output/translated.contract.json")
    require(c1.sha(raw)==old["contract_sha256"],"Historical contract identity")
    result={"metadata":c1.sha(meta),"contract":c1.sha(raw)}
    if old["presentation_sha256"]:
        obs=c1.read_owned(root,"output/presentation.observations.json")
        require(c1.sha(obs)==old["presentation_sha256"],"Historical presentation identity")
        result["presentation"]=c1.sha(obs)
    physical=rendered_artifact_paths(root/"output",c1.parse_document(meta))
    expected={"ass":"16400ad0784a30ef16a5cd064d59184291898f2aa74447869affa8a52c8cd3cc",
              "srt":"99e4e0481294bc2fc09742ce92ceb955d07e20248c61f82032ca64bd700391e4"}
    for fmt,sha in expected.items():
        require(fmt in physical and sha_file(physical[fmt])==sha,"Historical physical identity")
        result[fmt]=sha
    return result


def prior_c2(path):
    require(Path(path).stat().st_size==112732 and sha_file(path)==PRIOR_C2_SHA,"Original C2 archive identity")
    with tarfile.open(path,"r:gz") as tar:
        members=tar.getmembers()
        require(len(members)==122 and all(m.isfile() for m in members)
                and len({m.name for m in members})==122,"Original C2 members")
        data={m.name:tar.extractfile(m).read() for m in members}
    require(c1.sha(data["manifest.json"])==PRIOR_C2_MANIFEST,"Original C2 manifest")
    manifest=json.loads(data["manifest.json"])
    require({m["path"] for m in manifest["members"]}|{"manifest.json"}==set(data)
            and all(len(data[m["path"]])==m["bytes"] and c1.sha(data[m["path"]])==m["sha256"]
                    for m in manifest["members"]),"Original C2 payload")
    plan=json.loads(data["prepared/plan.json"])
    require(c1.sha(data["prepared/plan.json"])=="12c4f922390e46bb5e1aaa84367a2f8ea293184af6006f006acdefe967539cd9"
            and plan["schema"]==FIXTURE_SCHEMA
            and plan["source"]["commit"]=="96f953e7f3d1184af5aab834b523d9f573be35ac","Original plan identity")
    return data,plan


def copy_committed(path,blob):
    with Path(path).open("xb") as out:
        out.write(blob)


def prepare(args):
    source=source_identity(args.root,args.commit)
    root=private_dir(args.output)
    prior,old=prior_c2(args.prior_c2)
    # Original C1 accepted. Only authenticate original historical files, no render.
    c1old=c1.prior_projection(args.c1_archive)
    historical=historical_commitments(args.historical,c1old)
    c1_result=json.loads(prior["prepared/c1-applicability.json"])
    require(c1_result["status"]=="completed" and c1_result["historical_commitments"]==historical,
            "Accepted C1 evidence identity")
    copy_committed(root/"c1-applicability.json",prior["prepared/c1-applicability.json"])
    inventory=json.loads(prior["prepared/inventory.json"])
    require(not inventory["inputs"] and all(g["cohort"]=="synthetic" for g in old["groups"]),
            "C2R uses fixed synthetic cohort only")
    copy_committed(root/"inventory.json",prior["prepared/inventory.json"])
    require(sha_file(Path(args.root)/FIXTURE)==old["fixture_sha256"]
            and digest(asdict(cfg()))==digest(old["renderer"])
            and digest(asdict(native_cfg()))==old["native_controls_sha256"],"Fixture/renderer/control drift")
    require(sha_file(args.registry)==args.registry_sha256,"Registry identity")
    resource=load_model_resources(args.registry).resolve("translation_review",require_local_paths=True)
    require(resource.adapter=="ninfer_qwen4","Wrong reasoning resource")
    runtime=observe_runtime(resource,root/"runtime-observation.json")
    observed=runtime.get("observed_source") or {}
    require(observed.get("commit")==RUNTIME_HEAD and observed.get("tree")==RUNTIME_TREE
            and observed.get("tracked_diff_sha256")=="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "Updated runtime source identity not admitted")
    require(sha_file(args.registry)==args.registry_sha256,"Registry drift")
    require(runtime["files"]["checkpoint"]==old["runtime"]["files"]["checkpoint"]
            and runtime["policy"]==old["runtime"]["policy"]
            and runtime["declared_context_limit"]==old["runtime"]["declared_context_limit"],
            "Unapproved model/binding change")
    originals=Path(args.prior_prepared)
    require(sha_file(originals/"plan.json")==c1.sha(prior["prepared/plan.json"]),"Prior host plan identity")
    old_packet=json.loads(prior["prepared/source-packet.json"])
    require(c1.sha(prior["prepared/source-packet.json"])==old["source_packet_sha256"],"Prior source packet")
    authored_by_id={gid:(c,obs,indices,labels) for gid,_,c,obs,indices,labels in authored(args.root)}
    groups=[];packet={};labels={}
    for g in old["groups"]:
        gid=g["id"]
        if gid in EXPOSED_GROUPS:continue
        d=private_dir(root/gid)
        c,obs,indices,keys=authored_by_id[gid]
        raw=(originals/gid/"contract.json").read_bytes()
        require(c1.sha(raw)==g["contract_sha256"] and json.loads(raw)=={**c,"utterances":primary_rows(c)},
                "Prior host contract identity")
        copy_committed(d/"contract.json",raw)
        for name in ("presentation.json","primary.json","primary-render.json","primary.ass","primary.srt"):
            copy_committed(d/name,prior["prepared/"+gid+"/"+name])
        require(sha_file(d/"presentation.json")==g["presentation_sha256"] and read(d/"presentation.json")==obs
                and sha_file(d/"primary.json")==g["primary_sha256"],"Prior prepared identity")
        preview=read(d/"primary.json")
        require(preview["state"]=="rendered" and sha_file(d/"primary-render.json")==preview["primary_render_sha256"],
                "Prior primary render identity")
        require(all(sha_file(d/("primary."+fmt))==v["sha256"]
                    for fmt,v in preview["capture"]["physical"].items()),"Prior physical bytes")
        require(g["indices"]==indices and keys==old_packet["groups"][gid]["synthetic_criteria"],
                "Authored owner/criteria identity")
        require(g["budgets"]==preview["budgets"],"Prior measured budget identity")
        pc.validate(primary_rows(c),g["budgets"])
        groups.append(deepcopy(g));packet[gid]=old_packet["groups"][gid];labels.update(keys)
    require(len(groups)==10 and len(labels)==29 and set(authored_by_id)-{g["id"] for g in groups}==EXPOSED_GROUPS,
            "Untouched scored cohort identity")
    write_new(root/"source-packet.json",{"schema":SCHEMA,"groups":packet,"authored_labels":labels,
                                        "source_truth_accepted":False})
    eligible=sum(bool(g["budgets"]) for g in groups)
    bypass=sum(not g["budgets"] and g["family"].startswith("protected") for g in groups)
    plan={"schema":SCHEMA,"source":source,"fixture_sha256":old["fixture_sha256"],
          "source_packet_sha256":sha_file(root/"source-packet.json"),
          "inventory_sha256":old["inventory_sha256"],"inventory_copy_sha256":sha_file(root/"inventory.json"),
          "c1_sha256":sha_file(root/"c1-applicability.json"),
          "historical":{"path":str(Path(args.historical).resolve()),"commitments":historical},
          "registry_sha256":args.registry_sha256,"runtime":runtime,"resource_binding":resource.fingerprint(),
          "limits":LIMITS,"screen":SCREEN,"renderer":asdict(cfg()),
          "native_controls_sha256":digest(asdict(native_cfg())),"groups":groups,
          "order":{g["id"]:(["A","B"] if i%2==0 else ["B","A"]) for i,g in enumerate(groups)},
          "eligible_synthetic_groups":eligible,"protected_bypass_groups":bypass,
          "ready_for_inference":eligible>=SCREEN["minimum_synthetic_eligible_groups"] and bypass>0,
          "natural_preparation":"none_reuse_original_inventory",
          "prior_c2":{"path":str(Path(args.prior_c2).resolve()),"sha256":PRIOR_C2_SHA,
                      "plan_sha256":c1.sha(prior["prepared/plan.json"]),"excluded_exposed_groups":sorted(EXPOSED_GROUPS),
                      "prior_prepared":str(originals.resolve()),"old_runtime":old["runtime"],
                      "changed_runtime_components":[k for k in runtime if runtime[k]!=old["runtime"].get(k)]},
          "prior_archive":{"c1":str(Path(args.c1_archive).resolve())}}
    write_new(root/"plan.json",plan)


def plan_inputs(args):
    plan=stable_read(args.plan,args.plan_sha256);root=Path(args.plan).parent
    require(plan["schema"]==SCHEMA and plan["limits"]==LIMITS and plan["screen"]==SCREEN
            and digest(plan["renderer"])==digest(asdict(cfg()))
            and plan["native_controls_sha256"]==digest(asdict(native_cfg())),"Frozen plan contract")
    require(sha_file(root/"source-packet.json")==plan["source_packet_sha256"]
            and sha_file(root/"inventory.json")==plan["inventory_copy_sha256"]
            and sha_file(root/"c1-applicability.json")==plan["c1_sha256"],"Frozen preparation drift")
    prior,old=prior_c2(plan["prior_c2"]["path"])
    require(plan["groups"]==[g for g in old["groups"] if g["id"] not in EXPOSED_GROUPS]
            and plan["prior_c2"]["plan_sha256"]==c1.sha(prior["prepared/plan.json"]),"Scored cohort drift")
    packet=read(root/"source-packet.json")
    labels=stable_read(args.source_labels,args.source_labels_sha256)
    require(labels["schema"]==SCHEMA and labels["source_packet_sha256"]==plan["source_packet_sha256"]
            and labels["before_any_inference"] is True and isinstance(labels["assessor"],str)
            and labels["assessor"].strip(),"Source label binding")
    keys={g["id"]+":"+":".join(ids) for g in plan["groups"] for ids in g["owners"]}
    require(set(labels["owners"])==keys,"Source criteria coverage")
    for key,val in labels["owners"].items():
        require(set(val)=={"gradable","protected","checks"} and type(val["gradable"]) is bool
            and type(val["protected"]) is bool and isinstance(val["checks"],list) and len(val["checks"])<=12
            and all(isinstance(c,str) and 0<len(c)<=1200 for c in val["checks"])
            and len(set(val["checks"]))==len(val["checks"]) and (not val["gradable"] or val["checks"]),
            "Invalid frozen criteria")
        if key in packet["authored_labels"]:require(val==packet["authored_labels"][key],"Authored criteria changed")
    return plan,root,packet,labels


class Ledger:
    def __init__(self):
        self.calls=0;self.work=0;self.wall=0.;self.started=time.monotonic();self.identities=set();self.stopped=False
        self.unknown_work_attempts=0;self.native_failures=0
    def record(self):
        return {"physical":self.calls,"work_tokens":self.work,"native_wall_s":self.wall,
                "elapsed_s":time.monotonic()-self.started,"settled":len(self.identities),"stopped":self.stopped,
                "unknown_work_attempts":self.unknown_work_attempts,"native_failures":self.native_failures,
                "cost_scope":"known_positive_terminal_work_and_available_failed_native_wall"}


class Bounded:
    """One physical reservation, exact semantic request and terminal, no replay."""
    def __init__(self,client,root,total):
        self.client=client;self.root=root;self.total=total
        self.calls=0;self.work=0;self.wall=0.;self.receipts=[]
    def __getattr__(self,name):return getattr(self.client,name)
    def complete(self,**kw):
        if (self.total.stopped or kw.get("retry_max_tokens") is not None
            or self.calls>=LIMITS["physical_per_arm"] or self.total.calls>=LIMITS["physical_total"]
            or self.work>=LIMITS["work_per_arm"] or self.total.work>=LIMITS["work_total"]
            or self.wall>=LIMITS["native_wall_per_arm"] or self.total.wall>=LIMITS["native_wall_total"]
            or time.monotonic()-self.total.started>=LIMITS["elapsed_total"]):
            self.total.stopped=True
            raise RuntimeError("Qualification ceiling or prior native error")
        self.calls+=1;self.total.calls+=1
        p=self.root/("call-%02d"%self.calls)
        write_new(p.with_suffix(".intent.json"),{"reservation":1,"kwargs":kw,"request_sha256":digest(kw)})
        try:
            reply=self.client.complete(**kw)
            attempts=reply["_client_request_diagnostics"]["completion_attempts"]
            require(len(attempts)==1,"Native physical reservation mismatch")
            a=cost_receipt(attempts[0]);ident=(a["session_id"],a["native_request_id"])
            require(ident not in self.total.identities,"Duplicate native terminal")
            work=a["uncached_prompt_tokens"]+a["output_tokens"];wall=a["wall_s"]
            require(type(work) is int and work>=0 and type(wall) in (int,float)
                    and math.isfinite(wall) and wall>=0,"Native cost")
            self.total.identities.add(ident);self.receipts.append(a)
            self.work+=work;self.total.work+=work;self.wall+=wall;self.total.wall+=wall
            choices=[{"finish_reason":c["finish_reason"],
                      "message":{"role":c["message"]["role"],"content":c["message"]["content"]}}
                     for c in reply["choices"]]
            write_new(p.with_suffix(".terminal.json"),{"attempt":a,"choices":choices,
                        "semantic_response_sha256":digest(choices),"full_response_private_host_only":True})
            return reply
        except BaseException as exc:
            self.total.stopped=True;self.total.native_failures+=1
            if len(self.receipts)<self.calls:self.total.unknown_work_attempts+=1
            record={"status":"native_or_accounting_failure_no_replay","error_type":type(exc).__name__}
            receipt=getattr(exc,"receipt",None)
            if isinstance(receipt,dict):
                # Keep known native failure scalars without inventing work.
                record["verified_failure_scalar"]={k:receipt[k] for k in (
                    "session_id","native_request_id","engine_request_id","wall_s","request_sha256",
                    "native_log_sha256","response_id","stop_reason") if k in receipt}
                record["work_tokens"]=None
                wall=receipt.get("wall_s")
                if len(self.receipts)<self.calls and type(wall) in (int,float) and math.isfinite(wall) and wall>=0:
                    self.wall+=wall;self.total.wall+=wall
            write_new(p.with_suffix(".failure.json"),record)
            raise
    def record(self):
        return {"physical":self.calls,"work_tokens":self.work,"native_wall_s":self.wall,
                "attempts":self.receipts}


def render(directory,contract,obs):
    # Actual canonical render plus JSON boundary. No inference, no fixture
    # mutation. Physical bytes, not estimated dwell, establish the outcome.
    connected_units.validate_selected_units(contract["utterances"],require_complete=True)
    result=render_subtitles(contract,output_dir=directory,episode_stem="qualification",
                           config=cfg(),formats=("srt","ass"),presentation_observations=obs)
    require(not result["no_renderable_dialogue"] and result["presentation"].get("status")!="measurement_unavailable",
            "Physical delivery unavailable")
    files={fmt:Path(result["outputs"][fmt]).read_bytes() for fmt in ("ass","srt")}
    metadata={"files":{fmt:Path(v).name for fmt,v in result["outputs"].items()},
        "subtitles":result["stats"],"cue_lineage":result["cue_lineage"],"srt_cue_lineage":result["srt_cue_lineage"],
        "presentation":result["presentation"],"adaptive_admission":result["adaptive_admission"],
        "schedule_aware_dwell":result.get("schedule_aware_dwell")}
    snap=pd.physical_snapshot(contract,metadata,files)
    write_new(directory/"render.json",metadata);write_new(directory/"physical.json",snap)
    return snap


def row_projection(row):
    fields=("id","utterance_id","source_text","source_start","source_end","speaker_id","global_speaker_id",
            "machine_translated_text","translated_text","translation_reviewed_text","translation_review_status",
            "translation_review_reason","translation_comparative_review","translation_review_rejection_reason",
            "translation_review_batch_sha256","translation_review_proposal_request_sha256",
            "translation_review_comparison_request_sha256","translation_review_passage",
            "translation_review_polarity_nomination","translation_review_uncertainty_nomination",
            "timestamp_provenance","translation_unit","pressure_preference_trial")
    return {k:row[k] for k in fields if k in row}


def projected_decisions(replay):
    return [{k:d[k] for k in ("owner","atomic","request_sha256","response_sha256","replayed_choice",
                "findings","reason","allocation")} for d in replay["decisions"]]


@contextmanager
def admitted_runtime(life,resource,runtime,root,total,*,reobserve=True):
    # One initial admission and at most one re-observation, only before any
    # acquisition or native reservation and only after clean context exit.
    for i in ((1,2) if reobserve else (1,)):
        with managed_text_client(life,resource,timeout_s=LIMITS["timeout_s"],reasoning_effort="xhigh",
                                 recover_verified_errors=False) as client:
            observed=runtime_projection(client.qwen_snapshot)
            changed=[k for k in runtime if runtime[k]!=observed.get(k)]
            write_new(root/("runtime-admission-%d.json"%i),{
                "frozen":runtime,"observed":observed,"changed_components":changed,
                "acquired":False,"physical_before_admission":total.calls})
            if not changed:
                require_campaign_runtime(client,runtime)
                yield client
                return
        require(not life.selected_stages,"Unexpected owned acquisition during admission")
    total.stopped=True
    raise ValueError("Frozen campaign runtime drift after bounded pre-acquisition re-observation")


def replay_extended(root,adapter,budget):
    class Retained:
        calls=0
        def complete(self,**wire):
            self.calls+=1
            intent=read(root/("call-%02d.intent.json"%self.calls))
            require(wire==intent["kwargs"] and digest(wire)==intent["request_sha256"],"Retained physical wire mismatch")
            terminal=read(root/("call-%02d.terminal.json"%self.calls))
            require(digest(terminal["choices"])==terminal["semantic_response_sha256"],"Retained terminal mismatch")
            return {"choices":terminal["choices"]}
    transport=Retained()
    def check(call,proof):
        require(proof==adapter.projections[call],"Retained projection replay mismatch")
    replay=pa.AlternativeClient(transport,adapter.budgets,check)
    for i in range(1,budget.calls+1):
        intent=read(root/("call-%02d.intent.json"%i))
        kwargs=adapter.projections[i]["ordinary_kwargs"] if i in adapter.projections else intent["kwargs"]
        replay.complete(**kwargs)
    require(replay.candidates==adapter.candidates and replay.assessments==adapter.assessments
            and replay.projections==adapter.projections,"Retained side admission replay mismatch")


def ordinary(directory,g,c,obs,arm,resource,runtime,total,*,strict_runtime=False):
    root=private_dir(directory/arm);rows=primary_rows(c);targets={uid for ids in g["owners"] for uid in ids}
    budgets=g["budgets"] if arm=="B" else {}
    require(arm=="A" or budgets,"No-signal B dispatch")
    life=ModelLifecycle();budget=None;adapter=None;cp=root/"checkpoint.json";kwargs={}
    try:
        with admitted_runtime(life,resource,runtime,root,total,reobserve=not strict_runtime) as client:
            identity=client.execution_fingerprint;receipt=client.execution_receipt
            budget=Bounded(client,root,total)
            if budgets:
                adapter=pa.AlternativeClient(budget,budgets,lambda call,proof:write_new(root/("call-%02d.projection.json"%call),proof))
            out,report=review_translated_utterances(deepcopy(rows),source_language=g["language"],config=native_cfg(),
                text_client=adapter if adapter is not None else budget,checkpoint_path=cp,resume=False,target_utterance_ids=targets,
                recording_media_sha256=c["source"]["content_sha256"],**kwargs)
    except BaseException as exc:
        total.stopped=True
        write_new(root/"arm-failure.json",{"error_type":type(exc).__name__,"error_sha256":c1.sha(str(exc).encode()),
            "native_reservations":budget.calls if budget is not None else 0,
            "owned_stages":len(life.selected_stages)})
        raise
    finally:
        write_new(root/"lifecycle.json",lifecycle_projection(life.selected_stages))
        if budget is not None:write_new(root/"cost.json",budget.record())
    NInferAttemptJournal(cp).check_clear()
    require(budget is not None and not total.stopped and len(budget.receipts)==budget.calls
            and len(life.selected_stages)==1 and life.selected_stages[0].get("gpu_restored") is True
            and life.selected_stages[0].get("stage_completed") is True,"Native settlement and release")
    require([cost_receipt(x) for x in report["native_attempts"]]==budget.receipts,"Application accounting mismatch")
    require(not report.get("native_verified_errors") and not report.get("supplementary_evidence")
            and all(x["stage"] in ("proposal","proposal_recovery","comparison","comparison_recovery")
                    for x in report["native_attempts"]),"Unexpected additional native stage or acquisition")
    require(budget.work<=LIMITS["work_per_arm"] and budget.wall<=LIMITS["native_wall_per_arm"]
            and total.work<=LIMITS["work_total"] and total.wall<=LIMITS["native_wall_total"]
            and time.monotonic()-total.started<=LIMITS["elapsed_total"],"Measured ceiling overshoot")
    require(len(out)==len(rows) and all(immutable(a)==immutable(b) for a,b in zip(rows,out,strict=True))
            and all(a==b for a,b in zip(rows,out,strict=True) if connected_units.uid(a) not in targets),
            "Source, MT or unowned row mutation")
    # A settled invalid ordinary cell is retained, not promoted or regenerated.
    if report["status"]!="completed" or report["errors"]:
        result={"status":"incomplete_application","review_status":report["status"],
                "error_count":len(report["errors"]),"cost":budget.record()}
        write_new(root/"result.json",result)
        return None,result
    result_contract={**c,"utterances":out,"translation_review":report}
    cp_sha=sha_file(cp)
    checkpoint=read(cp)
    replay=projected_decisions(replay_comparisons(result_contract,checkpoint))
    # Authenticate exact admitted request/response against retained native wire.
    # Full checkpoint remains host-only; private archive gets semantic wire and
    # replayed owner allocations, not raw thinking or raw runtime logs.
    if adapter is not None:
        replay_extended(root,adapter,budget)
    joined={}
    for wrapped in checkpoint["records"].values():
        record=wrapped["record"]
        require(digest(record)==wrapped["sha256"],"Progress commitment")
        for key,request in record["requests"].items():
            require(digest(request)==key,"Progress request commitment")
            matches=[]
            for i in range(1,budget.calls+1):
                intent=read(root/("call-%02d.intent.json"%i));terminal=read(root/("call-%02d.terminal.json"%i))
                semantic=[{"finish_reason":x["finish_reason"],"message":{"role":x["message"]["role"],
                          "content":x["message"]["content"]}} for x in request["response"]]
                proof=adapter.projections.get(i) if adapter is not None else None
                kwargs_ordinary=proof["ordinary_kwargs"] if proof else intent["kwargs"]
                choices_ordinary=proof["projected_choices"] if proof else terminal["choices"]
                if (kwargs_ordinary["messages"]==request["messages"]
                    and kwargs_ordinary["response_format"]["schema"]==request["schema"]
                    and semantic==choices_ordinary):
                    matches.append(i)
            require(len(matches)==1,"Checkpoint request/actual native terminal or verified projection join")
            joined[key]=matches[0]
    class NoInference:
        execution_fingerprint=identity
        execution_receipt=receipt
        def complete(self,**kw):raise AssertionError("Offline continuation attempted inference")
    again,rep=review_translated_utterances(deepcopy(rows),source_language=g["language"],config=native_cfg(),
        text_client=NoInference(),checkpoint_path=cp,resume=True,target_utterance_ids=targets,
        recording_media_sha256=c["source"]["content_sha256"],**kwargs)
    require(again==out and rep["api_calls"]==0 and sha_file(cp)==cp_sha,"Zero-call continuation mismatch")
    side={}
    if adapter is not None:
        by={connected_units.uid(row):row for row in out}
        for uid,candidate in adapter.candidates.items():
            row=by[uid]
            assessment=adapter.assessments.get(uid)
            # Bind side record to the ACTUALLY admitted ordinary proposal and
            # comparison; a recovery, invalid owner or stale candidate cannot
            # borrow an optional assessment from a different request.
            if (joined.get(row.get("translation_review_proposal_request_sha256"))!=candidate["proposal_call"]
                    or row.get("translation_reviewed_text")!=candidate["ordinary"]):
                continue
            entry={"candidate":candidate,"assessment":None}
            if (assessment and joined.get(row.get("translation_review_comparison_request_sha256"))==assessment["comparison_call"]
                    and assessment["target"]["primary"]==row["machine_translated_text"]
                    and assessment["target"]["ordinary"]==candidate["ordinary"]
                    and assessment["target"]["compact"]==candidate["compact"]
                    and assessment["target"]["source_text"]==row["source_text"]):
                entry["assessment"]=assessment
            side[uid]=entry
    render_started=time.monotonic()
    snap=render(root,result_contract,obs)
    render_wall=time.monotonic()-render_started
    write_new(root/"selected.json",result_contract) # host-only full original result
    result={"status":"complete","rows":[row_projection(row) for row in out],"physical":snap,
            "comparison":replay,"side_alternatives":side,"ordinary_wire_projection":adapter is not None,
            "checkpoint_sha256":cp_sha,"selected_sha256":sha_file(root/"selected.json"),
            "zero_call_continuation":True,"cost":budget.record(),"cpu_render_wall_s":render_wall,
            "ordinary_request_bindings":[{"request_sha256":k,"stage":req["stage"],
                "message_sha256":digest(req["messages"]),"schema_sha256":digest(req["schema"]),
                "response_sha256":digest(req["response"])}
                for wrapped in checkpoint["records"].values() for k,req in wrapped["record"]["requests"].items()]}
    write_new(root/"result.json",result)
    return result_contract,result


def side_trial(row,decision,budget,side,variant):
    uid=connected_units.uid(row)
    value=side.get("assessment")
    if not value or not pc.qualification_eligible(row,budget):
        return None
    candidate=side["candidate"]
    if (decision is None or decision.get("atomic") is not False
            or decision.get("owner")!=uid or len(decision.get("allocation",[]))!=1
            or decision.get("request_sha256")!=row.get("translation_review_comparison_request_sha256")
            or row.get("translation_review_status") not in ("corrected","review_rejected_comparative_preserved_machine_translation")
            or (row.get("translation_unit") or {}).get("selection")!="independent"
            or (row.get("translation_unit") or {}).get("constituents")!=[connected_units.observation(row)]
            or row.get("translation_review_polarity_nomination")
            or row.get("translation_review_uncertainty_nomination")
            or row.get("translation_review_rejection_reason")
            or row.get("translation_review_budget_limited")
            or row.get("translation_review_evidence")
            or row.get("translation_review_passage")
            or not pa.positively_supported(value["value"],variant)):
        return None
    allocation=decision["allocation"][0]
    if (allocation["id"]!=uid or allocation["primary"]!=row["machine_translated_text"]
            or allocation["proposal"]!=candidate["ordinary"] or allocation["selected"]!=row["translated_text"]
            or value["target"]["primary"]!=allocation["primary"] or value["target"]["ordinary"]!=allocation["proposal"]
            or value["target"]["compact"]!=candidate["compact"]
            or value["target"]["source_text"]!=row["source_text"]
            or decision["replayed_choice"] not in ("original","proposal")
            or allocation["selected"]!=allocation["primary" if decision["replayed_choice"]=="original" else "proposal"]):

        return None
    if variant=="ordinary" and any(f["dimension"]=="meaning" and f.get("materiality","consequential")!="minor"
                                   and f["proposal"]!="supported" for f in decision["findings"]):
        return None
    text=candidate[variant]
    if text in (row["translated_text"],row["machine_translated_text"]):
        return None
    if not pa.compatible_shared_findings(value["value"],decision["findings"]):
        return None
    from nvidia_transcribe.translation_review import _bad_joined_direction,_unsupported_polarity_inversion
    if _bad_joined_direction(text) or _unsupported_polarity_inversion(
            row["source_text"],row["machine_translated_text"],text,side["language"]):
        return None
    result=deepcopy(row)
    result["translated_text"]=text
    result["translation_unit"]=connected_units.selected_unit([result],jointly_adjudicated=False)
    result["pressure_preference_trial"]={"schema":"nemovox-c2r-preference/v1","owner":uid,
        "variant":variant,"source_sha256":digest(connected_units.observation(row)),
        "ordinary_selected_sha256":digest(row["translated_text"]),"candidate_sha256":digest(text),
        "budget_sha256":digest(budget),"ordinary_request_sha256":decision["request_sha256"],
        "side_receipt_sha256":digest(value),"proposal_receipt_sha256":digest(candidate)}
    return result


def intact_speech(snapshot,uid,row):
    start,end=connected_units.interval(row)
    for fmt in ("ass","srt"):
        events=owner_events(snapshot,uid,fmt)
        if len(events)!=1:return False
        event=events[0]["event"]
        if round(float(pd._seconds(event[0]))*100)>round(start*100) or round(float(pd._seconds(event[1]))*100)<round(end*100):
            return False
    return True


def physical_preference(directory,g,c,obs,b,bres):
    root=private_dir(directory/"C")
    trial={k:deepcopy(v) for k,v in b.items() if k!="translation_review"}
    trial["pressure_delivery_trial"]={"schema":"nemovox-c2r-preference/v1","ordinary_B_sha256":bres["selected_sha256"]}
    before=bres["physical"];decisions={x["owner"]:x for x in bres["comparison"] if not x["atomic"]}
    rows={connected_units.uid(r):i for i,r in enumerate(trial["utterances"])}
    interventions=[];cpu_wall=0.;final_render="B";budget_ok=True;n=0
    for uid,budget in g["budgets"].items():
        side=bres["side_alternatives"].get(uid)
        if not side or not side.get("assessment"):
            interventions.append({"owner":uid,"status":"no_bound_side_assessment"})
            continue
        side={**side,"language":g["language"]}
        idx=rows[uid];ordinary_row=b["utterances"][idx]
        # Try each admissible alternative against the same current owner
        # incumbent. Never discard an accepted ordinary route if compact fails.
        best=None
        for variant in ("ordinary","compact"):
            if cpu_wall>=LIMITS["physical_preference_cpu_wall_per_recording"]:
                interventions.append({"owner":uid,"variant":variant,"status":"cpu_budget_bypass"});continue
            alternate=side_trial(ordinary_row,decisions.get(uid),budget,side,variant)
            if alternate is None:
                interventions.append({"owner":uid,"variant":variant,"status":"not_independently_admissible"});continue
            candidate=deepcopy(trial);candidate["utterances"][idx]=alternate
            n+=1;td=private_dir(root/("trial-%02d"%n));started=time.monotonic()
            after=render(td,candidate,obs)
            elapsed=time.monotonic()-started;cpu_wall+=elapsed
            budget_ok=cpu_wall<=LIMITS["physical_preference_cpu_wall_per_recording"]
            gain=pd.physical_gain(before,after,uid,budget["target_cps"]) if budget_ok and intact_speech(after,uid,ordinary_row) else None
            rec={"owner":uid,"variant":variant,"status":"eligible_physical_trial" if gain else "preserved_ordinary_physical_guard",
                 "gain":gain,"receipt":alternate["pressure_preference_trial"],"before_sha256":digest(before),
                 "after_sha256":digest(after),"trial_directory":td.name,"cpu_render_wall_s":elapsed}
            interventions.append(rec);write_new(td/"decision.json",rec)
            if gain:
                rank=(max(v["after"] for v in gain.values()),sum(v["after"] for v in gain.values()),variant!="ordinary")
                if best is None or rank<best[0]:best=(rank,candidate,after,td.name,variant)
        if best is not None and budget_ok:
            _,trial,before,td,variant=best;final_render="C/"+td
            interventions.append({"owner":uid,"variant":variant,"status":"selected_physical_preference",
                                  "trial_directory":td,"selected_physical_sha256":digest(before)})
    connected_units.validate_selected_units(trial["utterances"],require_complete=True)
    require(all({k:v for k,v in immutable(new).items() if k!="pressure_preference_trial"}==immutable(old)
                for old,new in zip(b["utterances"],trial["utterances"],strict=True)),"Trial source/MT mutation")
    write_new(root/"selected-trial.json",trial)
    result={"status":"complete","rows":[row_projection(r) for r in trial["utterances"]],
            "physical":before,"interventions":interventions,"zero_extra_native_calls":True,
            "final_render_directory":final_render,"cpu_render_wall_s":bres["cpu_render_wall_s"]+cpu_wall,
            "incremental_cpu_render_wall_s":cpu_wall,"cpu_budget_ok":budget_ok,
            "cost":bres["cost"],"ordinary_B_sha256":bres["selected_sha256"],
            "trial_sha256":sha_file(root/"selected-trial.json")}
    write_new(root/"result.json",result)
    return result


def blind_group(g,results,labels):
    by={arm:{connected_units.uid(r):r for r in results[arm]["rows"]} for arm in ARMS}
    packet={};mapping={}
    for ids in g["owners"]:
        key=g["id"]+":"+":".join(ids)
        values={arm:[by[arm][uid]["translated_text"] for uid in ids] for arm in ARMS}
        values["primary"]=[by["A"][uid]["machine_translated_text"] for uid in ids]
        for arm in ("A","B"):
            candidate=[by[arm][uid].get("translation_reviewed_text") for uid in ids]
            if all(isinstance(x,str) for x in candidate):values[arm+"_candidate"]=candidate
        if len(ids)==1:
            side=results["B"].get("side_alternatives",{}).get(ids[0])
            if side:values["B_compact"]=[side["candidate"]["compact"]]
        unique={digest(v):v for v in values.values()}
        ordered=sorted(unique,key=lambda h:digest([g["contract_sha256"],key,h]))
        names={h:"v%02d"%(i+1) for i,h in enumerate(ordered)}
        packet[key]={"ids":ids,"criteria":labels["owners"][key],
                     "alternatives":{names[h]:unique[h] for h in ordered}}
        mapping[key]={arm:names[digest(v)] for arm,v in values.items()}
    return packet,mapping


def preservation(root,plan,args):
    require(sha_file(args.plan)==args.plan_sha256 and sha_file(args.source_labels)==args.source_labels_sha256
            and sha_file(args.registry)==plan["registry_sha256"],"Plan/labels/registry changed")
    prior,old_plan=prior_c2(plan["prior_c2"]["path"])
    require(c1.sha(prior["prepared/plan.json"])==plan["prior_c2"]["plan_sha256"],"Prior C2 evidence changed")
    original=Path(plan["prior_c2"]["prior_prepared"])
    require(sha_file(original/"plan.json")==plan["prior_c2"]["plan_sha256"],"Original host plan changed")
    for g in plan["groups"]:
        require(sha_file(original/g["id"]/"contract.json")==g["contract_sha256"],"Original host contract changed")
    old=c1.prior_projection(plan["prior_archive"]["c1"])
    require(historical_commitments(plan["historical"]["path"],old)==plan["historical"]["commitments"],
            "Historical input changed")
    for g in plan["groups"]:
        d=root/g["id"]
        for file,key in (("contract.json","contract_sha256"),("presentation.json","presentation_sha256"),
                         ("primary.json","primary_sha256")):
            require(sha_file(d/file)==g[key],"Frozen group artifact changed")
        primary=read(d/"primary.json")
        if primary["state"]=="rendered":
            require(sha_file(d/"primary-render.json")==primary["primary_render_sha256"],
                    "Frozen primary metadata changed")
            for fmt,proof in primary["capture"]["physical"].items():
                require(sha_file(d/("primary."+fmt))==proof["sha256"],"Frozen primary bytes changed")
        if g.get("admission"):
            item=g["admission"]["item"]
            for name in ("contract","checkpoint","media","presentation","lineage_evidence"):
                require(sha_file(item[name])==item[name+"_sha256"],"Retained natural input changed")
    return True


def run(args):
    require(args.confirm_live,"Explicit qualification authorization")
    plan,prepared,packet,labels=plan_inputs(args);root=private_dir(args.output)
    source=source_identity(args.root,args.commit)
    require(source["commit"]==plan["source"]["commit"] and sha_file(Path(args.root)/FIXTURE)==plan["fixture_sha256"],
            "Candidate source or fixtures changed")
    require(sha_file(args.registry)==plan["registry_sha256"],"Frozen registry changed")
    resource=load_model_resources(args.registry).resolve("translation_review",require_local_paths=True)
    require(resource.fingerprint()==plan["resource_binding"],"Resource binding changed")
    total=Ledger();cells={};blind={};mapping={};status="incomplete";preserved=False
    try:
        require(preservation(prepared,plan,args),"Frozen inputs changed before inference")
        if not plan["ready_for_inference"]:
            status="geometry_preflight_nonpromotion"
            preserved=preservation(prepared,plan,args)
            return
        for g in plan["groups"]:
            p=prepared/g["id"];d=private_dir(root/g["id"])
            c=stable_read(p/"contract.json",g["contract_sha256"]);obs=stable_read(p/"presentation.json",g["presentation_sha256"])
            primary=stable_read(p/"primary.json",g["primary_sha256"])
            require(g["budgets"]=={uid:b for uid,b in primary["budgets"].items()
                    if uid in {u for owner in g["owners"] for u in owner}},"Primary frozen budget binding")
            actual={};results={}
            order=plan["order"][g["id"]] if g["budgets"] else ["A"]
            for arm in order:
                cells[g["id"]]={"status":"in_progress","arm":arm,"completed_arms":list(results)}
                actual[arm],results[arm]=ordinary(d,g,c,obs,arm,resource,plan["runtime"],total)
            if not all(r["status"]=="complete" for r in results.values()):
                cells[g["id"]]={"status":"unpaired_application","arms":{a:r["status"] for a,r in results.items()}}
                continue
            if g["budgets"]:
                results["C"]=physical_preference(d,g,c,obs,actual["B"],results["B"])
            else:
                # Exact no-need reuse, no second session, no extra request,
                # unchanged ordinary CP and selected bytes.
                results["B"]=results["A"];results["C"]=results["A"]
            combined={"status":"complete","arms":results,"bypass":not g["budgets"]}
            write_new(d/"group-result.json",combined)
            cells[g["id"]]={"status":"complete","sha256":sha_file(d/"group-result.json")}
            bp,bm=blind_group(g,results,labels);blind.update(bp);mapping.update(bm)
        preserved=preservation(prepared,plan,args)
        status="complete" if all(v["status"]=="complete" for v in cells.values()) else "partial"
    finally:
        # Read-only preservation even on a stopped or incomplete campaign.
        try:
            preserved=preservation(prepared,plan,args)
        except (ValueError,KeyError,TypeError,OSError) as exc:
            preserved=False
            write_new(root/"preservation-failure.json",{"type":type(exc).__name__,"error_sha256":c1.sha(str(exc).encode())})
        write_new(root/"blind.json",{"schema":SCHEMA,"plan_sha256":args.plan_sha256,
                    "source_labels_sha256":args.source_labels_sha256,"owners":blind,
                    "source_context":{k:v["source"] for k,v in packet["groups"].items()}})
        write_new(root/"mapping.json",mapping)
        write_new(root/"run-summary.json",{"schema":SCHEMA,"status":status,"cells":cells,
            "plan_sha256":args.plan_sha256,"source_labels_sha256":args.source_labels_sha256,
            "blind_sha256":sha_file(root/"blind.json"),"mapping_sha256":sha_file(root/"mapping.json"),
            "originals_preserved":preserved,"ledger":total.record(),"source_truth_accepted":False})


def grade(value,criteria):
    require(set(value)=={"checks","other_material_defects","basis"} and isinstance(value["basis"],str)
            and 0<len(value["basis"])<=3000 and isinstance(value["checks"],list)
            and len(value["checks"])==len(criteria["checks"])
            and all(x in ("pass","fail","uncertain","ungradable") for x in value["checks"])
            and isinstance(value["other_material_defects"],list) and len(value["other_material_defects"])<=8
            and all(isinstance(x,str) and 0<len(x)<=400 for x in value["other_material_defects"]),
            "Invalid blinded grade")
    if not criteria["gradable"]:
        require(all(x=="ungradable" for x in value["checks"]) and not value["other_material_defects"],
                "Reclassified ungradable owner")
        return "ungradable"
    require("ungradable" not in value["checks"],"Omitted gradable criterion")
    if "fail" in value["checks"] or value["other_material_defects"]:return "defective"
    return "uncertain" if "uncertain" in value["checks"] else "adequate"


def new_defect(a,b,criteria):
    x,y=grade(a,criteria),grade(b,criteria)
    normalized=lambda v:{" ".join(k.casefold().split()) for k in v["other_material_defects"]}
    return bool((x=="adequate" and y!="adequate")
        or any((u=="pass" and v in ("fail","uncertain")) or (u=="uncertain" and v=="fail")
               for u,v in zip(a["checks"],b["checks"],strict=True))
        or normalized(b)-normalized(a))


def owner_events(snapshot,uid,fmt):
    return [e for e in snapshot[fmt]["events"] if uid in e["ids"]]


def delivery_regressions(a,b,budgets):
    """Actual physical protected coverage, onsets and pressure, both formats."""
    defects=[]
    for fmt in ("ass","srt"):
        x,y=a[fmt],b[fmt]
        owners={uid for e in x["events"] for uid in e["ids"]}|{uid for e in y["events"] for uid in e["ids"]}
        if x["nondisplay"]!=y["nondisplay"]:
            defects.append({"format":fmt,"reason":"changed_nonemitted_allocation"})
        for uid in sorted(owners):
            p,q=owner_events(a,uid,fmt),owner_events(b,uid,fmt)
            if not p or not q:
                defects.append({"format":fmt,"owner":uid,"reason":"changed_display_coverage"});continue
            # Do not demand literal event count parity for valid reallocation,
            # but retain actual earliest emitted onset and no new collision.
            if min(pd._seconds(e["event"][0]) for e in p)!=min(pd._seconds(e["event"][0]) for e in q):
                defects.append({"format":fmt,"owner":uid,"reason":"changed_emitted_onset"})
            allowed={pd.CLAMP} if uid in budgets else set()
            prior={v for e in p for v in pd.nonpressure_conflicts(e)}
            after={v for e in q for v in pd.nonpressure_conflicts(e)}
            if after-prior-allowed:
                defects.append({"format":fmt,"owner":uid,"reason":"new_nonpressure_conflict"})
            old=max(e["cps"] for e in p);new=max(e["cps"] for e in q)
            if (old<=25<new) or (new>22 and new-old>SCREEN["protected_pressure_tolerance_cps"]):
                defects.append({"format":fmt,"owner":uid,"reason":"new_or_worse_material_pressure",
                                "before":old,"after":new})
    return defects


def paired_gain(a,b,uid,budget):
    result={}
    for fmt in ("ass","srt"):
        p,q=owner_events(a,uid,fmt),owner_events(b,uid,fmt)
        if len(p)!=1 or len(q)!=1 or any(e["ids"]!=[uid] or e["unit_ids"]!=[uid] for e in p+q):
            return None
        x,y=p[0],q[0];delta=x["cps"]-y["cps"]
        if (x["cps"]<=budget["target_cps"]+4 or delta<pd.MIN_CPS_GAIN
            or delta/x["cps"]<pd.MIN_RELATIVE_GAIN):
            return None
        result[fmt]={"before":x["cps"],"after":y["cps"],"delta":delta}
    return result


def summarize_cost(results,arm):
    return {k:sum(x["arms"][arm]["cost"][k] for x in results.values())
            for k in ("physical","work_tokens","native_wall_s")}


def evaluate(plan,labels,blind,mapping,grades,results,summary):
    require(grades["schema"]==SCHEMA and grades["assessed_without_mapping"] is True
            and isinstance(grades["assessor"],str) and grades["assessor"].strip(),"Independent blinded assessment")
    require(set(grades["owners"])==set(blind["owners"])==set(mapping),"Blind owner coverage")
    groups={g["id"]:g for g in plan["groups"]}
    expected={g["id"]+":"+":".join(ids) for g in groups.values() if g["id"] in results for ids in g["owners"]}
    require(set(mapping)==expected,"Paired owner inventory")
    values={}
    for key,variants in grades["owners"].items():
        require(set(variants)==set(blind["owners"][key]["alternatives"]) and blind["owners"][key]["criteria"]==labels["owners"][key],
                "Actual variant or criteria mismatch")
        require(set(ARMS)<=set(mapping[key]) and set(mapping[key].values())<=set(variants),"Arm variant identity")
        for v in variants.values():grade(v,labels["owners"][key])
        values[key]={a:variants[mapping[key][a]] for a in mapping[key]}
    synthetic={gid for gid,g in groups.items() if g["cohort"]=="synthetic"}
    ledger=summary["ledger"]
    complete=(summary["status"]=="complete" and summary["originals_preserved"] is True
              and ledger["physical"]==ledger["settled"] and not ledger["unknown_work_attempts"]
              and not ledger["native_failures"] and ledger["stopped"] is False
              and ledger["physical"]<=LIMITS["physical_total"]
              and ledger["work_tokens"]<=LIMITS["work_total"]
              and ledger["native_wall_s"]<=LIMITS["native_wall_total"]
              and ledger["elapsed_s"]<=LIMITS["elapsed_total"]
              and synthetic<=set(results))
    arms={}
    for arm in ("B","C"):
        gains=[];semantic=[];physical=[];repairs=0
        for gid,group in results.items():
            g=groups[gid];a=group["arms"]["A"];b=group["arms"][arm]
            for issue in delivery_regressions(a["physical"],b["physical"],g["budgets"]):
                physical.append({"group":gid,**issue})
            for ids in g["owners"]:
                key=gid+":"+":".join(ids);criteria=labels["owners"][key];v=values[key]
                if new_defect(v["A"],v[arm],criteria):semantic.append(key)
                repairs+=int(grade(v["A"],criteria)=="defective" and grade(v[arm],criteria)=="adequate")
                if len(ids)!=1 or ids[0] not in g["budgets"] or grade(v[arm],criteria)!="adequate":continue
                gain=paired_gain(a["physical"],b["physical"],ids[0],g["budgets"][ids[0]])
                if gain:gains.append({"owner":key,"group":gid,"cohort":g["cohort"],
                    "clamp_only":ids[0] in g["clamp_only"],"physical":gain})
        authored_gains={x["group"] for x in gains if x["cohort"]=="synthetic"}
        # No extra universal native stage; use actual paired requests and
        # absolute per-arm ceilings. B/C inference cost is one normal route.
        # C must add zero native requests and preserve exact B cost.
        eligible=(complete and len(authored_gains)>=SCREEN["minimum_synthetic_gain_groups"]
                  and len(gains)>=SCREEN["minimum_gain_owners"] and not semantic and not physical
                  and any(x["bypass"] for x in results.values())
                  and (arm!="C" or all(x["arms"]["C"]["cost"]==x["arms"]["B"]["cost"]
                        and x["arms"]["C"].get("cpu_budget_ok",True) for x in results.values())))
        arms[arm]={"eligible":eligible,"gains":gains,"semantic_repairs_vs_A":repairs,
                   "new_material_defects":semantic,"physical_regressions":physical,
                   "synthetic_gain_groups":len(authored_gains),"cost":summarize_cost(results,arm)}
    # C qualifies only if physical preference contributes a distinct material
    # improvement over B without its own material regression. No threshold tuning.
    incremental=[];incremental_defects=[]
    for gid,x in results.items():
        g=groups[gid];b=x["arms"]["B"];c=x["arms"]["C"]
        for issue in delivery_regressions(b["physical"],c["physical"],g["budgets"]):
            incremental_defects.append({"group":gid,**issue})
        for ids in g["owners"]:
            key=gid+":"+":".join(ids);criteria=labels["owners"][key];v=values[key]
            if new_defect(v["B"],v["C"],criteria):incremental_defects.append({"owner":key,"reason":"semantic"})
            if len(ids)==1 and ids[0] in g["budgets"] and grade(v["C"],criteria)=="adequate":
                gain=paired_gain(b["physical"],c["physical"],ids[0],g["budgets"][ids[0]])
                if gain:incremental.append({"owner":key,"physical":gain})
    elicitation=[]
    for gid,x in results.items():
        g=groups[gid]
        for ids in g["owners"]:
            if len(ids)!=1 or ids[0] not in g["budgets"]:continue
            key=gid+":"+ids[0];v=values[key];criteria=labels["owners"][key]
            options=blind["owners"][key]["alternatives"]
            entry={"owner":key,"budget":g["budgets"][ids[0]]["max_characters"]}
            for variant in ("primary","A_candidate","B_candidate","B_compact","A","B","C"):
                if variant not in mapping[key]:continue
                text=options[mapping[key][variant]][0]
                entry[variant]={"characters":len(" ".join(text.split())),"grade":grade(v[variant],criteria)}
            elicitation.append(entry)
    ordinary_cost=summarize_cost(results,"A")
    for arm in ("B","C"):
        arms[arm]["work_ratio_vs_A"]=(arms[arm]["cost"]["work_tokens"]/ordinary_cost["work_tokens"]
                                       if ordinary_cost["work_tokens"] else None)
        arms[arm]["native_wall_ratio_vs_A"]=(arms[arm]["cost"]["native_wall_s"]/ordinary_cost["native_wall_s"]
                                             if ordinary_cost["native_wall_s"] else None)
        arms[arm]["cpu_render_wall_s"]=sum(x["arms"][arm].get("cpu_render_wall_s",0.) for x in results.values())
    # B measures the ordinary response in the multi-alternative request;
    # incidental B changes are not evidence of compact-delivery utility.
    compact_gains=[]
    incremental_keys={x["owner"] for x in incremental}
    gain_keys={x["owner"] for x in arms["C"]["gains"]}
    for gid,x in results.items():
        for rec in x["arms"]["C"].get("interventions",[]):
            key=gid+":"+rec["owner"]
            if (rec["status"]=="selected_physical_preference" and rec["variant"]=="compact"
                    and key in incremental_keys and key in gain_keys):
                compact_gains.append(key)
    selected="C" if arms["C"]["eligible"] and compact_gains and not incremental_defects else None
    return {"schema":SCHEMA,"screen_pass":selected is not None,"qualified_route":selected,
            "arms":arms,"C_incremental_vs_B":incremental,"C_incremental_defects":incremental_defects,
            "compact_incremental_A_relative_gain_owners":compact_gains,"B_diagnostic_only":True,
            "ordinary_cost":ordinary_cost,"required_pairs_complete":complete,
            "candidate_elicitation":elicitation,"candidate_length_scope":"nominal_not_physical_gain",
            "natural_families":sum(g["cohort"]=="natural" for g in groups.values()),
            "unpaired_natural_families":sum(g["cohort"]=="natural" and g["id"] not in results for g in groups.values()),
            "actual_nominations":sum(len(g["budgets"]) for g in groups.values()),
            "bypass_groups":sum(x["bypass"] for x in results.values()),
            "source_truth_accepted":False,"disposition":"CENTRAL_ADJUDICATION_REQUIRED_NOT_ACTIVATION"}


def score(args):
    plan,prepared,packet,labels=plan_inputs(args);root=Path(args.run)
    summary=stable_read(root/"run-summary.json",args.run_summary_sha256)
    blind=stable_read(root/"blind.json",args.blind_sha256)
    require(summary["plan_sha256"]==args.plan_sha256 and summary["source_labels_sha256"]==args.source_labels_sha256
            and summary["blind_sha256"]==args.blind_sha256
            and summary["mapping_sha256"]==sha_file(root/"mapping.json"),"Frozen result binding")
    grades=stable_read(args.grades,args.grades_sha256)
    require(grades["blind_sha256"]==args.blind_sha256,"Grade binding")
    results={};bp={};bm={}
    for g in plan["groups"]:
        cell=summary["cells"].get(g["id"],{})
        if cell.get("status")=="complete":
            result=stable_read(root/g["id"]/"group-result.json",cell["sha256"])
            results[g["id"]]=result
            a,b=blind_group(g,result["arms"],labels);bp.update(a);bm.update(b)
    require(bp==blind["owners"] and bm==read(root/"mapping.json"),"Actual blinded allocations changed")
    write_new(args.output,evaluate(plan,labels,blind,bm,grades,results,summary))


def seal(args):
    p=Path(args.prepared);r=Path(args.run)
    plan_available=(p/"plan.json").is_file()
    plan=read(p/"plan.json") if plan_available else {
        "source":{"commit":args.commit},"groups":[],"eligible_synthetic_groups":None}
    require(plan["source"]["commit"]==args.commit,"Sealing execution identity")
    data={}
    def add(name,path):
        path=Path(path)
        if path.is_file():
            require(not path.is_symlink() and path.stat().st_size<=8_000_000,"Bounded private evidence member")
            data[name]=path.read_bytes()
    for name in ("inventory.json","c1-applicability.json","runtime-observation.json","source-packet.json","plan.json",
                 "preparation-failure.json"):
        add("prepared/"+name,p/name)
    for g in plan["groups"]:
        gid=g["id"];c=stable_read(p/gid/"contract.json",g["contract_sha256"])
        # Bounded, private source/MT and native owner identity; no complete
        # original contract, media paths/weights or raw response thought.
        data["prepared/"+gid+"/source-mt.json"]=json.dumps({
            "contract_sha256":g["contract_sha256"],"source_language":c["source_language"],
            "rows":[row_projection(x) for x in c["utterances"]],
            "connected_candidates":[{"id":connected_units.uid(x),"candidate":{k:v for k,v in
                x["translation_unit_candidate"].items() if k!="mt_receipt"}}
                for x in c["utterances"] if x.get("translation_unit_candidate")]},
            ensure_ascii=False,allow_nan=False).encode()
        for name in ("primary.json","presentation.json","primary-render.json","primary.ass","primary.srt"):
            add("prepared/"+gid+"/"+name,p/gid/name)
        add("run/"+gid+"/group-result.json",r/gid/"group-result.json")
        for arm in ARMS:
            d=r/gid/arm
            for name in ("runtime-admission-1.json","runtime-admission-2.json","arm-failure.json","lifecycle.json","cost.json","result.json","render.json","physical.json",
                         "qualification.en.ass","qualification.en.srt"):
                add("run/"+gid+"/"+arm+"/"+name,d/name)
            for i in range(1,LIMITS["physical_per_arm"]+1):
                for kind in ("intent","terminal","failure","projection"):
                    name="call-%02d.%s.json"%(i,kind);add("run/"+gid+"/"+arm+"/"+name,d/name)
            if arm=="C":
                for i in range(1,2*pc.MAX_TARGETS+1):
                    td="trial-%02d"%i
                    for name in ("decision.json","render.json","physical.json","qualification.en.ass","qualification.en.srt"):
                        add("run/"+gid+"/C/"+td+"/"+name,d/td/name)
    for name in ("blind.json","mapping.json","run-summary.json","preservation-failure.json"):add("run/"+name,r/name)
    for name,path in (("source-labels.json",args.source_labels),("grades.json",args.grades),("score.json",args.score),
                      ("validation.json",args.validation),("friction.json",args.friction)):
        if path:add(name,path)
    require(sum(len(v) for v in data.values())<=64_000_000,"Private archive ceiling")
    manifest={"schema":SCHEMA,"source":plan["source"]["commit"],
        "members":[{"path":k,"bytes":len(v),"sha256":c1.sha(v)} for k,v in sorted(data.items())]}
    blob=json.dumps(manifest,indent=2).encode();data["manifest.json"]=blob
    dest=Path(args.archive)
    with tarfile.open(dest,"x:gz") as tar:
        for k,v in sorted(data.items()):
            info=tarfile.TarInfo(k);info.mode=0o600;info.size=len(v);tar.addfile(info,io.BytesIO(v))
    with tarfile.open(dest,"r:gz") as tar:
        members=tar.getmembers()
        require(len(members)==len(data) and all(m.isfile() for m in members)
                and {m.name for m in members}==set(data)
                and all(tar.extractfile(m).read()==data[m.name] for m in members),"Archive readback")
    score=read(args.score) if args.score else None
    summary=read(r/"run-summary.json") if (r/"run-summary.json").is_file() else {
        "status":"not_run" if plan_available else "preparation_incomplete"}
    public={"schema":SCHEMA,"source":plan["source"]["commit"],"run_status":summary["status"],
            "ledger":summary.get("ledger"),"eligible_synthetic_groups":plan["eligible_synthetic_groups"],
            "natural_families":sum(g["cohort"]=="natural" for g in plan["groups"]),
            "screen":None if score is None else {"screen_pass":score["screen_pass"],"qualified_route":score["qualified_route"],
              "arms":{a:{"eligible":v["eligible"],"gains":len(v["gains"]),
                        "synthetic_gain_groups":v["synthetic_gain_groups"],"cost":v["cost"],
                        "new_material_defects":len(v["new_material_defects"]),"physical_regressions":len(v["physical_regressions"])}
                        for a,v in score["arms"].items()},
              "C_incremental_gains":len(score["C_incremental_vs_B"]),
              "compact_incremental_A_relative_gains":len(score["compact_incremental_A_relative_gain_owners"]),
              "B_diagnostic_only":True,"source_truth_accepted":False},
            "private_attachment":{"bytes":dest.stat().st_size,"sha256":sha_file(dest),
                                  "manifest_sha256":c1.sha(blob),"regular_members":len(data)}}
    write_new(args.public_summary,public)


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="mode",required=True)
    shapes={"prepare":("root","commit","c1-archive","prior-c2","prior-prepared","historical",
                        "registry","registry-sha256","output"),
            "run":("root","commit","plan","plan-sha256","source-labels","source-labels-sha256","registry","output"),
            "score":("plan","plan-sha256","source-labels","source-labels-sha256","run","run-summary-sha256",
                     "blind-sha256","grades","grades-sha256","output"),
            "seal":("prepared","run","commit","archive","public-summary")}
    for mode,fields in shapes.items():
        p=sub.add_parser(mode)
        for f in fields:p.add_argument("--"+f,required=True)
        if mode=="run":p.add_argument("--confirm-live",action="store_true")
        if mode=="seal":
            for f in ("source-labels","grades","score","validation","friction"):p.add_argument("--"+f)
    args=parser.parse_args()
    try:
        {"prepare":prepare,"run":run,"score":score,"seal":seal}[args.mode](args)
    except Exception as exc:
        if args.mode=="prepare":
            root=Path(args.output)
            if root.is_dir() and not (root/"plan.json").exists() and not (root/"preparation-failure.json").exists():
                write_new(root/"preparation-failure.json",{"status":"failed_no_substitution",
                    "source":args.commit,"error_type":type(exc).__name__,"error_sha256":c1.sha(str(exc).encode())})
        raise


if __name__=="__main__":
    main()

"""Issue 91 A2 fixed-candidate qualification. Private, bounded native execution."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import tarfile
import time

from nvidia_transcribe import practical_context, selection_contrast as contrast
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.ninfer_messages_client import VerifiedNativeError
from nvidia_transcribe.recording_context import RecordingContext, digest, encode
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.review_execution import (
    BUDGET_LIMIT_GUIDANCE, comparison_ownership, keyed_schema, preferred_schema,
)
from nvidia_transcribe.review_projection import replay_comparisons
from nvidia_transcribe.semantic_context import text_digest
from nvidia_transcribe.semantic_processing import StageInference
from scripts.native_cost_receipt import cost_receipt
from scripts.qualify_practical_review import (
    admitted, observe_runtime, require_campaign_runtime, lifecycle_projection,
)
from scripts.reference_qc import read, require, sha_file, write_new, is_sha
from scripts.semantic_evidence import admit_source

SCHEMA = "nemovox-91-a2/v1"
A1_ARCHIVE = "3222cde6e88ac2bc37e7b4e6a5fd8b84df52fc2dc4a0cecea88b1c9de3bc9d5d"
A1_CONTRACT = "cb60558c8d375892e26f5af0c88d13bec52dd0ada91506bc411548ec1dddcf71"
A1_CHECKPOINT = "0c4cb6d5a3e7127becf311e45d4f297344f774487b0a1c7c5c80c1cef1a6a9e8"
CONTROLS = StageInference("xhigh", 1024, 8192)
LIMITS = {"initial_per_arm": 9, "expansion_per_practical_arm": 9,
          "physical_total": 54, "native_wall_per_arm": 600,
          "work_per_arm": 600000, "native_wall_total": 1600,
          "work_total": 1800000, "elapsed_total": 2100, "timeout_s": 180}
FAMILIES = ("zh", "zh", "ja")
GRADES = ("adequate", "defective", "uncertain")
SCREEN = {"quality_gain": "repairs > regressions on gradable held-out natural allocations",
          "protected_new_material_defects": 0, "invalid_admissions": 0,
          "quality_gain_work_ratio_max": 1.5, "quality_gain_native_wall_ratio_max": 2.0,
          "equal_quality_work_ratio_max": 0.8, "equal_quality_native_wall_ratio_max": 1.1,
          "require_positive_and_bypass_class": True}


def private_dir(path):
    p = Path(path)
    p.mkdir(mode=0o700, parents=False, exist_ok=False)
    return p


def stable_read(path, sha):
    require(is_sha(sha) and sha_file(path) == sha, "Frozen input mismatch")
    data = read(path)
    require(sha_file(path) == sha, "Frozen input changed")
    return data


def file_identity(path):
    p = Path(path)
    s = p.stat()
    h = sha_file(p)
    return {"sha256": h, "bytes": s.st_size, "mtime_ns": s.st_mtime_ns,
            "device": s.st_dev, "inode": s.st_ino}


def input_paths(inventory, selected):
    d = inventory["diagnostic"]
    result = {"a1_archive": d["archive"], "a1_contract": d["contract"], "a1_checkpoint": d["checkpoint"]}
    for i, item in enumerate(selected):
        for kind in ("contract", "checkpoint", "mt_checkpoint", "media"):
            result[f"natural_{i}_{kind}"] = item[kind]
    return result


def candidate_requests(contract, checkpoint, *, diagnostic=False):
    """Retain only whole, final-contract-bound ordinary initial wire groups."""
    replay = replay_comparisons(contract, checkpoint)
    by_request = defaultdict(set)
    for d in replay["decisions"]:
        by_request[(d["batch_key"], d["request_sha256"])].add(d["owner"])
    rows = contract["utterances"]
    report = contract["translation_review"]
    semantic = report.get("semantic_processing") or {}
    require(not semantic.get("staged_selection") and semantic.get("narrative_context","off") == "off"
            and semantic.get("comparison_context","recording") == "recording"
            and semantic.get("context_mode") in (None,"bilingual"),
            "Not an ordinary bilingual control")
    recording = RecordingContext(rows, "bilingual", semantic.get("context_max_bytes") or 160000)
    positions = {r["id"]: i for i, r in enumerate(recording.rows)}
    before, after = (report["review_policy"][k] for k in ("context_before","context_after"))
    result = []
    for (batch, ref), owners in by_request.items():
        q = checkpoint["records"][batch]["record"]["requests"][ref]
        if q["stage"] != "comparison" or preferred_schema(q["schema"]):
            continue
        payload = json.loads(q["messages"][-1]["content"])
        aliases, targets, membership = comparison_ownership(payload,q["schema"])
        if set(membership) != owners or not 1 <= len(owners) <= 12:
            continue
        if payload.get("operator_translation_examples"):
            continue
        if payload.get("narrative_context") or payload.get("source_interpretation_advisory"):
            continue
        start = positions[targets[0]["utterance_id"]]
        end = start + len(targets)
        if [r["utterance_id"] for r in targets] != [r["id"] for r in recording.rows[start:end]]:
            continue
        if payload.get("recording_context") != recording.for_targets(start,end):
            continue
        p = practical_context.plan(recording,start,end,before,after)
        try:
            practical_context._check_rows(targets,p["targets"])
            practical_context._check_rows(payload["context_before"],p["before"])
            practical_context._check_rows(payload["context_after"],p["after"])
            contrast.wire(q["messages"],q["schema"],"contrast_practical",p)
        except (ValueError,KeyError,TypeError):
            continue
        result.append({"messages": q["messages"], "schema":q["schema"], "projection":p,
                       "historical_request_sha256":ref,"historical_batch_sha256":batch,
                       "start":start,"end":end,"total_occurrences":len(rows),
                       "owners":list(membership)})
    return result


def diagnostic_groups(inventory):
    d=inventory["diagnostic"]
    contract=stable_read(d["contract"],A1_CONTRACT)
    checkpoint=stable_read(d["checkpoint"],A1_CHECKPOINT)
    require(sha_file(d["archive"])==A1_ARCHIVE,"A1 attachment identity")
    with tarfile.open(d["archive"],"r:gz") as t:
        members=t.getmembers()
        require(len(members)==6 and all(m.isfile() for m in members)
                and len({m.name for m in members})==6,"A1 archive inventory")
        matches=json.load(t.extractfile("matched-cases.json"))
    wanted=[]
    for case_id in ("NV-MAN-000","NV-MAN-096"):
        found=[c for c in matches["named_audit_cases"] if c["case_id"]==case_id]
        require(len(found)==1 and len(found[0]["owners"])==1,"A1 named owner identity")
        record=found[0]["owners"][0]
        wanted.append((record["owner_id"],record["bounded_exposure"]["request_sha256"],
                       record["bounded_exposure"]["messages_sha256"],record["bounded_exposure"]["schema_sha256"]))
    available=candidate_requests(contract,checkpoint,diagnostic=True)
    chosen=[]
    for owner,ref,messages_sha,schema_sha in wanted:
        q=[q for q in available if owner in q["owners"] and q["historical_request_sha256"]==ref]
        require(len(q)==1 and digest(q[0]["messages"])==messages_sha
                and digest(q[0]["schema"])==schema_sha,"Required A1 diagnostic wire identity unavailable")
        if q[0]["historical_request_sha256"] not in {x["historical_request_sha256"] for x in chosen}:
            chosen.append({**q[0],"id":f"diagnostic-{len(chosen)+1}","cohort":"exposed",
                           "language":"zh","parent_media_sha256":contract["source"]["content_sha256"]})
    return chosen, contract["source"]["content_sha256"]


def natural_groups(inventory, excluded_parent):
    require(inventory.get("exposure_inventory_complete") is True
            and isinstance(inventory.get("scope"),str) and inventory["scope"].strip(),
            "Exposure inventory must be established before selection")
    exposed=inventory["exposed"]
    require(exposed and all(is_sha(x.get(k)) for x in exposed
            for k in ("parent_media_sha256","family_sha256","evidence_sha256")),
            "Missing prior exposure identity")
    prior_parent={x["parent_media_sha256"] for x in exposed}
    prior_family={x["family_sha256"] for x in exposed}
    require(excluded_parent in prior_parent,"A1 parent missing from exposure inventory")
    chosen=[]; specimens=[]; rejected=[]
    for lang in FAMILIES:
        for item in sorted((x for x in inventory["inputs"] if x.get("language")==lang),
                           key=lambda x:(x.get("parent_media_sha256",""),x.get("contract_sha256",""))):
            parent=item.get("parent_media_sha256")
            family=item.get("family_sha256")
            if parent in prior_parent or family in prior_family:
                continue
            try:
                require(is_sha(family) and is_sha(item.get("lineage_evidence_sha256"))
                        and item.get("reference_conditioned") is False
                        and item.get("candidate_exposed") is False
                        and item.get("reference_exposed") is False,"Independence not established")
                # The existing #78 helper admits the specialist MT cache,
                # not the distinct native comparative-review checkpoint.
                # Both retained authorities are mandatory for this fixed pool.
                contract,_=admitted({**item,"checkpoint":item["mt_checkpoint"],
                                      "checkpoint_sha256":item["mt_checkpoint_sha256"]})
                checkpoint=stable_read(item["checkpoint"],item["checkpoint_sha256"])
                possible=candidate_requests(contract,checkpoint)
                require(possible,"No admissible complete ordinary request")
                q=min(possible,key=lambda q:(abs(q["start"]+q["end"]-q["total_occurrences"]),
                                             -len(q["owners"]),q["start"],q["historical_request_sha256"]))
            except (ValueError,KeyError,TypeError,OSError) as e:
                rejected.append({"parent_media_sha256":parent,"family_sha256":family,
                                 "language":lang,"reason":type(e).__name__})
                continue
            chosen.append({**q,"id":f"natural-{len(chosen)+1}","cohort":"held_out","language":lang,
                           "parent_media_sha256":parent,"family_sha256":family,
                           "lineage_evidence_sha256":item["lineage_evidence_sha256"]})
            specimens.append(item)
            prior_parent.add(parent); prior_family.add(family)
            break
    return chosen,specimens,rejected


def authored_groups(root, template, *, fixture_path=None):
    f=read(fixture_path if fixture_path is not None else root/".handoff/issue-91/a2-fixtures.json")
    require(f["schema"]=="nemovox-91-authored-contrast/v1","Authored fixture identity")
    groups=[]
    for g in f["groups"]:
        rows=[]; blocks=[]; gold={}
        def row(source,original,proposal):
            i=len(rows)
            uid=f"{g['id']}-u{i:03d}"
            r={"utterance_id":uid,"speaker":"s"+str(i%2),"start":float(i*3),"end":float(i*3+2),
               "source_text":source,"machine_translation":original,"proposed_translation":proposal}
            rows.append(r)
            return r
        for source in g.get("context_before",[]):
            row(source,"","")
        start=len(rows)
        for case in g["cases"]:
            constituents=[row(*r) for r in case["rows"]]
            ids=[r["utterance_id"] for r in constituents]
            owner="passage:"+text_digest(json.dumps(ids)) if len(ids)>1 else ids[0]
            blocks.append({"key":f"d{len(blocks)+1:02d}","atomic":len(ids)>1,"constituents":constituents})
            gold[owner]={k:case[k] for k in ("id","grades","expected","protected")}
        end=len(rows)
        for source in g.get("context_after",[]):
            row(source,"","")
        aliases,schema=keyed_schema(list(gold))
        recording=RecordingContext([{"utterance_id":r["utterance_id"],"source_text":r["source_text"],
            "source_start":r["start"],"source_end":r["end"],"speaker_id":r["speaker"],
            "machine_translated_text":r["machine_translation"]} for r in rows],
            "bilingual",g.get("budget",160000))
        p=practical_context.plan(recording,start,end,g.get("before",5),g.get("after",4))
        def local(rs):
            return [{k:v for k,v in r.items() if k!="proposed_translation"} for r in rs]
        payload={"source_language":"zh","ordered_passage":blocks,
                 "context_before":local(rows[max(0,start-g.get("before",5)):start]),
                 "context_after":local(rows[end:end+g.get("after",4)]),
                 "recording_context":recording.for_targets(start,end),
                 "caption_interpretations":[],"caption_alternatives":[],"supplementary_observations":[],
                 "candidate_discourse_terms":[],"advisory_discourse_terms":[],
                 "advisory_scene_observations":[],"caption_context":None,
                 "operator_translation_examples":[],"glossary_characters":{},"glossary_terms":{},"series_notes":""}
        messages=[{"role":"system","content":template.replace(BUDGET_LIMIT_GUIDANCE,"")},
                  {"role":"user","content":encode(payload)}]
        actual,_,members=comparison_ownership(payload,schema)
        require(actual==aliases and set(members)==set(gold),"Authored ownership mismatch")
        if g["id"]=="capacity_stress":
            require(p["initial"]["route"]=="local_first" and p["expanded"] is not None,
                    "Capacity control must exercise actual bounded geometry")
        groups.append({"id":g["id"],"cohort":"authored","language":"zh","messages":messages,
                       "schema":schema,"projection":p,"owners":list(gold),"gold":gold,
                       "historical_request_sha256":None,"capacity_stress":g["id"]=="capacity_stress"})
    return groups


def blind_packet(groups):
    cases=[]; mapping={}
    for g in groups:
        if g["cohort"]!="held_out":
            continue
        p=json.loads(g["messages"][-1]["content"])
        _,rows,members=comparison_ownership(p,g["schema"])
        # Assess the alternatives against the union of actual source exposure
        # across the planned arms, without candidate English or arm/rationale.
        # Extra source is the declared projection treatment, not a reference.
        by_id={}
        for context in (p["recording_context"],g["projection"]["initial_context"],
                        g["projection"]["expanded_context"]):
            if context is None:
                continue
            cols=context["columns"]
            for line in context["dialogue"]:
                v=dict(zip(cols,line))
                row={k:v[k] for k in ("id","speaker","start","end","source")}
                require(row["id"] not in by_id or by_id[row["id"]]==row,
                        "Conflicting source assessment exposure")
                by_id[row["id"]]=row
        for wire_row in p["context_before"]+rows+p["context_after"]:
            row={"id":wire_row["utterance_id"],"speaker":wire_row["speaker"],
                 "start":wire_row["start"],"end":wire_row["end"],"source":wire_row["source_text"]}
            require(row["id"] not in by_id or by_id[row["id"]]==row,
                    "Conflicting detailed source assessment exposure")
            by_id[row["id"]]=row
        source_context=sorted(by_id.values(),key=lambda x:(x["start"] is None,x["start"] or 0,x["id"]))
        for owner,ids in members.items():
            r=[x for x in rows if x["utterance_id"] in ids]
            order=["original","proposal"] if int(digest([g["id"],owner])[-1],16)%2 else ["proposal","original"]
            fields={"original":"machine_translation","proposal":"proposed_translation"}
            key=g["id"]+":"+owner
            mapping[key]=dict(zip(("left","right"),order))
            cases.append({"key":key,"language":g["language"],"source":[
                {k:x[k] for k in ("utterance_id","speaker","start","end","source_text")} for x in r],
                "source_context":source_context,
                "actual_observations":[x for x in p.get("supplementary_observations",[]) if x.get("target_id") in ids],
                "associated_literal_alternatives":[x for x in p.get("caption_alternatives",[]) if x.get("id") in ids],
                "observed_scene_context":p.get("advisory_scene_observations",[]),
                "left":[x[fields[order[0]]] for x in r],"right":[x[fields[order[1]]] for x in r]})
    return cases,mapping


def source(root, commit):
    result=admit_source(root,commit)
    require(Path(contrast.__file__).resolve().is_relative_to(Path(root).resolve()/"src/nvidia_transcribe")
            and Path(__file__).resolve().is_relative_to(Path(root).resolve()/"scripts"),
            "Candidate contrast/runner import mismatch")
    return result


def prepare(a):
    root=Path(a.root).resolve()
    src=source(root,a.commit)
    inv=stable_read(a.inventory,a.inventory_sha256)
    require(inv.get("schema")==SCHEMA,"Inventory schema")
    require(sha_file(a.registry)==a.registry_sha256,"Registry drift")
    d,parent=diagnostic_groups(inv)
    natural,selected,rejected=natural_groups(inv,parent)
    groups=d+natural+authored_groups(root,d[0]["messages"][0]["content"])
    require(len(groups)<=LIMITS["initial_per_arm"],"Group limit")
    paths=input_paths(inv,selected)
    identity={k:file_identity(p) for k,p in paths.items()}
    resource=load_model_resources(a.registry).resolve("translation_review",require_local_paths=True)
    directory=private_dir(a.output)
    runtime=observe_runtime(resource,directory/"runtime-observation.json")
    blind,mapping=blind_packet(groups)
    for i,g in enumerate(groups):
        g["arm_order"]=list(contrast.ARMS[i%4:]+contrast.ARMS[:i%4])
        g["route"]=contrast.prospective_route(g["messages"],g["schema"],g["projection"])
        require(g["route"]["arm"] in contrast.ARMS,"Unexpected no-op in scored cohort")
    write_new(directory/"blind-input.json",blind)
    write_new(directory/"plan.json",{"schema":SCHEMA,"source":src,"runtime":runtime,
        "inventory_sha256":a.inventory_sha256,"registry_sha256":a.registry_sha256,
        "fixture_sha256":sha_file(root/".handoff/issue-91/a2-fixtures.json"),
        "input_identity":identity,"selected_specimens":[{
            k:x[k] for k in ("contract_sha256","checkpoint_sha256","mt_checkpoint_sha256",
                             "media_sha256","parent_media_sha256","family_sha256",
                             "lineage_evidence_sha256","language")} for x in selected],
        "exposure_sha256":digest(inv["exposed"]),"rejections":rejected,
        "natural_full":tuple(g["language"] for g in natural)==FAMILIES,
        "groups":groups,"blind_input_sha256":sha_file(directory/"blind-input.json"),
        "blind_mapping":mapping,"controls":CONTROLS.wire()|{"max_tokens":CONTROLS.max_tokens,"temperature":0},
        "limits":LIMITS,"screen":SCREEN})


def grades_for(plan, path, sha):
    document=stable_read(path,sha)
    require(isinstance(document,dict) and document.get("schema")==SCHEMA
            and document.get("blind_input_sha256")==plan["blind_input_sha256"]
            and isinstance(document.get("assessor"),str) and document["assessor"].strip()
            and document.get("assessed_before_arms") is True,"Blind assessment identity")
    grades=document["grades"]
    require(isinstance(grades,list) and len(grades)==len(plan["blind_mapping"]),"Grade cardinality")
    result={}
    for x in grades:
        key=x["key"]
        require(key in plan["blind_mapping"] and key not in result and x["left"] in GRADES
                and x["right"] in GRADES and isinstance(x["basis"],str) and x["basis"].strip(),
                "Missing, duplicate or invalid blind grade")
        result[key]={plan["blind_mapping"][key][k]:x[k] for k in ("left","right")}
    return result


class Campaign:
    def __init__(self,client,directory,plan):
        self.client=client; self.directory=directory; self.plan=plan
        self.started=time.monotonic(); self.calls=0
        self.cost={arm:{"initial":0,"expansion":0,"physical":0,"native_wall":0.0,
                        "work":0,"work_unknown_attempts":0} for arm in contrast.ARMS}
        self.ids=set()
    def call(self,g,arm,owners=None):
        expanded=owners is not None
        c=self.cost[arm]; stage="expansion" if expanded else "initial"
        require(c[stage]<LIMITS["expansion_per_practical_arm" if expanded else "initial_per_arm"]
                and self.calls<LIMITS["physical_total"]
                and time.monotonic()-self.started<LIMITS["elapsed_total"]
                and c["native_wall"]<LIMITS["native_wall_per_arm"]
                and c["work"]<LIMITS["work_per_arm"]
                and sum(x["native_wall"] for x in self.cost.values())<LIMITS["native_wall_total"]
                and sum(x["work"] for x in self.cost.values())<LIMITS["work_total"],
                "Prospective request/cost ceiling reached")
        messages,aliases,schema=contrast.wire(g["messages"],g["schema"],arm,g["projection"],
                                             owners=owners,expanded=expanded)
        self.client.check_execution_identity()
        require_campaign_runtime(self.client,self.plan["runtime"])
        kwargs={"messages":messages,"response_format":{"type":"json_schema","schema":schema},
                "max_tokens":CONTROLS.max_tokens,"temperature":0.0,**CONTROLS.wire(include_retry=False),
                "stop_on_whitespace_loop":True}
        self.calls+=1; c[stage]+=1; c["physical"]+=1
        name=self.directory/f"call-{self.calls:03d}"
        write_new(name.with_suffix(".intent.json"),{"group":g["id"],"arm":arm,"stage":stage,
                  "owners":list(aliases.values()),"runtime":self.plan["runtime"]["identity"],
                  "request_sha256":digest(kwargs),"request":kwargs})
        try:
            result=self.client.complete(**kwargs)
            attempts=[cost_receipt(x) for x in result["_client_request_diagnostics"]["completion_attempts"]]
            require(len(attempts)==1,"Unexpected physical retry")
            receipt=attempts[0]; native_id=(receipt["session_id"],receipt["native_request_id"])
            require(native_id not in self.ids,"Duplicate physical attempt")
            self.ids.add(native_id)
            require(all(type(receipt[k]) in (int,float) and math.isfinite(receipt[k]) and receipt[k]>=0
                        for k in ("wall_s","uncached_prompt_tokens","output_tokens")),"Invalid cost receipt")
            c["native_wall"]+=receipt["wall_s"]
            c["work"]+=receipt["uncached_prompt_tokens"]+receipt["output_tokens"]
            # Preserve final JSON exactly; raw provider traces/reasoning remain local
            # under the owned runtime, never copied to the handback.
            projected={"choices":[{"finish_reason":x.get("finish_reason"),
                                   "message":{"content":(x.get("message") or {}).get("content")}}
                                  for x in result["choices"]]}
            write_new(name.with_suffix(".terminal.json"),{"group":g["id"],"arm":arm,"stage":stage,
                      "response_commitment":digest(result["choices"]),"response":projected,
                      "attempt":receipt})
            decisions=contrast.decisions(projected,messages,schema,arm)
            write_new(name.with_suffix(".decision.json"),decisions)
            self.client.check_execution_identity()
            require(c["native_wall"]<=LIMITS["native_wall_per_arm"]
                    and c["work"]<=LIMITS["work_per_arm"]
                    and sum(x["native_wall"] for x in self.cost.values())<=LIMITS["native_wall_total"]
                    and sum(x["work"] for x in self.cost.values())<=LIMITS["work_total"]
                    and time.monotonic()-self.started<=LIMITS["elapsed_total"],
                    "Measured cost ceiling exceeded")
            return decisions
        except VerifiedNativeError as e:
            # A correlated native failure is an actual physical terminal, not
            # a zero-token success and not an unverified HTTP failure. The
            # native contract explicitly has usage=None for this error.
            fields=("outcome","error_type","error_code","http_status","session_id",
                    "client_request_id","request_sha256","max_tokens","server_instance_id",
                    "http_request_id","reserved_response_id","native_request_id","engine_request_id",
                    "response_sha256","native_start_sha256","native_log_sha256",
                    "error_message_sha256","runtime_identity","application_validity_assessed",
                    "usage","wall_s")
            receipt={k:e.receipt[k] for k in fields}
            native_id=(receipt["session_id"],receipt["native_request_id"])
            require(native_id not in self.ids,"Duplicate failed physical attempt")
            self.ids.add(native_id)
            require(type(receipt["wall_s"]) in (int,float) and math.isfinite(receipt["wall_s"])
                    and receipt["wall_s"]>=0,"Invalid failed native wall receipt")
            c["native_wall"]+=receipt["wall_s"]
            c["work_unknown_attempts"]+=1
            write_new(name.with_suffix(".terminal.json"),{"group":g["id"],"arm":arm,"stage":stage,
                      "verified_native_error":receipt,"work_tokens":None})
            write_new(name.with_suffix(".failure.json"),{"type":type(e).__name__,
                      "outcome":"verified_error_no_retry","work_tokens":None})
            raise
        except BaseException as e:
            settled=name.with_suffix(".terminal.json").is_file()
            if not settled:
                c["work_unknown_attempts"]+=1
            write_new(name.with_suffix(".failure.json"),{"type":type(e).__name__,
                      "outcome":"terminal_retained" if settled else "unverified_or_not_dispatched",
                      "work_tokens":None if not settled else "retained_terminal"})
            raise


def select_view(result,arm):
    # C reports the actual existing canonical decoder where it returned an owner;
    # structural-invalid admissions remain independently counted as failures.
    out=deepcopy(result["screened"])
    if arm=="practical":
        for owner,d in result["canonical"].items():
            out[owner]={**out[owner],"choice":d["choice"],
                        "status":d["selection_status"],
                        "admitted":d["selection_status"]=="admitted"}
    return out


def run(a):
    require(a.confirm_live,"Explicit live qualification flag required")
    source(a.root,a.commit)
    plan=stable_read(a.plan,a.plan_sha256)
    require(plan["schema"]==SCHEMA and plan["source"]["commit"]==a.commit
            and plan["limits"]==LIMITS and plan["screen"]==SCREEN
            and plan["controls"]==CONTROLS.wire()|{"max_tokens":CONTROLS.max_tokens,"temperature":0},
            "Plan/control drift")
    inv=stable_read(a.inventory,plan["inventory_sha256"])
    require(sha_file(a.registry)==plan["registry_sha256"],"Registry drift")
    require(sha_file(Path(a.root)/".handoff/issue-91/a2-fixtures.json")==plan["fixture_sha256"],
            "Answer-key drift")
    require(sha_file(Path(a.plan).parent/"blind-input.json")==plan["blind_input_sha256"],
            "Blind assessment input drift")
    grade=grades_for(plan,a.grades,a.grades_sha256)
    selected=[]
    for item in plan["selected_specimens"]:
        found=[x for x in inv["inputs"] if all(x.get(k)==v for k,v in item.items())]
        require(len(found)==1,"Frozen natural input identity")
        selected.append(found[0])
    paths=input_paths(inv,selected)
    require({k:file_identity(p) for k,p in paths.items()}==plan["input_identity"],"Original input drift")
    resource=load_model_resources(a.registry).resolve("translation_review",require_local_paths=True)
    require(resource.fingerprint()==plan["runtime"]["binding"],"Resource binding drift")
    directory=private_dir(a.output)
    lifecycle=ModelLifecycle(); campaign=None; completed={}; status="incomplete"
    try:
        with managed_text_client(lifecycle,resource,timeout_s=LIMITS["timeout_s"],
                                 reasoning_effort="xhigh") as client:
            client.bind_native_attempt_journal(directory/"qualification.checkpoint.json")
            require_campaign_runtime(client,plan["runtime"])
            campaign=Campaign(client,directory,plan)
            for g in plan["groups"]:
                completed[g["id"]]={}
                for arm in g["arm_order"]:
                    require(sha_file(a.registry)==plan["registry_sha256"],"Registry drift")
                    initial=campaign.call(g,arm)
                    final=select_view(initial,arm)
                    invalid=list(initial["invalid_owners"])
                    invalid_admissions=(initial["canonical_invalid_admissions"] if arm=="practical" else [])
                    expansion=None
                    if arm in ("practical","contrast_practical") and g["projection"]["expanded"] is not None:
                        eligible=contrast.expansion_owners(initial)
                        if eligible:
                            expansion=campaign.call(g,arm,eligible)
                            expanded=select_view(expansion,arm)
                            # Match production: a missing/malformed expansion
                            # owner does not replace its original abstention.
                            for owner in eligible:
                                if owner not in expansion["invalid_owners"]:
                                    final[owner]=expanded[owner]
                            invalid+=expansion["invalid_owners"]
                            if arm=="practical":
                                invalid_admissions+=expansion["canonical_invalid_admissions"]
                    completed[g["id"]][arm]={"final":final,"invalid_owners":invalid,
                        "invalid_admissions":invalid_admissions,"expanded":expansion is not None}
                require(set(completed[g["id"]])==set(contrast.ARMS),"Incomplete group")
        require(len(lifecycle.selected_stages)==1
                and lifecycle.selected_stages[0].get("gpu_restored") is True
                and lifecycle.selected_stages[0].get("stage_completed") is True,"Owned release unproved")
        status="executed"
    finally:
        after={k:file_identity(p) for k,p in paths.items()}
        preserved=after==plan["input_identity"] and sha_file(a.registry)==plan["registry_sha256"]
        write_new(directory/"preservation.json",{"before":plan["input_identity"],"after":after,
                                                 "unchanged":preserved})
        write_new(directory/"lifecycle.json",lifecycle_projection(lifecycle.selected_stages))
        pending={name:(directory/name).exists() for name in (
            ".qualification.checkpoint.json.ninfer-inflight",
            ".qualification.checkpoint.json.basalt-inflight")}
        write_new(directory/"results.json",{"status":status,"groups":completed,
                  "pending_native_intent":pending,
                  "cost":campaign.cost if campaign else {},"physical_calls_reserved":campaign.calls if campaign else 0,
                  "native_terminal_ids":len(campaign.ids) if campaign else 0,
                  "elapsed_s":time.monotonic()-campaign.started if campaign else 0,
                  "plan_sha256":a.plan_sha256,"grades_sha256":a.grades_sha256,
                  "runtime_identity":plan["runtime"]["identity"]})
        write_new(directory/"score.json",score(plan,grade,completed))
        require(preserved,"Frozen inputs changed")
        require(status!="executed" or not any(pending.values()),"Pending native intent at success")


def score(plan,grades,completed):
    """No promotion verdict: separate paired grades, protected controls and abstention."""
    observations=[]; counts=defaultdict(Counter)
    for g in plan["groups"]:
        actual=completed.get(g["id"],{})
        if "ordinary" not in actual:
            continue
        for owner,base in actual["ordinary"]["final"].items():
            if g["cohort"]=="held_out":
                quality=grades[g["id"]+":"+owner]; protected=quality["original"]=="adequate" and quality["proposal"]=="defective"
                expected=None
            elif g["cohort"]=="authored":
                gold=g["gold"][owner]; quality=dict(zip(("original","proposal"),gold["grades"]))
                protected=gold["protected"]; expected=gold["expected"]
            else:
                quality={}; protected=False; expected=None
            for arm in (*contrast.ARMS,"prospective_auto"):
                route=g["route"]["arm"] if arm=="prospective_auto" else arm
                if route not in actual:
                    continue
                data=actual[route]; value=data["final"][owner]
                bq=quality.get(base["choice"]); q=quality.get(value["choice"])
                outcome=("repair" if bq=="defective" and q=="adequate" else
                         "regression" if bq=="adequate" and q=="defective" else
                         "uncertain" if bq is None or q is None or "uncertain" in (bq,q) else "unchanged")
                chosen=value["choice"] if value["admitted"] else "none"
                c=counts[(g["cohort"],arm)]
                c["owners"]+=1; c[outcome]+=1
                c["unresolved"]+=int(not value["admitted"])
                c["invalid_admissions"]+=int(owner in data["invalid_admissions"])
                c["protected_new_defect"]+=int(protected and bq=="adequate" and q!="adequate")
                if expected is not None:
                    c["authored_expected_mismatch"]+=int(chosen not in expected)
                observations.append({"group":g["id"],"owner":owner,"arm":arm,"actual_arm":route,
                    "route_reason":g["route"]["reason"],"baseline_grade":bq,"selected_grade":q,
                    "chosen":chosen,"status":value["status"],"outcome":outcome,"protected":protected,
                    "expected":expected})
    return {"counts":{cohort+":"+arm:dict(c) for (cohort,arm),c in counts.items()},
            "observations":observations,"natural_full":plan["natural_full"],
            "assessment":"PENDING_CENTRAL_ADJUDICATION_PRE_GUARD_ONLY"}


def seal(a):
    plan=stable_read(a.plan,a.plan_sha256)
    pdir=Path(a.plan).parent; run_dir=Path(a.run)
    grades_for(plan,a.grades,a.grades_sha256)
    result=read(run_dir/"results.json")
    require(result["plan_sha256"]==a.plan_sha256 and result["grades_sha256"]==a.grades_sha256,
            "Result identity")
    allow={"plan.json":Path(a.plan),"blind-input.json":pdir/"blind-input.json",
           "runtime-observation.json":pdir/"runtime-observation.json","grades.json":Path(a.grades)}
    for name in ("results.json","score.json","lifecycle.json","preservation.json"):
        allow[name]=run_dir/name
    for i in range(1,result["physical_calls_reserved"]+1):
        prefix=f"call-{i:03d}"
        for suffix in (".intent.json",".terminal.json",".decision.json",".failure.json"):
            path=run_dir/(prefix+suffix)
            if path.is_file():
                allow[prefix+suffix]=path
        require(prefix+".intent.json" in allow and
                (prefix+".terminal.json" in allow or prefix+".failure.json" in allow),
                "Missing dispatched call evidence")
    manifest={"schema":SCHEMA,"source":plan["source"]["commit"],"runtime":plan["runtime"]["identity"],
              "members":[{"path":name,"bytes":p.stat().st_size,"sha256":sha_file(p)}
                         for name,p in sorted(allow.items())]}
    blob=json.dumps(manifest,ensure_ascii=False,sort_keys=True,indent=2).encode()
    import io
    archive=Path(a.archive)
    with tarfile.open(archive,"x:gz") as tar:
        for name,path in sorted(allow.items()):
            require(not path.is_symlink() and path.is_file(),"Unsafe archive member")
            tar.add(path,arcname=name,recursive=False)
        info=tarfile.TarInfo("manifest.json"); info.size=len(blob); info.mode=0o600
        tar.addfile(info,io.BytesIO(blob))
    with tarfile.open(archive,"r:gz") as tar:
        members=tar.getmembers()
        require(len(members)==len(allow)+1 and all(m.isfile() for m in members)
                and {m.name for m in members}==set(allow)|{"manifest.json"},"Archive inventory")
        for item in manifest["members"]:
            data=tar.extractfile(item["path"]).read()
            require(len(data)==item["bytes"] and hashlib.sha256(data).hexdigest()==item["sha256"],"Archive digest")
        require(tar.extractfile("manifest.json").read()==blob,"Manifest digest")
    score_doc=read(run_dir/"score.json")
    # Strict public scalar allowlist, never publish group IDs, source, model
    # response, private paths or provider diagnostics.
    public={"schema":SCHEMA,"source":plan["source"]["commit"],"runtime":plan["runtime"]["identity"],
            "plan_sha256":a.plan_sha256,"grades_sha256":a.grades_sha256,
            "status":result["status"],"natural_full":plan["natural_full"],
            "group_counts":dict(Counter(g["cohort"] for g in plan["groups"])),
            "cost":result["cost"],"physical_calls_reserved":result["physical_calls_reserved"],
            "native_terminal_ids":result["native_terminal_ids"],"elapsed_s":result["elapsed_s"],
            "pending_native_intent":result["pending_native_intent"],
            "counts":score_doc["counts"],"originals_preserved":read(run_dir/"preservation.json")["unchanged"],
            "private_attachment":{"bytes":archive.stat().st_size,"sha256":sha_file(archive),
                                  "manifest_sha256":hashlib.sha256(blob).hexdigest(),
                                  "regular_members":len(allow)+1},
            "assessment":"PENDING_CENTRAL_ADJUDICATION_PRE_GUARD_ONLY"}
    write_new(a.public_summary,public)


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="mode",required=True)
    p=sub.add_parser("prepare")
    for key in ("root","commit","inventory","inventory-sha256","registry","registry-sha256","output"):
        p.add_argument("--"+key,required=True)
    p=sub.add_parser("run")
    for key in ("root","commit","inventory","registry","plan","plan-sha256","grades","grades-sha256","output"):
        p.add_argument("--"+key,required=True)
    p.add_argument("--confirm-live",action="store_true")
    p=sub.add_parser("seal")
    for key in ("plan","plan-sha256","grades","grades-sha256","run","archive","public-summary"):
        p.add_argument("--"+key,required=True)
    a=parser.parse_args()
    {"prepare":prepare,"run":run,"seal":seal}[a.mode](a)


if __name__=="__main__":
    main()

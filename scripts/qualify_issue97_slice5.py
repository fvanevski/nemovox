"""Slice 5: targeted typed physical authority, using authenticated Slice 4 inputs.

Two fixed matched pairs and one plain/measured realization, no new media,
no general semantic resampling. Historical responses remain historical.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile

from nvidia_transcribe import allocation_physics as physics, physical_authority as authority
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.review_execution import (
    TYPED_PHYSICAL_GUIDANCE, comparison_ownership, keyed_decisions, keyed_schema,
    upgrade_physical_comparison,
)
from scripts.issue97_preflight import complete_groups
from scripts.qualify_issue97 import LIMITS, Ledger, assess_projection, comparator_run, realize, safe_root, source
from scripts.qualify_practical_review import private_dir, stable_read, observe_runtime
from scripts.reference_qc import read, require, sha_file, write_new

SCHEMA="nemovox-97-slice5/v1"
ARCHIVE_SHA="9654d756abb3f38eb44058a20f41433456d33e5ce64a5553c0d3d5928b5cc70b"
MANIFEST_SHA="25f244bd453370041533a5b32832565bab029af366a7564b408bf60303e5f1b5"
PLAN_SHA="2999a1fbc6acf605ebee95b5447d0830d315a39a035ff76e6a4e87e575aa5d50"
PRODUCER="ade7fdeeb6781eb8f47c04dfe3a9f0881af5f0b3"
TREE="329c1a9a241631190b4f7aea55fa1c99283dc7bc"
REGISTRY_SHA="16ed15f793c44070459ba8bd9afa07fd5ca0cfba49115585d8e268b7642eff30"
ARMS=("plain","measured")
ACTUAL="run/compact-pack/measured/"


def prior_inputs(path):
    require(sha_file(path)==ARCHIVE_SHA,"Prior Slice 4 archive identity")
    with tarfile.open(path,"r:gz") as archive:
        members=archive.getmembers()
        names=[m.name for m in members]
        require(len(names)==len(set(names))==99 and
                all(m.isfile() and not PurePosixPath(m.name).is_absolute()
                    and ".." not in PurePosixPath(m.name).parts
                    and str(PurePosixPath(m.name))==m.name for m in members),
                "Unsafe private archive inventory")
        raw=archive.extractfile("manifest.json").read()
        require(hashlib.sha256(raw).hexdigest()==MANIFEST_SHA,"Manifest identity")
        manifest=json.loads(raw)
        items={x["path"]:x for x in manifest["members"]}
        require(manifest["source_commit"]==PRODUCER and manifest["source_tree"]==TREE
                and manifest["plan_sha256"]==PLAN_SHA and manifest["registry_sha256"]==REGISTRY_SHA
                and len(items)==len(manifest["members"])==manifest["payload_count"]==98
                and set(items)==set(names)-{"manifest.json"},"Manifest coverage")
        data={}
        for name,item in items.items():
            raw=archive.extractfile(name).read()
            require(len(raw)==item["bytes"] and hashlib.sha256(raw).hexdigest()==item["sha256"],
                    "Prior archive member mismatch")
            if name.endswith(".json"):
                data[name]=json.loads(raw)
    prior=data["plan/plan.json"]
    require(sha_file(path)==ARCHIVE_SHA and prior["source_commit"]==PRODUCER
            and prior["registry_sha256"]==REGISTRY_SHA and prior["native_natural_status"]=="not_available"
            and len(prior["cohorts"])==1 and prior["cohorts"][0]["label"]=="compact-pack",
            "Prior plan scope")
    require(items["plan/plan.json"]["sha256"]==PLAN_SHA,"Prior plan identity")
    return data


def parts(wire):
    return json.loads(wire["messages"][-1]["content"]),wire["response_format"]["schema"]


def pair(label,control):
    payload,schema=parts(control)
    aliases,rows,owners=comparison_ownership(payload,schema)
    candidate=deepcopy(control)
    candidate["messages"],candidate["response_format"]["schema"]=upgrade_physical_comparison(
        control["messages"],schema)
    new,new_schema=parts(candidate)
    require(comparison_ownership(new,new_schema)==(aliases,rows,owners)
            and new==payload and len(owners)<=LIMITS["owners_per_comparison"],"Changed comparison inputs")
    require({k:v for k,v in control.items() if k not in ("messages","response_format")}==
            {k:v for k,v in candidate.items() if k not in ("messages","response_format")},
            "Changed decoding controls")
    return {"label":label,"control":deepcopy(control),"candidate":candidate,"owners":owners,
            "scope":"Exact exposed alternatives; typed adequacy and binding physical authority only"}


def frozen_pairs(data):
    old={p["label"]:p for p in data["plan/plan.json"]["pairs"]}
    return [pair("retained-authored-compact-pack",old["compact-pack"]["candidate"]),
            pair("retained-realized-compact-pack",data[ACTUAL+"call-002.intent.json"]["kwargs"])]


def offline_controls(data,pairs):
    """Use actual old findings/proofs with explicitly synthetic typed fields.

    These are deterministic authority controls, NEVER native observations of
    the successor schema. Do not alter, regenerate or relabel the old response.
    """
    actual=pairs[1]
    payload,schema=parts(actual["control"])
    aliases,_,owners=comparison_ownership(payload,schema)
    old=data[ACTUAL+"call-002.terminal.json"]["response"]
    baseline=keyed_decisions(old,aliases,schema=schema,payload=payload)
    require(all(v["choice"]=="proposal" for v in baseline.values()),"Historical selection drift")
    measurements={aliases[b["key"]]:b["physical_contrast"] for b in payload["ordered_passage"] if "key" in b}
    require([measurements[k]["protected_gain"] for k in aliases.values()]==[True,True,False]
            and "new_display_time" in measurements["P3"]["formats"]["ass"]["reasons"],
            "Retained physical contrast drift")
    new,new_schema=parts(actual["candidate"])
    try:
        keyed_decisions(old,aliases,schema=new_schema,payload=new)
    except ValueError:
        missing_rejected=True
    else:
        raise ValueError("Missing typed adequacy accepted")
    fixture=deepcopy(old)
    body=json.loads(fixture["choices"][0]["message"]["content"])
    for decision in body["decisions"].values():
        decision["allocation_adequacy"]={side:{"status":"supported",
            "basis":"Synthetic positive adequacy for deterministic authority control only."}
            for side in ("original","proposal")}
    fixture["choices"][0]["message"]["content"]=json.dumps(body)
    changed=keyed_decisions(fixture,aliases,schema=new_schema,payload=new)
    require([changed[k]["selection_authority"] for k in aliases.values()]==[
        "measured_physical","measured_physical","primary"],"Failed measured authority regression")
    # F01 remains an exposed unresolved diagnostic, not a new native trial.
    f01=next(p["candidate"] for p in data["plan/plan.json"]["pairs"] if p["label"]=="F01")
    stored=data["run/matched/pair-02-candidate.json"]
    p,s=parts(f01)
    a,_,_=comparison_ownership(p,s)
    f01_reply=data[f'run/matched/call-{stored["call"]:03d}.terminal.json']["response"]
    require(keyed_decisions(f01_reply,a,schema=s,payload=p)==stored["decisions"],
            "Retained F01 read-only interpretation changed")
    return {"scope":"offline synthetic typed controls over actual historical response and physical proofs",
            "native_calls":0,"old_response_missing_typed_rejected":missing_rejected,
            "original_selection":{k:v["choice"] for k,v in baseline.items()},
            "synthetic_typed_authority":{k:v["selection_authority"] for k,v in changed.items()},
            "adverse_P3_preview_preserved":True,"F01_historical_decision_preserved":True}


def verify_plan(plan,data,commit):
    require(plan["schema"]==SCHEMA and plan["source_commit"]==commit
            and plan["prior_plan_sha256"]==PLAN_SHA and plan["registry_sha256"]==REGISTRY_SHA
            and plan["limits"]==LIMITS and plan["arms"]==list(ARMS)
            and plan["pairs"]==frozen_pairs(data)
            and plan["cohorts"]==data["plan/plan.json"]["cohorts"]
            and plan["native_natural_status"]=="not_available","Frozen Slice 5 plan mismatch")


def prepare(args):
    execution=source(args.root,args.commit)
    data=prior_inputs(args.archive)
    require(sha_file(args.registry)==REGISTRY_SHA,"Registry changed")
    root=safe_root(args.output)
    pairs=frozen_pairs(data)
    write_new(root/"offline-controls.json",offline_controls(data,pairs))
    resource=load_model_resources(args.registry).resolve("translation_review",require_local_paths=True)
    runtime=observe_runtime(resource,root/"runtime-observation.json")
    require(sha_file(args.registry)==REGISTRY_SHA,"Registry changed during preparation")
    plan={"schema":SCHEMA,"source":execution,"source_commit":args.commit,
          "prior_plan_sha256":PLAN_SHA,"registry_sha256":REGISTRY_SHA,"runtime":runtime,
          "limits":LIMITS,"pairs":pairs,"cohorts":data["plan/plan.json"]["cohorts"],
          "arms":list(ARMS),"native_natural_status":"not_available"}
    verify_plan(plan,data,args.commit)
    write_new(root/"plan.json",plan)
    print(json.dumps({"plan_sha256":sha_file(root/"plan.json"),"pairs":len(pairs),"offline_controls":"passed"}))


def realization_isolation(directory):
    def wires(arm):
        proposal,compare=[],[]
        for path in sorted((directory/arm).glob("call-*.intent.json")):
            wire=read(path)["kwargs"]
            payload,_=parts(wire)
            (proposal if "target_utterances" in payload else compare).append(wire)
        return proposal,compare
    a,b=wires("plain"),wires("measured")
    normalized=deepcopy(b[1])
    for wire in normalized:
        payload,schema=parts(wire)
        aliases,_,_=comparison_ownership(payload,schema)
        for block in payload["ordered_passage"]:
            block.pop("physical_contrast",None)
        wire["response_format"]["schema"]=keyed_schema(list(aliases.values()),explicit_materiality=True)[1]
        wire["messages"][-1]["content"]=json.dumps(payload,ensure_ascii=False,separators=(",",":"))
        wire["messages"][0]["content"]=wire["messages"][0]["content"].replace(TYPED_PHYSICAL_GUIDANCE,"",1)
    return {"proposal_wire_equal":bool(a[0]) and a[0]==b[0],
            "comparison_equal_except_authority":bool(a[1]) and a[1]==normalized,
            "plain_counts":[len(x) for x in a],"measured_counts":[len(x) for x in b],
            "scope":"Unequal generated alternatives are not isolated comparator evidence"}


def delivery_summary(cohort,arms):
    measured=arms["measured"]
    a,b=arms["plain"]["physical"],measured["physical"]
    record=measured["report"].get("physical_reconciliation")
    count=0
    actual=False
    if record is not None:
        count=authority.validate_final_record(measured["selected"],record,
                    measured["report"]["physical_context_sha256"])
        actual=count>0 and authority.geometry_identity(b)==record["final_geometry_sha256"]
    return {"retained_measured_owners":count,"actual_geometry_verified":actual,
            "reconciliation":record,"physical_authority_gate":bool(count and actual),
            "whole_paired_diagnostic":physics.allocation_gain(a,b,cohort["targets"]),
            "paired_owner_diagnostics":[physics.allocation_gain(a,b,members)
                for members in complete_groups(cohort)],
            "scope":"Binding physical protection is measured against the actual semantic-only baseline "
                    "and sequential combined render; independent adequacy remains required. "
                    "Paired plain/measured geometry is diagnostic when alternatives differ."}


def run(args):
    require(args.confirm_live,"Explicit native execution authorization required")
    source(args.root,args.commit)
    data=prior_inputs(args.archive)
    plan=stable_read(args.plan,args.plan_sha256)
    verify_plan(plan,data,args.commit)
    require(sha_file(args.registry)==REGISTRY_SHA,"Registry changed")
    resource=load_model_resources(args.registry).resolve("translation_review",require_local_paths=True)
    root=safe_root(args.output)
    ledger=Ledger()
    matched=[]
    realized={}
    outcome="incomplete"
    try:
        matched=comparator_run(private_dir(root/"matched"),plan,resource,ledger)
        write_new(root/"matched-summary.json",matched)
        cohort=plan["cohorts"][0]
        directory=private_dir(root/cohort["label"])
        arms=realized[cohort["label"]]={}
        for arm in ARMS:
            arms[arm]=realize(private_dir(directory/arm),cohort,"integrated",plan,resource,ledger,
                              measure_physical=arm=="measured")
        write_new(directory/"realization-isolation.json",realization_isolation(directory))
        write_new(directory/"physical-authority.json",delivery_summary(cohort,arms))
        outcome="executed_pending_independent_assessment"
    finally:
        try:
            assess_projection(root,plan,matched,realized)
        finally:
            write_new(root/"campaign.json",{"status":outcome,"source_commit":args.commit,
                "plan_sha256":args.plan_sha256,"cost":ledger.report(),"acceptance":"not_adjudicated",
                "registry_unchanged":sha_file(args.registry)==REGISTRY_SHA,
                "native_natural_status":"not_available"})
    print(json.dumps({"status":outcome,"cost":ledger.report(),"semantic_acceptance":"pending"}))


def main():
    parser=argparse.ArgumentParser()
    subs=parser.add_subparsers(dest="action",required=True)
    for name in ("prepare","run"):
        p=subs.add_parser(name)
        for arg in ("root","commit","registry","archive","output"):
            p.add_argument("--"+arg,required=True)
        if name=="run":
            p.add_argument("--plan",required=True)
            p.add_argument("--plan-sha256",required=True)
            p.add_argument("--confirm-live",action="store_true")
    args=parser.parse_args()
    (prepare if args.action=="prepare" else run)(args)


if __name__=="__main__":
    main()

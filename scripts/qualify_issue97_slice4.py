"""Slice 4: one bounded matched representation/measurement and realization study.

No acquisition, answer-key injection, resampling or promotion. Prior live results
are immutable evidence, not substituted for a fresh matched control.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile

from nvidia_transcribe import allocation_physics as physics
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.review_execution import (
    ALLOCATION_GUIDANCE, CURRENT_FINDINGS_BINDING, FINDINGS_BINDING, MEASURED_GUIDANCE,
    COMPARATIVE_ENTAILMENT_GUIDANCE, validate_comparison_instruction,
    comparison_ownership, keyed_schema, strengthen_comparison,
)
from nvidia_transcribe.subtitles import SubtitleConfig
from nvidia_transcribe.translation_review import review_translated_utterances
from scripts.issue97_preflight import complete_groups, paired_owner_delivery, synthetic_scene
from scripts.qualify_issue97 import (Capture, LIMITS, Ledger, assess_projection,
    comparator_run, config, realize, safe_root, source)
from scripts.qualify_practical_review import private_dir, stable_read, observe_runtime
from scripts.reference_qc import read, require, sha_file, write_new

SCHEMA = "nemovox-97-slice4/v1"
PRIOR_SHA = "b97092311375842a42ddc375b536bacb29e364a55be1aa80705c0da48824bed4"
MANIFEST_SHA = "bd884cf5dd47260f922e11a186d348e71d3ab6af2a60dbb7ea20783b5091ddd8"
PRIOR_PLAN_SHA = "795b2abbc571b02055c8e6579e0c1244953c8bc6615811af0e61e1f2ee308285"
PRIOR_SOURCE = "f134b402b3cf9258384135b1c3967af58ce847bd"
PRIOR_TREE = "360502dc9551b4b61175631eb5cfac7a37357136"
REGISTRY_SHA = "16ed15f793c44070459ba8bd9afa07fd5ca0cfba49115585d8e268b7642eff30"
RETAINED = ("A11+A12+A13","A15+A17+A18","F01","F02","compact-pack")
HELDOUT = ("slice4-fr-heldout","slice4-ja-heldout")
ARMS = ("plain","measured")


def prior_plan(path):
    require(sha_file(path)==PRIOR_SHA,"Prior runtime archive identity")
    with tarfile.open(path,"r:gz") as archive:
        members=archive.getmembers()
        names=[m.name for m in members]
        require(len(names)==len(set(names))==139 and
                all(m.isfile() and not PurePosixPath(m.name).is_absolute()
                    and ".." not in PurePosixPath(m.name).parts
                    and str(PurePosixPath(m.name))==m.name for m in members),
                "Unsafe private archive inventory")
        raw=archive.extractfile("manifest.json").read()
        require(hashlib.sha256(raw).hexdigest()==MANIFEST_SHA,"Manifest identity")
        manifest=json.loads(raw)
        items={x["path"]:x for x in manifest["files"]}
        require(manifest["source_commit"]==PRIOR_SOURCE and manifest["source_tree"]==PRIOR_TREE
                and len(items)==len(manifest["files"])==manifest["payload_count"]==138
                and set(items)==set(names)-{"manifest.json"},"Manifest coverage")
        for name,item in items.items():
            data=archive.extractfile(name).read()
            require(len(data)==item["bytes"] and hashlib.sha256(data).hexdigest()==item["sha256"],
                    "Prior archive member mismatch")
        raw=archive.extractfile("t4/plan/plan.json").read()
        require(hashlib.sha256(raw).hexdigest()==PRIOR_PLAN_SHA,"Prior plan identity")
        plan=json.loads(raw)
    require(sha_file(path)==PRIOR_SHA and plan["source_commit"]==PRIOR_SOURCE
            and plan["registry_sha256"]==REGISTRY_SHA and plan["native_natural_status"]=="not_available"
            and len(plan["cohorts"])==1 and plan["cohorts"][0]["label"]=="compact-pack",
            "Prior plan scope")
    return plan


def wire_parts(wire):
    payload=json.loads(wire["messages"][-1]["content"])
    return payload,wire["response_format"]["schema"]


def pair(label,control,measurements=None):
    payload,schema=wire_parts(control)
    aliases,rows,owners=comparison_ownership(payload,schema)
    require(1<=len(aliases)<=LIMITS["owners_per_comparison"],"Owner bound")
    candidate=deepcopy(control)
    candidate["messages"],candidate["response_format"]["schema"]=strengthen_comparison(
        control["messages"],schema,measurements=measurements)
    new,new_schema=wire_parts(candidate)
    require(comparison_ownership(new,new_schema)==(aliases,rows,owners),"Changed comparison inputs")
    require({k:v for k,v in control.items() if k not in ("messages","response_format")}==
            {k:v for k,v in candidate.items() if k not in ("messages","response_format")},
            "Changed decoding controls")
    return {"label":label,"control":deepcopy(control),"candidate":candidate,"owners":owners,
            "scope":"fixed alternatives; explicit materiality and joined allocation; measured evidence only where present"}


def novel_pair(spec):
    cohort,alternatives=synthetic_scene(spec)
    capture=Capture(alternatives)
    _,report=review_translated_utterances(deepcopy(cohort["rows"]),source_language=cohort["language"],
        config=config(),text_client=capture,resume=False,target_utterance_ids=set(cohort["targets"]))
    require(report["status"]=="completed" and len(capture.wires)==1,"Novel canonical capture")
    # This is the original #97 representation intervention, not a #108 trial.
    # Authenticate the captured current instruction and remove only the later
    # instruction delta before reconstructing the pre-D2 matched pair.
    current=deepcopy(capture.wires[0])
    validate_comparison_instruction(current["messages"])
    current["messages"][0]["content"]=current["messages"][0]["content"].replace(
        ALLOCATION_GUIDANCE+COMPARATIVE_ENTAILMENT_GUIDANCE,ALLOCATION_GUIDANCE,1)
    control=deepcopy(current)
    payload,schema=wire_parts(control)
    aliases,_,_=comparison_ownership(payload,schema)
    for block in payload["ordered_passage"]:
        block.pop("joined_english",None)
    control["response_format"]["schema"]=keyed_schema(list(aliases.values()))[1]
    control["messages"][-1]["content"]=json.dumps(payload,ensure_ascii=False,separators=(",",":"))
    system=control["messages"][0]["content"]
    require(system.count(CURRENT_FINDINGS_BINDING)==1 and system.endswith(ALLOCATION_GUIDANCE),
            "Current comparison instruction binding")
    control["messages"][0]["content"]=system.removesuffix(ALLOCATION_GUIDANCE).replace(
        CURRENT_FINDINGS_BINDING,FINDINGS_BINDING,1)
    result=pair(spec["id"],control)
    require(result["candidate"]==current,"Novel comparison reconstruction")
    return result


def fixed_measurements(cohort,wire):
    context=physics.physical_context_for(cohort["contract"],cohort["rows"],
        SubtitleConfig(**cohort["render_config"]),cohort["observations"])
    require(context is not None,"Physical admission absent")
    payload,schema=wire_parts(wire)
    aliases,_,owners=comparison_ownership(payload,schema)
    results={}
    for block in payload["ordered_passage"]:
        if "key" not in block:
            continue
        owner=aliases[block["key"]]
        result=context.measure(owners[owner],[r["proposed_translation"] for r in block["constituents"]])
        if result is not None:
            results[owner]=result
    return results,{"owner_attempts":context.attempted,"abstentions":context.abstentions}


def verify_plan(plan,prior,fixture,commit):
    require(plan["schema"]==SCHEMA and plan["source_commit"]==commit
            and plan["prior_plan_sha256"]==PRIOR_PLAN_SHA and plan["registry_sha256"]==REGISTRY_SHA
            and plan["fixture_sha256"]==sha_file(fixture) and plan["limits"]==LIMITS
            and plan["arms"]==list(ARMS) and plan["cohorts"]==prior["cohorts"]
            and plan["native_natural_status"]=="not_available"
            and [x["label"] for x in plan["pairs"]]==list(RETAINED+HELDOUT),
            "Frozen plan scope")
    old={x["label"]:x for x in prior["pairs"]}
    for item in plan["pairs"]:
        label=item["label"]
        control=item["control"]
        payload,schema=wire_parts(item["candidate"])
        aliases,_,_=comparison_ownership(payload,schema)
        measured={aliases[b["key"]]:b["physical_contrast"] for b in payload["ordered_passage"]
                  if "physical_contrast" in b}
        require(item==pair(label,control,measured),"Frozen pair mismatch")
        if label in RETAINED:
            require(control==old[label]["candidate"],"Retained wire drift")
        require(not measured or label=="compact-pack","Unplanned physical comparison")
        if label=="compact-pack":
            require(any(m["protected_gain"] for m in measured.values()),"No measured fixed opportunity")


def prepare(args):
    execution=source(args.root,args.commit)
    prior=prior_plan(args.archive)
    require(sha_file(args.registry)==REGISTRY_SHA,"Registry changed")
    root=safe_root(args.output)
    fixture=Path(args.root)/".handoff/issue-97/slice-4-synthetic.json"
    suite=read(fixture)
    require(suite["schema"]=="nemovox-97-slice4-synthetic/v1" and
            tuple(x["id"] for x in suite["packs"])==HELDOUT,"Novel fixture scope")
    old={x["label"]:x for x in prior["pairs"]}
    measured,receipt=fixed_measurements(prior["cohorts"][0],old["compact-pack"]["candidate"])
    write_new(root/"fixed-physical.json",{"measurements":measured,**receipt})
    pairs=[pair(label,old[label]["candidate"],measured if label=="compact-pack" else None)
           for label in RETAINED]+[novel_pair(spec) for spec in suite["packs"]]
    resource=load_model_resources(args.registry).resolve("translation_review",require_local_paths=True)
    runtime=observe_runtime(resource,root/"runtime-observation.json")
    require(sha_file(args.registry)==REGISTRY_SHA,"Registry changed during preparation")
    plan={"schema":SCHEMA,"source":execution,"source_commit":args.commit,
          "prior_plan_sha256":PRIOR_PLAN_SHA,"registry_sha256":REGISTRY_SHA,
          "fixture_sha256":sha_file(fixture),"runtime":runtime,"limits":LIMITS,
          "pairs":pairs,"cohorts":prior["cohorts"],"arms":list(ARMS),
          "native_natural_status":"not_available"}
    verify_plan(plan,prior,fixture,args.commit)
    write_new(root/"plan.json",plan)
    print(json.dumps({"plan_sha256":sha_file(root/"plan.json"),"pairs":len(pairs),
                      "measured_fixed_owners":len(measured)}))


def realization_isolation(directory):
    def wires(arm):
        proposal,compare=[],[]
        for path in sorted((directory/arm).glob("call-*.intent.json")):
            wire=read(path)["kwargs"]
            payload,schema=wire_parts(wire)
            if "target_utterances" in payload:
                proposal.append(wire)
            else:
                compare.append(wire)
        return proposal,compare
    a,b=wires("plain"),wires("measured")
    normalized=deepcopy(b[1])
    for wire in normalized:
        payload,_=wire_parts(wire)
        for block in payload["ordered_passage"]:
            block.pop("physical_contrast",None)
        wire["messages"][-1]["content"]=json.dumps(payload,ensure_ascii=False,separators=(",",":"))
        wire["messages"][0]["content"]=wire["messages"][0]["content"].replace(MEASURED_GUIDANCE,"",1)
    return {"proposal_wire_equal":bool(a[0]) and a[0]==b[0],
            "comparison_equal_except_measurements":bool(a[1]) and a[1]==normalized,
            "plain_counts":[len(x) for x in a],"measured_counts":[len(x) for x in b],
            "scope":"Actual generation can diverge; unequal alternatives are not isolated comparator evidence"}


def physical_pairs(directory,cohort,arms):
    a,b=arms["plain"]["physical"],arms["measured"]["physical"]
    groups=[physics.allocation_gain(a,b,ids) for ids in complete_groups(cohort)]
    whole=physics.allocation_gain(a,b,cohort["targets"])
    isolated=paired_owner_delivery(directory,cohort,{"control":arms["plain"],"integrated":arms["measured"]})
    nonworse=all(not v["material_worsening"] for g in groups for v in g["formats"].values())
    good=any(d["gain"]["physical_gain"] and any(v["gain"] for v in g["formats"].values())
             for d,g in zip(isolated,groups,strict=True))
    protected=all(v["protected"] for v in whole["formats"].values())
    return {"groups":groups,"isolated_owner_diagnostics":isolated,"whole_target_set":whole,
            "every_owner_nonworse":nonworse,"physical_gate":nonworse and good and protected,
            "scope":"Actual paired delivery plus isolated diagnostic; semantic acceptance separately required"}


def run(args):
    require(args.confirm_live,"Explicit native execution authorization required")
    source(args.root,args.commit)
    prior=prior_plan(args.archive)
    plan=stable_read(args.plan,args.plan_sha256)
    verify_plan(plan,prior,Path(args.root)/".handoff/issue-97/slice-4-synthetic.json",args.commit)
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
        write_new(directory/"physical-pairs.json",physical_pairs(directory,cohort,arms))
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

"""Final #92 B2R synthetic-first qualification; actual ordinary incumbent and bounded B/C.

No production defaults are changed by this runner. All cohorts, answer criteria,
ordinary outputs and nominations are frozen before supplementary treatment.
"""
from __future__ import annotations
import argparse
from collections import Counter
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import tarfile
import time

from nvidia_transcribe import adaptive_realization as ar, connected_units
from nvidia_transcribe.ninfer_native_contract import NInferAttemptJournal
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.review_projection import replay_comparisons
from nvidia_transcribe.translation_review import review_translated_utterances
from scripts import qualify_source_realization as q
from scripts.reference_qc import read, require, sha_file, write_new
from scripts.qualify_practical_review import primary_rows, immutable, lifecycle_projection
from scripts.native_cost_receipt import cost_receipt

SCHEMA = "nemovox-92-b2r/v1"
FIXTURE = ".handoff/issue-92/b2r-fixtures.json"
PRIOR_B2 = "d9030d2f79a3c86a0c469f36cee57961cd7ca52b480eaaaf1d5aa973809cdf96"
PRIOR_B2_MANIFEST = "79a94fe324223fcb99b9f11c939885c4eb8f473f334d6235e651a036970dac4d"
LIMITS = {"physical_per_cell":16, "physical_total":144, "work_per_cell":360000,
          "work_total":2200000, "native_wall_per_cell":420, "native_wall_total":2400,
          "elapsed_total":5400, "timeout_s":180, "verified_error_continuations":0}
SCREEN = {"minimum_distinct_synthetic_tested_groups_per_class":2,
          "minimum_synthetic_material_repairs_vs_nominated":1,
          "minimum_net_repairs_vs_ordinary":1,
          "minimum_distinct_repaired_groups_combined":2,
          "protected_or_core_or_critical_regressions_max":0,
          "other_noncritical_regressions_on_defective_unprotected_max":1,
          "natural_families_min":0,
          "prefer_lower_cost_B_unless_C_incremental_material_gain":True,
          "optional_invalid_terminal_safe_fallback_allowed":True,
          "job_policy":ar.POLICY}
ARMS = ("A0","A","B","C")


def exposure(a2r,b1,b2):
    prior = q.prior_exposures(a2r,b1)
    require(Path(b2).stat().st_size==357109 and sha_file(b2)==PRIOR_B2,
            "Prior B2 archive identity")
    with tarfile.open(b2,"r:gz") as t:
        members=t.getmembers()
        require(len(members)==148 and len({m.name for m in members})==148
                and all(m.isfile() for m in members),"Prior B2 member inventory")
        blob=t.extractfile("manifest.json").read()
        require(q.sha(blob)==PRIOR_B2_MANIFEST,"Prior B2 manifest")
        doc=json.loads(blob)
        require(len(doc["members"])==147 and
                {x["path"] for x in doc["members"]}|{"manifest.json"}==
                {m.name for m in members},"Prior B2 manifest coverage")
        for m in doc["members"]:
            raw=t.extractfile(m["path"]).read()
            require(len(raw)==m["bytes"] and q.sha(raw)==m["sha256"],"Prior B2 payload")
        plan=json.load(t.extractfile("plan.json"))
    for g in plan["groups"]:
        if g["cohort"]=="natural":
            prior.append({k:g[k] for k in ("parent_media_sha256","family_sha256")}
                         |{"evidence_sha256":PRIOR_B2})
    return prior


def authored(root):
    doc=read(Path(root)/FIXTURE)
    require(doc["schema"]==SCHEMA and len(doc["groups"])==12,"Frozen fixture schema")
    for group in doc["groups"]:
        rows=[]
        for i,(speaker,src,mt) in enumerate(group["rows"]):
            rows.append({"id":"event-%05d"%i,"source_text":src,"machine_translated_text":mt,
                "translated_text":mt,"speaker_id":speaker,"source_start":1.+2.2*i,
                "source_end":3.+2.2*i,"timestamp_provenance":{"backend":"moss_events",
                    "native_event_index":i,"timing_status":"authored_fixture"}})
        for spec in group.get("joint",[]):
            chunk=[rows[i] for i in spec["indices"]]
            candidate={**connected_units.request_record(chunk,[]),
                       "joint_mt":spec["joint_mt"],"joint_input_tokens":20}
            for row in chunk:
                row["translation_unit_candidate"]=deepcopy(candidate)
        partitions=connected_units.groups(rows)
        require([c["ids"] for c in group["criteria"]]==partitions,"Fixture criteria ownership")
        contract={"source":{"content_sha256":digest(["authored_no_media",group["id"]])},
                  "source_language":group["language"],"utterances":rows}
        labels={group["id"]+":"+":".join(ar.owner_ids(rows,c["ids"])):
                {"gradable":True,"protected":c["protected"],"checks":c["checks"]}
                for c in group["criteria"]}
        yield group["id"],group["family"],contract,list(range(len(rows))),labels


def scan_window(rows):
    """Frozen chronological scan; select later interventions only by actual nomination."""
    indices=[]
    for group in connected_units.groups(rows):
        if any(connected_units.interval(rows[i]) is None for i in group):
            continue
        if len(indices)+len(group)>24:
            break
        indices.extend(group)
    require(len(indices)>=6,"Insufficient bounded natural scan")
    require(all(connected_units.interval(rows[i]) is not None for i in indices),
            "Natural scan geometry")
    return indices


def prepare(args):
    src=q.exact_source(args.root,args.commit)
    require(args.confirm_preparation,"Explicit preparation authorization required")
    inv=q.stable_read(args.inventory,args.inventory_sha256)
    prior=exposure(args.a2r,args.b1,args.b2)
    require(inv["schema"]==SCHEMA,"Inventory schema")
    possible,rejected=q.choose({**inv,"schema":q.SCHEMA},prior)
    selected=[]
    for lang in ("zh","ja"):
        options=[x for x in possible if x["language"]==lang]
        if options:
            selected.append(options[0])
    root=q.private_dir(args.output)
    regsha=sha_file(args.registry)
    resources,bindings=q.resource_state(args.registry,regsha)
    runtime=q.observe_runtime(resources["translation_review"],root/"runtime-observation.json")
    admissions=[q.parent_admission(x) for x in selected]
    write_new(root/"inventory.json",inv)
    write_new(root/"preparation-plan.json",{"schema":SCHEMA,"source":src,
        "inventory_sha256":args.inventory_sha256,"inventory_copy_sha256":sha_file(root/"inventory.json"),
        "exposed":inv["exposed"],
        "selected":admissions,"rejections":rejected,
        "prior_archives":{"a2r":str(Path(args.a2r).resolve()),"b1":str(Path(args.b1).resolve()),
                          "b2":str(Path(args.b2).resolve())},
        "registry_sha256":regsha,"bindings":bindings,"runtime":runtime,
        "max_fresh_parents":2,"excerpt_seconds":120,"natural_scan_max":24})
    groups=[];packets=[];synthetic_labels={}
    def add(gid,family,contract,indices,labels=None,ad=None):
        rows=primary_rows(contract)
        cp=root/(gid+".json")
        write_new(cp,{**contract,"utterances":rows})
        g={"id":gid,"cohort":"synthetic" if labels is not None else "natural",
            "family":family,"language":contract["source_language"],"indices":indices,
            "contract":cp.name,"contract_sha256":sha_file(cp)}
        if ad is not None:
            g.update({k:ad["item"][k] for k in ("parent_media_sha256","family_sha256")})
            g["pool_summary_sha256"]=sha_file(root/gid/"pool-summary.json")
        groups.append(g)
        packet=q.source_packet(gid,contract,indices)
        if labels is not None:
            packet["frozen_authored_criteria"]=labels
            synthetic_labels.update(labels)
        packets.append(packet)
    for gid,family,c,idx,labels in authored(args.root):
        add(gid,family,c,idx,labels)
    failure=None;started=time.monotonic()
    try:
        for i,ad in enumerate(admissions,1):
            gid="natural-%02d"%i
            d=q.private_dir(root/gid);item=ad["item"]
            if item["input_kind"]=="retained":
                contract,mt=q.retained_admitted(item)
                require(len(contract["utterances"])<=600 and
                        (contract.get("translation_review") or {}).get("status")=="disabled",
                        "Retained input not bounded pre-review source/MT")
                proof=Path(item["lineage_evidence"]).read_bytes()
                require(q.sha(proof)==item["lineage_evidence_sha256"],"Lineage drift")
                (d/"lineage.json").write_bytes(proof)
                write_new(d/"pool-summary.json",{"parent_media_sha256":item["parent_media_sha256"],
                    "family_sha256":item["family_sha256"],"status":"retained_source_mt",
                    "contract_sha256":item["contract_sha256"],"checkpoint_sha256":item["checkpoint_sha256"],
                    "mt_inventory_sha256":digest(mt)})
            else:
                contract,_=q.prepare_pool(ad,d,resources,runtime,args.registry,regsha,bindings,started)
            add(gid,item["family_sha256"],contract,scan_window(contract["utterances"]),ad=ad)
    except Exception as exc:
        failure=type(exc).__name__
        write_new(root/"preparation-failure.json",{"status":"failed_no_substitution",
                                                   "error_type":failure})
        raise
    finally:
        write_new(root/"source-packet.json",{"schema":SCHEMA,"groups":packets,
                    "source_truth_accepted":False,"synthetic_labels":synthetic_labels})
        write_new(root/"plan.json",{"schema":SCHEMA,"source":src,"groups":groups,
            "source_packet_sha256":sha_file(root/"source-packet.json"),
            "preparation_plan_sha256":sha_file(root/"preparation-plan.json"),
            "fixture_sha256":sha_file(Path(args.root)/FIXTURE),
            "registry_sha256":regsha,"bindings":bindings,"runtime":runtime,
            "limits":LIMITS,"screen":SCREEN,"preparation_failure":failure,
            "baseline_order":{g["id"]:(["A0","A"] if i%2==0 else ["A","A0"])
                              for i,g in enumerate(groups)}})


def plan_inputs(args):
    plan=q.stable_read(args.plan,args.plan_sha256);p=Path(args.plan).parent
    require(plan["schema"]==SCHEMA and plan["limits"]==LIMITS and plan["screen"]==SCREEN
            and not plan["preparation_failure"],"Frozen prospective plan")
    require(sha_file(p/"source-packet.json")==plan["source_packet_sha256"]
            and sha_file(p/"preparation-plan.json")==plan["preparation_plan_sha256"],
            "Frozen preparation drift")
    packet=read(p/"source-packet.json")
    labels=q.stable_read(args.source_labels,args.source_labels_sha256)
    require(labels["schema"]==SCHEMA and labels["source_packet_sha256"]==plan["source_packet_sha256"]
            and labels["before_any_baseline"] is True and
            isinstance(labels["assessor"],str) and labels["assessor"].strip(),"Source assessment binding")
    keys=q.keys_for(packet)
    require(set(labels["owners"])==set(keys),"Frozen owner coverage")
    for key,x in labels["owners"].items():
        require(set(x)=={"gradable","protected","checks"} and type(x["gradable"]) is bool
                and type(x["protected"]) is bool and isinstance(x["checks"],list)
                and len(x["checks"])<=12 and all(isinstance(c,str) and 0<len(c)<=1200 for c in x["checks"])
                and len(set(x["checks"]))==len(x["checks"])
                and (not x["gradable"] or x["checks"]),"Invalid frozen criteria")
        if key in packet["synthetic_labels"]:
            require(x==packet["synthetic_labels"][key],"Authored answer criteria changed")
    return plan,p,packet,labels


def runtime_inputs(args,plan):
    src=q.exact_source(args.root,args.commit)
    require(src["commit"]==plan["source"]["commit"]
            and sha_file(Path(args.root)/FIXTURE)==plan["fixture_sha256"],"Source drift")
    resources,bindings=q.resource_state(args.registry,plan["registry_sha256"])
    require(bindings==plan["bindings"],"Resource binding drift")
    return resources


def ledger_record(total):
    return {"physical":total.calls,"work_tokens":total.work,"native_wall_s":total.wall,
            "elapsed_s":time.monotonic()-total.started,
            "terminal_identities":[list(x) for x in sorted(total.identities)]}


def ledger_from(previous):
    total=q.Ledger();total.calls=previous["physical"];total.work=previous["work_tokens"]
    total.wall=previous["native_wall_s"];total.started-=previous["elapsed_s"]
    total.identities={tuple(x) for x in previous["terminal_identities"]}
    require(len(total.identities)==total.calls,"Unsettled prior call count")
    return total


def cell_cost(budget):
    return {"physical":budget.calls,"work_tokens":budget.work,"native_wall_s":budget.wall,
            "verified_error":budget.verified_error,"attempts":budget.receipts}


def ordinary(directory,contract,g,arm,resource,runtime,total):
    root=q.private_dir(directory/arm);checkpoint=root/"review.checkpoint.json"
    rows=contract["utterances"];ids={connected_units.uid(rows[i]) for i in g["indices"]}
    cfg=q.configuration("A");life=ModelLifecycle();budget=None
    try:
        with managed_text_client(life,resource,timeout_s=LIMITS["timeout_s"],
                                 reasoning_effort="xhigh",recover_verified_errors=False) as client:
            q.require_campaign_runtime(client,runtime)
            identity=client.execution_fingerprint;receipt=client.execution_receipt
            budget=q.Bounded(client,root,total,limits=LIMITS)
            out,report=review_translated_utterances(deepcopy(rows),source_language=g["language"],
                config=cfg,text_client=budget,checkpoint_path=checkpoint,resume=False,
                target_utterance_ids=ids,recording_media_sha256=contract["source"]["content_sha256"],
                nominate_source_opportunity=(arm=="A"))
    finally:
        write_new(root/"lifecycle.json",lifecycle_projection(life.selected_stages))
        if budget is not None:
            write_new(root/"cost.json",cell_cost(budget))
    NInferAttemptJournal(checkpoint).check_clear()
    require(budget is not None and not budget.verified_error and len(life.selected_stages)==1
            and life.selected_stages[0].get("gpu_restored") is True,"Ordinary release or native error")
    q.check_budget(total,budget)
    require(len(budget.receipts)==budget.calls,"Unsettled ordinary calls")
    require([cost_receipt(x) for x in report["native_attempts"]]==budget.receipts,
            "Ordinary native/application accounting mismatch")
    if report["status"]!="completed" or report["errors"]:
        result={"status":"invalid_ordinary_cell","report_status":report["status"],
                "error_count":len(report["errors"]),"cost":cell_cost(budget)}
        write_new(root/"result.json",result)
        return result
    require(life.selected_stages[0].get("stage_completed") is True,"Ordinary stage incomplete")
    proj=q.projection(contract,out,g["indices"])
    cp_sha=sha_file(checkpoint)
    replay=replay_comparisons({**contract,"utterances":out,"translation_review":report},read(checkpoint))
    class NoInference:
        execution_fingerprint=identity
        execution_receipt=receipt
        def complete(self,**kw):raise AssertionError("Offline continuation attempted inference")
    again,rep=review_translated_utterances(deepcopy(rows),source_language=g["language"],
        config=cfg,text_client=NoInference(),checkpoint_path=checkpoint,resume=True,
        target_utterance_ids=ids,recording_media_sha256=contract["source"]["content_sha256"],
        nominate_source_opportunity=(arm=="A"))
    require(again==out and rep["api_calls"]==0 and sha_file(checkpoint)==cp_sha,"Ordinary continuation drift")
    routes=ar.nominations(out,ids) if arm=="A" else []
    for n in routes:
        ar.proposal_request(out,n,read(checkpoint))
    write_new(root/"rows.json",out)  # complete checkpoint and output stay host-only
    result={"status":"complete","projection":proj,"nominations":routes,
            "rows_sha256":sha_file(root/"rows.json"),"checkpoint_sha256":cp_sha,
            "zero_call_continuation":True,"runtime_identity":identity,
            "replay":[{k:v for k,v in d.items() if k in ("owner","atomic","request_sha256",
            "response_sha256","replayed_choice","findings","reason","allocation")} for d in replay["decisions"]],
        "cost":cell_cost(budget)}
    write_new(root/"result.json",result)
    return result


def baseline(args):
    require(args.confirm_live,"Explicit baseline execution")
    plan,p,packet,labels=plan_inputs(args);resources=runtime_inputs(args,plan)
    root=q.private_dir(args.output);total=q.Ledger();cells={}
    status="incomplete"
    try:
        for g in plan["groups"]:
            contract=q.stable_read(p/g["contract"],g["contract_sha256"])
            group=q.private_dir(root/g["id"]);cells[g["id"]]={}
            for arm in plan["baseline_order"][g["id"]]:
                result=ordinary(group,contract,g,arm,resources["translation_review"],plan["runtime"],total)
                cells[g["id"]][arm]={"status":result["status"],
                    "result_sha256":sha_file(group/arm/"result.json")}
        status="complete" if all(v["status"]=="complete" for g in cells.values() for v in g.values()) else "partial"
    finally:
        write_new(root/"baseline-summary.json",{"schema":SCHEMA,"status":status,
            "plan_sha256":args.plan_sha256,"source_labels_sha256":args.source_labels_sha256,
            "cells":cells,"ledger":ledger_record(total),"nominations_frozen":status in ("complete","partial")})
    require(status in ("complete","partial"),"Baseline execution not safely settled")


class BudgetAbstention(Exception):
    """Only the local pre-dispatch policy may cause this safe no-dispatch fallback."""


class ArmBudget:
    def __init__(self,budget,spent):
        self.budget=budget;self.spent=spent
    def complete(self,**kw):
        before=cell_cost(self.budget)
        if (self.spent["physical"]>=ar.POLICY["max_supplementary_physical_per_recording"]
                or self.spent["work_tokens"]>=ar.POLICY["max_supplementary_work_tokens"]
                or self.spent["native_wall_s"]>=ar.POLICY["max_supplementary_native_wall_s"]):
            raise BudgetAbstention("recording supplementary budget")
        reply=self.budget.complete(**kw)
        after=cell_cost(self.budget)
        for key in ("physical","work_tokens","native_wall_s"):
            self.spent[key]+=after[key]-before[key]
        # Last indivisible request is charged. An overshoot cannot authorize
        # further dispatch or a candidate promotion in this qualification.
        if (self.spent["work_tokens"]>ar.POLICY["max_supplementary_work_tokens"]
                or self.spent["native_wall_s"]>ar.POLICY["max_supplementary_native_wall_s"]):
            raise BudgetAbstention("measured supplementary ceiling")
        return reply


def zero():
    return {"physical":0,"work_tokens":0,"native_wall_s":0.}


def treatment(directory,baseline_dir,g,contract,baseline_cell,resource,runtime,total):
    a0=q.stable_read(baseline_dir/"A0/result.json",baseline_cell["A0"]["result_sha256"])
    a=q.stable_read(baseline_dir/"A/result.json",baseline_cell["A"]["result_sha256"])
    require(a0["status"]==a["status"]=="complete","Unpaired ordinary input")
    rows=q.stable_read(baseline_dir/"A/rows.json",a["rows_sha256"])
    checkpoint=baseline_dir/"A/review.checkpoint.json"
    doc=q.stable_read(checkpoint,a["checkpoint_sha256"])
    ids={connected_units.uid(contract["utterances"][i]) for i in g["indices"]}
    require(all(immutable(x)==immutable(y) for x,y in zip(contract["utterances"],rows,strict=True)),
            "Incumbent/source MT identity mismatch")
    require(q.projection(contract,rows,g["indices"])==a["projection"]
            and ar.nominations(rows,ids)==a["nominations"],"Frozen incumbent/nomination drift")
    routes=a["nominations"]; results={};spent={arm:zero() for arm in ("B","C")}
    if routes:
        life=ModelLifecycle();budget=None
        try:
            with managed_text_client(life,resource,timeout_s=LIMITS["timeout_s"],
                                     reasoning_effort="xhigh",recover_verified_errors=False) as client:
                q.require_campaign_runtime(client,runtime)
                client.bind_native_attempt_journal(checkpoint)
                budget=q.Bounded(client,directory,total,limits=LIMITS)
                for i,n in enumerate(routes):
                    key=":".join(n["ids"]);results[key]={}
                    order=("B","C") if int(digest([g["id"],key])[:2],16)%2==0 else ("C","B")
                    for arm in order:
                        previous=deepcopy(spent[arm]);first_call=budget.calls+1
                        budget_abstained=False
                        try:
                            result=ar.attempt(rows,n,doc,g["language"],arm,ArmBudget(budget,spent[arm]))
                        except BudgetAbstention as exc:
                            budget_abstained=True
                            incumbent={uid:rows[idx]["translated_text"] for uid,idx in zip(n["ids"],n["indices"])}
                            result={"schema":ar.SCHEMA,"arm":arm,"nomination":n,"incumbent":incumbent,
                                    "candidate":None,"selected":incumbent,"status":"preserved_incumbent",
                                    "source_truth_accepted":False,"reason":str(exc),"stages":[]}
                        # Verify this exact optional attempt from its captured
                        # actual terminal contents, never regenerate inference.
                        records=[]
                        for call in range(first_call,budget.calls+1):
                            prefix=directory/("call-%02d"%call)
                            intent=read(prefix.with_suffix(".intent.json"))
                            terminal=read(prefix.with_suffix(".terminal.json"))
                            response=ar.semantic_response(terminal)
                            require(digest(intent["kwargs"])==intent["request_sha256"],
                                    "Retained optional intent mismatch")
                            records.append({"request_sha256":intent["request_sha256"],
                                "response":response,"response_sha256":digest(response)})
                        if not budget_abstained:
                            ar.replay_attempt(rows,n,doc,g["language"],arm,records,result)
                        result["zero_call_reconstruction"]=not budget_abstained
                        result["physical_call_range"]=[first_call,budget.calls] if records else []
                        result["cost"]={k:spent[arm][k]-previous[k] for k in previous}
                        results[key][arm]=result
                        write_new(directory/("owner-%02d-%s.json"%(i+1,arm)),result)
        finally:
            write_new(directory/"lifecycle.json",lifecycle_projection(life.selected_stages))
            if budget is not None:write_new(directory/"cost.json",cell_cost(budget))
        NInferAttemptJournal(checkpoint).check_clear()
        require(budget is not None and not budget.verified_error and len(budget.receipts)==budget.calls
                and len(life.selected_stages)==1 and life.selected_stages[0].get("gpu_restored") is True
                and life.selected_stages[0].get("stage_completed") is True,"Supplementary lifecycle")
        q.check_budget(total,budget)
        require(sum(x["physical"] for x in spent.values())==budget.calls and
                sum(x["work_tokens"] for x in spent.values())==budget.work,
                "Supplementary paid cost mismatch")
    require(sha_file(checkpoint)==a["checkpoint_sha256"]
            and sha_file(baseline_dir/"A/rows.json")==a["rows_sha256"],"Incumbent artifact changed")
    result={"status":"complete","nominations":routes,"treatments":results,"spent":spent,
            "baseline_costs":{arm:{k:result["cost"][k] for k in ("physical","work_tokens","native_wall_s")}
                              for arm,result in (("A0",a0),("A",a))},
            "ordinary_A0":a0["projection"],"ordinary_A":a["projection"],
            "ordinary_checkpoint_unchanged":True,"no_inference_on_bypass":not routes}
    write_new(directory/"result.json",result)
    return result


def blind_group(g,result,labels):
    p0,p1=result["ordinary_A0"],result["ordinary_A"]
    require([x["ids"] for x in p0]==[x["ids"] for x in p1],"Ordinary owner drift")
    packet={};mapping={}
    for x,y in zip(p0,p1,strict=True):
        require(x["primary"]==y["primary"],"Primary identity drift")
        uid=":".join(y["ids"]);key=g["id"]+":"+uid
        treatments=result["treatments"].get(uid,{})
        alternatives={"A0":x["selected"],"A":y["selected"]}
        for arm in ("B","C"):
            a=treatments.get(arm)
            alternatives[arm]=[a["selected"][i] for i in y["ids"]] if a else y["selected"]
            if a and a.get("candidate") is not None:
                alternatives[arm+"_candidate"]=[a["candidate"][i] for i in y["ids"]]
        unique={digest(value):value for value in alternatives.values()}
        ordered=sorted(unique,key=lambda h:digest([g["contract_sha256"],key,h]))
        aliases={h:"v%02d"%(i+1) for i,h in enumerate(ordered)}
        packet[key]={"ids":y["ids"],"criteria":labels["owners"][key],
                     "alternatives":{aliases[h]:unique[h] for h in ordered}}
        mapping[key]={arm:aliases[digest(value)] for arm,value in alternatives.items()}
    return packet,mapping


def preserve(p,plan,args):
    prep=q.stable_read(p/"preparation-plan.json",plan["preparation_plan_sha256"])
    require(sha_file(p/"inventory.json")==prep["inventory_copy_sha256"]
            and sha_file(p/"source-packet.json")==plan["source_packet_sha256"],"Preparation drift")
    exposure(**prep["prior_archives"])
    for ad in prep["selected"]:
        item=ad["item"]
        require(q.file_identity(item["media"])==ad["parent_identity"],"Original media drift")
        if item["input_kind"]=="retained":
            require(sha_file(item["contract"])==item["contract_sha256"] and
                    sha_file(item["checkpoint"])==item["checkpoint_sha256"],"Retained MT drift")
    for g in plan["groups"]:
        require(sha_file(p/g["contract"])==g["contract_sha256"],"Frozen source/MT drift")
        if g["cohort"]=="natural":
            require(sha_file(p/g["id"]/"pool-summary.json")==g["pool_summary_sha256"],
                    "Natural preparation receipt drift")
    require(sha_file(args.plan)==args.plan_sha256 and sha_file(args.source_labels)==args.source_labels_sha256
            and sha_file(args.registry)==plan["registry_sha256"],"Plan/label/registry drift")


def treat(args):
    require(args.confirm_live,"Explicit treatment execution")
    plan,p,packet,labels=plan_inputs(args);resources=runtime_inputs(args,plan)
    base=Path(args.baseline)
    baseline=q.stable_read(base/"baseline-summary.json",args.baseline_sha256)
    require(baseline["nominations_frozen"] is True and baseline["plan_sha256"]==args.plan_sha256
            and baseline["source_labels_sha256"]==args.source_labels_sha256
            and set(baseline["cells"])=={g["id"] for g in plan["groups"]},"Baseline freeze binding")
    total=ledger_from(baseline["ledger"]);root=q.private_dir(args.output)
    cells={};blind={};mapping={};status="incomplete"
    try:
        for g in plan["groups"]:
            bc=baseline["cells"][g["id"]]
            require(set(bc)=={"A0","A"},"Baseline arm coverage")
            if not all(x["status"]=="complete" for x in bc.values()):
                cells[g["id"]]={"status":"unpaired_ordinary"}
                continue
            contract=q.stable_read(p/g["contract"],g["contract_sha256"])
            d=q.private_dir(root/g["id"])
            result=treatment(d,base/g["id"],g,contract,bc,
                             resources["translation_review"],plan["runtime"],total)
            cells[g["id"]]={"status":"complete","result_sha256":sha_file(d/"result.json")}
            bp,bm=blind_group(g,result,labels);blind.update(bp);mapping.update(bm)
        preserve(p,plan,args)
        require(sha_file(base/"baseline-summary.json")==args.baseline_sha256,"Baseline summary drift")
        write_new(root/"preservation.json",{"frozen_source_mt_prior_archives_and_original_media":True,
                   "ordinary_incumbent_preserved":True,"historical_job_not_opened":True})
        status="complete" if all(c["status"]=="complete" for c in cells.values()) else "partial"
    finally:
        write_new(root/"blind.json",{"schema":SCHEMA,"plan_sha256":args.plan_sha256,
            "source_labels_sha256":args.source_labels_sha256,"owners":blind,
            "source_context":{g["group"]:g["source"] for g in packet["groups"]}})
        write_new(root/"mapping.json",mapping)
        write_new(root/"run-summary.json",{"schema":SCHEMA,"status":status,"cells":cells,
            "plan_sha256":args.plan_sha256,"baseline_sha256":args.baseline_sha256,
            "source_labels_sha256":args.source_labels_sha256,
            "blind_sha256":sha_file(root/"blind.json"),"mapping_sha256":sha_file(root/"mapping.json"),
            "preservation":(root/"preservation.json").is_file(),"ledger":ledger_record(total),
            "source_truth_accepted":False})
    require(status in ("complete","partial"),"Treatment not safely settled")


def grade(value,criteria):
    require(set(value)=={"checks","critical_material_defects","other_material_defects","basis"} and
            isinstance(value["basis"],str) and 0<len(value["basis"])<=3000 and
            isinstance(value["checks"],list) and len(value["checks"])==len(criteria["checks"])
            and all(x in ("pass","fail","uncertain","ungradable") for x in value["checks"])
            and all(isinstance(value[k],list) and len(value[k])<=8
                    and all(isinstance(x,str) and 0<len(x)<=300 for x in value[k])
                    for k in ("critical_material_defects","other_material_defects")),
            "Invalid proposition-level grade")
    if not criteria["gradable"]:
        require(all(x=="ungradable" for x in value["checks"]) and
                not value["critical_material_defects"] and not value["other_material_defects"],
                "Prospective ungradable owner reclassified")
        return "ungradable"
    require("ungradable" not in value["checks"],"Gradable criterion omitted")
    if "fail" in value["checks"] or value["critical_material_defects"] or value["other_material_defects"]:
        return "defective"
    return "uncertain" if "uncertain" in value["checks"] else "adequate"


def transition(before,after,criteria):
    a,b=grade(before,criteria),grade(after,criteria)
    # Required criteria are material supported core or legitimate uncertainty.
    # A new loss of these, serious new assertion, or new defect on an adequate
    # or protected incumbent cannot be traded away. Minor wording is not graded.
    core=any((x=="pass" and y in ("fail","uncertain")) or
             (x=="uncertain" and y=="fail") for x,y in zip(before["checks"],after["checks"],strict=True))
    defects=lambda v,k:{" ".join(x.casefold().split()) for x in v[k]}
    critical=bool(defects(after,"critical_material_defects")-defects(before,"critical_material_defects"))
    other=bool(defects(after,"other_material_defects")-defects(before,"other_material_defects"))
    hard=bool(core or critical or (other and (criteria["protected"] or a=="adequate"))
              or (a=="adequate" and b!="adequate"))
    return {"repair":int(a=="defective" and b=="adequate"),
            "uncertainty_relief":int(a=="uncertain" and b=="adequate"),
            "new_material_defect":int(hard or other),
            "hard_regression":int(hard),
            "tolerable_other_regression":int(other and not hard),
            "adequate_before":int(a=="adequate"),"adequate_after":int(b=="adequate")}


def acceptable(counts):
    return (counts.get("hard_regression",0)==0 and
            counts.get("tolerable_other_regression",0)<=SCREEN["other_noncritical_regressions_on_defective_unprotected_max"])


def net(counts):
    return counts.get("repair",0)-counts.get("new_material_defect",0)


def evaluate(plan,labels,blind,mapping,grades,results,summary):
    require(grades["schema"]==SCHEMA and grades["assessed_without_mapping"] is True
            and isinstance(grades["assessor"],str) and grades["assessor"].strip(),"Blind assessor")
    require(set(grades["owners"])==set(blind["owners"])==set(mapping),"Blind grade coverage")
    groups={g["id"]:g for g in plan["groups"]}
    routes={};costs={}
    for gid,result in results.items():
        for n in result["nominations"]:
            key=gid+":"+":".join(n["ids"])
            routes[key]=n["class"]
            costs[key]={arm:result["treatments"][":".join(n["ids"])][arm]["cost"] for arm in ("B","C")}
    values={}
    for key,variants in grades["owners"].items():
        require(set(variants)==set(blind["owners"][key]["alternatives"]),"Missing actual variant")
        require(blind["owners"][key]["criteria"]==labels["owners"][key],"Frozen criteria drift")
        m=mapping[key]
        require(set(ARMS)<=set(m) and set(m.values())<=set(variants),"Arm mapping")
        values[key]={arm:variants[v] for arm,v in m.items()}
        for x in values[key].values():grade(x,labels["owners"][key])
    def tally(keys,old,new):
        out=Counter()
        for key in keys:out.update(transition(values[key][old],values[key][new],labels["owners"][key]))
        return dict(out)
    synthetic_ids={g["id"] for g in groups.values() if g["cohort"]=="synthetic"}
    synthetic_keys={k for k in labels["owners"] if k.split(":",1)[0] in synthetic_ids}
    expected_paired={k for k in labels["owners"] if k.split(":",1)[0] in results}
    complete=(summary["status"] in ("complete","partial") and summary["preservation"] is True
              and synthetic_keys<=set(values) and synthetic_ids<=set(results)
              and set(values)==expected_paired and set(results)<=set(groups))
    # Natural ordinary application failures are preserved and reported as
    # unavailable observations; they do not defeat independent synthetic
    # qualification. Unknown physical outcomes cannot reach this gate.
    class_results={};provisional={}
    for category in ar.CLASSES:
        keys=[k for k,v in routes.items() if v==category]
        synthetic=[k for k in keys if groups[k.split(":",1)[0]]["cohort"]=="synthetic"]
        authored_groups={k.split(":",1)[0] for k in synthetic}
        tested_groups={g["id"] for g in groups.values() if g["cohort"]=="synthetic"
                       and g.get("family")==category and g["id"] in results}
        matched=[k for k in synthetic if k.split(":",1)[0] in tested_groups]
        # A matched contrast may correctly bypass. Do not require two actual
        # activations or a particular natural frequency in a rare class.
        checks={}
        for arm in ("B","C"):
            against_A=tally(keys,"A",arm);against_A0=tally(keys,"A0",arm)
            synthetic_gain=tally(matched,"A",arm)
            measured={metric:sum(costs[k][arm][metric] for k in keys)
                      for metric in ("physical","work_tokens","native_wall_s")}
            # A prospective class policy uses B/C only on actual nominations in
            # that class; all no-signal and other-class owners retain A.
            eligible=(complete and len(tested_groups)>=SCREEN["minimum_distinct_synthetic_tested_groups_per_class"]
                      and synthetic_gain.get("repair",0)>=SCREEN["minimum_synthetic_material_repairs_vs_nominated"]
                      and net(against_A0)>=SCREEN["minimum_net_repairs_vs_ordinary"]
                      and net(against_A)>0 and acceptable(against_A) and acceptable(against_A0))
            checks[arm]={"eligible":eligible,"against_A":against_A,"against_A0":against_A0,
                         "synthetic_against_A":synthetic_gain,"paid_supplement":measured}
        choice=None
        if checks["B"]["eligible"]:choice="B"
        if checks["C"]["eligible"]:
            incremental=tally(keys,"B","C")
            if choice is None or (net(incremental)>0 and acceptable(incremental)):
                choice="C"
        if choice:provisional[category]=choice
        class_results[category]={"activated_owners":len(keys),"synthetic_activated_groups":len(authored_groups),
            "synthetic_tested_groups_in_class":len(tested_groups),
            "natural_activated_owners":len(keys)-len(synthetic),"arms":checks,"proposed":choice,
            "C_vs_B":tally(keys,"B","C")}
    def combined(policy):
        overall=Counter();natural=Counter();synthetic=Counter();increment=zero()
        per_recording={};repaired_groups=set();activated=0
        for key,x in values.items():
            gid=key.split(":",1)[0]
            chosen=policy.get(routes.get(key),"A")
            delta=transition(x["A0"],x[chosen],labels["owners"][key])
            overall.update(delta)
            if chosen in ("B","C") and delta["repair"]:
                repaired_groups.add(gid)
            (natural if groups[gid]["cohort"]=="natural" else synthetic).update(delta)
            if chosen in ("B","C"):
                activated+=1
                per=per_recording.setdefault(gid,zero())
                for field in increment:
                    increment[field]+=costs[key][chosen][field]
                    per[field]+=costs[key][chosen][field]
        budget_ok=all(v["physical"]<=ar.POLICY["max_supplementary_physical_per_recording"]
                      and v["work_tokens"]<=ar.POLICY["max_supplementary_work_tokens"]
                      and v["native_wall_s"]<=ar.POLICY["max_supplementary_native_wall_s"]
                      for v in per_recording.values())
        bypass_count=len(values)-len(routes)
        passed=bool(complete and policy and bypass_count>0 and budget_ok
                    and len(repaired_groups)>=SCREEN["minimum_distinct_repaired_groups_combined"]
                    and net(overall)>=SCREEN["minimum_net_repairs_vs_ordinary"] and acceptable(overall))
        return {"policy":policy,"overall":dict(overall),"natural":dict(natural),
                "synthetic":dict(synthetic),"increment":increment,"per_recording":per_recording,
                "budget_ok":budget_ok,"passed":passed,"repaired_groups":len(repaired_groups),
                "activated":activated}
    # Fixed finite class policies, never per-witness rescue or a new experiment.
    # If all qualifying classes together exceed the prospective combined
    # budget/risk, retain the best independently qualified safe subset.
    categories=sorted(provisional)
    candidates=[combined({c:provisional[c] for i,c in enumerate(categories) if mask&(1<<i)})
                for mask in range(1,1<<len(categories))]
    viable=[x for x in candidates if x["passed"]]
    chosen=(min(viable,key=lambda x:(-net(x["overall"]),-x["repaired_groups"],
                x["increment"]["work_tokens"],-len(x["policy"]),tuple(sorted(x["policy"].items()))))
            if viable else combined(provisional))
    overall=chosen["overall"];natural=chosen["natural"];synthetic=chosen["synthetic"]
    increment=chosen["increment"];policy_by_recording=chosen["per_recording"]
    budget_ok=chosen["budget_ok"];passed=chosen["passed"];bypass_count=len(values)-len(routes)
    aggregate={}
    for cohort in ("synthetic","natural","all"):
        gids=[gid for gid in results if cohort=="all" or groups[gid]["cohort"]==cohort]
        baseline_cost={arm:{field:sum(results[gid]["baseline_costs"][arm][field] for gid in gids)
                            for field in increment} for arm in ("A0","A")}
        routed={field:baseline_cost["A"][field]+sum(policy_by_recording.get(gid,zero())[field]
                                                    for gid in gids) for field in increment}
        aggregate[cohort]={"baseline":baseline_cost,"prospective_route":routed,
            "work_ratio":routed["work_tokens"]/baseline_cost["A0"]["work_tokens"]
                if baseline_cost["A0"]["work_tokens"] else None,
            "native_wall_ratio":routed["native_wall_s"]/baseline_cost["A0"]["native_wall_s"]
                if baseline_cost["A0"]["native_wall_s"] else None}
    return {"schema":SCHEMA,"class_results":class_results,"provisional_policy":provisional,
            "qualified_policy":chosen["policy"] if passed else {},"screen_pass":passed,
            "combined_policy_candidates":[{"policy":x["policy"],"passed":x["passed"],
                "net_material_repairs":net(x["overall"]),"repaired_groups":x["repaired_groups"],
                "supplement_work":x["increment"]["work_tokens"],"budget_ok":x["budget_ok"]}
                for x in candidates],
            "ordinary_nomination_effect":tally(values,"A0","A"),
            "overall_vs_true_ordinary":dict(overall),"synthetic_vs_true_ordinary":dict(synthetic),
            "natural_vs_true_ordinary":dict(natural),"natural_families":sum(g["cohort"]=="natural" for g in groups.values()),
            "actual_nominations":len(routes),"bypass_owners":bypass_count,
            "distinct_repaired_groups":chosen["repaired_groups"],"net_material_repairs":net(overall),
            "prospective_activated_owners":chosen["activated"],
            "prospective_supplement_cost":increment,"per_recording_supplement_cost":policy_by_recording,
            "prospective_total_costs":aggregate,
            "budget_ok":budget_ok,"required_synthetic_and_available_pairs_complete":complete,
            "unpaired_natural_families":sum(g["cohort"]=="natural" and g["id"] not in results
                                         for g in groups.values()),
            "source_truth_accepted":False,"disposition":"CENTRAL_ADJUDICATION_REQUIRED_NOT_ACTIVATION"}


def score(args):
    plan,p,packet,labels=plan_inputs(args);root=Path(args.run)
    summary=q.stable_read(root/"run-summary.json",args.run_summary_sha256)
    blind=q.stable_read(root/"blind.json",args.blind_sha256)
    require(summary["plan_sha256"]==args.plan_sha256 and summary["source_labels_sha256"]==args.source_labels_sha256
            and summary["blind_sha256"]==args.blind_sha256 and
            summary["mapping_sha256"]==sha_file(root/"mapping.json"),"Scoring identity")
    grades=q.stable_read(args.grades,args.grades_sha256)
    require(grades["blind_sha256"]==args.blind_sha256,"Grade binding")
    results={}
    for gid,c in summary["cells"].items():
        if c["status"]=="complete":results[gid]=q.stable_read(root/gid/"result.json",c["result_sha256"])
    mapping=read(root/"mapping.json")
    reconstructed={};reconstructed_mapping={}
    for g in plan["groups"]:
        if g["id"] in results:
            bp,bm=blind_group(g,results[g["id"]],labels)
            reconstructed.update(bp);reconstructed_mapping.update(bm)
    require(blind["owners"]==reconstructed and mapping==reconstructed_mapping,
            "Blind alternatives do not match actual immutable results")
    result=evaluate(plan,labels,blind,mapping,grades,results,summary)
    write_new(args.output,result)


def seal(args):
    p=Path(args.prepared);b=Path(args.baseline);r=Path(args.run);plan=read(p/"plan.json")
    files={}
    def add(name,path):
        path=Path(path)
        if path.is_file():
            require(not path.is_symlink() and path.stat().st_size<=8_000_000,"Bounded private member")
            files[name]=path.read_bytes()
    for name in ("inventory.json","preparation-plan.json","runtime-observation.json","plan.json",
                 "source-packet.json","preparation-failure.json"):add("prepared/"+name,p/name)
    for g in plan["groups"]:
        gid=g["id"];c=q.stable_read(p/g["contract"],g["contract_sha256"])
        projection={"contract_sha256":g["contract_sha256"],
            "rows":[{"id":connected_units.uid(x),"source":x["source_text"],
                     "primary":x["machine_translated_text"],"speaker":x.get("speaker_id"),
                     "interval":connected_units.interval(x),
                     "candidate":({k:v for k,v in x["translation_unit_candidate"].items() if k!="mt_receipt"}
                                  if x.get("translation_unit_candidate") else None)}
                    for x in c["utterances"]]}
        files["prepared/"+gid+"/source-mt-projection.json"]=json.dumps(projection,ensure_ascii=False).encode()
        for arm in ("A0","A"):
            d=b/gid/arm
            for n in ("lifecycle.json","cost.json","result.json"):add("baseline/"+gid+"/"+arm+"/"+n,d/n)
            for i in range(1,LIMITS["physical_per_cell"]+1):
                for suffix in ("intent","terminal","failure"):
                    n="call-%02d.%s.json"%(i,suffix);add("baseline/"+gid+"/"+arm+"/"+n,d/n)
        d=r/gid
        for n in ("lifecycle.json","cost.json","result.json"):add("scored/"+gid+"/"+n,d/n)
        for i in range(1,LIMITS["physical_per_cell"]+1):
            for suffix in ("intent","terminal","failure"):
                n="call-%02d.%s.json"%(i,suffix);add("scored/"+gid+"/"+n,d/n)
        for i in range(1,ar.POLICY["max_owners_per_recording"]+1):
            for arm in ("B","C"):
                n="owner-%02d-%s.json"%(i,arm);add("scored/"+gid+"/"+n,d/n)
    for i in range(1,3):
        gid="natural-%02d"%i
        for n in ("lineage.json","pool-intent.json","asr-intent.json","asr-evidence.json",
                  "mt-intent.json","mt-evidence.json","pool-summary.json"):
            add("prepared/"+gid+"/"+n,p/gid/n)
    add("baseline/baseline-summary.json",b/"baseline-summary.json")
    for n in ("blind.json","mapping.json","run-summary.json","preservation.json"):add("scored/"+n,r/n)
    for n,path in (("source-labels.json",args.source_labels),("grades.json",args.grades),
                   ("score.json",args.score)):
        if path:add(n,path)
    require(sum(len(v) for v in files.values())<=64_000_000,"Private archive bound")
    manifest={"schema":SCHEMA,"source":plan["source"]["commit"],
              "members":[{"path":k,"bytes":len(v),"sha256":q.sha(v)} for k,v in sorted(files.items())]}
    blob=json.dumps(manifest,indent=2).encode();files["manifest.json"]=blob
    dest=Path(args.archive)
    with tarfile.open(dest,"x:gz") as t:
        for k,v in sorted(files.items()):
            info=tarfile.TarInfo(k);info.size=len(v);info.mode=0o600;t.addfile(info,io.BytesIO(v))
    with tarfile.open(dest,"r:gz") as t:
        members=t.getmembers()
        require(len(members)==len(files) and all(m.isfile() for m in members)
                and {m.name for m in members}==set(files)
                and all(t.extractfile(m).read()==files[m.name] for m in members),"Archive readback")
    summary=read(r/"run-summary.json") if (r/"run-summary.json").is_file() else {"status":"not_run"}
    public={"schema":SCHEMA,"source":plan["source"]["commit"],"run_status":summary["status"],
            "ledger":{k:v for k,v in summary.get("ledger",{}).items() if k!="terminal_identities"},
            "score":read(args.score) if args.score else None,
            "private_attachment":{"bytes":dest.stat().st_size,"sha256":sha_file(dest),
                "manifest_sha256":q.sha(blob),"regular_members":len(files)}}
    write_new(args.public_summary,public)


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="mode",required=True)
    shapes={"prepare":("root","commit","a2r","b1","b2","inventory","inventory-sha256","registry","output"),
            "baseline":("root","commit","plan","plan-sha256","source-labels","source-labels-sha256","registry","output"),
            "treat":("root","commit","plan","plan-sha256","source-labels","source-labels-sha256","registry",
                     "baseline","baseline-sha256","output"),
            "score":("plan","plan-sha256","source-labels","source-labels-sha256","run","run-summary-sha256",
                     "blind-sha256","grades","grades-sha256","output"),
            "seal":("prepared","baseline","run","archive","public-summary")}
    for mode,fields in shapes.items():
        s=sub.add_parser(mode)
        for f in fields:s.add_argument("--"+f,required=True)
        if mode=="prepare":s.add_argument("--confirm-preparation",action="store_true")
        if mode in ("baseline","treat"):s.add_argument("--confirm-live",action="store_true")
        if mode=="seal":
            s.add_argument("--source-labels");s.add_argument("--grades");s.add_argument("--score")
    args=parser.parse_args()
    {"prepare":prepare,"baseline":baseline,"treat":treat,"score":score,"seal":seal}[args.mode](args)

if __name__=="__main__":
    main()

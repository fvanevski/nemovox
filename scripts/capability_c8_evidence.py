"""C8 retained cohort, fixed authored comparisons and private natural diagnostics."""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from scripts.capability_eval import digest, require, read_private, write_private, request_for, validate_receipt
from scripts.capability_c7 import (native_config, read_result, provisional_plan, average,
    operational_projection, MODELS)
from scripts.capability_c7_runtime import c7_contract
from scripts.capability_c7_corpus import normalized, reference_metrics
from scripts.capability_development import FIXTURE, plan_from_fixture

def fixture():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))

def control_cfg(name):
    return next(x for x in fixture()["plan"]["adapters"] if x["id"]==name)

def retained(prior,c):
    cohort=read_private(prior/"cohort.json")
    require(digest(cohort)==c["cohort_sha256"] and cohort["test_content_read"] is False
            and cohort["qualification"] is False and len(cohort["records"])==120,
            "retained_cohort_identity")
    require(Counter(r["direction"] for r in cohort["records"])=={"fr-en":40,"ja-en":40,"zh-en":40},
            "retained_cohort_coverage")
    require(not (prior/"riva"/"attempt.json").exists() and not (prior/"riva"/"receipts.json").exists(),
            "riva_prior_attempt_exists")
    out={}
    for name in MODELS[1:]:
        cfg=native_config(name,c7_contract())
        rows,state,res=read_result(prior/name,cohort,cfg,c["prior_head"],c["prior_release_sha256"])
        require(state=="returned" and res is not None and digest(res)==c["prior_receipts"][name]
                and len(rows)==120 and all(r["state"]=="succeeded" for r in rows.values()),"retained_specialist_receipts")
        out[name]=rows
    return cohort,out

def authored():
    f=fixture();plan=plan_from_fixture(f,"0"*40)
    rows=[w for w in plan["work"] if w["adapter"]=="ninfer" and w["task"]=="pairwise" and w["repeat"]==0]
    require(len(rows)==18,"authored_coverage")
    result=[]
    for w in rows:
        for repeat in (0,1):
            req,mapping=request_for(plan,{**w,"repeat":repeat})
            result.append({"id":"authored-"+w["specimen"]+"-"+str(repeat),"kind":"authored",
                           "specimen":w["specimen"],"repeat":repeat,"request":req,"mapping":mapping})
    return result

def probe_rows():
    # A small deterministic state-isolation witness, NOT a proof of KV
    # correctness over all lengths. Repeat identical short request after
    # a distinct much longer request, then a different short code.
    def item(label,code,wrong,expected,pad):
        owner="state-probe-owner"
        text=("Le document contient une phrase neutre. "*pad)+"Le code est "+code+"."
        prefix="The document contains a neutral sentence. "*pad
        options={"A":[{"id":owner,"english":prefix+"The code is "+(code if expected=="A" else wrong)+"."}],
                 "B":[{"id":owner,"english":prefix+"The code is "+(code if expected=="B" else wrong)+"."}]}
        return {"id":label,"kind":"probe","expected":expected,"request":{"task":"pairwise","direction":"fr-en",
                "owners":[{"id":owner,"source":text}],"options":options}}
    short=item("probe-short-a","ALPHA-173","DELTA-518","A",0)
    long=item("probe-long-b","BRAVO-284","ALPHA-173","B",120)
    return [short,long,{**deepcopy(short),"id":"probe-short-a-after-long"},
            item("probe-short-b","CHARLIE-395","BRAVO-284","B",0)]

def output(rows,model,rid):
    r=rows[model].get(rid,{})
    return r["receipt"]["result"]["text"] if r.get("state")=="succeeded" else None

def choose_natural(cohort,rows):
    selected=[];coverage={}
    for lang in ("fr","ja","zh"):
        candidates=[];equal=0
        for r in cohort["records"]:
            if r["direction"]!=lang+"-en":continue
            a,b=(output(rows,m,r["id"]) for m in MODELS[1:])
            require(a is not None and b is not None,"retained_pair_coverage")
            if normalized(a)==normalized(b):
                equal+=1;continue
            # Deliberately not the publisher reference, and not a semantic label.
            distance=1-reference_metrics(a,b)["character_ngram_multiset_f1"]
            candidates.append((r,a,b,distance))
        rank=lambda x:digest(["nemovox-c8-selection-v1",x[0]["id"]])
        high=sorted(candidates,key=lambda x:(-x[3],rank(x)))[:8]
        ids={x[0]["id"] for x in high}
        other=sorted((x for x in candidates if x[0]["id"] not in ids),key=rank)[:4]
        for stratum,items in (("high_disagreement",high),("other_disagreement",other)):
            for r,a,b,distance in items:
                opts=[(MODELS[1],a),(MODELS[2],b)]
                if int(digest(["c8-blind-v1",r["id"]])[-1],16)%2:opts.reverse()
                mapping={label:m for label,(m,_) in zip(("A","B"),opts,strict=True)}
                req={"task":"pairwise","direction":r["direction"],"owners":[{"id":r["id"],"source":r["source"]}],
                     "options":{label:[{"id":r["id"],"english":v}] for label,(_,v) in zip(("A","B"),opts,strict=True)}}
                selected.append({"id":"natural-"+r["id"],"kind":"natural","stratum":stratum,
                                 "request":req,"mapping":mapping})
        coverage[lang]={"cohort":40,"equal_normalized":equal,"eligible_disagreements":len(candidates),
                        "high_disagreement":len(high),"other_disagreement":len(other)}
    return selected,coverage

def reason_plan(cohort,rows,code,release_sha):
    natural,coverage=choose_natural(cohort,rows)
    return {"schema":"nemovox-c8-development-diagnostic/v1","code_sha":code,"release_sha256":release_sha,
            "cohort_sha256":digest(cohort),"requests":probe_rows()+authored()+natural,
            "coverage":coverage,"qualification":False,"independent_assessment":"NOT_PERFORMED"}

def qe_requests(plan):
    out=[]
    for item in plan["requests"]:
        if item["kind"]!="natural":continue
        req=item["request"]
        for label,option in req["options"].items():
            out.append({"id":item["id"]+"-"+label,"pair":item["id"],"label":label,
                        "request":{"task":"scalar_qe","direction":req["direction"],"owners":req["owners"],"hypothesis":option}})
    return out

def translation_summary(root,cohort,rows,code,release_sha):
    cfg=control_cfg("riva")
    path=root/"riva"
    if (path/"plan.json").exists():
        r,state,res=read_result(path,cohort,cfg,code,release_sha)
    else:r,state,res={},"not_prepared",None
    allrows={**rows,"riva":r}
    groups={};blind=[];keys=[];sources=[]
    for lang in ("fr","ja","zh"):
        recs=[x for x in cohort["records"] if x["direction"]==lang+"-en"]
        matched=[x for x in recs if all(output(allrows,m,x["id"]) is not None for m in MODELS)]
        group={"selected":len(recs),"all_model_matched":len(matched),"models":{}}
        for m in MODELS:
            good=[x for x in recs if output(allrows,m,x["id"]) is not None]
            def scores(items):
                return average([reference_metrics(output(allrows,m,x["id"]),x["reference"]) for x in items])
            group["models"][m]={"states":dict(Counter(allrows[m].get(x["id"],{}).get("state",state if m=="riva" else "missing") for x in recs)),
                 "successful_metrics":scores(good),"common_subset_metrics":scores(matched),
                 "operational":operational_projection([allrows[m][x["id"]] for x in good])}
        groups[lang]=group
        for x in recs:
            rid=x["id"]
            opts=[m for m in MODELS if output(allrows,m,rid) is not None]
            opts.sort(key=lambda m:digest(["c8-threeway-blind",rid,m]))
            mapping={chr(65+i):m for i,m in enumerate(opts)}
            sources.append({"id":rid,"direction":x["direction"],"T1":x["t1"],"T2":x["source"],"status":"PENDING_INDEPENDENT_REVIEW"})
            blind.append({"id":rid,"direction":x["direction"],"source":x["source"],
                         "alternatives":{label:output(allrows,m,rid) for label,m in mapping.items()},
                         "adequacy":"NOT_ASSESSED"})
            keys.append({"id":rid,"mapping":mapping,"publisher_reference":x["reference"]})
    for name,packet in (("source-review-private",sources),("candidate-review-private",blind),("reference-and-blind-key-private",keys)):
        write_private(root/(name+".json"),packet)
    return {"cohort_sha256":digest(cohort),"riva_state":state,"riva_plan_sha256":digest(provisional_plan(cohort,cfg,code,release_sha)),
            "riva_receipt_set_sha256":digest(res) if res else None,"riva_wall_s":res["wall_s"] if res else None,
            "riva_operational":operational_projection(list(r.values())),"groups":groups,
            "review_packet_sha256":digest(blind),"source_review_sha256":digest(sources),"key_sha256":digest(keys),
            "semantic_assessment":"NOT_ASSESSED","qualification":False}

def checked_result(req,receipt):
    try:
        validate_receipt(req,receipt)
        require(receipt["response_boundary"]!="mock","native_only")
        return "succeeded"
    except (ValueError,TypeError,KeyError):
        return "invalid_receipt"

def receipt_row(item,receipt):
    row={"id":item["id"],"request_sha256":digest(item["request"]),
         "state":checked_result(item["request"],receipt),"receipt":receipt}
    return {**row,"receipt_sha256":digest(row)}

def store_row(root,item,receipt):
    row=receipt_row(item,receipt)
    write_private(root/(item["id"]+".json"),row)
    return row

def load_rows(root,items,*,individual_attempts=False):
    result={}
    for item in items:
        path=root/(item["id"]+".json")
        if not path.exists():continue
        row=read_private(path)
        require(row==receipt_row(item,row["receipt"]),"diagnostic_receipt_binding")
        if individual_attempts:
            require(read_private(root/(item["id"]+".attempt"))=={"request_sha256":digest(item["request"])},
                    "diagnostic_attempt_binding")
        result[item["id"]]=row
    return result

def decision(item,row):
    if row.get("state")!="succeeded":return None
    v=row["receipt"]["result"]["choice"]
    return item.get("mapping",{}).get(v,v)

def reason_state(root,item,row,stage):
    if row:
        return row["state"]
    if (root/(item["id"]+".attempt")).exists():
        require(read_private(root/(item["id"]+".attempt"))=={"request_sha256":digest(item["request"])},
                "diagnostic_attempt_binding")
        return "attempted_no_receipt"
    if item["kind"]=="natural" and stage and not stage["probe_gate_passed"]:
        return "skipped_probe_gate"
    return "not_attempted"

def stage_projection(root):
    out={}
    for name in ("ready","release","host-telemetry"):
        path=root/(name+".json")
        if path.exists():
            # These files are generated exclusively by the admitted runtime
            # and contain bounded non-content fields only.
            out[name]=read_private(path)
    gpu_path=root/"gpu-samples.json"
    if gpu_path.exists():
        summary=read_private(gpu_path)["summary"]
        out["gpu_summary"]={k:summary.get(k) for k in (
            "sample_count","sample_errors","target_interval_s","elapsed_s",
            "device_peak_used_mib","owned_sampled_single_process_peak_mib",
            "owned_sampled_sum_peak_mib","unattributed_compute_pids",
            "baseline_preserved","owned_compute_released","owned_cleanup_proved",
            "capacity_restored","unknown_compute_present","resource_restored",
            "admitted","owned_workload_started","unknown_seen")}
    return out

def reason_summary(plan,root,*,basalt_root=None,challenger="basalt",challenger_root=None):
    require(challenger in {"basalt","qwen4"} and (challenger=="basalt" or basalt_root is None),"challenger_scope")
    items=plan["requests"];by_model={};arms={}
    for m in ("ninfer",challenger):
        d=(challenger_root or basalt_root or root/m) if m==challenger else root/m
        rows=load_rows(d,items,individual_attempts=True);by_model[m]=rows
        stage=read_private(d/"stage.json") if (d/"stage.json").exists() else None
        if (d/"attempt.json").exists():
            require(read_private(d/"attempt.json")=={"plan_sha256":digest(plan),"arm":m},"diagnostic_plan_binding")
        authored_rows=[];natural_counts={l:Counter() for l in ("fr","ja","zh")}
        states=Counter()
        probes=[]
        for i in items:
            row=rows.get(i["id"],{});state=reason_state(d,i,row,stage)
            states[state]+=1
            choice=decision(i,row)
            if i["kind"]=="natural":
                lang=i["request"]["direction"].split("-")[0]
                natural_counts[lang][choice if choice is not None else state]+=1
            else:
                record={k:i[k] for k in ("id","kind")}|{"state":state,"request_sha256":digest(i["request"]),
                     "receipt_sha256":row.get("receipt_sha256"),"choice":choice,
                     "metrics":row["receipt"]["metrics"] if row.get("state")=="succeeded" else None}
                if i["kind"]=="probe":
                    record["expected"]=i["expected"];record["passed"]=choice==i["expected"];probes.append(record)
                else:
                    record.update(specimen=i["specimen"],repeat=i["repeat"]);authored_rows.append(record)
        arms[m]={"states":dict(states),"receipt_set_sha256":digest(rows),
                 "probes":probes,"authored":authored_rows,
                 "natural_by_language":{l:dict(v) for l,v in natural_counts.items()},
                 "operational":operational_projection(list(rows.values())),
                 "lifecycle":stage,"runtime_projection":stage_projection(d)}
    qitems=qe_requests(plan);qd=root/"metricx";qr=load_rows(qd,qitems)
    if (qd/"attempt.json").exists():
        require(read_private(qd/"attempt.json")=={"plan_sha256":digest(plan),"work":len(qitems)},"qe_plan_binding")
    qmissing="batch_attempt_no_receipt" if (qd/"attempt.json").exists() else "not_attempted"
    agreements={l:Counter() for l in ("fr","ja","zh")}
    qe_counts={l:Counter() for l in ("fr","ja","zh")}
    for i in items:
        if i["kind"]!="natural":continue
        l=i["request"]["direction"].split("-")[0];rid=i["id"]
        a,b=(decision(i,by_model[m].get(rid,{})) for m in ("ninfer",challenger))
        agreements[l]["planned"]+=1
        if a is not None and b is not None:
            agreements[l]["both_valid"]+=1
            agreements[l]["agree" if a==b else "disagree"]+=1
        ar,br=(qr.get(rid+"-"+label,{}) for label in ("A","B"))
        qe_counts[l]["planned_pairs"]+=1
        if ar.get("state")==br.get("state")=="succeeded":
            sa,sb=(x["receipt"]["result"]["score"] for x in (ar,br))
            if sa is None or sb is None:continue
            pref=i["mapping"]["A" if sa<sb else "B"] if sa!=sb else "tie"
            qe_counts[l]["both_scored"]+=1
            qe_counts[l]["rank_"+pref]+=1
            for m,v in (("ninfer",a),(challenger,b)):
                if v in MODELS[1:] and pref!="tie":
                    qe_counts[l][m+"_comparable"]+=1
                    qe_counts[l][m+("_agree" if v==pref else "_disagree")]+=1
    return {"plan_sha256":digest(plan),"qualification":False,"natural_assessment":"NOT_ASSESSED",
            "coverage":plan["coverage"],"arms":arms,"natural_evaluator_agreement":{l:dict(v) for l,v in agreements.items()},
            "metricx":{"states":dict(Counter(qr.get(i["id"],{}).get("state",qmissing) for i in qitems)),
                      "receipt_set_sha256":digest(qr),
                      "pair_aggregates":{l:dict(v) for l,v in qe_counts.items()},"operational":operational_projection(list(qr.values())),
                      "stage":read_private(root/"metricx"/"stage.json") if (root/"metricx"/"stage.json").exists() else None}}

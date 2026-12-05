"""Issue 60 decision completion: retained matched evidence + bounded PLaMo cap contrast."""
from __future__ import annotations
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import time

from scripts.capability_eval import (digest, require, private_root, private_file,
    read_private, write_private, verify_git_source, verify_execution_source, _pairs)
from scripts.capability_adapters import file_sha
from scripts.capability_c7 import MODELS, native_config, read_result, average, operational_projection
from scripts.capability_c7_corpus import reference_metrics
from scripts.capability_c7_runtime import c7_contract, preflight, sampler_factory
from scripts.capability_c8 import release_check
from scripts.capability_c8_evidence import retained, control_cfg, output, receipt_row
from scripts.capability_c8_runtime import c8_contract
from scripts.capability_c8_basalt_continuation import contract as c8b_contract, accepted_summary
from scripts.capability_c11 import mt_rows, mt_config
from scripts.capability_c6 import C6Adapter
from scripts.capability_acquisition import admitted_metadata
from scripts.capability_c4_runtime import profile

ROOT=Path(__file__).resolve().parents[1]
CONTRACT=ROOT/"docs/capability-evaluation/ISSUE_60_DECISION.json"
LANGS=("fr","ja","zh")
METRICS=("token_multiset_f1","character_ngram_multiset_f1")

def contract():
    return json.loads(CONTRACT.read_text(encoding="utf-8"))

def verify_release(path,sha,code,c):
    doc=read_private(path)
    require(doc=={"schema":"nemovox-issue60-decision-release/v1","code_sha":code,
                 "contract_sha256":digest(c),"prior_head":c["prior_head"]}
            and digest(doc)==sha,"decision_release_binding")

def development(a):
    c=c8b_contract(); old=c8_contract()
    require(digest(old)==c["prior_contract_sha256"],"c8_contract_binding")
    release_check(read_private(a.c8_release),c["prior_release_sha256"],c["prior_head"],old)
    archived=accepted_summary(a.c8_archive,c)["translation"]
    cohort,rows=retained(a.prior_dev,old)
    r,st,res=read_result(a.prior_c8/"riva",cohort,control_cfg("riva"),c["prior_head"],c["prior_release_sha256"])
    require(st=="returned" and res is not None and digest(res)==c["receipt_sets"]["riva"]
            and digest(res)==archived["riva_receipt_set_sha256"] and digest(cohort)==archived["cohort_sha256"],
            "riva_receipt_continuity")
    rows["riva"]=r
    groups={}
    for lang in LANGS:
        records=[x for x in cohort["records"] if x["direction"]==lang+"-en"]
        require(len(records)==40,"development_cohort_count")
        common=[x for x in records if all(output(rows,m,x["id"]) is not None for m in MODELS)]
        require(len(common)==40,"development_common_coverage")
        scores={m:[reference_metrics(output(rows,m,x["id"]),x["reference"]) for x in common] for m in MODELS}
        oldg=archived["groups"][lang]
        require(oldg["selected"]==len(records) and oldg["all_model_matched"]==len(common),"archived_denominator")
        for m in MODELS:
            require(average(scores[m])==oldg["models"][m]["common_subset_metrics"],"archived_metric_mismatch")
        pairs={}
        for m in MODELS[1:]:
            pairs[m]={}
            for k in METRICS:
                diffs=[b[k]-a[k] for a,b in zip(scores["riva"],scores[m],strict=True)
                       if a[k] is not None and b[k] is not None]
                pairs[m][k]={"n":len(diffs),"higher":sum(d>1e-12 for d in diffs),
                    "lower":sum(d< -1e-12 for d in diffs),"equal":sum(abs(d)<=1e-12 for d in diffs),
                    "mean_delta":sum(diffs)/len(diffs) if diffs else None}
        groups[lang]={"matched":len(common),"models":{m:average(scores[m]) for m in MODELS},
                      "paired_vs_riva":pairs}
    return {"groups":groups,"archived_aggregate_reproduced":True,
            "scope":"MSLT Dev; source T2-relative; conversation independence unverified; reference correspondence only",
            "semantic_assessment":"NOT_ASSESSED","qualification":False}

def c11_archive(path,c):
    path=private_file(path)
    require(path.stat().st_size==c["c11_archive_bytes"] and file_sha(path)==c["c11_archive_sha256"],"c11_archive_identity")
    with tarfile.open(path,"r:gz") as t:
        members=t.getmembers()
        require(len(members)==17 and len({m.name for m in members})==17
            and all(m.isfile() and Path(m.name).name==m.name and m.name not in {".",".."} for m in members),
            "c11_archive_members")
        e1=json.loads(t.extractfile("E1.json").read(),object_pairs_hook=_pairs)
        e2=json.loads(t.extractfile("E2.json").read(),object_pairs_hook=_pairs)
        e3=json.loads(t.extractfile("E3.json").read(),object_pairs_hook=_pairs)
    require(e1["candidate"]==c["prior_head"] and e1["release_canonical_sha256"]==c["c11_release_sha256"],"c11_release_identity")
    return e2,e3

def cap_config(c):
    cfg=deepcopy(mt_config("plamo"))
    p=profile(c["cap_profile"])
    require(p["settings"]=={**cfg["settings"],"max_tokens":c["cap_tokens"]} and
            {**cfg["identity"]["profile"],"id":p["id"],"settings":p["settings"]}==p,"cap_only_profile")
    cfg["id"]=p["id"];cfg["identity"]["profile"]=p;cfg["settings"]=deepcopy(p["settings"])
    return cfg

def select_cap(source,rows,c):
    expected=source["requests"]
    require(len(expected)==124 and len(rows)==124 and set(rows)=={x["id"] for x in expected},"c11_coverage")
    require(all(r["state"] in {"succeeded","invalid_receipt"} for r in rows.values()),"c11_terminal_states")
    def finish(i):
        return rows[i["id"]]["receipt"]["response"]["row"]["finish_reason"]
    failed=[x for x in expected if rows[x["id"]]["state"]=="invalid_receipt"]
    require(len(failed)==c["expected_length_failures"] and all(finish(x)=="length" and
            rows[x["id"]]["receipt"]["response"]["row"]["output_tokens"]==128 and
            x["request"]["task"]=="direct" and x["request"]["direction"]=="zh-en" for x in failed),
            "exact_length_failures")
    controls=sorted((x for x in expected if rows[x["id"]]["state"]=="succeeded" and
        x["request"]["direction"]=="zh-en" and finish(x)=="stop"),
        key=lambda x:digest(["issue60-cap-control-v1",x["id"]]))[:c["max_controls"]]
    require(len(controls)==c["max_controls"],"cap_controls")
    return [{"kind":"length_failure",**x} for x in failed]+[{"kind":"control",**x} for x in controls]

def frozen_cap(a,c,code):
    e2,e3=c11_archive(a.c11_archive,c)
    source=read_private(a.prior_c11/"source-plan-private.json")
    seal=read_private(a.prior_c11/"summary-sealed.json")
    require(seal==e3["sealed_set_commitments"] and digest(source)==seal["source_plan_sha256"]
            and source["code_sha"]==c["prior_head"] and source["release_sha256"]==c["c11_release_sha256"]
            and digest(source)==e2["source_preparation"]["source_plan_sha256"],"c11_source_seal_binding")
    rows={}
    for m in ("riva","plamo"):
        rows[m],doc=mt_rows(a.prior_c11,source,m)
        require(doc is not None and digest(rows[m])==seal["mt_receipt_sets"][m],"c11_sealed_mt_binding")
    items=select_cap(source,rows["plamo"],c)
    return {"schema":"nemovox-issue60-cap-plan/v1","code_sha":code,"release_sha256":a.release_sha,
            "source_plan_sha256":digest(source),"prior_mt_sets":seal["mt_receipt_sets"],
            "adapter":cap_config(c),"requests":items,"qualification":False},rows["plamo"]

def cap_projection(plan,old,new):
    require(set(new)=={i["id"] for i in plan["requests"]},"cap_receipt_coverage")
    groups={}
    for kind in ("length_failure","control"):
        counts=Counter()
        for item in plan["requests"]:
            if item["kind"]!=kind:continue
            rid=item["id"];before=old[rid]["receipt"]["response"]["row"];row=new[rid]
            counts["planned"]+=1
            counts[row["state"]]+=1
            if row["receipt"] is None:continue
            after=row["receipt"]["response"]["row"]
            require(before["prompt_ids_sha256"]==after["prompt_ids_sha256"]
                    and before["native_request"]["max_tokens"]==128
                    and after["native_request"]=={**before["native_request"],"max_tokens":plan["adapter"]["settings"]["max_tokens"]},
                    "cap_prompt_drift")
            require(row["receipt"]["observed"]["submitted_settings"]==plan["adapter"]["settings"],"cap_settings_receipt")
            counts["same_native_prompt"]+=1
            require(after["output_tokens"]<=plan["adapter"]["settings"]["max_tokens"],"cap_output_bound")
            counts["finish_"+str(after["finish_reason"]) if after["finish_reason"] in ("stop","length") else "finish_other"]+=1
            if row["state"]=="succeeded":
                counts["valid_output"]+=1
                if kind=="control":
                    counts["unchanged_text" if before["text"].strip()==after["text"].strip() else "changed_text"]+=1
        groups[kind]=dict(counts)
    return {"groups":groups,"operational":operational_projection(list(new.values())),
            "semantic_assessment":"NOT_ASSESSED","qualification":False,
            "scope":"Completion intervention only; no reference access, no correctness or production fallback claim"}

def run_cap(a,c,code):
    plan,old=frozen_cap(a,c,code)
    d=private_root(a.root)
    pp=d/"cap-plan-private.json"; attempt=d/"cap-attempt.json"; result=d/"cap-receipts-private.json"
    if a.action=="prepare-cap":
        require(not a.live and not a.allow_plamo_publisher_code and not attempt.exists() and not result.exists(),"cap_prepare_only")
        write_private(pp,plan)
        return {"plan_sha256":digest(plan),"work":dict(Counter(i["kind"] for i in plan["requests"])),"live":False}
    require(read_private(pp)==plan,"cap_plan_drift")
    if a.action=="summarize-cap":
        require(not a.live and not a.allow_plamo_publisher_code,"cap_summary_only")
        require(read_private(attempt)=={"plan_sha256":digest(plan)},"cap_attempt_binding")
        doc=read_private(result)
        require(doc["plan_sha256"]==digest(plan),"cap_receipt_plan")
        require(len(doc["work"])==len(plan["requests"]),"cap_coverage")
        rows={}
        for i,r in zip(plan["requests"],doc["work"],strict=True):
            if r["receipt"] is None:
                require(r==missing(i),"cap_missing_binding")
            else:require(r==receipt_row(i,r["receipt"]),"cap_receipt_binding")
            rows[i["id"]]=r
        return {**cap_projection(plan,old,rows),"failure_kind":doc["failure_kind"],"wall_s":doc["wall_s"]}
    require(a.live and a.allow_plamo_publisher_code and a.metadata is not None
            and not attempt.exists() and not result.exists() and shutil.disk_usage(d).free>=22*2**30,"cap_live_admission")
    require(file_sha(private_file(a.metadata))==c["metadata_sha256"],"metadata_identity")
    _,baseline=preflight(d)
    adapter=C6Adapter(plan["adapter"],admitted_metadata(a.metadata),d,True,sampler_factory=sampler_factory(baseline))
    require(adapter.identity==plan["adapter"]["identity"] and adapter.settings==plan["adapter"]["settings"],"cap_adapter")
    verify_execution_source(plan,{"plamo":adapter})
    write_private(attempt,{"plan_sha256":digest(plan)})
    start=time.monotonic();out={};failure=None
    try:
        out=adapter.execute([(i["id"],i["request"]) for i in plan["requests"]])
        require(set(out)=={i["id"] for i in plan["requests"]},"cap_native_coverage")
    except Exception as e:
        failure=type(e).__name__;out={}
        write_private(d/"cap-failure-private.json",{"type":failure,"message":str(e)})
    work=[receipt_row(i,out[i["id"]]) if i["id"] in out else missing(i) for i in plan["requests"]]
    write_private(result,{"plan_sha256":digest(plan),"work":work,"failure_kind":failure,"wall_s":time.monotonic()-start})
    return {**cap_projection(plan,old,{r["id"]:r for r in work}),"failure_kind":failure,"wall_s":time.monotonic()-start}

def missing(i):
    pre={"id":i["id"],"request_sha256":digest(i["request"]),"state":"not_returned","receipt":None}
    return {**pre,"receipt_sha256":digest(pre)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["development","prepare-cap","run-cap","summarize-cap"])
    for k in ("root","release","output"):
        p.add_argument("--"+k,type=Path,required=True)
    for k in ("prior-dev","prior-c8","c8-archive","c8-release","prior-c11","c11-archive","metadata"):
        p.add_argument("--"+k,type=Path)
    p.add_argument("--release-sha",required=True)
    p.add_argument("--live",action="store_true")
    p.add_argument("--allow-plamo-publisher-code",action="store_true")
    a=p.parse_args();c=contract();root=private_root(a.root)
    out=a.output.absolute()
    require(out.is_relative_to(root) and out!=root and not out.exists(),"new_output_in_root")
    code=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    verify_git_source(ROOT,code,[Path(__file__).absolute(),CONTRACT,ROOT/"scripts/capability_specialist_worker.py",
        ROOT/"scripts/capability_c4_runtime.py"])
    verify_execution_source({"code_sha":code},{})
    verify_release(a.release,a.release_sha,code,c)
    paths=(a.prior_dev,a.prior_c8) if a.action=="development" else (a.prior_c11,)
    for prior in paths:
        require(prior is not None,"prior_required")
        prior=private_root(prior)
        require(root!=prior and not root.is_relative_to(prior) and not prior.is_relative_to(root),"separate_decision_root")
    if a.action=="development":
        require(not a.live and not a.allow_plamo_publisher_code and a.c8_archive and a.c8_release,"development_read_only")
        data=development(a)
    else:
        require(a.c11_archive is not None,"c11_archive_required")
        data=run_cap(a,c,code)
    write_private(out,{**data,"code_sha":code,"release_sha256":a.release_sha})
    if a.action=="run-cap" and (data["failure_kind"] is not None or
            any(g.get("valid_output",0)!=g["planned"] for g in data["groups"].values())):return 2
    return 0

if __name__=="__main__":
    raise SystemExit(main())

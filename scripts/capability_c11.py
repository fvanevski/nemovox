"""C11 reference-grounded diagnostic. Not #58 formal validation or holdout."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import shutil
import subprocess
import time

from scripts.capability_eval import (digest, require, private_root, private_file,
    read_private, write_private, verify_git_source, verify_execution_source)
from scripts.capability_c10 import project_windows
from scripts.capability_c7 import (riva_control, native_config, c7_contract,
    operational_projection, average)
from scripts.capability_c7_corpus import reference_metrics
from scripts.capability_c7_runtime import preflight, sampler_factory
from scripts.capability_c6 import C6Adapter
from scripts.capability_acquisition import admitted_metadata
from scripts.capability_adapters import file_sha
from scripts.capability_c8_evidence import (probe_rows, control_cfg, receipt_row,
    store_row, load_rows, decision, stage_projection, reason_state)
from scripts.capability_c8 import run_reasoning
from scripts.capability_c8_runtime import c8_contract, ninfer_session, require_free
from scripts.capability_c9_qwen4 import run_qwen4, arm_root

ROOT=Path(__file__).resolve().parents[1]
CONTRACT=ROOT/"docs/capability-evaluation/ISSUE_59_C11_CONTRACT.json"
TRANSLATORS=("riva","plamo")
REASONERS=("ninfer","qwen4")
LANGS=("ja","zh","fr")
METRIC_NAMES=("token_multiset_f1","character_ngram_multiset_f1")

def contract():
    return json.loads(CONTRACT.read_text(encoding="utf-8"))

def authenticate_corpus(prior,archive,c):
    spec=c["c10"]
    require(archive.stat().st_size==spec["archive_bytes"]
            and file_sha(private_file(archive))==spec["archive_sha256"],"c10_archive_binding")
    roster=read_private(prior/"roster-private.json")
    require(digest(roster)==spec["roster_sha256"] and roster["inventory_sha256"]==spec["inventory_sha256"],
            "c10_roster_binding")
    inv=read_private(prior/"inventory-private.json")
    require(digest(inv)==spec["inventory_sha256"],"c10_inventory_binding")
    parents=roster["parents"]
    require(len(parents)==18 and len({p["recording_identity_sha256"] for p in parents})==18
            and len({p["media"]["sha256"] for p in parents})==18,"recording_identity")
    a=[p for p in parents if p["split"]=="validation"]
    b=[p for p in parents if p["split"]=="holdout"]
    require(digest(a)==spec["validation_sha256"] and digest(b)==spec["holdout_sha256"]
            and Counter(p["language"] for p in a)==Counter(p["language"] for p in b)==dict.fromkeys(LANGS,3)
            and all(len(p["windows"])==10 for p in parents),"split_binding")
    index=read_private(prior/"validation-private/private-index.json")
    require(len(index)==len(a) and digest(index)==spec["extraction_sha256"]
            and all(r["status"]=="extracted" and r["language"]==p["language"] and r["tier"]==p["tier"]
                    for r,p in zip(index,a,strict=True)),"c10_extraction_binding")
    return list(zip(a,index,strict=True))

def track_object(prior,parent,record,role):
    # Holdout content never loaded by this entrypoint.
    require(parent["split"]=="validation" and role in {"source","reference"},"validation_track_only")
    path=prior/"validation-private"/digest(parent)[:24]/(role+"-private.json")
    obj=read_private(path)
    require(digest(obj)==record["private_"+role+"_sha256"],"retained_track_binding")
    require(obj["windows"]==project_windows(obj["cues"],parent["windows"]),"retained_window_binding")
    return obj

def cue_text(cue):
    # Drop conventional inline presentation markup only; preserve bracketed
    # speech descriptions, names, punctuation and ambiguous text as data.
    s=re.sub(r"</?(?:i|b|u|s|font)(?:\s+[^>]*)?>","",cue["text"],flags=re.I)
    return " ".join(s.split())

def chunk_cues(cues,indices,max_chars,max_chunks):
    chunks=[];current=[];n=0
    for i in indices:
        t=cue_text(cues[i])
        if not t or len(t)>max_chars:return None
        if current and n+1+len(t)>max_chars:
            chunks.append(current);current=[];n=0
        current.append(i);n+=len(t)+(1 if n else 0)
    if current:chunks.append(current)
    return chunks if chunks and len(chunks)<=max_chunks else None

def join_cues(cues,indices):
    return "\n".join(cue_text(cues[i]) for i in indices)

def source_plan(prior,parents,c,code,release):
    policy=c["policy"];windows=[];items=[]
    for parent,record in parents:
        src=track_object(prior,parent,record,"source");cues=src["cues"]
        owners=Counter(i for w in src["windows"] for i in w["core"])
        for k,w in enumerate(src["windows"]):
            tag=digest(["c11",parent["recording_identity_sha256"],k])
            row={"id":tag,"parent":parent["recording_identity_sha256"],"language":parent["language"],
                 "window_index":k,"duration_ms":parent["duration_ms"],"state":"eligible",
                 "unit_ids":[],"source":"","source_context":{"before":"","after":""}}
            core=w["core"];margin=w["window"]
            if not core:row["state"]="no_source_cues"
            elif any(owners[i]!=1 for i in core):row["state"]="cue_ownership_conflict"
            elif any(cues[i]["end_ms"]>parent["duration_ms"]+1000 for i in core):row["state"]="source_outside_media"
            else:
                chunks=chunk_cues(cues,core,policy["max_chunk_chars"],policy["max_chunks_per_window"])
                if chunks is None:row["state"]="source_chunk_bound_or_empty"
                else:
                    row["source"]=join_cues(cues,core)
                    outside=[i for i in w["context"] if i not in core]
                    before=[i for i in outside if cues[i]["end_ms"]<=margin["start_ms"]]
                    after=[i for i in outside if cues[i]["start_ms"]>=margin["end_ms"]]
                    # Do not trim mid-cue. Retain nearest complete cues within
                    # each context cap; record actual context availability.
                    def bounded(indices,reverse=False):
                        kept=[]
                        for i in (list(reversed(indices)) if reverse else indices):
                            trial=sorted(kept+[i])
                            if len(join_cues(cues,trial))>policy["max_context_chars"]:break
                            kept=trial
                        return join_cues(cues,kept)
                    row["source_context"]={"before":bounded(before,True),"after":bounded(after)}
                    for j,inds in enumerate(chunks):
                        uid=digest([tag,j])
                        req={"task":"direct","direction":parent["language"]+"-en",
                             "owners":[{"id":uid,"source":join_cues(cues,inds)}]}
                        items.append({"id":uid,"request":req})
                        row["unit_ids"].append(uid)
            windows.append(row)
    require(len(windows)==policy["windows"] and 0<len(items)<=policy["max_translation_requests"]
            and len({i["id"] for i in items})==len(items),"source_plan_bound")
    return {"schema":"nemovox-c11-source-diagnostic/v1","code_sha":code,"release_sha256":release,
            "roster_sha256":c["c10"]["roster_sha256"],"policy_sha256":digest(policy),
            "windows":windows,"requests":items,"qualification":False}

def mt_config(name):
    return control_cfg("riva") if name=="riva" else native_config("c7-plamo-native-dev",c7_contract())

def mt_plan(source,name):
    return {"schema":"nemovox-c11-mt/v1","code_sha":source["code_sha"],"source_plan_sha256":digest(source),
            "adapter":mt_config(name),"requests":source["requests"]}

def mt_rows(root,source,name):
    d=root/name;plan=mt_plan(source,name)
    if not (d/"attempt.json").exists():
        require(not (d/"receipts.json").exists(),"orphan_mt_receipts")
        return {},None
    require(read_private(d/"plan.json")==plan and read_private(d/"attempt.json")=={"plan_sha256":digest(plan)},
            "mt_attempt_binding")
    if not (d/"receipts.json").exists():return {},None
    doc=read_private(d/"receipts.json");require(doc["plan_sha256"]==digest(plan),"mt_receipts_plan")
    work=doc["work"];expected=plan["requests"]
    require(len(work)==len(expected),"mt_receipt_coverage")
    for row,item in zip(work,expected,strict=True):
        if row["state"]=="not_returned":
            pre={"id":item["id"],"request_sha256":digest(item["request"]),"state":"not_returned","receipt":None}
            require(row=={**pre,"receipt_sha256":digest(pre)},"mt_missing_binding")
        else:require(row==receipt_row(item,row["receipt"]),"mt_receipt_binding")
    return {r["id"]:r for r in work},doc

def execute_mt(root,source,name,a,c):
    d=private_root(root/name);plan=mt_plan(source,name)
    require(not (d/"attempt.json").exists() and shutil.disk_usage(root).free>=22*2**30,"mt_no_replay_or_storage")
    _,baseline=preflight(d);factory=sampler_factory(baseline)
    if name=="riva":
        cfg,adapter=riva_control(a.inventory,a.resources,d,factory)
    else:
        cfg=mt_config(name)
        require(a.metadata is not None and a.allow_plamo_publisher_code,"plamo_prior_approval")
        adapter=C6Adapter(cfg,admitted_metadata(a.metadata),d,True,sampler_factory=factory)
    require(cfg==plan["adapter"] and adapter.identity==cfg["identity"] and adapter.settings==cfg["settings"],"mt_adapter_binding")
    verify_execution_source(plan,{name:adapter})
    pp=d/"plan.json"
    if pp.exists():require(read_private(pp)==plan,"mt_plan_drift")
    else:write_private(pp,plan)
    write_private(d/"attempt.json",{"plan_sha256":digest(plan)})
    start=time.monotonic();out={};failure=None
    try:
        out=adapter.execute([(i["id"],i["request"]) for i in plan["requests"]])
        require(set(out)=={i["id"] for i in plan["requests"]},"mt_output_coverage")
    except Exception as exc:
        failure=type(exc).__name__;out={}
        write_private(d/"failure-private.json",{"type":failure,"message":str(exc)})
    work=[]
    for item in plan["requests"]:
        if item["id"] in out:row=receipt_row(item,out[item["id"]])
        else:
            pre={"id":item["id"],"request_sha256":digest(item["request"]),"state":"not_returned","receipt":None}
            row={**pre,"receipt_sha256":digest(pre)}
        work.append(row)
    write_private(d/"receipts.json",{"plan_sha256":digest(plan),"work":work,"batch_failure_kind":failure,
                                     "wall_s":time.monotonic()-start})
    return 0 if all(r["state"]=="succeeded" for r in work) else 2

def window_output(w,rows):
    ids=w["unit_ids"]
    if not ids or any(rows.get(i,{}).get("state")!="succeeded" for i in ids):return None
    return "\n".join(rows[i]["receipt"]["result"]["text"].strip() for i in ids)

def reason_plan(source,mt,c):
    policy=c["policy"];pool=defaultdict(list);coverage=Counter()
    for w in source["windows"]:
        a,b=(window_output(w,mt[m]) for m in TRANSLATORS)
        if a is None or b is None:continue
        coverage[w["language"]+"_matched"]+=1
        if " ".join(a.split())==" ".join(b.split()):
            coverage[w["language"]+"_identical"]+=1;continue
        pool[w["parent"]].append((w,a,b))
    chosen=[]
    for parent,values in sorted(pool.items()):
        values.sort(key=lambda v:(not any(v[0]["source_context"].values()),digest([policy["seed"],v[0]["id"]])))
        chosen.extend(values[:policy["reason_pairs_per_parent"]])
    requests=probe_rows()
    for w,a,b in chosen:
        # Same first order in both conditions. Counterbalance using a frozen
        # hash, then reverse. Context is source-only; no target reference.
        first=("riva","plamo") if int(digest([policy["seed"],w["id"]])[-1],16)%2==0 else ("plamo","riva")
        texts={"riva":a,"plamo":b}
        for mode in ("isolated","context"):
            for order in (0,1):
                m=first if order==0 else first[::-1];rid=digest([w["id"],mode,order])
                mapping=dict(zip(("A","B"),m,strict=True))
                req={"task":"pairwise","direction":w["language"]+"-en",
                     "owners":[{"id":w["id"],"source":w["source"]}],
                     "options":{k:[{"id":w["id"],"english":texts[v]}] for k,v in mapping.items()}}
                if mode=="context":req["source_context"]=w["source_context"]
                requests.append({"id":rid,"kind":"natural","window_id":w["id"],"mode":mode,"order":order,
                                 "mapping":mapping,"request":req})
        coverage[w["language"]+"_selected"]+=1
        coverage[w["language"]+"_selected_context_nonempty"]+=int(any(w["source_context"].values()))
    require(len(chosen)<=policy["parents"]*policy["reason_pairs_per_parent"],"reason_bound")
    return {"schema":"nemovox-c11-reason-diagnostic/v1","code_sha":source["code_sha"],
            "release_sha256":source["release_sha256"],"source_plan_sha256":digest(source),
            "translation_receipt_sets":{m:digest(mt[m]) for m in TRANSLATORS},
            "coverage":dict(coverage),"requests":requests,"qualification":False}

def temporal_coverage(src,ref,window):
    """Clip intervals to the fixed core. No semantic alignment or cue pairing."""
    lo,hi=window["start_ms"],window["end_ms"]
    def merge(cues):
        out=[]
        for a,b in sorted((max(lo,c["start_ms"]),min(hi,c["end_ms"])) for c in cues):
            if b<=a:continue
            if out and a<=out[-1][1]:out[-1][1]=max(out[-1][1],b)
            else:out.append([a,b])
        return out
    a,b=merge(src),merge(ref)
    return {"source_ms":sum(y-x for x,y in a),"reference_ms":sum(y-x for x,y in b),
            "overlap_ms":sum(max(0,min(y,v)-max(x,u)) for x,y in a for u,v in b)}

def script_projection(cues):
    # Script evidence is not language identification of speech. In particular
    # Han characters cannot distinguish Mandarin from other Sinitic varieties.
    value="".join(cue_text(c) for c in cues)
    return {"kana_chars":sum("\u3040"<=x<="\u30ff" for x in value),
            "han_chars":sum("\u3400"<=x<="\u9fff" for x in value),
            "latin_ascii_letters":sum(("a"<=x<="z" or "A"<=x<="Z") for x in value)}

def reference_windows(prior,parents,source):
    refs={};stats=Counter();temporal=defaultdict(Counter)
    for parent,record in parents:
        src=track_object(prior,parent,record,"source")
        ref=track_object(prior,parent,record,"reference")
        lang=parent["language"];stats.update({lang+"_source_"+k:v for k,v in script_projection(src["cues"]).items()})
        for k,w in enumerate(ref["windows"]):
            tag=digest(["c11",parent["recording_identity_sha256"],k]);indices=w["core"]
            a=[src["cues"][i] for i in src["windows"][k]["core"]];b=[ref["cues"][i] for i in indices]
            coverage=temporal_coverage(a,b,w["window"])
            temporal[lang].update(coverage)
            if not indices:state="no_reference_cues"
            elif not a:state="no_source_cues"
            elif any(x["end_ms"]>parent["duration_ms"]+1000 for x in b):state="reference_outside_media"
            elif not coverage["overlap_ms"]:state="no_temporal_overlap"
            else:
                t=join_cues(ref["cues"],indices);state="provisional_temporal_reference" if t.strip() else "empty_reference"
                if state=="provisional_temporal_reference":refs[tag]=t
            stats[lang+"_"+state]+=1
        stats[lang+"_whole_track_outside_media"]+=sum(x["end_ms"]>parent["duration_ms"]+1000 for x in ref["cues"])
    return refs,dict(stats),{k:dict(v) for k,v in temporal.items()}

def paired(scores_a,scores_b):
    result={}
    for k in METRIC_NAMES:
        ds=[b[k]-a[k] for a,b in zip(scores_a,scores_b,strict=True) if a[k] is not None and b[k] is not None]
        result[k]={"n":len(ds),"mean_delta":sum(ds)/len(ds) if ds else None,
                   "challenger_higher":sum(d>1e-12 for d in ds),"control_higher":sum(d< -1e-12 for d in ds),
                   "equal":sum(abs(d)<=1e-12 for d in ds)}
    return result

def parent_range(scores):
    return {k:{"min":min(v),"max":max(v)} if (v:=[r[k] for r in scores if r[k] is not None]) else
            {"min":None,"max":None} for k in METRIC_NAMES}

def summary(root,prior,parents,source,mt,docs,rplan,c):
    refs,refstats,temporal=reference_windows(prior,parents,source)
    rows={};stages={}
    if rplan:
        for model in REASONERS:
            d=root/"ninfer" if model=="ninfer" else arm_root(root,rplan)
            if (d/"attempt.json").exists():
                require(read_private(d/"attempt.json")=={"arm":model,"plan_sha256":digest(rplan)},"reason_attempt_binding")
            rows[model]=load_rows(d,rplan["requests"],individual_attempts=True)
            stage=read_private(d/"stage.json") if (d/"stage.json").exists() else None
            states=Counter(reason_state(d,i,rows[model].get(i["id"]),stage) for i in rplan["requests"])
            stages[model]={"states":dict(states),"stage":stage,"runtime":stage_projection(d),
                           "receipt_set_sha256":digest(rows[model]),"operational":operational_projection(list(rows[model].values()))}
    groups={}
    for lang in LANGS:
        ws=[w for w in source["windows"] if w["language"]==lang]
        g={"windows":len(ws),"source_states":dict(Counter(w["state"] for w in ws)),
           "provisional_reference_windows":sum(w["id"] in refs for w in ws),"models":{}}
        common=[w for w in ws if w["id"] in refs and all(window_output(w,mt[m]) is not None for m in TRANSLATORS)]
        scores={m:[reference_metrics(window_output(w,mt[m]),refs[w["id"]]) for w in common] for m in TRANSLATORS}
        g["common_scored_windows"]=len(common)
        g["paired_reference_overlap"]=paired(scores["riva"],scores["plamo"])
        for m in TRANSLATORS:
            eligible=[w for w in ws if window_output(w,mt[m]) is not None]
            pm=[]
            for parent in {w["parent"] for w in common}:
                ix=[i for i,w in enumerate(common) if w["parent"]==parent]
                pm.append(average([scores[m][i] for i in ix]))
            available=[w for w in eligible if w["id"] in refs]
            g["models"][m]={"complete_windows":len(eligible),"common_reference_overlap":average(scores[m]),
                "own_reference_scored_windows":len(available),
                "own_reference_overlap":average([reference_metrics(window_output(w,mt[m]),refs[w["id"]]) for w in available]),
                "parent_macro_overlap":average(pm),"parent_overlap_range":parent_range(pm),"parents_scored":len(pm)}
        if rplan:
            picked={i["window_id"] for i in rplan["requests"] if i["kind"]=="natural" and i["request"]["direction"]==lang+"-en"}
            g["reason_windows"]=len(picked);g["reasoners"]={}
            for model in REASONERS:
                rs=rows[model];counts=Counter();scores0=[];scores1=[];scores2=[]
                for w in ws:
                    if w["id"] not in picked:continue
                    items=[i for i in rplan["requests"] if i.get("window_id")==w["id"]]
                    choices={(i["mode"],i["order"]):decision(i,rs.get(i["id"],{})) for i in items}
                    iso=[choices.get(("isolated",k)) for k in (0,1)]
                    ctx=[choices.get(("context",k)) for k in (0,1)]
                    for mode,v in (("isolated",iso),("context",ctx)):
                        counts[mode+"_both_valid"]+=int(all(x is not None for x in v))
                        counts[mode+"_stable"]+=int(v[0] is not None and v[0]==v[1])
                        for choice in v:counts[mode+"_choice_"+(choice or "missing")]+=1
                    if all(x is not None for x in iso+ctx) and any(w["source_context"].values()):
                        counts["context_nonempty_all_valid"]+=1
                        counts["context_changed_stable_choice"]+=int(iso[0]==iso[1] and ctx[0]==ctx[1] and iso[0]!=ctx[0])
                    switch=ctx==["plamo","plamo"];counts["illustrative_switches"]+=int(switch)
                    # Same subset for both controllers; missing decision means
                    # illustrative policy retains control, not successful review.
                    if w["id"] in refs:
                        a,b=(window_output(w,mt[m]) for m in TRANSLATORS)
                        scores0.append(reference_metrics(a,refs[w["id"]]))
                        scores1.append(reference_metrics(b,refs[w["id"]]))
                        scores2.append(reference_metrics(b if switch else a,refs[w["id"]]))
                g["reasoners"][model]={"decisions":dict(counts),"reference_scored_windows":len(scores0),
                    "control_overlap":average(scores0),"challenger_overlap":average(scores1),"illustrative_delivery_overlap":average(scores2),
                    "delivery_vs_control_proxy":paired(scores0,scores2)}
            agree=Counter()
            for i in rplan["requests"]:
                if i["kind"]!="natural" or i["request"]["direction"]!=lang+"-en":continue
                a,b=(decision(i,rows[m].get(i["id"],{})) for m in REASONERS)
                if a is not None and b is not None:
                    agree[i["mode"]+"_both_valid"]+=1
                    agree[i["mode"]+"_agree"]+=int(a==b)
            g["matched_reasoner_agreement"]=dict(agree)
        groups[lang]=g
    return {"schema":"nemovox-c11-summary/v1","source_plan_sha256":digest(source),
            "reference_availability":refstats,"core_temporal_coverage_ms":temporal,
            "reason_plan_sha256":digest(rplan) if rplan else None,
            "reason_coverage":rplan["coverage"] if rplan else {},"groups":groups,"reasoner_stages":stages,
            "translation_stages":{m:{"receipt_set_sha256":digest(docs[m]) if docs[m] else None,
                  "states":dict(Counter(mt[m].get(i["id"],{}).get("state",
                      "attempted_unknown" if (root/m/"attempt.json").exists() else "not_attempted") for i in source["requests"])),
                  "wall_s":docs[m]["wall_s"] if docs[m] else None,
                  "failure_kind":docs[m]["batch_failure_kind"] if docs[m] else None,
                  "operational":operational_projection(list(mt[m].values()))} for m in TRANSLATORS},
            "semantic_assessment":"NOT_ASSESSED","source_fidelity":"UNESTABLISHED",
            "mandarin_specificity":"UNESTABLISHED","reference_origin":"UNKNOWN",
            "holdout_semantic_content_opened":False,"formal_validation":"NOT_ADMITTED","qualification":False,
            "metrics":"descriptive provisional temporal reference overlap; not semantic accuracy or promotion"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","translate","freeze-reason","reason","summarize"])
    for key in ("root","prior-c10","prior-archive","release"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--release-sha",required=True)
    p.add_argument("--arm",choices=[*TRANSLATORS,*REASONERS])
    p.add_argument("--inventory",type=Path);p.add_argument("--resources",type=Path);p.add_argument("--metadata",type=Path)
    p.add_argument("--output",type=Path);p.add_argument("--live",action="store_true")
    p.add_argument("--confirm-local-processing",action="store_true")
    p.add_argument("--allow-plamo-publisher-code",action="store_true")
    p.add_argument("--recover-startup",action="store_true");p.add_argument("--recovery-reason")
    a=p.parse_args();c=contract();root=private_root(a.root);prior=private_root(a.prior_c10)
    require(root!=prior and not root.is_relative_to(prior) and not prior.is_relative_to(root),"separate_c11_root")
    code=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    verify_git_source(ROOT,code,[Path(__file__).absolute(),CONTRACT,
        ROOT/"docs/capability-evaluation/ISSUE_59_C7_CONTRACT.json",
        ROOT/"docs/capability-evaluation/ISSUE_59_C8_CONTRACT.json",
        ROOT/"docs/capability-evaluation/ISSUE_59_C9_AI_CONTINUATION.json"])
    verify_execution_source({"code_sha":code},{})
    require(read_private(a.release)=={"schema":"nemovox-issue59-c11-release/v1","code_sha":code,
        "contract_sha256":digest(c),"prior_head":c["prior_head"]} and digest(read_private(a.release))==a.release_sha,
        "c11_release_binding")
    require(a.confirm_local_processing,"local_private_processing_required")
    parents=authenticate_corpus(prior,a.prior_archive,c)
    source=source_plan(prior,parents,c,code,a.release_sha)
    if a.action=="prepare":
        require(not a.live and a.arm is None and a.output is not None,"prepare_only")
        write_private(root/"source-plan-private.json",source)
        for m in (*TRANSLATORS,"ninfer"):(root/m).mkdir(mode=0o700)
        write_private(a.output,{"source_plan_sha256":digest(source),"requests":len(source["requests"]),
            "groups":{l:dict(Counter(w["state"] for w in source["windows"] if w["language"]==l)) for l in LANGS},
            "reference_text_read":False,"holdout_text_read":False,"qualification":False})
        return 0
    require(read_private(root/"source-plan-private.json")==source,"source_plan_drift")
    if a.action=="translate":
        require(a.live and a.arm in TRANSLATORS and a.output is None and not (root/"reason-plan-private.json").exists()
                and not (root/"summary-sealed.json").exists(),"translation_phase")
        return execute_mt(root,source,a.arm,a,c)
    mt={};docs={}
    for m in TRANSLATORS:mt[m],docs[m]=mt_rows(root,source,m)
    rp=root/"reason-plan-private.json"
    if a.action=="freeze-reason":
        require(not a.live and a.arm is None and a.output is not None and not (root/"summary-sealed.json").exists(),"freeze_reason_only")
        plan=reason_plan(source,mt,c)
        write_private(rp,plan)
        write_private(a.output,{"reason_plan_sha256":digest(plan),"coverage":plan["coverage"],
            "requests":len(plan["requests"]),"reference_text_read":False,"qualification":False})
        return 0
    plan=read_private(rp) if rp.exists() else None
    if plan is not None:require(plan==reason_plan(source,mt,c),"reason_plan_drift")
    if a.action=="summarize":
        require(not a.live and a.arm is None and a.output is not None,"summary_only")
        # Seal before opening reference content. No further candidate inference
        # on this scratch after a summary attempt, even if scoring fails.
        reason_sets={}
        if plan is not None:
            for m in REASONERS:
                d=root/"ninfer" if m=="ninfer" else arm_root(root,plan)
                reason_sets[m]=digest(load_rows(d,plan["requests"],individual_attempts=True))
        sealed={"source_plan_sha256":digest(source),"reason_plan_sha256":digest(plan) if plan else None,
                "mt_receipt_sets":{m:digest(mt[m]) for m in TRANSLATORS},"reason_receipt_sets":reason_sets}
        marker=root/"summary-sealed.json"
        if marker.exists():require(read_private(marker)==sealed,"sealed_scoring_inputs_drift")
        else:write_private(marker,sealed)
        write_private(a.output,summary(root,prior,parents,source,mt,docs,plan,c))
        return 0
    require(a.live and a.arm in REASONERS and a.output is None and plan is not None
            and len(plan["requests"])>4 and not (root/"summary-sealed.json").exists(),"reason_live_scope")
    if a.arm=="qwen4":
        spec=json.loads((ROOT/"docs/capability-evaluation/ISSUE_59_C9_AI_CONTINUATION.json").read_text())["qwen4"]
        spec={**spec,"work":dict(Counter(i["kind"] for i in plan["requests"]))}
        return run_qwen4(root,plan,spec,a.recover_startup,a.recovery_reason)
    require(not a.recover_startup and a.recovery_reason is None,"qwen4_recovery_only")
    require(a.inventory is not None and a.resources is not None
            and file_sha(private_file(a.inventory))==c["controls"]["inventory_sha256"]
            and file_sha(a.resources)==c["controls"]["resources_sha256"],"ninfer_control_inputs")
    d=private_root(root/"ninfer");require(not (d/"attempt.json").exists(),"no_replay")
    require_free(8001);_,baseline=preflight(d)
    return run_reasoning("ninfer",root,plan,ninfer_session(c8_contract()["ninfer"],read_private(a.inventory),
        a.resources,d,baseline,control_cfg("ninfer")))

if __name__=="__main__":
    raise SystemExit(main())

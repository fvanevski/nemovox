"""#73 Slice 5: authenticated offline diagnosis plus bounded revised-contract research.

No production consumers. Historical Slice 4 producer and replay are unchanged.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import tarfile

from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_projection import replay_comparisons
from scripts import (proportionate_narrative as p,narrative_situation as n,
                     staged_narrative_review as s,qualify_narrative_situation as q,
                     reference_qc as qc,qualify_staged_narrative as old)
from scripts.semantic_evidence import admit_source

OLD_SOURCE="327550293972190646a5f64fba69b6bd748666c1"
OLD_TREE="def9175bf7194a13bc98defbe9b15cc6d1cda22c"
ARCHIVE="023f45384686dc428108f2722705b6ea94023bb9193692031735235cfd181a47"
MANIFEST="e829b8a421421235fe6efb13a0615dd4bb0a2bbd21ef4743d8168bbc14f2e8e6"
LIMITS={"rec_04":20,"rec_11":15}
PRIOR_COUNTS={"rec_04":31,"rec_11":10}
HISTORICAL_CALLS=59
CAMPAIGN_CAP=96
SCHEMA="nemovox-slice5-proportionate/v1"


def archive(path):
    q.check_file(path,{"bytes":122369,"sha256":ARCHIVE})
    with tarfile.open(path,"r:gz") as tar:
        ms=tar.getmembers()
        s.require(len(ms)==9 and len({m.name for m in ms})==9 and all(
            m.isfile() and Path(m.name).name==m.name and 0<=m.size<=1000000 for m in ms),
            "Unsafe Slice 4 archive")
        raw={m.name:tar.extractfile(m).read() for m in ms}
    s.require(q.sha(raw["manifest.json"])==MANIFEST,"Slice 4 manifest drift")
    manifest=json.loads(raw["manifest.json"])
    s.require(manifest["effective_head_sha"]==OLD_SOURCE and manifest["effective_tree"]==OLD_TREE,
              "Slice 4 producer drift")
    s.require(set(raw)-{"manifest.json"}=={m["name"] for m in manifest["members"]} and
              all(len(raw[m["name"]])==m["bytes"] and q.sha(raw[m["name"]])==m["sha256"]
                  for m in manifest["members"]),"Slice 4 member identity drift")
    return {k:json.loads(v) for k,v in raw.items() if k.endswith(".json")}


def admit(args):
    packet=archive(args.slice4_archive)
    plan,rows,track,proof=q.historical_inputs(args)
    alias=args.alias;root=Path(args.slice4_run).resolve(strict=True)
    expected={"commit":OLD_SOURCE,"tree":OLD_TREE,"runtime_fingerprint":q.RUNTIME}
    s.require(q.execution_identity(args,OLD_SOURCE)==expected and
              qc.read(root/"run-identity.json")==expected and
              qc.read(root/"runtime.json")["fingerprint"]==q.RUNTIME,
              "Slice 4 producer/runtime drift")
    s.require(qc.read(root/"plan.json")==plan and qc.read(root/"baseline-proof.json")==proof and
              packet[alias+"-admission.json"]==proof,"Slice 4 frozen admission drift")
    replay=q.Replay(root,q.RECORDING_CAP)
    result=q.execute(replay,plan["view"],rows,plan["windows"],track,reverse_order=alias=="rec_11")
    replay.finish()
    seal=q.seal_result(plan,result,proof,replay.receipts,expected)
    s.require(qc.read(root/"observation.json")==seal and
              len(replay.receipts)==PRIOR_COUNTS[alias],"Slice 4 observation drift")
    packs=q.packages_for(plan["view"],result,digest(seal))
    s.require(all(qc.read(root/k)==v for k,v in packs.items()),"Prior package drift")
    proj=q.screened(plan["view"],result,proof,replay.receipts,digest(seal),packs)
    proj["producer"]=expected
    s.require(proj==packet[alias+"-projection.json"]==qc.read(root/"screened-projection.json"),
              "Prior screened projection drift")
    s.require(set(result["pools"])=={o for w in plan["windows"] for o in w},
              "Incomplete retained candidate pools")
    s.require(result["status"]=="PARTIAL" and len(result["failures"])==(6 if alias=="rec_04" else 4),
              "Unexpected prior failure denominator")
    return plan,rows,track,proof,result,replay.receipts,proj


def safe_decision(d):
    return {k:v for k,v in d.items() if k!="vetoes"}|{
        "vetoes":[{k:v for k,v in x.items() if k!="basis"}|
                  {"basis_sha256":digest(x["basis"])} for x in d["vetoes"]]}


def diagnose(args,plan,proof,prior,receipts):
    root=Path(args.slice4_run)
    view=plan["view"]
    cases={}
    for i,r in enumerate(receipts):
        stage=r["stage"]
        if stage not in prior["failures"]:
            continue
        name=f"{i:03d}-{stage}"
        req=qc.read(root/(name+".intent.json"))
        reply=qc.read(root/(name+".response.json"))
        receipt=qc.read(root/(name+".receipt.json"))
        q.verify_receipt(req,reply,receipt,req,stage)
        s.require(receipt==r,"Retained diagnostic receipt drift")
        content=reply["choices"][0]["message"]["content"]
        case={"historical_failure":prior["failures"][stage],"request_sha256":digest(req),
              "response_sha256":digest(reply),"receipt_sha256":digest(receipt),
              "trailing_whitespace_chars":len(content)-len(content.rstrip()),
              "content_chars":len(content),"whitespace_chars":sum(c.isspace() for c in content)}
        try:
            decoded,finish=p.terminal_json(reply)
        except s.ModelResponseError:
            case["complete_unique_json"]=False
        else:
            case["complete_unique_json"]=True
            if stage.startswith(("N1-","N2-")):
                hi=None if stage.startswith("N1-") else n.progress_band(len(view["owners"]),0,[])[1]
                case["boundary_diagnosis"]=p.boundary_diagnosis(view,reply,hi)
            elif "-select-" in stage:
                # Use actual payload, not an inferred group or catalog.
                payload=json.loads(req["messages"][-1]["content"])
                pools={d["owner"]:d["candidates"] for d in payload["decisions"]}
                contexts={d["owner"]:d["narrative"] for d in payload["decisions"]}
                s.require(all(prior["pools"][o]==v for o,v in pools.items()),
                          "Historical selector pool drift")
                if isinstance(decoded,dict):
                    case["partition_diagnosis"]={o:p.partition_diagnosis(pool,decoded.get(o))
                                                 for o,pool in pools.items()}
                    recovered=p.select_result(pools,reply,contexts,legacy=True)
                    case["prospective_re_admission"]={**recovered,"decisions":{
                        o:safe_decision(v) for o,v in recovered["decisions"].items()}}
        cases[stage]=case
    s.require(set(cases)==set(prior["failures"]),"Missing retained failure case")
    # Resolve the historical comparator denominator from actual rows and final
    # references; report only known owner/member IDs and status commitments.
    b=Path(args.prior_run)
    report=qc.read(b/"baseline.report.json")
    selected=qc.read(b/"baseline.selected.json")
    contract=qc.read(args.contract)
    replay=replay_comparisons({"source":contract["source"],"source_language":view["language"],
                              "utterances":selected,"translation_review":report},
                             qc.read(b/"baseline.checkpoint.json"))
    s.require(replay["decision_count"]==proof["baseline_decision_count"]==
              (12 if args.alias=="rec_04" else 11),"Baseline denominator drift")
    owners={o for w in plan["windows"] for o in w}
    members={i for o in owners for i in s.ownermap(view)[o]}
    missing=[{"id":x["id"],"status_sha256":digest(x["status"]),
              "status":x["status"] if x["status"] in (None,"unchanged","corrected","not_required",
                     "review_skipped","review_deferred","review_unchanged") else "other_recorded_status",
              "comparison_state":x["comparison_state"]}
             for x in replay["rows_without_final_comparison_reference"] if x["id"] in members]
    return {"schema":SCHEMA,"alias":args.alias,"prior_producer":OLD_SOURCE,
            "prior_archive":ARCHIVE,"plan_sha256":digest(plan),"prior_physical_count":len(receipts),
            "historical_failures":cases,"frozen_owners":len(owners),
            "final_bound_comparisons":replay["decision_count"],"unbound_frozen_members":missing,
            "historical_outcomes_unchanged":True}


def revision_targets(view,windows,cats):
    """One first eligible canonical owner per already revised unit, max two.
    Separately exposed diagnostic, never replaces the frozen windows."""
    excluded={o for w in windows for o in w}
    result=[]
    if not {"N2","N3"}<=set(cats):
        return result
    for before,after in zip(cats["N2"]["units"],cats["N3"]["units"],strict=True):
        s.require(before["owners"]==after["owners"],"Revision changed owner membership")
        if before["arc_id"]!=after["arc_id"]:
            for o in before["owners"]:
                if o not in excluded and p.context(cats["N2"],o) and p.context(cats["N3"],o):
                    if p.context(cats["N2"],o)!=p.context(cats["N3"],o):
                        result.append(o)
                        break
        if len(result)==2:
            break
    return result


def execute(call,alias,view,rows,windows,baseline,prior):
    pools=deepcopy(prior["pools"])
    cats=deepcopy(prior["catalogs"])
    failures={};ledger={};cache={}
    # Cache only exact complete request identity, including schema/controls.
    # Terminal failure is also cached; never spend another call to resample it.
    def stage(name,prompt,payload,schema,parse,budget=1024):
        req=q.request(name,prompt,payload,schema,budget)
        key=digest(req)
        if key in cache:
            reply,origin=cache[key]
            ledger[name]={"mode":"EXACT_REQUEST_REUSE","origin":origin,
                          "intent_sha256":key,"wire_sha256":q.sha(q.wire(req))}
        else:
            try:
                reply=call(name,prompt,payload,schema,budget=budget)
            except q.CapacityAdmissionError as exc:
                failures[name]=exc.proof
                ledger[name]={"mode":"CAPACITY_BLOCKED","intent_sha256":key}
                return None
            cache[key]=(reply,name)
            ledger[name]={"mode":"PHYSICAL","origin":name,"intent_sha256":key,
                          "wire_sha256":q.sha(q.wire(req))}
        try:
            return parse(reply)
        except s.ModelResponseError as exc:
            failures[name]={"status":"MODEL_OUTPUT_CONTRACT_REJECTED",
                            "reason_sha256":digest(str(exc)),"response_sha256":digest(reply),
                            "finish_reason":reply["choices"][0]["finish_reason"],
                            "content_chars":len(reply["choices"][0]["message"]["content"]),
                            "whitespace_chars":sum(x.isspace() for x in reply["choices"][0]["message"]["content"])}
            return None
    if alias=="rec_11":
        # Changed representation, not unchanged retry. Historical end-only
        # partitions are not repaired by guessing membership.
        out=stage("N1-explicit-intervals",p.CAT_PROMPT,p.alias_ledger(view),p.catalog_schema(view),
                  lambda r:p.catalog_result(view,r),2048)
        if out is not None:
            cats["N1"]=out
    arm="C2" if alias=="rec_04" else "C1"
    d_arm="D"+arm[1:]
    cat=cats.get("N"+arm[1:])
    decisions={"B":{},arm:{}};groups=[]
    for i,w in enumerate(n.pairs(windows)):
        active={o:pools[o] for o in w if len(pools[o])>1}
        for o in w:
            if len(pools[o])==1:
                for a in decisions:
                    decisions[a][o]={"choice":"original","ranking":["original"],"vetoes":[],
                                     "quarantined":[],"unassessed":[],"issues":[],
                                     "status":"NO_DISTINCT_CORRECTION"}
        if not active:
            continue
        # Keep the same active subset and schema in the paired requests.
        # If any owner lacks narrative, that group is unavailable as a
        # treatment. Local B remains independently useful.
        base,bs,_=p.selector_request(view,active)
        order=["B",arm] if (i+int(alias=="rec_11"))%2==0 else [arm,"B"]
        g={"group":i,"owners":list(active),"arms":{}}
        for a in order:
            ctxcat=cat if a==arm else None
            if a==arm and (ctxcat is None or any(p.context(ctxcat,o) is None for o in active)):
                g["arms"][a]={"status":"UNAVAILABLE_NARRATIVE"}
                continue
            payload,schema,ctx=p.selector_request(view,active,ctxcat)
            norm=deepcopy(payload)
            for item in norm["decisions"]:
                item["narrative"]=None
            s.require(norm==base and schema==bs,"Unmatched selector intervention")
            name=f"{a}-select-{i}"
            out=stage(name,p.SELECT_PROMPT,payload,schema,
                      lambda r:p.select_result(active,r,ctx))
            g["arms"][a]={"stage":name,"status":"REJECTED"} if out is None else {
                "stage":name,"status":"OBSERVED","rejected":out["rejected"],
                "foreign_owner_count":out["foreign_owner_count"],"finish_reason":out["finish_reason"]}
            if out is not None:
                decisions[a].update(out["decisions"])
        groups.append(g)
    expected={o for w in windows for o in w}
    choices={a:{o:v["choice"] for o,v in ds.items() if v["choice"] is not None}
             for a,ds in decisions.items()}
    tracks={"A":deepcopy(baseline)}
    for a in ("B",arm):
        if set(choices[a])==expected and (a=="B" or cat is not None):
            tracks[a]=s.track(view,pools,choices[a])
    # Partial observations are still useful. Use primary for nonselected
    # context rows in a diagnostic provisional passage, not a treated decision.
    # Never count that as complete delivery or override an explicit veto.
    provisional=s.track(view,pools,choices[arm])
    smoothing={}
    choices[d_arm]={o:c for o,c in choices[arm].items() if c=="original"}
    for i,w in enumerate(windows):
        active={o:pools[o] for o in w if choices[arm].get(o) not in (None,"original")}
        if not active:
            continue
        payload,schema=p.smooth_request(view,active,decisions[arm],provisional)
        name=f"{d_arm}-smooth-{i}"
        out=stage(name,p.SMOOTH_PROMPT,payload,schema,
                  lambda r:p.smooth_result(view,active,decisions[arm],provisional,r))
        smoothing[name]=out
        if out is not None:
            choices[d_arm].update({o:v["choice"] for o,v in out["decisions"].items()})
    if arm in tracks and set(choices[d_arm])==expected:
        tracks[d_arm]=s.track(view,pools,choices[d_arm])
    # Separate revision-exposed diagnostic. No substitute if no useful
    # candidate generated at a selected target; no new natural baseline.
    targeted={}
    if alias=="rec_04":
        for i,o in enumerate(revision_targets(view,windows,cats)):
            pool=stage(f"revision-generate-{i}",s.GENERATOR,s.generator_payload(view,[o],rows),
                       s.candidate_schema(view,[o]),lambda r:s.candidates(view,[o],r),2048)
            entry={"owner":o,"pool":pool,"arms":{}}
            targeted[str(i)]=entry
            if not pool or len(pool[o])<=1:
                continue
            base,bs,_=p.selector_request(view,pool)
            for a in (("C2","C3") if i%2==0 else ("C3","C2")):
                payload,schema,ctx=p.selector_request(view,pool,cats["N"+a[1:]])
                norm=deepcopy(payload);norm["decisions"][0]["narrative"]=None
                s.require(norm==base and schema==bs and ctx[o] is not None,
                          "Unmatched revision-exposed diagnostic")
                name=f"revision-{a}-select-{i}"
                entry["arms"][a]=stage(name,p.SELECT_PROMPT,payload,schema,
                                       lambda r:p.select_result(pool,r,ctx))
    s.require(all(set(t)==set(baseline) for t in tracks.values()),"Track identity drift")
    return {"alias":alias,"arm":arm,"smoother":d_arm,"catalogs":cats,"pools":pools,
            "decisions":decisions,"choices":choices,"tracks":tracks,"groups":groups,
            "smoothing":smoothing,"targeted":targeted,"failures":failures,
            "call_ledger":ledger,"provisional_sha256":digest(provisional),
            "provisional_complete":arm in tracks,
            "status":"COMPLETE_TRACKS" if {arm,d_arm,"B"}<=set(tracks) else "PARTIAL"}


def assessment(view,result,identity):
    # Reuse canonical track/candidate blinding, keep revised-unit diagnostic
    # separate and anonymous; no arm names or provider explanations in questions.
    questions,mapping=old.blind_package(view,result,identity)
    questions["scope"]="exposed_development_not_independent_quality"
    partial=[];pm={}
    for a,ds in result["choices"].items():
        if a in result["tracks"]:
            continue
        for o,c in ds.items():
            key=digest([identity,"partial",a,o])[:16]
            partial.append({"id":key,"owner":o,"allocation":result["pools"][o][c]})
            pm[key]={"arm":a,"owner":o}
    questions["partial_choices"]=sorted(partial,key=lambda v:v["id"])
    mapping["partial_choices"]=pm
    target=[];tm={}
    for item in result["targeted"].values():
        o=item["owner"]
        if not item["pool"]:
            continue
        candidates=[]
        for c,text in item["pool"][o].items():
            key=digest([identity,"target-candidate",o,c])[:16]
            candidates.append({"id":key,"allocation":text})
            tm[key]={"owner":o,"candidate":c}
        selected=[]
        for a,r in item["arms"].items():
            if r and o in r["decisions"] and r["decisions"][o]["choice"] is not None:
                c=r["decisions"][o]["choice"]
                key=digest([identity,"target-selected",o,a])[:16]
                selected.append({"id":key,"allocation":item["pool"][o][c]})
                tm[key]={"owner":o,"arm":a,"candidate":c}
        target.append({"owner":o,"candidates":sorted(candidates,key=lambda x:x["id"]),
                       "selected":sorted(selected,key=lambda x:x["id"])})
    questions["revision_exposed_diagnostics"]=target
    mapping["revision_exposed_diagnostics"]=tm
    mapping["questions_sha256"]=digest(questions)
    cats=[];cm={}
    for a,cat in result["catalogs"].items():
        key=digest([identity,"catalog",a])[:16]
        cats.append({"id":key,"units":[n.compact_unit(u) for u in cat["units"]]})
        cm[key]=a
    intrinsic={"observation_sha256":identity,"source":n.ledger(view),
               "catalogs":sorted(cats,key=lambda x:x["id"]),
               "rubric":["internal_coherence","boundary_appropriateness","long_range_context",
                         "inferential_calibration","decision_relevance","unsupported_inference"],
               "instruction":"Assess source-relative defensible narrative reconstruction; not independent sensory truth."}
    return {"assessment-questions.json":questions,"assessment-mapping.json":mapping,
            "narrative-assessment-questions.json":intrinsic,
            "narrative-assessment-mapping.json":{"catalogs":cm,"questions_sha256":digest(intrinsic)}}


def projection(result,proof,prior_receipts,receipts,identity,packs,diagnosis):
    arm=result["arm"];d_arm=result["smoother"]
    def measure(items):
        return {"calls":len(items),"uncached_plus_output":sum(r["uncached_prompt_tokens"]+r["output_tokens"] for r in items),
                "native_wall_s":sum(r["wall_s"] for r in items)}
    prior_native=[r["native"] for r in prior_receipts]
    new_native=[r["native"] for r in receipts]
    # Actual prospective integrated cost uses reused generation/catalog
    # observations, corresponding new C/D, not research-only B or targeted
    # cells. Failed included required stages are counted, not erased.
    selected=[r["native"] for r in prior_receipts if r["stage"].startswith("generate-") or
              (result["alias"]=="rec_04" and r["stage"].startswith("N2-"))]
    selected +=[r["native"] for r in receipts if r["stage"].startswith(
        (arm+"-select-",d_arm+"-smooth-","N1-explicit-intervals"))]
    # Exact reuse may bind a corresponding physical call to another stage.
    origins={x["origin"] for k,x in result["call_ledger"].items()
             if k.startswith((arm+"-select-",d_arm+"-smooth-","N1-explicit-intervals"))
             and "origin" in x}
    selected=[r["native"] for r in prior_receipts if r["stage"].startswith("generate-") or
              (result["alias"]=="rec_04" and r["stage"].startswith("N2-"))]+[
              r["native"] for r in receipts if r["stage"] in origins]
    control=measure(proof["baseline_receipts"]);integrated=measure(selected)
    complete=d_arm in result["tracks"]
    integrated.update(status="MEASURED_DIAGNOSTIC" if complete else "NOT_COMPUTABLE_INCOMPLETE_ARM",
                      work_ratio=integrated["uncached_plus_output"]/control["uncached_plus_output"] if complete else None,
                      wall_ratio=integrated["native_wall_s"]/control["native_wall_s"] if complete else None)
    integrated["within_3x_screen"]=(integrated["work_ratio"]<=3 and integrated["wall_ratio"]<=3) if complete else None
    comparisons={}
    for a,b in (("B",arm),(arm,d_arm),("A",d_arm)):
        if a=="A":
            continue # A differs in generator and selection; compare track hashes/labels separately.
        common=set(result["choices"][a])&set(result["choices"][b])
        if a=="B":
            common={o for o in common if len(result["pools"][o])>1}
        comparisons[a+"_to_"+b]={"owners":sorted(common),"matched":len(common),
                                 "flips":sum(result["choices"][a][o]!=result["choices"][b][o] for o in common)}
    targeted={}
    for k,t in result["targeted"].items():
        o=t["owner"]
        targeted[k]={"owner":o,"pool":{c:digest(v) for c,v in (t["pool"] or {}).get(o,{}).items()},
                     "arms":{a:None if r is None else {**r,"decisions":{
                         x:safe_decision(v) for x,v in r["decisions"].items()}} for a,r in t["arms"].items()},
                     "actual_context_changed":p.context(result["catalogs"]["N2"],o)!=
                                              p.context(result["catalogs"]["N3"],o)}
    cats={a:{"sha256":digest(cat),"complete":cat.get("complete",True),
             "uncovered_owners":cat.get("uncovered_owners",[]),"rejected":cat.get("rejected",[]),
             "units":[{k:v for k,v in u.items() if k not in ("narrative","anchors")}|
                      {"narrative_sha256":digest(u["narrative"]),
                       "narrative_chars":len(u["narrative"] or ""),
                       "anchors":[{k:v for k,v in x.items() if k!="quote"}|
                                  {"quote_sha256":digest(x["quote"])} for x in u["anchors"]]}
                      for u in cat["units"]]} for a,cat in result["catalogs"].items()}
    return {"schema":SCHEMA,"scope":"exposed_development_not_independent_quality",
            "alias":result["alias"],"status":result["status"],"observation_sha256":identity,
            "diagnosis_sha256":digest(diagnosis),"catalogs":cats,"groups":result["groups"],
            "pools":{o:{c:digest(v) for c,v in pool.items()} for o,pool in result["pools"].items()},
            "decisions":{a:{o:safe_decision(v) for o,v in ds.items()} for a,ds in result["decisions"].items()},
            "choices":result["choices"],"smoothing":result["smoothing"],
            "complete_tracks":{a:digest(t) for a,t in result["tracks"].items()},
            "provisional_complete":result["provisional_complete"],
            "provisional_sha256":result["provisional_sha256"],
            "matched_comparisons":comparisons,"revision_exposed":targeted,
            "call_ledger":result["call_ledger"],"failures":result["failures"],
            "native_receipts":receipts,"cost":{"A":control,"prior_slice4_recording":measure(prior_native),
                "new_campaign":measure(new_native),"prospective_integrated":integrated},
            "package_hashes":{k:digest(v) for k,v in packs.items()},"quality_authority":"NOT_ESTABLISHED"}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    for cmd in ("diagnose","run","project"):
        x=sub.add_parser(cmd)
        for key in ("source-root","expected-commit","output","contract","provenance",
                    "retained-checkpoint","plan","prior-run","prior-archive","slice4-run","slice4-archive"):
            x.add_argument("--"+key,required=True)
        x.add_argument("--alias",choices=tuple(LIMITS),required=True)
        if cmd=="run":
            x.add_argument("--model-resources",required=True)
            x.add_argument("--confirm-live",action="store_true",required=True)
            x.add_argument("--diagnosis",required=True)
        if cmd=="project":
            x.add_argument("--run-root",required=True)
            x.add_argument("--producer-commit",required=True)
            x.add_argument("--diagnosis",required=True)
    args=parser.parse_args(argv)
    admit_source(args.source_root,args.expected_commit)
    for m in (p,n,s,q,qc,old):
        s.require(Path(m.__file__).resolve().is_relative_to(Path(args.source_root).resolve()),
                  "Wrong research import root")
    s.require(HISTORICAL_CALLS+sum(LIMITS.values())<=CAMPAIGN_CAP,"Campaign cap exceeded")
    plan,rows,track,proof,prior,prior_receipts,prior_proj=admit(args)
    diag=diagnose(args,plan,proof,prior,prior_receipts)
    if args.command=="diagnose":
        qc.write_new(args.output,diag)
        return 0
    s.require(qc.read(args.diagnosis)==diag,"Offline diagnosis changed or not admitted")
    view=plan["view"];windows=plan["windows"]
    if args.command=="project":
        root=Path(args.run_root)
        producer=q.retained_execution(args,root)
        s.require(qc.read(root/"diagnosis.json")==diag and qc.read(root/"plan.json")==plan,
                  "Revised run frozen input drift")
        call=q.Replay(root,LIMITS[args.alias])
        result=execute(call,args.alias,view,rows,windows,track,prior)
        call.finish()
    else:
        root=q.private_dir(args.output)
        producer=q.execution_identity(args,args.expected_commit)
        qc.write_new(root/"run-identity.json",producer)
        qc.write_new(root/"diagnosis.json",diag)
        qc.write_new(root/"plan.json",plan)
        with q.owned_client(args.model_resources,root) as client:
            call=q.Caller(client,root,LIMITS[args.alias])
            result=execute(call,args.alias,view,rows,windows,track,prior)
    seal={"schema":SCHEMA,"producer":producer,"plan_sha256":digest(plan),
          "prior_observation_sha256":prior_proj["observation_sha256"],
          "baseline_proof_sha256":digest(proof),"diagnosis_sha256":digest(diag),
          "stage_receipts_sha256":digest(call.receipts),"result":result}
    packs=assessment(view,result,digest(seal))
    proj=projection(result,proof,prior_receipts,call.receipts,digest(seal),packs,diag)
    proj["producer"]=producer
    if args.command=="project":
        s.require(qc.read(root/"observation.json")==seal and
                  all(qc.read(root/k)==v for k,v in packs.items()) and
                  qc.read(root/"screened-projection.json")==proj,"Exact revised replay mismatch")
        qc.write_new(args.output,proj)
        return 0
    qc.write_new(root/"observation.json",seal)
    for k,v in packs.items():
        qc.write_new(root/k,v)
    qc.write_new(root/"screened-projection.json",proj)
    print(json.dumps({"alias":args.alias,"status":result["status"],
                      "calls":len(call.receipts),"tracks":sorted(result["tracks"])}))
    return 0 if result["status"]=="COMPLETE_TRACKS" else 3


if __name__=="__main__":
    raise SystemExit(main())

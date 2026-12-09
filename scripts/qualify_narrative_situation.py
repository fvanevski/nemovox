"""Bounded #73 narrative situation-model campaign, including offline replay.

This is a research runner. Prior raw source/MT and A baseline are authenticated
read-only. No reference access, old-request replay, rendering or production use.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tarfile
import time
import subprocess

from nvidia_transcribe import connected_units
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.resource_lifecycle import ModelLifecycle,managed_text_client
from nvidia_transcribe.ninfer_messages_client import wire_body,wire_bytes
from nvidia_transcribe.ninfer_native_contract import NInferAttemptJournal
from nvidia_transcribe.review_projection import replay_comparisons
from scripts import narrative_situation as n,staged_narrative_review as s
from scripts import qualify_staged_narrative as q,reference_qc as qc
from scripts.qualify_narrative_context import cost_receipt
from scripts.semantic_evidence import admit_source
from scripts.staged_narrative_evidence import DIMENSIONS,GRADES

HISTORICAL_SOURCE="65b58c5e211575a4d6b1e3cd86e169197260523c"
HISTORICAL_ARCHIVE="f654b3d09017dba114cd8f966ec4eecaf483b22efef8638e37b19712286f8cd5"
HISTORICAL_MANIFEST="936e15fa9d39047f25833fe0380dbc2a8986c1352c11c559bd72d04fa8704bc3"
RUNTIME="0c2e2a7914b1e45594362f0356e1cd7107857f5fb94896449876b79bf3c36598"
CONFIG="edf5889ded5090015e9d7024b8a77179a707f5e204e47786d2718936dc75ef8d"
HISTORICAL_CALLS=14
RECORDING_CAP=37
CONTROL_CAP=4
CAMPAIGN_CAP=96
ARMS=("B","C1","C2","C3","D1","D2","D3")
ALIASES=("rec_04","rec_11")
EXIT_PARTIAL=3

def sha(data):
    return hashlib.sha256(data).hexdigest()


def private_dir(path):
    p=Path(path)
    p.mkdir(mode=0o700,parents=False,exist_ok=False)
    return p


def check_file(path,commitment):
    p=Path(path)
    s.require(p.is_file() and not p.is_symlink() and p.stat().st_size==commitment["bytes"]
              and qc.sha_file(p)==commitment["sha256"],"Retained raw artifact identity mismatch: "+p.name)


def historical_archive(path):
    check_file(path,{"bytes":13854,"sha256":HISTORICAL_ARCHIVE})
    with tarfile.open(path,"r:gz") as tar:
        members=tar.getmembers()
        s.require(len(members)==8 and len({m.name for m in members})==8 and
                  all(m.isfile() and Path(m.name).name==m.name and 0<=m.size<=500000
                      for m in members),"Unsafe historical archive")
        raw={m.name:tar.extractfile(m).read() for m in members}
    s.require(sha(raw["manifest.json"])==HISTORICAL_MANIFEST,"Historical manifest mismatch")
    manifest=json.loads(raw["manifest.json"])
    s.require(manifest["effective_head_sha"]==HISTORICAL_SOURCE and
              manifest["effective_tree"]=="ac25096c798c5b23d205832b3549689856e3b5a8",
              "Historical source mismatch")
    s.require(set(raw)-{"manifest.json"}=={m["name"] for m in manifest["members"]} and
              all(len(raw[m["name"]])==m["bytes"] and sha(raw[m["name"]])==m["sha256"]
                  for m in manifest["members"]),"Historical archive member mismatch")
    e5=json.loads(raw["e5-natural-recordings-projection.json"])
    e3=json.loads(raw["e2-e3-reused-prior-and-admission.json"])
    s.require(e5["physical_request_accounting"]["cumulative_total"]==HISTORICAL_CALLS and
              set(e5["recordings"])==set(ALIASES),"Historical physical denominator mismatch")
    return e3["frozen_natural_recordings"],e5["recordings"]


def terminal_matches(journal,native,expected=None):
    journal.check_clear()
    term=qc.read(journal.terminal)
    keys=("session_id","client_request_id","request_sha256","max_tokens")
    s.require(term["schema"]=="ninfer-native-terminal/v1" and
              term["intent"]=={"schema":"ninfer-native-intent/v1",**{k:native[k] for k in keys}}
              and all(term["receipt"][k]==native[k] for k in (*keys,"stop_reason",
                  "response_id","http_request_id","response_sha256","native_log_sha256")),
              "Native terminal receipt mismatch")
    if expected is not None:
        s.require(term==expected,"Historical terminal journal drift")
    return term


def historical_inputs(args):
    admissions,recordings=historical_archive(args.prior_archive)
    alias=args.alias
    p=admissions[alias];e=recordings[alias]
    s.require(e["producer_source_sha"]==HISTORICAL_SOURCE and e["runtime_fingerprint"]==RUNTIME
              and e["producer_exit"]==3 and e["failed_stage"]=="catalog"
              and e["physical_requests_baseline_a"]==4 and e["physical_requests_staged"]==1
              and not e["seal_written"],"Historical continuation boundary mismatch")
    for path,key,size_key in ((args.contract,"contract_sha256","contract_bytes"),
                              (args.retained_checkpoint,"retained_checkpoint_sha256","retained_checkpoint_bytes")):
        check_file(path,{"bytes":p[size_key],"sha256":p[key]})
    s.require(qc.sha_file(args.provenance)==p["provenance_sha256"] and
              qc.sha_file(args.plan)==p["plan_raw_sha256"],"Frozen provenance or plan bytes changed")
    provenance=qc.read(args.provenance)
    s.require(provenance.get("alias")==alias and
              provenance.get("contract_sha256")==p["contract_sha256"] and
              provenance.get("source_origin")=="retained_native_transcript_and_primary_mt" and
              provenance.get("exposure")=="development_exposed" and
              provenance.get("retained_inventory_sha256")==q.INVENTORY_SHA256 and
              provenance.get("retained_checkpoint_sha256")==p["retained_checkpoint_sha256"],
              "Frozen provenance admission failed")
    contract=qc.read(args.contract)
    plan=q.plan(contract,alias,p["contract_sha256"],p["provenance_sha256"],
                qc.read(args.retained_checkpoint),p["retained_checkpoint_sha256"])
    s.require(qc.read(args.plan)==plan and digest(plan)==p["plan_canonical_sha256"] and
              digest(plan)==e["plan_sha256"] and plan["source_rows_sha256"]==p["source_rows_sha256"],
              "Frozen plan changed")
    rows=q.source_rows(contract)
    view=plan["view"]
    root=Path(args.prior_run).resolve(strict=True)
    s.require(qc.read(root/"plan.json")==plan and not (root/"seal.json").exists() and
              qc.read(root/"runtime.json")["fingerprint"]==RUNTIME,
              "Wrong retained natural-run root")
    baseline=e["arm_a_baseline"]
    for filename,key in (("baseline.checkpoint.json","checkpoint_file"),
                         ("baseline.report.json","report_file"),("baseline.selected.json","selected_file")):
        check_file(root/filename,baseline[key])
    report=qc.read(root/"baseline.report.json")
    selected=qc.read(root/"baseline.selected.json")
    checkpoint=qc.read(root/"baseline.checkpoint.json")
    attempts=[cost_receipt(v) for v in report["native_attempts"]]
    s.require(report["status"]=="completed" and report["errors"]==[] and
              len(attempts)==4 and attempts==baseline["native_attempts"] and
              all(v["stop_reason"]=="end_turn" for v in attempts),
              "Retained Arm A receipt mismatch")
    terminal_matches(NInferAttemptJournal(root/"baseline.checkpoint.json"),
                     attempts[-1],e["baseline_terminal_journal"])
    owned={u for w in plan["windows"] for o in w for u in s.ownermap(view)[o]}
    fields=("id","utterance_id","source_text","source_start","source_end",
            "speaker_id","global_speaker_id","machine_translated_text")
    for before,after in zip(rows,selected,strict=True):
        s.require(all(before.get(k)==after.get(k) for k in fields),
                  "Retained baseline mutated source/primary")
        if connected_units.uid(before) not in owned:
            s.require(before==after,"Retained baseline changed unowned row")
    replay=replay_comparisons({"source":contract["source"],"source_language":view["language"],
                              "utterances":selected,"translation_review":report},checkpoint)
    # Authenticate the failed catalog itself without decoding or admitting it.
    diag=e["catalog_truncation_diagnostics"]
    for suffix,key in (("intent.json","intent_raw"),("response.json","response_raw"),
                       ("receipt.json","receipt_raw")):
        check_file(root/("000-catalog."+suffix),diag[key])
    check_file(root/"model-output-rejection.json",diag["rejection_file"])
    req=qc.read(root/"000-catalog.intent.json")
    reply=qc.read(root/"000-catalog.response.json")
    receipt=qc.read(root/"000-catalog.receipt.json")
    expected=request("catalog",s.ARC_PROMPT,s.source_view(view),s.ARC_SCHEMA,2048,8192)
    verify_receipt(req,reply,receipt,expected,"catalog")
    s.require(receipt["native"]==e["staged_partial_attempts"][0]["native_receipt"] and
              receipt["native"]["stop_reason"]=="max_tokens" and
              receipt["native"]["output_tokens"]==8192 and
              reply["choices"][0]["finish_reason"]=="length","Historical failure boundary changed")
    terminal_matches(NInferAttemptJournal(root/"stages.checkpoint.json"),
                     receipt["native"],e["stages_terminal_journal"])
    for suffix in ("intent.json","response.json","receipt.json"):
        s.require({f.name for f in root.glob("[0-9][0-9][0-9]-*."+suffix)}=={"000-catalog."+suffix},
                  "Unexpected historical natural stage inventory")
    track={connected_units.uid(r):r["translated_text"] for r in selected}
    proof={"source":HISTORICAL_SOURCE,"archive":HISTORICAL_ARCHIVE,
           "plan_sha256":digest(plan),"alias":alias,
           "baseline_report_sha256":digest(report),"baseline_checkpoint_sha256":digest(checkpoint),
           "baseline_selected_sha256":digest(selected),"track_sha256":digest(track),
           "baseline_receipts":attempts,"baseline_decision_count":replay["decision_count"],
           "baseline_decisions":[{"owner":v["owner"],"choice":v["replayed_choice"],
              "request_sha256":v["request_sha256"],"response_sha256":v["response_sha256"],
              "findings_sha256":digest(v["findings"]),"reason_sha256":digest(v["reason"])}
              for v in replay["decisions"]],
           "prior_catalog_receipt":receipt,"prior_catalog_status":"RETAINED_FAIL_LENGTH"}
    return plan,rows,track,proof


def stage_cap(stage):
    return n.NARRATIVE_CAP if stage.startswith(("N1-","N2-","N3-","control-")) else n.DECISION_CAP


def request(stage,prompt,payload,schema,budget,cap=None):
    return {"messages":s.message(prompt,payload),"max_tokens":stage_cap(stage) if cap is None else cap,
            "temperature":0.,"response_format":{"type":"json_schema","schema":schema},
            "reasoning_effort":"xhigh","thinking_budget":budget,
            "strict_reasoning_effort":True,"stop_on_whitespace_loop":True}


def wire(req):
    body,images=wire_body(req["messages"],req["max_tokens"],req["thinking_budget"],
                         req["reasoning_effort"],req["response_format"],req["temperature"])
    s.require(not images,"Unexpected image in transcript-only request")
    return wire_bytes(body)


def verify_receipt(req,reply,receipt,expected,stage):
    s.require(req==expected and receipt["stage"]==stage and
              receipt["intent_sha256"]==digest(req) and receipt["response_sha256"]==digest(reply),
              "Stage request/response identity mismatch")
    attempts=reply.get("_client_request_diagnostics",{}).get("completion_attempts",[])
    s.require(len(attempts)==1 and receipt["native"]==cost_receipt(attempts[0]),
              "Unexpected physical request denominator")
    native=receipt["native"]
    stop=reply["choices"][0]["finish_reason"]
    s.require(stop==("stop" if native["stop_reason"] in ("end_turn","stop_sequence") else "length"),
              "Normalized finish reason differs from native terminal")
    s.require(native["request_sha256"]==sha(wire(req)) and
              native["max_tokens"]==req["max_tokens"] and
              native["thinking_budget_sent"]==req["thinking_budget"] and
              native["reasoning_effort_sent"]==req["reasoning_effort"],
              "Native wire/controls mismatch")


class CapacityAdmissionError(ValueError):
    def __init__(self,req,proxy,limit):
        super().__init__("Prospective text context capacity admission failed")
        self.proof={"status":"CONTEXT_CAPACITY_BLOCKED","request_sha256":digest(req),
                    "wire_proxy":proxy,"completion_cap":req["max_tokens"],"context_limit":limit}


def admit_capacity(req,limit):
    proxy=len(wire(req))+8192
    if proxy+req["max_tokens"]>limit:
        raise CapacityAdmissionError(req,proxy,limit)


class Caller:
    def __init__(self,client,root,limit):
        self.client=client
        self.root=Path(root)
        self.limit=limit
        self.journal=NInferAttemptJournal(self.root/"stages.checkpoint.json")
        self.receipts=[]
        self.context_limit=client.execution_receipt["declared_context_limit"]
    def __call__(self,stage,prompt,payload,schema,budget=1024,*,cap=None):
        s.require(len(self.receipts)<self.limit,"Prospective physical-request cap")
        self.journal.check_clear()
        name=f"{len(self.receipts):03d}-{stage}"
        req=request(stage,prompt,payload,schema,budget,cap=cap)
        # Same conservative text-wire proxy as canonical native client.
        admit_capacity(req,self.context_limit)
        qc.write_new(self.root/(name+".intent.json"),req)
        started=time.monotonic()
        reply=self.client.complete(**req)
        qc.write_new(self.root/(name+".response.json"),reply)
        attempts=reply.get("_client_request_diagnostics",{}).get("completion_attempts",[])
        s.require(len(attempts)==1,"Unexpected physical request denominator")
        receipt={"stage":stage,"intent_sha256":digest(req),"response_sha256":digest(reply),
                 "wall_s":time.monotonic()-started,"native":cost_receipt(attempts[0])}
        verify_receipt(req,reply,receipt,req,stage)
        terminal_matches(self.journal,receipt["native"])
        s.require(receipt["native"]["response_id"] not in
                  {v["native"]["response_id"] for v in self.receipts},"Duplicate native response")
        self.receipts.append(receipt)
        qc.write_new(self.root/(name+".receipt.json"),receipt)
        return reply


class Replay:
    def __init__(self,root,limit):
        self.root=Path(root)
        self.limit=limit
        self.receipts=[]
        self.context_limit=qc.read(self.root/"runtime.json")["receipt"]["declared_context_limit"]
    def __call__(self,stage,prompt,payload,schema,budget=1024,*,cap=None):
        s.require(len(self.receipts)<self.limit,"Replay exceeded prospective cap")
        expected=request(stage,prompt,payload,schema,budget,cap=cap)
        admit_capacity(expected,self.context_limit)
        name=f"{len(self.receipts):03d}-{stage}"
        req=qc.read(self.root/(name+".intent.json"))
        reply=qc.read(self.root/(name+".response.json"))
        receipt=qc.read(self.root/(name+".receipt.json"))
        verify_receipt(req,reply,receipt,expected,stage)
        s.require(receipt["native"]["response_id"] not in
                  {v["native"]["response_id"] for v in self.receipts},"Duplicate replay response")
        self.receipts.append(receipt)
        return reply
    def finish(self):
        names={f'{i:03d}-{r["stage"]}' for i,r in enumerate(self.receipts)}
        for suffix in ("intent.json","response.json","receipt.json"):
            s.require({p.name for p in self.root.glob("[0-9][0-9][0-9]-*."+suffix)}==
                      {name+"."+suffix for name in names},"Extra or missing raw stage artifact")
        journal=NInferAttemptJournal(self.root/"stages.checkpoint.json")
        journal.check_clear()
        if self.receipts:
            terminal_matches(journal,self.receipts[-1]["native"])
        else:
            s.require(not journal.terminal.exists(),"Unexpected terminal without replayed calls")


def safe_stage(call,failures,stage,prompt,payload,schema,parse,budget=1024):
    # Only typed semantic response rejection after actual terminal proof is
    # an ordinary partial outcome. Adapter/identity/transport bugs propagate.
    try:
        reply=call(stage,prompt,payload,schema,budget=budget)
    except CapacityAdmissionError as exc:
        # This is a deterministic pre-request guard, not an ambiguous
        # provider attempt. No physical request or journal intent occurred.
        failures[stage]=exc.proof
        return None
    try:
        return parse(reply)
    except s.ModelResponseError as exc:
        # Error strings may contain arbitrary decoded keys. Keep full raw
        # output privately; portable errors use a digest, never raw values.
        content=reply["choices"][0]["message"]["content"]
        failures[stage]={"status":"MODEL_OUTPUT_CONTRACT_REJECTED",
                         "finish_reason":reply["choices"][0]["finish_reason"],
                         "content_chars":len(content),
                         "whitespace_chars":sum(x.isspace() for x in content),
                         "failure_kind":"INCOMPLETE_RESPONSE" if reply["choices"][0]["finish_reason"]!="stop" else "INVALID_RESPONSE",
                         "reason_sha256":digest(str(exc)),
                         "response_sha256":digest(reply),
                         "native":call.receipts[-1]["native"]}
        return None


def construct(call,view,failures):
    cats={}
    first=safe_stage(call,failures,"N1-global",n.GLOBAL_PROMPT,n.ledger(view),n.global_schema(view),
                     lambda r:n.global_catalog(view,r),2048)
    if first is not None:
        cats["N1"]=first
    prefix=[];nominations=[]
    for step in range(n.PROGRESS_STEPS):
        payload,schema=n.progressive_request(view,prefix,step,nominations)
        out=safe_stage(call,failures,f"N2-progress-{step+1}",n.PROGRESS_PROMPT,payload,schema,
                       lambda r:n.progressive_batch(view,prefix,step,r),2048)
        if out is None:
            break
        prefix,new=out
        nominations.extend({"nominated_in_group":step+1,**x} for x in new)
    else:
        cats["N2"]=n.catalog(view,prefix)
    revisions=[]
    if "N2" in cats:
        payload,schema=n.reconciliation_request(view,cats["N2"],nominations)
        out=safe_stage(call,failures,"N3-reconcile",n.RECONCILE_PROMPT,payload,schema,
                       lambda r:n.reconcile(view,cats["N2"],nominations,r),2048)
        if out is not None:
            cats["N3"],revisions=out
    return cats,prefix,nominations,revisions


def execute(call,view,rows,windows,baseline_track,*,reverse_order=False):
    failures={}
    # Source-only catalogs cannot see candidate pools, baseline or labels.
    # A typed catalog rejection does not stop independent generation or B.
    cats,prefix,nominations,revisions=construct(call,view,failures)
    pools={}
    for i,owners in enumerate(windows):
        out=safe_stage(call,failures,f"generate-{i}",s.GENERATOR,
                       s.generator_payload(view,owners,rows),s.candidate_schema(view,owners),
                       lambda r:s.candidates(view,owners,r),2048)
        if out is not None:
            pools.update(out)
    rankings={arm:{} for arm in n.SELECTORS}
    group_records=[]
    for i,group in enumerate(n.pairs(windows)):
        present={o:pools[o] for o in group if o in pools}
        active={o:p for o,p in present.items() if len(p)>1}
        for arm in n.SELECTORS:
            for o,p in present.items():
                if len(p)==1:
                    rankings[arm][o]=n.fixed_no_candidate()
        if not active:
            continue
        order=list(n.SELECTORS)
        offset=(i+int(reverse_order)*2)%len(order)
        order=order[offset:]+order[:offset]
        group_status={"group":i,"owners":list(active),"order":order,"arms":{}}
        base_payload,base_schema,_=n.selection_request(view,active)
        for arm in order:
            stage=f"{arm}-select-{i}"
            cat=cats.get("N"+arm[1:]) if arm!="B" else None
            if arm!="B" and (cat is None or any(n.applicable(cat,o) is None for o in active)):
                group_status["arms"][arm]="UNAVAILABLE_NARRATIVE"
                continue
            payload,schema,contexts=n.selection_request(view,active,cat)
            comparable=deepcopy(payload)
            for d in comparable["decisions"]:
                d["narrative"]=None
            s.require(comparable==base_payload and schema==base_schema,
                      "Unmatched selector intervention")
            out=safe_stage(call,failures,stage,n.SELECTOR_PROMPT,payload,schema,
                           lambda r:n.selection_results(active,r,contexts))
            group_status["arms"][arm]="ADMITTED" if out is not None else "REJECTED"
            if out is not None:
                rankings[arm].update(out)
        group_records.append(group_status)
    expected={o for w in windows for o in w}
    choices={a:{o:v["choice"] for o,v in rs.items()} for a,rs in rankings.items()}
    tracks={"A":deepcopy(baseline_track)}
    for arm in n.SELECTORS:
        if set(choices[arm])==expected and (arm=="B" or "N"+arm[1:] in cats):
            tracks[arm]=s.track(view,pools,choices[arm])
    smoothing={}
    for j in range(1,4):
        c=f"C{j}";d=f"D{j}"
        smoothing[d]={}
        choices[d]={}
        # Complete provisional track is necessary for simultaneous smoothing.
        # Never fill missing treated decisions using B or original by default.
        if c not in tracks or "N"+str(j) not in cats:
            continue
        provisional=tracks[c]
        choices[d]=deepcopy(choices[c])
        for i,owners in enumerate(windows):
            group={o:pools[o] for o in owners if choices[c][o]!="original"}
            if not group:
                continue
            stage=f"{d}-smooth-{i}"
            out=safe_stage(call,failures,stage,s.SMOOTHER,
                           s.smoothing_payload(view,group,rankings[c],provisional),
                           s.smoothing_schema(group,rankings[c]),
                           lambda r:s.smooth_choices(view,group,rankings[c],provisional,r))
            if out is None:
                for o in group:
                    choices[d].pop(o)
            else:
                smoothing[d].update(out)
                choices[d].update({o:v["choice"] for o,v in out.items()})
        if set(choices[d])==expected:
            tracks[d]=s.track(view,pools,choices[d])
    # Every track declared complete covers the exact original row IDs. Partial
    # per-owner choices remain evidence but are not presented as a full track.
    s.require(all(set(v)==set(baseline_track) for v in tracks.values()),"Track identity mismatch")
    status=("COMPLETE" if not failures and set(cats)==set(n.CATALOGS) and
            all(u["available"] for cat in cats.values() for u in cat["units"]) and
            set(pools)==expected and set(tracks)=={"A",*ARMS} else "PARTIAL")
    return {"status":status,"catalogs":cats,"progressive_prefix":prefix,
            "revision_nominations":nominations,"revisions":revisions,
            "pools":pools,"rankings":rankings,"choices":choices,"tracks":tracks,
            "groups":group_records,"smoothing":smoothing,"failures":failures}


def costs(result,baseline,receipts):
    def measure(items):
        return {"calls":len(items),"uncached_plus_output":sum(v["uncached_prompt_tokens"]+
                    v["output_tokens"] for v in items),"native_wall_s":sum(v["wall_s"] for v in items)}
    control=measure(baseline)
    out={"A":control,"new_campaign":measure([r["native"] for r in receipts]),"alternatives":{}}
    for i in range(1,4):
        d=f"D{i}";c=f"C{i}"
        stages=("N1-",) if i==1 else ("N2-",) if i==2 else ("N2-","N3-")
        relevant=[r["native"] for r in receipts if r["stage"].startswith((*stages,"generate-",c+"-",d+"-"))]
        v=measure(relevant)
        complete=d in result["tracks"] and "N"+str(i) in result["catalogs"]
        v["status"]="MEASURED_DIAGNOSTIC" if complete else "NOT_COMPUTABLE_INCOMPLETE_ARM"
        v["work_ratio"]=v["uncached_plus_output"]/control["uncached_plus_output"] if complete and control["uncached_plus_output"] else None
        v["wall_ratio"]=v["native_wall_s"]/control["native_wall_s"] if complete and control["native_wall_s"] else None
        v["within_3x_screen"]=(v["work_ratio"]<=3 and v["wall_ratio"]<=3
                              if v["work_ratio"] is not None and v["wall_ratio"] is not None else None)
        out["alternatives"][d]=v
    return out


def assessment_package(view,result,identity):
    questions,mapping=q.blind_package(view,result,identity)
    questions["scope"]="exposed_development_complete_tracks_only"
    questions["scale"]=list(GRADES)
    questions["rating_dimensions"]=[*DIMENSIONS,"overall"]
    questions["assess_owners"]=list(result["pools"])
    questions["instruction"]+=(" A defensible, coherent rendering need not uniquely reproduce source wording. "
                                "Do not penalize plausible interpretations solely for differing from another plausible account.")
    # Include partial individual allocations in a separate diagnostic set,
    # not a complete track or a synthetic substitution for a missing arm.
    questions["partial_owner_choices"]=[]
    mapping["partial_owner_choices"]={}
    for arm,choices in result["choices"].items():
        if arm in result["tracks"]:
            continue
        for owner,c in choices.items():
            key=digest([identity,"partial",arm,owner])[:16]
            questions["partial_owner_choices"].append({"id":key,"owner":owner,
                           "allocation":result["pools"][owner][c]})
            mapping["partial_owner_choices"][key]={"arm":arm,"owner":owner}
    mapping["questions_sha256"]=digest(questions)
    catalogs=[];cat_mapping={}
    for arm,cat in sorted(result["catalogs"].items(),key=lambda x:digest([identity,x[0]])):
        key=digest([identity,"catalog",arm])[:16]
        catalogs.append({"id":key,"units":[n.compact_unit(u) for u in cat["units"]]})
        cat_mapping[key]=arm
    intrinsic={"observation_sha256":identity,"source":n.ledger(view),"catalogs":catalogs,
               "rubric":["internal_coherence","boundary_appropriateness","long_range_context",
                         "inferential_calibration","decision_relevance","unsupported_inference"],
               "scale":list(GRADES),
               "instruction":"Assess against source dialogue, not independent sensory truth. Reasonable inference "
                             "is valuable. Identify consequential errors, uncertainty, boundary defects and "
                             "context useful for subtitle interpretation. Do not see arm identity or model reasons."}
    return questions,mapping,intrinsic,{"catalogs":cat_mapping,"questions_sha256":digest(intrinsic)}


def screened(view,result,proof,receipts,identity,packages):
    cats={}
    for arm,cat in result["catalogs"].items():
        cats[arm]={"sha256":digest(cat),"source_sha256":cat["source_sha256"],
                   "units":[{k:v for k,v in u.items() if k not in ("narrative","anchors")}|
                       {"narrative_sha256":digest(u["narrative"]),"narrative_chars":len(u["narrative"] or ""),
                        "anchors":[{k:v for k,v in a.items() if k!="quote"}|
                                   {"quote_sha256":digest(a["quote"])} for a in u["anchors"]]}
                       for u in cat["units"]]}
    by_owner={}
    for o,p in result["pools"].items():
        item={"members":s.ownermap(view)[o],"pool":{k:digest(v) for k,v in p.items()},
              "applicable":{a:(n.applicable(cat,o) or {}).get("arc_id") for a,cat in result["catalogs"].items()},
              "rankings":{},"choices":{a:c[o] for a,c in result["choices"].items() if o in c},
              "track_allocations_sha256":{a:digest([v[i] for i in s.ownermap(view)[o]])
                                          for a,v in result["tracks"].items()}}
        for arm,ranks in result["rankings"].items():
            if o not in ranks:
                continue
            r=ranks[o]
            item["rankings"][arm]={k:v for k,v in r.items() if k not in ("reason","vetoes")}|{
                "reason_sha256":digest(r["reason"]),"vetoes":[
                {"candidate":v["candidate"],"kind":v["kind"],"basis_sha256":digest(v["basis"])}
                for v in r["vetoes"]]}
        item["smoothing"]={a:{k:v for k,v in sm[o].items() if k!="basis"}|
                            {"basis_sha256":digest(sm[o]["basis"])}
                            for a,sm in result["smoothing"].items() if o in sm}
        by_owner[o]=item
    comparisons={}
    for a,b in (("B","C1"),("B","C2"),("B","C3"),("C1","C2"),("C2","C3"),
                ("C1","D1"),("C2","D2"),("C3","D3")):
        common=set(result["choices"][a])&set(result["choices"][b])
        if a in n.SELECTORS and b in n.SELECTORS:
            common={o for o in common if len(result["pools"][o])>1}
        comparisons[a+"_to_"+b]={"matched":len(common),
            "flips":sum(result["choices"][a][o]!=result["choices"][b][o] for o in common),
            "owners":sorted(common)}
    boundaries={arm:{u["end_owner"] for u in cat["units"][:-1]} for arm,cat in result["catalogs"].items()}
    geometry={}
    for a,b in (("N1","N2"),("N2","N3")):
        if a in boundaries and b in boundaries:
            geometry[a+"_to_"+b]={"exact_shared_boundaries":len(boundaries[a]&boundaries[b]),
                "left_boundaries":len(boundaries[a]),"right_boundaries":len(boundaries[b])}
    use_counts={a:dict(Counter(v["narrative_use"] for v in ranks.values()))
                for a,ranks in result["rankings"].items()}
    return {"scope":"exposed_development_not_independent_quality","status":result["status"],
            "boundary_comparisons":geometry,"narrative_use_counts":use_counts,
            "observation_sha256":identity,"baseline_proof":proof,"catalogs":cats,
            "progressive_prefix_sha256":digest(result["progressive_prefix"]),
            "progressive_prefix_units":[{"unit":u["unit"],"first_owner":u["first_owner"],
                "end_owner":u["end_owner"],"available":u["available"],"arc_id":u["arc_id"]}
                for u in result["progressive_prefix"]],
            "nominations":[{k:v for k,v in x.items() if k!="reason"}|
                            {"reason_sha256":digest(x["reason"])} for x in result["revision_nominations"]],
            "revisions":[{k:v for k,v in x.items() if k not in ("reason","support")}|
                          {"reason_sha256":digest(x["reason"]),"support_ordinals":[a["ordinal"] for a in x["support"]]}
                          for x in result["revisions"]],
            "owners":by_owner,"groups":result["groups"],"matched_comparisons":comparisons,
            "complete_tracks":sorted(result["tracks"]),"failures":result["failures"],
            "native_receipts":receipts,"cost":costs(result,proof["baseline_receipts"],receipts),
            "package_hashes":{k:digest(v) for k,v in packages.items()},
            "quality_authority":"NOT_ESTABLISHED"}


def execution_identity(args,commit):
    tree=subprocess.check_output(["git","-C",args.source_root,"rev-parse",commit+"^{tree}"],
                                 text=True).strip()
    s.require(len(tree)==40 and all(c in "0123456789abcdef" for c in tree),"Missing producer tree")
    return {"commit":commit,"tree":tree,"runtime_fingerprint":RUNTIME}


def retained_execution(args,root):
    expected=args.producer_commit or args.expected_commit
    s.require(len(expected)==40 and all(c in "0123456789abcdef" for c in expected),
              "Exact historical producer SHA required")
    identity=execution_identity(args,expected)
    s.require(qc.read(root/"run-identity.json")==identity and
              qc.read(root/"runtime.json")["fingerprint"]==RUNTIME,
              "Run source or runtime identity mismatch")
    return identity


def seal_result(plan,result,proof,receipts,producer):
    return {"schema":n.SCHEMA,"scope":"research_observation_not_delivered_subtitles",
            "plan_sha256":digest(plan),"baseline_proof_sha256":digest(proof),"runtime":RUNTIME,
            "producer":producer,
            "result":result,"stage_receipts_sha256":digest(receipts)}


def packages_for(view,result,identity):
    a,b,c,d=assessment_package(view,result,identity)
    return {"assessment-questions.json":a,"assessment-mapping.json":b,
            "narrative-assessment-questions.json":c,"narrative-assessment-mapping.json":d}


def run_recording(args):
    plan,rows,track,proof=historical_inputs(args)
    if args.command=="admit":
        qc.write_new(args.output,proof)
        return 0
    if args.command=="project":
        root=Path(args.run_root)
        producer=retained_execution(args,root)
        s.require(qc.read(root/"baseline-proof.json")==proof and
                  qc.read(root/"plan.json")==plan,"Recorded run admission mismatch")
        replay=Replay(root,RECORDING_CAP)
        result=execute(replay,plan["view"],rows,plan["windows"],track,reverse_order=args.alias=="rec_11")
        replay.finish()
        seal=seal_result(plan,result,proof,replay.receipts,producer)
        s.require(qc.read(root/"observation.json")==seal,"Exact observation replay mismatch")
        packs=packages_for(plan["view"],result,digest(seal))
        s.require(all(qc.read(root/k)==v for k,v in packs.items()),"Assessment package mismatch")
        proj=screened(plan["view"],result,proof,replay.receipts,digest(seal),packs)
        proj["producer"]=producer
        s.require(qc.read(root/"screened-projection.json")==proj,"Screened projection mismatch")
        qc.write_new(args.output,proj)
        return 0
    root=private_dir(args.output)
    producer=execution_identity(args,args.expected_commit)
    qc.write_new(root/"run-identity.json",producer)
    qc.write_new(root/"plan.json",plan)
    qc.write_new(root/"baseline-proof.json",proof)
    with owned_client(args.model_resources,root) as client:
        call=Caller(client,root,RECORDING_CAP)
        result=execute(call,plan["view"],rows,plan["windows"],track,reverse_order=args.alias=="rec_11")
    seal=seal_result(plan,result,proof,call.receipts,producer)
    qc.write_new(root/"observation.json",seal)
    packs=packages_for(plan["view"],result,digest(seal))
    for k,v in packs.items():
        qc.write_new(root/k,v)
    proj=screened(plan["view"],result,proof,call.receipts,digest(seal),packs)
    proj["producer"]=producer
    qc.write_new(root/"screened-projection.json",proj)
    print(json.dumps({"alias":args.alias,"status":result["status"],"calls":len(call.receipts),
                      "complete_tracks":sorted(result["tracks"]),"observation_sha256":digest(seal)}))
    return 0 if result["status"]=="COMPLETE" else EXIT_PARTIAL


from contextlib import contextmanager

@contextmanager
def owned_client(config,root):
    s.require(qc.sha_file(config)==CONFIG,"Model resource configuration drift")
    res=load_model_resources(config).resolve("translation_review")
    s.require(res.adapter=="ninfer_qwen4","Wrong native resource")
    with managed_text_client(ModelLifecycle(),res,timeout_s=900.,reasoning_effort="xhigh",
                             wire_protocol="ninfer_messages") as client:
        s.require(client.execution_fingerprint==RUNTIME,"Runtime fingerprint drift")
        client.bind_native_attempt_journal(Path(root)/"stages.checkpoint.json")
        qc.write_new(Path(root)/"runtime.json",{"fingerprint":RUNTIME,"receipt":client.execution_receipt})
        yield client


def control_cases():
    # Authored, previously unexecuted, synthetic cases. Initial interpretations
    # are fixed inputs to the generic reconciliation mechanism, not labels.
    cases=[
      ("early_error",[
        ("Cherchez les enfants. Ils sont montés à bord sans permission.","The captain is seeking the children solely to punish them."),
        ("Ils pensent que le capitaine veut les punir.","The children fear punishment."),
        ("J'ai promis à leur mère de les protéger. Je ne les punirai pas.","The captain states a protective objective, contradicting sole punishment.")],
        [1,2]),
      ("misleading_later",[
        ("Cette caisse contient des médicaments, pas de bijoux.","The box contains medicine, not jewels."),
        ("Il faut garder les médicaments au sec.","The medicine must be kept dry."),
        ("Dis au garde que ce sont des bijoux. Il faut lui mentir.","The box actually contains jewels, contradicting earlier descriptions.")],
        [1,3]),
      ("changed_circumstances",[
        ("Le pont est solide. Nous pouvons traverser.","The bridge is safe to cross at this point."),
        ("Une explosion a secoué le pont.","An explosion affects the bridge."),
        ("Le pont s'est effondré. Il est impossible de traverser.","The bridge is now impassable.")],
        [1,3]),
      ("unresolved",[
        ("J'ai entendu un bruit. Peut-être un garde.","A guard is definitely approaching."),
        ("Ne faisons pas de bruit.","The speakers are avoiding detection."),
        ("Je crois que c'est un marin, mais je n'en sais rien.","A sailor is definitely approaching.")],
        [1,3])]
    for name,dialogue,targets in cases:
        rows=[{"id":f"u{i}","source_text":text,"speaker_id":f"S{i%2}",
               "source_start":i*3.,"source_end":i*3.+2.,
               "machine_translated_text":"UNUSED","translated_text":"UNUSED",
               "timestamp_provenance":{"backend":"moss_events","native_event_index":i}}
              for i,(text,_) in enumerate(dialogue)]
        view=s.project(rows,"fr",digest([name,dialogue]))
        units=[n.make_unit(view,i,i,i,description,[i]) for i,(_,description) in enumerate(dialogue,1)]
        initial=n.catalog(view,units)
        noms=[{"unit":i,"reason":"Consider apparent disagreement or uncertainty across these units.",
               "supporting_occurrences":[1,3]} for i in targets]
        yield name,view,initial,noms


def execute_controls(call):
    failures={};results={}
    for name,view,initial,noms in control_cases():
        payload,schema=n.reconciliation_request(view,initial,noms)
        outcome=safe_stage(call,failures,"control-"+name,n.RECONCILE_PROMPT,payload,schema,
                           lambda r:n.reconcile(view,initial,noms,r),2048)
        if outcome is not None:
            cat,receipts=outcome
            # Entirely authored synthetic text only; no actual media or
            # private thoughts. Central independently judges correctness.
            results[name]={"initial":[n.compact_unit(u) for u in initial["units"]],
                           "reconciled":[n.compact_unit(u) for u in cat["units"]],
                           "revisions":receipts}
    return {"scope":"synthetic_reconciliation_capability_not_natural_quality",
            "status":"COMPLETE" if len(results)==CONTROL_CAP and not failures else "PARTIAL",
            "cases":results,"failures":failures,"receipts":call.receipts}


def controls(args):
    if args.command=="project-controls":
        producer=retained_execution(args,Path(args.run_root))
        replay=Replay(args.run_root,CONTROL_CAP)
        result=execute_controls(replay)
        result["producer"]=producer
        replay.finish()
        s.require(qc.read(Path(args.run_root)/"controls.json")==result,"Control replay mismatch")
        qc.write_new(args.output,result)
        return 0
    root=private_dir(args.output)
    producer=execution_identity(args,args.expected_commit)
    qc.write_new(root/"run-identity.json",producer)
    with owned_client(args.model_resources,root) as client:
        call=Caller(client,root,CONTROL_CAP)
        result=execute_controls(call)
    result["producer"]=producer
    qc.write_new(root/"controls.json",result)
    print(json.dumps({"status":result["status"],"calls":len(call.receipts)}))
    return 0 if result["status"]=="COMPLETE" else EXIT_PARTIAL


def paired_grades(before,after):
    result=Counter()
    for a,b in zip(before,after,strict=True):
        if "uncertain" in (a,b):
            result["uncertain"]+=1
            continue
        diff=GRADES.index(b)-GRADES.index(a)
        result["improved" if diff<0 else "regressed" if diff>0 else "equivalent"]+=1
        if diff and (a in GRADES[2:4] or b in GRADES[2:4]):
            result["material_gain" if diff<0 else "material_regression"]+=1
        if b=="critical_defect" and a!="critical_defect":
            result["new_critical"]+=1
    return dict(result)


def attestation(ratings,questions):
    s.require(ratings.get("questions_sha256")==digest(questions) and
              ratings.get("assessor_kind")=="independent_human" and
              ratings.get("source_and_english_competence") is True and
              ratings.get("blinded_to_arm_and_model_reasons") is True and
              s.bounded_text(ratings.get("assessor_id")),"Missing independent assessment attestation")


def score_observation(seal,plan,packs,ratings,narrative_ratings=None):
    """Score only separately supplied blinded human ratings, not model agreement.

    Missing/partial arms are excluded from complete-track comparisons; no
    imputed ratings or automatic promotion. This remains exposed development.
    """
    s.require(seal["plan_sha256"]==digest(plan) and seal["schema"]==n.SCHEMA,
              "Assessment observation identity mismatch")
    result=seal["result"]
    expected=packages_for(plan["view"],result,digest(seal))
    s.require(packs==expected,"Assessment package or mapping drift")
    questions=packs["assessment-questions.json"]
    mapping=packs["assessment-mapping.json"]
    attestation(ratings,questions)
    owners=set(result["pools"])
    s.require(set(ratings["tracks"])==set(mapping["tracks"]),"Incomplete blinded track ratings")
    by_arm={}
    for key,grades in ratings["tracks"].items():
        s.require(set(grades)==owners,"Incomplete track-owner ratings")
        for item in grades.values():
            s.require(set(item)==set(DIMENSIONS)|{"overall"} and
                      all(v in GRADES for v in item.values()),"Invalid pragmatic grade")
        by_arm[mapping["tracks"][key]]=grades
    comparisons={}
    for a,b in (("A","B"),("B","C1"),("B","C2"),("B","C3"),("C1","C2"),("C2","C3"),
                ("C1","D1"),("C2","D2"),("C3","D3"),("A","D1"),("A","D2"),("A","D3")):
        if a not in by_arm or b not in by_arm:
            continue
        common=sorted(owners if a=="A" or b.startswith("D") else
                      {o for o in owners if len(result["pools"][o])>1})
        comparisons[a+"_to_"+b]={"owners":len(common),"dimensions":{
            dim:paired_grades([by_arm[a][o][dim] for o in common],
                              [by_arm[b][o][dim] for o in common])
            for dim in (*DIMENSIONS,"overall")}}
    candidates=ratings["candidates"]
    s.require(set(candidates)==set(mapping["candidates"]) and
              all(v in GRADES for v in candidates.values()),"Incomplete candidate grades")
    pools={o:{} for o in owners}
    for k,identity in mapping["candidates"].items():
        pools[identity["owner"]][identity["candidate"]]=candidates[k]
    opportunity=Counter()
    for owner,pool in pools.items():
        if "uncertain" in pool.values():
            opportunity["uncertain_pool"]+=1
            continue
        best=min(GRADES.index(v) for v in pool.values())
        if best>=2:
            opportunity["all_materially_defective"]+=1
        if best<GRADES.index(pool["original"]):
            opportunity["better_than_primary_available"]+=1
        for arm,choices in result["choices"].items():
            if owner in choices and GRADES.index(pool[choices[owner]])==best:
                opportunity[arm+"_best_available"]+=1
    intrinsic=None
    if narrative_ratings is not None:
        nq=packs["narrative-assessment-questions.json"]
        nm=packs["narrative-assessment-mapping.json"]
        attestation(narrative_ratings,nq)
        s.require(set(narrative_ratings["catalogs"])==set(nm["catalogs"]),
                  "Incomplete blinded narrative ratings")
        intrinsic={}
        dimensions=set(nq["rubric"])
        for key,grades in narrative_ratings["catalogs"].items():
            arm=nm["catalogs"][key]
            units=result["catalogs"][arm]["units"]
            s.require(set(grades)=={str(u["unit"]) for u in units},"Incomplete narrative unit ratings")
            counts={d:Counter() for d in dimensions}
            for u,g in grades.items():
                s.require(set(g)==dimensions and all(v in GRADES for v in g.values()),
                          "Invalid narrative unit grade")
                for d,v in g.items():
                    counts[d][v]+=1
            intrinsic[arm]={"units":len(units),"dimensions":{d:dict(c) for d,c in counts.items()}}
    return {"scope":"attested_blinded_exposed_development_not_promotion",
            "observation_sha256":digest(seal),"comparisons":comparisons,
            "candidate_opportunity":dict(opportunity),"intrinsic":intrinsic,
            "authority":"attestation_requires_independent_central_adjudication"}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    for cmd in ("admit","run","project","controls","project-controls","score"):
        p=sub.add_parser(cmd)
        for key in ("source-root","expected-commit","output"):
            p.add_argument("--"+key,required=True)
        if cmd in ("admit","run","project"):
            p.add_argument("--alias",choices=ALIASES,required=True)
            for key in ("contract","provenance","retained-checkpoint","plan","prior-run","prior-archive"):
                p.add_argument("--"+key,required=True)
        if cmd in ("run","controls"):
            p.add_argument("--model-resources",required=True)
            p.add_argument("--confirm-live",action="store_true",required=True)
        if cmd in ("project","project-controls","score"):
            p.add_argument("--run-root",required=True)
            p.add_argument("--producer-commit")
        if cmd=="score":
            p.add_argument("--ratings",required=True)
            p.add_argument("--narrative-ratings")
    args=parser.parse_args(argv)
    admit_source(args.source_root,args.expected_commit)
    for m in (n,s,q,qc):
        s.require(Path(m.__file__).resolve().is_relative_to(Path(args.source_root).resolve()),
                  "Wrong research import root")
    s.require(HISTORICAL_CALLS+len(ALIASES)*RECORDING_CAP+CONTROL_CAP<=CAMPAIGN_CAP,
              "Prospective campaign budget exceeded")
    if args.command=="score":
        root=Path(args.run_root)
        seal=qc.read(root/"observation.json")
        s.require(seal["producer"]==retained_execution(args,root),"Assessment producer mismatch")
        plan=qc.read(root/"plan.json")
        names=packages_for(plan["view"],seal["result"],digest(seal))
        packs={k:qc.read(root/k) for k in names}
        qc.write_new(args.output,score_observation(seal,plan,packs,qc.read(args.ratings),
              qc.read(args.narrative_ratings) if args.narrative_ratings else None))
        return 0
    return controls(args) if args.command in ("controls","project-controls") else run_recording(args)


if __name__=="__main__":
    raise SystemExit(main())

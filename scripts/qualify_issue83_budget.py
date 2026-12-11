"""Final #83 source-first budget-conditioned realization experiment.

Uses the existing owned native Messages translation_review resource, shared
source-first policy, proposal wire schema and decoder. This is an isolated
proposal-stage diagnostic, not ordinary complete review/selection or an
admitted production realization. No new upstream inference or acquisition.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

from nvidia_transcribe import translation_review as tr
from nvidia_transcribe.review_authority import SOURCE_FIRST
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.qwen4_runtime import Qwen4Snapshot
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from scripts.qualify_practical_review import runtime_projection, require_campaign_runtime, lifecycle_projection
from scripts.native_cost_receipt import cost_receipt
from scripts import evaluate_display_schedule as evaluator
from scripts.qualify_issue83_slice2 import identity, require, read, write, file_sha, FIXTURES

RUBRIC_SHA256="b11f4cec96ec550944062144e44a5383618b3958efb76e709abd95718f61daec"
LIMITS={"requests":24,"max_tokens":4096,"thinking_budget":2048,
        "timeout_s":180,"work_tokens":240000,"native_wall_s":1200,"elapsed_s":1500}
PRIOR_RUNTIME="0c2e2a7914b1e45594362f0356e1cd7107857f5fb94896449876b79bf3c36598"
BUDGET_RATE=22
LANG={"fr":"French","zh":"Mandarin Chinese","ja":"Japanese"}


def corpus(root):
    doc=read(root/FIXTURES/"semantic.json")
    require(doc["schema"]=="nemovox-83-budget-stimuli/v1","Wrong semantic fixture schema")
    cases=doc["cases"]
    require([c["id"] for c in cases]==["m%02d"%i for i in range(1,13)],"Frozen inventory drift")
    for c in cases:
        require(set(c)=={"id","language","source","english","span_s"} and c["language"] in LANG
                and c["source"].strip() and c["english"].strip() and 0<c["span_s"]<=6.5,
                "Malformed authored input")
    require(sum(len(c["english"])>budget(c) for c in cases)==9,"Wrong protected/pressured case inventory")
    return cases


def budget(case):
    # Authored no-stack horizon: target at 1s, next protected onset exactly
    # span_s later, no cut or media cap before it. Uses serialized precision.
    span_ticks=round(case["span_s"]*100)
    return span_ticks*BUDGET_RATE//100


def request(case, conditioned):
    # The ordinary arm uses the canonical source-first policy and shared
    # native semantic guidance, but is not a full operational review replay.
    # Only source and immutable target/timing/owner context reach the model.
    target={"utterance_id":case["id"],"speaker":"A","start":1.0,
            "end":round(1+case["span_s"],2),"source_text":case["source"]}
    system=("Interpret and translate "+LANG[case["language"]]+" dialogue into en. "
        +tr._STYLE["natural"]+SOURCE_FIRST+tr._NATIVE_SEMANTIC_POLICY
        +" Return one nonempty corrected_text and concise source-grounded reason for the exact target ID. "
        "This is a single owned synthetic occurrence. No external evidence acquisition, dialogue invention, "
        "discourse advisory or other target. Preserve natural ambiguity and material relations. "
        "Return corrected_text and reason, not a changed flag.")
    payload={"context_before":[],"target_utterances":[target],"context_after":[]}
    if conditioned:
        payload["display_budget"]={"utterance_id":case["id"],"available_display_seconds":case["span_s"],
            "warning_cps":BUDGET_RATE,"max_characters":budget(case),
            "character_count_basis":"Unicode code points including spaces and punctuation"}
        system+=(" Use the supplied display budget as a constrained realization objective. "
                 "Choose a natural concise English rendering within max_characters when achievable without "
                 "material semantic or register loss. If no defensible shorter rendering fits, preserve "
                 "material meaning even if over budget. Do not change source timing or ownership, "
                 "invent facts, omit consequential restrictions or erase uncertainty to meet length.")
    schema=deepcopy(tr._SCHEMA["json_schema"]["schema"])
    arr=schema["properties"]["reviews"]
    arr["minItems"]=arr["maxItems"]=1
    item=arr["items"]
    del item["properties"]["changed"]
    item["required"].remove("changed")
    item["properties"]["utterance_id"]["enum"]=[case["id"]]
    return {"messages":[{"role":"system","content":system},{"role":"user","content":json.dumps(payload,ensure_ascii=False,separators=(",",":"))}],
            "response_format":{"type":"json_schema","schema":schema},
            "max_tokens":LIMITS["max_tokens"],"temperature":0.0,
            "reasoning_effort":"xhigh","thinking_budget":LIMITS["thinking_budget"],
            "strict_reasoning_effort":True}


def decode(case, response):
    try:
        if response["choices"][0]["finish_reason"]!="stop":
            return {"state":"INVALID","reason":"nonterminal_or_exhausted"}
        doc=json.loads(response["choices"][0]["message"]["content"],object_pairs_hook=tr._unique_json_object)
        require(set(doc)=={"reviews"} and isinstance(doc["reviews"],list) and len(doc["reviews"])==1
                and set(doc["reviews"][0])=={"utterance_id","corrected_text","reason"},
                "Not exact one-owner proposal")
        item=tr._native_proposals(response,[{"utterance_id":case["id"],"machine_translation":case["english"]}])[case["id"]]
        text=item["corrected_text"].strip()
        # Protect the character-count basis. No silent newline normalization
        # or rewriting to make a candidate fit.
        require(text==" ".join(text.split()),"Noncanonical whitespace in proposal")
        return {"state":"VALID_PROPOSAL","text":text,"characters":len(text),
                "within_budget":len(text)<=budget(case),"reason":item["reason"],
                "production_admission":False}
    except (KeyError,IndexError,TypeError,ValueError) as exc:
        return {"state":"INVALID","reason":type(exc).__name__}


def plan(root, ident):
    cases=corpus(root)
    return {"schema":"nemovox-83-budget-plan/v1","source":ident,
            "stimuli_sha256":file_sha(root/FIXTURES/"semantic.json"),
            "reference_file_sha256":file_sha(root/FIXTURES/"concise-references.json"),
            "central_rubric_sha256":RUBRIC_SHA256,"producer_sha256":file_sha(__file__),
            "limits":LIMITS,
            "requests":[{"case":c["id"],"arm":arm,"request":request(c,arm=="budget")}
                        for i,c in enumerate(cases)
                        for arm in (("ordinary","budget") if i%2==0 else ("budget","ordinary"))],
            "independent_natural_cases":0,"production_admission":False}


def native_cost(response):
    attempts=response["_client_request_diagnostics"]["completion_attempts"]
    require(len(attempts)==1,"Unexpected native retry")
    r=cost_receipt(attempts[0])
    for k in ("uncached_prompt_tokens","output_tokens","wall_s"):
        require(type(r[k]) in (int,float) and math.isfinite(r[k]) and r[k]>=0,"Invalid native cost")
    return r


def run(args, frozen):
    require(args.confirm_live and args.registry,"Explicit live admission required")
    root=args.output
    root.mkdir(mode=0o700)
    write(root/"freeze.json",frozen)
    receipts=root/"receipts"; receipts.mkdir()
    manager=ModelLifecycle()
    started=time.monotonic()
    reserved=0
    work=0
    wall=0.
    costs=[]
    state="BLOCKED_OR_INTERRUPTED"
    cases={c["id"]:c for c in corpus(args.root)}
    try:
        registry=args.registry.resolve(strict=True)
        registry_sha=file_sha(registry)
        resource=load_model_resources(registry).resolve("translation_review",require_local_paths=True)
        first=Qwen4Snapshot.observe(resource); first.check(source=True)
        runtime=runtime_projection(first)
        second=Qwen4Snapshot.observe(resource); second.check(source=True)
        require(runtime==runtime_projection(second) and runtime["binding"]==resource.fingerprint()
                and file_sha(registry)==registry_sha,"Unstable current native resource")
        write(root/"runtime-admission.json",{"runtime":runtime,"registry_sha256":registry_sha,
              "binary_to_source_lineage":"UNVERIFIED","source":frozen["source"]})
        require(runtime["identity"]==PRIOR_RUNTIME,"Previously admitted native runtime changed; no dispatch")
        with managed_text_client(manager,resource,timeout_s=LIMITS["timeout_s"],reasoning_effort="xhigh") as client:
            require_campaign_runtime(client,runtime)
            client.bind_native_attempt_journal(root/"native-campaign.json")
            for item in frozen["requests"]:
                require(file_sha(registry)==registry_sha and
                        file_sha(args.root/FIXTURES/"semantic.json")==frozen["stimuli_sha256"],
                        "Frozen source/registry drift")
                require_campaign_runtime(client,runtime)
                client.check_execution_identity()
                kw=item["request"]
                proxy=len(json.dumps(kw,ensure_ascii=False).encode())+8192+LIMITS["max_tokens"]
                if (reserved>=LIMITS["requests"] or work+proxy>LIMITS["work_tokens"]
                        or wall+LIMITS["timeout_s"]>LIMITS["native_wall_s"]
                        or time.monotonic()-started+LIMITS["timeout_s"]>LIMITS["elapsed_s"]):
                    state="BOUNDED_STOP"
                    break
                label=item["case"]+"-"+item["arm"]
                require(not (receipts/(label+".intent.json")).exists(),"Duplicate attempt intent")
                write(receipts/(label+".intent.json"),item)
                reserved+=1
                t=time.monotonic()
                # No retry_max_tokens. An exception may be an unknown
                # physical attempt. Native journal and intent survive;
                # no other request is made after such an exception.
                response=client.complete(**kw)
                elapsed=time.monotonic()-t
                write(receipts/(label+".terminal.json"),{"response":response,"dispatch_wall_s":elapsed})
                r=native_cost(response)
                key=(r["session_id"],r["native_request_id"])
                require(all((x["native"]["session_id"],x["native"]["native_request_id"])!=key
                            for x in costs),"Duplicate physical native identity")
                work+=r["uncached_prompt_tokens"]+r["output_tokens"]; wall+=r["wall_s"]
                costs.append({"label":label,"native":r,"dispatch_wall_s":elapsed})
                write(receipts/(label+".result.json"),decode(cases[item["case"]],response))
                require(work<=LIMITS["work_tokens"] and wall<=LIMITS["native_wall_s"]
                        and time.monotonic()-started<=LIMITS["elapsed_s"],"Settled ceiling violation")
                require_campaign_runtime(client,runtime)
                client.check_execution_identity()
            else:
                state="DIAGNOSTIC_COMPLETE"
        require(len(manager.selected_stages)==1 and manager.selected_stages[0].get("gpu_restored") is True
                and manager.selected_stages[0].get("stage_completed") is True,"Owned resource release not established")
        require(time.monotonic()-started<=LIMITS["elapsed_s"],"Elapsed ceiling including release exceeded")
    except BaseException:
        state="BLOCKED_OR_INTERRUPTED"
        raise
    finally:
        write(root/"lifecycle.json",lifecycle_projection(manager.selected_stages))
        write(root/"cost.json",{"reserved":reserved,"settled":len(costs),"attempts":costs,
             "uncached_work_tokens":work,"native_wall_s":wall,"elapsed_s":time.monotonic()-started})
        write(root/"summary.json",{"state":state,"reserved":reserved,"settled":len(costs),
             "freeze_sha256":file_sha(root/"freeze.json"),
             "central_assessment":"PENDING","production_admission":False,
             "independent_natural_cases":0})


def contract(case,text):
    end=round(1+case["span_s"],2)
    # The next occurrence is an authored fixed display-boundary sentinel,
    # not extra source context supplied to the generator or scored dialogue.
    return {"source":{"duration_s":end+2},"source_language":case["language"],
            "utterances":[{"id":case["id"],"speaker_id":"A","source_start":1.0,"source_end":end,
                           "source_text":case["source"],"translated_text":text},
                          {"id":"next","speaker_id":"B","source_start":end,"source_end":end+1.2,
                           "source_text":"[synthetic boundary sentinel]","translated_text":"Next turn."}]}


def render_case(args, folder, case, text):
    folder.mkdir(parents=True)
    contract_path=folder/"contract.json"
    config_path=folder/"config.json"
    write(contract_path,contract(case,text))
    write(config_path,{"ass_layout":"auto"})
    argv=["evaluate_display_schedule","--repo",str(args.root),"--contract",str(contract_path),
          "--config",str(config_path),"--output",str(folder/"delivery"),"--episode-stem","trial"]
    with patch.object(sys,"argv",argv):
        evaluator.main()
    metrics=read(folder/"delivery/metrics.json")
    require(all(x=="physical_events_reconciled" for x in metrics["physical_reconciliation"].values()),
            "Changed-English physical reconciliation failed")
    owners=read(folder/"delivery/private-composition.json")
    return {"state":"COMPLETE","characters":len(text),"within_character_budget":len(text)<=budget(case),
            "physical":{fmt:owners[fmt].get(case["id"]) for fmt in ("ass","srt")}}


def replay_render(args, frozen):
    """Offline request/terminal replay and actual physical delivery. No client acquisition."""
    runroot=args.run
    receipts=runroot/"receipts" if runroot else None
    replay={}
    costs=[]
    unknown=[]
    errors=[]
    if runroot and (runroot/"freeze.json").is_file():
        require(read(runroot/"freeze.json")==frozen,"Frozen native plan mismatch")
        for item in frozen["requests"]:
            label=item["case"]+"-"+item["arm"]
            intent=receipts/(label+".intent.json")
            terminal=receipts/(label+".terminal.json")
            result=receipts/(label+".result.json")
            if not intent.exists():
                require(not terminal.exists() and not result.exists(),"Unbound terminal")
                continue
            require(read(intent)==item,"Request replay mismatch")
            if not terminal.exists():
                unknown.append(label)
                continue
            response=read(terminal)
            case=next(c for c in corpus(args.root) if c["id"]==item["case"])
            try:
                r=native_cost(response["response"])
                val=decode(case,response["response"])
                require(result.is_file() and read(result)==val,"Result replay mismatch")
                costs.append({"label":label,"native":r,"dispatch_wall_s":response["dispatch_wall_s"]})
                replay[label]=val
            except (KeyError,TypeError,ValueError,OSError) as exc:
                errors.append({"label":label,"reason":str(exc)})
        if (runroot/"cost.json").is_file():
            recorded=read(runroot/"cost.json")
            if recorded["attempts"]!=costs or recorded["settled"]!=len(costs):
                errors.append({"reason":"native_cost_ledger_mismatch"})
        expected_labels={x["case"]+"-"+x["arm"] for x in frozen["requests"]}
        allowed={k+s for k in expected_labels for s in (".intent.json",".terminal.json",".result.json")}
        require(all(p.is_file() and p.name in allowed for p in receipts.iterdir()),"Unexpected native receipts")
        keys=[(x["native"]["session_id"],x["native"]["native_request_id"]) for x in costs]
        require(len(keys)==len(set(keys)),"Duplicate replay native request")
    # References are opened only AFTER live execution has ended (or was
    # blocked) and exact requests have been authenticated. Never passed
    # through request() or read by the inference process.
    refpath=args.root/FIXTURES/"concise-references.json"
    require(file_sha(refpath)==frozen["reference_file_sha256"],"Reference identity mismatch")
    refs=read(refpath)["references"]
    out=args.output
    out.mkdir(mode=0o700)
    results=[]
    for c in corpus(args.root):
        alternatives={"baseline":c["english"]}
        for label in ("ordinary","budget"):
            v=replay.get(c["id"]+"-"+label,{})
            if v.get("state")=="VALID_PROPOSAL":
                alternatives[label]=v["text"]
        if c["id"] in refs:
            alternatives["authored_reference"]=refs[c["id"]]
        result={"case":c["id"],"budget":budget(c),"arms":{}}
        for label,text in alternatives.items():
            try:
                result["arms"][label]=render_case(args,out/c["id"]/label,c,text)
            except (ValueError,KeyError,TypeError,RuntimeError,OSError,SystemExit) as exc:
                result["arms"][label]={"state":"FAILED","error":str(exc)}
        results.append(result)
    by={x["label"]:x for x in costs}
    matched=[]
    for c in corpus(args.root):
        a,b=(by.get(c["id"]+"-"+x) for x in ("ordinary","budget"))
        if not a or not b:
            continue
        work=lambda v:v["native"]["uncached_prompt_tokens"]+v["native"]["output_tokens"]
        matched.append({"case":c["id"],"ordinary_work":work(a),"budget_work":work(b),
            "ordinary_native_s":a["native"]["wall_s"],"budget_native_s":b["native"]["wall_s"],
            "ordinary_dispatch_s":a["dispatch_wall_s"],"budget_dispatch_s":b["dispatch_wall_s"],
            "within_cost":work(b)<=1.5*work(a) and b["native"]["wall_s"]<=2*a["native"]["wall_s"]
                          and b["dispatch_wall_s"]<=2*a["dispatch_wall_s"]})
    write(out/"replay-render.json",{"zero_new_calls":True,"source":frozen["source"],
         "native_replayed":len(costs),"unknown":unknown,"errors":errors,
         "results":results,"matched_costs":matched,"central_semantic_assessment":"PENDING",
         "production_admission":False})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("check","run","replay-render"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--commit",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--registry",type=Path)
    p.add_argument("--run",type=Path)
    p.add_argument("--confirm-live",action="store_true")
    args=p.parse_args()
    os.umask(0o077)
    args.root=args.root.resolve()
    ident=identity(args.root,args.commit)
    require(Path(tr.__file__).resolve().is_relative_to(args.root/"src") and
            Path(__file__).resolve().is_relative_to(args.root/"scripts"),"Wrong proposal source")
    frozen=plan(args.root,ident)
    if args.action=="check":
        write(args.output,frozen)
    elif args.action=="run":
        run(args,frozen)
    else:
        replay_render(args,frozen)


if __name__=="__main__":
    main()

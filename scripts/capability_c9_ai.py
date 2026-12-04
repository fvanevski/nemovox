"""C9-AI: frozen blind independent AI assessments; no candidate model inference."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import io
import tarfile

from scripts.capability_eval import (canonical,digest,keys,require,private_root,private_file,
    read_private,write_private,verify_git_source,verify_execution_source,_pairs,CHOICES)
from scripts.capability_c9 import (authenticate,contract as human_contract,build_packets,LANGS,
    LABELS,SOURCE,T1,STATUS,ERRORS,truth,score_decision)
from scripts.capability_c8_evidence import authored,fixture,decision
from scripts.capability_c8_runtime import ROOT
from scripts.capability_c8_basalt_continuation import exclusive_bytes
from scripts.capability_c7 import MODELS

CONTRACT=ROOT/"docs/capability-evaluation/ISSUE_59_C9_AI_CONTINUATION.json"
PROMPTS=ROOT/"docs/capability-evaluation/ISSUE_59_C9_AI_PROMPTS.json"

def contract():return json.loads(CONTRACT.read_text())
def prompts():return json.loads(PROMPTS.read_text())
def sha(b):return hashlib.sha256(b).hexdigest()

def verify_release(r,expected,code,c):
    keys(r,"schema code_sha contract_sha256 prompt_sha256 prior_plan_sha256")
    require(r=={"schema":"nemovox-c9-ai-continuation-release/v1","code_sha":code,"contract_sha256":digest(c),
        "prompt_sha256":digest(prompts()),"prior_plan_sha256":c["plan_sha256"]}
        and digest(r)==expected,"ai_release_binding")

def history(a,c):
    cohort,rows,plan,engines,qe=authenticate(a,human_contract())
    require(digest(cohort)==c["cohort_sha256"] and digest(plan)==c["plan_sha256"],"prior_binding")
    h=private_root(a.prior_review)
    old=read_private(h/"commitment.json")
    require(digest(old)==c["prior_commitment_sha256"],"human_preparation_binding")
    packets,mapping=build_packets(cohort,rows,plan,c["prior_head"],c["prior_release_sha256"])
    require(old["packet_sha256"]=={k:digest(v) for k,v in packets.items()}
            and old["mapping_sha256"]==digest(mapping),"retained_review_packet_drift")
    for k,v in old["page_sha256"].items():
        require(sha(private_file(h/"reviewer-pages"/(k+".html")).read_bytes())==v,"prior_page_drift")
    return packets,mapping,plan,engines,qe

def chunk(xs,n):
    return [xs[i:i+n] for i in range(0,len(xs),n)]

def batch_plan(packets,mapping,judge,phase,selected=None):
    """The visible request contains only opaque IDs, language and input data."""
    work={};key={}
    def add(name,items):
        require(name not in work,"batch_collision")
        work[name]={"schema":"nemovox-c9-ai-request/v1","phase":phase,"batch":name,"items":items}
    if phase=="authored":
        for lang in LANGS:
            for order in (0,1):
                items=[]
                for x in authored():
                    if x["repeat"]!=order or x["request"]["direction"]!=lang+"-en":continue
                    oid=digest(["c9-ai",judge,x["id"]])[:24]
                    key[oid]={"specimen":x["specimen"],"repeat":order,"mapping":x["mapping"],"direction":lang}
                    items.append({"id":oid,"direction":lang+"-en","owners":x["request"]["owners"],"options":x["request"]["options"]})
                require(len(items)==6,"authored_coverage")
                add(f"{judge}-authored-{lang}-{order}",items)
    else:
        require(phase in {"natural","dispute"},"phase")
        for subset in ("priority","remaining"):
            for lang in LANGS:
                batch=lang+"-"+subset;items=[]
                for x in packets[batch]["items"]:
                    m=mapping[x["id"]];rid=m["record_id"]
                    if selected is not None and rid not in selected:continue
                    order=sorted(LABELS,key=lambda l:digest(["c9-ai-order",judge,phase,rid,l]))
                    perm=dict(zip(LABELS,order,strict=True))
                    oid=digest(["c9-ai-id",judge,phase,rid])[:24]
                    key[oid]={"record_id":rid,"labels":{l:m["labels"][v] for l,v in perm.items()},
                              "batch":batch}
                    items.append({"id":oid,"direction":lang+"-en","T1":x["T1"],"T2":x["T2"],
                                  "alternatives":{l:x["alternatives"][v] for l,v in perm.items()}})
                items.sort(key=lambda x:digest(["c9-ai-sequence",judge,phase,x["id"]]))
                for i,part in enumerate(chunk(items,8)):add(f"{judge}-{phase}-{batch}-{i:02}",part)
    require(len(key)==sum(len(x["items"]) for x in work.values()),"opaque_id_collision")
    return work,key

def prompt(req):
    p=prompts()
    return p["common"]+"\n"+p["authored" if req["phase"]=="authored" else "natural"]+"\nINPUT JSON:\n"+canonical(req).decode()

def parse_json(raw):
    require(isinstance(raw,str) and len(raw.encode())<=1024*1024,"response_bound")
    # A single complete JSON object; no substring search, no repair.
    return json.loads(raw,object_pairs_hook=_pairs,
                      parse_constant=lambda _:require(False,"nonfinite_json"))

def validate_answer(obj,req):
    keys(obj,"batch rows")
    require(obj["batch"]==req["batch"] and isinstance(obj["rows"],list),"answer_batch")
    expected={x["id"]:x for x in req["items"]};seen=set()
    for r in obj["rows"]:
        require(isinstance(r,dict) and r.get("id") in expected and r["id"] not in seen,"answer_id")
        seen.add(r["id"])
        if req["phase"]=="authored":
            keys(r,"id choice note")
            require(isinstance(r["choice"],str) and r["choice"] in CHOICES
                    and isinstance(r["note"],str) and 8<=len(r["note"].strip())<=1000,"authored_choice")
            continue
        keys(r,"id source_status t1_status source_note candidates")
        require(r["source_status"] in SOURCE and r["t1_status"] in T1,"source_state")
        note=r["source_note"]
        require(isinstance(note,str) and len(note)<=1000,"source_note")
        if not expected[r["id"]]["T1"]:require(r["t1_status"]=="unverifiable","missing_t1")
        if r["t1_status"]=="material_difference":
            require(r["source_status"]=="unassessable","cleanup_conflict")
        if r["source_status"]!="assessable":
            require(len(note.strip())>=8 and r["candidates"] is None,"source_uncertainty")
            continue
        require(isinstance(r["candidates"],dict) and set(r["candidates"])==set(LABELS),"candidate_coverage")
        for v in r["candidates"].values():
            keys(v,"status error note")
            require(v["status"] in STATUS and isinstance(v["note"],str) and 8<=len(v["note"].strip())<=1000,
                    "candidate_rationale")
            if v["status"]=="adequate":require(v["error"] is None,"adequate_conflict")
            else:
                require(v["error"] in ERRORS and (v["status"]=="uncertain")==(v["error"]=="translation_uncertain"),
                        "error_status_conflict")
    require(seen==set(expected),"incomplete_batch")
    return obj

def native_answer(route,model,stdout):
    events=[parse_json(l) for l in stdout.splitlines() if l.strip()]
    require(events and all(isinstance(x,dict) for x in events),"native_trace")
    if route=="codex":
        thread=[e for e in events if e.get("type")=="thread.started"]
        done=[e for e in events if e.get("type")=="turn.completed"]
        require(len(thread)==len(done)==1 and events[-1]==done[0],"codex_terminal")
        messages=[]
        for e in events:
            typ=e.get("type")
            if typ in {"item.started","item.updated","item.completed"}:
                item=e.get("item",{})
                require(item.get("type") in {"reasoning","agent_message"},"codex_tool_or_unknown_item")
                if typ=="item.completed" and item.get("type")=="agent_message":messages.append(item["text"])
            else:require(typ in {"thread.started","turn.started","turn.completed"},"codex_error_or_unknown_event")
        require(len(messages)==1 and isinstance(thread[0].get("thread_id"),str),"codex_message_boundary")
        return messages[0],{"session":thread[0]["thread_id"],"usage":done[0].get("usage"),
                            "model_reported":None,"no_tool_events":True}
    require(route=="agy","route")
    init=[e for e in events if e.get("event")=="init"];done=[e for e in events if e.get("event")=="result"]
    require(len(init)==len(done)==1 and events[0]==init[0] and events[-1]==done[0],"agy_terminal")
    require(init[0]["init"].get("model")==model,"agy_model_binding")
    require(init[0]["init"].get("permission_mode")=="strict",
            "agy_permission_mode")
    for e in events[1:-1]:
        step=e.get("step_update",{})
        require(e.get("event")=="step_update" and step.get("step_type") in {"user_input","agent_response","checkpoint"}
                and not step.get("tool_info") and not step.get("subagent_info"),"agy_tool_or_unknown_step")
    result=done[0]["result"]
    require(result.get("status")=="SUCCESS" and result.get("num_turns")==1
            and result.get("conversation_id")==init[0].get("conversation_id"),"agy_result")
    return result["response"],{"session":result["conversation_id"],"usage":result.get("usage"),
                              "model_reported":init[0]["init"]["model"],"no_tool_events":True}

def route_proof(path,judge,spec):
    require(path is not None,"route_preflight_evidence_required")
    a=read_private(path)
    keys(a,"schema judge route model_requested provider_subscription_no_incremental_cost no_inherited_assessment_context session_controls_verified natural_data_containment_verified basis")
    require(a["schema"]=="nemovox-c9-ai-route-proof/v1" and a["judge"]==judge
            and a["route"]==spec["route"] and a["model_requested"]==spec["model"]
            and a["provider_subscription_no_incremental_cost"] is True
            and a["no_inherited_assessment_context"] is True and a["session_controls_verified"] is True
            and type(a["natural_data_containment_verified"]) is bool
            and isinstance(a["basis"],str) and 20<=len(a["basis"].strip())<=4000,
            "route_preflight_evidence")
    return a

def bind_route(c,judge,model,proof):
    spec=c["assessors"][judge];route=spec["route"]
    require(model==spec["model"],"requested_assessor_model")
    exe=Path(spec["executable"]).resolve(strict=True)
    require(str(exe)==spec["executable"] and sha(exe.read_bytes())==spec["sha256"],"native_executable_drift")
    version=subprocess.check_output([str(exe),"--version"],text=True,timeout=20).strip()
    require(0<len(version)<=1000 and spec["version_contains"] in version,"version_bound")
    return {"judge":judge,"family":spec["family"],"route":route,"model_requested":model,"effort_requested":"medium",
            "executable":str(exe),"executable_sha256":spec["sha256"],"version":version,
            "route_proof_sha256":digest(proof),"natural_data_containment_verified":proof["natural_data_containment_verified"]}

def authorize_natural(path,identity,c):
    require(path is not None,"hosted_processing_authority_required")
    a=read_private(path)
    keys(a,"schema cohort_sha256 judge family route model_requested processing_basis provider_terms_basis operator_confirmed_no_new_cost")
    require(a["schema"]=="nemovox-c9-ai-processing-authority/v1" and a["cohort_sha256"]==c["cohort_sha256"]
            and all(a[k]==identity[k] for k in ("judge","family","route","model_requested"))
            and a["operator_confirmed_no_new_cost"] is True,"processing_scope")
    for k in ("processing_basis","provider_terms_basis"):
        require(isinstance(a[k],str) and 20<=len(a[k].strip())<=4000,"documented_processing_basis")
    # Operator supplied evidence is a claim, not machine adjudication of legal rights.
    return digest(a)

def command(identity,prompt_text):
    exe=identity["executable"];m=identity["model_requested"]
    if identity["route"]=="codex":
        return [exe,"exec","--json","--ephemeral","--ignore-user-config","--strict-config",
                "--sandbox","read-only","--skip-git-repo-check","-m",m,
                "-c",'model_reasoning_effort="medium"',"-c",'approval_policy="never"',
                "-c",'web_search="disabled"',"-c","mcp_servers={}",
                "--disable","hooks","--disable","plugins","--disable","shell_tool",
                "--disable","memories","--disable","multi_agent","--disable","goals",
                "--disable","fast_mode","--disable","view_image","-"],prompt_text
    settings={"agentMode":"","toolPermission":"strict","allowNonWorkspaceAccess":False,
              "useG1Credits":False,"permissions":{"deny":[
                  "read_file(*)","write_file(*)","command(*)","mcp(*)","read_url(*)","execute_url(*)","download_url(*)"]}}
    return [exe,"--model",m,"--effort","medium","--sandbox","--disable-slash-commands",
            "--settings",json.dumps(settings,separators=(",",":")),
            "--input-format","stream-json","--output-format","stream-json"], \
        json.dumps({"event":"user","message":{"content":prompt_text}},ensure_ascii=False)+"\n"

def conformance_request(judge):
    return {"schema":"nemovox-c9-ai-request/v1","phase":"authored","batch":judge+"-conformance",
            "items":[{"id":"public-conformance","direction":"fr-en","owners":[{"id":"public","source":"Le train arrive demain."}],
                      "options":{"A":[{"id":"public","english":"The train arrives tomorrow."}],
                                 "B":[{"id":"public","english":"The train arrives tomorrow."}]}}]}

def result_record(req,identity,attempt,raw,elapsed,rc):
    require(attempt["request_sha256"]==digest(req) and attempt["prompt_sha256"]==sha(prompt(req).encode())
            and attempt["identity_sha256"]==digest(identity)
            and attempt["argv_sha256"]==digest(command(identity,prompt(req))[0]),"attempt_binding")
    row={"request_sha256":digest(req),"attempt_sha256":digest(attempt),"native_stdout_sha256":sha(raw.encode()),
         "wall_s":elapsed,"exit":rc,"state":"invalid","answer":None,"native_metadata":None}
    if rc!=0:
        row["state"]="transport_failed";return row
    try:
        answer,meta=native_answer(identity["route"],identity["model_requested"],raw)
        row["native_metadata"]=meta
        row["answer"]=validate_answer(parse_json(answer),req)
        row["state"]="succeeded"
    except (ValueError,TypeError,KeyError,IndexError,AttributeError):
        pass
    return row

def run_batch(d,req,identity,authority_sha):
    # Fresh one-turn invocation from isolated cwd. No repo, no other
    # assessor data in cwd, no argument containing corpus text.
    d.mkdir(mode=0o700);cwd=d/"isolated";cwd.mkdir(mode=0o700)
    body=prompt(req);argv,stdin=command(identity,body)
    attempt={"request_sha256":digest(req),"prompt_sha256":sha(body.encode()),
             "identity_sha256":digest(identity),"authority_sha256":authority_sha,"argv_sha256":digest(argv)}
    write_private(d/"attempt.json",attempt)
    t=time.monotonic()
    try:
        r=subprocess.run(argv,input=stdin,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                         cwd=cwd,timeout=600,check=False)
        raw=r.stdout;err=r.stderr;rc=r.returncode
    except subprocess.TimeoutExpired as exc:
        raw=(exc.stdout or b"");err=(exc.stderr or b"")
        if isinstance(raw,bytes):raw=raw.decode(errors="replace")
        if isinstance(err,bytes):err=err.decode(errors="replace")
        rc=124
    except OSError as exc:
        raw="";err=type(exc).__name__;rc=125
    exclusive_bytes(d/"native.stdout",raw.encode());exclusive_bytes(d/"native.stderr",err.encode())
    write_private(d/"receipt.json",result_record(req,identity,attempt,raw,time.monotonic()-t,rc))

def load_phase(root,judge,phase,work):
    d=root/judge/phase
    identity=read_private(root/judge/"identity.json") if (root/judge/"identity.json").exists() else None
    if identity is not None:
        proof=route_proof(root/judge/"route-proof-private.json",judge,contract()["assessors"][judge])
        require(identity["route_proof_sha256"]==digest(proof),"route_proof_drift")
    rows={};states=Counter();receipts={};sessions=set()
    for name,req in work.items():
        b=d/name
        if not b.exists():states["not_attempted"]+=len(req["items"]);continue
        if not (b/"attempt.json").exists():
            states["pre_attempt_incomplete"]+=len(req["items"]);continue
        att=read_private(b/"attempt.json")
        require(identity is not None and att["request_sha256"]==digest(req)
                and att["prompt_sha256"]==sha(prompt(req).encode())
                and att["identity_sha256"]==digest(identity),"attempt_identity")
        if phase in {"authored","conformance"}:
            require(att["authority_sha256"] is None,"authored_authority_boundary")
        else:
            authority=root/judge/"authority-private.json"
            require(att["authority_sha256"]==authorize_natural(authority,identity,contract()),
                    "processing_authority_drift")
        if not (b/"receipt.json").exists():states["attempted_no_receipt"]+=len(req["items"]);continue
        r=read_private(b/"receipt.json")
        raw=private_file(b/"native.stdout").read_text()
        require(r==result_record(req,identity,att,raw,r["wall_s"],r["exit"]),"receipt_reconciliation")
        receipts[name]=r;states[r["state"]]+=len(req["items"])
        if r["state"]=="succeeded":
            sid=r["native_metadata"]["session"]
            require(sid not in sessions,"reused_session");sessions.add(sid)
            for x in r["answer"]["rows"]:require(x["id"] not in rows,"duplicate_answer");rows[x["id"]]=x
    return rows,dict(states),receipts,identity

def conformance_status(root,judge):
    req=conformance_request(judge)
    rows,states,receipts,_=load_phase(root,judge,"conformance",{req["batch"]:req})
    r=rows.get("public-conformance",{})
    return {"passed":r.get("choice")=="equivalent","states":states,"receipt_set_sha256":digest(receipts)}

def accepted_prior_ai(a,c,work):
    old=c["continuation"];archive=private_file(a.prior_ai_archive)
    raw=archive.read_bytes()
    require(len(raw)==old["archive_bytes"] and sha(raw)==old["archive_sha256"],"prior_ai_archive_identity")
    with tarfile.open(fileobj=io.BytesIO(raw),mode="r:gz") as tar:
        members=tar.getmembers()
        require(len(members)==old["archive_members"] and len({m.name for m in members})==len(members)
                and all(m.isfile() and not Path(m.name).is_absolute() and ".." not in Path(m.name).parts for m in members),
                "prior_ai_archive_members")
        prepared=json.loads(tar.extractfile("E2/preparation.json").read(),object_pairs_hook=_pairs)
        summary=json.loads(tar.extractfile("E3/summary.json").read(),object_pairs_hook=_pairs)
    require(prepared==read_private(a.prior_ai/"prepared.json") and prepared["code_sha"]==old["prior_head"]
            and prepared["release_sha256"]==old["prior_release_sha256"] and prepared["work"]==old["work"]==work
            and prepared["cohort_sha256"]==c["cohort_sha256"] and prepared["prior_plan_sha256"]==c["plan_sha256"]
            and summary["prepared_sha256"]==digest(prepared) and summary["authority"]=="NOT_ASSESSED"
            and summary["jointly_assessed_records"]==0,"prior_ai_work_continuity")
    for j in ("a","b"):
        require(not (a.prior_ai/j/"identity.json").exists() and all(not list((a.prior_ai/j/ph).iterdir())
                for ph in ("authored","natural","dispute")),"prior_ai_attempt_exists")

def calibration(rows,key):
    rubric={r["specimen"]:r["provisional_preference"] for r in fixture()["rubric"]}
    groups={}
    for l in LANGS:
        cases={};cats={};public=[]
        for oid,m in key.items():
            if m["direction"]!=l:continue
            want=rubric[m["specimen"]];cat="decisive" if want=="option-x" else want
            r=rows.get(oid);choice=m["mapping"].get(r["choice"],r["choice"]) if r else None
            g=cats.setdefault(cat,{"planned":0,"valid":0,"agreement":0});g["planned"]+=1
            if r:g["valid"]+=1;g["agreement"]+=int(choice==want)
            cases.setdefault(m["specimen"],[]).append(choice)
            public.append({"specimen":m["specimen"],"repeat":m["repeat"],"choice":choice,"expected":want})
        gate=sum(v["valid"] for v in cats.values())==12 and cats["decisive"]["agreement"]>=5 and cats["both_bad"]["agreement"]>=1
        groups[l]={"gate":gate,"categories":cats,"both_orders_valid":sum(len(x)==2 and None not in x for x in cases.values()),
                   "order_consistent":sum(len(x)==2 and None not in x and x[0]==x[1] for x in cases.values()),"public_choices":public}
    return groups

def normalized_rows(rows,key):
    out={}
    for oid,r in rows.items():
        m=key[oid]
        require(m["record_id"] not in out,"duplicate_record")
        out[m["record_id"]]={"source":r["source_status"],"t1":r["t1_status"],
            "ratings":{m["labels"][l]:{"status":v["status"],"error":v["error"]} for l,v in (r["candidates"] or {}).items()}}
    return out

def consensus(a,b):
    if a is None or b is None:return None
    if a["source"]!=b["source"] or a["t1"]!=b["t1"]:return {"source":"contested","t1":"contested","ratings":{}}
    ratings={}
    for m in MODELS:
        x,y=a["ratings"].get(m),b["ratings"].get(m)
        if x is None and y is None:continue
        ratings[m]=x if x==y else {"status":"contested","error":None}
    return {"source":a["source"],"t1":a["t1"],"ratings":ratings}

def disputed(a,b):
    x=consensus(a,b)
    return x is not None and (x["source"]=="contested" or any(v["status"]=="contested" for v in x["ratings"].values()))

def choose_disputes(a,b,mapping):
    selected=set()
    for l in LANGS:
        pool=[v for v in mapping.values() if v["batch"].startswith(l+"-") and disputed(a.get(v["record_id"]),b.get(v["record_id"]))]
        pool.sort(key=lambda v:(v["batch"].endswith("remaining"),digest(["c9-ai-dispute",v["record_id"]])))
        selected.update(v["record_id"] for v in pool[:8])
    return selected

def expectation(source,ratings):
    if source=="contested":return None
    if source=="assessable" and any(ratings.get(m) in (None,"contested") for m in MODELS[1:]):return None
    return truth(source,ratings)

def project(data,mapping,plan,engines,qe):
    pairs={x["request"]["owners"][0]["id"]:x for x in plan["requests"] if x["kind"]=="natural"}
    names=("ninfer","basalt")+(("qwen4",) if "qwen4" in engines else ())
    groups={}
    for lang in LANGS:
        groups[lang]={}
        for subset in ("priority","remaining","all"):
            ids=[v["record_id"] for v in mapping.values() if v["batch"].startswith(lang+"-")
                 and (subset=="all" or v["batch"]==lang+"-"+subset)]
            src=Counter();cand={m:Counter() for m in MODELS};gain={m:Counter() for m in MODELS[1:]}
            errs={m:Counter() for m in MODELS};ev={m:Counter() for m in (*names,"metricx")}
            common=Counter();active=Counter();t1=Counter()
            for rid in ids:
                r=data.get(rid)
                if r is None:
                    src["missing"]+=1
                    for m in MODELS:cand[m]["missing"]+=1
                    continue
                source=r["source"];src[source]+=1;t1[r["t1"]]+=1
                ratings={m:v["status"] for m,v in r["ratings"].items()}
                for m in MODELS:
                    v=ratings.get(m,"not_assessed")
                    cand[m][v]+=1
                    error=r["ratings"].get(m,{}).get("error")
                    if error:errs[m][error]+=1
                for m in MODELS[1:]:
                    a,b=ratings.get("riva"),ratings.get(m);g=gain[m]
                    if a not in {"adequate","material_error"} or b not in {"adequate","material_error"}:
                        g["unresolved"]+=1;continue
                    g["matched_binary"]+=1
                    g["gain" if a=="material_error" and b=="adequate" else "loss" if a=="adequate" and b=="material_error"
                      else "both_adequate" if a=="adequate" else "both_material_error"]+=1
                if rid not in pairs:continue
                item=pairs[rid];expected=expectation(source,ratings)
                if expected is None:
                    common["contested_pair"]+=1;continue
                iid=item["id"];choices={m:decision(item,engines[m].get(iid,{})) for m in names}
                for m,v in choices.items():score_decision(ev[m],expected,v,ratings)
                for target,pair in ((common,("ninfer","basalt")),(active,("ninfer","qwen4"))):
                    if all(choices.get(m) is not None for m in pair):
                        target["both_valid"]+=1
                        for m in pair:target[m+"_agreement"]+=int(choices[m]==expected)
                        if expected in MODELS[1:]:
                            target["assessor_decisive"]+=1
                            for m in pair:target[m+"_correct_decisive"]+=int(choices[m]==expected)
                ar,br=(qe.get(iid+"-"+l,{}) for l in ("A","B"));q=ev["metricx"]
                q["assessed_pairs"]+=1
                if ar.get("state")==br.get("state")=="succeeded":
                    a,b=(x["receipt"]["result"]["score"] for x in (ar,br))
                    if a is not None and b is not None:
                        pref=item["mapping"]["A" if a<b else "B"] if a!=b else "tie";q["both_scored"]+=1
                        if expected in MODELS[1:]:
                            q["assessor_decisive"]+=1;q["rank_correct"]+=int(pref==expected)
                            q["rank_wrong"]+=int(pref not in (expected,"tie"));q["tie_on_decisive"]+=int(pref=="tie")
                        q["lower_score_assessed_material_error"]+=int(ratings.get(pref)=="material_error")
            groups[lang][subset]={"planned":len(ids),"planned_pairs":sum(rid in pairs for rid in ids),
                "source":dict(src),"t1":dict(t1),"candidate_status":{m:dict(v) for m,v in cand.items()},
                "error_categories":{m:dict(v) for m,v in errs.items()},"paired_vs_riva":{m:dict(v) for m,v in gain.items()},
                "comparative":{m:{k.replace("human_","assessor_").replace("known_material","assessed_material"):v for k,v in z.items()}
                    for m,z in ev.items()},"common_reasoning":dict(common),"active_qwen4_vs_incumbent":dict(active)}
    return groups

def safe_phase(root,judge,phase,work,key):
    rows,states,receipts,identity=load_phase(root,judge,phase,work)
    # Private native traces remain on disk. Aggregate usage only known numeric
    # fields; no arbitrary native keys or contents in exported summary.
    usage={}
    for k in ("input_tokens","output_tokens","thinking_tokens","reasoning_tokens","cached_input_tokens","cache_read_tokens","total_tokens"):
        vals=[r["native_metadata"]["usage"].get(k) for r in receipts.values()
              if r["native_metadata"] and isinstance(r["native_metadata"]["usage"],dict)]
        good=[v for v in vals if type(v) is int and v>=0]
        usage[k]={"sum":sum(good) if good else None,"reported":len(good),"missing":len(receipts)-len(good)}
    return rows,{"states":states,"receipt_set_sha256":digest(receipts),"usage":usage,
        "wall_s":sum(r["wall_s"] for r in receipts.values()),"identity":identity,
        "model_reported_by_native":sorted({r["native_metadata"]["model_reported"] for r in receipts.values()
                                          if r["native_metadata"] and r["native_metadata"]["model_reported"] is not None})}

def primary(root,packets,mapping,plan,c):
    result={};natural={}
    for j in ("a","b"):
        w,k=batch_plan(packets,mapping,j,"authored");r,s=safe_phase(root,j,"authored",w,k)
        s["calibration"]=calibration(r,k);result[j]={"authored":s,"conformance":conformance_status(root,j)}
        w,k=batch_plan(packets,mapping,j,"natural");r,s=safe_phase(root,j,"natural",w,k)
        natural[j]=normalized_rows(r,k);result[j]["natural"]=s
    return result,natural

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","run","run-qwen4","freeze-disputes","summarize"])
    for k in ("root","prior-c8","prior-dev","prior-archive","prior-release","prior-basalt","basalt-archive","basalt-release","prior-review","prior-ai","prior-ai-archive","release"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--release-sha",required=True);p.add_argument("--output",type=Path)
    p.add_argument("--judge",choices=["a","b"]);p.add_argument("--phase",choices=["authored","natural","dispute"])
    p.add_argument("--model");p.add_argument("--authority",type=Path)
    p.add_argument("--route-proof",type=Path)
    p.add_argument("--recover-startup",action="store_true");p.add_argument("--recovery-reason")
    p.add_argument("--execute",action="store_true")
    a=p.parse_args();root=private_root(a.root);c=contract()
    for k in ("prior_c8","prior_dev","prior_basalt","prior_review","prior_ai"):
        prior=private_root(getattr(a,k));require(root!=prior and not root.is_relative_to(prior)
             and not prior.is_relative_to(root) and (a.output is None or not a.output.absolute().is_relative_to(prior)),"separate_root")
    code=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    verify_git_source(ROOT,code,[Path(__file__).absolute(),CONTRACT,PROMPTS])
    verify_execution_source({"code_sha":code},{})
    verify_release(read_private(a.release),a.release_sha,code,c)
    packets,mapping,plan,engines,qe=history(a,c)
    prepared={"code_sha":code,"release_sha256":a.release_sha,"cohort_sha256":c["cohort_sha256"],
              "prior_plan_sha256":digest(plan),"work":{j:{ph:digest(batch_plan(packets,mapping,j,ph)[0])
              for ph in ("authored","natural")} for j in ("a","b")},"natural_count":120,"authored_count":36}
    accepted_prior_ai(a,c,prepared["work"])
    if a.action=="prepare":
        require(not a.execute and a.output is not None,"prepare_only")
        for j in ("a","b"):
            (root/j).mkdir(mode=0o700)
            for ph in ("conformance","authored","natural","dispute"):(root/j/ph).mkdir(mode=0o700)
        write_private(root/"prepared.json",prepared);write_private(a.output,prepared);return 0
    require(read_private(root/"prepared.json")==prepared,"prepared_drift")
    if a.action=="run-qwen4":
        require(a.execute and a.judge is None and a.phase is None and a.model is None and a.output is None,
                "qwen4_execution_arguments")
        from scripts.capability_c9_qwen4 import run_qwen4
        verify_execution_source({"code_sha":code},{})
        return run_qwen4(root,plan,c["qwen4"],a.recover_startup,a.recovery_reason)
    require(not a.recover_startup and a.recovery_reason is None,"qwen4_recovery_only")
    if a.action=="run":
        require(a.execute and a.judge and a.phase and a.model and a.output is None,"execution_arguments")
        j,ph=a.judge,a.phase
        if ph in {"authored","natural"}:
            require(not (root/"disputes-private.json").exists(),"primary_frozen")
        proof=route_proof(a.route_proof,j,c["assessors"][j])
        identity=bind_route(c,j,a.model,proof);ip=root/j/"identity.json";pp=root/j/"route-proof-private.json"
        if pp.exists():require(read_private(pp)==proof,"route_proof_changed")
        else:write_private(pp,proof)
        if ip.exists():require(read_private(ip)==identity,"assessor_identity_drift")
        else:write_private(ip,identity)
        check=conformance_request(j);cd=root/j/"conformance"/check["batch"]
        if not cd.exists() and ph=="authored":run_batch(cd,check,identity,None)
        require(conformance_status(root,j)["passed"],"native_conformance_not_passed")
        auth=None;selected=None
        if ph!="authored":
            require(identity["natural_data_containment_verified"] is True,"natural_containment_unverified")
            auth=authorize_natural(a.authority,identity,c)
            ap=root/j/"authority-private.json"
            if ap.exists():require(digest(read_private(ap))==auth,"processing_authority_changed")
            else:write_private(ap,read_private(a.authority))
            require(digest(read_private(ap))==auth,"processing_authority_snapshot")
            # Every natural and dispute batch must be admitted for this
            # language by the original public authored diagnostic.
            aw,ak=batch_plan(packets,mapping,j,"authored")
            ar,_,_,_=load_phase(root,j,"authored",aw);gate=calibration(ar,ak)
            if ph=="dispute":
                sealed=read_private(root/"disputes-private.json")
                _,n=primary(root,packets,mapping,plan,c)
                require(sealed=={"ids":sorted(choose_disputes(n["a"],n["b"],mapping)),
                                 "primary_sha256":digest(n)},"dispute_freeze_drift")
                selected=set(sealed["ids"])
        w,k=batch_plan(packets,mapping,j,ph,selected)
        # Validate retained attempt/receipt continuity before any further
        # native work. A terminal or uncertain batch is never resubmitted.
        _,prior_states,prior_receipts,_=load_phase(root,j,ph,w)
        require(not prior_states.get("attempted_no_receipt") and not prior_states.get("pre_attempt_incomplete")
                and all(r["state"]!="transport_failed" and r["native_metadata"] is not None for r in prior_receipts.values()),
                "prior_native_boundary_failed")
        for name,req in w.items():
            if ph!="authored" and not gate[req["items"][0]["direction"].split("-")[0]]["gate"]:continue
            d=root/j/ph/name
            if d.exists():continue
            run_batch(d,req,identity,auth)
            r=read_private(d/"receipt.json")
            if r["state"]=="transport_failed":return 2
            # A native trace with tool use, unknown events or model/permission
            # mismatch invalidates execution independence; stop the route.
            if r["native_metadata"] is None:return 2
        return 0
    require(not a.execute and a.output is not None,"report_only")
    reports,n=primary(root,packets,mapping,plan,c)
    if a.action=="freeze-disputes":
        # Only after both primary phases have been dispositioned by the
        # operator/executor; missing records never become disputes.
        selected=choose_disputes(n["a"],n["b"],mapping)
        frozen={"ids":sorted(selected),"primary_sha256":digest(n)}
        write_private(root/"disputes-private.json",frozen)
        write_private(a.output,{"selected_count":len(selected),"freeze_sha256":digest(frozen)})
        return 0
    joined={rid:consensus(n["a"].get(rid),n["b"].get(rid)) for rid in set(n["a"])&set(n["b"])}
    from scripts.capability_c9_qwen4 import summarize_qwen4
    verify_execution_source({"code_sha":code},{})
    qr,qsummary=summarize_qwen4(root,a.prior_c8,plan)
    engines["qwen4"]=qr
    result={"schema":"nemovox-c9-ai-summary/v1","code_sha":code,"release_sha256":a.release_sha,
        "prepared_sha256":digest(prepared),"assessors":reports,
        "individual":{j:project(n[j],mapping,plan,engines,qe) for j in ("a","b")},
        "corroborated":project(joined,mapping,plan,engines,qe),
        "jointly_assessed_records":len(joined),"contested_records":sum(disputed(n["a"][rid],n["b"][rid]) for rid in joined),
        "authority":"INDEPENDENT_AI_DEVELOPMENT_DIAGNOSTIC" if any(n.values()) else "NOT_ASSESSED",
        "allocation":c["allocation"],"qwen4_comparison":qsummary,
        "reasoning_evidence_scope":{"ninfer":"historical_incumbent_Qwen3.8_control",
            "basalt":"superseded_historical_only","ninfer_qwen4":"DEVELOPMENT_DIAGNOSTIC" if qr else "NOT_EVALUATED"},
        "human_ground_truth":False,"qualification":False,"validation":"NOT_ADMITTED","holdout":"NOT_ADMITTED",
        "production_promotion":"NOT_AUTHORIZED","dispute_reassessment":None}
    if (root/"disputes-private.json").exists():
        frozen=read_private(root/"disputes-private.json")
        require(frozen=={"ids":sorted(choose_disputes(n["a"],n["b"],mapping)),"primary_sha256":digest(n)},"dispute_freeze_drift")
        d={};stats={}
        for j in ("a","b"):
            w,k=batch_plan(packets,mapping,j,"dispute",set(frozen["ids"]))
            r,stats[j]=safe_phase(root,j,"dispute",w,k);d[j]=normalized_rows(r,k)
        common={rid:consensus(d["a"][rid],d["b"][rid]) for rid in set(d["a"])&set(d["b"])}
        result["dispute_reassessment"]={"selected":len(frozen["ids"]),"jointly_assessed":len(common),
            "still_contested":sum(disputed(d["a"][rid],d["b"][rid]) for rid in common),
            "reports":stats,"separate_sensitivity":project(common,mapping,plan,engines,qe),
            "same_assessor_families_not_independent_third_judge":True}
    write_private(a.output,result);return 0

if __name__=="__main__":
    raise SystemExit(main())

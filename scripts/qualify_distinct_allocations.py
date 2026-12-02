"""Bounded D consolidation qualification; actual review/selection/rendering.

Diagnostic fixed ablations never write selected production state. Actual
retained and fresh end-to-end arms use the staged production review code.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tarfile
from pathlib import PurePosixPath
from unittest.mock import patch

import httpx

from nvidia_transcribe import connected_units as cu, allocation_review as al
from nvidia_transcribe import review_execution as ex, translation_review as tr
from nvidia_transcribe.recording_context import digest, encode
from nvidia_transcribe.moss_recording import validate_moss_contract
from nvidia_transcribe.source_recovery_runtime import row_projection, validate_interpretation
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, ResourceLifecycleError, managed_text_client
from nvidia_transcribe.refinement import load_glossary
from nvidia_transcribe.subtitles import render_subtitles, SubtitleConfig
from nvidia_transcribe.translation_review import TranslationReviewConfig
from scripts.evaluate_comparator_ownership import authenticate_source, dump, read, sha



ARCHIVE_SHA="44125886a07505eb9c42c2137cb94415e86bfb608837152d7201b0cd7516492d"
ARCHIVE_SIZE=6047220
FREEZE_SHA="630b32f5a91751b996b612b64563633389a31956c6fd852d364da66bc2d551e5"
OLD_HEAD="81c64ae94a73bad067d3e7dab70e47b2b9bcac05"
OLD_TREE="878058a3580c5f61599c30534f2ae2cedf886b77"
SCHEMA="nemovox-distinct-allocations-qualification/v1"
NATURAL={"dotsr":[(37,38),(75,77),(145,148),(250,251)],
         "botg":[(47,50),(62,63),(70,71)]}
def load_archive(path):
    if Path(path).stat().st_size != ARCHIVE_SIZE or sha(path) != ARCHIVE_SHA:
        raise ValueError("Retained archive identity mismatch")
    data = {}
    with tarfile.open(path, "r:gz") as t:
        for m in t.getmembers():
            name = PurePosixPath(m.name)
            if (not m.isfile() or name.is_absolute() or ".." in name.parts
                    or str(name) != m.name or m.name in data):
                raise ValueError("Unsafe or duplicate archive member")
            data[m.name] = t.extractfile(m).read()
    if len(data) != 418:
        raise ValueError("Retained member count mismatch")
    sums = {}
    for line in data["SHA256SUMS"].decode().splitlines():
        value, name = line.split("  ", 1)
        if name in sums or hashlib.sha256(data[name]).hexdigest() != value:
            raise ValueError("Retained checksum mismatch")
        sums[name] = value
    if set(sums) != set(data) - {"SHA256SUMS"}:
        raise ValueError("Retained checksum coverage mismatch")
    manifest = json.loads(data["MANIFEST.json"])
    if manifest["candidate_commit"] != OLD_HEAD or manifest["candidate_tree"] != OLD_TREE:
        raise ValueError("Retained manifest authority mismatch")
    files = manifest["files"]
    if set(files) != set(data) - {"MANIFEST.json", "SHA256SUMS"}:
        raise ValueError("Retained manifest coverage mismatch")
    for name, info in files.items():
        if info["bytes"] != len(data[name]) or info["sha256"] != sums[name]:
            raise ValueError("Retained manifest payload mismatch")
    if sums["frozen.json"] != FREEZE_SHA:
        raise ValueError("Retained freeze identity mismatch")
    return data



def verify(path, expected):
    if sha(path)!=expected:
        raise ValueError("Sealed file digest mismatch: "+str(Path(path).name))

def decode_wire(entry,field):
    raw=bytes.fromhex(entry[field+"_hex"])
    if hashlib.sha256(raw).hexdigest()!=entry[field+"_sha256"]:
        raise ValueError("Raw entity digest mismatch")
    return json.loads(raw)

def match_request(body,request):
    return (body.get("system")==request["messages"][0]["content"]
        and body.get("messages")==request["messages"][1:]
        and (body.get("output_config") or {}).get("format")==
            {"type":"json_schema","schema":request["schema"]})

def response_choices(raw):
    return [{"finish_reason":{"end_turn":"stop","stop_sequence":"stop",
                            "max_tokens":"length","model_context_window_exceeded":"length"}[raw["stop_reason"]],
             "message":{"role":"assistant","content":"".join(b["text"] for b in raw["content"] if b["type"]=="text"),
                        "reasoning_content":"".join(b["thinking"] for b in raw["content"] if b["type"]=="thinking")}}]

def verify_fixed_exchange(wire,request,config,response=None):
    if len(wire)!=1 or wire[0].get("status")!=200:
        raise ValueError("Expected one fixed HTTP exchange; preserve failed attempts")
    body=decode_wire(wire[0],"request")
    raw=decode_wire(wire[0],"response")
    if (not match_request(body,request) or body["model"]!=config.model
            or body["temperature"]!=0. or body["max_tokens"]!=config.max_tokens
            or body["thinking"]!={"type":"enabled","budget_tokens":1024}
            or body["output_config"]["effort"]!="xhigh"):
        raise ValueError("Fixed request differs from sealed alternative contract")
    if response is not None and response_choices(raw)!=response["choices"]:
        raise ValueError("Fixed response differs from native entity")
    return raw


def settings(item, resource, glossary):
    report=item["historical_review"]
    policy=report["review_policy"]
    if resource.fingerprint()!=report["resource_fingerprint"] or glossary.digest()!=report["glossary_digest"]:
        raise ValueError("Review resource or glossary differs from authenticated retained history")
    return TranslationReviewConfig(profile=report["profile"],style=report["style"],
        target_language=policy["target_language"],context_utterances_before=policy["context_before"],
        context_utterances_after=policy["context_after"],batch_size=report["batch_size"],
        base_url=resource.endpoint,model=resource.model,resource_fingerprint=resource.fingerprint(),
        api_key=resource.credential(),timeout_s=600.,max_tokens=policy["max_tokens"],
        temperature=policy["temperature"],reasoning_effort=policy["reasoning_effort"],
        wire_protocol=policy["wire_protocol"],thinking_budget=policy["thinking_budget"],
        context_mode=report["recording_context_receipts"][0]["representation"],
        context_max_bytes=160000,max_evidence_requests_per_batch=0)



@contextmanager
def capture(wire):
    original=httpx.Client.send
    def observe(self,req,*args,**kwargs):
        if not req.url.path.endswith("/messages"):
            return original(self,req,*args,**kwargs)
        raw=req.content
        entry={"request_hex":raw.hex(),"request_sha256":hashlib.sha256(raw).hexdigest()}
        wire.append(entry)
        response=original(self,req,*args,**kwargs)
        data=response.read()
        entry.update(status=response.status_code,response_hex=data.hex(),
                     response_sha256=hashlib.sha256(data).hexdigest())
        return response
    with patch.object(httpx.Client,"send",observe):
        yield


def verify_current_wire(wire,checkpoint):
    """Match each admitted stage request with its actual native exchange.
    Preserve all other attempts; a failed attempt is not an admitted verdict.
    """
    exchanges=[]
    for entry in wire:
        body=decode_wire(entry,"request")
        raw=decode_wire(entry,"response") if "response_hex" in entry else None
        exchanges.append((body,raw,entry.get("status")))
    cp=read(checkpoint)
    matched=[]
    for wrapped in cp["records"].values():
        state=wrapped["record"]
        if digest(state)!=wrapped["sha256"]:
            raise ValueError("Current checkpoint record digest mismatch")
        for key,req in state["requests"].items():
            if digest(req)!=key:
                raise ValueError("Current request digest mismatch")
            if req.get("transport_error") or not req.get("response"):
                continue
            found=[i for i,(body,raw,status) in enumerate(exchanges)
                   if status==200 and raw is not None and match_request(body,req)
                   and response_choices(raw)==req["response"]]
            if not found:
                raise ValueError("Persisted request/response has no actual HTTP witness")
            matched.append({"request_sha256":key,"stage":req["stage"],"wire_indices":found})
    return matched

def arm(client,item,cfg,glossary,out,label):
    out.mkdir(mode=0o700,exist_ok=False)
    source=deepcopy(item["source_contract"])
    rows=deepcopy(item["primary_rows"] if label=="baseline" else item["candidate_rows"])
    ids=set(item["target_ids"])
    if "batch_size" in item:
        cfg=replace(cfg,batch_size=item["batch_size"])
    checkpoint=out/"translation-review.checkpoint.json"
    kwargs={"source_language":source["source_language"],"config":cfg,"glossary":glossary,
            "target_utterance_ids":ids,"checkpoint_path":checkpoint}
    wire=[]
    try:
        with capture(wire):
            selected,report=tr.review_translated_utterances(rows,text_client=client,**kwargs)
        dump(out/"report.json",report)
        if (row_projection(selected)!=row_projection(rows)
                or [r["machine_translated_text"] for r in selected]!=[r["machine_translated_text"] for r in rows]
                or any(r!=old for old,r in zip(rows,selected) if cu.uid(old) not in ids)):
            raise ValueError("Canonical source, primary or read-only occurrence changed")
        if report.get("resource_blocked_reason"):
            raise ResourceLifecycleError(report["resource_blocked_reason"],"Reviewer blocked")
        contract={**source,"utterances":selected,"translation_review":report}
        validate_interpretation(contract)
        cu.validate_selected_units(selected,require_complete=True)
        dump(out/"translated.contract.json",contract)
        if report["status"]!="completed":
            return {"structural_pass":False,"status":report["status"]}
        dump(out/"wire-binding.json",verify_current_wire(wire,checkpoint))
        before=checkpoint.read_bytes()
        class NoCalls:
            def complete(self,**kw):
                raise AssertionError("Completed continuation attempted inference")
        again,resume=tr.review_translated_utterances(rows,text_client=NoCalls(),**kwargs)
        if again!=selected or resume["api_calls"] or checkpoint.read_bytes()!=before:
            raise ValueError("Current review continuation changed")
        dump(out/"resume.json",resume)
        cfg_render=SubtitleConfig(ass_layout="standard")
        first=render_subtitles(contract,output_dir=out/"first",episode_stem="qualification",
                               config=cfg_render,formats=("srt","ass"))
        second=render_subtitles(contract,output_dir=out/"repeat",episode_stem="qualification",
                                config=cfg_render,formats=("srt","ass"))
        for fmt,k in (("srt","srt_cue_lineage"),("ass","cue_lineage")):
            if sha(first["outputs"][fmt])!=sha(second["outputs"][fmt]) or first[k]!=second[k]:
                raise ValueError("Physical delivery not reproducible")
            for uid in ids:
                if not any(r.get("disposition")=="displayed" and
                            (r.get("occurrence_id")==uid or uid in (r.get("display_occurrence_ids") or []))
                           for r in first[k]):
                    raise ValueError("Target not physically delivered")
        for k in ("cue_lineage","srt_cue_lineage"):
            for r in first[k]:
                if any(cu.uid(row)==r.get("occurrence_id") and cu.is_review_passage(row.get("translation_unit_candidate")) for row in selected):
                    if len(r.get("display_occurrence_ids") or [r["occurrence_id"]])>1 or r.get("display_text_segments"):
                        raise ValueError("Review-only allocation acquired physical redistribution")
        dump(out/"render.json",{"first":first,"repeat":second,
                                "sha256":{fmt:sha(path) for fmt,path in first["outputs"].items()}})
        return {"structural_pass":True,"calls":report["api_calls"],
                "allocations":allocation_inventory(selected)}
    finally:
        dump(out/"wire.json",wire)


def prepare_item(data,ranges):
    source=deepcopy(data["source_contract"])
    rows=deepcopy(data["primary_rows"])
    validate_interpretation(source)
    if row_projection(rows)!=row_projection(source["utterances"]) or any(
            r["translated_text"]!=r["machine_translated_text"] for r in rows):
        raise ValueError("Source/primary mismatch")
    ids=[f"event-{i:05d}" for start,end in ranges for i in range(start,end+1)]
    if [cu.uid(r) for r in rows if cu.uid(r) in ids]!=ids:
        raise ValueError("Predeclared cohort missing")
    selected=set(ids)
    candidate=cu.bind_review_passages(rows)
    for group in cu.groups(candidate):
        if len(group)>1:
            members={cu.uid(candidate[i]) for i in group}
            if members&selected and not members<=selected:
                # Freeze complete original candidate ownership before either
                # arm; do not trim a group or pick additional outputs later.
                selected.update(members)
            if not members&selected and cu.is_review_passage(candidate[group[0]].get("translation_unit_candidate")):
                for i in group:
                    candidate[i].pop("translation_unit_candidate")
    cu.groups(candidate)
    ids=[cu.uid(r) for r in rows if cu.uid(r) in selected]
    if not any(cu.is_review_passage(r.get("translation_unit_candidate")) for r in candidate):
        raise ValueError("No predeclared review-only pairs")
    return {"source_contract":source,"primary_rows":rows,"candidate_rows":candidate,
            "historical_review":data["historical_review"],"target_ids":ids,"exposure":"development_exposed"}



def fresh_freeze(args):
    """All actual native occurrences, no output-based selection. Compare
    same primary and source against accepted static #52 after ordinary CLI.
    The actual CLI job was predeclared by input content hash before inference.
    """
    root=Path(args.job)
    admitted=check_language(args.clip,args.preflight,args.recording,args.postflight)
    source=read(root/"refined.contract.json")
    translated=read(root/"translated.contract.json")
    if (source["source"]["content_sha256"]!=admitted["clip_sha256"] or
            translated["source"]["content_sha256"]!=admitted["clip_sha256"] or
            source["source_language"]!=admitted["language"] or translated["source_language"]!=admitted["language"]
            or translated["translation_review"]["status"]!="completed"
            or translated["translation"].get("errors")):
        raise ValueError("Fresh ordinary source/MT/review incomplete")
    validate_interpretation(source)
    rows=[]
    for r in translated["utterances"]:
        row={k:deepcopy(v) for k,v in r.items() if not k.startswith(("translation_review","translation_comparison","translation_comparative_review"))}
        row["translated_text"]=row["machine_translated_text"]
        if cu.is_review_passage(row.get("translation_unit_candidate")):
            row.pop("translation_unit_candidate")
        row["translation_unit"]=cu.selected_unit([row],jointly_adjudicated=False)
        rows.append(row)
    if row_projection(rows)!=row_projection(source["utterances"]):
        raise ValueError("Fresh static source differs from actual native input")
    cu.groups(rows)
    item={"source_contract":source,"primary_rows":rows,"historical_review":translated["translation_review"],
          "target_ids":[cu.uid(r) for r in rows],"exposure":args.exposure}
    dump(args.output,{"schema":SCHEMA+"/fresh","source_commit":args.expected_commit,
        "media_sha256":admitted["clip_sha256"],"language_admission":admitted,
        "candidate_contract_sha256":sha(root/"translated.contract.json"),
        "item":item})
    print(json.dumps({"freeze_sha256":sha(args.output),"occurrences":len(rows)}))


def fresh_control(args):
    verify(args.frozen,args.freeze_sha256)
    data=read(args.frozen)
    if data["schema"]!=SCHEMA+"/fresh" or data["source_commit"]!=args.expected_commit:
        raise ValueError("Wrong fresh control freeze")
    admitted=check_language(args.clip,args.preflight,args.recording,args.postflight)
    if data["language_admission"]!=admitted:
        raise ValueError("Fresh spoken-language admission changed")
    item=data["item"]
    resource=load_model_resources(args.model_resources).resolve("translation_review",resource_name=args.review_resource)
    glossary=load_glossary(args.glossary)
    cfg=settings(item,resource,glossary)
    with managed_text_client(ModelLifecycle(),resource,timeout_s=600.,
            reasoning_effort=cfg.reasoning_effort,wire_protocol="ninfer_messages") as client:
        result=arm(client,item,cfg,glossary,Path(args.output),"baseline")
    dump(Path(args.output)/"outcome.json",result)
    if not result["structural_pass"]:
        raise SystemExit(1)




def allocation_inventory(rows):
    result=[]
    for group in cu.groups(rows):
        chunk=[rows[i] for i in group]
        if len(chunk)!=2 or not cu.is_review_passage(chunk[0].get("translation_unit_candidate")):
            continue
        changed=[r for r in chunk if r.get("translation_review_status")=="corrected"]
        receipt=next((r["translation_review_passage"] for r in chunk if r.get("translation_review_passage")),None)
        selected=bool(changed)
        if selected and not al.valid_receipt(chunk,receipt):
            raise ValueError("Actual selected review-only receipt invalid")
        true_mixed=bool(selected and all(
            r.get("translation_reviewed_text","").strip()!=r["machine_translated_text"].strip()
            for r in chunk) and len(changed)==1 and
            receipt.get("verdict",{}).get("choice") in ("01","10"))
        result.append({"ids":[cu.uid(r) for r in chunk],"selected":selected,
            "true_mixed":true_mixed,"receipt":receipt,
            "selected_text":[r["translated_text"] for r in chunk]})
    return result


def fixed_case(old,index):
    c=deepcopy(old["fixed"][index])
    original=c["prior_binary_request"]
    history=c["historical"]["interleaved-simple"]
    if len(history["wire"])!=1 or not match_request(decode_wire(history["wire"][0],"request"),original):
        raise ValueError("Retained binary request witness mismatch")
    if response_choices(decode_wire(history["wire"][0],"response"))!=history["response"]:
        raise ValueError("Retained binary response witness mismatch")
    aliases,rows,members=ex.comparison_ownership(json.loads(original["messages"][-1]["content"]),original["schema"])
    messages,schema=ex.project_owned_messages(original["messages"],aliases)
    p=json.loads(messages[-1]["content"])
    owned=[b for b in p["ordered_passage"] if "key" in b]
    if len(owned)!=1 or "alternatives" not in owned[0]:
        raise ValueError("Expected one actual review-only pair")
    block=owned[0]
    # Distinct full options are exact actual production serialization. In
    # binary diagnostic only, withhold nonendpoint arrays and corresponding
    # enum values. Source, prompt, row and complete endpoint arrays fixed.
    explicit={"messages":messages,"schema":schema}
    binary=deepcopy(explicit)
    b=json.loads(binary["messages"][-1]["content"])
    bb=next(x for x in b["ordered_passage"] if "key" in x)
    bb["alternatives"]={k:v for k,v in bb["alternatives"].items()
                        if k in ("00",bb["proposal_choice"])}
    binary["messages"][-1]["content"]=encode(b)
    binary["schema"]["properties"]["decisions"]["properties"][bb["key"]]["properties"]["choice"]["enum"]=list(bb["alternatives"])
    # Singleton control: same detailed rows, exact primary and proposals,
    # no group choice. Remove only diagnostic nomination; no source mutation.
    single=deepcopy(original)
    s=json.loads(single["messages"][-1]["content"])
    ids=members[aliases[block["key"]]]
    sa,ss=ex.keyed_schema(ids)
    new=[]
    for x in s["ordered_passage"]:
        if "key" not in x:
            new.append(x)
            continue
        for key,r in zip(sa,x["constituents"],strict=True):
            new.append({"key":key,"atomic":False,"constituents":[{
                **r,"connected_hypothesis":None}]})
    s["ordered_passage"]=new
    single["messages"][-1]["content"]=encode(s)
    single["schema"]=ss
    ex.comparison_ownership(s,ss)
    arms={"explicit":explicit,"singleton":single}
    if len(bb["alternatives"])<len(block["alternatives"]):
        arms["binary"]=binary
    for req in arms.values():
        ex.preflight_schema(req["schema"])
    return {"label":("lexical","modality")[index],"original":original,"history":history,
        "aliases":aliases,"singleton_aliases":sa,"arms":arms}


def fixed_arm(client,case,label,cfg,out):
    out.mkdir(mode=0o700,exist_ok=False)
    req=case["arms"][label]
    ex.preflight_schema(req["schema"])
    dump(out/"request.json",req)
    wire=[]
    try:
        with capture(wire):
            response=client.complete(messages=req["messages"],max_tokens=cfg.max_tokens,temperature=0.,
                response_format={"type":"json_schema","schema":req["schema"]},thinking_budget=1024,
                reasoning_effort="xhigh",strict_reasoning_effort=True,stop_on_whitespace_loop=True)
        dump(out/"response.json",response)
        verify_fixed_exchange(wire,req,cfg,response)
        aliases=case["singleton_aliases"] if label=="singleton" else case["aliases"]
        decisions=ex.keyed_decisions(response,aliases,req["schema"])
        p=json.loads(req["messages"][-1]["content"])
        selected=[]
        for b in p["ordered_passage"]:
            if "key" not in b:
                continue
            d=decisions[aliases[b["key"]]]
            if "alternatives" in b:
                selected.extend(b["alternatives"][d["choice"]])
            else:
                field="proposed_translation" if d["choice"]=="proposal" else "machine_translation"
                selected.extend({"id":r["utterance_id"],"english":r[field]} for r in b["constituents"])
        dump(out/"mapped.json",{"decisions":decisions,"selected":selected,"production_delivery":False})
        return {"structural_pass":True,"production_delivery":False}
    finally:
        dump(out/"wire.json",wire)


def freeze(args):
    data=load_archive(args.archive)
    old=json.loads(data["frozen.json"])
    if old["source_commit"]!=OLD_HEAD or old["schema"]!="nemovox-selective-allocations-qualification/v1":
        raise ValueError("Wrong preceding freeze authority")
    items={n:prepare_item(old["items"][n],ranges) for n,ranges in NATURAL.items()}
    fixed=[fixed_case(old,i) for i in (0,1)]
    # Authenticate the unchanged no-review-pair wire projection on actual
    # prior baseline requests, not a mock or a historical prose summary.
    unchanged=[]
    for name in NATURAL:
        root=f"matched/e2e-{name}-baseline"
        cp=json.loads(data[root+"/translation-review.checkpoint.json"])
        wire=json.loads(data[root+"/wire.json"])
        for wrapped in cp["records"].values():
            state=wrapped["record"]
            if digest(state)!=wrapped["sha256"]:
                raise ValueError("Prior baseline checkpoint digest mismatch")
            for key,req in state["requests"].items():
                if req["stage"]!="comparison" or not req.get("response"):
                    continue
                if digest(req)!=key:
                    raise ValueError("Prior baseline request digest mismatch")
                matches=[w for w in wire if w.get("status")==200 and
                    match_request(decode_wire(w,"request"),req) and
                    response_choices(decode_wire(w,"response"))==req["response"]]
                if not matches:
                    raise ValueError("Prior baseline comparison lacks wire witness")
                p=json.loads(req["messages"][-1]["content"])
                aliases,_,_=ex.comparison_ownership(p,req["schema"])
                messages,schema=ex.project_owned_messages(req["messages"],aliases)
                if messages!=req["messages"] or schema!=req["schema"]:
                    raise ValueError("Unaffected baseline comparison changed")
                unchanged.append({"recording":name,"request_sha256":key,
                                  "native_response_sha256":matches[0]["response_sha256"]})
    if not unchanged:
        raise ValueError("No authenticated unaffected baseline request")
    result={"schema":SCHEMA,"source_commit":args.expected_commit,"archive_sha256":ARCHIVE_SHA,
            "previous_freeze_sha256":FREEZE_SHA,"items":items,"fixed":fixed,
            "unaffected_wire_equivalence":unchanged}
    dump(args.output,result)
    print(json.dumps({"freeze_sha256":sha(args.output),"fixed_calls":sum(len(c["arms"]) for c in fixed),
        "items":{k:{"targets":v["target_ids"],"pairs":[[cu.uid(v["candidate_rows"][i]) for i in g]
                 for g in cu.groups(v["candidate_rows"]) if len(g)==2 and
                 cu.is_review_passage(v["candidate_rows"][g[0]].get("translation_unit_candidate"))]}
                 for k,v in items.items()}}))


def run(args):
    verify(args.frozen,args.freeze_sha256)
    data=read(args.frozen)
    if data["schema"]!=SCHEMA or data["source_commit"]!=args.expected_commit:
        raise ValueError("Wrong qualification freeze")
    resource=load_model_resources(args.model_resources).resolve("translation_review",resource_name=args.review_resource)
    glossary=load_glossary(args.glossary)
    configs={k:settings(item,resource,glossary) for k,item in data["items"].items()}
    cfg=configs["dotsr"]
    if any(c.max_tokens!=8192 or c.thinking_budget!=2048 or c.reasoning_effort!="xhigh"
           or c.model!=cfg.model for c in configs.values()):
        raise ValueError("Unexpected retained review configuration")
    out=Path(args.output)
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    outcomes=[]
    def attempt(path,fn,**identity):
        try:
            result=fn()
        except ResourceLifecycleError:
            raise
        except (OSError,ValueError,TypeError,KeyError,IndexError,AssertionError,httpx.HTTPError) as exc:
            path.mkdir(mode=0o700,parents=True,exist_ok=True)
            dump(path/"error.json",{"type":type(exc).__name__,"message":str(exc)[:600]})
            result={"structural_pass":False,"error":type(exc).__name__}
        result={**identity,**result}
        outcomes.append(result)
        dump(out/f"outcome-{len(outcomes):02d}.json",result)
    complete=False
    try:
        with managed_text_client(ModelLifecycle(),resource,timeout_s=600.,
                reasoning_effort=cfg.reasoning_effort,wire_protocol="ninfer_messages") as client:
            for case in data["fixed"]:
                for label in case["arms"]:
                    path=out/f"fixed-{case['label']}-{label}"
                    attempt(path,lambda:fixed_arm(client,case,label,cfg,path),phase="fixed",case=case["label"],arm=label)
            for name,item in data["items"].items():
                order=("baseline","candidate") if name=="dotsr" else ("candidate","baseline")
                for label in order:
                    path=out/f"e2e-{name}-{label}"
                    attempt(path,lambda:arm(client,item,configs[name],glossary,path,label),
                            phase="natural",case=name,arm=label)
        verify(args.frozen,args.freeze_sha256)
        authenticate_source(args.expected_commit)
        complete=True
    finally:
        dump(out/"outcomes.json",{"outcomes":outcomes,"completed_campaign":complete,
                                  "production_admission":False})
    if not all(r["structural_pass"] for r in outcomes):
        raise SystemExit(1)


def check_language(clip,preflight,recording=None,postflight=None):
    """Qualification authority receipts, not a language classifier.

    A human/capable admitted independent observation supplies the actual
    spoken-language determination. Metadata or self-declared CLI language
    alone is insufficient. Exact clip and actual native contract are bound.
    """
    clip_sha=sha(clip)
    pre=read(preflight)
    if (pre.get("schema")!="nemovox-spoken-language-admission/v1"
            or pre.get("clip_sha256")!=clip_sha or pre.get("status")!="confirmed"
            or pre.get("method") not in ("qualified_listening","admitted_independent_lid")
            or pre.get("declared_language")!=pre.get("observed_language")
            or not isinstance(pre.get("declared_language"),str)
            or not pre["declared_language"].strip() or not pre.get("observer")
            or not pre.get("evidence_path") or sha(pre["evidence_path"])!=pre.get("evidence_sha256")):
        raise ValueError("Spoken-language preflight not established")
    result={"clip_sha256":clip_sha,"language":pre["declared_language"],
            "preflight_sha256":sha(preflight)}
    if recording is None:
        if postflight is not None:
            raise ValueError("Unbound post-ASR language receipt")
        return result
    raw=read(recording)
    validate_moss_contract(raw,media_path=clip,source_language=result["language"])
    post=read(postflight)
    if (raw["source"]["content_sha256"]!=clip_sha or raw["source_language"]!=result["language"]
            or post.get("schema")!="nemovox-native-language-admission/v1"
            or post.get("status")!="confirmed" or post.get("clip_sha256")!=clip_sha
            or post.get("recording_sha256")!=sha(recording)
            or post.get("observed_language")!=result["language"]
            or post.get("method")!="qualified_transcript_review" or not post.get("observer")
            or not post.get("evidence_path") or sha(post["evidence_path"])!=post.get("evidence_sha256")):
        raise ValueError("Post-ASR native language admission not established")
    return {**result,"recording_sha256":sha(recording),"postflight_sha256":sha(postflight)}


def inspect_job(args):
    root=Path(args.job)
    admitted=check_language(args.clip,args.preflight,args.recording,args.postflight)
    contract=read(root/"translated.contract.json")
    validate_interpretation(contract)
    if (contract["source"]["content_sha256"]!=admitted["clip_sha256"]
            or contract["source_language"]!=admitted["language"]):
        raise ValueError("Ordinary selected contract language/source mismatch")
    rows=contract["utterances"]
    cu.validate_selected_units(rows,require_complete=True)
    report=contract["translation_review"]
    cp=root/"translation-review.checkpoint.json"
    if read(cp)["schema"]!=ex.SCHEMA or report["status"]!="completed":
        raise ValueError("Ordinary current review incomplete")
    files={p.name:sha(p) for p in sorted(root.glob("*.en.srt"))+sorted(root.glob("*.en.ass"))}
    if not any(k.endswith(".srt") for k in files) or not any(k.endswith(".ass") for k in files):
        raise ValueError("Ordinary physical files missing")
    bindings=verify_current_wire(read(args.first_wire),cp)
    dump(args.output,{"checkpoint_sha256":sha(cp),"translated_sha256":sha(root/"translated.contract.json"),
        "canonical_rows_sha256":digest(row_projection(rows)),
        "primary_mt_sha256":digest([r["machine_translated_text"] for r in rows]),
        "selected_sha256":digest([r["translated_text"] for r in rows]),
        "allocations":allocation_inventory(rows),"physical_files":files,
        "request_bindings":bindings,"report_api_calls":report["api_calls"],"language_admission":admitted})


def capture_cli(args):
    from nvidia_transcribe.cli import main as cli_main, build_parser
    if not args.cli_args or args.cli_args[0]!="--":
        raise ValueError("Expected -- followed by ordinary CLI argv")
    argv=args.cli_args[1:]
    parsed=build_parser().parse_args(argv)
    out=Path(args.output)
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    if parsed.command=="process-media":
        admitted=check_language(args.clip,args.preflight)
        if (Path(parsed.media).resolve()!=Path(args.clip).resolve()
                or parsed.source_language!=admitted["language"] or parsed.fresh):
            raise ValueError("Recognition input or spoken-language authority changed")
    elif parsed.command=="generate-subtitles":
        admitted=check_language(args.clip,args.preflight,args.recording,args.postflight)
        if parsed.re_render:
            contract=read(Path(parsed.output_dir)/"translated.contract.json")
            if contract["source"]["content_sha256"]!=admitted["clip_sha256"] or contract["source_language"]!=admitted["language"]:
                raise ValueError("Rerender source differs from admitted recording")
        elif (not parsed.recording_contract or Path(parsed.recording_contract).resolve()!=Path(args.recording).resolve()
                or parsed.source_language not in (None,admitted["language"])
                or parsed.fresh or parsed.fresh_refinement or parsed.fresh_translation
                or parsed.source_quality!="off" or parsed.review_evidence!="off"):
            raise ValueError("Ordinary changed-path invocation differs from admitted source")
    else:
        raise ValueError("Unsupported qualification CLI command")
    dump(out/"language-admission.json",admitted)
    wire=[]
    try:
        with capture(wire):
            code=cli_main(argv)
        dump(out/"exit.json",{"exit":code})
    finally:
        dump(out/"wire.json",wire)
    if code:
        raise SystemExit(code)


def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="mode",required=True)
    fields={
        "freeze":("archive","output"),
        "run":("frozen","freeze-sha256","model-resources","output"),
        "capture-cli":("clip","preflight","output"),
        "inspect-job":("clip","preflight","recording","postflight","job","first-wire","output"),
        "fresh-freeze":("clip","preflight","recording","postflight","job","exposure","output"),
        "fresh-control":("clip","preflight","recording","postflight","frozen","freeze-sha256","model-resources","output")}
    for mode,names in fields.items():
        cmd=sub.add_parser(mode)
        cmd.add_argument("--expected-commit",required=True)
        for name in names:
            cmd.add_argument("--"+name,required=True)
        if mode in ("run","fresh-control"):
            cmd.add_argument("--review-resource")
            cmd.add_argument("--glossary")
        if mode=="capture-cli":
            cmd.add_argument("--recording")
            cmd.add_argument("--postflight")
            cmd.add_argument("cli_args",nargs=argparse.REMAINDER)
    args=p.parse_args()
    authenticate_source(args.expected_commit)
    {"freeze":freeze,"run":run,"capture-cli":capture_cli,"inspect-job":inspect_job,
     "fresh-freeze":fresh_freeze,"fresh-control":fresh_control}[args.mode](args)


if __name__=="__main__":
    main()

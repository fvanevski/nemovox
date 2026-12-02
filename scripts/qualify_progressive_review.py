"""Qualification for exact review-only allocations and selective progressive context.

Prior failed factorial cells are completed, not repeated. Retained source and
primary are immutable. Fresh natural ordinary CLI is a separately bounded
experiment. All diagnostic selections and private media stay local.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tarfile
from unittest.mock import patch

import httpx

from nvidia_transcribe import connected_units as cu, progressive_review as pr, allocation_review as al
from nvidia_transcribe import review_execution as ex, translation_review as tr
from nvidia_transcribe.recording_context import RecordingContext, digest, encode
from nvidia_transcribe.moss_recording import build_native_recording, validate_moss_contract
from nvidia_transcribe.source_recovery_runtime import row_projection, validate_interpretation
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, ResourceLifecycleError, managed_text_client
from nvidia_transcribe.refinement import load_glossary
from nvidia_transcribe.subtitles import render_subtitles, SubtitleConfig
from nvidia_transcribe.translation_review import TranslationReviewConfig
from scripts.evaluate_comparator_ownership import authenticate_source, dump, read, sha


ARCHIVE_SHA="e4c70958e4d707e56315a8010681449356072aaae17adc093362c3a21f434d9d"
FREEZE_SHA="f7366f629500789b45f7036739ae766671e82e6c3e84f8e0a05c2fb2d87b3a5e"
OLD_HEAD="8d76337e4b6748b7c45db69128a13cda5ed5c7ab"
SCHEMA="nemovox-selective-allocations-qualification/v1"
NATURAL={"dotsr":[(37,38),(75,77),(83,84)],
         "botg":[(37,41),(47,50),(111,115)]}
CONTROLS={
    "fr":[
        (["Nous ne partirons.","Qu'après son retour."],
         ["We will leave now.","Before she returns."],
         ["We will leave","only after she returns."],"proposal","11"),
        (["Il est possible que le tunnel soit fermé.","Prenez donc le chemin du nord."],
         ["The tunnel may be closed.","So take the southern path."],
         ["The tunnel is closed.","So take the northern path."],"original","01"),
        (["L'infirmière a appelé le chirurgien.","Il a attendu dehors."],
         ["The surgeon called the nurse.","He waited outside."],
         ["The nurse called the surgeon.","He waited outside."],"proposal","10")],
    "zh":[
        (["除非拿到通行证。","否则不得过桥。"],
         ["If you get the pass.","Otherwise you must cross the bridge."],
         ["Unless you have the pass","you must not cross the bridge."],"proposal","11"),
        (["请把药交给护士。","三天后再来。"],
         ["Please give the medicine to the nurse.","Come back in five days."],
         ["Please take the medicine from the nurse.","Come back in three days."],"original","01"),
        (["他没说城门一定会开。","她已经到了。"],
         ["He didn't say the gate would definitely open.","She has arrived."],
         ["He said the gate will definitely open.","She has arrived."],"original","00")],
}

# Exact retired assessment contract is reused ONLY in controlled comparison.
PASSAGE_ASSESSMENT_POLICY = "constituent_assessment/v1"
ASSESSMENT_VALUES = ("gain", "preserved", "loss", "uncertain")
DEPENDENCY_VALUES = ("coupled", "independent", "uncertain")
ASSESSMENT_FIELDS = ("first", "second", "relation")
ASSESSMENT_GUIDANCE = (
    " For review_passage/v1 atomic keys only, return passage_assessment BEFORE choice. "
    "Dependency describes the actual English allocation: coupled when correctness of one "
    "constituent depends on the other allocation, independent when both stand separately, "
    "uncertain otherwise. It does not assert a common acoustic turn or grammatical actor. "
    "Assess the exact proposal relative to primary for the first and second ordered "
    "constituents and their relation, using the complete source and surrounding context. "
    "A dependent fragment is assessed in its complete allocation, not as a standalone sentence. "
    "For each give verdict gain, preserved, loss or uncertain and a brief source-grounded reason. "
    "Gain means a supported material improvement; preserved means no material change, including "
    "unchanged preexisting uncertainty; loss means a new consequential error, even if another "
    "aspect improves; uncertain means a material difference whose correctness cannot be established. "
    "Check who acts on whom, negation, condition, quotation, possibility versus assertion, "
    "quantities and separate propositions. A fluent whole does not compensate for a constituent "
    "loss. If a constituent both gains and loses material meaning, report loss. "
    "Select proposal only if at least one assessment is gain and none is loss or uncertain. "
    "Otherwise select original. Never invent a hybrid or third allocation. "
    "For other keys retain the ordinary response fields."
)


def _assessment_schema():
    item = {"type":"object","properties":{
        "verdict":{"type":"string","enum":list(ASSESSMENT_VALUES)},
        "reason":{"type":"string"}},"required":["verdict","reason"],"additionalProperties":False}
    properties={"dependency":{"type":"string","enum":list(DEPENDENCY_VALUES)},
                **{field:deepcopy(item) for field in ASSESSMENT_FIELDS}}
    return {"type":"object","properties":properties,"required":list(properties),
            "additionalProperties":False}


def _assessment_veto(assessment):
    if (not isinstance(assessment,dict)
            or set(assessment)!={"dependency",*ASSESSMENT_FIELDS}
            or assessment["dependency"] not in DEPENDENCY_VALUES):
        raise ValueError("invalid_passage_assessment")
    values=[]
    for field in ASSESSMENT_FIELDS:
        item=assessment[field]
        if (not isinstance(item,dict) or set(item)!={"verdict","reason"}
                or item["verdict"] not in ASSESSMENT_VALUES
                or not isinstance(item["reason"],str) or not item["reason"].strip()):
            raise ValueError("invalid_passage_assessment_item")
        values.append(item["verdict"])
    if "loss" in values:
        return "reported_material_loss"
    if "uncertain" in values:
        return "reported_material_uncertainty"
    if "gain" not in values:
        return "no_reported_material_gain"
    return None


def validate_assessed_selection(decision):
    """Check receipt consistency; never infer semantic truth from a label."""
    if not isinstance(decision,dict) or decision.get("reported_choice") not in ("original","proposal"):
        raise ValueError("missing_passage_assessment_receipt")
    veto=_assessment_veto(decision.get("passage_assessment"))
    expected_veto=veto if decision["reported_choice"]=="proposal" else None
    expected_choice="original" if expected_veto else decision["reported_choice"]
    if decision.get("choice")!=expected_choice or decision.get("assessment_veto")!=expected_veto:
        raise ValueError("inconsistent_passage_assessment_receipt")



def verify(path, expected):
    if sha(path)!=expected:
        raise ValueError("Sealed file digest mismatch: "+str(Path(path).name))

def member(t,name):
    matches=[m for m in t.getmembers() if m.name==name]
    if len(matches)!=1 or not matches[0].isfile():
        raise ValueError("Missing/duplicate regular member: "+name)
    return t.extractfile(matches[0]).read()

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

def plain_schema(case):
    return ex.keyed_schema(list(case["aliases"].values()))[1]

def assessed_request(request, aliases):
    result=deepcopy(request)
    payload=json.loads(result["messages"][-1]["content"])
    keys={b["key"] for b in payload["ordered_passage"] if b.get("atomic")}
    for key in keys:
        v=deepcopy(result["schema"]["properties"]["decisions"]["properties"][key])
        result["schema"]["properties"]["decisions"]["properties"][key]=v
        v["properties"]={"passage_assessment":_assessment_schema(),**v["properties"]}
        v["required"]=["passage_assessment",*v["required"]]
    marker="Each value contains choice and a concise specific reason. "
    if result["messages"][0]["content"].count(marker)!=1:
        raise ValueError("Historical assessment response-contract anchor mismatch")
    result["messages"][0]["content"]=result["messages"][0]["content"].replace(marker,
        "Each value contains choice and a concise specific reason; assessed keys also contain passage_assessment. ")
    result["messages"][0]["content"]+=ASSESSMENT_GUIDANCE
    ex.preflight_schema(result["schema"])
    return result

def centered(request,aliases):
    out=deepcopy(request)
    before=json.loads(request["messages"][-1]["content"])
    out["messages"]=pr.center_messages(request["messages"])
    after=json.loads(out["messages"][-1]["content"])
    schema=ex.keyed_schema(list(aliases.values()))[1]
    if ex.comparison_ownership(before,schema)!=ex.comparison_ownership(after,schema):
        raise ValueError("Centered representation changed exact owners or alternatives")
    if {k:v for k,v in before.items() if k!="ordered_passage"}!={k:v for k,v in after.items() if k!="ordered_passage"}:
        raise ValueError("Centered representation changed evidence")
    return out

def mapped(case,request,response):
    if case.get("kind")=="natural_allocation":
        payload=json.loads(request["messages"][-1]["content"])
        aliases,rows,members=ex.comparison_ownership(payload,request["schema"])
        if aliases!=case["aliases"] or members!=case["members"]:
            raise ValueError("Fixed explicit allocation ownership mismatch")
        decisions=ex.keyed_decisions(response,aliases,request["schema"])
        records=[]
        for block in payload["ordered_passage"]:
            if "key" not in block:
                continue
            d=decisions[aliases[block["key"]]]
            if d["choice"] in al.CODES:
                selected=block["alternatives"][d["choice"]]
            else:
                field="proposed_translation" if d["choice"]=="proposal" else "machine_translation"
                selected=[{"id":r["utterance_id"],"english":r[field]} for r in pr.expand_block(block)]
            records.append({"decision":d,"selected":selected})
        return {"decisions":decisions,"allocations":records,"fixture_choice_pass":None,"production_delivery":False}
    # Validate schema-selected assessed response then use the actual #52
    # categorical mapper on its plain projection. Preserve every reported
    # assessment and effective guard decision separately.
    choices=response["choices"]
    if len(choices)!=1 or choices[0]["finish_reason"]!="stop":
        raise ValueError("Incomplete diagnostic comparison")
    parsed=json.loads(choices[0]["message"]["content"],object_pairs_hook=ex._unique)
    if not isinstance(parsed,dict) or set(parsed)!={"decisions"}:
        raise ValueError("Invalid diagnostic response")
    values=parsed["decisions"]
    if set(values)!=set(case["aliases"]):
        raise ValueError("Invalid diagnostic decision keys")
    raw=deepcopy(values)
    for key,d in values.items():
        assessed="passage_assessment" in request["schema"]["properties"]["decisions"]["properties"][key]["required"]
        expected={"choice","reason","passage_assessment"} if assessed else {"choice","reason"}
        if not isinstance(d,dict) or set(d)!=expected:
            raise ValueError("Invalid diagnostic decision fields")
        if assessed:
            _assessment_veto(d.pop("passage_assessment"))
    normalized=deepcopy(response)
    normalized["choices"][0]["message"]["content"]=encode(parsed)
    decisions=ex.keyed_decisions(normalized,case["aliases"])
    for key,d in raw.items():
        if "passage_assessment" in d:
            decision=decisions[case["aliases"][key]]
            veto=_assessment_veto(d["passage_assessment"]) if d["choice"]=="proposal" else None
            decision.update(reported_choice=d["choice"],assessment_veto=veto,
                            choice="original" if veto else d["choice"],
                            passage_assessment=d["passage_assessment"])
            validate_assessed_selection(decision)
    payload=json.loads(request["messages"][-1]["content"])
    aliases,_,members=ex.comparison_ownership(payload,plain_schema(case))
    if aliases!=case["aliases"] or members!=case["members"]:
        raise ValueError("Diagnostic owner mismatch")
    allocations=[]
    for block in payload["ordered_passage"]:
        if "key" not in block:
            continue
        d=decisions[aliases[block["key"]]]
        field="proposed_translation" if d["choice"]=="proposal" else "machine_translation"
        rows=pr.expand_block(block)
        allocations.append({"decision":d,"members":[r["utterance_id"] for r in rows],
                            "selected":[r[field] for r in rows]})
    expected=case.get("expected")
    return {"decisions":decisions,"allocations":allocations,"production_delivery":False,
            "fixture_choice_pass":all(decisions[k]["choice"]==v for k,v in expected.items()) if expected else None}

def synthetic_rows(language,texts,report,*,connected=False):
    native=[]
    for i,(text,_) in enumerate(texts):
        # All fixed diagnostic pairs are non-overlapping. The final pair
        # in the end-to-end control has actual existing joint-Riva geometry.
        start=1+4*i if not connected or i!=len(texts)-1 else 1+4*(i-1)+2.1
        native.append(f"[{start}][S0]{text}[{start+2}]")
    generation={"text":"".join(native),"generated_tokens":200,"max_new_tokens":4096,
                "prompt_len":200,"max_input_tokens":131072}
    source=build_native_recording({"path":"synthetic-control.wav","content_sha256":digest(generation),
        "selected_audio_stream":0},language,{"model":"synthetic fixture"},generation,4*len(texts)+6.,"synthetic")
    validate_moss_contract(source)
    rows=[]
    for r,(_,primary) in zip(source["utterances"],texts,strict=True):
        row={**r,"machine_translated_text":primary,"translated_text":primary}
        row["translation_unit"]=cu.selected_unit([row],jointly_adjudicated=False)
        rows.append(row)
    if connected:
        groups=cu.nominate(rows)
        if [[cu.uid(r) for r in g] for g in groups]!=[[cu.uid(r) for r in rows[-2:]]]:
            raise ValueError("Synthetic actual Riva candidate geometry mismatch")
        g=groups[0]
        record={**cu.request_record(g,[]),"joint_mt":"If she comes back, return it to her.",
                "joint_input_tokens":20}
        for row in g:
            row["translation_unit_candidate"]=deepcopy(record)
    cu.groups(rows)
    return {"source_contract":source,"primary_rows":rows,"historical_review":deepcopy(report),
            "exposure":"novel_synthetic_not_audio_or_riva_evidence"}

def novel_fixed(language,controls,report,template):
    item=synthetic_rows(language,[(s,m) for sources,primary,_,_,_ in controls
                                   for s,m in zip(sources,primary,strict=True)],report)
    rows=item["primary_rows"]
    targets=[tr._entry(r,i) for i,r in enumerate(rows)]
    proposed=[s for _,_,p,_,_ in controls for s in p]
    groups=[[t["utterance_id"] for t in targets[i:i+2]] for i in range(0,len(targets),2)]
    ids=["passage:"+tr.text_digest(json.dumps(g)) for g in groups]
    payload={"recording_context":RecordingContext(rows,"bilingual",160000).for_targets(0,len(rows)),
        "advisory_discourse_terms":[],"advisory_scene_observations":[],"caption_context":None,
        "candidate_discourse_terms":[],"supplementary_observations":[],"caption_alternatives":[],
        "caption_interpretations":[],"source_language":language,"context_before":[],
        "operator_translation_examples":[],"glossary_characters":[],"glossary_terms":[],"series_notes":"",
        "context_after":[],"comparisons":[],
        "passage_checks":[{"utterance_id":uid,"target_ids":g} for uid,g in zip(ids,groups)],
        "complete_target_passage":[{**t,"proposed_translation":p} for t,p in zip(targets,proposed,strict=True)]}
    preamble=template.split(" RESPONSE CONTRACT:",1)[0]
    with patch.object(pr,"center_messages",lambda m:m):
        messages,aliases,schema=ex.comparison_messages(
            [{"role":"system","content":preamble},
             {"role":"user","content":encode(payload)}],ids)
    base={"messages":messages,"schema":schema}
    case={"kind":"novel","language":language,"aliases":aliases,"members":dict(zip(ids,groups)),
          "expected":dict(zip(ids,[c[3] for c in controls])),
          "expected_combination":dict(zip(ids,[c[4] for c in controls]))}
    assessed=assessed_request(base,aliases)
    case["arms"]={"interleaved-simple":base,"interleaved-assessed":assessed,
                  "centered-simple":centered(base,aliases),"centered-assessed":centered(assessed,aliases)}
    return case


def contamination_case(report):
    """Construct a deliberately wrong but actually selected upstream receipt.
    Only the upstream and frozen alternative generation are mocked; live
    downstream comparative responses are not. No source truth or production
    reliability claim is made for this synthetic negative control.
    """
    item=synthetic_rows("fr",[
        ("La clé est dans le tiroir.","The key is in the drawer."),
        ("La clé est bien dans le tiroir.","The key is definitely in the drawer.")],report)
    rows=item["primary_rows"]
    a,b=[cu.uid(r) for r in rows]
    frozen_proposals={a:"The key is in the cupboard.",
                      b:"The key is definitely in the cupboard."}
    comparisons=[]
    class Injected:
        def complete(self,*,messages,**kw):
            p=json.loads(messages[-1]["content"])
            if "target_utterances" in p:
                obj={"reviews":[{"utterance_id":t["utterance_id"],
                    "corrected_text":frozen_proposals[t["utterance_id"]],
                    "reason":"Constructed alternative; not an actual model proposal.",
                    "discourse_terms":[],"evidence_request":{"kind":"none","reference_id":"",
                        "question":"","reason":"Constructed control.","focus":"none"}}
                    for t in p["target_utterances"]]}
            else:
                schema=kw["response_format"]["schema"]
                aliases,_,_=ex.comparison_ownership(p,schema)
                comparisons.append({"messages":deepcopy(messages),"schema":deepcopy(schema)})
                obj={"decisions":{k:{"choice":"proposal" if uid==a else "original",
                    "reason":"Injected upstream decision; not evidence of semantic correctness."}
                    for k,uid in aliases.items()}}
            return {"choices":[{"finish_reason":"stop","message":{"content":encode(obj)}}]}
    cfg=TranslationReviewConfig(profile="balanced",wire_protocol="ninfer_messages",
        thinking_budget=2048,reasoning_effort="xhigh",max_tokens=8192,batch_size=1,
        max_evidence_requests_per_batch=0)
    selected,summary=tr.review_translated_utterances(rows,source_language="fr",config=cfg,text_client=Injected())
    if summary["status"]!="completed" or selected[0]["translated_text"]!=frozen_proposals[a] or len(comparisons)!=2:
        raise ValueError("Constructed contamination receipt did not traverse actual selection")
    contaminated=comparisons[-1]
    payload=json.loads(contaminated["messages"][-1]["content"])
    overlay=payload["recording_context"]["selected_english_context"]
    receipts=summary["recording_context_receipts"][-1]["selected_english_receipts"]
    if digest(receipts)!=overlay["receipt_sha256"] or [r[0] for r in overlay["dialogue"]]!=[a]:
        raise ValueError("Wrong constructed contamination context")
    static=deepcopy(contaminated)
    del payload["recording_context"]["selected_english_context"]
    static["messages"][-1]["content"]=encode(payload)
    if static["messages"][0]["content"].count(pr.CONTEXT_GUIDANCE)!=1:
        raise ValueError("Wrong contamination prompt anchor")
    static["messages"][0]["content"]=static["messages"][0]["content"].replace(pr.CONTEXT_GUIDANCE,"")
    aliases,_,members=ex.comparison_ownership(payload,static["schema"])
    return {"kind":"contamination","aliases":aliases,"members":members,"expected":{b:"original"},
            "arms":{"static":static,"contaminated":contaminated},
            "injected_upstream_selection":selected[0],"selected_context_receipts":receipts,
            "exposure":"synthetic deliberately wrong injected upstream decision; live downstream only"}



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

def fixed_arm(client,case,label,cfg,out):
    out.mkdir(mode=0o700,exist_ok=False)
    request=case["arms"][label]
    ex.preflight_schema(request["schema"])
    dump(out/"request.json",request)
    wire=[]
    try:
        with capture(wire):
            response=client.complete(messages=request["messages"],max_tokens=cfg.max_tokens,temperature=0.,
                response_format={"type":"json_schema","schema":request["schema"]},thinking_budget=1024,
                reasoning_effort="xhigh",strict_reasoning_effort=True,stop_on_whitespace_loop=True)
        dump(out/"response.json",response)
        verify_fixed_exchange(wire,request,cfg,response)
        result=mapped(case,request,response)
        dump(out/"mapped.json",result)
        return {"structural_pass":True,"fixture_choice_pass":result["fixture_choice_pass"]}
    finally:
        dump(out/"wire.json",wire)


@contextmanager
def ablation(label):
    # Experiment-only patch points; ordinary CLI has no switch or old policy.
    with ExitStack() as stack:
        if label in ("baseline","pair_static"):
            stack.enter_context(patch.object(pr,"context_policy",lambda:None))
        if label=="baseline":
            stack.enter_context(patch.object(pr,"alternative_policy",lambda targets:None))
            stack.enter_context(patch.object(pr,"center_messages",lambda messages:messages))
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
        with ablation(label):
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
        for r in first["cue_lineage"]:
            if any(cu.uid(row)==r.get("occurrence_id") and cu.is_review_passage(row.get("translation_unit_candidate")) for row in selected):
                if len(r.get("display_occurrence_ids") or [r["occurrence_id"]])>1 or r.get("display_text_segments"):
                    raise ValueError("Review-only allocation acquired physical redistribution")
        dump(out/"render.json",{"first":first,"repeat":second,
                                "sha256":{fmt:sha(path) for fmt,path in first["outputs"].items()}})
        contexts=report["recording_context_receipts"]
        if label in ("baseline","pair_static") and any(r.get("selected_english_context") for r in contexts):
            raise ValueError("Static ablation received progressive overlay")
        if label=="selective":
            for receipt in contexts:
                overlay=receipt.get("selected_english_context")
                if overlay and digest(receipt["selected_english_receipts"])!=overlay["receipt_sha256"]:
                    raise ValueError("Selected context receipt mismatch")
        return {"structural_pass":True,"overlay_batches":sum(bool(r.get("selected_english_context")) for r in contexts),
                "calls":report["api_calls"]}
    finally:
        dump(out/"wire.json",wire)

def verify_pair(baseline,candidate):
    def initial(path):
        cp=read(path/"translation-review.checkpoint.json")
        requests={}
        for wrapped in cp["records"].values():
            state=wrapped["record"]
            req=state["requests"].get(state.get("proposal_request_sha256"))
            if req:
                p=json.loads(req["messages"][-1]["content"])
                ids=tuple(t["utterance_id"] for t in p["target_utterances"])
                if ids in requests:
                    raise ValueError("Duplicate actual proposal cohort")
                requests[ids]=(req,p)
        return requests
    a,b=initial(baseline),initial(candidate)
    common=[]
    for ids in a.keys()&b.keys():
        old,pa=a[ids]
        new,pb=b[ids]
        ctx=deepcopy(pb["recording_context"])
        selected=ctx.pop("selected_english_context",None)
        if ctx!=pa["recording_context"] or pb["target_utterances"]!=pa["target_utterances"]:
            raise ValueError("Paired actual proposal changed immutable context or targets")
        common.append({"target_ids":list(ids),"overlay":bool(selected),
            "same_schema":old["schema"]==new["schema"],
            "same_request":old["messages"]==new["messages"] and old["schema"]==new["schema"],
            "same_response":old["response"]==new["response"]})
    same_geometry=set(a)==set(b)
    if same_geometry and a and next(iter(a))==next(iter(b)):
        old=a[next(iter(a))][0]
        new=b[next(iter(b))][0]
        if old["messages"]!=new["messages"] or old["schema"]!=new["schema"]:
            raise ValueError("First paired request changed before any selected context existed")
    return {"common_batches":common,"same_batch_geometry":same_geometry,
            "baseline_batches":[list(ids) for ids in a],"candidate_batches":[list(ids) for ids in b],
            "note":"Later actual proposals/terms may differ because preceding decisions differ; fixed overlay isolates selection."}



def inspect_job(args):
    root=Path(args.job)
    contract=read(root/"translated.contract.json")
    validate_interpretation(contract)
    rows=contract["utterances"]
    cu.validate_selected_units(rows,require_complete=True)
    report=contract["translation_review"]
    cp=read(root/"translation-review.checkpoint.json")
    if cp["schema"]!=ex.SCHEMA or report["status"]!="completed":
        raise ValueError("Ordinary current review incomplete")
    admitted=[]
    for wrapped in cp["records"].values():
        state=wrapped["record"]
        if digest(state)!=wrapped["sha256"]:
            raise ValueError("Ordinary checkpoint record digest mismatch")
        for key,req in state["requests"].items():
            if digest(req)!=key:
                raise ValueError("Ordinary request digest mismatch")
            payload=json.loads(req["messages"][-1]["content"])
            overlay=(payload.get("recording_context") or {}).get("selected_english_context")
            if overlay:
                snapshot=state["snapshot"]["selected_context"]
                if overlay!=snapshot["projection"] or digest(snapshot["receipts"])!=overlay["receipt_sha256"]:
                    raise ValueError("Ordinary actual selected-context receipt mismatch")
                admitted.append({"request_sha256":key,"stage":req["stage"],"overlay":overlay,
                                 "receipts":snapshot["receipts"]})
    files={p.name:sha(p) for p in sorted(root.glob("*.en.srt"))+sorted(root.glob("*.en.ass"))}
    if not any(p.endswith(".srt") for p in files) or not any(p.endswith(".ass") for p in files):
        raise ValueError("Ordinary physical files missing")
    dump(args.output,{"checkpoint_sha256":sha(root/"translation-review.checkpoint.json"),
        "translated_sha256":sha(root/"translated.contract.json"),
        "canonical_rows_sha256":digest(row_projection(rows)),
        "primary_mt_sha256":digest([r["machine_translated_text"] for r in rows]),
        "selected_sha256":digest([r["translated_text"] for r in rows]),
        "selected_context_requests":admitted,"progressive_path_exercised":bool(admitted),
        "physical_files":files,"report_api_calls":report["api_calls"]})




def repaired_case(t,old,index,label):
    case=deepcopy(old["fixed"][index])
    invalid=case["arms"][label]
    simple=case["arms"][label.replace("-assessed","-simple")]
    repaired=assessed_request(simple,case["aliases"])
    ex.preflight_schema(repaired["schema"])
    if repaired["messages"]!=invalid["messages"]:
        raise ValueError("Repair altered frozen semantic input")
    # Verify the exact historical defect without mutating the historical
    # object or using a deduplicated malformed request as the new source.
    rejected=deepcopy(invalid["schema"])
    props=rejected["properties"]["decisions"]["properties"]
    if len(props)!=3:
        raise ValueError("Unexpected missing factorial owner count")
    for v in props.values():
        if v["required"]!=["passage_assessment"]*3+["choice","reason"]:
            raise ValueError("Historical invalid schema differs")
        v["required"]=["passage_assessment","choice","reason"]
    if rejected!=repaired["schema"]:
        raise ValueError("Rebuilt schema differs beyond exact defect")
    path=f"matched/fixed-{index:02d}-{label}/wire.json"
    wire=json.loads(member(t,path))
    if len(wire)!=1 or wire[0]["status"]!=400 or not match_request(decode_wire(wire[0],"request"),invalid):
        raise ValueError("Missing exact rejected factorial witness")
    error=decode_wire(wire[0],"response")
    if "required must contain distinct property names" not in error["error"]["message"]:
        raise ValueError("Unexpected historical rejection")
    return {**case,"arms":{"repaired":repaired},"original_failed_request":invalid,
            "original_failed_wire":wire,"previous_index":index,"previous_label":label}


def fixed_allocation(old,index):
    case=deepcopy(old["fixed"][index])
    request=case["arms"]["interleaved-simple"]
    messages,schema=ex.project_owned_messages(request["messages"],case["aliases"])
    payload=json.loads(messages[-1]["content"])
    if not any(set(b.get("alternatives",{}))==set(al.CODES) for b in payload["ordered_passage"]):
        raise ValueError("Expected actual review-only allocation options")
    return {**case,"kind":"natural_allocation","arms":{"explicit":{"messages":messages,"schema":schema}},
            "prior_binary_request":request,"previous_index":index}


def historical_overlay(t,old,name):
    root=f"matched/overlay-{name}"
    base=json.loads(member(t,root+"/baseline-request.json"))
    receipt=json.loads(member(t,root+"/overlay-receipts.json"))
    prior_request=json.loads(member(t,root+"/actual/request.json"))
    prior_wire=json.loads(member(t,root+"/actual/wire.json"))
    if len(prior_wire)!=1 or prior_wire[0]["status"]!=200 or not match_request(decode_wire(prior_wire[0],"request"),prior_request):
        raise ValueError("Historical overlay wire mismatch")
    original=json.loads(base["messages"][-1]["content"])
    whole=json.loads(prior_request["messages"][-1]["content"])
    overlay=whole["recording_context"].pop("selected_english_context")
    if whole!=original or digest(receipt)!=overlay["receipt_sha256"]:
        raise ValueError("Unbound prior actual selected context")
    final=json.loads(member(t,f"matched/e2e-{name}-progressive/translated.contract.json"))
    rows={cu.uid(r):r for r in final["utterances"]}
    all_ids=[cu.uid(r) for r in old["items"][name]["primary_rows"]]
    ledger={}
    for item in receipt:
        row=rows[item["id"]]
        if (item["selected_english"]!=row["translated_text"] or item["source_sha256"]!=digest(row["source_text"])
                or item["primary_sha256"]!=digest(row["machine_translated_text"])
                or item["proposal_request_sha256"]!=row["translation_review_proposal_request_sha256"]
                or item["comparison_request_sha256"]!=row.get("translation_review_comparison_request_sha256")):
            raise ValueError("Historical upstream selection receipt mismatch")
        if item["basis"]=="comparatively_selected":
            if row["translation_review_status"]!="corrected":
                raise ValueError("Historical anchor not selected")
            ledger[item["id"]]={**item,"source_text":row["source_text"],
                "primary_english":row["machine_translated_text"],
                "terms":row.get("translation_review_discourse_terms",[])}
    aliases,targets,members=ex.comparison_ownership(original,base["schema"])
    indices=[all_ids.index(r["utterance_id"]) for r in targets]
    if indices!=list(range(indices[0],indices[-1]+1)):
        raise ValueError("Noncontiguous fixed overlay targets")
    result=pr.freeze_context(original["recording_context"],ledger,all_ids,indices[0],indices[-1]+1,160000)
    case={"kind":"historical_overlay","recording":name,"aliases":aliases,"members":members,
          "static_request":base,"prior_full_overlay_request":prior_request,
          "prior_full_overlay_wire":prior_wire,"prior_receipts":receipt,"selective_snapshot":result}
    if result["projection"] is None:
        return {**case,"arms":{},"status":"no_relevant_prior_contrast"}
    request={k:deepcopy(base[k]) for k in ("messages","schema")}
    original["recording_context"]=pr.apply_snapshot(original["recording_context"],result,
        ledger,all_ids,indices[0],indices[-1]+1,160000)
    request["messages"][-1]["content"]=encode(original)
    request["messages"][0]["content"]+=pr.CONTEXT_GUIDANCE
    return {**case,"arms":{"selective":request}}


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
                raise ValueError("Predeclared cohort crosses pair")
            if not members&selected and cu.is_review_passage(candidate[group[0]].get("translation_unit_candidate")):
                for i in group:
                    candidate[i].pop("translation_unit_candidate")
    cu.groups(candidate)
    if not any(cu.is_review_passage(r.get("translation_unit_candidate")) for r in candidate):
        raise ValueError("No predeclared review-only pairs")
    return {"source_contract":source,"primary_rows":rows,"candidate_rows":candidate,
            "historical_review":data["historical_review"],"target_ids":ids,"exposure":"development_exposed"}


def freeze(args):
    verify(args.archive,ARCHIVE_SHA)
    with tarfile.open(args.archive,"r:gz") as t:
        raw=member(t,"frozen.json")
        if hashlib.sha256(raw).hexdigest()!=FREEZE_SHA:
            raise ValueError("Wrong preceding freeze")
        old=json.loads(raw)
        if old["source_commit"]!=OLD_HEAD or old["schema"]!="nemovox-progressive-qualification/v1":
            raise ValueError("Wrong preceding experiment")
        repaired=[repaired_case(t,old,i,label) for i in (4,5)
                  for label in ("interleaved-assessed","centered-assessed")]
        fixed=[fixed_allocation(old,i) for i in (0,1)]
        overlays=[historical_overlay(t,old,n) for n in NATURAL]
    items={n:prepare_item(old["items"][n],ranges) for n,ranges in NATURAL.items()}
    contamination=contamination_case(items["dotsr"]["historical_review"])
    frozen={"schema":SCHEMA,"source_commit":args.expected_commit,"archive_sha256":ARCHIVE_SHA,
            "previous_freeze_sha256":FREEZE_SHA,"repaired":repaired,"fixed":fixed,
            "overlays":overlays,"items":items,"contamination":contamination}
    for case in [*repaired,*fixed,*overlays,contamination]:
        for req in case["arms"].values():
            ex.preflight_schema(req["schema"])
    dump(args.output,frozen)
    print(json.dumps({"freeze_sha256":sha(args.output),"repaired_calls":len(repaired),
        "fixed_calls":len(fixed),"selective_overlay_calls":sum(bool(c["arms"]) for c in overlays),
        "contamination_calls":2,"natural_arms":6}))


def run(args):
    verify(args.frozen,args.freeze_sha256)
    frozen=read(args.frozen)
    if frozen["schema"]!=SCHEMA or frozen["source_commit"]!=args.expected_commit:
        raise ValueError("Wrong sealed experiment identity")
    resource=load_model_resources(args.model_resources).resolve("translation_review",resource_name=args.review_resource)
    glossary=load_glossary(args.glossary)
    configs={k:settings(item,resource,glossary) for k,item in frozen["items"].items()}
    cfg=configs["dotsr"]
    if any(c.max_tokens!=8192 or c.thinking_budget!=2048 or c.reasoning_effort!="xhigh"
           or c.model!=cfg.model for c in configs.values()):
        raise ValueError("Unexpected actual retained review configuration")
    out=Path(args.output)
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    results=[]
    def attempt(path,fn,**identity):
        try:
            result=fn()
        except ResourceLifecycleError:
            dump(out/f"outcome-{len(results)+1:02d}.json",{**identity,"resource_blocked":True})
            raise
        except (OSError,ValueError,TypeError,KeyError,IndexError,AssertionError,httpx.HTTPError) as exc:
            path.mkdir(mode=0o700,parents=True,exist_ok=True)
            dump(path/"error.json",{"type":type(exc).__name__,"message":str(exc)[:500]})
            result={"structural_pass":False,"error":type(exc).__name__}
        result={**identity,**result}
        results.append(result)
        dump(out/f"outcome-{len(results):02d}.json",result)
        return result
    with managed_text_client(ModelLifecycle(),resource,timeout_s=600.,
            reasoning_effort=cfg.reasoning_effort,wire_protocol="ninfer_messages") as client:
        for phase in ("repaired","fixed","overlays"):
            for i,case in enumerate(frozen[phase]):
                if not case["arms"]:
                    result={"phase":phase,"case":i,"structural_pass":True,"status":case["status"]}
                    results.append(result)
                    dump(out/f"outcome-{len(results):02d}.json",result)
                    continue
                label,=case["arms"]
                path=out/f"{phase}-{i:02d}"
                attempt(path,lambda:fixed_arm(client,case,label,cfg,path),phase=phase,case=i,arm=label)
        case=frozen["contamination"]
        for label in ("static","contaminated"):
            path=out/f"contamination-{label}"
            attempt(path,lambda:fixed_arm(client,case,label,cfg,path),phase="contamination",arm=label)
        for name,item in frozen["items"].items():
            order=["baseline","pair_static","selective"] if name=="dotsr" else ["selective","pair_static","baseline"]
            results_by_arm={}
            for label in order:
                path=out/f"e2e-{name}-{label}"
                results_by_arm[label]=attempt(path,lambda:arm(client,item,configs[name],glossary,path,label),
                                             phase="natural",case=name,arm=label)
            if all(results_by_arm.get(l,{}).get("structural_pass") for l in ("pair_static","selective")):
                path=out/f"pair-{name}"
                def prove():
                    proof=verify_pair(out/f"e2e-{name}-pair_static",out/f"e2e-{name}-selective")
                    path.mkdir(mode=0o700)
                    dump(path/"proof.json",proof)
                    return {"structural_pass":True}
                attempt(path,prove,phase="context_isolation",case=name)
    verify(args.frozen,args.freeze_sha256)
    authenticate_source(args.expected_commit)
    dump(out/"outcomes.json",{"outcomes":results,"production_admission":False})
    if not all(r["structural_pass"] for r in results):
        raise SystemExit(1)


def fresh_freeze(args):
    """All actual native occurrences, no output-based selection. Compare
    same primary and source against accepted static #52 after ordinary CLI.
    The actual CLI job was predeclared by input content hash before inference.
    """
    root=Path(args.job)
    source=read(root/"refined.contract.json")
    translated=read(root/"translated.contract.json")
    if (source["source"]["content_sha256"]!=args.media_sha256 or
            translated["source"]["content_sha256"]!=args.media_sha256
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
          "target_ids":[cu.uid(r) for r in rows],"exposure":"operator_predeclared_distinct_recording"}
    dump(args.output,{"schema":SCHEMA+"/fresh","source_commit":args.expected_commit,
        "media_sha256":args.media_sha256,"candidate_contract_sha256":sha(root/"translated.contract.json"),
        "item":item})
    print(json.dumps({"freeze_sha256":sha(args.output),"occurrences":len(rows)}))


def fresh_control(args):
    verify(args.frozen,args.freeze_sha256)
    data=read(args.frozen)
    if data["schema"]!=SCHEMA+"/fresh" or data["source_commit"]!=args.expected_commit:
        raise ValueError("Wrong fresh control freeze")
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


def capture_cli(args):
    """Invoke the actual public CLI with unchanged arguments, capture native
    request entities; no headers/credentials. Host owns actual worker calls.
    """
    from nvidia_transcribe.cli import main as cli_main
    out=Path(args.output)
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    if not args.cli_args or args.cli_args[0]!="--":
        raise ValueError("Expected -- followed by ordinary CLI argv")
    wire=[]
    try:
        with capture(wire):
            result=cli_main(args.cli_args[1:])
        dump(out/"exit.json",{"exit":result})
    finally:
        dump(out/"wire.json",wire)
    if result:
        raise SystemExit(result)


def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="mode",required=True)
    for name,fields in (("freeze",("archive","output")),("run",("frozen","freeze-sha256","model-resources","output")),
                        ("fresh-freeze",("job","media-sha256","output")),
                        ("fresh-control",("frozen","freeze-sha256","model-resources","output")),
                        ("inspect-job",("job","output")),("capture-cli",("output",))):
        cmd=sub.add_parser(name)
        cmd.add_argument("--expected-commit",required=True)
        for field in fields:
            cmd.add_argument("--"+field,required=True)
        if name in ("run","fresh-control"):
            cmd.add_argument("--review-resource")
            cmd.add_argument("--glossary")
        if name=="capture-cli":
            cmd.add_argument("cli_args",nargs=argparse.REMAINDER)
    args=p.parse_args()
    authenticate_source(args.expected_commit)
    {"freeze":freeze,"run":run,"fresh-freeze":fresh_freeze,"fresh-control":fresh_control,
     "inspect-job":inspect_job,"capture-cli":capture_cli}[args.mode](args)


if __name__=="__main__":
    main()

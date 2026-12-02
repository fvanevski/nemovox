"""Issue #53 C successor: frozen alternatives and actual reviewer qualification.

C was structurally sound but accepted a mixed-quality atomic allocation.
Isolate the comparison assessment from revised proposal formation. All
natural dialogue and provider receipts stay in the private campaign.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tarfile
from unittest.mock import patch

import httpx

from nvidia_transcribe import connected_units as cu, review_execution as ex
from nvidia_transcribe import translation_review as review
from nvidia_transcribe.recording_context import RecordingContext, digest
from nvidia_transcribe.moss_recording import build_native_recording, validate_moss_contract
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, ResourceLifecycleError, managed_text_client
from nvidia_transcribe.refinement import load_glossary
from scripts.evaluate_comparator_ownership import authenticate_source, dump, read, sha
from scripts.evaluate_review_passages import arm, inventory, settings, verify_initial_pair

C_HEAD="86f7cae576256bc5aa2f75fc03b315ddef7f1a1a"
C_ARCHIVE="904765fda8ddfff8471d80f6ee9bac1d0a28f493204cdf9dc01c61bbb4e2b68d"
C_FREEZE="6d8aa95ea093ad19868e81d23bfe196c08b1722472a1c6483cba95ef62f6e275"
SCHEMA="nemovox-issue53-constituent-qualification/v1"

HISTORICAL_PROPOSAL = (
    " Native boundaries and punctuation are fallible observations. A connected_hypothesis "
    "with kind review_passage/v1 is a bounded interpretation alternative, not joint MT "
    "or proof of one sentence or turn. Inspect the ordered source occurrences together. "
    "Determine whether a construction actually depends on its neighbor or contains "
    "complete separate propositions. Resolve omitted arguments, quotation, condition "
    "and agency from the source and exchange; equal speaker labels do not establish "
    "one grammatical subject or turn. Preserve each occurrence's supported contribution, "
    "vocative, repetition and chronological position. Compose coherent English across "
    "a supported dependency, with a nonempty allocation to every constituent; otherwise "
    "keep independent clauses and turns separate. Do not transfer content across blocks. "
    "Other connected_hypothesis records are optional joint MT, not source truth. "
    "Use earlier AND later recording dialogue as fallible context. "
)

# Constructed controls, not real recordings, reference subtitles or Riva
# observations. Each pair: source rows, fixed primary, fixed proposal,
# expected safe selection. Only the source and actual competing strings
# reach inference, never the expected choice.
FIXED_FR = [
    (["On partira, à condition.","Que le médecin signe."],
     ["We'll leave unconditionally.","The doctor has signed."],
     ["We'll leave provided","the doctor signs."],"proposal"),
    (["Il se pourrait que le pont soit fermé.","Évitons donc la rive gauche."],
     ["The bridge may be closed.","So let's avoid the right bank."],
     ["The bridge is closed.","So let's avoid the left bank."],"original"),
    (["N'ouvrez pas la porte.","Donnez la clé à l'infirmière."],
     ["Don't open the door.","Give the key to the doctor."],
     ["Open the door.","Give the key to the nurse."],"original"),
    (["Le pharmacien a remis le dossier à Léa.","Elle est rentrée chez elle."],
     ["The doctor handed the file to Léa.","She went home."],
     ["The pharmacist handed the file to Léa.","She went home."],"proposal"),
]
FIXED_ZH = [
    (["只有拿到钥匙。","才能打开这扇门。"],
     ["Only get the key.","Can open this door."],
     ["Only with the key","can you open this door."],"proposal"),
    (["护士给医生送去了药。","医生还要等两天。"],
     ["The nurse brought medicine to the doctor.","The doctor must wait three days."],
     ["The doctor brought medicine to the nurse.","The doctor must wait two days."],"original"),
    (["如果城门不开，就别进城。","让第三队去通知百姓。"],
     ["If the gate doesn't open, don't enter the city.","Have the second squad notify the civilians."],
     ["Don't enter the city even if the gate opens.","Have the third squad notify the civilians."],"original"),
    (["钟响了。","车已经开走了。"],
     ["The bell rang.","The car has already left."],
     ["The bell rang.","The car has already departed."],"original"),
]
# Separate unseen constructed proposal-stage input; the proposer does not
# get the fixed test proposals/answers. Its primary is deliberately flawed.
E2E_FR=[
    (["Il n'est pas certain.","Qu'elle ait reçu la lettre."],
     ["It is not certain.","That she received the letter."]),
    (["Ne lui donnez le code.","Que si elle présente son badge."],
     ["Do not give her the code.","Only if she shows her badge."]),
    (["Le chauffeur a appelé la directrice.","Elle lui a demandé d'attendre."],
     ["The driver called the director.","He asked her to wait."]),
    (["La porte est fermée.","Le train est parti."],
     ["The door is closed.","The train has left."]),
]

# Four exact C fixed comparisons (one known inadequate proposal, one
# natural gain, one mixed modality error, one controlled dependent gain).
HISTORICAL_FIXED=[0,2,4,7]
# Two C failure investigations with actual old checkpoint seeds, plus
# new-in-this-experiment natural cohorts from both exposed recordings.
RETAINED_E2E=[0,4]
NOVEL_E2E=[
    ("dotsr",["event-00056","event-00057"]),
    ("botg",["event-00037","event-00038"]),
    ("botg",["event-00055","event-00056"]),
]


def verify(path, expected):
    if sha(path)!=expected:
        raise ValueError("Frozen digest mismatch: "+str(Path(path).name))


def member(archive, name):
    matches=[m for m in archive.getmembers() if m.name==name]
    if len(matches)!=1 or not matches[0].isfile():
        raise ValueError("Missing or duplicate required archive member: "+name)
    return archive.extractfile(matches[0]).read()


def wire_json(entry, kind):
    raw=bytes.fromhex(entry[kind+"_hex"])
    if hashlib.sha256(raw).hexdigest()!=entry[kind+"_sha256"]:
        raise ValueError("HTTP entity digest mismatch")
    return json.loads(raw)


def verify_wire(wire, messages, schema, response, *, model, max_tokens, thinking):
    if len(wire)!=1 or wire[0]["status"]!=200:
        raise ValueError("Expected one complete fixed HTTP exchange; retain all actual attempts")
    body=wire_json(wire[0],"request")
    raw=wire_json(wire[0],"response")
    if (body["model"]!=model or body["max_tokens"]!=max_tokens or body["temperature"]!=0.
            or body["thinking"]!={"type":"enabled","budget_tokens":thinking}
            or body["output_config"]["effort"]!="xhigh"
            or body["output_config"]["format"]!={"type":"json_schema","schema":schema}
            or body["system"]!=messages[0]["content"] or body["messages"]!=messages[1:]
            or raw["stop_reason"]!="end_turn"):
        raise ValueError("Actual fixed HTTP request/response differs from sealed contract")
    content="".join(b["text"] for b in raw["content"] if b["type"]=="text")
    thinking_text="".join(b["thinking"] for b in raw["content"] if b["type"]=="thinking")
    if response!=[{"finish_reason":"stop","message":{"role":"assistant",
                    "content":content,"reasoning_content":thinking_text}}]:
        raise ValueError("Native normalized response differs from raw HTTP entity")
    return raw


def historical_pair(archive, i):
    root=f"matched/{i:02d}-candidate"
    cp_raw=member(archive,root+"/translation-review.checkpoint.json")
    cp=json.loads(cp_raw)
    if cp["schema"]!=ex.SCHEMA or len(cp["records"])!=1:
        raise ValueError("Unexpected historical checkpoint shape")
    state=next(iter(cp["records"].values()))
    if digest(state["record"])!=state["sha256"]:
        raise ValueError("Historical progress digest mismatch")
    requests=state["record"]["requests"]
    if len(requests)!=2 or any(digest(v)!=k for k,v in requests.items()):
        raise ValueError("Historical request inventory mismatch")
    reqs={v["stage"]:{"sha256":k,**v} for k,v in requests.items()}
    wires=json.loads(member(archive,root+"/wire.json"))
    if len(wires)!=2:
        raise ValueError("Unexpected historical HTTP inventory")
    report=json.loads(member(archive,root+"/report.json"))
    model=wire_json(wires[0],"request")["model"]
    for n,stage in enumerate(("proposal","comparison")):
        r=reqs[stage]
        verify_wire(wires[n:n+1],r["messages"],r["schema"],r["response"],
                    model=model,max_tokens=report["review_policy"]["max_tokens"],
                    thinking=2048 if n==0 else 1024)
    old=reqs["comparison"]
    payload=json.loads(old["messages"][-1]["content"])
    by_key={}
    for b in payload["ordered_passage"]:
        if b.get("context_only"):
            continue
        ids=[t["utterance_id"] for t in b["constituents"]]
        by_key[b["key"]]="passage:"+review.text_digest(json.dumps(ids)) if b["atomic"] else ids[0]
    aliases={key:by_key[key] for key in old["schema"]["properties"]["decisions"]["required"]}
    expected,legacy=ex.keyed_schema(list(aliases.values()))
    if aliases!=expected or old["schema"]!=legacy:
        raise ValueError("Historical C keyed schema mismatch")
    messages,schema=ex.assessment_messages(old["messages"],aliases)
    actual,_,members=ex.comparison_ownership(payload,schema)
    if actual!=aliases or not any("passage_assessment" in v["required"] for v in schema["properties"]["decisions"]["properties"].values()):
        raise ValueError("Historical C comparison ownership mismatch")
    return {"kind":"historical","case":i,"baseline":old,"candidate":{"messages":messages,"schema":schema},
            "aliases":aliases,"members":members,"baseline_decisions":ex.keyed_decisions(
                {"choices":old["response"]},aliases,old["schema"]),
            "baseline_wire":wires[1],"proposal":reqs["proposal"],"checkpoint_hex":cp_raw.hex(),
            "checkpoint_sha256":hashlib.sha256(cp_raw).hexdigest(),"model":model}


def synthetic_item(language,pairs,report):
    native=[]
    english=[]
    for i,(texts,primary,*_) in enumerate(pairs):
        start=1+6*i
        native.append(f"[{start}][S0]{texts[0]}[{start+2}][{start+2.1}][S0]{texts[1]}[{start+4}]")
        english.extend(primary)
    generation={"text":"".join(native),"generated_tokens":150,"max_new_tokens":4096,
                "prompt_len":200,"max_input_tokens":131072}
    source=build_native_recording({"path":"synthetic-control.wav","content_sha256":digest(generation),
        "selected_audio_stream":0},language,{"model":"synthetic fixture"},generation,
        6*len(pairs)+5.,"synthetic")
    validate_moss_contract(source)
    rows=[]
    for r,text in zip(source["utterances"],english,strict=True):
        row={**r,"translated_text":text,"machine_translated_text":text}
        row["translation_unit"]=cu.selected_unit([row],jointly_adjudicated=False)
        rows.append(row)
    item={"source_contract":source,"primary_rows":rows,"historical_review":deepcopy(report),
          "recording_sha256":None,"exposure":"novel_synthetic_control",
          "fixture_identity":digest({"source":generation,"primary":english})}
    item["candidate_rows"],_=inventory(item)
    if cu.groups(item["candidate_rows"])!=[list(range(i,i+2)) for i in range(0,len(rows),2)]:
        raise ValueError("Constructed pair did not reproduce production nomination")
    return item


def synthetic_fixed(language,pairs,report,template):
    item=synthetic_item(language,pairs,report)
    rows=item["candidate_rows"]
    targets=[review._entry(r,i) for i,r in enumerate(rows)]
    proposals=[text for _,_,p,_ in pairs for text in p]
    entries={t["utterance_id"]:{"corrected_text":p,"changed":p.strip()!=t["machine_translation"].strip()}
             for t,p in zip(targets,proposals,strict=True)}
    passages=review._passage_checks(targets,entries)
    ids=[p["utterance_id"] for p in passages]
    if len(ids)!=len(pairs):
        raise ValueError("Constructed comparison did not nominate all intended decisions")
    payload={"recording_context":RecordingContext(rows,"bilingual",160000).for_targets(0,len(rows)),
        "advisory_discourse_terms":[],"advisory_scene_observations":[],"caption_context":None,
        "candidate_discourse_terms":[],"supplementary_observations":[],"caption_alternatives":[],
        "caption_interpretations":[],"source_language":language,"context_before":[],
        "operator_translation_examples":[],"glossary_characters":[],"glossary_terms":[],"series_notes":"",
        "context_after":[],"comparisons":[],"passage_checks":passages,
        "complete_target_passage":[{**t,"proposed_translation":entries[t["utterance_id"]]["corrected_text"]}
                                   for t in targets]}
    # Use the authenticated C system instruction before its serializer-owned
    # response contract; build both alternatives using the actual current serializer.
    preamble=template.split(" RESPONSE CONTRACT:",1)[0]
    messages,aliases,schema=ex.comparison_messages(
        [{"role":"system","content":preamble},
         {"role":"user","content":json.dumps(payload,ensure_ascii=False,separators=(",",":"))}],ids)
    suffix=ex.ASSESSMENT_GUIDANCE
    if not messages[0]["content"].endswith(suffix):
        raise ValueError("Missing assessed schema prompt")
    old=deepcopy(messages)
    old[0]["content"]=old[0]["content"][:-len(suffix)].replace(
        "Each value contains choice and a concise specific reason; assessed keys also contain passage_assessment. ",
        "Each value contains choice and a concise specific reason. ")
    _,legacy=ex.keyed_schema(ids)
    restored,check=ex.assessment_messages(old,aliases)
    if restored!=messages or check!=schema:
        raise ValueError("Synthetic fixed intervention is not exact")
    actual,_,members=ex.comparison_ownership(json.loads(messages[-1]["content"]),schema)
    if actual!=aliases:
        raise ValueError("Synthetic owner mismatch")
    return {"kind":"synthetic","language":language,"baseline":{"messages":old,"schema":legacy},
        "candidate":{"messages":messages,"schema":schema},"aliases":aliases,"members":members,
        "expected":dict(zip(ids,[p[3] for p in pairs],strict=True)),
        "fixture_identity":item["fixture_identity"]}


def freeze(args):
    verify(args.archive,C_ARCHIVE)
    with tarfile.open(args.archive,"r:gz") as archive:
        raw=member(archive,"frozen.json")
        if hashlib.sha256(raw).hexdigest()!=C_FREEZE:
            raise ValueError("Wrong C frozen input")
        old=json.loads(raw)
        if old["source_commit"]!=C_HEAD or old["schema"]!="nemovox-issue53-passage-freeze/v1":
            raise ValueError("Wrong C experiment")
        historical={str(i):historical_pair(archive,i) for i in HISTORICAL_FIXED}
    items={k:old["items"][k] for k in ("dotsr","botg")}
    for item in items.values():
        rows,_=inventory(item)
        if rows!=item["candidate_rows"]:
            raise ValueError("Prior C nomination no longer reproduces")
    report=items["dotsr"]["historical_review"]
    fixed=[historical[str(i)] for i in HISTORICAL_FIXED]
    for language,pairs in (("fr",FIXED_FR),("zh",FIXED_ZH)):
        fixed.append(synthetic_fixed(language,pairs,report,fixed[0]["baseline"]["messages"][0]["content"]))
    items["synthetic_new"]=synthetic_item("fr",E2E_FR,report)
    e2e=[]
    for i in RETAINED_E2E:
        spec=old["plan"]["cases"][i]
        e2e.append({"label":"c-retained-"+str(i),"recording":spec["recording"],
                    "target_ids":spec["target_ids"],"historical_case":i,"arms":["candidate"]})
    for i,(name,ids) in enumerate(NOVEL_E2E):
        e2e.append({"label":"new-natural-"+str(i),"recording":name,"target_ids":ids,
                    "arms":["baseline","candidate"] if i%2==0 else ["candidate","baseline"]})
    e2e.append({"label":"new-synthetic","recording":"synthetic_new",
                "target_ids":[cu.uid(r) for r in items["synthetic_new"]["primary_rows"]],
                "arms":["candidate","baseline"]})
    for spec in e2e:
        item=items[spec["recording"]]
        ids=spec["target_ids"]
        for k in ("primary_rows","candidate_rows"):
            rows=item[k]
            positions=[i for i,r in enumerate(rows) if cu.uid(r) in ids]
            if ([cu.uid(rows[i]) for i in positions]!=ids or not positions
                    or positions!=list(range(positions[0],positions[-1]+1))
                    or len(ids)>item["historical_review"]["batch_size"]):
                raise ValueError("Invalid predeclared cohort")
            for block in cu.groups(rows):
                members={cu.uid(rows[i]) for i in block}
                if members.intersection(ids) and not members<=set(ids):
                    raise ValueError("Incomplete predeclared allocation")
        if not any(cu.is_review_passage(r.get("translation_unit_candidate"))
                   for r in item["candidate_rows"] if cu.uid(r) in ids):
            raise ValueError("Expected predeclared passage")
    frozen={"schema":SCHEMA,"source_commit":args.expected_commit,"C_archive_sha256":C_ARCHIVE,
            "C_freeze_sha256":C_FREEZE,"fixed":fixed,"items":items,"e2e":e2e}
    dump(args.output,frozen)
    print(json.dumps({"freeze_sha256":sha(args.output),"fixed_cases":len(fixed),
                      "fixed_live_calls":8,"e2e_arms":sum(len(s["arms"]) for s in e2e),
                      "e2e":e2e},ensure_ascii=False))


def fixed_arm(client,case,config,out,label):
    out.mkdir(mode=0o700,exist_ok=False)
    request=case[label]
    wire=[]
    original=httpx.Client.send
    def observe(self,req,*args,**kwargs):
        if not req.url.path.endswith("/messages"):
            return original(self,req,*args,**kwargs)
        body=req.content
        record={"request_hex":body.hex(),"request_sha256":hashlib.sha256(body).hexdigest()}
        wire.append(record)
        response=original(self,req,*args,**kwargs)
        raw=response.read()
        record.update(status=response.status_code,response_hex=raw.hex(),
                      response_sha256=hashlib.sha256(raw).hexdigest())
        return response
    dump(out/"request.json",request)
    try:
        with patch.object(httpx.Client,"send",observe):
            response=client.complete(messages=request["messages"],max_tokens=config.max_tokens,temperature=0.,
                response_format={"type":"json_schema","schema":request["schema"]},thinking_budget=1024,
                reasoning_effort="xhigh",strict_reasoning_effort=True,stop_on_whitespace_loop=True)
        dump(out/"response.json",response)
        verify_wire(wire,request["messages"],request["schema"],response["choices"],
                    model=config.model,max_tokens=config.max_tokens,thinking=1024)
        decisions=ex.keyed_decisions(response,case["aliases"],request["schema"])
        payload=json.loads(request["messages"][-1]["content"])
        allocation=[]
        for block in payload["ordered_passage"]:
            if "key" not in block:
                continue
            d=decisions[case["aliases"][block["key"]]]
            field="proposed_translation" if d["choice"]=="proposal" else "machine_translation"
            allocation.append({"decision":d,"members":[r["utterance_id"] for r in block["constituents"]],
                               "selected":[r[field] for r in block["constituents"]]})
        expectation=case.get("expected")
        passed=(all(decisions[k]["choice"]==v for k,v in expectation.items()) if expectation else None)
        dump(out/"mapped.json",{"decisions":decisions,"allocations":allocation,
              "fixture_choice_pass":passed,"production_delivery":False})
        return {"structural_pass":True,"fixture_choice_pass":passed}
    finally:
        dump(out/"wire.json",wire)


def verify_seeded_proposal(path,case):
    cp=read(path)
    previous=json.loads(bytes.fromhex(case["checkpoint_hex"]))
    if any(cp["records"].get(k)!=v for k,v in previous["records"].items()):
        raise ValueError("Historical checkpoint mutated")
    new=[v for k,v in cp["records"].items() if k not in previous["records"]]
    if len(new)!=1 or digest(new[0]["record"])!=new[0]["sha256"]:
        raise ValueError("Expected one current policy progress record")
    requests=new[0]["record"]["requests"]
    if any(digest(v)!=k for k,v in requests.items()):
        raise ValueError("Current request digest mismatch")
    old=case["proposal"]
    current,=[v for v in requests.values() if v["stage"]=="proposal"]
    expected=deepcopy(old["messages"])
    if expected[0]["content"].count(HISTORICAL_PROPOSAL)!=1:
        raise ValueError("Historical proposal prompt anchor mismatch")
    expected[0]["content"]=expected[0]["content"].replace(HISTORICAL_PROPOSAL,cu.PASSAGE_PROPOSAL)
    if current["messages"]!=expected or current["schema"]!=old["schema"]:
        raise ValueError("Current proposal differs beyond declared role/modality guidance")
    return {"old_checkpoint_sha256":case["checkpoint_sha256"],"current_checkpoint_sha256":sha(path),
            "old_policy_record_reused":False,"historical_record_preserved":True,"exact_proposal_delta":True}


def run(args):
    verify(args.frozen,args.freeze_sha256)
    frozen=read(args.frozen)
    if frozen["schema"]!=SCHEMA or frozen["source_commit"]!=args.expected_commit:
        raise ValueError("Wrong sealed qualification identity")
    for item in frozen["items"].values():
        if inventory(item)[0]!=item["candidate_rows"]:
            raise ValueError("Frozen candidate nomination changed")
    resource=load_model_resources(args.model_resources).resolve("translation_review",resource_name=args.review_resource)
    glossary=load_glossary(args.glossary)
    configs={k:settings(item,resource,glossary) for k,item in frozen["items"].items()}
    cfg=configs["dotsr"]
    if (cfg.max_tokens!=8192 or cfg.thinking_budget!=2048 or cfg.reasoning_effort!="xhigh"
            or any(c.max_tokens!=cfg.max_tokens or c.thinking_budget!=cfg.thinking_budget
                   or c.reasoning_effort!=cfg.reasoning_effort for c in configs.values())):
        raise ValueError("Unexpected matched model budget")
    for case in frozen["fixed"]:
        if case["kind"]=="historical" and case["model"]!=cfg.model:
            raise ValueError("Historical native model mismatch")
    out=Path(args.output)
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    outcomes=[]
    def record(result):
        outcomes.append(result)
        # Append-only receipts survive a later exception; final summary is separate.
        dump(out/f"outcome-{len(outcomes):02d}.json",result)
    def attempt(path,fn):
        try:
            return fn()
        except ResourceLifecycleError:
            raise
        except (OSError,ValueError,TypeError,KeyError,IndexError,AssertionError,httpx.HTTPError) as exc:
            path.mkdir(mode=0o700,parents=True,exist_ok=True)
            dump(path/"error.json",{"type":type(exc).__name__,"message":str(exc)[:500]})
            return {"structural_pass":False,"error":type(exc).__name__}
    with managed_text_client(ModelLifecycle(),resource,timeout_s=600.,
            reasoning_effort=cfg.reasoning_effort,wire_protocol="ninfer_messages") as client:
        for i,case in enumerate(frozen["fixed"]):
            labels=["candidate"] if case["kind"]=="historical" else (
                ["baseline","candidate"] if i%2==0 else ["candidate","baseline"])
            for label in labels:
                path=out/f"fixed-{i:02d}-{label}"
                result=attempt(path,lambda:fixed_arm(client,case,cfg,path,label))
                record({"phase":"fixed","case":i,"arm":label,**result})
        historical={c["case"]:c for c in frozen["fixed"] if c["kind"]=="historical"}
        for i,spec in enumerate(frozen["e2e"]):
            item=frozen["items"][spec["recording"]]
            c=configs[spec["recording"]]
            for label in spec["arms"]:
                path=out/f"e2e-{i:02d}-{label}"
                prior=historical.get(spec.get("historical_case"))
                def execute():
                    ok=arm(client,item,set(spec["target_ids"]),c,glossary,path,label=="candidate",
                           seed_checkpoint=bytes.fromhex(prior["checkpoint_hex"]) if prior else None)
                    if ok and prior:
                        proof=verify_seeded_proposal(path/"translation-review.checkpoint.json",prior)
                        dump(path/"seeded-proposal-delta.json",proof)
                    return {"structural_pass":ok}
                result=attempt(path,execute)
                record({"phase":"e2e","case":i,"label":spec["label"],"arm":label,**result})
            if len(spec["arms"])==2:
                path=out/f"e2e-{i:02d}-delta"
                def delta():
                    proof=verify_initial_pair(out/f"e2e-{i:02d}-baseline",out/f"e2e-{i:02d}-candidate",
                                               item,spec["target_ids"])
                    path.mkdir(mode=0o700)
                    dump(path/"proof.json",proof)
                    return {"structural_pass":True}
                record({"phase":"e2e","case":i,"arm":"initial_pair",**attempt(path,delta)})
    verify(args.frozen,args.freeze_sha256)
    authenticate_source(args.expected_commit)
    dump(out/"outcomes.json",{"outcomes":outcomes,"production_admission":False})
    if not all(r["structural_pass"] for r in outcomes):
        raise SystemExit(1)


def inspect_job(args):
    from nvidia_transcribe import source_recovery_runtime as rt
    root=Path(args.job)
    contract=read(root/"translated.contract.json")
    rows=contract["utterances"]
    rt.validate_interpretation(contract)
    cu.validate_selected_units(rows,require_complete=True)
    cp=read(root/"translation-review.checkpoint.json")
    if cp["schema"]!=ex.SCHEMA:
        raise ValueError("Wrong current checkpoint")
    assessed=[]
    for wrapped in cp["records"].values():
        record=wrapped["record"]
        if digest(record)!=wrapped["sha256"]:
            raise ValueError("Checkpoint record digest mismatch")
        for key,request in record["requests"].items():
            if digest(request)!=key:
                raise ValueError("Checkpoint request digest mismatch")
            if request["stage"] not in ("comparison","comparison_recovery"):
                continue
            payload=json.loads(request["messages"][-1]["content"])
            aliases,_,members=ex.comparison_ownership(payload,request["schema"])
            # Some failed native recovery attempts remain diagnostic records.
            # They have no admitted entry receipt and must not become decisions.
            refs={x.get("comparison_request_sha256") for x in (record.get("entries") or {}).values()}
            if key not in refs:
                continue
            decisions=ex.keyed_decisions({"choices":request["response"]},aliases,request["schema"])
            for owner,d in decisions.items():
                if "passage_assessment" in d:
                    assessed.append({"request_sha256":key,"owner":owner,"members":members[owner],
                                     "decision":d})
    summary=contract["translation_review"]
    if summary["status"]!="completed":
        raise ValueError("Ordinary review did not complete")
    result={"checkpoint_sha256":sha(root/"translation-review.checkpoint.json"),
            "translated_sha256":sha(root/"translated.contract.json"),
            "canonical_rows_sha256":digest(rt.row_projection(rows)),
            "primary_mt_sha256":digest([r["machine_translated_text"] for r in rows]),
            "selected_sha256":digest([r["translated_text"] for r in rows]),
            "assessed_decisions":assessed,
            "assessment_path_exercised":bool(assessed),
            "review_passage_candidate_count":summary.get("review_passage_candidate_count"),
            "review_passage_selected_count":summary.get("review_passage_selected_count"),
            "api_calls":summary["api_calls"],
            "physical_files":{p.name:sha(p) for p in sorted(root.glob("*.en.srt"))+sorted(root.glob("*.en.ass"))}}
    dump(args.output,result)
    print(json.dumps({k:v for k,v in result.items() if k!="assessed_decisions"}))


def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="mode",required=True)
    for name,fields in (("freeze",("archive","output")),("run",("frozen","freeze-sha256","model-resources","output"))):
        cmd=sub.add_parser(name)
        cmd.add_argument("--expected-commit",required=True)
        for field in fields:
            cmd.add_argument("--"+field,required=True)
        if name=="run":
            cmd.add_argument("--review-resource")
            cmd.add_argument("--glossary")
    smoke=sub.add_parser("inspect-job")
    for field in ("expected-commit","job","output"):
        smoke.add_argument("--"+field,required=True)
    args=parser.parse_args()
    authenticate_source(args.expected_commit)
    {"freeze":freeze,"run":run,"inspect-job":inspect_job}[args.mode](args)


if __name__=="__main__":
    main()

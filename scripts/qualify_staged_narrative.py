"""Bounded #73 revision-2 research execution, not a production review route."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import time

from nvidia_transcribe import connected_units
from nvidia_transcribe.recording_context import digest, encode
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances
from scripts import staged_narrative_review as s, reference_qc as qc
from scripts.qualify_narrative_context import cost_receipt
from scripts.semantic_evidence import admit_source
from scripts.corpus_source_check import source_diagnostic

CAP=8192
BUDGET=1024
MAX_REQUESTS=34
RECORDINGS={
 "rec_04":("ja","5d2fc0564eaddfc58224b61b34794cb9a86ebf133d3f69597da307af3d584e04",308,1417.84),
 "rec_11":("zh","cf7fa8f758ab6e75ca8249bcd672826ea8fc359c5db0988e9d28e0c486ee02a0",425,1440.44),
 "rec_12":("zh","5a21d721d43401355c824ae3aff2d0ff681d7589218ca4bcc76d18dfcff7a",223,1236.32),
 "rec_13":("zh","ff34f364516c28637cbd5a26b33ab0e8a7d814925c8095bd390052101626bbcd",140,1485.68),
}


def source_rows(contract):
    # Keep current native source/MT/ownership evidence; discard previous
    # review text, dispositions, findings and reference/assessment fields.
    allowed=("id","utterance_id","source_text","speaker_id","global_speaker_id",
             "source_start","source_end","timestamp_provenance","machine_translated_text",
             "translation_unit_candidate","source_quality_status","source_caption_evidence",
             "source_semantic_resolution","semantic_context","review_source_uncertainty",
             "source_lineage","source_unit_ids")
    return [{**{k:deepcopy(r[k]) for k in allowed if k in r},
             "translated_text":r["machine_translated_text"]} for r in contract["utterances"]]


def plan(contract,alias,contract_sha,provenance_sha):
    s.require(alias in RECORDINGS,"Only predeclared exposed full episodes admitted")
    language,media,n,duration=RECORDINGS[alias]
    s.require(qc.is_sha(contract_sha) and qc.is_sha(provenance_sha),"Missing retained input provenance")
    s.require(contract.get("source_language")==language and
              contract["source"]["content_sha256"]==media,"Wrong recording/language identity")
    rows=source_rows(contract)
    s.require(len(rows)==n,"Retained full source occurrence denominator differs")
    view=s.project(rows,language,media)
    times=[r["end"] for r in view["rows"] if r["end"] is not None]
    s.require(times and max(times)>600 and max(times)<=duration+2,"Not full-duration native source")
    script=source_diagnostic("\n".join(r["source"] for r in view["rows"]),language)
    s.require(script["script_status"]=="compatible_script","Incompatible transcript script")
    s.source_view(view)
    windows=s.windows(view)
    s.require(len(windows)==2 and all(len(w)==6 for w in windows),"Two complete distributed windows required")
    return {"schema":s.SCHEMA,"scope":"exposed_historical_input_fresh_current_review",
            "alias":alias,"contract_sha256":contract_sha,"provenance_sha256":provenance_sha,
            "source_rows_sha256":digest(rows),"view":view,"windows":windows,
            "script_check":script,"quality_authority":"none_until_blinded_independent_assessment"}


class Caller:
    def __init__(self,client,root):
        self.client=client
        self.root=root
        self.receipts=[]
    def __call__(self,stage,prompt,payload,schema,budget=BUDGET):
        s.require(len(self.receipts)<MAX_REQUESTS,"Predeclared request cap")
        name=f"{len(self.receipts):03d}-{stage}"
        req={"messages":s.message(prompt,payload),"max_tokens":CAP,"temperature":0.,
             "response_format":{"type":"json_schema","schema":schema},
             "reasoning_effort":"xhigh","thinking_budget":budget,
             "strict_reasoning_effort":True,"stop_on_whitespace_loop":True}
        qc.write_new(self.root/(name+".intent.json"),req)
        started=time.monotonic()
        reply=self.client.complete(**req)
        elapsed=time.monotonic()-started
        qc.write_new(self.root/(name+".response.json"),reply)
        attempts=reply.get("_client_request_diagnostics",{}).get("completion_attempts",[])
        s.require(len(attempts)==1,"Unexpected physical request count")
        receipt={"stage":stage,"intent_sha256":digest(req),"response_sha256":digest(reply),
                 "wall_s":elapsed,"native":cost_receipt(attempts[0])}
        self.receipts.append(receipt)
        qc.write_new(self.root/(name+".receipt.json"),receipt)
        return reply


def baseline(resource,manager,root,rows,view,owners):
    ids={i for o in owners for i in s.ownermap(view)[o]}
    with managed_text_client(manager,resource,timeout_s=600.,reasoning_effort="xhigh",
                             wire_protocol="ninfer_messages") as client:
        fingerprint=client.execution_fingerprint
        cfg=TranslationReviewConfig(profile="balanced",wire_protocol="ninfer_messages",
            base_url=resource.endpoint,model=resource.model,resource_fingerprint=fingerprint,
            thinking_budget=2048,reasoning_effort="xhigh",max_tokens=CAP,
            max_evidence_requests_per_batch=0)
        out,report=review_translated_utterances(rows,source_language=view["language"],config=cfg,
             text_client=client,checkpoint_path=root/"baseline.checkpoint.json",resume=False,
             target_utterance_ids=ids)
    qc.write_new(root/"baseline.selected.json",out)
    qc.write_new(root/"baseline.report.json",report)
    s.require(report["status"]=="completed","Operational text-only comparator baseline incomplete")
    for old,new in zip(rows,out,strict=True):
        s.require(all(old.get(k)==new.get(k) for k in ("id","utterance_id","source_text",
            "source_start","source_end","speaker_id","global_speaker_id","machine_translated_text")),
            "Baseline mutated source/primary")
        if connected_units.uid(old) not in ids:
            s.require(old==new,"Baseline changed unowned row")
    return {connected_units.uid(r):r["translated_text"] for r in out},report,fingerprint


def execute(call,view,rows,windows,root,*,reverse_order=False):
    # Full catalog frozen before candidate generation. It never sees primary MT.
    raw=call("catalog",s.ARC_PROMPT,s.source_view(view),s.ARC_SCHEMA,budget=2048)
    catalog=s.parse_catalog(view,raw)
    qc.write_new(root/"catalog.json",catalog)
    qc.write_new(root/"catalog-metrics.json",s.catalog_metrics(view,catalog))
    pools={}
    for i,owners in enumerate(windows):
        raw=call(f"generate-{i}",s.GENERATOR,s.generator_payload(view,owners,rows),
                 s.candidate_schema(owners),budget=2048)
        pools.update(s.candidates(view,owners,raw))
    qc.write_new(root/"candidate-pools.json",pools)
    b,c={},{}
    for i,owners in enumerate(windows):
        groups={}
        for o in owners:
            if len(pools[o])>1:
                groups.setdefault(s.arc_for(catalog,o)["arc_id"],{})[o]=pools[o]
            else:
                for result in (b,c):
                    result[o]={"ranking":["original"],"vetoes":[],"reason":"No distinct correction",
                               "choice":"original","all_vetoed":False}
        for j,group in enumerate(groups.values()):
            # Hold batching, local evidence, candidate order, schema, controls
            # and prompt fixed; C adds exactly one primary arc. Alternate order
            # across actual groups and reverse first order for second recording.
            a=s.selector_payload(view,group)
            z=s.selector_payload(view,group,catalog)
            schema=s.selector_schema(group)
            s.require({k:v for k,v in z.items() if k!="arc"}==a,"Unmatched selector control")
            order=[("B",a,b),("C",z,c)]
            if (i+j+int(reverse_order))%2:
                order.reverse()
            for name,payload,dest in order:
                raw=call(f"{name}-{i}-{j}",s.SELECTOR,payload,schema)
                dest.update(s.rankings(group,raw))
    qc.write_new(root/"B-rankings.json",b)
    qc.write_new(root/"C-rankings.json",c)
    choices_b={o:x["choice"] for o,x in b.items()}
    choices_c={o:x["choice"] for o,x in c.items()}
    track_b=s.track(view,pools,choices_b)
    track_c=s.track(view,pools,choices_c)
    qc.write_new(root/"C-provisional.json",track_c)
    # Every smoothing call sees the same immutable provisional track. No
    # sequential cascading edits, retries or newly generated alternatives.
    d=deepcopy(choices_c)
    smooth={}
    for i,owners in enumerate(windows):
        group={o:pools[o] for o in owners if choices_c[o]!="original" and len(c[o]["ranking"])>1}
        if not group:
            continue
        payload=s.smoothing_payload(view,group,c,track_c)
        raw=call(f"smooth-{i}",s.SMOOTHER,payload,s.smoothing_schema(group,c))
        verdict=s.smooth_choices(view,group,c,track_c,raw)
        smooth.update(verdict)
        d.update({o:v["choice"] for o,v in verdict.items()})
    qc.write_new(root/"D-smoothing.json",smooth)
    track_d=s.track(view,pools,d)
    return {"catalog":catalog,"pools":pools,"rankings":{"B":b,"C":c},"choices":{"B":choices_b,"C":choices_c,"D":d},
            "tracks":{"B":track_b,"C":track_c,"D":track_d},"smoothing":smooth}


def blind_package(view,result,seal_sha):
    # Full owner-private source transcript supplied only to assessor, never
    # sent back into generation. Track labels and per-owner candidate labels
    # use independent deterministic permutations; mapping stays separate.
    mapping={}
    variants=[]
    for name,track in sorted(result["tracks"].items(),key=lambda p:digest([seal_sha,p[0]])):
        key=digest([seal_sha,"track",name])[:16]
        mapping[key]=name
        variants.append({"id":key,"english":[track[r["id"]] for r in view["rows"]]})
    cases=[]
    candidate_mapping={}
    for o,pool in result["pools"].items():
        choices=[]
        for c,text in sorted(pool.items(),key=lambda p:digest([seal_sha,o,p[0]])):
            key=digest([seal_sha,o,c])[:16]
            candidate_mapping[key]={"owner":o,"candidate":c}
            choices.append({"id":key,"allocation":text})
        cases.append({"owner":o,"members":s.ownermap(view)[o],"candidates":choices})
    questions={"seal_sha256":seal_sha,"source":s.source_view(view),"variants":variants,
               "candidate_cases":cases,
               "rubric":["comprehensibility","narrative_coherence","natural_english",
                         "reasonable_recoverable_meaning","clear_material_errors",
                         "introduced_continuity_defects"],
               "scale":["better","equivalent","worse","uncertain"],
               "instruction":"Assess track passages against source and actual neighboring cues, not perfect literal fidelity. "
               "Identify material gains/regressions and whether a better candidate was available. No model self-grading."}
    return questions,{"tracks":mapping,"candidates":candidate_mapping,"questions_sha256":digest(questions)}


def run(args,contract,frozen):
    root=Path(args.output_dir)
    root.mkdir(mode=0o700,parents=False,exist_ok=False)
    qc.write_new(root/"plan.json",frozen)
    rows=source_rows(contract)
    view=frozen["view"]
    windows=frozen["windows"]
    owners=[o for w in windows for o in w]
    res=load_model_resources(args.model_resources).resolve("translation_review")
    s.require(res.adapter=="ninfer_qwen4","Wrong native adapter")
    manager=ModelLifecycle()
    started=time.monotonic()
    a,report,fp=baseline(res,manager,root,rows,view,owners)
    with managed_text_client(manager,res,timeout_s=600.,reasoning_effort="xhigh",
                             wire_protocol="ninfer_messages") as client:
        s.require(client.execution_fingerprint==fp,"Runtime changed between arms")
        qc.write_new(root/"runtime.json",{"fingerprint":fp,"receipt":client.execution_receipt})
        client.bind_native_attempt_journal(root/"stages.checkpoint.json")
        call=Caller(client,root)
        result=execute(call,view,rows,windows,root,reverse_order=frozen["alias"]!="rec_04")
    result["tracks"]["A"]=a
    # Exact selected text arrays and all candidate/selection records sealed
    # after owned release. No rendering or production contract mutation.
    seal={"schema":s.SCHEMA,"scope":"research_selected_tracks_not_delivered_subtitles",
          "plan_sha256":digest(frozen),"runtime":fp,"result":result,
          "baseline_report_sha256":digest(report),
          "stage_receipts_sha256":digest(call.receipts)}
    qc.write_new(root/"seal.json",seal)
    seal_sha=digest(seal)
    questions,mapping=blind_package(view,result,seal_sha)
    qc.write_new(root/"assessment-questions.json",questions)
    qc.write_new(root/"assessment-mapping.json",mapping)
    stats={"scope":seal["scope"],"alias":frozen["alias"],"seal_sha256":seal_sha,
           "owners":len(owners),"nominated":sum(len(p)>1 for p in result["pools"].values()),
           "pool_sizes":dict(Counter(len(p) for p in result["pools"].values())),
           "B_vs_C_flips":sum(result["choices"]["B"][o]!=result["choices"]["C"][o] for o in owners),
           "C_vs_D_flips":sum(result["choices"]["C"][o]!=result["choices"]["D"][o] for o in owners),
           "smoothing_considered":len(result["smoothing"]),"arcs":len(result["catalog"]["arcs"]),
           "arc_metrics_sha256":digest(s.catalog_metrics(view,result["catalog"])),
           "candidate_pool_sha256":digest(result["pools"]),
           "tracks_sha256":{k:digest(v) for k,v in result["tracks"].items()},
           "native_baseline":[cost_receipt(r) for r in report["native_attempts"]],
           "native_stages":call.receipts,"elapsed_s":time.monotonic()-started,
           "quality_authority":"NOT_ESTABLISHED"}
    qc.write_new(root/"summary.json",stats)
    print(json.dumps({k:v for k,v in stats.items() if k not in ("native_baseline","native_stages")}))
    return 0


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    for name in ("prepare","run"):
        p=sub.add_parser(name)
        for arg in ("source-root","expected-commit","alias","contract","contract-sha256",
                    "provenance","provenance-sha256","plan"):
            p.add_argument("--"+arg,required=True)
        if name=="run":
            for arg in ("plan-sha256","model-resources","output-dir"):
                p.add_argument("--"+arg,required=True)
            p.add_argument("--confirm-live",action="store_true",required=True)
    a=parser.parse_args(argv)
    admit_source(a.source_root,a.expected_commit)
    for m in (s,qc):
        s.require(Path(m.__file__).resolve().is_relative_to(Path(a.source_root).resolve()),"Wrong import")
    s.require(qc.sha_file(a.contract)==a.contract_sha256 and qc.sha_file(a.provenance)==a.provenance_sha256,
              "Frozen input or provenance bytes changed")
    provenance=qc.read(a.provenance)
    s.require(provenance.get("alias")==a.alias and provenance.get("contract_sha256")==a.contract_sha256
              and provenance.get("source_origin")=="retained_native_transcript_and_primary_mt"
              and provenance.get("exposure")=="development_exposed"
              and qc.is_sha(provenance.get("retained_inventory_sha256")),"Missing exact input admission receipt")
    contract=qc.read(a.contract)
    frozen=plan(contract,a.alias,a.contract_sha256,a.provenance_sha256)
    if a.command=="prepare":
        qc.write_new(a.plan,frozen)
        print(json.dumps({"alias":a.alias,"plan_sha256":digest(frozen),"owners":sum(map(len,frozen["windows"]))}))
        return 0
    s.require(qc.read(a.plan)==frozen and digest(frozen)==a.plan_sha256,"Frozen plan changed")
    return run(a,contract,frozen)


if __name__=="__main__":
    raise SystemExit(main())

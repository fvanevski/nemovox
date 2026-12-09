"""Bounded #73 revision-2 research execution, not a production review route."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tarfile
import time

from nvidia_transcribe import connected_units
from nvidia_transcribe.recording_context import digest, encode
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig, StageInference
from nvidia_transcribe.ninfer_messages_client import wire_body, wire_bytes
from nvidia_transcribe.ninfer_native_contract import NInferAttemptJournal
from scripts import staged_narrative_review as s, reference_qc as qc
from scripts.qualify_narrative_context import cost_receipt
from scripts.semantic_evidence import admit_source
from scripts.corpus_source_check import source_diagnostic

CAP=8192
BUDGET=1024
MAX_REQUESTS=34
MAX_BASELINE_REQUESTS=12
INVENTORY_SHA256="0ecddb3c284374f3ce320d8d95afe2bf73d9bfb24269eb45e12a8be8734725f6"
RECORDINGS={
 "rec_04":("ja","5d2fc0564eaddfc58224b61b34794cb9a86ebf133d3f69597da307af3d584e04",308,1417.84),
 "rec_11":("zh","cf7fa8f758ab6e75ca8249bcd672826ea8fc359c5db0988e9d28e0c486ee02a0",425,1440.44),
 "rec_12":("zh","5a21d721d43401355c824ae3aff2d0ff681d7589218ca4bcc76d18dfcff7a",223,1236.32),
 "rec_13":("zh","ff34f364516c28637cbd5a26b33ab0e8a7d814925c8095bd390052101626bbcd",140,1485.68),
}


RETAINED_CHECKPOINTS={
 "rec_04":("599031953d6268f38837e0b7ac14f01eecd2680b35d2da741ed47ea67f98ee2f",),
 "rec_11":("28df72051a6af7ab0bde0e09f104478de2ec03f74e7d7675ac49a04b3f9188d0",),
 "rec_12":("b296dc1b4c753f74129617eb89cdad4d0627f4d2ed4b4f815af3164d94dd5e77",
           "f3a19ab024a1f9f131398871eddf3680a109f82ab351762e0fe08f51480769f9"),
 "rec_13":("417de118b7449589c8ae2095949df1ca6f31a2bee40d609a23a7dc07e40e24f3",),
}


def retained_binding(view,checkpoint):
    """Read historical input projections, not historical selection or labels.

    Only recognized row shapes and explicit bilingual context columns count.
    Every current source/primary pair must be observed; conflicting values
    for an observed canonical ID fail closed. No historical verdict replay.
    """
    wanted={r["id"]:(r["source"],r["primary"]) for r in view["rows"]}
    matched=set()
    conflicts=set()
    geometry_conflicts=set()
    geometry_matched=set()
    geometry={r["id"]:(r["speaker"],r["start"],r["end"]) for r in view["rows"]}
    def observe(uid,source,primary,geo=None):
        if isinstance(uid,str) and uid in wanted and isinstance(source,str) and isinstance(primary,str):
            if (source,primary)==wanted[uid]:
                matched.add(uid)
            else:
                conflicts.add(uid)
            if geo is not None:
                if geo==geometry[uid]:
                    geometry_matched.add(uid)
                else:
                    geometry_conflicts.add(uid)
    def visit(value):
        if isinstance(value,dict):
            if "source_text" in value:
                uid=value.get("utterance_id") or value.get("id")
                primary=value.get("machine_translation",value.get("machine_translated_text"))
                geo=None
                if all(k in value for k in ("speaker","start","end")):
                    geo=(value["speaker"],value["start"],value["end"])
                elif all(k in value for k in ("speaker_id","source_start","source_end")):
                    geo=(value["speaker_id"] or value.get("global_speaker_id"),value["source_start"],value["source_end"])
                observe(uid,value["source_text"],primary,geo)
            cols=value.get("columns")
            dialogue=value.get("dialogue")
            if isinstance(cols,list) and isinstance(dialogue,list) and all(k in cols for k in
                    ("id","source","provisional_english")):
                for row in dialogue:
                    if isinstance(row,list) and len(row)==len(cols):
                        geo=tuple(row[cols.index(k)] for k in ("speaker","start","end")) if all(k in cols for k in ("speaker","start","end")) else None
                        observe(*(row[cols.index(k)] for k in ("id","source","provisional_english")),geo=geo)
            # User JSON in retained request envelopes is an input projection.
            # Do not parse assistant messages or arbitrary response strings.
            if value.get("role")=="user" and isinstance(value.get("content"),str):
                try:
                    doc=json.loads(value["content"])
                except (ValueError,TypeError):
                    pass
                else:
                    visit(doc)
            for key,child in value.items():
                if key not in ("response","choices","reasoning_content","response_text","reason"):
                    visit(child)
        elif isinstance(value,list):
            for child in value:
                visit(child)
    visit(checkpoint)
    s.require(matched==set(wanted) and not conflicts,
              "Retained source/primary binding incomplete or conflicting: matched=%d/%d conflicts=%d"
              %(len(matched),len(wanted),len(conflicts)))
    s.require(not geometry_conflicts,"Retained speaker/timing conflicts: %d"%len(geometry_conflicts))
    return {"matched":len(matched),"conflicts":0,"source_primary_sha256":digest(wanted),
            "geometry_matched":len(geometry_matched),"geometry_conflicts":0,
            "geometry_sha256":digest(geometry)}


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


def plan(contract,alias,contract_sha,provenance_sha,checkpoint,checkpoint_sha):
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
    s.require(checkpoint_sha in RETAINED_CHECKPOINTS[alias],"Unadmitted historical checkpoint")
    binding=retained_binding(view,checkpoint)
    s.source_view(view)
    windows=s.windows(view)
    s.require(len(windows)==2 and all(len(w)==6 for w in windows),"Two complete distributed windows required")
    return {"schema":s.SCHEMA,"scope":"exposed_historical_input_fresh_current_review",
            "alias":alias,"contract_sha256":contract_sha,"provenance_sha256":provenance_sha,
            "source_rows_sha256":digest(rows),"retained_checkpoint_sha256":checkpoint_sha,
            "retained_binding":binding,"view":view,"windows":windows,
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
            max_evidence_requests_per_batch=0,
            semantic_processing=SemanticProcessingConfig(
                proposal=StageInference("xhigh",2048,CAP),
                comparison=StageInference("xhigh",1024,CAP)))
        class Bounded:
            def __init__(self):
                self.calls=0
            def __getattr__(self,name):
                return getattr(client,name)
            def complete(self,**kw):
                s.require(self.calls<MAX_BASELINE_REQUESTS and kw.get("retry_max_tokens") is None,
                          "Baseline request bound exceeded")
                self.calls+=1
                return client.complete(**kw)
        bounded=Bounded()
        out,report=review_translated_utterances(rows,source_language=view["language"],config=cfg,
             text_client=bounded,checkpoint_path=root/"baseline.checkpoint.json",resume=False,
             target_utterance_ids=ids)
    qc.write_new(root/"baseline.selected.json",out)
    qc.write_new(root/"baseline.report.json",report)
    s.require(report["status"]=="completed","Operational text-only comparator baseline incomplete")
    s.require(len(report["native_attempts"])==bounded.calls,"Baseline physical request denominator mismatch")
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
                 s.candidate_schema(view,owners),budget=2048)
        pools.update(s.candidates(view,owners,raw))
    qc.write_new(root/"candidate-pools.json",pools)
    b,c={},{}
    for i,owners in enumerate(windows):
        groups={}
        for o in owners:
            if len(pools[o])>1:
                arc=s.arc_for(catalog,o)
                groups.setdefault(arc["arc_id"] if arc else "unavailable",{})[o]=pools[o]
            else:
                for result in (b,c):
                    result[o]={"ranking":["original"],"vetoes":[],"reason":"No distinct correction",
                               "choice":"original","all_vetoed":False,
                               "narrative_use":"not_evaluated_no_candidate","claim_ids":[]}
        for j,(arc_key,group) in enumerate(groups.items()):
            if arc_key=="unavailable":
                payload=s.selector_payload(view,group)
                raw=call(f"B-fallback-{i}-{j}",s.SELECTOR,payload,s.selector_schema(group))
                baseline_ranks=s.rankings(group,raw)
                b.update(baseline_ranks)
                c.update({o:{**deepcopy(x),"narrative_use":"not_evaluated_unavailable_arc"}
                          for o,x in baseline_ranks.items()})
                continue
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
                dest.update(s.rankings(group,raw,payload.get("arc")))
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
        group={o:pools[o] for o in owners if choices_c[o]!="original"}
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


MODEL_OUTPUT_REJECTED_EXIT=3


def record_model_rejection(root,call,exc,*,scope,checkpoint,extra=None):
    # Invoked only after the managed resource scope exits. Do not convert
    # transport, lifecycle, source, projection or programmer errors to a
    # model-output disposition; fail closed on missing terminal proof.
    journal=NInferAttemptJournal(checkpoint)
    journal.check_clear()
    s.require(bool(call.receipts),"Missing rejected model stage receipt")
    last=call.receipts[-1]
    terminal=qc.read(journal.terminal)
    native=last["native"]
    s.require(terminal["schema"]=="ninfer-native-terminal/v1" and
        terminal["intent"]=={"schema":"ninfer-native-intent/v1",**{key:native[key] for key in
            ("session_id","client_request_id","request_sha256","max_tokens")}} and
        all(terminal["receipt"][key]==native[key] for key in
        ("session_id","client_request_id","request_sha256","max_tokens","stop_reason",
         "response_id","http_request_id","response_sha256","native_log_sha256")),
        "Rejected model stage terminal mismatch")
    record={"scope":scope,"status":"MODEL_OUTPUT_CONTRACT_REJECTED",
            "failed_stage":last["stage"],"failure":str(exc),
            "native_stages":call.receipts,"physical_stage_requests":len(call.receipts),
            "terminal":terminal,"quality_authority":"NOT_ESTABLISHED",
            **(extra or {})}
    qc.write_new(Path(root)/"model-output-rejection.json",record)
    print(json.dumps({k:v for k,v in record.items() if k not in
                      ("native_stages","terminal","native_baseline")}))
    return MODEL_OUTPUT_REJECTED_EXIT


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
    checkpoint=root/"stages.checkpoint.json"
    try:
        with managed_text_client(manager,res,timeout_s=600.,reasoning_effort="xhigh",
                                 wire_protocol="ninfer_messages") as client:
            s.require(client.execution_fingerprint==fp,"Runtime changed between arms")
            qc.write_new(root/"runtime.json",{"fingerprint":fp,"receipt":client.execution_receipt})
            client.bind_native_attempt_journal(checkpoint)
            call=Caller(client,root)
            result=execute(call,view,rows,windows,root,reverse_order=frozen["alias"]!="rec_04")
    except s.ModelResponseError as exc:
        return record_model_rejection(root,call,exc,scope="natural_recording",
                   checkpoint=checkpoint,extra={"alias":frozen["alias"],
                   "plan_sha256":digest(frozen),"native_baseline":[cost_receipt(r) for r in report["native_attempts"]]})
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
    arc_sample=sorted(result["catalog"]["arcs"],
                      key=lambda a:digest([seal_sha,a["arc_id"]]))[:4]
    qc.write_new(root/"arc-assessment-questions.json",
        {"seal_sha256":seal_sha,"source":s.source_view(view),"arcs":arc_sample,
         "instruction":"Assess synopsis and each cited claim against transcript evidence; "
         "identify unsupported or contradictory claims, unresolved uncertainty, "
         "redundancy, and coherence of the assigned narrative unit. Do not inspect choices or reasons."})
    stats={"scope":seal["scope"],"alias":frozen["alias"],"seal_sha256":seal_sha,
           "owners":len(owners),"nominated":sum(len(p)>1 for p in result["pools"].values()),
           "pool_sizes":dict(Counter(len(p) for p in result["pools"].values())),
           "B_vs_C_eligible":sum(len(result["pools"][o])>1 and s.arc_for(result["catalog"],o) is not None
                                 for o in owners),
           "B_vs_C_flips":sum(result["choices"]["B"][o]!=result["choices"]["C"][o] for o in owners),
           "C_vs_D_flips":sum(result["choices"]["C"][o]!=result["choices"]["D"][o] for o in owners),
           "smoothing_considered":len(result["smoothing"]),
           "smoothing_no_admissible_fallback":sum(result["choices"]["C"][o]!="original"
                   and len(result["rankings"]["C"][o]["ranking"])==1 for o in owners),
           "smoothing_unresolved":sum(x["unresolved"] for x in result["smoothing"].values()),
           "narrative_use_counts":dict(Counter(x["narrative_use"] for x in result["rankings"]["C"].values())),
           "all_vetoed_counts":{k:sum(x["all_vetoed"] for x in ranks.values())
                               for k,ranks in result["rankings"].items()},
           "arcs":len(result["catalog"]["arcs"]),
           "available_arcs":sum(a["available"] for a in result["catalog"]["arcs"]),
           "arc_metrics_sha256":digest(s.catalog_metrics(view,result["catalog"])),
           "candidate_pool_sha256":digest(result["pools"]),
           "tracks_sha256":{k:digest(v) for k,v in result["tracks"].items()},
           "native_baseline":[cost_receipt(r) for r in report["native_attempts"]],
           "native_stages":call.receipts,"elapsed_s":time.monotonic()-started,
           "quality_authority":"NOT_ESTABLISHED"}
    # Integrated D excludes experimental B selector calls; catalog counted
    # once, not amortized over unobserved future windows.
    def work(receipts):
        return sum(x["uncached_prompt_tokens"]+x["output_tokens"] for x in receipts)
    aa=stats["native_baseline"]
    dd=[x["native"] for x in call.receipts if not x["stage"].startswith("B-")
        or x["stage"].startswith("B-fallback-")]
    base_work,new_work=work(aa),work(dd)
    base_wall=sum(x["wall_s"] for x in aa)
    new_wall=sum(x["wall_s"] for x in dd)
    stats["cost"]={"A_native_requests":len(aa),"D_native_requests":len(dd),
                   "A_work":base_work,"D_work":new_work,"A_native_wall_s":base_wall,
                   "D_native_wall_s":new_wall,"work_ratio":new_work/base_work if base_work else None,
                   "native_wall_ratio":new_wall/base_wall if base_wall else None,
                   "provisional_3x_screen":bool(base_work and base_wall and new_work<=3*base_work
                                                and new_wall<=3*base_wall),
                   "scope":"matched_native_cost_not_end_to_end_lifecycle"}
    qc.write_new(root/"summary.json",stats)
    print(json.dumps({k:v for k,v in stats.items() if k not in ("native_baseline","native_stages")}))
    return 0


def control_fixture():
    """Authored synthetic French witness; not independent natural labels."""
    dialogue=[
        ("Dans notre code, le hibou désigne la clé du coffre.","In our code, owl means the safe key."),
        ("Personne ne doit connaître ce code.","Nobody must know this code."),
        ("La réunion est terminée.","The meeting is over."),
        ("Je vais au marché.","I'm going to the market."),
        ("Le marché ferme bientôt.","The market closes soon."),
        ("Nous avons du temps.","We have time."),
        ("Il fait froid.","It's cold."),
        ("Attends ici.","Wait here."),
        ("La route est libre.","The road is clear."),
        ("Nous sommes prêts.","We're ready."),
        ("Récupère le hibou avant l'aube.","Get the owl before dawn."),
        ("Et ne touche pas au coffre.","And don't touch the safe."),
        ("Compris. Je pars.","Understood. I'm leaving."),
        ("J'ai déjà la lettre.","I already have the letter."),
        ("Alors range-la.","Then put it away."),
        ("Nous partons maintenant.","We're leaving now."),
    ]
    rows=[{"id":f"u{i:02d}","source_text":src,"speaker_id":"s"+str(i%2),
           "source_start":float(i*30),"source_end":float(i*30+3),
           "machine_translated_text":mt,"translated_text":mt,
           "timestamp_provenance":{"backend":"moss_events","native_event_index":i}}
          for i,(src,mt) in enumerate(dialogue)]
    view=s.project(rows,"fr",digest(dialogue))
    arc={"arc_id":"synthetic_oracle","status":"advisory_narrative_interpretation",
         "interval":[300.,363.],"synopsis":"Retrieve the item identified by the earlier code.",
         "claims":[{"claim_id":"p1","claim":"The owl is a code word for the safe key.",
                    "citations":[{"id":"u00","quote":"le hibou désigne la clé du coffre"}]}],
         "uncertainty":""}
    pools={"u10":{"original":["Get the owl before dawn."],
                  "c1":["Retrieve the safe key before dawn."],
                  "c2":["Bring back the owl before dawn."]},
           "u11":{"original":["And don't touch the safe."],"c1":["And open the safe."]}}
    return rows,view,arc,pools


def run_smoothing_control(call,view):
    # Original frozen fourth control: no change to source, alternatives,
    # owner, provisional choice or semantic acceptance criterion.
    sp={"u14":{"original":["Then put it away."],"c1":["I already have the letter."]}}
    ranks={"u14":{"ranking":["c1","original"],"choice":"c1"}}
    provisional=s.track(view,sp,{"u14":"c1"})
    reply=call("control-smooth",s.SMOOTHER,s.smoothing_payload(view,sp,ranks,provisional),
               s.smoothing_schema(sp,ranks))
    return s.smooth_choices(view,sp,ranks,provisional,reply)


def controls(args):
    root=Path(args.output_dir)
    root.mkdir(mode=0o700,parents=False,exist_ok=False)
    rows,view,arc,pools=control_fixture()
    # Primary cue is separated from its antecedent by 10 rows; bounded local
    # evidence must not already include the decisive remote definition.
    local=s.selector_payload(view,pools)
    s.require("u00" not in {r["id"] for r in local["local"]},"Oracle antecedent leaked into local control")
    wrong=deepcopy(arc)
    wrong["arc_id"]="synthetic_perturbed"
    wrong["claims"][0]["claim"]="The owl is a code word for a person."
    wrong["synopsis"]="Retrieve a person designated by the code."
    res=load_model_resources(args.model_resources).resolve("translation_review")
    s.require(res.adapter=="ninfer_qwen4","Wrong native resource")
    manager=ModelLifecycle()
    observations={}
    with managed_text_client(manager,res,timeout_s=600.,reasoning_effort="xhigh",
                             wire_protocol="ninfer_messages") as client:
        client.bind_native_attempt_journal(root/"controls.checkpoint.json")
        qc.write_new(root/"runtime.json",{"fingerprint":client.execution_fingerprint,
                                          "receipt":client.execution_receipt})
        call=Caller(client,root)
        schema=s.selector_schema(pools)
        for name,extra in (("local",None),("oracle",arc),("perturbed",wrong)):
            payload=deepcopy(local)
            if extra is not None:
                payload["arc"]=extra
            reply=call("control-"+name,s.SELECTOR,payload,schema)
            observations[name]=s.rankings(pools,reply,extra)
        sm=run_smoothing_control(call,view)
    # Measure, not enforce model-mediated correctness. Negative or null
    # outcomes remain valid observations and do not cause repeated trials.
    result={"scope":"authored_synthetic_capability_control_not_independent_natural_quality",
            "rankings":observations,"smoothing":sm,
            "oracle_selects_intended":observations["oracle"]["u10"]["choice"]=="c1",
            "local_selects_intended":observations["local"]["u10"]["choice"]=="c1",
            "perturbed_selects_intended":observations["perturbed"]["u10"]["choice"]=="c1",
            "explicit_negation_preserved":{k:v["u11"]["choice"]=="original" for k,v in observations.items()},
            "smoothing_restores_intended":sm["u14"]["choice"]=="original",
            "receipts":call.receipts}
    qc.write_new(root/"controls.json",result)
    print(json.dumps({k:v for k,v in result.items() if k not in ("rankings","smoothing","receipts")}))
    return 0


# Scope-specific immutable evidence admission for the interrupted Slice 3
# controls. No compatibility execution route and no second trial of an
# already observed control. The old failure remains a failure.
PRIOR_CONTROL_SOURCE="d46e0829a0b185345c5d9b94b3822c8cab538378"
PRIOR_CONTROL_ARCHIVE="a0dae5a35ecc72ed591ff12dfc84cabb8a957a961e1c349b4c8ffbf4ea91f163"
PRIOR_CONTROL_MANIFEST="63ea417c9f0a06bebecd2ae98117350d5982611cbde1ef8622d0ad644c2d5133"
PRIOR_CONTROL_PROJECTION="21b0fec56be325dd3ac1b6f34f1e2e5498352c269973d84e583cfc91c07d2a21"
PRIOR_CONTROL_RUNTIME="0c2e2a7914b1e45594362f0356e1cd7107857f5fb94896449876b79bf3c36598"


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def prior_control_projection(archive):
    s.require(qc.sha_file(archive)==PRIOR_CONTROL_ARCHIVE,"Prior control archive identity mismatch")
    with tarfile.open(archive,"r:gz") as tar:
        members=tar.getmembers()
        s.require(len(members)==7 and len({m.name for m in members})==7 and
                  all(m.isfile() and Path(m.name).name==m.name for m in members),
                  "Unsafe prior archive members")
        data={m.name:tar.extractfile(m).read() for m in members}
    s.require(_sha(data["manifest.json"])==PRIOR_CONTROL_MANIFEST,"Prior control manifest mismatch")
    manifest=json.loads(data["manifest.json"])
    s.require(manifest["effective_head_sha"]==PRIOR_CONTROL_SOURCE and
              manifest["effective_tree"]=="eeeaaaa7f2794780eb791817a7ee860910b983b0",
              "Prior control source identity mismatch")
    s.require(set(data)-{"manifest.json"}=={m["name"] for m in manifest["members"]} and
              all(len(data[m["name"]])==m["bytes"] and _sha(data[m["name"]])==m["sha256"]
                  for m in manifest["members"]),"Prior control archive member mismatch")
    s.require(_sha(data["e4-controls-projection.json"])==PRIOR_CONTROL_PROJECTION,
              "Prior control projection mismatch")
    projection=json.loads(data["e4-controls-projection.json"])
    s.require(projection["disposition"]=="FAIL" and projection["physical_requests_executed"]==3
              and projection["physical_requests_planned"]==4
              and projection["runtime_fingerprint_during_controls"]==PRIOR_CONTROL_RUNTIME
              and not projection["pending_native_attempt"],"Wrong prior control boundary")
    return projection


def retained_control_call(root,entry,payload):
    name=f'{entry["call_index"]:03d}-{entry["stage"]}'
    ip,rp,cp=(Path(root)/(name+suffix) for suffix in
              (".intent.json",".response.json",".receipt.json"))
    request=qc.read(ip)
    reply=qc.read(rp)
    receipt=qc.read(cp)
    # Historical projection used intent and response commitments without
    # representation tags. Bind each to either the exact original bytes or
    # canonical object, and independently verify the original receipt and
    # physical wire bytes.
    binding=("raw_file" if qc.sha_file(ip)==entry["intent_sha256"] else
             "canonical_object" if digest(request)==entry["intent_sha256"] else None)
    response_binding=("raw_file" if qc.sha_file(rp)==entry["response_file_sha256"] else
                      "canonical_object" if digest(reply)==entry["response_file_sha256"] else None)
    s.require(binding is not None and response_binding is not None,
              "Prior control raw intent/response identity mismatch")
    s.require(receipt["stage"]==entry["stage"] and receipt["intent_sha256"]==digest(request)
              and receipt["response_sha256"]==digest(reply) and
              receipt["wall_s"]==entry["client_wall_s"],"Prior control receipt mismatch")
    s.require(request["max_tokens"]==CAP and request["temperature"]==0.
              and request["thinking_budget"]==BUDGET and request["reasoning_effort"]=="xhigh"
              and request["strict_reasoning_effort"] is True
              and request["stop_on_whitespace_loop"] is True and
              len(request["messages"])==2 and request["messages"][0]["role"]=="system"
              and request["messages"][1]["role"]=="user" and
              json.loads(request["messages"][1]["content"])==payload,
              "Prior control payload or controls mismatch")
    body,images=wire_body(request["messages"],request["max_tokens"],request["thinking_budget"],
                          request["reasoning_effort"],request["response_format"],request["temperature"])
    attempts=reply["_client_request_diagnostics"]["completion_attempts"]
    s.require(not images and len(attempts)==1,"Prior control physical denominator mismatch")
    native=cost_receipt(attempts[0])
    s.require(native==receipt["native"]==entry["native_receipt"]
              and native["request_sha256"]==_sha(wire_bytes(body))
              and native["stop_reason"]=="end_turn","Prior control native wire/receipt mismatch")
    return reply,{"stage":entry["stage"],"intent_binding_kind":binding,
                  "response_binding_kind":response_binding,
                  "intent_raw_sha256":qc.sha_file(ip),"intent_canonical_sha256":digest(request),
                  "response_raw_sha256":qc.sha_file(rp),"response_canonical_sha256":digest(reply),
                  "receipt_raw_sha256":qc.sha_file(cp),"native":native}


def recover_control_prefix(root,archive):
    projection=prior_control_projection(archive)
    root=Path(root).resolve(strict=True)
    s.require(root.is_dir() and qc.read(root/"runtime.json")["fingerprint"]==PRIOR_CONTROL_RUNTIME,
              "Prior control runtime identity mismatch")
    journal=NInferAttemptJournal(root/"controls.checkpoint.json")
    journal.check_clear()
    s.require(qc.read(journal.terminal)==projection["terminal_journal_receipt"],
              "Prior terminal journal mismatch")
    entries=projection["calls"]
    s.require([e["stage"] for e in entries]==["control-local","control-oracle","control-perturbed","control-smooth"]
              and [e["validator_status"] for e in entries[:2]]==["PASS","PASS"]
              and entries[2]["validator_status"] in ("FAIL","FAIL_VALUE_ERROR_INVALID_RANKING")
              and entries[3]["validator_status"]=="NOT_RUN",
              "Prior control status mismatch")
    names={f'{e["call_index"]:03d}-{e["stage"]}' for e in entries[:3]}
    for suffix in (".intent.json",".response.json",".receipt.json"):
        s.require({p.name for p in root.glob("*"+suffix)}=={n+suffix for n in names},
                  "Unexpected prior control request/response inventory")
    s.require(not (root/"controls.json").exists(),"Prior controls unexpectedly completed")
    _,view,arc,pools=control_fixture()
    local=s.selector_payload(view,pools)
    wrong=deepcopy(arc)
    wrong["arc_id"]="synthetic_perturbed"
    wrong["claims"][0]["claim"]="The owl is a code word for a person."
    wrong["synopsis"]="Retrieve a person designated by the code."
    results=[]
    for entry,extra in zip(entries[:3],(None,arc,wrong),strict=True):
        payload=deepcopy(local)
        if extra is not None:
            payload["arc"]=extra
        reply,identity=retained_control_call(root,entry,payload)
        raw=s.decode(reply)
        for owner,expected in entry["owners"].items():
            item=raw[owner]
            s.require(item["ranking"]==expected["ranking"] and
                      item["narrative_use"]==expected["narrative_use"] and
                      item["claim_ids"]==expected["claim_ids"] and
                      len(item["reason"])==expected["reason_len"] and
                      [{"candidate":v["candidate"],"kind":v["kind"],"basis_len":len(v["basis"])}
                       for v in item["vetoes"]]==
                      [{k:v[k] for k in ("candidate","kind","basis_len")} for v in expected["vetoes"]],
                      "Prior screened decision differs from original")
        if entry["validator_status"]=="PASS":
            decision=s.rankings(pools,reply,extra)
            s.require(all(decision[o]["choice"]==entry["owners"][o]["top_choice"] for o in decision),
                      "Previously admitted control changed under corrected validator")
            status="REUSED_PASS_STRUCTURAL"
        else:
            # The old provider omitted a length bound. Do not trim, edit,
            # reinterpret or admit its rejected output under the new source.
            s.require(len(raw["u10"]["reason"])==632 and len(raw["u10"]["reason"])>s.MAX_TEXT,
                      "Prior rejected explanation mismatch")
            try:
                s.rankings(pools,reply,extra)
            except ValueError as exc:
                s.require(str(exc)=="Invalid ranking reason length or content",
                          "Unexpected prior failure boundary")
            else:
                raise ValueError("Prior rejected response was incorrectly admitted")
            status="RETAINED_FAIL_LENGTH"
        results.append({**identity,"historical_validator_status":entry["validator_status"],
                        "reconstruction_status":status,"owners":entry["owners"]})
    s.require(len({x["native"]["response_id"] for x in results})==3,"Duplicate prior physical response")
    return {"scope":"original_control_prefix_not_new_inference","tested_source":PRIOR_CONTROL_SOURCE,
            "archive_sha256":PRIOR_CONTROL_ARCHIVE,"projection_sha256":PRIOR_CONTROL_PROJECTION,
            "physical_requests":3,"controls":results,
            "oracle_selects_intended":False,"perturbed_admitted":False,
            "smoothing_prior_status":"NOT_RUN"}


def continue_controls(args):
    # Authenticate original observations before acquiring any model. Exactly
    # one not-yet-executed control is authorized; no reset of the old budget.
    prior=recover_control_prefix(args.prior_controls,args.prior_archive)
    root=Path(args.output_dir)
    root.mkdir(mode=0o700,parents=False,exist_ok=False)
    qc.write_new(root/"prior-control-prefix.json",prior)
    _,view,_,_=control_fixture()
    res=load_model_resources(args.model_resources).resolve("translation_review")
    s.require(res.adapter=="ninfer_qwen4","Wrong native resource")
    manager=ModelLifecycle()
    checkpoint=root/"controls.checkpoint.json"
    try:
        with managed_text_client(manager,res,timeout_s=600.,reasoning_effort="xhigh",
                                 wire_protocol="ninfer_messages") as client:
            s.require(client.execution_fingerprint==PRIOR_CONTROL_RUNTIME,"Control runtime drift")
            client.bind_native_attempt_journal(checkpoint)
            qc.write_new(root/"runtime.json",{"fingerprint":client.execution_fingerprint,
                                              "receipt":client.execution_receipt})
            call=Caller(client,root)
            sm=run_smoothing_control(call,view)
    except s.ModelResponseError as exc:
        return record_model_rejection(root,call,exc,scope="remaining_smoothing_control",
                   checkpoint=checkpoint,extra={"prior_prefix_sha256":digest(prior),
                   "prior_physical_requests":3,"oracle_selects_intended":False,
                   "perturbed_original_status":"FAIL"})
    s.require(len(call.receipts)==1,"Remaining control physical denominator mismatch")
    result={"scope":"split_source_control_continuation_not_independent_quality",
            "prior_prefix_sha256":digest(prior),"prior_physical_requests":3,
            "new_physical_requests":1,"cumulative_physical_requests":4,
            "oracle_selects_intended":False,"perturbed_original_status":"FAIL",
            "smoothing":sm,"smoothing_restores_intended":sm["u14"]["choice"]=="original",
            "receipts":call.receipts}
    qc.write_new(root/"controls-continuation.json",result)
    print(json.dumps({k:v for k,v in result.items() if k not in ("smoothing","receipts")}))
    return 0


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    for name in ("prepare","run"):
        p=sub.add_parser(name)
        for arg in ("source-root","expected-commit","alias","contract","contract-sha256",
                    "provenance","provenance-sha256","retained-checkpoint","retained-checkpoint-sha256","plan"):
            p.add_argument("--"+arg,required=True)
        if name=="run":
            for arg in ("plan-sha256","model-resources","output-dir"):
                p.add_argument("--"+arg,required=True)
            p.add_argument("--confirm-live",action="store_true",required=True)
    p=sub.add_parser("controls")
    for arg in ("source-root","expected-commit","model-resources","output-dir"):
        p.add_argument("--"+arg,required=True)
    p.add_argument("--confirm-live",action="store_true",required=True)
    p=sub.add_parser("continue-controls")
    for arg in ("source-root","expected-commit","model-resources","output-dir","prior-controls","prior-archive"):
        p.add_argument("--"+arg,required=True)
    p.add_argument("--confirm-live",action="store_true",required=True)
    a=parser.parse_args(argv)
    admit_source(a.source_root,a.expected_commit)
    for m in (s,qc):
        s.require(Path(m.__file__).resolve().is_relative_to(Path(a.source_root).resolve()),"Wrong import")
    if a.command=="controls":
        return controls(a)
    if a.command=="continue-controls":
        return continue_controls(a)
    s.require(qc.sha_file(a.contract)==a.contract_sha256 and qc.sha_file(a.provenance)==a.provenance_sha256
              and qc.sha_file(a.retained_checkpoint)==a.retained_checkpoint_sha256,
              "Frozen input or provenance bytes changed")
    provenance=qc.read(a.provenance)
    s.require(provenance.get("alias")==a.alias and provenance.get("contract_sha256")==a.contract_sha256
              and provenance.get("source_origin")=="retained_native_transcript_and_primary_mt"
              and provenance.get("exposure")=="development_exposed"
              and provenance.get("retained_inventory_sha256")==INVENTORY_SHA256
              and provenance.get("retained_checkpoint_sha256")==a.retained_checkpoint_sha256,
              "Missing exact input admission receipt")
    contract=qc.read(a.contract)
    frozen=plan(contract,a.alias,a.contract_sha256,a.provenance_sha256,
                qc.read(a.retained_checkpoint),a.retained_checkpoint_sha256)
    if a.command=="prepare":
        qc.write_new(a.plan,frozen)
        print(json.dumps({"alias":a.alias,"plan_sha256":digest(frozen),"owners":sum(map(len,frozen["windows"]))}))
        return 0
    s.require(qc.read(a.plan)==frozen and digest(frozen)==a.plan_sha256,"Frozen plan changed")
    return run(a,contract,frozen)


if __name__=="__main__":
    raise SystemExit(main())

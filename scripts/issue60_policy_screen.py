#!/usr/bin/env python3
"""Bounded #60 development screening on one observed DFlash2 runtime.

Comparator variants use frozen v24 pairs. Proposal variants use exact initial
v24 source-first requests; no supplementary acquisition or final selection.
No production prompts/checkpoints edited, no labels sent to the model.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import random
import shutil
import zipfile
from unittest.mock import patch

from scripts import issue60_phase0_calibration as p
from nvidia_transcribe import review_execution, specialist_runtime
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.recording_context import digest, source_first_projection
from nvidia_transcribe.refinement import load_glossary
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client

JOIN_SHA = "7db7b7912a4f79a11d041932a646a2d60198c976669d60fded12790aa9452895"
ORDER_SEED = 601025
COMPARATOR = {"K0": ("xhigh", 1024), "K1": ("low", 1024),
              **{k: ("low", 1024) for k in ("A1", "A2", "A3", "B2", "B4")}}
PROPOSER = {"P0": ("xhigh", 2048), "PC-effort": ("low", 2048),
            "PC-cap": ("xhigh", 4096), "PB1": ("xhigh", 2048), "PA4": ("xhigh", 2048)}
A1_FROM = ("Choose proposal only when materially better supported or clearer without meaning loss or new material error. "
           "If both are imperfect choose the more faithful one when supported; if tied or inconclusive keep original.")
A1_TO = ("Keep the primary if it is already an acceptable rendering and the alternative offers no supported material "
         "or readability benefit. Select an alternative that corrects a source-supported error or genuinely improves "
         "readable, natural English without material loss. If evidence cannot distinguish the meanings, prefer the "
         "rendering that preserves uncertainty without introducing unsupported specificity; when equivalent, keep the primary. "
         "Keeping an acceptable primary is a successful decision.")
A2_REMOVALS = (
    ("; do not reject a condition, role or polarity merely because the grammatical form differs.", "."),
    ("Preserve supported terminology for the same sense/referent while allowing legitimate variation and competing senses; "
     "never match another fallible translation merely for consistency. ", ""))
A3_FROM = "Give a concise specific reason for each decision."
A3_TO = ("In the concise reason, identify the decisive native speech act or contextual relation and what each exact English "
         "alternative preserves, adds, loses, contradicts, or changes in certainty, severity or register. "
         "Distinguish legitimate nonliteral localization from changed communicated meaning.")
PA4_FROM = "Prefer a conservative rendering of uncertain source; do not invent meaning."
PA4_TO = ("Translate the speech act and material meaning in concise, idiomatic English. Restructure or localize when it "
          "preserves meaning, pragmatic intent and register; resolve implicit arguments from evidence, and preserve genuine "
          "uncertainty without adding facts or specificity.")


def replace_one(text, old, new):
    p.check(text.count(old) == 1, "variant_anchor")
    return text.replace(old, new)


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)


def trim_context(payload):
    """Subtract only distant uncited global rows. Keep all detailed evidence."""
    rc = payload["recording_context"]
    if rc["coverage"] != "complete":
        return 0  # Do not mistake a bounded projection for full source ordinals.
    ids = [row[rc["columns"].index("id")] for row in rc["dialogue"]]
    p.check(len(ids) == len(set(ids)), "unique_recording_ids")
    blocks = payload["ordered_passage"]
    targets = [row["utterance_id"] for block in blocks
               for row in ([block["row"]] if block.get("context_only") else block["constituents"])]
    positions = [ids.index(uid) for uid in targets if uid in ids]
    # No usable global anchor: do not invent source geometry.
    if not positions:
        return 0
    explicit = set(strings({k: v for k, v in payload.items() if k != "recording_context"}))
    keep = {uid for i, uid in enumerate(ids)
            if min(positions)-8 <= i <= max(positions)+8 or uid in explicit or uid in targets}
    old = rc["dialogue"]
    rc["dialogue"] = [row for uid, row in zip(ids, old, strict=True) if uid in keep]
    removed = len(old)-len(rc["dialogue"])
    if removed:
        rc["included_occurrences"] = len(rc["dialogue"])
        rc["coverage"] = "bounded"
    return removed


def swap_fields(row):
    first, second = "machine_translation", "proposed_translation"
    keys = list(row)
    p.check(first in keys and second in keys, "pair_field_order")
    i, j = keys.index(first), keys.index(second)
    keys[i], keys[j] = keys[j], keys[i]
    return {k: row[k] for k in keys}


def comparator_case(case, variant):
    result = deepcopy(case)
    messages = result["messages"]
    original = case["messages"]
    if variant == "A1":
        messages[0]["content"] = replace_one(messages[0]["content"], A1_FROM, A1_TO)
    elif variant == "A2":
        for old,new in A2_REMOVALS:
            messages[0]["content"] = replace_one(messages[0]["content"],old,new)
    elif variant == "A3":
        messages[0]["content"] = replace_one(messages[0]["content"],A3_FROM,A3_TO)
    elif variant in ("B2","B4"):
        payload = json.loads(messages[-1]["content"])
        before = deepcopy(payload)
        if variant == "B2":
            removed = trim_context(payload)
            if not removed:
                return result, False
            p.check({k:v for k,v in before.items() if k!="recording_context"} ==
                    {k:v for k,v in payload.items() if k!="recording_context"}, "context_only_delta")
        else:
            for block in payload["ordered_passage"]:
                if not block.get("context_only"):
                    block["constituents"] = [swap_fields(row) for row in block["constituents"]]
            p.check(payload == before, "field_order_only")
        aliases, rows, members = review_execution.comparison_ownership(payload, result["schema"])
        orig_aliases, orig_rows, orig_members = review_execution.comparison_ownership(before,result["schema"])
        p.check((aliases,rows,members)==(orig_aliases,orig_rows,orig_members),"comparison_owner_continuity")
        messages[-1]["content"] = json.dumps(payload,ensure_ascii=False,separators=(",",":"))
        p.check(messages[-1]["content"] != original[-1]["content"],"actual_context_treatment")
    else:
        p.check(variant in ("K0","K1"),"unknown_comparator_variant")
    p.check(result["schema"]==case["schema"] and result["units"]==case["units"]
            and result["aliases"]==case["aliases"],"unchanged_pair_authority")
    return result, True


def proposal_case(case, variant):
    result = deepcopy(case)
    if variant == "PA4":
        result["messages"][0]["content"] = replace_one(result["messages"][0]["content"], PA4_FROM, PA4_TO)
    elif variant == "PB1":
        payload = json.loads(result["messages"][-1]["content"])
        rc = payload["recording_context"]
        target_ids = {t["utterance_id"] for t in payload["target_utterances"]}
        projected = source_first_projection(rc, target_ids)
        col = rc["columns"].index("provisional_english")
        idx = rc["columns"].index("id")
        p.check(any(row[idx] in target_ids and row[col] is not None for row in rc["dialogue"]),
                "masking_not_exercised")
        for a,b in zip(rc["dialogue"],projected["dialogue"],strict=True):
            expected = list(a)
            if a[idx] in target_ids:
                expected[col] = None
            p.check(b==expected,"target_cells_only")
        payload["recording_context"] = projected
        result["messages"][-1]["content"] = json.dumps(payload,ensure_ascii=False,separators=(",",":"))
    else:
        p.check(variant in PROPOSER,"unknown_proposer_variant")
    return result


def joined_labels(path):
    p.check(p.sha_file(path)==JOIN_SHA,"authenticated_semantic_join")
    with zipfile.ZipFile(path) as archive:
        doc=json.loads(archive.read("sealed-label-join.json"))
    p.check(len(doc["rows"])==63,"sealed_63_occurrences")
    return doc["rows"]


def proposal_cases(args, v24):
    """All six initial requests, including the historic rejected first attempt.

    First-attempt proposal-only comparison; no replay of evidence acquisitions,
    no use of an invalid historical response as a reference answer.
    """
    plan = p.read(args.labels)
    labels=joined_labels(args.semantic_join)
    result=[]
    seen=set()
    for lang,identity in sorted(plan["contracts"].items()):
        contract=p.read(p.exact_file(args.ordinary_root,"translated.contract.json",identity["contract"]))
        cp=p.read(p.exact_file(args.ordinary_root,"translation-review.checkpoint.json",identity["checkpoint"]))
        rows=contract["utterances"]
        by_id={v24._uid(row,i):row for i,row in enumerate(rows)}
        entries={v24._uid(row,i):v24._entry(row,i) for i,row in enumerate(rows)}
        p.check(contract["source_language"]==lang and cp["schema"]==review_execution.SCHEMA,
                "proposal_contract_identity")
        for wrapped in cp["records"].values():
            record=wrapped["record"]
            p.check(digest(record)==wrapped["sha256"],"proposal_record_integrity")
            for ref,request in record["requests"].items():
                if request["stage"]!="proposal":
                    continue
                p.check(digest(request)==ref,"proposal_request_integrity")
                diag=request["diagnostics"]
                p.check(diag["reasoning_effort_sent"]=="xhigh" and diag["thinking_budget_sent"]==2048
                        and diag["completion_attempts"][0]["max_tokens"]==8192,"historic_proposer_controls")
                payload=json.loads(request["messages"][-1]["content"])
                p.check(request["messages"][0]["content"].startswith(
                    f"Interpret and translate {lang} dialogue into en."),"proposal_language")
                targets=[]
                units=[]
                for target in payload["target_utterances"]:
                    uid=target["utterance_id"]
                    row=by_id[uid]
                    p.check(uid in entries and target["source_text"]==row["source_text"]
                            and target["start"]==row["source_start"] and target["end"]==row["source_end"],
                            "proposal_source_binding")
                    options=[label for label in labels if label["language"]==lang
                             and label["source_utf8_sha256"]==p.sha_text(row["source_text"])
                             and label["time_s"]==[row["source_start"],row["source_end"]]
                             and label["original_arms"][label["presentation_arm_for_historical_candidate"]]
                                    ["initial_english_utf8_sha256"]==p.sha_text(row["machine_translated_text"])
                             and label["original_arms"][label["presentation_arm_for_historical_candidate"]]
                                    ["final_english_utf8_sha256"]==p.sha_text(row["translated_text"])]
                    p.check(len(options)==1,"unique_proposer_sealed_occurrence")
                    label=options[0]
                    opaque=label["blinded_occurrence_id"]
                    p.check(opaque not in seen,"duplicate_initial_proposal_owner")
                    seen.add(opaque)
                    targets.append(entries[uid])
                    units.append({"id":opaque,"owner":uid,"row":row,
                                  "primary_grade":label["candidate_transition"].split("/")[0]})
                schema=request["schema"]
                advisory=schema["properties"]["reviews"]["items"]["properties"]["evidence_request"]
                allow="anyOf" in advisory
                visual=allow and any("visual" in branch["properties"]["kind"]["enum"]
                                     for branch in advisory["anyOf"])
                result.append({"id":ref,"language":lang,"kind":"proposal","messages":request["messages"],
                               "schema":schema,"targets":targets,"units":units,"reference_ids":list(by_id),
                               "allow_evidence":allow,"allow_visual":visual})
    p.check(len(result)==6 and len(seen)==63,"complete_initial_proposal_geometry")
    return sorted(result,key=lambda c:c["id"])


def proposal_projection(case, response, v24, glossary):
    if (response.get("choices") or [{}])[0].get("finish_reason")!="stop":
        raise ValueError("incomplete_proposal")
    entries=v24._native_proposals(response,case["targets"],require_advisory=True,
        allow_evidence=case["allow_evidence"],reference_ids=case["reference_ids"],allow_visual=case["allow_visual"])
    # No nomination is executed or admitted as factual evidence.
    return [{"id":u["id"],"primary_grade":u["primary_grade"],"entry":entries[u["owner"]],
             "proposal_sha256":p.sha_text(entries[u["owner"]]["corrected_text"].strip())}
            for u in case["units"]]


def freeze(args,v24):
    comparator=p.freeze(args,v24)
    proposals=proposal_cases(args,v24)
    changes={}
    for case in comparator["cases"]:
        for variant in COMPARATOR:
            transformed,exercised=comparator_case(case,variant)
            changes[f'{variant}:{case["id"]}']={"message_sha256":digest(transformed["messages"]),
                                               "exercised":exercised}
    for case in proposals:
        for variant in PROPOSER:
            transformed=proposal_case(case,variant)
            changes[f'{variant}:{case["id"]}']={"message_sha256":digest(transformed["messages"]),"exercised":True}
    # Add the persistent material-regression witness to the already frozen
    # Phase 0 whole-request repeat set, before new outcomes.
    witness=[c["id"] for c in comparator["cases"] if any(
        u["label"]["id"]=="occ-425093d00b0d" for u in c["units"])]
    p.check(len(witness)==1,"persistent_regression_witness")
    repeats=sorted(set(comparator["repeat_requests"]+witness))
    p.check(len(repeats)==5,"screening_repeat_geometry")
    return {"schema":"nemovox-issue60-policy-screen/v1","source":args.expected_head,
            "comparator":comparator,"proposal_cases":proposals,"variants":changes,
            "comparator_controls":COMPARATOR,"proposer_controls":PROPOSER,"repeat_requests":repeats,
            "order_seed":ORDER_SEED,"semantic_join_sha256":JOIN_SHA}


def finalist(scores):
    # B4 is a position-bias probe, not permission to select a winning orientation.
    eligible=[k for k in ("A1","A2","A3","B2") if scores[k]["eligible"] and
              scores[k]["changed_requests"]>0 and scores[k]["native_complete"]]
    return min(eligible,key=lambda k:(-scores[k]["positive_repairs"],
        len(scores[k]["raw_material_choices"]),len(scores[k]["clean_degradations"]),
        scores[k]["elapsed_s"],k),default=None)


def proposal_assessment(out, frozen, results):
    """Separate model-identity-free assessment view and exact unblinding map."""
    rng=random.Random(601026)
    view=[]
    mapping=[]
    for case in frozen["proposal_cases"]:
        outputs={k:{x["id"]:x for x in r.get("decisions",[])}
                 for k, runs in results.items() for r in runs if r["request"]==case["id"]}
        payload=json.loads(case["messages"][-1]["content"])
        # Retain source/context, remove historical model reasons/labels and candidate
        # advisory English from this assessor view. Primary is explicitly identified.
        rc=deepcopy(payload["recording_context"])
        for row in rc["dialogue"]:
            row[rc["columns"].index("provisional_english")]=None
        context={"recording_context":rc,"context_before":payload["context_before"],
                 "context_after":payload["context_after"],
                 "advisory_scene_observations":payload.get("advisory_scene_observations",[]),
                 "caption_context":payload.get("caption_context")}
        for u,target in zip(case["units"],payload["target_utterances"],strict=True):
            options={}
            for variant in PROPOSER:
                row=outputs.get(variant,{}).get(u["id"])
                if row is None:
                    mapping.append({"id":u["id"],"variant":variant,"option":None,"status":"missing_or_invalid"})
                    continue
                english=row["entry"]["corrected_text"].strip()
                options.setdefault(english,[]).append(variant)
            shuffled=list(options.items())
            rng.shuffle(shuffled)
            alternatives=[]
            for i,(english,variants) in enumerate(shuffled):
                key=f"O{i+1:02d}"
                alternatives.append({"option":key,"english":english})
                mapping.extend({"id":u["id"],"variant":k,"option":key,
                                "sha256":p.sha_text(english),"status":"present"} for k in variants)
            view.append({"id":u["id"],"language":case["language"],"source":u["row"]["source_text"],
                         "target_evidence":target,"primary":u["row"]["machine_translated_text"],
                         "context":context,"alternatives":alternatives})
    p.check(len(view)==63 and len(mapping)==63*len(PROPOSER),"proposal_assessment_coverage")
    path=out/"proposal-assessment-private.json"
    p.write(path,{"schema":"issue60-proposal-assessment/v1","method":"source-first blinded variant labels",
                  "limitations":"Exposed natural cases; initial proposals only; no new observations or final selection.",
                  "rows":view})
    p.write(out/"proposal-mapping-local-only.json",{"assessment_sha256":p.sha_file(path),"mapping":mapping})


def effective_dflash(log, context_limit):
    """Verify native startup, not just the operator's requested TOML."""
    starts=[]
    for line in log.read_text(encoding="utf-8").splitlines():
        try:
            event=json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("event")=="server_start":
            starts.append(event)
    p.check(len(starts)==1,"unique_native_startup")
    engine=starts[0]["engine"]
    expected={"speculative_backend":"dflash2","speculative_length_policy":"adaptive",
              "speculative_draft_window":7,"proposal_head":"full","device":0,
              "vision":True,"max_concurrency":1}
    p.check(all(engine.get(k)==v for k,v in expected.items()),"effective_dflash2_startup")
    p.check(context_limit<=engine["max_context"],"native_context_limit")
    return {"event_sha256":digest(starts[0]),"engine":{k:engine[k] for k in expected},
            "max_context":engine["max_context"]}


def run(args,frozen,v24):
    registry=load_model_resources(args.resources)
    resource=registry.resolve("specialist_review",require_local_paths=True)
    p.check(resource.adapter=="ninfer_qwen4","selected_rolling_resource")
    lifecycle=ModelLifecycle(config_path=args.lifecycle)
    glossary=load_glossary(args.glossary)
    out=args.output_dir
    out.mkdir(mode=0o700,exist_ok=False)
    p.write(out/"execution-plan.json",{"freeze_sha256":args.freeze_sha256,
            "source":args.expected_head,"context_limit":args.context_limit,"seed":ORDER_SEED,
            "production_admission":False})
    native_cleanup=specialist_runtime._cleanup
    native_scratch=specialist_runtime.scratch
    native_roots=[]
    startup=None
    def observe_scratch(kind):
        root=native_scratch(kind)
        if kind=="q4":
            native_roots.append(root)
        return root
    def retain(unit,sampler,root,*,port=None):
        receipt=native_cleanup(unit,sampler,root,port=port)
        if port==8001:
            for name in ("worker-private.log","requests-private.jsonl"):
                src=root/name
                if src.is_file() and not src.is_symlink():
                    with src.open("rb") as source,(out/name).open("xb") as dest:
                        shutil.copyfileobj(source,dest)
        return receipt
    results={k:[] for k in COMPARATOR}
    generated={k:[] for k in PROPOSER}
    repeats={}
    runtime=None
    rng=random.Random(ORDER_SEED)
    def acquire_one(client,case,k,directory,controls,projector=None):
        nonlocal startup
        result=p.run_one(client,case,k,directory,v24,glossary,args.context_limit,
                        native_roots,controls=controls,projector=projector)
        p.check(len(native_roots)==1,"unique_owned_session")
        if startup is None:
            startup=effective_dflash(native_roots[0]/"requests-private.jsonl",args.context_limit)
            p.write(out/"effective-runtime.json",startup)
        native=result.get("native",{})
        if native.get("status")=="VERIFIED":
            spec=native.get("speculative")
            p.check(isinstance(spec,dict) and spec.get("backend")=="dflash2","actual_dflash2_request")
        return result
    try:
        with patch.object(specialist_runtime,"_cleanup",retain),patch.object(specialist_runtime,"scratch",observe_scratch):
            with managed_text_client(lifecycle,resource,timeout_s=600.,wire_protocol="ninfer_messages") as client:
                runtime=client.execution_receipt
                p.check(runtime is not None and runtime["requested_speculative"]=={
                    "backend":"dflash2","draft_tokens":7,"proposal_head":"full","length_policy":"adaptive"},
                    "screen_dflash2_configuration")
                p.write(out/"runtime-identity.json",runtime)
                cases=list(frozen["comparator"]["cases"])
                rng.shuffle(cases)
                # Run both anchors first on the actual new artifact. Alternate
                # order by case; subsequent treatment order is counterbalanced.
                variants=["A1","A2","A3","B2","B4"]
                rng.shuffle(variants)
                schedule=[(case,k) for i,case in enumerate(cases)
                          for k in (("K1","K0") if i%2 else ("K0","K1"))]
                schedule.extend((case,variants[(i+j)%len(variants)]) for i,case in enumerate(cases)
                                for j in range(len(variants)))
                p.write(out/"comparator-schedule.json",[{"id":c["id"],"cell":k} for c,k in schedule])
                for i,(case,k) in enumerate(schedule):
                    transformed,exercised=comparator_case(case,k)
                    if not exercised:
                        baseline=next(r for r in results["K1"] if r["request"]==case["id"])
                        row=deepcopy(baseline)
                        row.update(cell=k,reused_unchanged=True,elapsed_s=0.)
                        results[k].append(row)
                        continue
                    p.check(digest(transformed["messages"])==frozen["variants"][f'{k}:{case["id"]}']["message_sha256"],
                            "frozen_comparator_treatment")
                    results[k].append(acquire_one(client,transformed,k,out/f"compare-{i:02d}",COMPARATOR[k]))
                scores={}
                for k,runs in results.items():
                    score=p.score(runs,results["K1"])
                    actual=[r for r in runs if not r.get("reused_unchanged")]
                    score["changed_requests"]=len(actual)
                    score["unchanged_reused_requests"]=len(runs)-len(actual)
                    score["actual_native_forced_calls"]=sum(
                        r.get("native",{}).get("forced_close") is True for r in actual)
                    score["actual_native_verified_calls"]=sum(
                        r.get("native",{}).get("status")=="VERIFIED" for r in actual)
                    score["native_complete"]=all(r.get("native",{}).get("status")=="VERIFIED" for r in actual)
                    score["matched_k0"]=p.score(runs,results["K0"])
                    score["eligible"]=bool(score["eligible"] and score["matched_k0"]["eligible"] and
                                           score["native_complete"] and actual)
                    scores[k]=score
                repeat_cell=finalist(scores)
                p.write(out/"comparator-first.json",{"scores":scores,"repeat_finalist":repeat_cell,
                        "not_bcal_selection":True})
                repeat_cases=[c for c in cases if c["id"] in frozen["repeat_requests"]]
                for k in ["K1"]+([repeat_cell] if repeat_cell else []):
                    repeats[k]=[]
                    for i,case in enumerate(repeat_cases):
                        transformed,exercised=comparator_case(case,k)
                        # Repeat the full predeclared request even if B2 is a
                        # no-op: explicitly same-orientation noise control.
                        repeats[k].append(acquire_one(client,transformed,k,out/f"repeat-{k}-{i}",COMPARATOR[k]))
                p.write(out/"comparator-repeats.json",{k:p.repeat_comparison(results[k],runs)
                        for k,runs in repeats.items()})
                p.write(out/"order-probe.json",p.repeat_comparison(results["K1"],results["B4"]))
                cases=list(frozen["proposal_cases"])
                rng.shuffle(cases)
                variants=list(PROPOSER)
                rng.shuffle(variants)
                schedule=[(case,variants[(i+j)%len(variants)]) for i,case in enumerate(cases)
                          for j in range(len(variants))]
                p.write(out/"proposer-schedule.json",[{"id":c["id"],"cell":k} for c,k in schedule])
                for i,(case,k) in enumerate(schedule):
                    transformed=proposal_case(case,k)
                    p.check(digest(transformed["messages"])==frozen["variants"][f'{k}:{case["id"]}']["message_sha256"],
                            "frozen_proposal_treatment")
                    generated[k].append(acquire_one(client,transformed,k,out/f"proposal-{i:02d}",
                        PROPOSER[k],projector=proposal_projection))
                proposal_assessment(out,frozen,generated)
                actual=[r for runs in [*results.values(),*repeats.values(),*generated.values()]
                        for r in runs if not r.get("reused_unchanged")]
                counts=[r["native"]["speculative"] for r in actual
                        if r.get("native",{}).get("status")=="VERIFIED"]
                p.write(out/"speculation-summary.json",{
                    "verified_calls":len(counts),"actual_calls":len(actual),
                    "rounds":sum(v.get("rounds",0) for v in counts),
                    "proposed_tokens":sum(v.get("proposed_tokens",0) for v in counts),
                    "accepted_tokens":sum(v.get("accepted_tokens",0) for v in counts),
                    "committed_draft_tokens":sum(v.get("committed_draft_tokens",0) for v in counts),
                    "fallback_steps":sum(v.get("fallback_steps",0) for v in counts),
                    "bypass_steps":sum(v.get("bypass_steps",0) for v in counts),
                    "active_speculation_observed":any(v.get("rounds",0)>0 for v in counts)})
    finally:
        p.write(out/"lifecycle.json",{"runtime":runtime,"selected_stages":lifecycle.selected_stages})
        p.write(out/"comparator-results-private.json",{"first":results,"repeats":repeats})
        p.write(out/"proposal-results-private.json",generated)
    p.authenticate_source(args.expected_head)
    print(json.dumps({"comparison_calls":sum(not r.get("reused_unchanged") for v in results.values() for r in v),
                      "repeat_calls":sum(map(len,repeats.values())),"proposal_calls":sum(map(len,generated.values())),
                      "proposal_grades_pending":True,"production_admission":False}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","run"))
    for name in ("expected-head","labels","ordinary-root","semantic-join","output-dir"):
        parser.add_argument("--"+name,required=True,type=str if name=="expected-head" else Path)
    parser.add_argument("--glossary")
    parser.add_argument("--frozen",type=Path)
    parser.add_argument("--freeze-sha256")
    parser.add_argument("--resources",type=Path)
    parser.add_argument("--lifecycle",type=Path)
    parser.add_argument("--context-limit",type=int)
    args=parser.parse_args()
    os.umask(0o077)
    p.authenticate_source(args.expected_head)
    v24=p.load_v24()
    doc=freeze(args,v24)
    if args.mode=="freeze":
        args.output_dir.mkdir(mode=0o700,exist_ok=False)
        path=args.output_dir/"screen-freeze-private.json"
        p.write(path,doc)
        print(json.dumps({"path":str(path),"sha256":p.sha_file(path),
                          "comparator_requests":9,"proposal_requests":6,"proposal_owners":63}))
        return
    p.check(all((args.frozen,args.freeze_sha256,args.resources,args.lifecycle,args.context_limit)),
            "required_run_inputs")
    p.check(args.context_limit>p.CAP,"context_limit")
    p.check(p.sha_file(args.frozen)==args.freeze_sha256 and
            p.read(args.frozen)==json.loads(json.dumps(doc,ensure_ascii=False)),"exact_screen_freeze")
    run(args,doc,v24)


if __name__=="__main__":
    main()

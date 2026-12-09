"""Issue #73 fixed-alternative experiment using current native comparator authority.

A is the exact retained keyed request (or an explicitly bounded-context
stratum); B is the canonical narrative projection; C is an extractive
non-narrative length control; D deliberately misattributes valid arcs.
No historical comparator answer or destination reference is sent to the
model. Comparator-only decisions are not delivered production outputs.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import time

from nvidia_transcribe import narrative_context as nc, connected_units
from nvidia_transcribe.recording_context import RecordingContext, digest, encode
from nvidia_transcribe.review_execution import ReviewProgress, comparison_ownership, keyed_decisions
from nvidia_transcribe.review_projection import replay_comparisons
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig
from scripts.evaluate_semantic_review import admit_baseline_contract
from scripts.semantic_evidence import admit_source
from scripts.qualify_comparator_controls import fixture
from scripts import reference_qc as qc

ARMS = ("A","B","C","D")
CAP = 8192
BUDGET = 1024
MAX_BATCHES = 8
SCHEMA = "nemovox-narrative-experiment/v1"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def plan(contract, checkpoint, *, context_max_bytes=None, max_batches=MAX_BATCHES):
    """Select whole, final-contract-bound request batches without reading labels."""
    require(type(max_batches) is int and 1 <= max_batches <= MAX_BATCHES, "Invalid batch cap")
    require(context_max_bytes is None or 1024 <= context_max_bytes < 160000, "Invalid bounded stratum")
    admit_baseline_contract(contract)
    review = contract["translation_review"]
    require(review["status"] in ("completed","completed_with_deferred_comparisons","completed_with_deferred_evidence"),
            "Ineligible baseline status")
    require(review["review_policy"]["wire_protocol"] == "ninfer_messages"
            and (review.get("semantic_processing") or {}).get("narrative_context","off") == "off"
            and (review.get("semantic_processing") or {}).get("meaning_policy","standard") == "standard",
            "Not the strict native operational control")
    effective = review["effective_comparison"]
    require(effective["max_tokens"] == CAP and effective["thinking_budget"] == BUDGET
            and effective["reasoning_effort"] == "xhigh" and effective["strict_reasoning_effort"] is True
            and effective.get("retry_max_tokens") is None, "Comparator controls differ from frozen protocol")
    replay = replay_comparisons(contract, checkpoint)
    rows = contract["utterances"]
    media_sha = contract["source"]["content_sha256"]
    view = nc.source_input(rows, contract["source_language"], media_sha)
    ctx = RecordingContext(rows, "bilingual", 160000)
    bounded = RecordingContext(rows, "bilingual", context_max_bytes) if context_max_bytes else None
    row_index = {connected_units.uid(r): i for i,r in enumerate(rows)}
    groups = {}
    for case in replay["decisions"]:
        key = (case["batch_key"],case["request_sha256"])
        groups.setdefault(key,[]).append(case)
    batches = []
    used = set()
    for (batch,ref), cases in sorted(groups.items(),key=lambda x:digest(list(x[0]))):
        request = checkpoint["records"][batch]["record"]["requests"][ref]
        messages = deepcopy(request["messages"])
        payload = json.loads(messages[-1]["content"])
        aliases, passage, members = comparison_ownership(payload,request["schema"])
        if set(members) != {c["owner"] for c in cases} or used.intersection(members):
            continue
        indices = [row_index[r["utterance_id"]] for r in passage]
        lo, hi = min(indices), max(indices)+1
        if payload.get("recording_context") != ctx.for_targets(lo,hi):
            continue
        if bounded:
            altered = bounded.for_targets(lo,hi)
            if altered["coverage"] != "bounded":
                continue
            payload["recording_context"] = altered
            messages[-1]["content"] = encode(payload)
        case_rows = [{"id":c["owner"],"rows":[{"id":r["id"],"start":r["source_start"],
                     "end":r["source_end"],"original":r["primary"],"proposal":r["proposal"]}
                     for r in c["allocation"]]} for c in cases]
        batches.append({"request_sha256":ref,"messages":messages,"schema":request["schema"],
                        "cases":case_rows,"coverage":payload["recording_context"]["coverage"]})
        used.update(members)
        if len(batches)==max_batches:
            break
    require(batches,"No whole exact-current fixed-alternative batches admitted")
    qc.validate_cases([c for b in batches for c in b["cases"]])
    return {"schema":SCHEMA,"scope":"comparator_only","view":view,
            "resource_fingerprint":review["resource_fingerprint"],
            "effective_comparison":effective,"context_max_bytes":context_max_bytes,
            "max_batches":max_batches,"batches":batches,"requested_arms":list(ARMS),
            "quality_authority":"none_diagnostic_only"}


def variant_messages(base, catalog, receipt, view):
    b = nc.condition(base,catalog,receipt)
    payload = json.loads(b[-1]["content"])
    note = payload["narrative_context"]
    # No C/D material is accepted by the production catalog validator.
    # D keeps every literal citation intact and perturbs only owner links.
    wrong = deepcopy(payload)
    links = wrong["narrative_context"]["owned_arcs"]
    all_ids = [r["arc_id"] for r in note["arcs"]]
    changed = False
    admissible = True
    for k, refs in links.items():
        if not refs:
            continue
        other = [x for x in all_ids if x not in refs]
        if len(other) < len(refs):
            admissible = False
            break
        links[k] = other[:len(refs)]
        changed = True
    d = deepcopy(b) if admissible and changed else None
    if d:
        d[-1]["content"] = encode(wrong)

    # C uses literal non-narrative source excerpts, not translations, labels,
    # arc descriptions or another answer key. Match additional wire bytes
    # within 10%; no invented padding or repeated source to force the match.
    target = len(encode(note).encode("utf-8"))
    excerpts = []
    best = None
    best_delta = float("inf")
    for row in sorted(view["rows"],key=lambda r:digest(r["id"])):
        text = row["source"].strip()
        if not text:
            continue
        text = text[:400]
        excerpt = {"id":row["id"],"quote":text,"row_sha256":digest(row)}
        excerpts.append(excerpt)
        candidate = {"status":"source_excerpt_control","excerpts":deepcopy(excerpts),
                     "source_sha256":digest(view)}
        delta = abs(len(encode(candidate).encode("utf-8"))-target)
        if delta < best_delta:
            best_delta, best = delta, candidate
        if len(encode(candidate).encode("utf-8")) > 1.1*target:
            break
    c = None
    if best is not None and best_delta <= .1*target:
        c = deepcopy(b)
        c_payload = deepcopy(payload)
        c_payload["narrative_context"] = best
        c[-1]["content"] = encode(c_payload)
    return {"A":base,"B":b,"C":c,"D":d}


def private_root(path):
    p=Path(path)
    p.mkdir(mode=0o700,parents=False,exist_ok=False)
    return p


def cost_receipt(value):
    keys=("session_id","client_request_id","response_id","http_request_id",
          "request_sha256","response_sha256","native_log_sha256","native_start_sha256",
          "native_request_id","engine_request_id","max_tokens",
          "thinking_budget_sent","reasoning_effort_sent","stop_reason",
          "prompt_tokens","uncached_prompt_tokens","cached_prompt_tokens","output_tokens",
          "computed_prefill_tokens","model_thinking_tokens","thinking_control_tokens",
          "reported_thinking_tokens","wall_s")
    required=set(keys)-{"reported_thinking_tokens"}
    require(required <= set(value), "Incomplete native cost receipt")
    return {k:value.get(k) for k in keys}


def cost_comparison(cost,catalog):
    a={v["batch"]:v for v in cost["A"]}
    b={v["batch"]:v for v in cost["B"]}
    common=sorted(set(a)&set(b))
    if not common:
        return {"status":"NOT_ESTABLISHED","matched_batches":0}
    def work(receipt):
        return receipt["uncached_prompt_tokens"]+receipt["output_tokens"]
    baseline=sum(work(a[i]["receipt"]) for i in common)
    treated=sum(work(b[i]["receipt"]) for i in common)+sum(work(x) for x in catalog)
    base_wall=sum(a[i]["wall_s"] for i in common)
    treated_wall=sum(b[i]["wall_s"] for i in common)+sum(x["wall_s"] for x in catalog)
    return {"status":"MEASURED_DIAGNOSTIC","matched_batches":len(common),
            "baseline_uncached_plus_output":baseline,"treated_plus_catalog_uncached_plus_output":treated,
            "baseline_wall_s":base_wall,"treated_plus_catalog_wall_s":treated_wall,
            "token_ratio":treated/baseline if baseline else None,
            "wall_ratio":treated_wall/base_wall if base_wall else None,
            "within_predeclared_cost_screen":bool(baseline and base_wall and treated<=2*baseline and treated_wall<=2*base_wall)}


def live(args, frozen):
    root=private_root(args.output_dir)
    qc.write_new(root/"plan.json", frozen)
    resource=load_model_resources(args.model_resources).resolve("translation_review")
    require(resource.adapter=="ninfer_qwen4","Wrong native resource adapter")
    manager=ModelLifecycle()
    cases=[c for batch in frozen["batches"] for c in batch["cases"]]
    evaluation={"scope":"comparator_only","media_sha256":frozen["view"]["media_sha256"],
                "plan_sha256":digest(frozen),"cases":cases,
                "requested_arms":list(ARMS),"arms":{arm:{} for arm in ARMS}}
    start=time.monotonic()
    cost={arm:[] for arm in ARMS}
    with managed_text_client(manager,resource,timeout_s=600.,reasoning_effort="xhigh",
                             wire_protocol="ninfer_messages") as client:
        require(client.execution_fingerprint == frozen["resource_fingerprint"],
                "Runtime differs from actual frozen control")
        checkpoint=root/"catalog-checkpoint.json"
        client.bind_native_attempt_journal(checkpoint)
        qc.write_new(root/"runtime.json",{"fingerprint":client.execution_fingerprint,
                                           "receipt":client.execution_receipt})
        progress=ReviewProgress(checkpoint,False)
        t=time.monotonic()
        catalog, receipt, attempts=nc.acquire(client,progress,frozen["view"],client.execution_fingerprint)
        require(len(attempts)==1,"Unexpected catalog physical request denominator")
        qc.write_new(root/"catalog-summary.json",{"receipt_sha256":receipt,
                     "catalog_sha256":digest(catalog),"admitted_arcs":len(catalog["arcs"]),
                     "rejected_arcs":catalog["rejected_arcs"],"elapsed_s":time.monotonic()-t,
                     "attempts":attempts})
        for i,batch in enumerate(frozen["batches"]):
            messages=variant_messages(batch["messages"],catalog,receipt,frozen["view"])
            # Deterministic cyclic order distributes order/cache position.
            order=list(ARMS[i%4:]+ARMS[:i%4])
            for arm in order:
                rows=batch["cases"]
                if messages[arm] is None or (arm=="B" and not catalog["arcs"]):
                    evaluation["arms"][arm].update({case["id"]:{"status":"blocked"} for case in rows})
                    continue
                wire=messages[arm]
                aliases,_,members=comparison_ownership(json.loads(wire[-1]["content"]),batch["schema"])
                require(set(members)=={c["id"] for c in rows},"Arm owner changed")
                req={"messages":wire,"schema":batch["schema"],"max_tokens":CAP,
                     "thinking_budget":BUDGET,"reasoning_effort":"xhigh"}
                prefix=root/(f"{i:02d}-{arm}")
                qc.write_new(prefix.with_suffix(".intent.json"),req)
                t=time.monotonic()
                response=client.complete(messages=wire,max_tokens=CAP,temperature=0.,
                    response_format={"type":"json_schema","schema":batch["schema"]},
                    reasoning_effort="xhigh",thinking_budget=BUDGET,
                    strict_reasoning_effort=True,stop_on_whitespace_loop=True)
                elapsed=time.monotonic()-t
                qc.write_new(prefix.with_suffix(".response.json"),{"response":response,"elapsed_s":elapsed})
                physical=response.get("_client_request_diagnostics",{}).get("completion_attempts",[])
                require(len(physical)==1,"Unexpected physical request denominator")
                cost[arm].append({"batch":i,"wall_s":elapsed,"receipt":cost_receipt(physical[0])})
                try:
                    decisions=keyed_decisions(response,aliases)
                except (ValueError,TypeError,KeyError,IndexError):
                    evaluation["arms"][arm].update({case["id"]:{"status":"invalid"} for case in rows})
                    continue
                for case in rows:
                    verdict=decisions[case["id"]]
                    choice=verdict["choice"]
                    evaluation["arms"][arm][case["id"]]={"status":"complete","choice":choice,
                        "request_sha256":digest(req),"response_sha256":digest(response),
                        "selected":[r[choice] for r in case["rows"]]}
    # Release is part of completion. No reference operation before this seal.
    seal=qc.freeze(evaluation)
    qc.write_new(root/"evaluation.json",evaluation)
    qc.write_new(root/"seal.json",seal)
    stats={}
    for arm,results in evaluation["arms"].items():
        stats[arm]=dict(Counter(r["status"] for r in results.values()))
        stats[arm]["flips_from_A"]=sum(v["status"]=="complete"
            and evaluation["arms"]["A"][uid]["status"]=="complete"
            and v["choice"]!=evaluation["arms"]["A"][uid]["choice"] for uid,v in results.items())
    catalog_cost=[cost_receipt(a) for a in attempts]
    qc.write_new(root/"cost.json",{"arms":cost,"catalog":catalog_cost,
        "scope":"native_correlated_physical_requests_not_latency_controlled",
        "B_vs_A_matched_cost":cost_comparison(cost,catalog_cost)})
    qc.write_new(root/"summary.json",{"scope":"diagnostic_only_no_labels_no_delivery",
                "seal_sha256":digest(seal),"owners":len(cases),"arms":stats,
                "elapsed_s":time.monotonic()-start})
    return 0


def synthetic(args):
    root=private_root(args.output_dir)
    rows,proposals=fixture()
    media=digest([r["source_text"] for r in rows])
    resource=load_model_resources(args.model_resources).resolve("translation_review")
    require(resource.adapter=="ninfer_qwen4","Wrong native resource adapter")
    manager=ModelLifecycle()
    for arm in ("A","B"):
        with managed_text_client(manager,resource,timeout_s=600.,reasoning_effort="xhigh",
                                 wire_protocol="ninfer_messages") as client:
            class Controlled:
                def __getattr__(self,name):
                    return getattr(client,name)
                def complete(self,**kw):
                    payload=json.loads(kw["messages"][-1]["content"])
                    if "target_utterances" in payload:
                        return {"choices":[{"finish_reason":"stop","message":{"content":json.dumps(
                            {"reviews":[proposals[t["utterance_id"]] for t in payload["target_utterances"]]})}}]}
                    return client.complete(**kw)
            cfg=TranslationReviewConfig(profile="balanced",wire_protocol="ninfer_messages",
                base_url=resource.endpoint,model=resource.model,resource_fingerprint=resource.fingerprint(),
                thinking_budget=2048,reasoning_effort="xhigh",max_tokens=CAP,
                max_evidence_requests_per_batch=0,semantic_processing=SemanticProcessingConfig(
                    narrative_context="source" if arm=="B" else "off"))
            out,report=review_translated_utterances(rows,source_language="fr",config=cfg,
                text_client=Controlled(),checkpoint_path=root/(arm+".checkpoint.json"),resume=False,
                recording_media_sha256=media)
        qc.write_new(root/(arm+".selected.json"),out)
        qc.write_new(root/(arm+".summary.json"),report)
        require(report["status"]=="completed","Synthetic canonical review not complete")
        for old,new in zip(rows,out,strict=True):
            require(all(old[k]==new[k] for k in ("id","source_text","source_start","source_end",
                                                "speaker_id","machine_translated_text")),
                    "Synthetic canonical source/MT changed")
    return 0


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    for name in ("prepare","run","synthetic"):
        cmd=sub.add_parser(name)
        cmd.add_argument("--source-root",required=True)
        cmd.add_argument("--expected-commit",required=True)
        if name!="synthetic":
            for arg in ("contract","contract-sha256","checkpoint","checkpoint-sha256"):
                cmd.add_argument("--"+arg,required=True)
            cmd.add_argument("--plan",required=True)
        if name=="prepare":
            cmd.add_argument("--context-max-bytes",type=int)
            cmd.add_argument("--max-batches",type=int,default=MAX_BATCHES)
        else:
            cmd.add_argument("--model-resources",required=True)
            cmd.add_argument("--output-dir",required=True)
            cmd.add_argument("--confirm-live",action="store_true",required=True)
        if name=="run":
            cmd.add_argument("--plan-sha256",required=True)
    a=p.parse_args(argv)
    admit_source(a.source_root,a.expected_commit)
    for module in (nc,qc):
        require(Path(module.__file__).resolve().is_relative_to(Path(a.source_root).resolve()),"Wrong experiment import")
    if a.command=="synthetic":
        return synthetic(a)
    require(qc.sha_file(a.contract)==a.contract_sha256 and qc.sha_file(a.checkpoint)==a.checkpoint_sha256,
            "Retained input digest mismatch")
    contract=qc.read(a.contract)
    checkpoint=qc.read(a.checkpoint)
    if a.command=="prepare":
        prepared=plan(contract,checkpoint,context_max_bytes=a.context_max_bytes,max_batches=a.max_batches)
        qc.write_new(a.plan,prepared)
        print(json.dumps({"plan_sha256":digest(prepared),"batches":len(prepared["batches"]),
                          "owners":sum(len(b["cases"]) for b in prepared["batches"])}))
        return 0
    prepared=qc.read(a.plan)
    require(digest(prepared)==a.plan_sha256 and prepared==plan(contract,checkpoint,
             context_max_bytes=prepared["context_max_bytes"],max_batches=prepared["max_batches"]),
            "Frozen plan does not match exact retained inputs")
    return live(a,prepared)


if __name__=="__main__":
    raise SystemExit(main())

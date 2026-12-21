"""Finite issue-78 review qualification; no acquisition, research sweep or deployment."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import time

from nvidia_transcribe import connected_units, practical_context
from nvidia_transcribe.delivery_validation import render_inventory
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.qwen4_runtime import Qwen4Snapshot
from nvidia_transcribe.selected_models import QWEN4
from nvidia_transcribe.recording_context import RecordingContext, digest
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.review_projection import replay_comparisons
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig
from nvidia_transcribe.subtitles import SubtitleConfig, render_subtitles
from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances
from scripts.evaluate_semantic_review import admit_baseline_contract
from scripts.native_cost_receipt import cost_receipt
from scripts.reference_qc import read, require, sha_file, write_new, is_sha
from scripts.semantic_evidence import admit_source, mt_inventory

SCHEMA = "nemovox-78-practical-qualification/v1"
HISTORICAL_RUNTIME = "0c2e2a7914b1e45594362f0356e1cd7107857f5fb94896449876b79bf3c36598"
ARM = {"reserved":12, "native_wall_s":240, "work_tokens":180000, "wall_s":360}
TOTAL = {"reserved":72, "native_wall_s":900, "work_tokens":600000, "wall_s":1800}
LANGUAGES = ("ja","zh","fr")


def private_dir(path):
    path = Path(path)
    path.mkdir(mode=0o700, parents=False, exist_ok=False)
    return path


def stable_read(path, expected):
    require(is_sha(expected), "Expected explicit file digest")
    require(sha_file(path)==expected, "Frozen input mismatch")
    result=read(path)
    require(sha_file(path)==expected, "Input changed during read")
    return result


def window(rows):
    """Pre-outcome center-window selection; no English, prior decisions or labels."""
    groups=connected_units.groups(rows)
    candidates=[]
    for a in range(len(groups)):
        indices=[]
        for group in groups[a:]:
            if len(indices)+len(group)>12:
                break
            indices+=group
            if len(indices)>=6 and all(
                type(rows[i].get("source_start")) in (float,int)
                and type(rows[i].get("source_end")) in (float,int)
                and math.isfinite(rows[i]["source_start"]) and math.isfinite(rows[i]["source_end"])
                and rows[i]["source_end"]>rows[i]["source_start"] for i in indices):
                candidates.append((abs(indices[0]+indices[-1]-(len(rows)-1)),
                                   -len(indices),indices[0],tuple(indices)))
    require(candidates, "No complete timed 6-12-occurrence window")
    return list(min(candidates)[-1])


def admitted(item):
    for name in ("contract","checkpoint","media"):
        require(is_sha(item.get(name+"_sha256")), "Missing immutable input digest")
    require(item["media_sha256"]==item.get("parent_media_sha256"), "Derived or unknown parent")
    require(item.get("lineage")=="original_recording", "Original recording lineage required")
    contract=stable_read(item["contract"],item["contract_sha256"])
    checkpoint=stable_read(item["checkpoint"],item["checkpoint_sha256"])
    require(contract.get("source_language")==item["language"],"Language mismatch")
    require((contract.get("source") or {}).get("content_sha256")==item["media_sha256"],
            "Media identity mismatch")
    require((contract.get("validation_overlay") or {}).get("status")!="applied", "Viewing overlay")
    require(not any(r.get("condensation_applied") for r in contract["utterances"]), "Condensation overlay")
    admit_baseline_contract(contract,item["media"])
    require(sha_file(item["media"])==item["media_sha256"], "Actual media mismatch")
    receipt=mt_inventory(contract,checkpoint)
    require(receipt["state"]=="validated_with_checkpoint", "Complete retained MT proof required")
    require(all(connected_units.native(r) and isinstance(r.get("machine_translated_text"),str)
                and r["machine_translated_text"].strip() for r in contract["utterances"]),
            "Incomplete native primary translation")
    return contract, receipt


def select_available(inventory):
    """Read-only admission of each available language, including pre-preparation."""

    require(inventory.get("schema")==SCHEMA and inventory.get("exposure_inventory_complete") is True,
            "Unestablished exposure inventory")
    exposures=inventory["exposed"]
    require(exposures and all(is_sha(x.get("parent_media_sha256")) and is_sha(x.get("evidence_sha256"))
                for x in exposures),"Known exposure identities and evidence required")
    prior={x["parent_media_sha256"] for x in exposures}
    require(isinstance(inventory.get("scope"),str) and inventory["scope"].strip(),
            "Missing exposure search scope")
    chosen=[]; rejected=[]
    for lang in LANGUAGES:
        items=sorted((x for x in inventory["inputs"] if x.get("language")==lang),
                     key=lambda x:(x.get("parent_media_sha256",""),x.get("contract_sha256","")))
        for item in items:
            parent=item.get("parent_media_sha256")
            if parent in prior or any(x["parent_media_sha256"]==parent for x in chosen):
                rejected.append({"language":lang,"parent_media_sha256":parent,"reason":"exposed_or_duplicate"})
                continue
            try:
                require(is_sha(item.get("lineage_evidence_sha256")), "Missing lineage evidence")
                contract,receipt=admitted(item)
                indices=window(contract["utterances"])
            except (ValueError,KeyError,TypeError,OSError) as exc:
                rejected.append({"language":lang,"parent_media_sha256":parent,"reason":type(exc).__name__})
                continue
            chosen.append({**{k:item[k] for k in ("language","contract","checkpoint","media",
                "contract_sha256","checkpoint_sha256","media_sha256","parent_media_sha256",
                "lineage","lineage_evidence_sha256")},
                "indices":indices,"owners":[connected_units.uid(contract["utterances"][i]) for i in indices],
                "mt_receipt_sha256":digest(receipt)})
            break
    return chosen,rejected


def select(inventory):
    """Scored-plan admission always requires both independent JA and ZH."""
    chosen,rejected=select_available(inventory)
    for lang in ("ja","zh"):
        require(any(x["language"]==lang for x in chosen), "Required independent "+lang+" unavailable")
    return chosen,rejected


def runtime_projection(snapshot):
    """Path-free component commitments for diagnosing rolling observations."""
    receipt=snapshot.receipt()
    return {"identity":snapshot.identity,"binding":snapshot.binding,
            "policy":receipt["policy"],"files":receipt["files"],
            "path_sha256":{name:digest(obj.path) for name,obj in
                (("engine",snapshot.engine),("config",snapshot.config),("checkpoint",snapshot.checkpoint))},
            "cwd_sha256":digest(snapshot.cwd),"observed_source":snapshot.observed_source,
            "declared_context_limit":snapshot.context_limit}


def observe_runtime(resource, evidence_path):
    """Admit the current valid installation; historical identity is diagnostic."""
    first=Qwen4Snapshot.observe(resource)
    first.check(content=True)
    a=runtime_projection(first)
    second=Qwen4Snapshot.observe(resource)
    second.check(content=True)
    b=runtime_projection(second)
    changed = [k for k in a if a[k] != b[k]]
    write_new(evidence_path,{"historical_identity":HISTORICAL_RUNTIME,
        "prior_blocked_observed_identity":"3e8bf93aa79931930e9c05ee5796d17f62ff45b680e6e5349bbd636d68c07aa8",
        "observations":[a,b],"changed_components":changed,
        "selected_identity":None if changed else b["identity"],
        "status":"blocked_installation_drift" if changed else "admitted"})
    # A new operator installation may be admitted between campaigns, not
    # during one admission. These observations never read checkpoint bytes.
    require(not changed, "Installation changed during campaign admission")
    return b


def require_campaign_runtime(client, expected):
    receipt=client.execution_receipt
    require(isinstance(receipt,dict)
            and expected.get("policy")==QWEN4["identity_policy"]==receipt.get("policy")
            and client.execution_fingerprint==expected.get("identity")
            and receipt.get("identity")==expected.get("identity")
            and receipt.get("binding")==expected.get("binding")
            and receipt.get("files")==expected.get("files"),
            "Frozen campaign runtime drift")


def prepare(args):
    source=admit_source(args.root,args.commit)
    inventory=stable_read(args.inventory,args.inventory_sha256)
    chosen,rejected=select(inventory)
    require(is_sha(args.registry_sha256) and sha_file(args.registry)==args.registry_sha256,"Frozen registry drift")
    resource=load_model_resources(args.registry).resolve("translation_review",require_local_paths=True)
    runtime=observe_runtime(resource,Path(args.plan).with_name("runtime-observation.json"))
    require(sha_file(args.registry)==args.registry_sha256,"Frozen registry drift")
    result={"schema":SCHEMA,"registry_sha256":args.registry_sha256,"runtime":runtime,"source":source,"inventory_sha256":args.inventory_sha256,
            "exposure_sha256":digest(inventory["exposed"]),"specimens":chosen,
            "rejections":rejected,"arm_limits":ARM,"total_limits":TOTAL,
            "order":{x["language"]:["practical","ordinary"] if x["language"]=="zh"
                     else ["ordinary","practical"] for x in chosen},
            "assessment":"blinded_source_relative_distinct_model_mediated_not_human",
            "scope":"matched retained source/MT; integrated review comparison; text-only"}
    write_new(args.plan,result)


def primary_rows(contract):
    rows=deepcopy(contract["utterances"])
    for row in rows:
        for k in list(row):
            if k.startswith(("translation_review","translation_comparison","translation_comparative_review")) or k=="translation_unit":
                row.pop(k)
        row["translated_text"]=row["machine_translated_text"]
        row["translation_review_status"]="off"
    connected_units.bind_selected_units(rows,connected_units.groups(rows),
                                        {connected_units.uid(r) for r in rows})
    return rows


def immutable(row):
    return {k:v for k,v in row.items() if k not in ("translated_text","translation_unit")
            and not k.startswith(("translation_review","translation_comparison","translation_comparative_review"))}


class Budget:
    """Reserve physical attempts before dispatch; persist exact terminal projections."""
    def __init__(self, client, directory, all_costs, started):
        self.client=client
        self.directory=directory
        self.all_costs=all_costs
        self.started=started
        self.arm_started=time.monotonic()
        self.cost={"reserved":0,"native_wall_s":0.0,"work_tokens":0}
        self.stop=False
        self.receipts=[]
        self.calls=0

    def __getattr__(self,name):
        return getattr(self.client,name)

    def complete(self,**kwargs):
        reservation=1+int(kwargs.get("retry_max_tokens") is not None)
        require(not self.stop and self.cost["reserved"]+reservation<=ARM["reserved"]
                and self.all_costs["reserved"]+reservation<=TOTAL["reserved"],
                "Physical-attempt budget exhausted")
        require(time.monotonic()-self.arm_started<ARM["wall_s"]
                and time.monotonic()-self.started<TOTAL["wall_s"],"Elapsed-time budget exhausted")
        for field in ("native_wall_s","work_tokens"):
            require(self.cost[field]<ARM[field] and self.all_costs[field]<TOTAL[field],
                    "Native cost ceiling reached")
        self.calls+=1
        self.cost["reserved"]+=reservation
        self.all_costs["reserved"]+=reservation
        prefix=self.directory/("call-%03d"%self.calls)
        write_new(prefix.with_suffix(".intent.json"),{"reservation":reservation,
                  "request_sha256":digest(kwargs)})
        try:
            result=self.client.complete(**kwargs)
            attempts=[cost_receipt(x) for x in result["_client_request_diagnostics"]["completion_attempts"]]
            require(0<len(attempts)<=reservation,"Physical attempts exceed reservation")
            for a in attempts:
                require(all(type(a[k]) in (int,float) and math.isfinite(a[k]) and a[k]>=0
                            for k in ("uncached_prompt_tokens","output_tokens","wall_s")),
                        "Invalid native cost receipt")
                self.cost["native_wall_s"]+=a["wall_s"]
                self.all_costs["native_wall_s"]+=a["wall_s"]
                work=a["uncached_prompt_tokens"]+a["output_tokens"]
                self.cost["work_tokens"]+=work
                self.all_costs["work_tokens"]+=work
            self.receipts.extend(attempts)
            write_new(prefix.with_suffix(".terminal.json"),{"attempts":attempts})
        except BaseException as exc:
            self.stop=True
            write_new(prefix.with_suffix(".failure.json"),{"type":type(exc).__name__})
            raise
        self.stop=any(self.cost[k]>=ARM[k] or self.all_costs[k]>=TOTAL[k]
                      for k in ("native_wall_s","work_tokens"))
        return result


def lifecycle_projection(receipts):
    fields=("identity","model","private_config_sha256","startup_s","wall_s","ready",
            "endpoint","authentication","authentication_checks",
            "stage_completed","gpu_restored","gpu_release_basis","minimum_free_mib",
            "before_free_mib","after_free_mib","sampled_owned_peak_mib",
            "sampled_device_peak_mib","sample_count","sample_errors",
            "before_nonowned_known_mib","after_nonowned_known_mib")
    return [{k:x.get(k) for k in fields} for x in receipts]


def arm_run(root,item,contract,arm,resource,expected_runtime,totals,started):
    directory=private_dir(root/arm)
    rows=primary_rows(contract); targets=set(item["owners"])
    cfg=TranslationReviewConfig(profile="balanced",max_tokens=8192,
        max_evidence_requests_per_batch=0,semantic_processing=(
            SemanticProcessingConfig(staged_selection=True,comparison_context="practical")
            if arm=="practical" else SemanticProcessingConfig()))
    lifecycle=ModelLifecycle()
    ckpt=directory/"checkpoint.json"
    begin=time.monotonic()
    budget=None
    try:
        with managed_text_client(lifecycle,resource,timeout_s=180,
                                 reasoning_effort="xhigh") as client:
            identity=client.execution_fingerprint
            runtime=client.execution_receipt
            write_new(directory/"runtime-admission.json",{"expected_identity":expected_runtime["identity"],
                "identity":identity,"binding":runtime["binding"],"files":runtime["files"],
                "observed_source":runtime["observed_source"]})
            require_campaign_runtime(client,expected_runtime)
            budget=Budget(client,directory,totals,started)
            output,report=review_translated_utterances(deepcopy(rows),source_language=item["language"],
                config=cfg,text_client=budget,checkpoint_path=ckpt,resume=False,
                target_utterance_ids=targets,recording_media_sha256=item["media_sha256"])
    finally:
        write_new(directory/"lifecycle.json",lifecycle_projection(lifecycle.selected_stages))
        if budget is not None:
            write_new(directory/"native-cost.json",{"cost":budget.cost,"attempts":budget.receipts,
                "wall_s":time.monotonic()-begin})
    require(report["status"]=="completed" and not report["errors"], "Review incomplete")
    require(len(output)==len(rows) and all(immutable(a)==immutable(b) for a,b in zip(rows,output)),
            "Source/MT mutation")
    require(all(a==b for a,b in zip(rows,output) if connected_units.uid(a) not in targets),
            "Unowned selection changed")
    connected_units.validate_selected_units(output,require_complete=True)
    require(budget is not None and [cost_receipt(x) for x in report["native_attempts"]]==budget.receipts,
            "Native receipt mismatch")
    require(len({(x["session_id"],x["native_request_id"]) for x in budget.receipts})==len(budget.receipts),
            "Duplicate physical receipt")
    require(len(lifecycle.selected_stages)==1 and lifecycle.selected_stages[0].get("gpu_restored") is True
            and lifecycle.selected_stages[0].get("stage_completed") is True,"Owned stage release unproved")
    result={**contract,"utterances":output,"translation_review":report}
    write_new(directory/"selected.json",result)
    checkpoint=read(ckpt)
    replay=replay_comparisons(result,checkpoint)
    before=sha_file(ckpt)
    class NoInference:
        execution_fingerprint=identity
        execution_receipt=runtime
        def complete(self,**kw):
            raise AssertionError("Continuation attempted inference")
    again,again_report=review_translated_utterances(deepcopy(rows),source_language=item["language"],
        config=cfg,text_client=NoInference(),checkpoint_path=ckpt,resume=True,target_utterance_ids=targets,
        recording_media_sha256=item["media_sha256"])
    require(again==output and again_report["api_calls"]==0 and sha_file(ckpt)==before,
            "Zero-call continuation mismatch")
    render=render_subtitles(result,output_dir=directory,episode_stem="qualification",
                            config=SubtitleConfig(ass_layout="standard"))
    require(not render["no_renderable_dialogue"],"Missing physical delivery")
    files={k:Path(v).read_bytes() for k,v in render["outputs"].items()}
    inventory=render_inventory(result,{**render,"files":render["outputs"],"subtitles":render["stats"]},files)
    write_new(directory/"delivery.json",{"inventory":inventory,"render":render})
    # Allowlist only scalar decisions, actual owner lineage, exposure metadata,
    # digests and token/time receipts. Full requests and native traces stay local.
    decisions=[{k:d[k] for k in ("owner","atomic","request_sha256","response_sha256",
               "replayed_choice","context_exposure","initial_comparison_request_sha256") if k in d}
               | {"allocation_ids":[r["id"] for r in d["allocation"]]} for d in replay["decisions"]]
    evidence={"status":report["status"],"api_calls":report["api_calls"],
        "cost":budget.cost,"wall_s":read(directory/"native-cost.json")["wall_s"],
        "decisions":decisions,"checkpoint_sha256":before,"selected_sha256":sha_file(directory/"selected.json"),
        "delivery_sha256":digest(inventory),"output_sha256":{k:hashlib.sha256(v).hexdigest() for k,v in files.items()},
        "render_stats":render["stats"],"zero_call_continuation":True,
        "runtime":{"identity":identity,"binding":runtime["binding"],"files":runtime["files"]},
        "lifecycle":lifecycle_projection(lifecycle.selected_stages),"attempts":budget.receipts}
    write_new(directory/"evidence.json",evidence)
    require(all(budget.cost[k]<=ARM[k] and totals[k]<=TOTAL[k] for k in budget.cost)
            and evidence["wall_s"]<=ARM["wall_s"] and time.monotonic()-started<=TOTAL["wall_s"],
            "Measured cost ceiling exceeded")
    return output,evidence


def blind_case(item,contract,outputs):
    rows=contract["utterances"]; indices=item["indices"]
    context=RecordingContext(rows,"bilingual",160000)
    p=practical_context.plan(context,indices[0],indices[-1]+1,5,4)
    source_ids={r["id"] for r in p["before"]+p["targets"]+p["after"]}
    for view in (p["initial_context"],p["expanded_context"]):
        if view:
            source_ids.update(r[0] for r in view["dialogue"])
    # Same source evidence for both arms. Omit all English context other than
    # exact primary and the alternative/output text to be independently judged.
    context_rows=[{k:r[k] for k in ("id","speaker","interval","source")}
                  for r in context.rows if r["id"] in source_ids]
    order=sorted(outputs,key=lambda arm:digest([item["media_sha256"],arm]))
    keys=dict(zip(("A","B"),order))
    cases=[]
    for block in connected_units.groups(rows):
        if not set(block)<=set(indices):
            continue
        cases.append({"ids":[connected_units.uid(rows[i]) for i in block],
            "primary":[rows[i]["machine_translated_text"] for i in block],
            "alternatives":{label:[{"proposal":outputs[arm][i].get("translation_reviewed_text"),
                                    "selected":outputs[arm][i]["translated_text"]} for i in block]
                            for label,arm in keys.items()}})
    return {"language":item["language"],"source_context":context_rows,
            "source_total":len(rows),"cases":cases},keys


def run(args):
    require(args.confirm_live,"Explicit live qualification flag required")
    admit_source(args.root,args.commit)
    plan=stable_read(args.plan,args.plan_sha256)
    require(plan["schema"]==SCHEMA and plan["source"]["commit"]==args.commit
            and plan["arm_limits"]==ARM and plan["total_limits"]==TOTAL,"Plan mismatch")
    inventory=stable_read(args.inventory,plan["inventory_sha256"])
    chosen,rejected=select(inventory)
    require(chosen==plan["specimens"] and rejected==plan["rejections"]
            and plan["exposure_sha256"]==digest(inventory["exposed"]),"Frozen specimen drift")
    require(is_sha(plan.get("registry_sha256")) and sha_file(args.registry)==plan["registry_sha256"],"Frozen registry drift")
    expected_runtime=plan["runtime"]
    require(is_sha(expected_runtime.get("identity")),"Missing frozen runtime identity")
    resource=load_model_resources(args.registry).resolve("translation_review",require_local_paths=True)
    require(resource.fingerprint()==expected_runtime["binding"],"Frozen review binding drift")
    root=private_dir(args.output); started=time.monotonic()
    totals={"reserved":0,"native_wall_s":0.0,"work_tokens":0}
    all_results={}; blind={}; unblind={}
    try:
        for item in chosen:
            lang=item["language"]; directory=private_dir(root/lang)
            contract,mt=admitted(item)
            require(digest(mt)==item["mt_receipt_sha256"],"Retained MT receipt drift")
            outputs={}; evidence={}
            for arm in (["practical","ordinary"] if lang=="zh" else ["ordinary","practical"]):
                require(time.monotonic()-started<TOTAL["wall_s"],"Campaign elapsed limit")
                require(sha_file(args.registry)==plan["registry_sha256"],"Frozen registry drift")
                outputs[arm],evidence[arm]=arm_run(directory,item,contract,arm,resource,expected_runtime,totals,started)
                require(sha_file(args.registry)==plan["registry_sha256"],"Frozen registry drift")
            blind[lang],unblind[lang]=blind_case(item,contract,outputs)
            ordinary=evidence["ordinary"]; practical=evidence["practical"]
            require(ordinary["cost"]["native_wall_s"]>0 and ordinary["cost"]["work_tokens"]>0
                    and ordinary["wall_s"]>0,"Invalid baseline denominator")
            ratios={"native_wall":practical["cost"]["native_wall_s"]/ordinary["cost"]["native_wall_s"],
                    "work":practical["cost"]["work_tokens"]/ordinary["cost"]["work_tokens"],
                    "wall":practical["wall_s"]/ordinary["wall_s"]}
            all_results[lang]={"owners":item["owners"],"media_sha256":item["media_sha256"],
                "contract_sha256":item["contract_sha256"],"mt_receipt_sha256":item["mt_receipt_sha256"],
                "arms":evidence,"ratios":ratios,
                "cost_pass":ratios["native_wall"]<3 and ratios["wall"]<3 and ratios["work"]<=2}
            require(all_results[lang]["cost_pass"],"Prospective comparative cost screen failed")
    finally:
        write_new(root/"blind.json",blind)
        write_new(root/"unblind.json",unblind)
        write_new(root/"summary.json",{"schema":SCHEMA,"commit":args.commit,
            "plan_sha256":args.plan_sha256,"completed":all_results,"cost":totals,
            "elapsed_s":time.monotonic()-started,
            "assessment":"PENDING_INDEPENDENT_CENTRAL_SOURCE_RELATIVE_ASSESSMENT"})


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    for name in ("prepare","run"):
        p=sub.add_parser(name)
        for option in ("root","commit","inventory","plan"):
            p.add_argument("--"+option,required=True)
        if name=="prepare":
            for option in ("inventory-sha256","registry","registry-sha256"):
                p.add_argument("--"+option,required=True)
        else:
            for option in ("plan-sha256","registry","output"):
                p.add_argument("--"+option,required=True)
            p.add_argument("--confirm-live",action="store_true")
    args=parser.parse_args()
    (prepare if args.command=="prepare" else run)(args)


if __name__=="__main__":
    main()

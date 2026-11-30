"""Private exact-request comparison experiment; never admits production output.

Run from the authenticated arm checkout using PYTHONPATH=src:. and the
same admitted review resource. No proposal generation or evidence acquisition.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

import httpx
from nvidia_transcribe import review_execution, translation_review
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.semantic_context import text_digest
from nvidia_transcribe.media import compute_file_sha256
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client

BASE_POLICY = "mt_postedit_v22_no_video_feasibility"
CANDIDATE_POLICY = "mt_postedit_v23_material_meaning_arbitration"


def read_verified(path, expected):
    if compute_file_sha256(Path(path)) != expected:
        raise ValueError("Input digest mismatch: " + str(path))
    return json.loads(Path(path).read_text(encoding="utf-8"))


def prepare(checkpoint, contract, request_sha):
    """Bind exact retained complete comparison, including all atomic owners."""
    if checkpoint.get("schema") != "native-review-progress/v3":
        raise ValueError("Expected native review progress")
    records = []
    for key, wrapped in checkpoint["records"].items():
        record = wrapped["record"]
        if digest(record) != wrapped["sha256"] or record["base_sha256"] != key:
            raise ValueError("Checkpoint wrapper mismatch")
        if request_sha in record["requests"]:
            records.append(record)
    if len(records) != 1:
        raise ValueError("Expected unique original request")
    record = records[0]
    request = record["requests"][request_sha]
    if (digest(request) != request_sha
            or request["stage"] not in ("comparison", "comparison_recovery")
            or request.get("transport_error")
            or (request.get("response") or [{}])[0].get("finish_reason") != "stop"):
        raise ValueError("Expected completed historical comparator")
    payload = json.loads(request["messages"][-1]["content"])
    rows = {r["id"]:r for r in contract["utterances"]}
    targets = {}
    for row in payload["complete_target_passage"]:
        uid = row["utterance_id"]
        canonical = rows[uid]
        if (uid in targets or row["source_text"] != canonical["source_text"]
                or row["machine_translation"] != canonical["machine_translated_text"]
                or row["proposed_translation"] != record["entries"][uid]["corrected_text"]):
            raise ValueError("Frozen source/MT/proposal mismatch")
        targets[uid] = row
    aliases = {}
    owners = set()
    for decision in payload["comparisons"]:
        members = decision["target_ids"]
        if (not members or len(set(members)) != len(members)
                or not set(members) <= set(targets) or owners.intersection(members)
                or decision["key"] in aliases or (not decision["atomic"] and len(members) != 1)):
            raise ValueError("Comparison ownership mismatch")
        owners.update(members)
        canonical = ("passage:" + text_digest(json.dumps(members)) if decision["atomic"] else members[0])
        aliases[decision["key"]] = canonical
        for uid in members:
            entry = record["entries"][uid]
            if entry["changed"] and (entry.get("comparison_request_sha256") != request_sha
                    or rows[uid].get("translation_review_comparison_request_sha256") != request_sha
                    or rows[uid].get("translation_reviewed_text") != targets[uid]["proposed_translation"]):
                raise ValueError("Historical selected decision binding mismatch")
    order = request["schema"]["properties"]["decisions"]["required"]
    if not aliases or set(order) != set(aliases) or len(order) != len(aliases):
        raise ValueError("Comparison schema ownership mismatch")
    aliases = {key: aliases[key] for key in order}
    old = json.loads(request["response"][0]["message"]["content"],
                     object_pairs_hook=review_execution._unique)
    if set(old) != {"decisions"} or set(old["decisions"]) != set(aliases):
        raise ValueError("Historical verdict mismatch")
    for decision in payload["comparisons"]:
        raw = old["decisions"][decision["key"]]
        if set(raw) != {"choice","reason"} or raw["choice"] not in ("original","proposal"):
            raise ValueError("Historical verdict shape mismatch")
        for uid in decision["target_ids"]:
            if record["entries"][uid]["changed"]:
                retained = record["entries"][uid]["comparative_review"]
                if any(retained[k] != raw[k] for k in raw):
                    raise ValueError("Historical verdict binding mismatch")
    return request, payload, aliases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source-root","expected-commit","checkpoint","checkpoint-sha256",
                 "contract","contract-sha256","request-sha256","model-resources","output"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--arm",choices=("baseline","candidate"),required=True)
    p.add_argument("--review-resource")
    args=p.parse_args()
    root=Path(args.source_root).resolve()
    current=subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()
    expected_policy=BASE_POLICY if args.arm=="baseline" else CANDIDATE_POLICY
    if (current!=args.expected_commit
            or translation_review._NATIVE_PROMPT_VERSION!=expected_policy
            or not Path(review_execution.__file__).resolve().is_relative_to(root/"src")
            or not Path(translation_review.__file__).resolve().is_relative_to(root/"src")):
        raise ValueError("Wrong arm source/policy")
    subprocess.run(["git","-C",str(root),"diff","--quiet","HEAD","--"],check=True)
    out=Path(args.output)
    if out.exists():
        raise ValueError("Output already exists")
    cp=read_verified(args.checkpoint,args.checkpoint_sha256)
    contract=read_verified(args.contract,args.contract_sha256)
    report=contract["translation_review"]
    if report["status"]!="completed":
        raise ValueError("Expected completed ordinary contract")
    request,payload,aliases=prepare(cp,contract,args.request_sha256)
    actual_aliases,schema=review_execution.keyed_schema(list(aliases.values()))
    if aliases!=actual_aliases:
        raise ValueError("Alias order mismatch")
    messages=request["messages"]
    if args.arm=="baseline":
        if schema!=request["schema"]:
            raise ValueError("Baseline schema mismatch")
    else:
        messages=review_execution.constrain_comparison(messages)
    if messages[-1]["content"]!=request["messages"][-1]["content"]:
        raise ValueError("Frozen payload changed")
    cfg=report["review_policy"]
    diag=request["diagnostics"]
    attempts=diag["completion_attempts"]
    if (cfg["wire_protocol"]!="ninfer_messages" or not attempts
            or attempts[0]["max_tokens"]!=cfg["max_tokens"]
            or diag["thinking_budget_sent"]!=1024 or diag["reasoning_effort_sent"]!="xhigh"):
        raise ValueError("Historical comparison settings mismatch")
    resource=load_model_resources(args.model_resources).resolve(
        "translation_review",resource_name=args.review_resource)
    if resource.fingerprint()!=report["resource_fingerprint"]:
        raise ValueError("Review resource fingerprint mismatch")
    manager=ModelLifecycle()
    with managed_text_client(manager,resource,timeout_s=600.,reasoning_effort="xhigh",
                             wire_protocol=cfg["wire_protocol"]) as client:
        try:
            response=client.complete(messages=messages,max_tokens=cfg["max_tokens"],
                temperature=0.,thinking_budget=1024,reasoning_effort="xhigh",
                strict_reasoning_effort=True,stop_on_whitespace_loop=True,
                response_format={"type":"json_schema","schema":schema})
        except httpx.HTTPError as exc:
            if not review_execution.retryable_review_transport(exc):
                raise
            response={"transport_error":{"type":type(exc).__name__,"reason":str(exc)[:500]}}
    decisions={}
    error=None
    try:
        decisions=(review_execution.keyed_decisions(response,aliases) if args.arm=="baseline"
                   else review_execution.keyed_decisions(response,aliases,payload))
    except (ValueError,TypeError,KeyError,IndexError,AttributeError) as exc:
        error=str(exc)[:500]
    # Exact request bytes and actual outputs remain private. No production
    # progress or selection mutation; the full pipeline is tested separately.
    read_verified(args.checkpoint,args.checkpoint_sha256)
    read_verified(args.contract,args.contract_sha256)
    subprocess.run(["git","-C",str(root),"diff","--quiet","HEAD","--"],check=True)
    receipt={"schema":"nemovox-private-comparison-arbitration/v1",
             "source_commit":current,"policy":expected_policy,"arm":args.arm,
             "checkpoint_sha256":args.checkpoint_sha256,"contract_sha256":args.contract_sha256,
             "historical_request_sha256":args.request_sha256,
             "historical_response_sha256":digest(request["response"]),
             "messages_sha256":digest(messages),"schema":schema,"schema_sha256":digest(schema),
             "payload_sha256":digest(payload),"system_prompt":messages[0]["content"],
             "aliases":aliases,"resource_fingerprint":resource.fingerprint(),
             "response":response,"response_sha256":digest(response.get("choices",[])),
             "decisions":decisions,"validation_error":error,"production_admission":False}
    out.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return int(error is not None)


if __name__=="__main__":
    raise SystemExit(main())

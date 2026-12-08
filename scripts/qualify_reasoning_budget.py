"""Issue #69, bounded fixed-input developmental budget experiment.

No production changes. Research-only driver. Adapted from the exact previously
executed #68 driver and native-log audit (issue/68, 0883e6562f50e57be105ce9903764a8d7f199fa7).
Prepare is offline. Execute requires an approved exact plan and exclusive
one-time marker. Current native transport, schema, journal and lifecycle own
each actual request; no wire substitution, retry, or synthetic success.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

from nvidia_transcribe import ninfer_messages_client as native
from nvidia_transcribe.ninfer_messages_client import wire_body, wire_bytes
from nvidia_transcribe.ninfer_native_contract import NInferAttemptJournal, correlate_native
from nvidia_transcribe.ninfer_request_log import parse, project
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.owned_model_unit import listeners, gpu_free
from nvidia_transcribe.qwen4_runtime import Qwen4Snapshot
from nvidia_transcribe.resource_lifecycle import ModelLifecycle
from nvidia_transcribe.review_execution import comparison_ownership, keyed_decisions
from nvidia_transcribe.translation_review import _native_proposals

MAIN = "054831f4610cd2080c4039530d3658fab74537a9"
REGISTRY = "edf5889ded5090015e9d7024b8a77179a707f5e204e47786d2718936dc75ef8d"
LIFECYCLE = "801694bacc872457a91688e091a5c2dc001f5e2765a26f2d31d973c0d845392f"
RUNTIME = "0c2e2a7914b1e45594362f0356e1cd7107857f5fb94896449876b79bf3c36598"
FR = {
    "original-review-checkpoint.json": "b703213a06ee8450fbbc74a01a2cbc261aaaf97728450d4bb74a004b14bad37e",
    "original-contract.json": "4ca002071914195c612d49953d2c24385b180749d4a1bde4add7521ebad7711c",
    "manifest.json": "bcfcb1baaa76c7439631769b9cee4eb5beaedc775184e3ac3818557f894552a0",
    "assessment-cases.json": "df9e19ed59bbf7f3b4d7092744a7545f8a4cd29b5fee712d8f900511b52257cd",
    "decision-evidence.json": "b0b0bd52155c83451ac32facff81ac0f75eac9fa10afedc8d478a503b495b950",
}
FR_WIRES = {
    "proposal": "3008650dccd02c4afa0103543cc912453ee91e39b8436546f388054f0cbbd2ea",
    "comparison": "f95406ec2bc8181effb14e91c9e3c4b65e72757f56deef80580310a5ad918079",
}
NOVEL = {
    "ja": {
        "matched-inputs.json": "de6c62a91cd014d331576741463dc8a67dd7acb1896d60e07175492cf6de27a0",
        "assessment-cases.json": "bff2b21c78f3bb0957f80f89ddd217d06e413c8f73e954f7082183f1e2c8753d",
        "case-mapping.json": "fd6bc1fddbdb1b5be89a76dc140db174c7ce608a37a1269df5c58a1a7aadcdfa",
        "original-contract.json": "9acec7c1a4e102b2042d9b993dfc31d7c90362ad6208f5e01f76e976363c0e3d",
        "primary.contract.json": "7834d1e621e860669688fc6b087601e0332aa1d17b91532aa35aa5dd64ab559d",
        "proposal.checkpoint.json": "8c1f19bca1716ecb09910225973c099ce7e6b7b5c3a91a512ddb32cde97629a0",
        "labels": "7d596edb628f8edb0a79453d73c7ea4406cc1ebe43b18f7d1794567557f55ffa",
    },
    "zh": {
        "matched-inputs.json": "f112b5957c4a2b1d1ae10ce82326bcb5ae96d168653ad67c520552a40006bebe",
        "assessment-cases.json": "330d787e7b176541f341e5ee1334b60e79e192687967261bbafd629bae0e0adc",
        "case-mapping.json": "85d989617ff1f9b9984dfbf0a46ca50ef58e2db645e403de473c5acb2081fe95",
        "original-contract.json": "dd2cf877e47d1070fc9492dbe3d2e3730b50cc520d648a73402435c14ed53396",
        "primary.contract.json": "1010985c428b32e8fdff61784f7b5f2bac0dd614c2aa7a3e248dd1121e7dedb5",
        "proposal.checkpoint.json": "6cfcd2d0f1266635df55aab9ee5a8d7ea54e1bcd67616a5a22566fe22cf74e5f",
        "labels": "0e519ba364a7c92a32bd8b50535cd53f749dcd36d3cd14a4c92cbb429c236822",
    },
}
CAP = 8192
MAX_POSTS = 18
MAX_SESSIONS = 18
MAX_CAP = 147456
ADMISSION_S = 2400
TIMEOUT_S = 120
MIN_FREE_MIB = 27000
SAMPLED_OWNED_CEILING_MIB = 30000

def need(ok, code):
    if not ok:
        raise ValueError(code)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode()


def write(path, obj):
    native.private_write(path, obj if isinstance(obj, bytes) else encode(obj) + b"\n")


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args],
                                   text=True, timeout=30).strip()


def body_kwargs(body):
    need("system" not in body or isinstance(body["system"],str), "expected_control_system_text")
    messages = ([{"role":"system","content":body["system"]}] if "system" in body else [])
    messages.extend(deepcopy(body["messages"]))
    return dict(messages=messages,
                max_tokens=body["max_tokens"], temperature=body["temperature"],
                response_format=deepcopy(body["output_config"]["format"]),
                reasoning_effort=body["output_config"].get("effort", "none"),
                thinking_budget=body["thinking"].get("budget_tokens", 0))


def canonical_body(kwargs):
    return native.wire_body(kwargs["messages"], kwargs["max_tokens"],
                            kwargs["thinking_budget"], kwargs["reasoning_effort"],
                            kwargs["response_format"], kwargs["temperature"])[0]


def checkpoint_rows(document):
    if document["schema"] != "native-review-progress/v6":
        raise ValueError("unsupported_checkpoint_schema")
    for key, wrapped in document["records"].items():
        record = wrapped["record"]
        if digest(record) != wrapped["sha256"] or record["base_sha256"] != key:
            raise ValueError("checkpoint_record_digest")
        for ref, request in record["requests"].items():
            if digest(request) != ref:
                raise ValueError("checkpoint_request_digest")
            attempts = request["diagnostics"].get("completion_attempts", [])
            if not attempts:
                yield {"stage": request["stage"], "logical_ref": ref,
                       "state": "no_physical_receipt"}, None
            for receipt in attempts:
                row = dict(receipt)
                row.update(stage=request["stage"], logical_ref=ref)
                try:
                    body, _ = wire_body(request["messages"], receipt["max_tokens"],
                        receipt["thinking_budget_sent"], receipt["reasoning_effort_sent"],
                        {"type": "json_schema", "schema": request["schema"]}, 0.0)
                    raw = wire_bytes(body)
                except (KeyError, TypeError, ValueError):
                    raw = None
                if raw is None or sha(raw) != receipt.get("request_sha256"):
                    row["state"] = "wire_reconstruction_unverified"
                    yield row, None
                else:
                    row["state"] = "digest_matched_reconstruction"
                    yield row, raw


def log_index(path):
    if path is None:
        return {}
    rows = {}
    with path.open("rb") as f:
        for raw in f:
            if not raw.endswith(b"\n"):
                raise ValueError("native_log_partial_row")
            obj = parse(raw)
            if obj.get("event") in ("request_start", "request_done"):
                key = sha(raw)
                if key in rows:
                    raise ValueError("native_log_duplicate_row")
                rows[key] = obj
    return rows


def corroborate(row, log):
    if not log:
        return "native_log_unavailable"
    try:
        start = log[row["native_start_sha256"]]
        done = log[row["native_log_sha256"]]
        if any(x.get("artifact_type") != "ninfer_serve_request_log" or
               x.get("schema_version") != 33 for x in (start, done)):
            return "native_log_mismatch"
        p = project(start, done, row["response_id"])
        if (done["server_instance_id"] != row["server_instance_id"] or
                done["request"]["request_id"] != row["native_request_id"] or
                done["request"]["engine_request_id"] != row["engine_request_id"]):
            return "native_log_mismatch"
        keys = {"prompt_tokens": "prompt_tokens", "cached_prompt_tokens": "prefix_cache_hit_tokens",
                "computed_prefill_tokens": "computed_prefill_tokens", "output_tokens": "completion_tokens",
                "model_thinking_tokens": "model_thinking_tokens",
                "thinking_control_tokens": "thinking_control_tokens"}
        return ("native_log_correlated" if all(row[k] == p[v] for k, v in keys.items())
                else "native_log_mismatch")
    except (KeyError, TypeError, ValueError):
        return "native_log_unverified"



def exact(path, expected):
    need(path.is_file() and not path.is_symlink(), "retained_input_missing")
    raw = path.read_bytes()
    need(sha(raw) == expected, "retained_input_digest")
    return raw


def variant(body, stage, arm):
    """Regenerate through the unmodified production wire constructor."""
    need(stage in ("proposal", "comparison"), "unknown_stage")
    kwargs = body_kwargs(body)
    control = 2048 if stage == "proposal" else 1024
    need(kwargs["max_tokens"] == CAP and kwargs["thinking_budget"] == control
         and kwargs["reasoning_effort"] == "xhigh" and kwargs["temperature"] == 0.0,
         "unexpected_control_envelope")
    need(native.wire_bytes(canonical_body(kwargs)) == native.wire_bytes(body),
         "control_roundtrip")
    budgets = {"A": control, "C": 0}
    if stage == "proposal":
        budgets["B"] = 1024
    need(arm in budgets, "inadmissible_arm")
    kwargs["thinking_budget"] = budgets[arm]
    kwargs["reasoning_effort"] = "xhigh" if budgets[arm] else "none"
    wire = canonical_body(kwargs)
    stripped = lambda b: {**{k:v for k,v in b.items() if k not in ("thinking","output_config")},
                          "format":b["output_config"]["format"]}
    need(stripped(wire) == stripped(body), "treatment_changed_non_budget_fields")
    return wire


def owned(body):
    need(all(isinstance(m["content"], str) for m in body["messages"]), "nontext_replay")
    payload = parse(body["messages"][-1]["content"])
    aliases, rows, members = comparison_ownership(payload, body["output_config"]["format"]["schema"])
    need(payload.get("supplementary_observations") == [], "supplementary_observation_confound")
    return payload, aliases, rows, members


def bind_cases(cases, mapping, body, count):
    _, _, rows, members = owned(body)
    by_id = {r["utterance_id"]:r for r in rows}
    items = cases["cases"]
    need(cases["schema"] == "nemovox-private-assessment-cases/v1"
         and len(items) == len(mapping) == len(members) == count
         and len({c["case_id"] for c in items}) == count
         and {c["case_id"] for c in items} == set(mapping), "case_coverage")
    seen = set()
    for c in items:
        m = mapping[c["case_id"]]
        owner = m["owner"]
        need(owner in members and owner not in seen and {m["A"],m["B"]} == {"primary","proposal"},
             "case_owner_mapping")
        seen.add(owner)
        ids = members[owner]
        need("members" not in m or m["members"] == ids, "case_constituent_mapping")
        allocation = [by_id[i] for i in ids]
        source = [{"id":r["utterance_id"],"text":r["source_text"],"speaker_id":r["speaker"],
                   "start":r["start"],"end":r["end"]} for r in allocation]
        need(c["source"] == source, "case_source_binding")
        for k in ("A","B"):
            field = "machine_translation" if m[k] == "primary" else "proposed_translation"
            need(c[k] == [r[field] for r in allocation], "case_alternative_binding")
    need(seen == set(members), "case_owner_coverage")
    return rows


def proposal_targets(proposal, comparison):
    _, _, rows, _ = owned(comparison)
    by_id = {r["utterance_id"]:r for r in rows}
    schema = proposal["output_config"]["format"]["schema"]
    ids = schema["properties"]["reviews"]["items"]["properties"]["utterance_id"]["enum"]
    source = parse(proposal["messages"][-1]["content"])["target_utterances"]
    need(len(ids) == len(set(ids)) == len(source) == 12
         and [r["utterance_id"] for r in source] == ids and set(ids) <= set(by_id),
         "proposal_target_coverage")
    for row in source:
        other = by_id[row["utterance_id"]]
        need(all(row[k] == other[k] for k in ("source_text","speaker","start","end")),
             "proposal_source_binding")
    return [by_id[i] for i in ids]


def frozen_fr(root):
    docs = {name:parse(exact(root/name,expected)) for name,expected in FR.items()}
    rows = list(checkpoint_rows(docs["original-review-checkpoint.json"]))
    need(len(rows) == 2, "fr_physical_cardinality")
    bodies = {}
    for row, raw in rows:
        stage = row["stage"]
        need(stage in FR_WIRES and stage not in bodies and raw is not None
             and row["state"] == "digest_matched_reconstruction"
             and sha(raw) == FR_WIRES[stage], "fr_wire_identity")
        bodies[stage] = parse(raw)
    evidence = docs["decision-evidence.json"]
    need(evidence["input_sha256"]["contract"] == FR["original-contract.json"]
         and evidence["input_sha256"]["checkpoint"] == FR["original-review-checkpoint.json"],
         "fr_foundation_binding")
    cases = docs["assessment-cases.json"]
    mapping = evidence["case_mapping"]
    bind_cases(cases, mapping, bodies["comparison"], 8)
    proposal_targets(bodies["proposal"], bodies["comparison"])
    return bodies, {"cases":cases,"mapping":mapping,"labels":None,
                    "input_sha256":FR,"assessment_scope":"exposed_text_relative_unlabeled"}


def frozen_novel(root, label_path, lang, fr_control):
    hashes = NOVEL[lang]
    raw = {name:exact(root/name,expected) for name,expected in hashes.items() if name!="labels"}
    labels = parse(exact(label_path, hashes["labels"]))
    doc = parse(raw["matched-inputs.json"])
    need(doc["language"] == lang and doc["arms"]["A"] == doc["arms"]["B"]
         and doc["controls"] == {"cap":CAP,"thinking_budget":1024,"effort":"xhigh","temperature":0,"retry":False},
         "historical_ordinary_input_binding")
    arm = doc["arms"]["B"]
    body = native.wire_body(arm["messages"], CAP, 1024, "xhigh",
                            {"type":"json_schema","schema":arm["schema"]}, 0.0)[0]
    # Admit only the frozen ordinary representation matching current exact
    # system instructions, not the historical structured D treatment.
    need(body.get("system") == fr_control.get("system"), "current_comparator_system_mismatch")
    payload, _, _, members = owned(body)
    need(payload.get("source_language") == lang and doc["members"] == members,
         "current_comparator_owner_binding")
    cases = parse(raw["assessment-cases.json"])
    mapping = parse(raw["case-mapping.json"])
    count = {"ja":12,"zh":11}[lang]
    bind_cases(cases, mapping, body, count)
    need(labels["schema"] == "nemovox-novel-proposition-labels/v1"
         and labels["cases_sha256"] == hashes["assessment-cases.json"]
         and len(labels["labels"]) == count
         and {x["case_id"] for x in labels["labels"]} == set(mapping)
         and all(isinstance(labels["assessor"].get(k),str) and labels["assessor"][k].strip()
                 for k in ("id","competence","independence","evidence_scope")),
         "frozen_developmental_labels_binding")
    return body, {"cases":cases,"mapping":mapping,"labels":labels,
                  "input_sha256":hashes,"assessment_scope":"previously_exposed_model_mediated_text_relative"}


def build_schedule(bodies):
    specs = [("fr","proposal",("A","B","C","C","B","A")),
             ("fr","comparison",("A","C","C","A")),
             ("ja","comparison",("C","A","A","C")),
             ("zh","comparison",("A","C","C","A"))]
    result = []
    for lang, stage, order in specs:
        if (lang,stage) not in bodies:
            continue
        control = bodies[lang,stage]
        for i, arm in enumerate(order):
            wire = variant(control,stage,arm)
            result.append({"language":lang,"stage":stage,"arm":arm,
                           "rep":1 if i<len(order)//2 else 2,
                           "control":control,"wire":wire,
                           "control_sha256":sha(native.wire_bytes(control)),
                           "wire_sha256":sha(native.wire_bytes(wire))})
    need(10 <= len(result) <= MAX_POSTS and sum(x["wire"]["max_tokens"] for x in result) <= MAX_CAP,
         "schedule_ceiling")
    return result


def freeze(args):
    root = Path(__file__).resolve().parents[1]
    need(git(root,"rev-parse","HEAD") == args.expected_commit, "candidate_commit")
    subprocess.run(["git","-C",str(root),"diff","--quiet","HEAD","--"],check=True)
    need(sha(args.registry.read_bytes()) == REGISTRY and sha(args.lifecycle.read_bytes()) == LIFECYCLE,
         "deployed_configuration_drift")
    lock = args.lock.resolve(strict=True)
    st = lock.stat()
    need(lock.is_file() and st.st_uid == os.getuid() and not st.st_mode & 0o077,
         "shared_lock_identity")
    resources = load_model_resources(args.registry, environ={})
    resource = resources.resolve("translation_review",require_local_paths=True)
    vision = resources.resolve("visual_inspection",require_local_paths=True)
    need(resource.adapter=="ninfer_qwen4" and resource.fingerprint()==vision.fingerprint(),
         "selected_resource_binding")
    snapshot = Qwen4Snapshot.observe(resource)
    need(snapshot.identity == RUNTIME, "selected_runtime_drift")
    actual = snapshot.receipt()
    fr, assessment = frozen_fr(args.fr)
    bodies = {("fr",k):v for k,v in fr.items()}
    assessments = {"fr":assessment}
    gaps = {}
    for lang in ("ja","zh"):
        try:
            body, labels = frozen_novel(getattr(args,lang),getattr(args,lang+"_labels"),
                                        lang,fr["comparison"])
        except (OSError,KeyError,TypeError,ValueError,IndexError) as exc:
            # Predeclared exclusion only; no replacements or post-outcome selection.
            gaps[lang] = {"status":"NOT_ADMITTED","error_type":type(exc).__name__,
                          "reason":str(exc)[:240]}
        else:
            bodies[lang,"comparison"] = body
            assessments[lang] = labels
    schedule = build_schedule(bodies)
    plan = {"schema":"nemovox-69-frozen-budget-experiment/v1",
            "commit":args.expected_commit,"tree":git(root,"rev-parse","HEAD^{tree}"),
            "operational_control":MAIN,"runtime":actual,"registry_sha256":REGISTRY,
            "lifecycle_sha256":LIFECYCLE,"shared_lock":str(lock),
            "lock_dev_inode":[st.st_dev,st.st_ino],"schedule":schedule,
            "assessment_input_identities":{k:v["input_sha256"] for k,v in assessments.items()},
            "gaps":gaps,"max_posts":len(schedule),"max_sessions":len(schedule),
            "max_requested_completion_tokens":CAP*len(schedule),
            "admission_s":ADMISSION_S,"call_timeout_s":TIMEOUT_S,
            "min_free_mib":MIN_FREE_MIB,"sampled_owned_ceiling_mib":SAMPLED_OWNED_CEILING_MIB,
            "scope":"developmental_fixed_replay_not_independent_or_integrated"}
    return plan,resource,snapshot,lock,assessments


def decode(call,reply,fr_comparison):
    need(reply["choices"][0]["finish_reason"] == "stop", "incomplete_model_output")
    if call["stage"] == "comparison":
        _,aliases,_,members = owned(call["control"])
        return {"decision":keyed_decisions(reply,aliases),"members":members}
    targets = proposal_targets(call["control"],fr_comparison)
    entries = _native_proposals(reply,targets)
    return {"proposal":entries,
            "advisory_and_delivery_qualification":"NOT_EVALUATED_FIXED_REPLAY"}


def run_one(client,call,fr_comparison,dest):
    dest.mkdir(mode=0o700)
    expected = native.wire_bytes(call["wire"])
    kwargs = body_kwargs(call["wire"])
    need(native.wire_bytes(canonical_body(kwargs)) == expected, "actual_variant_roundtrip")
    original = native.read_response
    post_count = 0
    response_hash = None

    def observed(http,method,path,**kw):
        nonlocal post_count,response_hash
        need(method=="POST" and path=="/v1/messages" and post_count==0
             and kw["content"]==expected,"physical_wire_or_count_drift")
        write(dest/"request.http.json",expected)
        intent=client.attempt_journal.pending.read_bytes()
        need(parse(intent)["request_sha256"]==sha(expected),"durable_intent_wire_binding")
        write(dest/"intent.json",intent)
        post_count+=1
        status,raw=original(http,method,path,**kw)
        write(dest/"response.http.json",raw)
        response_hash=sha(raw)
        return status,raw

    try:
        with patch.object(native,"read_response",observed):
            reply=client.complete(**kwargs)
        attempts=reply["_client_request_diagnostics"]["completion_attempts"]
        need(post_count==len(attempts)==1,"physical_attempt_cardinality")
        r=attempts[0]
        terminal=client.attempt_journal.terminal.read_bytes()
        write(dest/"terminal.json",terminal)
        term=parse(terminal)["receipt"]
        need(r["request_sha256"]==call["wire_sha256"]==sha(expected)
             and r["response_sha256"]==response_hash
             and all(term[k]==r[k] for k in ("request_sha256","response_sha256","session_id",
                  "response_id","native_log_sha256","client_request_id"))
             and not client.attempt_journal.pending.exists(),"durable_terminal_binding")
        need(r["max_tokens"]==CAP and r["thinking_budget_sent"]==kwargs["thinking_budget"]
             and r["reasoning_effort_sent"]==kwargs["reasoning_effort"]
             and r["cached_prompt_tokens"]==0 and r["computed_prefill_tokens"]==r["prompt_tokens"],
             "actual_controls_or_cold_prefill")
        if kwargs["thinking_budget"]==0:
            need(r["model_thinking_tokens"]==0 and r["thinking_control_tokens"]==0
                 and r["reported_thinking_tokens"] in (None,0)
                 and r["thinking_control_applied"] is False,"disabled_thinking_violation")
        row={"receipt":r,"answer_reserve":native.answer_reserve(CAP),
             "observed_budget_reach":kwargs["thinking_budget"]>0
                 and r["model_thinking_tokens"]==kwargs["thinking_budget"],
             "observed_output_limit":r["native_finish_reason"]=="output_limit"
                 or r["stop_reason"]=="max_tokens",
             "actual_output_text":reply["choices"][0]["message"]["content"]}
        try:
            need(r["constraint_complete"] is True and r["constraint_terminated"] is True,
                 "native_constraint_incomplete")
            row["decoded"]=decode(call,reply,fr_comparison)
            row["application_check"]="PASS_SCOPED"
        except (KeyError,IndexError,TypeError,ValueError) as exc:
            row["application_check"]="FAIL_PRESERVED"
            row["decode_error_type"]=type(exc).__name__
            row["decode_error"]=str(exc)[:200]
        write(dest/"result.json",row)
        return row
    finally:
        if client.attempt_journal.pending.exists():
            write(dest/"unresolved-intent.json",client.attempt_journal.pending.read_bytes())


def correlate_session(path,row):
    """Rehash original LF-inclusive records and reapply the production contract."""
    r=row["receipt"]
    log_bytes=path.read_bytes()
    lines=log_bytes.splitlines(keepends=True)
    need(bool(lines) and all(raw.endswith(b"\n") for raw in lines), "native_log_partial_row")
    events=[(parse(raw),raw) for raw in lines]
    need(all(obj.get("artifact_type")=="ninfer_serve_request_log"
             and obj.get("schema_version")==33
             and obj.get("server_instance_id")==r["server_instance_id"]
             and obj.get("event") in ("startup_config","server_start","throughput","request_start","request_done")
             for obj,_ in events),"native_log_envelope_or_session")
    startup=[(obj,raw) for obj,raw in events if obj["event"] in ("startup_config","server_start")]
    need([obj["event"] for obj,_ in startup]==["startup_config","server_start"]
         and [obj["event"] for obj,_ in events if obj["event"]!="throughput"]==
             ["startup_config","server_start","request_start","request_done"],
         "native_log_startup_or_attempt_cardinality")
    logs=log_index(path)
    need(len(logs)==2 and corroborate(r,logs)=="native_log_correlated","native_log_correlation")
    start,done=logs[r["native_start_sha256"]],logs[r["native_log_sha256"]]
    p=project(start,done,r["response_id"])
    raw=(path.parent/"call"/"response.http.json").read_bytes()
    need(sha(raw)==r["response_sha256"],"retained_http_response_binding")
    verified=correlate_native(answer=parse(raw),log=p,cap=r["max_tokens"],
                              budget=r["thinking_budget_sent"],effort=r["reasoning_effort_sent"],
                              context_limit=r["declared_context_limit"])
    need(all(r[k]==v for k,v in verified.items()),"native_terminal_control_correlation")
    return {"native_start_sha256":r["native_start_sha256"],"native_done_sha256":r["native_log_sha256"],
            "native_log_sha256":sha(log_bytes),"native_log_bytes":len(log_bytes),
            "startup_events":[{"event":obj["event"],"sha256_lf_inclusive":sha(raw)}
                              for obj,raw in startup],
            "native_request_id":r["native_request_id"],"engine_request_id":r["engine_request_id"],
            "server_instance_id":r["server_instance_id"],"http_request_id":r["http_request_id"],
            "response_id":r["response_id"],"projection":p,
            "production_contract_recorrelated":True}


def cost_screen(sessions,schedule):
    groups={}
    for s in sessions:
        if "result" in s and "release" in s and "correlation" in s:
            groups.setdefault((s["language"],s["stage"],s["arm"]),[]).append(s)
    reports=[]
    def total(rows):
        receipts=[s["result"]["receipt"] for s in rows]
        return {"request_wall_s":sum(r["wall_s"] for r in receipts),
                "output_tokens":sum(r["output_tokens"] for r in receipts),
                "prompt_tokens":sum(r["prompt_tokens"] for r in receipts),
                "computed_prefill_tokens":sum(r["computed_prefill_tokens"] for r in receipts),
                "model_thinking_tokens":sum(r["model_thinking_tokens"] for r in receipts),
                "thinking_control_tokens":sum(r["thinking_control_tokens"] for r in receipts),
                "session_wall_s":sum(s["release"]["wall_s"] for s in rows),
                "sampled_owned_peak_mib":max(s["release"]["sampled_owned_peak_mib"] for s in rows),
                "scoped_valid":sum(s["result"]["application_check"]=="PASS_SCOPED" for s in rows),
                "physical_calls":len(rows)}
    for lang,stage,arm in dict.fromkeys((c["language"],c["stage"],c["arm"]) for c in schedule):
        if arm=="A":
            continue
        a,b=groups.get((lang,stage,"A"),[]),groups.get((lang,stage,arm),[])
        row={"language":lang,"stage":stage,"arm":arm,"scope":"within_cohort_two_repetitions",
             "observed_A":len(a),"observed_treatment":len(b)}
        if len(a)!=2 or len(b)!=2 or {s["rep"] for s in a}!={1,2} or {s["rep"] for s in b}!={1,2}:
            row["cost_screen"]="INCOMPLETE"
        else:
            x,y=total(a),total(b)
            row.update(A=x,treatment=y)
            if not all(x[k]>0 for k in ("request_wall_s","output_tokens","session_wall_s")):
                row["cost_screen"]="UNAVAILABLE"
            else:
                ratios={k:y[k]/x[k] for k in ("request_wall_s","output_tokens","session_wall_s")}
                row["ratios"]=ratios
                row["prompt_count_equal"]=x["prompt_tokens"]==y["prompt_tokens"]
                row["guards"]={"request_wall_at_least_10pct_reduction":ratios["request_wall_s"]<=0.90,
                               "output_at_least_10pct_reduction":ratios["output_tokens"]<=0.90,
                               "session_wall_at_most_5pct_regression":ratios["session_wall_s"]<=1.05,
                               "peak_within_512_mib":y["sampled_owned_peak_mib"]<=x["sampled_owned_peak_mib"]+512,
                               "all_scoped_valid":x["scoped_valid"]==y["scoped_valid"]==2,
                               "same_physical_attempt_count":x["physical_calls"]==y["physical_calls"]==2}
                row["cost_screen"]="PASS" if all(row["guards"].values()) else "FAIL"
        reports.append(row)
    return reports


def blind_proposals(sessions,plan):
    p=next(c["control"] for c in plan["schedule"] if c["stage"]=="proposal")
    context=parse(p["messages"][-1]["content"])
    cases=[]
    mapping={}
    for rep in (1,2):
        candidates=[s for s in sessions if s["language"]=="fr" and s["stage"]=="proposal" and s["rep"]==rep]
        opaque=[]
        for s in candidates:
            key=sha(encode([plan["commit"],rep,s["arm"],"blind-output"]))[:20]
            result=s.get("result",{})
            entries=result.get("decoded",{}).get("proposal")
            opaque.append({"id":key,"status":result.get("application_check","UNAVAILABLE"),
                           "candidates":None if entries is None else
                               {uid:item["corrected_text"] for uid,item in entries.items()}})
            mapping[key]={"arm":s["arm"],"rep":rep}
        cases.append({"rep":rep,"outputs":sorted(opaque,key=lambda v:v["id"])})
    return {"source_context":context,"repetitions":cases,
            "scope":"text_relative_developmental_no_independent_truth"},mapping


def execute(plan,resource,snapshot,lock,args,assessments):
    manager=ModelLifecycle(config_path=args.lifecycle,lock_path=lock)
    need(not manager.selected_journal.exists() and not listeners(8001),"existing_owned_state")
    out=args.output
    marker=args.plan.with_name(args.plan.name+".execution-started")
    with marker.open("x",encoding="utf-8") as f:
        json.dump({"plan_sha256":args.plan_sha,"commit":args.expected_commit},f)
        f.flush()
        os.fsync(f.fileno())
    out.mkdir(mode=0o700)
    write(out/"assessment-inputs.json",assessments)
    write(out/"approval.json",args.approval.read_bytes())
    began=time.monotonic()
    sessions=[]
    admitted=0
    seen=set()
    fr_comparison=next(c["control"] for c in plan["schedule"] if c["language"]=="fr" and c["stage"]=="comparison")
    try:
        for i,call in enumerate(plan["schedule"],1):
            need(time.monotonic()-began<ADMISSION_S and admitted<plan["max_posts"],"admission_deadline")
            snapshot.check(source=True)
            st=lock.stat()
            need([st.st_dev,st.st_ino]==plan["lock_dev_inode"]
                 and sha(args.registry.read_bytes())==REGISTRY and sha(args.lifecycle.read_bytes())==LIFECYCLE,
                 "live_binding_drift")
            need(not manager.selected_journal.exists() and not listeners(8001)
                 and gpu_free()>=MIN_FREE_MIB,"session_admission")
            dest=out/f"session-{i:02d}"
            dest.mkdir(mode=0o700)
            s={k:call[k] for k in ("language","stage","arm","rep","wire_sha256","control_sha256")}
            s["session_number"]=i
            sessions.append(s)
            before=len(manager.selected_stages)
            try:
                with manager.endpoint(resource,qwen_snapshot=snapshot) as guard:
                    # Recheck admission after startup, before the sole POST.
                    need(time.monotonic()-began<ADMISSION_S,"post_admission_deadline")
                    client=native.NInferMessagesTextClient(base_url=resource.endpoint,model=resource.model,
                        api_key=resource.credential(),timeout_s=TIMEOUT_S,owner_guard=guard,
                        context_limit=snapshot.context_limit,
                        attempt_journal=NInferAttemptJournal(dest/"replay.checkpoint"))
                    try:
                        admitted+=1
                        s["result"]=run_one(client,call,fr_comparison,dest/"call")
                    finally:
                        log=Path(guard.root)/"requests-private.jsonl"
                        if log.is_file() and not log.is_symlink():
                            write(dest/"native-requests-private.jsonl",log.read_bytes())
            finally:
                releases=manager.selected_stages[before:]
                if len(releases)==1:
                    s["release"]=releases[0]
                write(dest/"session-summary.json",s)
            release=s["release"]
            need(release["stage_completed"] is True and release["gpu_restored"] is True
                 and release["sample_errors"]==0
                 and release["sampled_owned_peak_mib"]<=SAMPLED_OWNED_CEILING_MIB
                 and not manager.selected_journal.exists() and not listeners(8001),"owned_release_or_peak")
            s["correlation"]=correlate_session(dest/"native-requests-private.jsonl",s["result"])
            identity=s["result"]["receipt"]["server_instance_id"]
            need(identity not in seen,"fresh_server_identity")
            seen.add(identity)
            # private_write is exclusive; retain the original summary and publish
            # the independently checked correlation in a separate immutable file.
            write(dest/"session-correlation.json",s["correlation"])
        need(admitted==plan["max_posts"]==len(sessions),"campaign_cardinality")
    finally:
        write(out/"campaign-summary.json",{"plan_sha256":args.plan_sha,"sessions":sessions,
              "attempts_admitted":admitted,"wall_s":time.monotonic()-began,
              "release_verified":not manager.selected_journal.exists() and not listeners(8001),
              "semantic_acceptance":"NOT_ADJUDICATED","production_integration":False})
        write(out/"cost-screen.json",cost_screen(sessions,plan["schedule"]))
        blinded,mapping=blind_proposals(sessions,plan)
        write(out/"proposal-blind.json",blinded)
        write(out/"proposal-blind-mapping.json",mapping)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("fr","ja","zh","ja-labels","zh-labels","registry","lifecycle","lock","plan"):
        p.add_argument("--"+flag,type=Path,required=True)
    p.add_argument("--expected-commit",required=True)
    p.add_argument("--execute",action="store_true")
    p.add_argument("--plan-sha")
    p.add_argument("--approval",type=Path)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    os.umask(0o077)
    parent=args.plan.absolute().parent.resolve(strict=True)
    need(not any((q/".git").exists() for q in (parent,*parent.parents))
         and not parent.stat().st_mode & 0o077,"private_plan_directory")
    if args.execute:
        need(args.output is not None and args.output.absolute().parent.resolve(strict=True)==parent
             and not args.output.exists()
             and not args.plan.with_name(args.plan.name+".execution-started").exists()
             and args.approval is not None and args.plan_sha is not None
             and sha(args.plan.read_bytes())==args.plan_sha,"approved_fresh_execution")
        approval=parse(args.approval.read_bytes())
        need(approval.get("plan_sha256")==args.plan_sha and approval.get("commit")==args.expected_commit
             and isinstance(approval.get("operator_verbatim"),str) and approval["operator_verbatim"].strip(),
             "operator_approval_receipt")
    else:
        need(args.plan_sha is None and args.output is None and args.approval is None
             and not args.plan.exists(),"prepare_only_new_plan")
    plan,resource,snapshot,lock,assessments=freeze(args)
    raw=encode(plan)+b"\n"
    if not args.execute:
        with args.plan.open("xb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        print(json.dumps({"status":"PREPARED_NO_INFERENCE","plan_sha256":sha(raw),
                          "sessions":plan["max_sessions"],"physical_posts":plan["max_posts"],
                          "max_requested_completion_tokens":plan["max_requested_completion_tokens"],
                          "admitted_languages":list(assessments),"excluded_languages":list(plan["gaps"])}))
        return
    need(sha(raw)==args.plan_sha and args.plan.read_bytes()==raw,"frozen_plan_drift")
    execute(plan,resource,snapshot,lock,args,assessments)


if __name__=="__main__":
    main()

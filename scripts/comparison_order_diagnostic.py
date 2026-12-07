"""Bounded exposed-case order diagnostic, not an independent quality benchmark.

Use only the Phase A frozen bundles and the existing owned native client.
No source, proposal, production checkpoint, selection or deployment mutation.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

from nvidia_transcribe import basalt_messages_client as native
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_execution import comparison_ownership, keyed_decisions, _unique
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from scripts.semantic_evidence import admit_source, frozen, verify_bundle, prepare_comparison_order

# Exact Phase A artifacts, not dynamic discovery or witness-specific production
# behavior. These bind this exposed diagnostic campaign only.
EXPOSED = {
    "fr": {
        "manifest": "252d9d2489b743c6cba36f12f688958f18b95c032ad9d3020c889df34f5a722a",
        "inputs": "8fd3fc6f85a3be6dc7b6245c322a39f7add41b61b446a82eb7a5da796bbed910",
        "cases": "c0d8a7495918e23c6ca5c45601bf04d9c0dc093a3aacc0d35b4d0c299100f3d3",
        "audit": "d0d12ecd1a984952457285a9250d43f5f693f26b51ede6e90479542a0467c908",
        "contract": "c5e1e660402a12543e7f8b72bd7289d5fcddc2eb03f20f80ad47b3e777cc58ad",
        "checkpoint": "e69eb5a7bebd1b8ed76c01551e38562797af1091909781c8f78f14f90b11c239",
        "requests": ("98e30df84915e32fb374670ec1e4719a49b845dbc419c0c04c5bc2f08a57eb27",
                     "b95b4c2a55bc5e67c033b30b7e20546b52ca9d08439fa3cb06fe75f8ca6d7937"),
        "owners": 7,
    },
    "ja": {
        "manifest": "1b5c548e27b802f0e7aceadebecd23b8d7d5d07226e23620be4f13491d4bae16",
        "inputs": "2c80ff84908c72de8029cd8ac0e89df750771f62899cddf80fc9a5949953709f",
        "cases": "dbac49d9758ca6bb164e60600094ccde096e6fe0c3911ca1ab39ea99ea60c046",
        "audit": "3f5abcba5b38e3d293229bf79721f8245961bc6b355635a923ba3d2105373ae4",
        "contract": "d8a3d60e51efe5fcfaec1cc8142aee79411044e533d7f660a4533da74e66e132",
        "checkpoint": "d9d77db72608f436bd3749477063ff3d208990ac73e17b53e6f78bb1fc501ece",
        "requests": ("87e60ff8056a9de4a61723553dddaf1a17e05b6b0a226d14d0623dd25e766777",
                     "bf385206d33ac99e936f3fde34415e2ae4aec91043b9a87219813975ca494021",
                     "4f9b21e4788fb0c41baedb5a8f9aa7dd9b8b25fb376a5057bad33481acdb8689",
                     "886c5367396256fa98b9a1731774b150c236c58e396f851917038c962f236a4a",
                     "b4581d0821cc3fd379e8471fb748f7e8e311952b09bc465c4fb584f0b7730015",
                     "fb1a43aa4880a9eae947be4b96f82a1e712115822ad17e4b1c4114936b397d1b"),
        "owners": 37,
    },
}
CAP = 8192
BUDGET = 1024
EFFORT = "xhigh"
CALL_LIMIT = 16
CAMPAIGN_ADMISSION_SECONDS = 1200
CALL_TIMEOUT_SECONDS = 120


def read_json_bytes(data):
    return json.loads(data, object_pairs_hook=_unique)


def same_json(a, b):
    # Unlike canonical digest, compare insertion order as retained.
    return json.dumps(a, ensure_ascii=False, allow_nan=False, separators=(",", ":")) == json.dumps(
        b, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def wire_bytes(arm):
    body, images = native.wire_body(
        arm["messages"], CAP, BUDGET, EFFORT,
        {"type": "json_schema", "schema": arm["schema"]}, 0.0)
    if images:
        raise ValueError("Frozen exposed comparison requests must be text-only")
    return native.canonical(body)


def historical_wire_identity(control, request):
    """Reconstruct exact sent bytes; match the historical actual byte hash."""
    diagnostics = request["diagnostics"]
    attempts = diagnostics["completion_attempts"]
    if len(attempts) != 1 or diagnostics["protocol"] != "basalt_anthropic_messages":
        raise ValueError("Historical native comparison settings not admitted")
    att = attempts[0]
    if (att["max_tokens"] != CAP or att["thinking_budget_sent"] != BUDGET
            or att["reasoning_effort_sent"] != EFFORT or att["stop_reason"] != "end_turn"
            or not att["response_format_sent"]):
        raise ValueError("Historical comparison controls mismatch")
    actual = native.sha(wire_bytes(control))
    if actual != att["request_sha256"]:
        raise ValueError("Reconstructed historical HTTP request digest mismatch")
    return actual


def admit_recording(path, spec, language):
    path = Path(path)
    verify_bundle(path)
    frozen(path / "manifest.json", spec["manifest"])
    paths = {"contract": "original-contract.json", "checkpoint": "original-review-checkpoint.json",
             "audit": "order-audit.json", "inputs": "matched-inputs.json",
             "cases": "assessment-cases.json"}
    documents = {key: read_json_bytes(frozen(path / name, spec[key])) for key, name in paths.items()}
    contract, checkpoint = documents["contract"], documents["checkpoint"]
    if contract["source_language"] != language:
        raise ValueError("Wrong frozen recording language")
    audit, arms, cases = prepare_comparison_order(contract, checkpoint, list(spec["requests"]))
    # Preserve original insertion order and verify the complete prepared input,
    # not only a digest of sorted JSON. Execution metadata is Phase A authority.
    stored_audit = {k:v for k,v in documents["audit"].items()
                    if k not in ("execution", "input_sha256")}
    if not (same_json(audit, stored_audit) and same_json(arms, documents["inputs"])
            and same_json(cases, documents["cases"])):
        raise ValueError("Frozen prepared content differs from original replay")
    if len(cases["cases"]) != spec["owners"] or len(arms["requests"]) != len(spec["requests"]):
        raise ValueError("Incomplete frozen exposed cohort")
    requests = []
    for item, order in zip(arms["requests"], audit["requests"]):
        ref = item["request_sha256"]
        if ref != order["request_sha256"] or item["state"] not in ("matched_order_contrast", "aligned_control"):
            raise ValueError("Unadmitted order contrast")
        request = checkpoint["records"][order["batch_key"]]["record"]["requests"][ref]
        reconstructed = historical_wire_identity(item["control"], request)
        candidate_sha = native.sha(wire_bytes(item["candidate"]))
        if (reconstructed == candidate_sha) != (item["state"] == "aligned_control"):
            raise ValueError("Actual serialized A/B geometry does not match treatment")
        requests.append({"language": language, "request_sha256": ref, "state": item["state"],
                         "control": item["control"], "candidate": item["candidate"],
                         "A_wire_sha256": reconstructed, "B_wire_sha256": candidate_sha,
                         "owners": len(order["order"]["passage_owners"])})
    return contract["translation_review"], requests


def build_schedule(recordings):
    # Counterbalance by request pair, not by individual owner. Aligned request
    # is repeated unchanged as a variability/warm-state control.
    schedule = []
    for index, item in enumerate(recordings):
        for arm in (("A", "B") if index % 2 == 0 else ("B", "A")):
            schedule.append({"sequence": len(schedule) + 1, "pair": index + 1,
                             "language": item["language"], "request_sha256": item["request_sha256"],
                             "state": item["state"], "owners": item["owners"], "arm": arm,
                             "input": item["control" if arm == "A" else "candidate"],
                             "wire_sha256": item[arm + "_wire_sha256"]})
    return schedule


def durable_write(path, data):
    # Native private writer uses exclusive creation, mode 0600 and no symlinks.
    native.private_write(path, data)
    with Path(path).open("rb") as handle:
        os.fsync(handle.fileno())
    native._sync_parent(Path(path))


def evaluate_response(response, task, raw_reply, *, ownership_schema=None, decoder=None):
    diag = response["_client_request_diagnostics"]
    attempts = diag["completion_attempts"]
    if len(attempts) != 1 or diag["protocol"] != "basalt_anthropic_messages":
        raise ValueError("Expected one positively correlated native attempt")
    att = attempts[0]
    if (att["request_sha256"] != task["wire_sha256"]
            or att["response_sha256"] != native.sha(raw_reply)
            or att["max_tokens"] != CAP or att["thinking_budget_sent"] != BUDGET
            or att["reasoning_effort_sent"] != EFFORT or not att["response_format_sent"]):
        raise ValueError("Actual native request/response identity or controls mismatch")
    payload = read_json_bytes(task["input"]["messages"][-1]["content"])
    aliases, _, members = comparison_ownership(payload, task["input"]["schema"] if ownership_schema is None else ownership_schema)
    extended = {}
    try:
        if decoder is None:
            decoded = keyed_decisions(response, aliases)
        else:
            decoded, extended = decoder(response, aliases, task["input"]["schema"])
        error = None
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        # Preserve terminal invalid/length results without replay or partial
        # admission. Do not include error text that might disclose dialogue.
        decoded, error = {}, type(exc).__name__
    result = {"state": "complete" if error is None else "invalid_terminal",
            "validation_error_type": error, "aliases": aliases, "members": members,
            "decoded": decoded, "native_attempt": att,
            "normalized_response_sha256": digest(response["choices"])}
    if decoder is not None:
        result["extended_findings"] = extended if error is None else {}
    return result


def execute_one(client, task, output, *, evaluator=evaluate_response):
    output.mkdir(mode=0o700)
    durable_write(output / "planned-input.json", task)
    raw_reply = None
    original = native.read_response

    def observe(http, method, path, **kwargs):
        nonlocal raw_reply
        if method != "POST" or path != "/v1/messages":
            return original(http, method, path, **kwargs)
        body = kwargs["content"]
        if raw_reply is not None or native.sha(body) != task["wire_sha256"]:
            raise ValueError("Unexpected physical request or actual wire identity")
        durable_write(output / "request.http.json", body)
        status, raw_reply = original(http, method, path, **kwargs)
        durable_write(output / "response.http.json", raw_reply)
        durable_write(output / "http-status.json", {"status": status})
        return status, raw_reply

    # Read-only instrumentation of the existing transport, not a substitute
    # native client. It does not modify the wire, ownership, guards or retry.
    with patch.object(native, "read_response", observe):
        response = client.complete(messages=task["input"]["messages"],
            max_tokens=CAP, temperature=0.0, thinking_budget=BUDGET,
            reasoning_effort=EFFORT, strict_reasoning_effort=True,
            response_format={"type": "json_schema", "schema": task["input"]["schema"]},
            stop_on_whitespace_loop=True)
    durable_write(output / "normalized-response.json", response)
    if raw_reply is None:
        raise ValueError("Missing observed HTTP response bytes")
    result = evaluator(response, task, raw_reply)
    durable_write(output / "decision-receipt.json",
                  {k:v for k,v in task.items() if k != "input"} | result)
    return result


def run_public(args):
    from scripts.evaluate_semantic_review import admit_replay_runtime
    execution = admit_source(args.source_root, args.expected_commit)
    root = Path(args.source_root).resolve()
    if not Path(__file__).resolve().is_relative_to(root / "scripts") or not Path(
            native.__file__).resolve().is_relative_to(root / "src/nvidia_transcribe"):
        raise ValueError("Wrong diagnostic producer/transport import")
    reports, records = [], []
    for lang in ("fr", "ja"):
        report, rows = admit_recording(getattr(args, lang + "_bundle"), EXPOSED[lang], lang)
        reports.append(report)
        records.extend(rows)
    schedule = build_schedule(records)
    if len(schedule) != CALL_LIMIT or sum(r["owners"] for r in records) != 44:
        raise ValueError("Wrong frozen diagnostic cohort")
    output = Path(args.output).absolute()
    parent = output.parent.resolve(strict=True)
    if any((p / ".git").exists() for p in (parent, *parent.parents)):
        raise ValueError("Diagnostic output must be outside Git")
    output = parent / output.name
    output.mkdir(mode=0o700)
    durable_write(output / "execution-plan.json", {"schema": "nemovox-private-order-diagnostic/v1",
        "execution": execution, "scope": "exposed_only_not_independent_semantic_qualification",
        "controls": {"cap":CAP, "thinking_budget":BUDGET, "effort":EFFORT,
                     "temperature":0.0, "call_limit":CALL_LIMIT, "call_timeout_s":CALL_TIMEOUT_SECONDS,
                     "admission_seconds":CAMPAIGN_ADMISSION_SECONDS},
        "frozen_bundle_identities": EXPOSED, "schedule": schedule})
    # A useful deterministic reconstruction result even before explicit live
    # authorization. No registry observation/acquisition in preflight mode.
    if not args.execute:
        return 0
    resource = load_model_resources(args.model_resources).resolve(
        "translation_review", resource_name=args.review_resource)
    started = time.monotonic()
    completed = []
    released = False
    manager = ModelLifecycle()
    try:
        with managed_text_client(manager, resource, timeout_s=CALL_TIMEOUT_SECONDS,
                                 reasoning_effort=EFFORT, wire_protocol="basalt_messages") as client:
            for report in reports:
                admit_replay_runtime(report, resource, client)
            durable_write(output / "observed-runtime.json", client.execution_receipt)
            journal = output / "diagnostic.json"
            client.bind_native_attempt_journal(journal)
            for task in schedule:
                if time.monotonic() - started >= CAMPAIGN_ADMISSION_SECONDS:
                    raise TimeoutError("Diagnostic campaign admission limit")
                dest = output / f"attempt-{task['sequence']:02d}"
                result = execute_one(client, task, dest)
                # Preserve the original terminal sidecar before the next POST.
                terminal = output / ".diagnostic.json.basalt-terminal"
                terminal_data = terminal.read_bytes()
                term = read_json_bytes(terminal_data)["receipt"]
                att = result["native_attempt"]
                if any(term[k] != att[k] for k in ("request_sha256", "response_sha256",
                           "client_request_id", "response_id", "native_session", "max_tokens", "stop_reason")):
                    raise ValueError("Native terminal sidecar mismatch")
                durable_write(dest / "native-terminal.json", terminal_data)
                if (output / ".diagnostic.json.basalt-inflight").exists():
                    raise ValueError("Unresolved native attempt")
                completed.append({"sequence": task["sequence"], "state":result["state"],
                                  "request_sha256":task["request_sha256"], "arm":task["arm"],
                                  "native_attempt":att})
            client.check_execution_identity()
        released = True
    finally:
        durable_write(output / "execution-summary.json", {"execution":execution,
            "completed":completed, "expected_calls":CALL_LIMIT,
            "managed_scope_exited_cleanly":released, "wall_s":time.monotonic()-started,
            "selected_model_stages":manager.selected_stages,
            "production_admission":False, "independent_quality_assessed":False})
    # Invalid terminal outputs are preserved and reported as such, never
    # called a passed semantic qualification.
    return 0 if len(completed)==CALL_LIMIT and all(x["state"]=="complete" for x in completed) else 1

"""Issue 52 C: private independent matched comparator qualification.

The baseline is the authenticated v3 request from the exact baseline worktree.
The candidate is serialized and replayed by the current production code.
No historical production compatibility mode, media, reference or new proposals.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import time
from unittest.mock import patch

import httpx

from nvidia_transcribe import review_execution as execution
from nvidia_transcribe import translation_review as review
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.model_resources import load_model_resources
from scripts.qualify_comparator_controls import run_controls

BASE = "97aa20cf96a8630c5b53a1106adebb7e40e9130f"
AB_COMMIT = "d1c931cf19c7d26fc4d03179380f595f89c2c6b0"
AB_FREEZE = "cd7a4abb7d3d424cd21fe1590c63c127b189a8b73872b1a154f5ec36541076a2"
SCHEMA = "nemovox-issue52-independent/v1"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, value):
    path = Path(path)
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out, ensure_ascii=False, indent=2)


def canonical_id(members, atomic):
    return "passage:" + review.text_digest(json.dumps(members)) if atomic else members[0]


def ownership(payload, schema):
    rows = payload["complete_target_passage"]
    ids = [r["utterance_id"] for r in rows]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("duplicate or empty passage rows")
    for row in rows:
        for field in ("source_text", "machine_translation", "proposed_translation"):
            if not isinstance(row[field], str):
                raise ValueError("invalid alternative")
    by_key = {}
    used = set()
    for d in payload["comparisons"]:
        if set(d) != {"key", "target_ids", "atomic"} or type(d["atomic"]) is not bool:
            raise ValueError("invalid ownership record")
        key, members = d["key"], d["target_ids"]
        if (key in by_key or not isinstance(members, list) or not members
                or len(members) != len(set(members)) or not set(members) <= set(ids)
                or used.intersection(members)
                or (len(members) > 1) != d["atomic"]):
            raise ValueError("invalid or overlapping ownership")
        positions = [ids.index(uid) for uid in members]
        if positions != list(range(positions[0], positions[0] + len(positions))):
            raise ValueError("noncontiguous or reordered allocation")
        used.update(members)
        by_key[key] = canonical_id(members, d["atomic"])
    keys = schema["properties"]["decisions"]["required"]
    if len(keys) != len(set(keys)) or set(keys) != set(by_key):
        raise ValueError("schema/ownership mismatch")
    aliases, expected = execution.keyed_schema([by_key[k] for k in keys])
    if schema != expected or aliases != by_key:
        raise ValueError("current keyed schema differs")
    return by_key


def candidate_messages(request):
    """Use the actual current serializer on the authenticated v3 projection."""
    payload = json.loads(request["messages"][-1]["content"])
    aliases = ownership(payload, request["schema"])
    raw = deepcopy(payload)
    raw["comparisons"] = [{"utterance_id": d["target_ids"][0]}
                          for d in payload["comparisons"] if not d["atomic"]]
    raw["passage_checks"] = [{"utterance_id": aliases[d["key"]], "target_ids": d["target_ids"]}
                             for d in payload["comparisons"] if d["atomic"]]
    original = deepcopy(request["messages"])
    prefix, sep, _ = original[0]["content"].partition(" RESPONSE CONTRACT:")
    if not sep:
        raise ValueError("missing historical response contract")
    original[0]["content"] = prefix
    original[-1]["content"] = json.dumps(raw, ensure_ascii=False, separators=(",", ":"))
    keys = request["schema"]["properties"]["decisions"]["required"]
    candidate, current_aliases, schema = execution.comparison_messages(
        original, [aliases[k] for k in keys], recovery=request["stage"] == "comparison_recovery")
    actual = json.loads(candidate[-1]["content"])
    actual_aliases, rows, members = execution.comparison_ownership(actual, schema)
    if (current_aliases != aliases or actual_aliases != aliases or schema != request["schema"]
            or rows != payload["complete_target_passage"]
            or members != {aliases[d["key"]]: d["target_ids"] for d in payload["comparisons"]}
            or {k:v for k,v in actual.items() if k != "ordered_passage"} !=
               {k:v for k,v in payload.items() if k not in ("comparisons", "complete_target_passage")}):
        raise ValueError("production serializer changed frozen ownership, content or evidence")
    return original, candidate


def verify_ab(path, expected):
    """Authenticate the sole vocabulary addition to the six evaluated messages."""
    if expected != AB_FREEZE or sha(path) != expected:
        raise ValueError("wrong sealed A+B freeze")
    frozen = read(path)
    if frozen["source_commit"] != AB_COMMIT or len(frozen["cases"]) != 6:
        raise ValueError("wrong A+B identity")
    for case in frozen["cases"]:
        _, candidate = candidate_messages(case["request"])
        assert_choice_binding_delta(case["candidate"], candidate)
    return {"ab_freeze_sha256": expected, "choice_binding_only_cases": len(frozen["cases"])}


def assert_choice_binding_delta(previous, current):
    """Exact wire message equality except for the one declared enum mapping."""
    expected = deepcopy(previous)
    system = expected[0]["content"]
    marker = "Avoid repeated whitespace and long reasoning in the final answer."
    if system.count(marker) != 1 or execution.CHOICE_BINDING in system:
        raise ValueError("unexpected prior comparator contract")
    expected[0]["content"] = system.replace(marker, execution.CHOICE_BINDING + marker)
    if expected != current:
        raise ValueError("production messages differ beyond the explicit choice binding")


def admit(spec):
    for key in ("checkpoint", "contract"):
        if sha(spec[key]) != spec[key + "_sha256"]:
            raise ValueError("frozen input digest mismatch: " + key)
    doc = read(spec["checkpoint"])
    if doc["schema"] != "native-review-progress/v3":
        raise ValueError("not current v3 checkpoint")
    found = []
    for batch, wrapped in doc["records"].items():
        record = wrapped["record"]
        if digest(record) != wrapped["sha256"] or batch != record["base_sha256"]:
            raise ValueError("checkpoint record mismatch")
        if spec["request_sha256"] in record["requests"]:
            found.append(record)
    if len(found) != 1:
        raise ValueError("request not uniquely retained")
    record = found[0]
    req = record["requests"][spec["request_sha256"]]
    if digest(req) != spec["request_sha256"] or req["stage"] != "comparison":
        raise ValueError("request identity/stage mismatch")
    payload = json.loads(req["messages"][-1]["content"])
    aliases = ownership(payload, req["schema"])
    contract = read(spec["contract"])
    recording = contract["source"]["content_sha256"]
    if (spec["exposure"] != "independent" or spec["baseline_commit"] != BASE
            or recording != spec["recording_sha256"] or not spec["cohort_reason"].strip()):
        raise ValueError("independent provenance declaration missing or mismatched")
    rows = {review._uid(r, i): r for i, r in enumerate(contract["utterances"])}
    if len(rows) != len(contract["utterances"]):
        raise ValueError("duplicate contract occurrence")
    entries = record["entries"]
    for row in payload["complete_target_passage"]:
        uid = row["utterance_id"]
        if (rows[uid]["source_text"] != row["source_text"]
                or rows[uid]["machine_translated_text"] != row["machine_translation"]
                or entries[uid]["corrected_text"] != row["proposed_translation"]):
            raise ValueError("frozen source/primary/proposal mismatch")
    historical = execution.keyed_decisions({"choices": req["response"]}, aliases)
    # Authenticate production atomic allocations, including unchanged
    # constituents, against the exact ordered source and alternatives.
    targets = [{k: v for k, v in row.items() if k != "proposed_translation"}
               for row in payload["complete_target_passage"]]
    computed_passages = {p["utterance_id"]: p for p in review._passage_checks(targets, entries)}
    passages = []
    for d in payload["comparisons"]:
        if d["atomic"]:
            passage = computed_passages[aliases[d["key"]]]
            if (not passage.get("atomic_connected_allocation")
                    or passage["target_ids"] != d["target_ids"]):
                raise ValueError("retained atomic ownership mismatch")
            passages.append(passage)
    for d in payload["comparisons"]:
        verdict = historical[aliases[d["key"]]]
        for uid in d["target_ids"]:
            item = entries[uid]
            if not item["changed"]:
                continue
            expected = ({**verdict, "utterance_id": uid, "atomic_verdict_id": verdict["utterance_id"]}
                        if d["atomic"] else verdict)
            if item.get("comparison_request_sha256") != spec["request_sha256"] or item.get("comparative_review") != expected:
                raise ValueError("retained mapping mismatch or superseded response")
            if d["atomic"] and item.get("passage_review") != {
                    **computed_passages[verdict["utterance_id"]], "verdict": verdict}:
                raise ValueError("retained atomic receipt mismatch")
    original, candidate = candidate_messages(req)
    regenerated = req["messages"]
    schema = req["schema"]
    settings = contract["translation_review"]["review_policy"]
    report = contract["translation_review"]
    if settings["wire_protocol"] != "ninfer_messages":
        raise ValueError("wrong comparator wire protocol")
    max_tokens = settings["max_tokens"]
    attempts = req["diagnostics"]["completion_attempts"]
    if (not attempts or attempts[0]["max_tokens"] != max_tokens
            or req["diagnostics"]["thinking_budget_sent"] != 1024
            or req["diagnostics"]["reasoning_effort_sent"] != "xhigh"):
        raise ValueError("retained comparator settings mismatch")
    return {"spec": spec, "request": req, "baseline": regenerated, "candidate": candidate,
            "schema": schema, "aliases": aliases, "historical": historical,
            "entries": entries, "passages": passages,
            "resource": report["resource_fingerprint"], "max_tokens": max_tokens,
            "original": original, "recording_sha256": recording,
            "historical_selected": {u: rows[u].get("translated_text") for u in entries}}


def selection_projection(case, decisions):
    """Comparator choice only; deliberately not final pipeline delivery."""
    payload = json.loads(case["baseline"][-1]["content"])
    owners = {uid: case["aliases"][d["key"]] for d in payload["comparisons"] for uid in d["target_ids"]}
    result = []
    for row in payload["complete_target_passage"]:
        uid = row["utterance_id"]
        owner = owners.get(uid)
        decision = decisions.get(owner)
        result.append({"id": uid, "owner": owner, "source": row["source_text"],
                       "primary": row["machine_translation"], "proposal": row["proposed_translation"],
                       "decision": decision, "comparator_selected": row["proposed_translation"]
                       if decision and decision["choice"] == "proposal" else row["machine_translation"],
                       "historical_delivered": case["historical_selected"].get(uid)})
    return result


def replay_mapping(case, arm, response):
    """Feed a validated decoded reply through the actual production mapper.

    Inject only the frozen representation and already observed response.
    No live calls, no production checkpoint writes, no claimed continuation.
    """
    expected = execution.keyed_decisions(response, case["aliases"])
    ids = [case["aliases"][k] for k in case["schema"]["properties"]["decisions"]["required"]]
    passage_ids = {p["utterance_id"] for p in case["passages"]}
    entries = deepcopy(case["entries"])
    members = {uid for p in case["passages"] for uid in p["target_ids"]}
    members.update(uid for uid in ids if uid not in passage_ids)
    changed = {uid for uid in members if entries[uid]["changed"]}
    for uid in changed:
        for key in ("comparison_request_sha256", "comparative_review", "passage_review",
                    "comparison_recovery", "deferred_comparison"):
            entries[uid].pop(key, None)
        if entries[uid].get("supplement_error"):
            raise ValueError("cannot replay deferred proposal")
    state = {"requests": {}}
    progress = execution.ReviewProgress(None, False)
    invocations = []
    class FrozenClient:
        def complete(self, **kwargs):
            invocations.append(kwargs)
            if len(invocations) != 1 or kwargs["messages"] != case[arm]:
                raise ValueError("unexpected replay call")
            return deepcopy(response)
    def serializer(_messages, requested, *, recovery=False):
        if requested != ids or recovery:
            raise ValueError("unexpected replay scope")
        return deepcopy(case[arm]), case["aliases"], case["schema"]
    def execute():
        return review._native_comparisons(
            FrozenClient(), case["original"], ids, [i for i in ids if i not in passage_ids],
            case["passages"], entries, SimpleNamespace(max_tokens=case["max_tokens"]),
            progress, state, [], [])
    if arm == "candidate":
        # No serializer patch: exercise the actual production request path.
        counts = execute()
    else:
        # Diagnostic historical response mapping only, never production admission.
        with patch.object(review, "keyed_messages", serializer):
            counts = execute()
    if len(invocations) != 1 or counts["comparative"] != 1:
        raise ValueError("mapping did not complete in one replay")
    ref = next(iter(state["requests"]))
    if len(state["requests"]) != 1 or digest(state["requests"][ref]) != ref:
        raise ValueError("invalid experimental request receipt")
    for uid in changed:
        item = state["entries"][uid]
        passage = next((p for p in case["passages"] if uid in p["target_ids"]), None)
        decision = expected[passage["utterance_id"] if passage else uid]
        mapped = ({**decision, "utterance_id": uid, "atomic_verdict_id": passage["utterance_id"]}
                  if passage else decision)
        if item["comparative_review"] != mapped or item["comparison_request_sha256"] != ref:
            raise ValueError("production mapping mismatch")
        if passage and item["passage_review"] != {**passage, "verdict": decision}:
            raise ValueError("production atomic mapping mismatch")
    return {"request_sha256": ref, "request": state["requests"][ref],
            "mapped_entries": {uid: state["entries"][uid] for uid in sorted(changed)},
            "counts": counts, "production_admission": False}


def run_arm(client, case, arm, out):
    messages = case[arm]
    wire = []
    original = httpx.Client.send
    def observe(self, request, *args, **kwargs):
        if request.url.path.endswith("/messages"):
            # HTTP entity bytes, not TLS packets. Never collect headers.
            rec = {"request_hex": request.content.hex(),
                   "request_sha256": hashlib.sha256(request.content).hexdigest()}
            wire.append(rec)
            response = original(self, request, *args, **kwargs)
            body = response.read()
            rec.update(status=response.status_code, response_hex=body.hex(),
                       response_sha256=hashlib.sha256(body).hexdigest())
            return response
        return original(self, request, *args, **kwargs)
    started = time.monotonic()
    response = None
    decisions = {}
    mapping = None
    error = None
    try:
        with patch.object(httpx.Client, "send", observe):
            response = client.complete(messages=messages, max_tokens=case["max_tokens"],
                temperature=0., response_format={"type": "json_schema", "schema": case["schema"]},
                thinking_budget=1024, reasoning_effort="xhigh", strict_reasoning_effort=True,
                stop_on_whitespace_loop=True)
        decisions = execution.keyed_decisions(response, case["aliases"])
        mapping = replay_mapping(case, arm, response)
    except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError) as exc:
        # Do not expose transport URL or credentials in the summary.
        error = type(exc).__name__
    finally:
        dump(out, {"arm": arm, "messages": messages, "schema": case["schema"],
                   "aliases": case["aliases"], "response": response, "wire": wire,
                   "elapsed_s": time.monotonic() - started, "error_type": error,
                   "decisions": decisions, "mapping": mapping,
                   "selection_projection": selection_projection(case, decisions),
                   "production_admission": False})
    return error is None and bool(wire) and mapping is not None


def authenticate_source(expected):
    root = Path(__file__).resolve().parents[1]
    if Path.cwd().resolve() != root or not Path(execution.__file__).resolve().is_relative_to(root / "src"):
        raise ValueError("wrong source/import root")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if head != expected:
        raise ValueError("wrong experiment commit")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], check=True)
    return head


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["freeze", "run", "verify-ab", "controls"])
    p.add_argument("--plan")
    p.add_argument("--plan-sha256")
    p.add_argument("--output-dir")
    p.add_argument("--ab-frozen")
    p.add_argument("--expected-commit", required=True)
    p.add_argument("--model-resources")
    p.add_argument("--review-resource")
    p.add_argument("--freeze-sha256")
    args = p.parse_args()
    head = authenticate_source(args.expected_commit)
    if args.mode == "verify-ab":
        print(json.dumps(verify_ab(args.ab_frozen, args.freeze_sha256)))
        return
    if args.mode == "controls":
        if not args.output_dir:
            p.error("controls requires output-dir")
        resource = load_model_resources(args.model_resources).resolve(
            "translation_review", resource_name=args.review_resource)
        with managed_text_client(ModelLifecycle(), resource, timeout_s=600., reasoning_effort="xhigh",
                                 wire_protocol="ninfer_messages") as client:
            ok = run_controls(client, resource, args.output_dir, max_tokens=4096)
        authenticate_source(args.expected_commit)
        if not ok:
            raise SystemExit(1)
        return
    if not all((args.plan, args.plan_sha256, args.output_dir)):
        p.error("freeze/run require plan, plan-sha256 and output-dir")
    if sha(args.plan) != args.plan_sha256:
        raise ValueError("plan changed")
    plan = read(args.plan)
    if plan["schema"] != SCHEMA or not 2 <= len(plan["cases"]) <= 4:
        raise ValueError("require two to four predeclared independent cases")
    cases = [admit(spec) for spec in plan["cases"]]
    ids = [c["spec"]["request_sha256"] for c in cases]
    if len(set(ids)) != len(ids) or len({c["recording_sha256"] for c in cases}) < 2:
        raise ValueError("require unique requests from at least two independent recordings")
    if not any(json.loads(c["baseline"][-1]["content"])["source_language"] != "ja" for c in cases):
        raise ValueError("require at least one non-Japanese independent case")
    if len({digest(c["resource"]) for c in cases}) != 1:
        raise ValueError("mixed model/resource cohort")
    frozen = {"schema": SCHEMA, "source_commit": head, "plan_sha256": args.plan_sha256,
              "cases": cases}
    out = Path(args.output_dir)
    if args.mode == "freeze":
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        dump(out / "frozen.json", frozen)
        return
    frozen_path = out / "frozen.json"
    if sha(frozen_path) != args.freeze_sha256 or read(frozen_path) != frozen:
        raise ValueError("frozen cohort changed")
    result_dir = out / "matched"
    result_dir.mkdir(mode=0o700, exist_ok=False)
    resource = load_model_resources(args.model_resources).resolve(
        "translation_review", resource_name=args.review_resource)
    if resource.fingerprint() != cases[0]["resource"]:
        raise ValueError("resource changed")
    manager = ModelLifecycle()
    outcomes = []
    with managed_text_client(manager, resource, timeout_s=600., reasoning_effort="xhigh",
                             wire_protocol="ninfer_messages") as client:
        for i, case in enumerate(cases):
            for arm in (("baseline", "candidate") if i % 2 == 0 else ("candidate", "baseline")):
                ok = run_arm(client, case, arm, result_dir / f"{i:02d}-{arm}.json")
                outcomes.append({"case": i, "arm": arm, "parsed_and_observed": ok})
        control_ok = run_controls(client, resource, out / "controlled", max_tokens=cases[0]["max_tokens"])
    if sha(frozen_path) != args.freeze_sha256 or sha(args.plan) != args.plan_sha256:
        raise ValueError("input changed during execution")
    authenticate_source(args.expected_commit)
    dump(out / "outcomes.json", {"outcomes": outcomes, "controlled_pass": control_ok,
                                 "production_admission": False})
    if not control_ok or not all(item["parsed_and_observed"] for item in outcomes):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

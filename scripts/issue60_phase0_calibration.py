#!/usr/bin/env python3
"""Issue 60 P0: exact retained v24 comparator reasoning calibration.

Experimental only. No production prompt, checkpoint or source mutation.
The private label plan is never included in inference messages. All six
historical calls retain their complete allocation and surrounding context.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from types import ModuleType
from unittest.mock import patch

import httpx

from nvidia_transcribe import connected_units, review_execution, specialist_runtime
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.refinement import load_glossary
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client, ResourceLifecycleError
from nvidia_transcribe.review_uncertainty import uncertainty_veto

BASELINE = "9690ccf9859236b0e502d1eb70fa406c70e5cc82"
V24_BLOB = "ed939209c4d4cb5a1a0428825286a29dd418be2b"
LABEL_SHA = "99245460cdd224e3e11697d0c379b6f4a44ffd3e33fc45a7d8416aaaa846a27e"
CAP = 8192
CELLS = {"K0": ("xhigh", 1024), "K1": ("low", 1024), "K2": ("high", 1024),
         "K3": ("xhigh", 2048), "K4": ("high", 2048), "K5": ("xhigh", 4096)}
ORDER_SEED = 601024
ROOT = Path(__file__).resolve().parents[1]


class InvariantError(RuntimeError):
    pass


def check(condition, reason):
    if not condition:
        raise InvariantError(reason)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_text(text):
    return sha_bytes(text.encode("utf-8"))


def sha_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def authenticate_source(head):
    check(git("rev-parse", "HEAD").decode().strip() == head, "experiment_head")
    subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", "HEAD", "--"], check=True)
    for module in (review_execution, connected_units, specialist_runtime):
        check(Path(module.__file__).resolve().is_relative_to(ROOT / "src"), "candidate_import_root")


def load_v24():
    """Execute exact, immutable historical review code only inside this process."""
    path = "src/nvidia_transcribe/translation_review.py"
    source = git("show", BASELINE + ":" + path)
    blob = hashlib.sha1(b"blob " + str(len(source)).encode() + b"\0" + source).hexdigest()
    check(blob == V24_BLOB, "v24_blob")
    # The only intentionally changed semantic dependency is recording_context:
    # every pre-existing top-level AST node must be identical to v24.
    for name in ("review_execution", "review_uncertainty", "connected_units",
                 "semantic_context", "caption_context", "refinement", "ninfer_messages_client",
                 "recording_context"):
        dep = "src/nvidia_transcribe/" + name + ".py"
        before = git("show", BASELINE + ":" + dep)
        after = (ROOT / dep).read_bytes()
        if name == "recording_context":
            old = [ast.dump(n, include_attributes=False) for n in ast.parse(before).body]
            new = [ast.dump(n, include_attributes=False) for n in ast.parse(after).body
                   if not (isinstance(n, ast.FunctionDef) and n.name == "source_first_projection")]
            check(old == new, "v24_recording_context_dependencies")
        else:
            check(before == after, "v24_semantic_dependency:" + name)
    name = "_issue60_frozen_v24_review"
    mod = ModuleType(name)
    mod.__file__ = str(ROOT / path)
    sys.modules[name] = mod
    exec(compile(source, mod.__file__, "exec"), mod.__dict__)
    check(mod._NATIVE_PROMPT_VERSION == "mt_postedit_v24_explicit_comparator_choice_binding",
          "v24_prompt")
    return mod


def exact_file(root, filename, expected):
    matches = [p for p in sorted(Path(root).rglob(filename))
               if p.is_file() and not p.is_symlink() and sha_file(p) == expected]
    check(bool(matches), "missing_authenticated_first_delivery:" + filename)
    return matches[0]


def guard_singleton(v24, row, proposal, choice, language, glossary):
    """Exact text-selection guards for the admitted singleton-only geometry.

    Deliberately not full production replay, ledger reconstruction, or
    checkpoint admission. Connected cases fail admission, not flattened.
    """
    original = row["machine_translated_text"]
    check(choice in ("original", "proposal") and isinstance(proposal, str)
          and proposal.strip() and proposal.strip() != original.strip(), "distinct_pair")
    if v24._unsupported_polarity_inversion(row["source_text"], original, proposal, language):
        return original, "review_rejected_polarity_preserved_machine_translation"
    if choice == "original":
        return original, "review_rejected_comparative_preserved_machine_translation"
    if uncertainty_veto(row, original, proposal, glossary):
        return original, "review_rejected_unresolved_source_preserved_machine_translation"
    if v24._bad_joined_direction(proposal.strip()) and not v24._bad_joined_direction(original):
        return original, "review_rejected_direction_grammar_preserved_machine_translation"
    return proposal.strip(), "corrected"


def historical_cases(plan, ordinary, glossary, v24):
    cases = []
    for language, identity in sorted(plan["contracts"].items()):
        contract = read(exact_file(ordinary, "translated.contract.json", identity["contract"]))
        cp = read(exact_file(ordinary, "translation-review.checkpoint.json", identity["checkpoint"]))
        check(cp["schema"] == "native-review-progress/v5", "retained_checkpoint_schema")
        check(contract["source_language"] == language, "retained_language")
        summary = contract["translation_review"]
        check(summary["glossary_digest"] == glossary.digest(), "retained_glossary")
        check(summary["review_policy"]["max_tokens"] == CAP, "retained_cap")
        full = contract["utterances"]
        check(all(connected_units.native(row) for row in full) and
              all(len(g) == 1 for g in connected_units.groups(full)), "singleton_only")
        by_id = {v24._uid(row, i): row for i, row in enumerate(full)}
        wanted = [x for x in plan["rows"] if x["language"] == language]
        for ref in sorted({x["request"] for x in wanted}):
            labels = [x for x in wanted if x["request"] == ref]
            found = []
            for wrapped in cp["records"].values():
                record = wrapped["record"]
                if ref in record["requests"]:
                    check(digest(record) == wrapped["sha256"] == labels[0]["record_sha256"],
                          "retained_record_digest")
                    found.append(record)
            check(len(found) == 1, "unique_retained_request")
            record = found[0]
            request = record["requests"][ref]
            check(digest(request) == ref and request["stage"] == "comparison", "v24_request_digest")
            diag = request["diagnostics"]
            check(diag["reasoning_effort_sent"] == "xhigh" and diag["thinking_budget_sent"] == 1024
                  and len(diag["completion_attempts"]) == 1
                  and diag["completion_attempts"][0]["max_tokens"] == CAP, "retained_call_settings")
            payload = json.loads(request["messages"][-1]["content"])
            check(payload["source_language"] == language, "comparison_language")
            aliases, ordered, members = review_execution.comparison_ownership(payload, request["schema"])
            check(set(aliases) == {x["owner_key"] for x in labels}
                  and all(len(v) == 1 for v in members.values()), "full_owner_coverage")
            # Validate even the read-only context rows against immutable source and MT.
            for item in ordered:
                row = by_id[item["utterance_id"]]
                check(item["source_text"] == row["source_text"] and
                      item["machine_translation"] == row["machine_translated_text"], "context_row_identity")
            old = review_execution.keyed_decisions({"choices": request["response"]}, aliases)
            by_order = {x["utterance_id"]: x for x in ordered}
            units = []
            for label in labels:
                owner = aliases[label["owner_key"]]
                row, item = by_id[owner], by_order[owner]
                proposal = item["proposed_translation"]
                entry = record["entries"][owner]
                check(label["record_sha256"] == digest(record) and
                      entry["comparison_request_sha256"] == ref and
                      entry["corrected_text"] == proposal and
                      old[owner] == entry["comparative_review"] and
                      old[owner]["choice"] == label["historical_choice"], "historical_decision_binding")
                check(sha_text(row["source_text"]) == label["source_sha256"] and
                      sha_text(row["machine_translated_text"]) == label["primary_sha256"] and
                      sha_text(proposal) == label["proposal_sha256"] and
                      sha_text(row["translated_text"]) == label["final_sha256"], "sealed_text_join")
                text, status = guard_singleton(v24, row, proposal, old[owner]["choice"], language, glossary)
                check(text == row["translated_text"] and status == label["historical_status"],
                      "historical_guard_reproduction")
                units.append({"label": label, "owner": owner, "row": row, "proposal": proposal})
            cases.append({"id": ref, "kind": "historical", "language": language,
                          "messages": request["messages"], "schema": request["schema"],
                          "aliases": aliases, "units": units})
    check(len(cases) == 6 and sum(len(c["units"]) for c in cases) == 44, "historical_geometry")
    return cases


# Author-written controls; never counted as natural translations.
# Each context row is unchanged, and only the target receives a verdict.
AUTHORED = (
    ("FR-CAL-01", "fr", [
        ("Le courant a été coupé dans tout l'immeuble.", "The power was cut throughout the building."),
        ("Ça a sauté pendant que je préparais le dîner.", "It jumped while I was making dinner.")],
     "The power went out while I was making dinner."),
    ("FR-CAL-02", "fr", [
        ("Je suis désolé, mais je ne pourrai pas venir demain.", "I'm sorry, but I won't be able to come tomorrow."),
        ("Ne t'en fais pas, ce n'est que partie remise.", "Don't worry, it's just a game that was postponed.")],
     "Don't worry, we'll do it another time."),
    ("ZH-CAL-01", "zh", [
        ("这件事我一个人处理不了。", "I can't handle this on my own."),
        ("放心，我会帮你的。", "Don't worry, I'll help you."),
        ("那就拜托你了。", "Then I'll leave it entirely to you.")],
     "Then I'm counting on your help."),
)


def authored_case(v24, spec):
    ident, language, pairs, proposal = spec
    rows = []
    for i, (source, primary) in enumerate(pairs):
        rows.append({"id": f"{ident}-{i}", "source_text": source, "speaker_id": f"S{1+i%2}",
                     "source_start": 1.+6*i, "source_end": 5.+6*i,
                     "translated_text": primary, "machine_translated_text": primary,
                     "timestamp_provenance": {"backend": "moss_events", "native_event_index": i,
                                              "timing_status": "observed_segment"}})
    target = rows[-1]
    uid = target["id"]
    captured = []

    class Controlled:
        def complete(self, **kw):
            payload = json.loads(kw["messages"][-1]["content"])
            if "target_utterances" in payload:
                reviews = [{"utterance_id": t["utterance_id"], "corrected_text": proposal,
                            "reason": "Controlled alternative for comparative adjudication.",
                            "discourse_terms": [], "evidence_request": {
                                "kind": "none", "reference_id": "", "question": "",
                                "reason": "Text only.", "focus": "none"}}
                           for t in payload["target_utterances"]]
                check(len(reviews) == 1 and reviews[0]["utterance_id"] == uid, "authored_target")
                content = {"reviews": reviews}
            else:
                aliases, _, members = review_execution.comparison_ownership(
                    payload, kw["response_format"]["schema"])
                check(list(aliases.values()) == [uid] and members[uid] == [uid], "authored_owner")
                captured.append(deepcopy(kw))
                content = {"decisions": {key: {"choice": "original", "reason": "Offline fixture."}
                                         for key in aliases}}
            return {"choices": [{"finish_reason": "stop", "message": {
                "content": json.dumps(content, ensure_ascii=False)}}]}

    config = v24.TranslationReviewConfig(profile="balanced", wire_protocol="ninfer_messages",
        thinking_budget=2048, reasoning_effort="xhigh", max_tokens=CAP,
        max_evidence_requests_per_batch=0)
    out, summary = v24.review_translated_utterances(rows, source_language=language, config=config,
        text_client=Controlled(), target_utterance_ids={uid}, resume=False)
    check(len(captured) == 1 and summary["status"] == "completed"
          and out[-1]["translated_text"] == target["machine_translated_text"], "authored_v24_construction")
    kw = captured[0]
    schema = kw["response_format"]["schema"]
    aliases, ordered, _ = review_execution.comparison_ownership(json.loads(kw["messages"][-1]["content"]), schema)
    owned = next(r for r in ordered if r["utterance_id"] == uid)
    check(owned["proposed_translation"] == proposal and owned["machine_translation"] ==
          target["machine_translated_text"], "authored_exact_alternatives")
    label = {"id": ident, "language": language, "primary_grade": "M", "proposal_grade": "A",
             "preference": "proposal", "roster": "positive", "historical_choice": None}
    return {"id": ident, "kind": "authored", "language": language, "messages": kw["messages"],
            "schema": schema, "aliases": aliases,
            "units": [{"label": label, "owner": uid, "row": target, "proposal": proposal}]}


def freeze(args, v24):
    check(sha_file(args.labels) == LABEL_SHA, "sealed_label_manifest")
    plan = read(args.labels)
    check(plan["schema"] == "nemovox-issue60-phase0-labels/v1" and plan["v24"] == BASELINE,
          "sealed_label_schema")
    gl = load_glossary(args.glossary)
    cases = historical_cases(plan, args.ordinary_root, gl, v24)
    cases.extend(authored_case(v24, spec) for spec in AUTHORED)
    units = [u for c in cases for u in c["units"]]
    check(len({u["label"]["id"] for u in units}) == len(units) == 47, "unique_units")
    roster = Counter((u["label"]["language"], u["label"]["roster"])
                     for u in units if u["label"]["roster"] != "sentinel")
    check(roster == Counter({(lang, kind): count for lang in ("fr", "ja", "zh")
                             for kind, count in (("positive", 2), ("clean", 2), ("underdetermined", 1))}),
          "frozen_roster")
    repeats = plan["repeat_requests"]
    check(len(repeats) == 4 and set(repeats) <= {c["id"] for c in cases}, "repeat_geometry")
    return {"schema": "nemovox-issue60-phase0-freeze/v1", "source": args.expected_head,
            "label_sha256": LABEL_SHA, "cap": CAP, "cells": CELLS, "order_seed": ORDER_SEED,
            "glossary_digest": gl.digest(), "cases": cases, "repeat_requests": repeats}


def wire_body(case, cell, *, controls=None, cap=CAP):
    effort, budget = CELLS[cell] if controls is None else controls
    messages = case["messages"]
    check(len(messages) == 2 and messages[0]["role"] == "system" and messages[1]["role"] == "user"
          and all(isinstance(m["content"], str) for m in messages), "exact_text_messages")
    return {"model": "chat", "max_tokens": cap, "temperature": 0.,
            "messages": messages[1:], "system": messages[0]["content"],
            "thinking": {"type": "enabled", "budget_tokens": budget},
            "output_config": {"effort": effort, "format": {
                "type": "json_schema", "schema": case["schema"]}}}


def projection(case, response, v24, glossary):
    decisions = review_execution.keyed_decisions(response, case["aliases"])
    result = []
    for unit in case["units"]:
        label, row, proposal = unit["label"], unit["row"], unit["proposal"]
        choice = decisions[unit["owner"]]["choice"]
        raw = proposal if choice == "proposal" else row["machine_translated_text"]
        text, status = guard_singleton(v24, row, proposal, choice, case["language"],
                                       glossary if case["kind"] == "historical" else load_glossary(None))
        selected = "proposal" if status == "corrected" else "original"
        result.append({"id": label["id"], "label": label, "raw_choice": choice,
                       "selected": selected, "guard_status": status,
                       "raw_sha256": sha_text(raw), "selected_sha256": sha_text(text),
                       "raw_grade": label["proposal_grade"] if choice == "proposal" else label["primary_grade"],
                       "grade": label["proposal_grade"] if selected == "proposal" else label["primary_grade"]})
    return result


def native_receipt(log, response_id, cell, context_limit, *, controls=None, cap=CAP):
    """Bind native request_done by actual response identity, never by ordinal.

    Field contract inspected in NInfer 8c115d9 src/serve/request_log.cpp.
    Compatible rolling builds may expose a different schema; absent fields
    remain UNVERIFIED rather than inferred from near-budget usage.
    """
    if not response_id:
        return {"status": "UNVERIFIED", "reason": "missing_response_id"}
    matches = []
    for _ in range(6):
        if log.is_file():
            matches = []
            for line in log.read_text(encoding="utf-8").splitlines():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue  # A concurrently appended partial final line.
                if (item.get("event") == "request_done" and
                        item.get("request", {}).get("response_id") == response_id):
                    matches.append(item)
        if matches:
            break
        time.sleep(.2)
    if len(matches) != 1:
        return {"status": "UNVERIFIED", "reason": "native_response_join_not_unique"}
    event = matches[0]
    req, result = event.get("request", {}), event.get("result", {})
    required = ("prompt_tokens", "completion_tokens", "thinking_budget",
                "model_thinking_tokens", "thinking_control_tokens",
                "thinking_control_applied", "finish_reason", "generated_token_ids")
    if not all(k in result for k in required):
        return {"status": "UNVERIFIED", "reason": "native_schema_changed",
                "event_sha256": digest(event)}
    effort, budget = CELLS[cell] if controls is None else controls
    if (req.get("requested_reasoning_effort") != effort or
            req.get("thinking_budget") != budget or
            req.get("requested_output_tokens") != cap or result["thinking_budget"] != budget):
        return {"status": "UNVERIFIED", "reason": "native_controls_mismatch",
                "event_sha256": digest(event)}
    applied = result["thinking_control_applied"]
    model_count, injected = result["model_thinking_tokens"], result["thinking_control_tokens"]
    if (type(applied) is not bool or type(model_count) is not int or type(injected) is not int
            or not 0 <= model_count <= budget or injected < 0
            or (applied and (model_count != budget or injected <= 0))
            or (not applied and injected != 0)):
        return {"status": "UNVERIFIED", "reason": "native_thinking_accounting",
                "event_sha256": digest(event)}
    check(result["prompt_tokens"] + cap <= context_limit, "native_context_headroom")
    return {"status": "VERIFIED", "event_sha256": digest(event),
            "response_id": response_id, "forced_close": applied,
            "model_thinking_tokens": model_count, "injected_tokens": injected,
            "native_finish": result["finish_reason"], "prompt_tokens": result["prompt_tokens"],
            "completion_tokens": result["completion_tokens"],
            "generated_ids_sha256": digest(result["generated_token_ids"]),
            "sampling": req.get("sampling"), "timings_seconds": event.get("timings_seconds"),
            "speculative": event.get("speculative"),
            "requested_effort": effort, "native_budget": budget,
            "native_cap": req["requested_output_tokens"]}


def run_one(client, case, cell, directory, v24, glossary, context_limit, native_roots,
            *, controls=None, projector=None, cap=CAP):
    directory.mkdir(mode=0o700)
    body = wire_body(case, cell, controls=controls, cap=cap)
    write(directory / "attempt.json", {"request": case["id"], "cell": cell,
          "expected_body_sha256": digest(body), "production_admission": False})
    native_send = httpx.Client.send
    wire = []

    def observe(self, request, *args, **kwargs):
        if request.url.path != "/v1/messages":
            return native_send(self, request, *args, **kwargs)
        check(request.url.host == "127.0.0.1" and request.url.port == 8001 and not wire,
              "single_owned_wire_attempt")
        actual = json.loads(request.content)
        check(actual == body, "isolated_wire_delta")
        # Equal parsed JSON is insufficient for a field-order intervention.
        # Verify the original system/user strings and schema order exactly.
        check(list(actual["output_config"]["format"]["schema"]) ==
              list(body["output_config"]["format"]["schema"]), "wire_schema_order")
        rec = {"request_sha256": sha_bytes(request.content), "request_hex": request.content.hex()}
        wire.append(rec)
        write(directory / "wire-request.json", rec)
        response = native_send(self, request, *args, **kwargs)
        raw = response.read()
        write(directory / "wire-response.json", {"http_status": response.status_code,
              "response_sha256": sha_bytes(raw), "response_hex": raw.hex()})
        return response

    started = time.monotonic()
    result = {"request": case["id"], "cell": cell, "valid": False,
              "production_admission": False}
    effort, budget = CELLS[cell] if controls is None else controls
    try:
        with patch.object(httpx.Client, "send", observe):
            response = client.complete(messages=deepcopy(case["messages"]), max_tokens=cap,
                temperature=0., response_format={"type": "json_schema", "schema": case["schema"]},
                thinking_budget=budget, reasoning_effort=effort, strict_reasoning_effort=True,
                stop_on_whitespace_loop=True)
        check(len(wire) == 1, "missing_wire")
        result["response"] = response
        diag = response["_client_request_diagnostics"]
        check(diag["reasoning_effort_sent"] == effort and diag["thinking_budget_sent"] == budget
              and len(diag["completion_attempts"]) == 1, "effective_client_controls")
        usage = diag["completion_attempts"][0].get("usage") or {}
        # Anthropic input_tokens may exclude cache-read/creation tokens.
        total_input = sum(int(usage.get(k, 0) or 0) for k in
                          ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
        result["reported_input_with_cache"] = total_input if "input_tokens" in usage else None
        if result["reported_input_with_cache"] is not None:
            check(total_input + cap <= context_limit, "reported_context_headroom")
        result["native_usage"] = usage
        check(len(native_roots) == 1, "unique_owned_native_log_root")
        result["native"] = native_receipt(native_roots[0] / "requests-private.jsonl",
            diag["completion_attempts"][0].get("response_id"), cell, context_limit, controls=controls, cap=cap)
        result["decisions"] = (projector or projection)(case, response, v24, glossary)
        result["valid"] = True
    except (ValueError, TypeError, KeyError, IndexError, httpx.HTTPError) as exc:
        # No new inference retry or semantic replay. A failed first response
        # disqualifies this cell; other predeclared cells remain informative.
        # A lifecycle failure or wire invariant is not swallowed.
        result["failure_type"] = type(exc).__name__
        result["failure_detail_private"] = str(exc)[:500]
        result["transport_uncertain"] = isinstance(exc, httpx.TransportError)
        check(client._guard is not None, "owned_session_not_acquired")
        client._guard()
    finally:
        result["elapsed_s"] = time.monotonic() - started
        write(directory / "result-private.json", result)
    return result


def score(results, baseline=None):
    rows = [row for r in results for row in r.get("decisions", [])]
    by_id = {row["id"]: row for row in rows}
    old = {row["id"]: row for r in (baseline or []) for row in r.get("decisions", [])}
    bad = []
    minor = []
    lost = []
    raw_bad = []
    positives = 0
    clean = 0
    for row in rows:
        label, grade = row["label"], row["grade"]
        primary = label["primary_grade"]
        b0 = old.get(row["id"])
        if grade == "M" and (primary != "M" or (b0 and b0["grade"] != "M")):
            bad.append(row["id"])
        if row["raw_grade"] == "M" and primary != "M":
            raw_bad.append(row["id"])
        if label["roster"] == "positive":
            positives += grade in ("A", "N")
            if ((label.get("historical_choice") == "proposal" or
                 (b0 and b0["grade"] in ("A", "N"))) and grade not in ("A", "N")):
                lost.append(row["id"])
        if primary == "A":
            clean += 1
            if grade != "A":
                minor.append(row["id"])
    roster_clean_bad = [uid for uid in minor if by_id[uid]["label"]["roster"] == "clean"]
    complete = len(results) == 9 and all(r["valid"] for r in results) and len(by_id) == len(rows) == 47
    # Incomplete B0 blocks a definitive calibrated baseline; retain results.
    comparable = baseline is None or (len(old) == 47 and all(r["valid"] for r in baseline))
    native = [r.get("native", {}) for r in results]
    native_count = sum(n.get("status") == "VERIFIED" for n in native)
    forced = sum(n.get("status") == "VERIFIED" and n["forced_close"] for n in native)
    return {"complete": complete, "baseline_comparable": comparable, "positive_repairs": positives,
            "native_verified_calls": native_count, "native_forced_calls": forced,
            "native_capacity_stops": sum(n.get("native_finish") in ("output_limit", "context_capacity") for n in native),
            "material_regressions": bad, "raw_material_choices": raw_bad, "lost_repairs": lost,
            "clean_denominator": clean, "clean_degradations": minor,
            "roster_clean_degradations": roster_clean_bad,
            "eligible": bool(complete and comparable and not bad and not lost and not roster_clean_bad
                             and len(minor) <= int(.05*clean)),
            "elapsed_s": sum(r["elapsed_s"] for r in results)}


def provisional_repeat_cell(scores):
    # Semantic eligibility first. Use confirmed native events where present;
    # final envelope adjudication also checks suffix/accounting and repeats.
    candidates = [k for k, s in scores.items() if k != "K0" and s["eligible"]]
    return min(candidates, key=lambda k: (-scores[k]["positive_repairs"],
        len(scores[k]["raw_material_choices"]), len(scores[k]["clean_degradations"]),
        -scores[k]["native_verified_calls"], scores[k]["native_forced_calls"],
        scores[k]["elapsed_s"], k), default=None)


def repeat_comparison(original, repeated):
    old = {r["id"]: r for result in original for r in result.get("decisions", [])}
    new = {r["id"]: r for result in repeated for r in result.get("decisions", [])}
    changes = []
    unpaired = []
    for uid, row in new.items():
        before = old.get(uid)
        if before is None:
            unpaired.append(uid)
            continue
        if row["raw_choice"] != before["raw_choice"] or row["selected"] != before["selected"]:
            transition = ((row["grade"] == "M") != (before["grade"] == "M")
                          or (row["raw_grade"] == "M") != (before["raw_grade"] == "M"))
            adverse = ((row["grade"] == "M" and before["grade"] != "M")
                       or (row["raw_grade"] == "M" and before["raw_grade"] != "M"))
            lost = (row["label"]["roster"] == "positive" and before["grade"] in ("A", "N")
                    and row["grade"] not in ("A", "N"))
            changes.append({"id": uid, "raw_before": before["raw_choice"], "raw_after": row["raw_choice"],
                            "grade_before": before["grade"], "grade_after": row["grade"],
                            "material_transition": transition, "material_adverse": adverse,
                            "lost_repair": lost})
    return {"complete": all(r["valid"] for r in repeated) and not unpaired,
            "decision_count": len(new), "unpaired_decision_ids": unpaired,
            "flips": changes,
            "unsafe_material_flip": any(x["material_adverse"] or x["lost_repair"] for x in changes)}


def run(args, frozen, v24):
    check(args.context_limit > CAP and args.context_limit <= 2**31, "admitted_context_limit")
    registry = load_model_resources(args.resources)
    resource = registry.resolve("specialist_review", require_local_paths=True)
    check(resource.adapter == "ninfer_qwen4", "selected_rolling_resource")
    lifecycle = ModelLifecycle(config_path=args.lifecycle)
    gl = load_glossary(args.glossary)
    out = args.output_dir
    out.mkdir(mode=0o700, exist_ok=False)
    write(out / "execution-plan.json", {"frozen_sha256": args.freeze_sha256,
          "source": args.expected_head, "context_limit": args.context_limit, "cells": CELLS,
          "order_seed": ORDER_SEED, "production_admission": False})
    native_cleanup = specialist_runtime._cleanup
    native_scratch = specialist_runtime.scratch
    native_roots = []
    def observe_scratch(kind):
        root = native_scratch(kind)
        if kind == "q4":
            native_roots.append(root)
        return root
    # Preserve native telemetry after the actual owned cleanup succeeds and
    # before qwen4_session discards the private scratch. No guard replacement.
    def retain(unit, sampler, root, *, port=None):
        receipt = native_cleanup(unit, sampler, root, port=port)
        if port == 8001:
            for name in ("worker-private.log", "requests-private.jsonl"):
                src = root / name
                if src.is_file() and not src.is_symlink():
                    with src.open("rb") as source, (out / name).open("xb") as dest:
                        shutil.copyfileobj(source, dest)
        return receipt

    cases = frozen["cases"]
    results = {k: [] for k in CELLS}
    repeats = {}
    runtime = None
    try:
        with patch.object(specialist_runtime, "_cleanup", retain), patch.object(specialist_runtime, "scratch", observe_scratch):
            with managed_text_client(lifecycle, resource, timeout_s=600.,
                                     wire_protocol="ninfer_messages") as client:
                runtime = client.execution_receipt
                check(runtime is not None, "observed_rolling_identity")
                write(out / "runtime-identity.json", runtime)
                rng = random.Random(ORDER_SEED)
                order = list(cases)
                rng.shuffle(order)
                cells = list(CELLS)
                rng.shuffle(cells)
                # Latin rotation balances cell position over nine intact requests.
                schedule = [(c, cells[(i+j) % len(cells)]) for i,c in enumerate(order)
                            for j in range(len(cells))]
                write(out / "schedule.json", [{"request": c["id"], "cell": k} for c,k in schedule])
                for i, (case, cell) in enumerate(schedule):
                    results[cell].append(run_one(client, case, cell, out / f"first-{i:02d}",
                                                 v24, gl, args.context_limit, native_roots))
                scores = {k: score(v, results["K0"]) for k,v in results.items()}
                finalist = provisional_repeat_cell(scores)
                write(out / "first-scores.json", {"scores": scores, "repeat_finalist": finalist,
                      "not_bcal_selection": True})
                repeated = [c for c in cases if c["id"] in frozen["repeat_requests"]]
                rng.shuffle(repeated)
                for k in ["K0"] + ([finalist] if finalist else []):
                    repeats[k] = [run_one(client, c, k, out / f"repeat-{k}-{i}",
                                          v24, gl, args.context_limit, native_roots)
                                  for i,c in enumerate(repeated)]
                write(out / "repeat-scores.json", {k: repeat_comparison(results[k], v)
                      for k,v in repeats.items()})
    finally:
        write(out / "lifecycle.json", {"runtime": runtime, "selected_stages": lifecycle.selected_stages})
    authenticate_source(args.expected_head)
    # This exit denotes completed experimental accounting, never quality pass.
    print(json.dumps({"first_calls": sum(map(len, results.values())),
                      "repeat_calls": sum(map(len, repeats.values())),
                      "eligible_first_cells": [k for k,s in scores.items() if s["eligible"]],
                      "bcal_selected": False, "production_admission": False}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "run"))
    p.add_argument("--expected-head", required=True)
    p.add_argument("--labels", required=True, type=Path)
    p.add_argument("--ordinary-root", required=True, type=Path)
    p.add_argument("--glossary")
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--frozen", type=Path)
    p.add_argument("--freeze-sha256")
    p.add_argument("--resources", type=Path)
    p.add_argument("--lifecycle", type=Path)
    p.add_argument("--context-limit", type=int)
    args = p.parse_args()
    os.umask(0o077)
    authenticate_source(args.expected_head)
    v24 = load_v24()
    doc = freeze(args, v24)
    if args.mode == "freeze":
        args.output_dir.mkdir(mode=0o700, exist_ok=False)
        path = args.output_dir / "frozen-private.json"
        write(path, doc)
        print(json.dumps({"freeze": str(path), "sha256": sha_file(path),
                          "requests": len(doc["cases"]), "decisions": 47, "primary_roster": 15}))
        return
    check(all((args.frozen, args.freeze_sha256, args.resources, args.lifecycle, args.context_limit)),
          "required_run_inputs")
    check(sha_file(args.frozen) == args.freeze_sha256 and
          read(args.frozen) == json.loads(json.dumps(doc, ensure_ascii=False)), "exact_frozen_admission")
    run(args, doc, v24)


if __name__ == "__main__":
    main()

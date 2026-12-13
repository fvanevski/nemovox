"""Issue #86 P1: bounded retained-batch context enrichment qualification.

No new proposal/source/MT/acquisition, no production admission switch. CPU
preflight authenticates and exactly reconstructs an existing ordinary batch.
Only one comparison per arm may dispatch. All other responses are retained
fixture replay, not newly executed inference.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

from nvidia_transcribe import connected_units, translation_review as tr
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.ninfer_native_contract import NInferAttemptJournal
from nvidia_transcribe.ninfer_messages_client import wire_bytes
from nvidia_transcribe.recording_context import RecordingContext, digest, relevant_terms, supported_terms, term_applies
from nvidia_transcribe.review_execution import comparison_ownership, preferred_schema, SCHEMA as REVIEW_SCHEMA
from nvidia_transcribe.review_projection import replay_comparisons
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig
from nvidia_transcribe.selected_models import QWEN4_ENDPOINT
from nvidia_transcribe.subtitles import SubtitleConfig, render_subtitles
from nvidia_transcribe.delivery_validation import render_inventory
from scripts.context_enrichment_admission import enrich, body_for, fits_wire, POLICY
from scripts.native_cost_receipt import cost_receipt
from scripts.qualify_practical_review import (admitted, primary_rows, immutable, private_dir,
    stable_read, observe_runtime, require_campaign_runtime, lifecycle_projection)
from scripts.reference_qc import read, require, sha_file, write_new, is_sha
from scripts.semantic_evidence import admit_source

SCHEMA = "nemovox-issue86-context-enrichment/v1"
LIMITS = {"dispatches": 6, "reserved": 18, "native_wall_s": 240,
          "work_tokens": 120000, "wall_s": 900}
MAX_JOBS = 8
MAX_BATCHES = 64
MAX_BATCHES_PER_JOB = 8
MAX_ROWS = 2000
MAX_JSON = 64 * 1024 * 1024
RENDER = SubtitleConfig(ass_layout="standard")
RENDER_DOCUMENT = json.loads(json.dumps(asdict(RENDER)))
ORDER = [["ordinary", "enriched"], ["enriched", "ordinary"], ["ordinary", "enriched"]]
AUTH = {"health": 200, "models_authenticated": 200,
        **{k: {p: 401 for p in ("/v1/models", "/v1/messages", "/v1/chat/completions")}
           for k in ("missing_credentials", "wrong_credentials")}}


def visible(reply):
    # Do not treat hidden thought as part of the frozen visible proposal.
    return {"choices": [{"finish_reason": c["finish_reason"],
                         "message": {"role": "assistant", "content": c["message"]["content"]}}
                        for c in reply["choices"]]}


def config_for(report, item):
    p = report["review_policy"]
    semantic = SemanticProcessingConfig.from_mapping(report["semantic_processing"])
    default = SemanticProcessingConfig()
    require(replace(semantic, context_mode=None, context_max_bytes=None, context_before=None,
                    context_after=None, batch_size=None, advisory_gap_nomination=None) == default,
            "incompatible_explicit_semantic_policy")
    require(report["status"] == "completed" and not report["errors"]
            and report["profile"] != "off" and p["wire_protocol"] == "ninfer_messages"
            and p["target_language"] == "en" and not report.get("supplementary_evidence")
            and not report.get("deferred_comparison_ids") and not report.get("supplementary_proposal_errors")
            and item["language"] in ("fr", "ja", "zh"), "incomplete_or_nonordinary_review")
    cfg = tr.TranslationReviewConfig(profile=report["profile"], style=report["style"],
        target_language="en", context_mode="bilingual", context_max_bytes=item["context_max_bytes"],
        context_utterances_before=p["context_before"], context_utterances_after=p["context_after"],
        batch_size=report["batch_size"], max_tokens=p["max_tokens"],
        temperature=p["temperature"], thinking_budget=p["thinking_budget"],
        reasoning_effort=p["reasoning_effort"], max_evidence_requests_per_batch=item.get("evidence_budget", 0),
        semantic_processing=semantic)
    cfg = replace(cfg, **{k: v for k, v in {
        "context_mode": semantic.context_mode, "context_max_bytes": semantic.context_max_bytes,
        "context_utterances_before": semantic.context_before, "context_utterances_after": semantic.context_after,
        "batch_size": semantic.batch_size}.items() if v is not None})
    require(cfg.context_mode == "bilingual" and report["glossary_digest"] == tr.GlossaryConfig().digest()
            and report["effective_proposal"] == tr._proposal_controls(cfg).wire() | {
                "max_tokens": tr._proposal_controls(cfg).max_tokens}
            and report["effective_comparison"] == tr._effective_comparison(cfg),
            "retained_effective_controls_mismatch")
    return cfg


def read_inventory(path, sha):
    doc = stable_read(path, sha)
    require(doc.get("schema") == SCHEMA and isinstance(doc.get("scope"), str) and doc["scope"].strip()
            and isinstance(doc.get("inputs"), list) and len(doc["inputs"]) <= MAX_JOBS,
            "invalid_bounded_inventory")
    seen = set()
    for item in doc["inputs"]:
        require(all(is_sha(item.get(k)) for k in ("media_sha256", "parent_media_sha256",
            "contract_sha256", "checkpoint_sha256", "review_sha256", "lineage_evidence_sha256",
            "exposure_evidence_sha256")) and item["contract_sha256"] not in seen,
            "invalid_or_duplicate_inventory_identity")
        seen.add(item["contract_sha256"])
        require(item.get("lineage") == "original_recording"
                and item["parent_media_sha256"] == item["media_sha256"]
                and item.get("exposure") in ("development_only", "independent")
                and isinstance(item.get("known_scored_ids"), list)
                and all(isinstance(x, str) for x in item["known_scored_ids"])
                and type(item.get("context_max_bytes")) is int
                and 1024 <= item["context_max_bytes"] <= 180000,
                "invalid_lineage_or_exposure_claim")
        for name in ("contract", "checkpoint", "review", "lineage_evidence", "exposure_evidence"):
            p = Path(item[name])
            require(p.is_file() and not p.is_symlink() and p.stat().st_size <= MAX_JSON,
                    "missing_or_oversize_retained_input")
        for name in ("lineage_evidence", "exposure_evidence", "job_record"):
            if name in item:
                require(sha_file(item[name]) == item[name+"_sha256"], "inventory_provenance_drift")
    return doc


def load_item(item):
    contract, mt = admitted(item)
    require(len(contract["utterances"]) <= MAX_ROWS, "retained_recording_too_large")
    checkpoint = stable_read(item["review"], item["review_sha256"])
    NInferAttemptJournal(Path(item["review"])).check_clear()
    require(checkpoint.get("schema") == REVIEW_SCHEMA, "incompatible_review_checkpoint")
    connected_units.validate_selected_units(contract["utterances"], require_complete=True)
    replay = replay_comparisons(contract, checkpoint)
    cfg = config_for(contract["translation_review"], item)
    return contract, checkpoint, replay, cfg, digest(mt)


def original_request(record, ref):
    r = record["requests"][ref]
    require(digest(r) == ref and not r.get("transport_error")
            and len(r["response"]) == 1 and r["response"][0]["finish_reason"] == "stop",
            "unsettled_or_corrupt_original_request")
    return r


def comparison_kwargs(request, cfg):
    controls = tr._comparison_controls(cfg)
    return {"messages": deepcopy(request["messages"]), "max_tokens": controls.max_tokens,
            "temperature": 0., "response_format": {"type": "json_schema", "schema": deepcopy(request["schema"])},
            **controls.wire(), "stop_on_whitespace_loop": True}


def verified_ledger(contract, checkpoint, targets, snapshot):
    """Reconstruct the preceding admitted source-cited terms, not guessed links."""
    rows = contract["utterances"]
    entries = {connected_units.uid(r): tr._entry(r, i) for i, r in enumerate(rows)}
    first = next(i for i, r in enumerate(rows) if connected_units.uid(r) == targets[0])
    ledger = []
    for row in rows[:first]:
        uid = connected_units.uid(row)
        terms = row.get("translation_review_discourse_terms", [])
        if not terms:
            continue
        require(row.get("translation_review_status") in ("corrected", "unchanged"),
                "unadmitted_prior_term")
        ref = row.get("translation_review_proposal_request_sha256")
        matches = [v["record"]["entries"][uid] for v in checkpoint["records"].values()
                   if v["record"].get("proposal_request_sha256") == ref
                   and uid in (v["record"].get("entries") or {})]
        require(len(matches) == 1 and not matches[0].get("budget_limited_review")
                and not matches[0].get("supplement_error")
                and supported_terms(matches[0], entries[uid], entries) == terms,
                "prior_term_binding")
        for term in terms:
            if term not in ledger:
                ledger.append(term)
    require(relevant_terms(ledger, [entries[uid] for uid in targets]) == snapshot["discourse_terms"],
            "prior_snapshot_not_reconstructed")
    require(not snapshot["scene_observations"], "provider_observations_not_reconstructed")
    return ledger, entries


def inspect_batch(contract, checkpoint, replay, cfg, item, batch_key, *, context_limit):
    record = checkpoint["records"][batch_key]["record"]
    require(not record["split"] and record.get("entries") and not record.get("practical_escalation"),
            "incomplete_or_incompatible_batch")
    proposal_ref = record["proposal_request_sha256"]
    proposal = original_request(record, proposal_ref)
    comparisons = [ref for ref, req in record["requests"].items() if req["stage"] == "comparison"]
    require(proposal["stage"] == "proposal" and len(comparisons) == 1
            and len(record["requests"]) == 2, "requires_one_complete_initial_comparison")
    ref = comparisons[0]
    comparison = original_request(record, ref)
    require(not preferred_schema(comparison["schema"]), "incompatible_selector")
    p = json.loads(proposal["messages"][-1]["content"])
    targets = [r["utterance_id"] for r in p["target_utterances"]]
    require(set(targets) == set(record["entries"]) and len(targets) == len(set(targets))
            and not set(targets).intersection(item["known_scored_ids"]), "exposed_or_incomplete_batch")
    require(all(entry["evidence_request"]["kind"] == "none" and entry.get("supplement_done")
                and not any(entry.get(k) for k in ("supplement_request_sha256", "supplementary_observation",
                                                 "supplement_error", "budget_limited_review"))
                for entry in record["entries"].values()), "requires_no_selected_batch_acquisition")
    cp = json.loads(comparison["messages"][-1]["content"])
    _, passage, owners = comparison_ownership(cp, comparison["schema"])
    require([r["utterance_id"] for r in passage] == targets, "batch_order")
    final = [d for d in replay["decisions"] if d["batch_key"] == batch_key
             and d["request_sha256"] == ref]
    require({d["owner"] for d in final} == set(owners), "not_final_bound_comparison")
    require(all(a["selection_status"] in ("corrected", "unchanged",
        "review_rejected_comparative_preserved_machine_translation")
        for d in final for a in d["allocation"]), "existing_post_guard_or_unresolved")
    ledger, entries = verified_ledger(contract, checkpoint, targets, record["snapshot"])
    nominations = {}
    for owner, members in owners.items():
        refs = set()
        for uid in members:
            entry = record["entries"][uid]
            require(entry["evidence_request"]["kind"] == "none" and entry.get("supplement_done")
                    and not any(entry.get(k) for k in ("supplement_request_sha256", "supplementary_observation",
                                                     "supplement_error", "budget_limited_review")),
                    "incomplete_or_provider_dependent_evidence")
            for term in supported_terms(entry, entries[uid], entries):
                refs.update(term["reference_ids"])
            for term in ledger:
                if term_applies(term, entries[uid]):
                    refs.update(term["reference_ids"])
                    refs.add(term["accepted_target_id"])
        if refs:
            nominations[owner] = sorted(refs)
    control = comparison_kwargs(comparison, cfg)
    treatment, receipt = enrich(control, contract["utterances"], nominations,
        max_bytes=cfg.context_max_bytes, context_limit=context_limit)
    case = {"batch_key": batch_key, "comparison_ref": ref, "proposal_ref": proposal_ref,
        "targets": targets, "owners": owners, "nominations": nominations,
        "control_sha256": digest(control), "treatment_sha256": digest(treatment),
        "admission": receipt, "family": item["parent_media_sha256"],
        "contract_sha256": item["contract_sha256"], "exposure": item["exposure"]}
    return case, proposal, comparison, record["snapshot"], control, treatment


class FrozenBatchClient:
    """Exactly one visible retained proposal and one exact comparator.

    The isolated qualification caller, never production, supplies the live
    comparator. Unexpected/recovery calls are denied, not sent or replayed.
    """
    def __init__(self, proposal, expected, comparison_response, live=None, runtime=None):
        self.proposal = proposal
        self.expected = expected
        self.comparison_response = comparison_response
        self.live = live
        self.execution_receipt = runtime
        self.execution_fingerprint = runtime["identity"] if runtime else ""
        self.proposals = self.comparisons = 0
        self.violated = False

    def bind_native_attempt_journal(self, path):
        if self.live is not None:
            self.live.native.bind_native_attempt_journal(path)

    def mark_review_failed(self):
        if self.live is not None:
            self.live.native.mark_review_failed()

    def complete(self, **kwargs):
        require(not self.violated, "qualification_client_poisoned")
        if self.proposals == 0 and self.comparisons == 0:
            if (kwargs["messages"] == self.proposal["messages"]
                    and kwargs["response_format"]["schema"] == self.proposal["schema"]):
                self.proposals += 1
                return visible({"choices": self.proposal["response"]})
        elif self.proposals == 1 and self.comparisons == 0 and kwargs == self.expected:
            self.comparisons += 1
            if self.live is not None:
                return self.live.complete(**kwargs)
            return visible({"choices": self.comparison_response})
        self.violated = True
        raise ValueError("unexpected_or_repeated_qualification_request")


def execute_batch(rows, cfg, language, case, proposal, comparison, snapshot,
                  control, treatment, path, *, arm, live=None, runtime=None):
    """Use current canonical proposal/selection/receipt code in an isolated batch.

    Two narrowly scoped qualification hooks restore the exact retained advisory
    snapshot and substitute only the precomputed comparison table BEFORE the
    canonical request is recorded. No guard, selection, decoder, checkpoint
    validator or rendering behavior is replaced. No production module imports
    this script. Single-threaded disposable process only.
    """
    expected = treatment if arm == "enriched" else control
    client = FrozenBatchClient(proposal, expected, comparison["response"], live, runtime)
    evidence_schema = proposal["schema"]["properties"]["reviews"]["items"]["properties"]["evidence_request"]
    provider = None
    if "anyOf" in evidence_schema:
        require(cfg.max_evidence_requests_per_batch > 0, "provider_configuration_not_bound")
        class NoAcquisitionProvider:
            # Snapshot-only qualification identity; not a live provider receipt.
            identity = {"qualification_snapshot_sha256": digest(snapshot)}
            telemetry = {}
            def caption_context(self, *args):
                return deepcopy(snapshot["caption_context"])
            def collect(self, *args):
                raise AssertionError("no_supplementary_acquisition_permitted")
        provider = NoAcquisitionProvider()
    else:
        require(snapshot["caption_context"] is None, "unexpected_disabled_provider_context")
    original_admit = tr.ReviewProgress.admit
    original_keyed = tr.keyed_messages
    snapshot_count = comparison_count = 0

    def restore_snapshot(progress, base, terms, scenes, caption_context=None):
        nonlocal snapshot_count
        require(snapshot_count == 0 and [r["utterance_id"] for r in base["targets"]] == case["targets"],
                "unexpected_batch_or_snapshot")
        snapshot_count += 1
        return original_admit(progress, base, deepcopy(snapshot["discourse_terms"]),
            deepcopy(snapshot["scene_observations"]), deepcopy(snapshot["caption_context"]))

    def keyed(messages, ids, **kwargs):
        nonlocal comparison_count
        actual, aliases, schema = original_keyed(messages, ids, **kwargs)
        require(comparison_count == 0 and not kwargs.get("recovery")
                and actual == control["messages"] and schema == control["response_format"]["schema"],
                "ordinary_comparison_reconstruction_mismatch")
        comparison_count += 1
        return deepcopy(expected["messages"]), aliases, schema

    with patch.object(tr.ReviewProgress, "admit", restore_snapshot), patch.object(tr, "keyed_messages", keyed):
        out, report = tr.review_translated_utterances(deepcopy(rows), source_language=language,
            config=cfg, text_client=client, checkpoint_path=path, resume=False,
            target_utterance_ids=set(case["targets"]), evidence_provider=provider)
    require(not client.violated and client.proposals == client.comparisons == snapshot_count == comparison_count == 1
            and report["status"] == "completed" and not report["errors"]
            and not report["comparison_recoveries"] and not report["proposal_recoveries"],
            "canonical_batch_reconstruction_or_execution_failed")
    require(len(out) == len(rows) and all(immutable(a) == immutable(b) for a, b in zip(rows, out))
            and all(a == b for a, b in zip(rows, out) if connected_units.uid(a) not in case["targets"]),
            "source_primary_or_unowned_mutation")
    connected_units.validate_selected_units(out, require_complete=True)
    result = {"utterances": out, "translation_review": report}
    replay = replay_comparisons(result, read(path))
    require({d["owner"] for d in replay["decisions"]} == set(case["owners"]),
            "canonical_replay_owner_mismatch")
    requests = [req for wrapped in read(path)["records"].values()
                for req in wrapped["record"]["requests"].values() if req["stage"] == "comparison"]
    require(len(requests) == 1 and requests[0]["messages"] == expected["messages"]
            and requests[0]["schema"] == expected["response_format"]["schema"],
            "actual_checkpoint_context_mismatch")
    before = sha_file(path)

    class NoInference:
        execution_receipt = runtime
        execution_fingerprint = runtime["identity"] if runtime else ""
        def complete(self, **kwargs):
            raise AssertionError("unexpected_continuation_dispatch")

    again, again_report = tr.review_translated_utterances(deepcopy(rows), source_language=language,
        config=cfg, text_client=NoInference(), checkpoint_path=path, resume=True,
        target_utterance_ids=set(case["targets"]), evidence_provider=provider)
    require(again == out and again_report["api_calls"] == 0 and sha_file(path) == before,
            "zero_call_continuation_mismatch")
    return out, report, replay


def preflight_case(contract, cfg, item, bundle, directory):
    case, proposal, comparison, snapshot, control, treatment = bundle
    rows = primary_rows(contract)
    out, _, _ = execute_batch(rows, cfg, item["language"], case, proposal, comparison,
        snapshot, control, treatment, directory/"ordinary.json", arm="ordinary")
    by_id = {connected_units.uid(r): r for r in contract["utterances"]}
    fields = ("translated_text", "translation_review_status", "translation_reviewed_text")
    require(all(all(r.get(k) == by_id[connected_units.uid(r)].get(k) for k in fields)
                for r in out if connected_units.uid(r) in case["targets"]),
            "retained_selected_allocation_not_reconstructed")
    # Counterfactual same-response replay isolates wiring; not a quality result.
    again, _, _ = execute_batch(rows, cfg, item["language"], case, proposal, comparison,
        snapshot, control, treatment, directory/"enriched.json", arm="enriched")
    require(all(a["translated_text"] == b["translated_text"] for a, b in zip(out, again)),
            "same_response_selection_changed")


def select_cases(cases):
    """Pre-outcome deterministic selection; all affected owners assessed."""
    ordered = sorted(cases, key=lambda c: (c["family"], c["contract_sha256"], c["batch_key"]))
    for triple in combinations(ordered, 3):
        if len({x["family"] for x in triple}) < 2:
            continue
        if not any(x["admission"]["protected_owners"] for x in triple):
            continue
        pairs = [(x["family"], uid) for x in triple for uid in x["targets"]]
        if len(pairs) != len(set(pairs)):
            continue
        return list(triple)
    return []


def prepare(args):
    source = admit_source(args.root, args.commit)
    inventory = read_inventory(args.inventory, args.inventory_sha256)
    root = private_dir(args.output)
    cases, rejected = [], []
    loaded = {}
    scanned = 0
    for item in sorted(inventory["inputs"], key=lambda x: (x["parent_media_sha256"], x["contract_sha256"])):
        try:
            contract, checkpoint, replay, cfg, mt = load_item(item)
            loaded[item["contract_sha256"]] = (contract, checkpoint, replay, cfg, mt)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            rejected.append({"contract_sha256": item["contract_sha256"], "reason": type(exc).__name__,
                             "detail": str(exc)[:160]})
            continue
        for batch in sorted(checkpoint["records"])[:MAX_BATCHES_PER_JOB]:
            if scanned >= MAX_BATCHES:
                break
            scanned += 1
            try:
                bundle = inspect_batch(contract, checkpoint, replay, cfg, item, batch, context_limit=262144)
                case = bundle[0]
                if case["admission"]["status"] != "admitted":
                    rejected.append({"batch_key": batch, "contract_sha256": item["contract_sha256"],
                                     "reason": case["admission"]["status"], "admission": case["admission"]})
                    continue
                directory = private_dir(root/("batch-%03d" % scanned))
                preflight_case(contract, cfg, item, bundle, directory)
                cases.append({**case, "mt_sha256": mt, "config": asdict(cfg),
                              "preflight": "canonical_same_response_and_zero_call_pass",
                              "preflight_directory": directory.name,
                              "preflight_checkpoint_sha256": {arm: sha_file(directory/(arm+".json"))
                                  for arm in ("ordinary", "enriched")}})
            except (ValueError, KeyError, TypeError, OSError) as exc:
                rejected.append({"batch_key": batch, "contract_sha256": item["contract_sha256"],
                                 "reason": type(exc).__name__, "detail": str(exc)[:160]})
    chosen = select_cases(cases)
    plan = {"schema": SCHEMA, "source": source, "inventory_sha256": args.inventory_sha256,
            "policy": POLICY, "limits": LIMITS, "render": RENDER_DOCUMENT, "scanned_batches": scanned,
            "eligible": cases, "rejections": rejected, "selected": chosen,
            "scope": "isolated_retained_batch_not_full_recording_integrated_quality",
            "assessment": "all affected owners blind Central source-relative assessment; protected owners are structural nonnominations, not certified adequate",
            "order": ORDER}
    if not chosen:
        plan["status"] = "DEFER_NO_DISCRIMINATING_INPUT"
    else:
        plan["status"] = "PREFLIGHT_QUALIFIED"
        plan["promotion_eligible"] = False
        plan["independent_inventory_attested"] = all(x["exposure"] == "independent" for x in chosen)
        plan["registry_sha256"] = sha_file(args.registry)
        resource = load_model_resources(args.registry).resolve("translation_review", require_local_paths=True)
        plan["runtime"] = observe_runtime(resource, root/"runtime-observation.json")
        require(sha_file(args.registry) == plan["registry_sha256"], "registry_drift")
        # Do not substitute cases after observing actual runtime capacity.
        for case in chosen:
            item = next(x for x in inventory["inputs"] if x["contract_sha256"] == case["contract_sha256"])
            contract, checkpoint, replay, cfg, mt = loaded[item["contract_sha256"]]
            actual = inspect_batch(contract, checkpoint, replay, cfg, item, case["batch_key"],
                                  context_limit=plan["runtime"]["declared_context_limit"])[0]
            if actual["treatment_sha256"] != case["treatment_sha256"] or actual["admission"]["status"] != "admitted":
                plan["status"] = "DEFER_NO_DISCRIMINATING_INPUT"
                plan["capacity_denied"] = True
                break
    write_new(root/"plan.json", plan)
    print(plan["status"], "eligible=", len(cases), "scanned=", scanned)


class LiveComparison:
    def __init__(self, native, directory, totals, started, context_limit):
        self.native, self.directory, self.totals, self.started = native, directory, totals, started
        self.context_limit = context_limit
        self.receipts = []
        self.cost = {"dispatches": 0, "reserved": 0, "native_wall_s": 0., "work_tokens": 0}

    def complete(self, **kwargs):
        reserve = 1 + int(kwargs.get("retry_max_tokens") is not None)
        require(not self.cost["dispatches"] and self.totals["dispatches"] < LIMITS["dispatches"]
                and self.totals["reserved"] + reserve <= LIMITS["reserved"]
                and time.monotonic() - self.started < LIMITS["wall_s"]
                and all(self.totals[k] < LIMITS[k] for k in ("native_wall_s", "work_tokens"))
                and fits_wire(kwargs, self.context_limit), "native_admission_denied")
        self.cost["dispatches"] = 1
        self.cost["reserved"] = reserve
        self.totals["dispatches"] += 1
        self.totals["reserved"] += reserve
        write_new(self.directory/"request.json", kwargs)
        wire = hashlib.sha256(wire_bytes(body_for(kwargs))).hexdigest()
        write_new(self.directory/"intent.json", {"application_sha256": digest(kwargs),
                   "native_wire_sha256": wire, "reservation": reserve})
        try:
            reply = self.native.complete(**kwargs)
            write_new(self.directory/"response-visible.json", visible(reply))
            attempts = [cost_receipt(a) for a in reply["_client_request_diagnostics"]["completion_attempts"]]
            require(0 < len(attempts) <= reserve and attempts[0]["request_sha256"] == wire,
                    "native_attempt_binding")
            guard = self.native._guard
            guard()
            log = Path(guard.root)/"requests-private.jsonl"
            require(log.is_file() and not log.is_symlink() and log.stat().st_size <= MAX_JSON, "native_log_unavailable")
            lines = {hashlib.sha256(line).hexdigest(): line for line in log.read_bytes().splitlines(keepends=True)}
            for i, a in enumerate(attempts):
                require(all(type(a[k]) in (int, float) and math.isfinite(a[k]) and a[k] >= 0
                            for k in ("uncached_prompt_tokens", "output_tokens", "wall_s")), "invalid_cost")
                for suffix, key in (("start", "native_start_sha256"), ("done", "native_log_sha256")):
                    require(a[key] in lines, "native_log_join")
                    with (self.directory/("%02d-%s.jsonl" % (i, suffix))).open("xb") as fp:
                        fp.write(lines[a[key]])
                self.receipts.append(a)
                self.cost["native_wall_s"] += a["wall_s"]
                self.cost["work_tokens"] += a["uncached_prompt_tokens"] + a["output_tokens"]
            for k in ("native_wall_s", "work_tokens"):
                self.totals[k] += self.cost[k]
            write_new(self.directory/"terminal.json", {"attempts": attempts})
            return reply
        except BaseException as exc:
            write_new(self.directory/"failure.json", {"type": type(exc).__name__,
                      "disposition": "STOP_NO_REPLAY"})
            raise


def run_arm(directory, item, bundle, contract, cfg, arm, resource, runtime, totals, started):
    case, proposal, comparison, snapshot, control, treatment = bundle
    lifecycle = ModelLifecycle()
    live = None
    rows = primary_rows(contract)
    checkpoint = directory/"checkpoint.json"
    try:
        with managed_text_client(lifecycle, resource, timeout_s=180,
                                 reasoning_effort=cfg.reasoning_effort) as native:
            require_campaign_runtime(native, runtime)
            live = LiveComparison(native, directory, totals, started, runtime["declared_context_limit"])
            out, report, replay = execute_batch(rows, cfg, item["language"], case, proposal, comparison,
                snapshot, control, treatment, checkpoint, arm=arm, live=live, runtime=native.execution_receipt)
            write_new(directory/"report.json", report)
    finally:
        write_new(directory/"lifecycle.json", lifecycle_projection(lifecycle.selected_stages))
        if live is not None:
            write_new(directory/"cost.json", {"cost": live.cost, "attempts": live.receipts})
    require(live is not None and live.cost["dispatches"] == 1
            and [cost_receipt(x) for x in report["native_attempts"]] == live.receipts
            and len(lifecycle.selected_stages) == 1, "native_execution_not_settled")
    stage = lifecycle.selected_stages[0]
    require(stage.get("stage_completed") is True and stage.get("gpu_restored") is True
            and stage.get("endpoint") == QWEN4_ENDPOINT and stage.get("authentication") == "session_bearer"
            and stage.get("authentication_checks") == AUTH, "authentication_or_release_unverified")
    NInferAttemptJournal(checkpoint).check_clear()
    require(all(totals[k] <= LIMITS[k] for k in totals)
            and time.monotonic()-started <= LIMITS["wall_s"], "measured_campaign_ceiling")
    result = {**contract, "utterances": out, "translation_review": report}
    write_new(directory/"selected.json", result)
    write_new(directory/"replay.json", replay)
    render = render_subtitles(result, output_dir=directory, episode_stem="qualification", config=RENDER)
    require(not render["no_renderable_dialogue"], "missing_physical_delivery")
    files = {k: Path(v).read_bytes() for k, v in render["outputs"].items()}
    require(set(files) == {"srt", "ass"}, "missing_dual_format")
    physical = render_inventory(result, {**render, "files": render["outputs"], "subtitles": render["stats"]}, files)
    write_new(directory/"delivery.json", {"inventory": physical, "render": render})
    return {"cost": live.cost, "attempts": live.receipts, "zero_call_continuation": True,
            "checkpoint_sha256": sha_file(checkpoint), "selected_sha256": sha_file(directory/"selected.json"),
            "physical_sha256": digest(physical), "files": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
            "allocations": [{"owner": d["owner"], "allocation": d["allocation"]} for d in replay["decisions"]]}


def run(args):
    require(args.confirm_live, "explicit_live_confirmation_required")
    admit_source(args.root, args.commit)
    plan = stable_read(args.plan, args.plan_sha256)
    require(plan["schema"] == SCHEMA and plan["source"]["commit"] == args.commit
            and plan["status"] == "PREFLIGHT_QUALIFIED" and plan["limits"] == LIMITS
            and plan["policy"] == POLICY and plan["render"] == RENDER_DOCUMENT and plan["order"] == ORDER
            and plan["selected"] == select_cases(plan["eligible"])
            and len(plan["selected"]) == 3, "frozen_preflight_not_admitted")
    inventory = read_inventory(args.inventory, plan["inventory_sha256"])
    require(sha_file(args.registry) == plan["registry_sha256"], "registry_drift")
    root = private_dir(args.output)
    runtime = plan["runtime"]
    resource = load_model_resources(args.registry).resolve("translation_review", require_local_paths=True)
    current = observe_runtime(resource, root/"runtime-observation.json")
    require(current == runtime, "frozen_runtime_drift")
    totals = {"dispatches": 0, "reserved": 0, "native_wall_s": 0., "work_tokens": 0}
    results, blind, unblind = [], {}, {}
    loaded = {}
    started = time.monotonic()
    work = []
    try:
        for case in plan["selected"]:
            item = next(x for x in inventory["inputs"] if x["contract_sha256"] == case["contract_sha256"])
            if item["contract_sha256"] not in loaded:
                loaded[item["contract_sha256"]] = load_item(item)
            contract, checkpoint, replay, cfg, mt = loaded[item["contract_sha256"]]
            bundle = inspect_batch(contract, checkpoint, replay, cfg, item, case["batch_key"],
                                   context_limit=runtime["declared_context_limit"])
            require(mt == case["mt_sha256"] and asdict(cfg) == case["config"]
                    and all(bundle[0][k] == case[k] for k in bundle[0] if k != "admission")
                    and bundle[0]["admission"]["status"] == "admitted"
                    and all(bundle[0]["admission"][k] == v for k, v in case["admission"].items()
                            if k != "context_limit"), "frozen_case_drift")
            work.append((item, contract, cfg, bundle))
        require(len(work) == 3 and time.monotonic()-started < LIMITS["wall_s"], "all_cases_not_admitted")
        write_new(root/"all-inputs-admitted.json", {"cases": [b[0] for _, _, _, b in work],
                   "plan_sha256": args.plan_sha256})
        for i, (item, contract, cfg, bundle) in enumerate(work):
            case = plan["selected"][i]
            directory = private_dir(root/("pair-%02d" % (i+1)))
            write_new(directory/"admission.json", bundle[0])
            write_new(directory/"proposal-visible.json", {"messages": bundle[1]["messages"],
                      "schema": bundle[1]["schema"], "response": visible({"choices": bundle[1]["response"]})})
            arms = {}
            for arm in plan["order"][i]:
                require(sha_file(args.registry) == plan["registry_sha256"]
                        and time.monotonic()-started < LIMITS["wall_s"], "campaign_admission_drift")
                arms[arm] = run_arm(private_dir(directory/arm), item, bundle, contract, cfg,
                                   arm, resource, runtime, totals, started)
                require(sha_file(args.registry) == plan["registry_sha256"], "registry_drift")
            # Commit actual selected outputs before separate blind mapping.
            write_new(directory/"pair.json", arms)
            key = directory.name
            order = sorted(arms, key=lambda a: digest([case["comparison_ref"], a]))
            unblind[key] = dict(zip(("A", "B"), order))
            exposed = set(bundle[0]["admission"]["effective_exposed_ids"])
            blind[key] = {"language": item["language"], "source": [
                {k: r[k] for k in ("id", "speaker", "interval", "source")}
                for r in RecordingContext(contract["utterances"], "bilingual", cfg.context_max_bytes).rows
                if r["id"] in exposed],
                "common_source_observations": [{k: tr._entry(r, j)[k] for k in ("utterance_id",
                    "source_quality_status", "source_caption_evidence", "source_semantic_resolution",
                    "accepted_source_context", "unresolved_source_evidence")}
                    for j, r in enumerate(contract["utterances"]) if connected_units.uid(r) in exposed],
                "allocations": {label: [{"owner": d["owner"], "allocation": [
                    {k: a[k] for k in ("id", "source_text", "speaker_id", "source_start", "source_end",
                                       "primary", "proposal", "selected")} for a in d["allocation"]]}
                    for d in arms[arm]["allocations"]] for label, arm in unblind[key].items()}}
            results.append({"pair": key, "costs": {a: v["cost"] for a, v in arms.items()}})
        ordinary = {k: sum(r["costs"]["ordinary"][k] for r in results) for k in ("work_tokens", "native_wall_s")}
        enriched = {k: sum(r["costs"]["enriched"][k] for r in results) for k in ordinary}
        require(all(v > 0 for v in ordinary.values()), "invalid_cost_denominator")
        require(time.monotonic()-started <= LIMITS["wall_s"], "measured_campaign_ceiling")
        ratios = {k: enriched[k]/ordinary[k] for k in ordinary}
        write_new(root/"result.json", {"status": "COMPLETE_FOR_CENTRAL_REVIEW", "pairs": results,
            "cost_ratios": ratios, "cost_screen": ratios["work_tokens"] <= 1.30 and ratios["native_wall_s"] <= 1.50,
            "semantic_assessment": "pending_central", "promotion_eligible": False})
    finally:
        write_new(root/"blind.json", blind)
        write_new(root/"unblind.json", unblind)
        write_new(root/"stop.json", {"completed_pairs": len(results), "totals": totals,
                  "elapsed_s": time.monotonic()-started, "plan_sha256": args.plan_sha256})


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "run"):
        p = sub.add_parser(name)
        for k in ("root", "commit", "inventory", "registry", "output"):
            p.add_argument("--"+k, required=True)
        if name == "prepare":
            p.add_argument("--inventory-sha256", required=True)
        else:
            p.add_argument("--plan", required=True)
            p.add_argument("--plan-sha256", required=True)
            p.add_argument("--confirm-live", action="store_true")
    args = parser.parse_args()
    (prepare if args.command == "prepare" else run)(args)


if __name__ == "__main__":
    main()

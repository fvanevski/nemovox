"""Execute or replay issue-82 slice-3 controlled evidence diagnostics."""
from __future__ import annotations

import argparse
import hashlib
import math
import os
from pathlib import Path
import subprocess
import time

from nvidia_transcribe import grounded_realization, realization_investigation as trial, controlled_realization as controlled
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.qwen4_runtime import Qwen4Snapshot
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.recording_context import digest
from scripts.native_cost_receipt import cost_receipt
from scripts.qualify_practical_review import runtime_projection, require_campaign_runtime, lifecycle_projection
from scripts.semantic_evidence import admit_source
from scripts.reference_qc import sha_file

PLAN_SHA256 = "77125e1a94fc96cc7495e67a8f53b4343af969a70568412bc4deb9771b0598ae"
RUBRIC_SHA256 = "7080c32c8c780d825033578d7109880e40218fad9e7612dfa7634eb7cc2027f8"
PRIOR_RUNTIME = "0c2e2a7914b1e45594362f0356e1cd7107857f5fb94896449876b79bf3c36598"
PLAN_BYTES = 27086


def load_plan(path):
    raw = Path(path).read_bytes()
    trial.require(len(raw) == PLAN_BYTES and hashlib.sha256(raw).hexdigest() == PLAN_SHA256,
                  "Central frozen private input identity mismatch")
    plan = trial.parse(raw)
    return plan, controlled.validate_plan(plan)


def source(args):
    result = admit_source(args.root, args.commit)
    root = Path(args.root).resolve(strict=True)
    for module in (grounded_realization, trial, controlled):
        trial.require(Path(module.__file__).resolve().is_relative_to(root / "src/nvidia_transcribe"),
                      "Wrong candidate mechanism import")
    trial.require(Path(__file__).resolve().is_relative_to(root / "scripts"),
                  "Wrong candidate qualification producer import")
    result["tree"] = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD^{tree}"],
                                              text=True).strip()
    return result


class LiveBudget:
    def __init__(self, client, registry, registry_sha, expected, started):
        self.client = client
        self.registry = registry
        self.registry_sha = registry_sha
        self.expected = expected
        self.started = started
        self.attempts = []
        self.reserved = 0
        self.work = 0
        self.wall = 0.0

    def check(self):
        trial.require(sha_file(self.registry) == self.registry_sha, "Registry changed")
        require_campaign_runtime(self.client, self.expected)
        self.client.check_execution_identity()

    def complete(self, **kwargs):
        limits = trial.LIMITS
        self.check()
        trial.require(self.reserved < limits["physical_attempts"]
                      and self.work < limits["uncached_work_tokens"]
                      and self.wall < limits["native_wall_s"]
                      and time.monotonic() - self.started < limits["elapsed_s"],
                      "Frozen campaign ceiling reached")
        trial.require(kwargs["max_tokens"] == limits["max_tokens"]
                      and kwargs.get("retry_max_tokens") is None, "Unbounded native attempt")
        self.reserved += 1
        return self.client.complete(**kwargs)

    def observe(self, result):
        receipts = result["_client_request_diagnostics"]["completion_attempts"]
        trial.require(len(receipts) == 1, "Native attempt ceiling exceeded")
        receipt = cost_receipt(receipts[0])
        key = (receipt["session_id"], receipt["native_request_id"])
        trial.require(all((a["session_id"], a["native_request_id"]) != key for a in self.attempts),
                      "Duplicate native request receipt")
        for field in ("uncached_prompt_tokens", "output_tokens", "wall_s"):
            v = receipt[field]
            trial.require(type(v) in (int, float) and math.isfinite(v) and v >= 0,
                          "Invalid measured native cost")
        self.attempts.append(receipt)
        self.work += receipt["uncached_prompt_tokens"] + receipt["output_tokens"]
        self.wall += receipt["wall_s"]
        self.check()

    def summary(self):
        elapsed = time.monotonic() - self.started
        l = trial.LIMITS
        return {"reserved": self.reserved, "physical_attempts": len(self.attempts),
                "uncached_work_tokens": self.work, "native_wall_s": self.wall,
                "elapsed_s": elapsed, "attempts": self.attempts,
                "within_ceiling": self.reserved <= l["physical_attempts"]
                and self.work <= l["uncached_work_tokens"] and self.wall <= l["native_wall_s"]
                and elapsed <= l["elapsed_s"]}


def execute(plan, store, result_dir=None, into=None):
    result = [] if into is None else into
    remaining = trial.LIMITS["repair_allocations"]
    for case in plan["cases"]:
        item = controlled.evaluate_case(case, store, remaining)
        remaining -= int(item["repair"]["attempted"])
        if result_dir is not None:
            trial.write_new(result_dir / (case["id"] + ".json"), item)
        result.append(item)
    return result


def run(args, plan, inventory, identity):
    trial.require(args.confirm_live and args.registry, "Explicit live authorization and registry required")
    started = time.monotonic()
    registry = Path(args.registry).resolve(strict=True)
    registry_sha = sha_file(registry)
    resource = load_model_resources(registry).resolve("translation_review", require_local_paths=True)
    snap = Qwen4Snapshot.observe(resource)
    snap.check(source=True)
    runtime = runtime_projection(snap)
    trial.require(runtime["identity"] == PRIOR_RUNTIME, "Prior admitted native runtime changed; no dispatch")
    trial.require(runtime["binding"] == resource.fingerprint() and sha_file(registry) == registry_sha,
                  "Runtime/registry admission mismatch")
    root = Path(args.output)
    root.mkdir(mode=0o700, exist_ok=False)
    receipts = root / "receipts"
    receipts.mkdir(mode=0o700)
    results = root / "results"
    results.mkdir(mode=0o700)
    trial.write_new(root / "admission.json", {"source": identity, "plan_sha256": PLAN_SHA256,
        "inventory": inventory, "rubric_sha256": RUBRIC_SHA256, "runtime": runtime, "registry_sha256": registry_sha,
        "limits": trial.LIMITS})
    manager = ModelLifecycle()
    budget = None
    state = "BLOCKED_OR_INTERRUPTED"
    data = []
    try:
        with managed_text_client(manager, resource, timeout_s=trial.LIMITS["timeout_s"],
                                 reasoning_effort=trial.LIMITS["reasoning_effort"]) as client:
            require_campaign_runtime(client, runtime)
            client.bind_native_attempt_journal(root / "native-campaign.json")
            budget = LiveBudget(client, registry, registry_sha, runtime, started)
            budget.check()
            store = trial.ReceiptStore(receipts, budget.complete, budget.observe)
            execute(plan, store, results, into=data)
            budget.check()
            trial.require(budget.summary()["within_ceiling"], "Measured campaign ceiling exceeded")
        trial.require(len(manager.selected_stages) == 1 and manager.selected_stages[0].get("gpu_restored") is True
                      and manager.selected_stages[0].get("stage_completed") is True,
                      "Owned resource release not established")
        trial.require(budget.summary()["within_ceiling"], "Campaign ceiling exceeded including release")
        state = "DIAGNOSTIC_COMPLETE"
    finally:
        costs = budget.summary() if budget is not None else None
        trial.write_new(root / "lifecycle.json", lifecycle_projection(manager.selected_stages))
        trial.write_new(root / "cost.json", costs)
        trial.write_new(root / "summary.json", {
            "status": state, "plan_sha256": PLAN_SHA256, "source": identity,
            "completed_case_files": len(list(results.glob("*.json"))),
            "natural_controls": 0, "production_admission": False,
            "assessment": "PENDING_INDEPENDENT_CENTRAL_SOURCE_RELATIVE_ASSESSMENT",
            "repair_eligible": sum(r["repair"]["eligible"] for r in data),
            "repair_attempted": sum(r["repair"]["attempted"] for r in data),
            "repair_diagnostic_admitted": {arm: sum(r["repair"]["arms"].get(arm, {}).get("status") == "diagnostic_admitted" for r in data) for arm in ("targeted", "fresh")}})
    return 0


def replay(args, plan, identity):
    """Never acquire resources or dispatch. Authenticate every complete receipt."""
    root = Path(args.output)
    admission = trial.parse((root / "admission.json").read_bytes())
    trial.require(admission["plan_sha256"] == PLAN_SHA256 and admission["rubric_sha256"] == RUBRIC_SHA256
                  and admission["runtime"]["identity"] == PRIOR_RUNTIME and admission["source"]["commit"] == identity["commit"]
                  and admission["source"]["tree"] == identity["tree"], "Replay source mismatch")
    summary = trial.parse((root / "summary.json").read_bytes())
    trial.require(summary["status"] == "DIAGNOSTIC_COMPLETE", "Incomplete campaign: preserve partial receipts; do not replay")
    store = trial.ReceiptStore(root / "receipts")
    data = execute(plan, store)
    trial.require({p.name for p in (root / "results").iterdir()} ==
                  {x["case"] + ".json" for x in data}, "Missing or unexpected result files")
    for item in data:
        actual = trial.parse((root / "results" / (item["case"] + ".json")).read_bytes())
        trial.require(actual == item, "Stored result/replay mismatch")
    expected = {label + suffix for label in store.used for suffix in (".intent.json", ".terminal.json")}
    trial.require({p.name for p in (root / "receipts").iterdir()} == expected,
                  "Missing or unexplained receipt files")
    costs = trial.parse((root / "cost.json").read_bytes())
    receipts = []
    by_label = {}
    for label in store.used:
        terminal = trial.parse((root / "receipts" / (label + ".terminal.json")).read_bytes())
        attempts = terminal["response"]["_client_request_diagnostics"]["completion_attempts"]
        trial.require(len(attempts) == 1, "Replay native physical-attempt mismatch")
        receipt = cost_receipt(attempts[0])
        receipts.append(receipt)
        by_label[label] = {"native_wall_s": receipt["wall_s"], "stage_wall_s": terminal["wall_s"],
                          "uncached_work_tokens": receipt["uncached_prompt_tokens"] + receipt["output_tokens"]}
    trial.require(receipts == costs["attempts"] and costs["reserved"] == costs["physical_attempts"] == len(receipts)
                  and costs["uncached_work_tokens"] == sum(v["uncached_prompt_tokens"] + v["output_tokens"] for v in receipts)
                  and math.isclose(costs["native_wall_s"], sum(v["wall_s"] for v in receipts), rel_tol=1e-12, abs_tol=1e-9)
                  and len({(v["session_id"], v["native_request_id"]) for v in receipts}) == len(receipts)
                  and costs["within_ceiling"] is True, "Retained native cost mismatch")
    l = trial.LIMITS
    trial.require(len(receipts) <= l["physical_attempts"]
                  and costs["uncached_work_tokens"] <= l["uncached_work_tokens"]
                  and costs["native_wall_s"] <= l["native_wall_s"]
                  and type(costs["elapsed_s"]) in (int, float)
                  and math.isfinite(costs["elapsed_s"]) and 0 <= costs["elapsed_s"] <= l["elapsed_s"],
                  "Replay measured ceiling mismatch")
    trial.write_new(root / "replay.json", {"source": identity, "plan_sha256": PLAN_SHA256,
        "rubric_sha256": RUBRIC_SHA256, "zero_calls": True, "case_count": len(data),
        "request_count": len(store.used), "results_sha256": digest(data),
        "stage_costs": by_label, "matched_costs": controlled.cost_summary(by_label, data)})
    return 0


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run", "replay"))
    parser.add_argument("--root", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--registry")
    parser.add_argument("--output")
    parser.add_argument("--confirm-live", action="store_true")
    args = parser.parse_args()
    identity = source(args)
    plan, inventory = load_plan(args.plan)
    if args.action == "check":
        print({"source": identity, "plan_sha256": PLAN_SHA256, "inventory": inventory,
               "model_attempts": 0})
        return 0
    trial.require(args.output, "Explicit output root required")
    if args.action == "run":
        return run(args, plan, inventory, identity)
    return replay(args, plan, identity)


if __name__ == "__main__":
    raise SystemExit(main())

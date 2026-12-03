"""Issue #59 bounded authored development qualification of existing controls.

No natural corpus, specialist acquisition, or general execution release.
The exact plan and admission digests must come from Central's kickoff.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
import subprocess

from scripts.capability_eval import (
    digest, private_file, private_root, read_private, require, request_for,
    run, validate, validate_receipt, verify_admission, verify_git_source,
    write_private, registry_sha256, configuration_sha256,
)
from scripts.capability_adapters import binding, file_sha, RivaAdapter, NInferAdapter
from nvidia_transcribe.resource_lifecycle import ModelLifecycle

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "docs/capability-evaluation/ISSUE_59_AUTHORED.json"
INVENTORY_SHA = "73de5104c45813990fcb7efb1a074eaea22dbf7813a810ba8631437cff805eb2"
RESOURCE_SHA = "71a7f7def9adecfbc65ff6306308e20a82a1f0d27a52b2d07560bbc76a03a2b8"
NINFER_SHA = "3ab032ff5881091634f234f2400ed95708410d06484ebf67984693f63ad2b4ce"


def plan_from_fixture(fixture, code_sha):
    require(fixture["schema"] == "nemovox-issue59-authored/v1", "fixture_schema")
    plan = deepcopy(fixture["plan"])
    require(plan["code_sha"] == "0"*40 and plan["phase"] == "development"
            and plan["purpose"] == "evaluation", "fixture_phase")
    require(plan["policy_sha256"] == digest(fixture["policy"])
            and plan["selection_sha256"] == digest({"policy": fixture["policy"],
                                                    "rubric": fixture["rubric"]}), "fixture_binding")
    require(all(p["split"] == "authored" for p in plan["parents"])
            and all(s["source_status"] == "authored" for s in plan["specimens"]),
            "non_authored_fixture")
    plan["code_sha"] = code_sha
    validate(plan)
    require(len(plan["specimens"]) == 18 and len(plan["work"]) == 45, "fixture_work_bound")
    return plan


def admission_for(plan):
    # This is a projection, NOT approval. The independent digest supplied by
    # Central is mandatory; never compute it locally as an authorization.
    return {"phase": "development", "plan_sha256": digest(plan),
            "selection_sha256": plan["selection_sha256"],
            "registry_sha256": registry_sha256(plan),
            "configuration_sha256": configuration_sha256(plan),
            "validation_plan_sha256": None, "validation_review_sha256": None,
            "validation_configuration_sha256": None, "validation_selection_sha256": None,
            "validation_registry_sha256": None}


class PinnedControl:
    """Compact plan identity binds exact previously accepted private config.

    The delegate still verifies full artifact/runtime at execute; do not relax
    identity admission to a family name or a local recomputed approval hash.
    """
    def __init__(self, config, delegate):
        self.identity = config["identity"]
        self.settings = config["settings"]
        self.config = deepcopy(config)
        self.delegate = delegate
        self.check()

    def check(self):
        actual = {**self.config, "identity": self.delegate.identity,
                  "settings": self.delegate.settings}
        require(digest(actual) == self.identity["accepted_control_config_sha256"]
                and self.delegate.settings == self.settings, "accepted_control_drift")

    def execute(self, batch):
        self.check()
        out = self.delegate.execute(batch)
        for receipt in out.values():
            receipt["observed"]["accepted_control_config_sha256"] = self.identity["accepted_control_config_sha256"]
        return out


def exact_plan(plan_sha, admission_sha):
    code = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    verify_git_source(ROOT, code, [Path(__file__).absolute(), FIXTURE])
    plan = plan_from_fixture(json.loads(FIXTURE.read_text(encoding="utf-8")), code)
    require(digest(plan) == plan_sha, "central_plan_digest_mismatch")
    approval = admission_for(plan)
    verify_admission(plan, plan_sha, approval, admission_sha)
    return plan, approval


def bind_controls(plan, inventory_path, resources, binary):
    require(file_sha(private_file(inventory_path)) == INVENTORY_SHA, "inventory_identity")
    require(file_sha(resources) == RESOURCE_SHA, "resource_config_drift")
    inventory = read_private(inventory_path)
    lifecycle = ModelLifecycle()
    rr, qr, ri, qi, binary, model = binding(inventory, resources, binary, NINFER_SHA, lifecycle)
    configs = {c["id"]: c for c in plan["adapters"]}
    r, q = configs["riva"], configs["ninfer"]
    return {"riva": PinnedControl(r, RivaAdapter(rr, ri, r["settings"], lifecycle)),
            "ninfer": PinnedControl(q, NInferAdapter(qr, qi, q["settings"], lifecycle, binary, model))}


def exported_receipts(root, plan, approval_sha):
    """Read-only output projection for public-authored cases only.

    No native response body, reasoning, dialogue from natural media, token
    arrays, configuration, or raw exception. Retain original journal locally.
    """
    path = private_file(root / "journal.sqlite")
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    try:
        require(db.execute("SELECT plan FROM meta").fetchall() == [(digest(plan),)]
                and db.execute("SELECT sha256 FROM admission").fetchall() == [(approval_sha,)],
                "export_journal_binding")
        rows = db.execute("SELECT id,state,receipt FROM work").fetchall()
    finally:
        db.close()
    work = {w["id"]: w for w in plan["work"]}
    require(len(rows) == len(work) and {r[0] for r in rows} == set(work), "export_work_coverage")
    configs = {a["id"]: a for a in plan["adapters"]}
    result = []
    for rid, state, raw in sorted(rows):
        row = work[rid]
        request, mapping = request_for(plan, row)
        record = {"id": rid, "state": state, "specimen": row["specimen"],
                  "adapter": row["adapter"], "task": row["task"], "repeat": row["repeat"],
                  "direction": request["direction"], "request_sha256": digest(request)}
        require(state in {"pending", "running", "succeeded", "failed", "interrupted", "ineligible"},
                "export_state")
        require((raw is None) == (state in {"pending", "running"}), "export_receipt_presence")
        if raw is not None:
            receipt = json.loads(raw)
            require(receipt["id"] == rid and receipt["state"] == state
                    and receipt["plan_sha256"] == digest(plan)
                    and receipt["receipt_sha256"] == digest({k:v for k,v in receipt.items()
                                                              if k != "receipt_sha256"}),
                    "export_receipt_binding")
            record["receipt_sha256"] = receipt["receipt_sha256"]
            if state == "succeeded":
                detail = receipt["detail"]
                require(detail["request"] == request and detail["request_sha256"] == digest(request)
                        and detail["option_mapping"] == mapping
                        and detail["adapter_sha256"] == digest(configs[row["adapter"]]),
                        "export_request_binding")
                native = detail["receipt"]
                validate_receipt(request, native)
                require(native["response_boundary"] != "mock"
                        and detail["response_sha256"] == digest(native["response"]),
                        "export_response_binding")
                record.update(result=native["result"], option_mapping=mapping,
                              response_sha256=detail["response_sha256"], metrics=native["metrics"],
                              response_boundary=native["response_boundary"])
                observed = native["observed"]
                require(observed.get("accepted_control_config_sha256") ==
                        configs[row["adapter"]]["identity"]["accepted_control_config_sha256"],
                        "export_control_binding")
                record["observed"] = {k: observed[k] for k in (
                    "accepted_control_config_sha256", "worker_sha256", "gpu_before", "device", "dtype",
                    "batch_wall_s", "batch_load_s", "batch_infer_s", "batch_peak_alloc_mib",
                    "startup_s", "batch_release_s", "binary_sha256", "argv_sha256",
                    "invocation", "kernel_route", "offload", "schema_sha256"
                ) if k in observed}
                if row["adapter"] == "ninfer":
                    diagnostic = native["response"].get("_client_request_diagnostics", {})
                    record["native_diagnostics"] = {k: diagnostic[k] for k in (
                        "thinking_budget_sent", "response_format_sent", "reasoning_effort_sent",
                        "max_tokens_sent", "protocol"
                    ) if k in diagnostic}
            else:
                record["failure_kind"] = str(receipt["detail"].get("reason", "unknown"))[:80]
        result.append(record)
    return {"schema":"nemovox-issue59-authored-results/v1", "plan_sha256": digest(plan),
            "admission_sha256": approval_sha, "code_sha": plan["code_sha"],
            "work": result, "semantic_outcomes": "NOT_ASSESSED",
            "scope": "public authored cases only; no natural qualification"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "export"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plan-sha", required=True)
    parser.add_argument("--admission-sha", required=True)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--resources")
    parser.add_argument("--ninfer-binary")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = private_root(args.root)
    plan, approval = exact_plan(args.plan_sha, args.admission_sha)
    if args.action == "prepare":
        require(not args.live and args.output is None, "metadata_only_prepare")
        write_private(root / "plan.json", plan)
        write_private(root / "admission.json", approval)
        print(json.dumps({"plan_sha256": digest(plan), "admission_sha256": digest(approval),
                          "work": len(plan["work"]), "scope": "authored-development"}))
        return 0
    require(read_private(root / "plan.json") == plan
            and read_private(root / "admission.json") == approval, "private_plan_binding")
    if args.action == "export":
        require(not args.live and args.output is not None, "export_only")
        write_private(args.output, exported_receipts(root, plan, args.admission_sha))
        return 0
    require(args.live and args.inventory and args.resources and args.ninfer_binary
            and args.output is None, "live_control_admission")
    adapters = bind_controls(plan, args.inventory, args.resources, args.ninfer_binary)
    summary = run(plan, args.plan_sha, root, adapters, admission=approval,
                  admission_sha256=args.admission_sha)
    print(json.dumps(summary, sort_keys=True))
    return 0 if all(g["states"] == {"succeeded": sum(g["states"].values())}
                    for g in summary["groups"]) else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        import sys
        print("development_failed: " + type(exc).__name__, file=sys.stderr)
        raise SystemExit(1)

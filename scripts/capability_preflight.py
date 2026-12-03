"""Bounded authored-control preflight for issue #58, not a benchmark."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import subprocess

from scripts.capability_eval import (SCHEMA, digest, read_private, write_private, private_root,
                                    require, run, validate)
from scripts.capability_adapters import binding, file_sha, RivaAdapter, NInferAdapter
from nvidia_transcribe.resource_lifecycle import ModelLifecycle


def head():
    root = Path(__file__).resolve().parents[1]
    require(not subprocess.check_output(["git", "-C", str(root), "status", "--porcelain",
                                         "--untracked-files=no"], text=True).strip(), "dirty_source")
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def smoke_plan(code, riva, qwen):
    parents, specs, work = [], [], []
    samples = [("zh-en", "我们明天再谈。"), ("ja-en", "まだ帰らないで。"), ("fr-en", "Je ne l'ai pas oublié.")]
    for i, (direction, source) in enumerate(samples):
        sid = "authored-%d" % i
        owner = "owner-%d" % i
        parents.append({"id": sid, "media_sha256": digest([sid, "synthetic-no-media"]),
                        "recording_sha256": digest([sid, "synthetic-recording"]),
                        "split": "authored", "clearance_sha256": None})
        specs.append({"id": sid, "parent": sid, "direction": direction, "source_status": "authored",
                      "source_authority_sha256": None, "owners": [{"id": owner, "source": source}]})
        inp = {}
        task = "direct"
        if i == 1:
            task = "contextual"
            inp = {"examples": [{"id": "example-ja", "source": "ここで待って。",
                                 "target": "Wait here.", "authority_sha256": digest("authored-example-ja")}]}
        work.append({"id": "riva-%d" % i, "specimen": sid, "adapter": "riva", "task": task,
                     "repeat": 0, "input": inp})
    # A fixed complete multi-owner allocation (not a generated proposal).
    specs[2]["owners"].append({"id": "owner-3", "source": "Je te le promets."})
    alternatives = [{"id": "option-x", "allocation": [
        {"id": "owner-2", "english": "I haven't forgotten it."},
        {"id": "owner-3", "english": "I promise you."}]},
        {"id": "option-y", "allocation": [
        {"id": "owner-2", "english": "I forgot it."},
        {"id": "owner-3", "english": "I promise you."}]}]
    # One service acquisition for a single bounded enabled-thinking call.
    work.append({"id": "ninfer-0", "specimen": "authored-2", "adapter": "ninfer",
                 "task": "pairwise", "repeat": 0, "input": {"alternatives": alternatives}})
    plan = {"schema": SCHEMA, "code_sha": code, "purpose": "preflight",
            "blind_seed": digest("issue58-authored-smoke-v1"),
            "selection_sha256": digest("authored transport smoke only"),
            "parents": parents, "specimens": specs, "work": work,
            "adapters": [{"id": "riva", "tasks": ["direct", "contextual"], "identity": riva,
                          "settings": {"max_new_tokens": 128}},
                         {"id": "ninfer", "tasks": ["pairwise"], "identity": qwen,
                          "settings": {"max_tokens": 1536, "thinking_budget": 1024, "effort": "low"}}]}
    return validate(plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run"])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--inventory-sha", required=True)
    parser.add_argument("--resources", required=True)
    parser.add_argument("--ninfer-binary", required=True)
    parser.add_argument("--ninfer-binary-sha", required=True)
    parser.add_argument("--plan-sha")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    root = private_root(args.root)
    require(file_sha(args.inventory) == args.inventory_sha, "inventory_identity")
    inventory = read_private(args.inventory)
    lifecycle = ModelLifecycle()
    rr, qr, ri, qi, binary, model = binding(inventory, args.resources, args.ninfer_binary,
                                            args.ninfer_binary_sha, lifecycle)
    plan = smoke_plan(head(), ri, qi)
    if args.action == "prepare":
        require(not args.live and args.plan_sha is None, "prepare_is_metadata_only")
        write_private(root / "plan.json", plan)
        print(digest(plan))
        return 0
    require(args.live and args.plan_sha == digest(plan)
            and read_private(root / "plan.json") == plan, "live_plan_admission")
    settings = {x["id"]: x["settings"] for x in plan["adapters"]}
    summary = run(plan, args.plan_sha, root, {
        "riva": RivaAdapter(rr, ri, settings["riva"], lifecycle),
        "ninfer": NInferAdapter(qr, qi, settings["ninfer"], lifecycle, binary, model)})
    # Summary contains counts, not the journal or dialogue/alternatives.
    import json
    print(json.dumps(summary, sort_keys=True))
    return 0 if all(g["states"] == {"succeeded": sum(g["states"].values())}
                    for g in summary["groups"]) else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        # No raw subprocess error or credential-bearing config on stdout.
        import sys
        print("preflight_failed: " + type(exc).__name__, file=sys.stderr)
        raise SystemExit(1)

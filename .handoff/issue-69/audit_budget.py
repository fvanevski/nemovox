"""Read-only research projection of native v6 review checkpoints and contracts."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

KEYS = ("session_id", "server_instance_id", "native_request_id")
FIELDS = ("stage", *KEYS, "client_request_id", "engine_request_id", "response_id",
          "http_request_id", "request_sha256", "response_sha256", "native_start_sha256",
          "native_log_sha256", "max_tokens", "thinking_budget_sent", "reasoning_effort_sent",
          "prompt_tokens", "cached_prompt_tokens", "computed_prefill_tokens", "output_tokens",
          "model_thinking_tokens", "thinking_control_tokens", "reported_thinking_tokens",
          "thinking_control_applied", "stop_reason", "native_finish_reason",
          "constraint_complete", "constraint_terminated", "application_validity_assessed",
          "wall_s", "retry_suppressed_reason")


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique)


def projection(row):
    p = {k: row.get(k) for k in FIELDS}
    if any(not isinstance(p[k], str) or not p[k] for k in KEYS[:2]) or type(p[KEYS[2]]) is not int:
        raise ValueError("missing physical identity")
    cap, budget, model = (p[k] for k in ("max_tokens", "thinking_budget_sent", "model_thinking_tokens"))
    reserve = min(max(512, cap // 4), cap // 2) + 16 if type(cap) is int and 256 <= cap <= 262144 else None
    p["application_answer_reserve"] = reserve
    p["budget_reached_by_native_model_counter"] = (model == budget if type(model) is int and type(budget) is int and budget > 0 else None)
    p["observed_output_limit"] = (p["stop_reason"] == "max_tokens" and p["native_finish_reason"] == "output_limit" if p["stop_reason"] is not None and p["native_finish_reason"] is not None else None)
    return p


def inventory(checkpoint, contract=None):
    if checkpoint["schema"] != "native-review-progress/v6":
        raise ValueError("unsupported checkpoint schema")
    rows, missing, conflicts = {}, [], []

    def add(raw, origin, ref=None):
        p = projection(raw)
        key = tuple(p[k] for k in KEYS)
        entry = rows.setdefault(key, {"receipts": {}, "logical_refs": []})
        if origin in entry["receipts"]:
            raise ValueError("duplicate physical identity within " + origin)
        entry["receipts"][origin] = p
        if ref is not None:
            entry["logical_refs"].append(ref)

    for key, wrapped in checkpoint["records"].items():
        record = wrapped["record"]
        if digest(record) != wrapped["sha256"] or record["base_sha256"] != key:
            raise ValueError("checkpoint record digest")
        for ref, request in record["requests"].items():
            if digest(request) != ref:
                raise ValueError("checkpoint request digest")
            attempts = request["diagnostics"].get("completion_attempts", [])
            if not attempts:
                missing.append({"stage": request["stage"], "logical_ref": ref})
            for attempt in attempts:
                add({**attempt, "stage": request["stage"]}, "checkpoint", ref)
    contract_attempts = None if contract is None else contract.get("translation_review", {}).get("native_attempts")
    if contract_attempts is not None:
        if not isinstance(contract_attempts, list):
            raise ValueError("invalid contract attempt inventory")
        for attempt in contract_attempts:
            add(attempt, "contract")
    counts = Counter()
    for key, entry in rows.items():
        receipts = entry["receipts"]
        a, b = receipts.get("checkpoint"), receipts.get("contract")
        disagreements = [k for k in FIELDS if a is not None and b is not None and a[k] is not None and b[k] is not None and a[k] != b[k]]
        if disagreements:
            conflicts.append({"physical_identity": list(key), "fields": disagreements})
        coverage = "both" if a is not None and b is not None else "checkpoint_only" if a is not None else "contract_only"
        counts[(str((a or b)["stage"]), coverage)] += 1
    return {"schema": "nemovox-69-budget-inventory/v1", "rows": list(rows.values()),
            "counts": [{"stage": stage, "coverage": coverage, "physical": n} for (stage, coverage), n in sorted(counts.items())],
            "logical_without_physical_receipt": missing, "conflicts": conflicts,
            "contract_attempt_inventory_present": contract_attempts is not None,
            "limitations": ["checkpoint/contract projection is not raw native log corroboration", "missing rows are not zero attempts", "native counters are not complete hidden reasoning or semantic validity", "per-job union is not a cross-job independent sample"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--contract", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import os
    os.umask(0o077)
    raw = args.checkpoint.read_bytes()
    other = args.contract.read_bytes() if args.contract else None
    report = inventory(parse(raw), parse(other) if other is not None else None)
    report["checkpoint_sha256"] = hashlib.sha256(raw).hexdigest()
    report["contract_sha256"] = hashlib.sha256(other).hexdigest() if other is not None else None
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    return 1 if report["conflicts"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

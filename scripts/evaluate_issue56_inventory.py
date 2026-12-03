"""Issue 56 A: offline inventory of authenticated ordinary v24 decisions.

No inference, production writes, reference ingestion, or semantic scoring.
The assessment worksheet is intentionally separate from model verdicts.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tarfile

from nvidia_transcribe import connected_units, review_execution
from nvidia_transcribe.recording_context import digest

BASE = "9a0c7e4c1fcb5b663af7d89379eec65a2cde52bc"
ARCHIVES = {
    "original": "c187355427adabe6b1581db002f6325ea58d09b8c86a6da6eabd8c539ee8adde",
    "supplement": "c606d39da9b3c39b72a7371d4d50a8e6802c422a568f6e9903ba8453a73f81af",
}
EXPOSURE = {"A": "development_exposed", "B": "prior_recording_exposed",
            "C": "development_exposed"}
LIMIT = 64 * 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def unique(pairs):
    out = {}
    for key, value in pairs:
        require(key not in out, "duplicate JSON key")
        out[key] = value
    return out


def decode(data):
    return json.loads(data, object_pairs_hook=unique)


def read_archive(path, expected):
    with Path(path).open("rb") as stream:
        raw = stream.read(LIMIT + 1)
    require(len(raw) <= LIMIT and sha(raw) == expected, "archive digest mismatch")
    members = {}
    seen = set()
    total = 0
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        for item in archive:
            p = PurePosixPath(item.name)
            require(not p.is_absolute() and ".." not in p.parts
                    and "\\" not in item.name, "unsafe archive path")
            name = p.as_posix()
            if name == "." and item.isdir():
                continue
            require(name not in seen, "duplicate archive member")
            seen.add(name)
            require(item.isdir() or item.isreg(), "unsupported archive member")
            if item.isdir():
                continue
            total += item.size
            require(total <= LIMIT, "archive expansion limit")
            with archive.extractfile(item) as stream:
                data = stream.read()
            require(len(data) == item.size, "truncated archive member")
            members[name] = data
    return members


def occurrence_rows(contract):
    rows = {}
    for row in contract["utterances"]:
        uid = connected_units.uid(row)
        require(uid not in rows and uid, "duplicate occurrence")
        for key in ("source_text", "machine_translated_text", "translated_text"):
            require(isinstance(row[key], str), "missing occurrence text")
        rows[uid] = row
    require(bool(rows), "empty occurrence ledger")
    return rows


def inventory(contract, checkpoint):
    require(checkpoint["schema"] == "native-review-progress/v5",
            "wrong checkpoint schema")
    rows = occurrence_rows(contract)
    requests = {}
    comparisons = []
    entries = {}
    context_by_batch = {}
    for batch, wrapped in checkpoint["records"].items():
        record = wrapped["record"]
        require(digest(record) == wrapped["sha256"]
                and record["base_sha256"] == batch, "record digest mismatch")
        context = record["context_sha256"]
        require(isinstance(context, str) and len(context) == 64, "invalid context identity")
        context_by_batch[batch] = context
        for uid, entry in (record["entries"] or {}).items():
            require(uid in rows, "unknown entry occurrence")
            entries[(batch, uid)] = entry
        for key, req in record["requests"].items():
            require(digest(req) == key, "request digest mismatch")
            identity = (batch, key)
            requests[identity] = req
            if req["stage"] not in ("comparison", "comparison_recovery"):
                continue
            payload = decode(req["messages"][-1]["content"])
            aliases, wire_rows, owners = review_execution.comparison_ownership(
                payload, req["schema"])
            by_id = {r["utterance_id"]: r for r in wire_rows}
            for uid, r in by_id.items():
                require(uid in rows and r["source_text"] == rows[uid]["source_text"]
                        and r["machine_translation"] == rows[uid]["machine_translated_text"],
                        "wire source/primary mismatch")
            decisions = {}
            failure = None
            if req.get("transport_error"):
                failure = "transport_error"
            else:
                try:
                    decisions = review_execution.keyed_decisions(
                        {"choices": req["response"]}, aliases)
                except (ValueError, TypeError, KeyError, IndexError, AttributeError):
                    failure = "invalid_or_incomplete_reply"
            for owner, members in owners.items():
                decision = decisions.get(owner)
                constituents = []
                for uid in members:
                    row = rows[uid]
                    wire = by_id[uid]
                    entry = entries.get((batch, uid), {})
                    active = entry.get("comparison_request_sha256") == key
                    if active:
                        require(decision is not None, "active invalid verdict")
                        expected = dict(decision, utterance_id=uid)
                        if len(members) > 1:
                            expected["atomic_verdict_id"] = owner
                        require(entry["comparative_review"] == expected,
                                "entry verdict mapping mismatch")
                        require(entry["corrected_text"].strip()
                                == wire["proposed_translation"].strip(),
                                "active proposal mismatch")
                        # A checkpoint can contain superseded attempts. Only a
                        # final selected-row reference establishes final use.
                    final_ref = row.get("translation_review_comparison_request_sha256")
                    final_bound = final_ref == key and row.get(
                        "translation_review_batch_sha256") == context_by_batch[batch]
                    if final_bound:
                        require(active, "final reference not active in batch")
                        selected_verdict = row.get("translation_comparative_review")
                        if selected_verdict is not None:
                            require(selected_verdict == expected, "final verdict mapping mismatch")
                    constituents.append({
                        "id": uid, "wire": wire, "entry_bound": active,
                        "final_bound": final_bound,
                        "final_status": row.get("translation_review_status"),
                    })
                comparisons.append({
                    "batch": batch, "request_sha256": key, "owner": owner,
                    "members": members, "atomic": len(members) > 1,
                    "decision": decision, "failure": failure,
                    "constituents": constituents,
                })
    final_refs = {(context_by_batch[c["batch"]], c["request_sha256"], m["id"])
                  for c in comparisons for m in c["constituents"] if m["final_bound"]}
    for uid, row in rows.items():
        ref = row.get("translation_review_comparison_request_sha256")
        if ref:
            require((row.get("translation_review_batch_sha256"), ref, uid) in final_refs,
                    "unresolved final comparator reference")

    # Build a disjoint assessment partition from final-bound comparator owners.
    # An unchanged member of an atomic allocation remains part of its owner.
    covered = set()
    units = []
    for comp in comparisons:
        if not any(m["final_bound"] for m in comp["constituents"]):
            continue
        members = comp["members"]
        require(not covered.intersection(members), "overlapping final owners")
        covered.update(members)
        units.append({"owner": comp["owner"], "members": members,
                      "request_sha256": comp["request_sha256"], "batch": comp["batch"],
                      "context_sha256": context_by_batch[comp["batch"]],
                      "alternatives": [{"id": m["id"], "source": m["wire"]["source_text"],
                                        "primary": m["wire"]["machine_translation"],
                                        "proposal": m["wire"]["proposed_translation"]}
                                       for m in comp["constituents"]]})
    for uid, row in rows.items():
        if uid not in covered:
            units.append({"owner": uid, "members": [uid], "request_sha256": None,
                          "batch": None,
                          "context_sha256": row.get("translation_review_batch_sha256"),
                          "alternatives": [{"id": uid, "source": row["source_text"],
                                            "primary": row["machine_translated_text"],
                                            "proposal": row.get("translation_reviewed_text")}]})
    order = {uid: i for i, uid in enumerate(rows)}
    units.sort(key=lambda u: min(order[m] for m in u["members"]))
    require(sum(len(u["members"]) for u in units) == len(rows), "partition mismatch")
    # No choice, selected English, model rationale or destination reference in
    # the source/alternative assessment worksheet. Full context is separately
    # retained in the original private artifacts.
    worksheet = []
    for unit in units:
        worksheet.append({**unit, "assessment": {
            "source_support": "unassessed", "material_distinction": None,
            "primary_adequacy": "unassessed", "proposal_adequacy": "unassessed",
            "supported_complete_allocation": "unassessed",
            "evidence_needed": None, "evidence_basis": [], "uncertainty": None,
        }})
    stats = {
        "occurrences": len(rows), "assessment_units": len(units),
        "request_records": len(requests),
        "request_stages": dict(Counter(r["stage"] for r in requests.values())),
        "attempted_verdict_slots": len(comparisons),
        "decoded_verdict_slots": sum(c["decision"] is not None for c in comparisons),
        "final_bound_verdicts": sum(any(m["final_bound"] for m in c["constituents"])
                                    for c in comparisons),
        "final_bound_occurrences": len(final_refs),
        "status_counts": dict(Counter(str(r.get("translation_review_status")) for r in rows.values())),
        "semantic_accuracy": None,
    }
    return {"statistics": stats, "comparisons": comparisons,
            "selected_occurrences": list(rows.values()),
            "request_diagnostics": [{"batch": b, "request_sha256": k,
                                     "stage": r["stage"], "diagnostics": r["diagnostics"],
                                     "transport_error": r.get("transport_error")}
                                    for (b, k), r in requests.items()]}, worksheet


def select(members, spec):
    name = PurePosixPath(spec["member"]).as_posix()
    data = members[spec["archive"]][name]
    require(sha(data) == spec["sha256"], "member digest mismatch")
    return data


def dump(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--supplement", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    root = Path(__file__).resolve().parents[1]
    require(Path.cwd().resolve() == root, "wrong working directory")
    for module in (connected_units, review_execution):
        require(Path(module.__file__).resolve().is_relative_to(root / "src"), "wrong imports")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    require(head == args.expected_commit, "wrong source commit")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], check=True)
    subprocess.run(["git", "merge-base", "--is-ancestor", BASE, head], check=True)
    require(not subprocess.check_output(["git", "diff", "--name-only", BASE, head, "--", "src"]),
            "production source differs")
    plan_bytes = args.plan.read_bytes()
    require(sha(plan_bytes) == args.plan_sha256, "plan digest mismatch")
    plan = decode(plan_bytes)
    require(set(plan) == set(EXPOSURE), "expected fixed A/B/C cohort")
    members = {}
    archive_failures = {}
    for key, expected in ARCHIVES.items():
        try:
            members[key] = read_archive(getattr(args, key), expected)
        except (OSError, ValueError, tarfile.TarError) as exc:
            archive_failures[key] = type(exc).__name__
    args.output_dir.mkdir(mode=0o700, parents=False, exist_ok=False)
    summary = {"source_commit": head, "production_base": BASE, "archives": ARCHIVES,
               "plan_sha256": args.plan_sha256, "cases": {}, "model_calls": 0,
               "archive_failures": archive_failures,
               "semantic_disposition": "not_evaluated"}
    for case, spec in plan.items():
        out = args.output_dir / case
        out.mkdir(mode=0o700)
        try:
            require("unavailable" not in spec, "case input explicitly unavailable")
            contract_raw = select(members, spec["contract"])
            checkpoint_raw = select(members, spec["checkpoint"])
            contract = decode(contract_raw)
            checkpoint = decode(checkpoint_raw)
            require(contract["source"]["content_sha256"] == spec["recording_sha256"],
                    "recording identity mismatch")
            require(contract["translation_review"]["status"] == "completed",
                    "not an ordinary completed selected contract")
            report, worksheet = inventory(contract, checkpoint)
            (out / "selected.original.json").write_bytes(contract_raw)
            (out / "checkpoint.original.json").write_bytes(checkpoint_raw)
            dump(out / "inventory.private.json", report)
            dump(out / "worksheet.private.json", worksheet)
            summary["cases"][case] = {"status": "projected", "exposure": EXPOSURE[case],
                                      **report["statistics"]}
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            # Preserve the failure without echoing private contents to stdout.
            summary["cases"][case] = {"status": "blocked", "error_type": type(exc).__name__,
                                      "exposure": EXPOSURE[case]}
            dump(out / "failure.private.json", {"error_type": type(exc).__name__,
                                                 "detail": str(exc)})
    dump(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if not archive_failures and all(c["status"] == "projected" for c in summary["cases"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Offline D3 matching and numerical envelope preparation. No dispatch capability.

An input is an independently admitted, complete accepted-main comparison wire,
not a reconstructed excerpt or a source/English answer key. The plan is private
and never grants permission to execute any native request.
"""
from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

from nvidia_transcribe.ninfer_messages_client import wire_body, wire_bytes
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_execution import (
    comparison_ownership, refine_comparison_instruction,
    comparison_instruction_identity, typed_adequacy_schema,
)

BASELINE = "40b305b51c8b5fbac7102e677ebcb83995ee3bd1"
MAX_PAIRS = 10
MAX_OWNERS_PER_WIRE = 6
MAX_WIRE_BYTES = 65536
MAX_OUTPUT_TOKENS = 16384
MAX_ATTEMPTS = 2 * MAX_PAIRS
MAX_RESERVATION = MAX_ATTEMPTS * (MAX_WIRE_BYTES + 8192 + MAX_OUTPUT_TOKENS)
STRATA = frozenset({"repair", "harm", "ambiguous", "both_defective",
                    "equivalent", "connected", "measured", "caption"})
WIRE_FIELDS = frozenset({"messages", "max_tokens", "temperature", "reasoning_effort",
                         "thinking_budget", "strict_reasoning_effort",
                         "stop_on_whitespace_loop", "response_format"})


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def commitment(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def wire_receipt(wire):
    require(set(wire) == WIRE_FIELDS, "Unexpected native wire controls")
    require(wire["strict_reasoning_effort"] is True and wire["stop_on_whitespace_loop"] is True,
            "Unbounded or noncanonical native controls")
    require(type(wire["max_tokens"]) is int and wire["max_tokens"] <= MAX_OUTPUT_TOKENS,
            "Output cap exceeded")
    require(len(wire["messages"]) == 2 and
            [m.get("role") for m in wire["messages"]] == ["system", "user"] and
            all(set(m) == {"role", "content"} and isinstance(m["content"], str)
                for m in wire["messages"]), "Expected complete text-only comparison")
    body, images = wire_body(wire["messages"], wire["max_tokens"], wire["thinking_budget"],
                             wire["reasoning_effort"], wire["response_format"], wire["temperature"])
    raw = wire_bytes(body)
    require(not images and len(raw) <= MAX_WIRE_BYTES, "Native body cap exceeded")
    return {"native_sha256": sha(raw), "native_bytes": len(raw),
            "reservation": len(raw) + 8192 + wire["max_tokens"]}


def matched_pair(wire):
    """Both arms retain the complete exact wire except one instruction insertion."""
    control = deepcopy(wire)
    before = wire_receipt(control)
    schema = control["response_format"]["schema"]
    payload = json.loads(control["messages"][-1]["content"])
    aliases, rows, owners = comparison_ownership(payload, schema)
    require(0 < len(owners) <= MAX_OWNERS_PER_WIRE, "Owner cap exceeded")
    # D3 must not treat the historical v6 measured representation as current v7.
    require(not any("physical_contrast" in b for b in payload["ordered_passage"])
            or typed_adequacy_schema(schema), "Current measured authority required")
    candidate = deepcopy(control)
    candidate["messages"] = refine_comparison_instruction(control["messages"], schema)
    after = wire_receipt(candidate)
    require(candidate["messages"][1:] == control["messages"][1:] and
            {k:v for k,v in control.items() if k != "messages"} ==
            {k:v for k,v in candidate.items() if k != "messages"} and
            before["native_sha256"] != after["native_sha256"],
            "Confounded or ineffective treatment")
    return {"control": control, "candidate": candidate, "owners": owners,
            "control_receipt": before, "candidate_receipt": after,
            "typed_adequacy": typed_adequacy_schema(schema),
            "measured": any("physical_contrast" in b for b in payload["ordered_passage"])}


def prepare(spec, candidate_commit):
    """Freeze structural inputs and proposed caps; never adjudicate independence.

    Central must authenticate the actual accepted-main wire and family exposure
    proof, grade source-relative keys independently, and authorize any later
    execution. Labels/commitments in this plan are not self-certifying evidence.
    """
    require(re.fullmatch("[a-f0-9]{40}", candidate_commit) is not None
            and candidate_commit != BASELINE, "Candidate commit required")
    require(set(spec) == {"baseline_commit", "cases"} and spec["baseline_commit"] == BASELINE,
            "Wrong baseline or input envelope")
    cases = spec["cases"]
    require(isinstance(cases, list) and len(cases) <= MAX_PAIRS, "Pair cap exceeded")
    pairs = []
    seen = set()
    seen_wires = set()
    independent = []
    total = 0
    for index, case in enumerate(cases):
        require(set(case) == {"id", "family", "exposure", "admission_sha256",
                              "source_key_sha256", "wire_sha256", "wire", "strata"},
                "Invalid case envelope")
        require(all(isinstance(case[k], str) and re.fullmatch("[A-Za-z0-9_-]{1,80}", case[k])
                    for k in ("id", "family")), "Invalid opaque identity")
        require(case["id"] not in seen, "Duplicate case")
        seen.add(case["id"])
        require(case["exposure"] in ("exposed", "independent") and
                all(commitment(case[k]) for k in ("admission_sha256", "source_key_sha256", "wire_sha256")),
                "Missing frozen evidence commitments")
        require(digest(case["wire"]) == case["wire_sha256"], "Baseline wire digest mismatch")
        pair = matched_pair(case["wire"])
        fingerprint = pair["control_receipt"]["native_sha256"]
        require(fingerprint not in seen_wires, "Duplicate baseline request")
        seen_wires.add(fingerprint)
        strata = case["strata"]
        require(isinstance(strata, dict) and set(strata) == set(pair["owners"]),
                "Every complete requested owner needs a frozen stratum")
        for owner, tags in strata.items():
            require(isinstance(tags, list) and len(tags) == len(set(tags)) and
                    bool(tags) and set(tags) <= STRATA, "Invalid prospective stratum")
            require(("connected" in tags) == (len(pair["owners"][owner]) > 1),
                    "Connected stratum must match actual ownership")
            if "measured" in tags:
                schema = pair["control"]["response_format"]["schema"]
                payload = json.loads(pair["control"]["messages"][-1]["content"])
                aliases, _, _ = comparison_ownership(payload, schema)
                require(any(b.get("key") in aliases and aliases[b["key"]] == owner
                            and "physical_contrast" in b for b in payload["ordered_passage"]),
                        "Measured stratum must bind actual measured owner")
            if case["exposure"] == "independent":
                independent.append((case["family"], owner, set(tags)))
        # Family+owner prevents multiple wires claiming the same owner as an
        # independent observation; complete allocation remains the unit.
        total += pair["control_receipt"]["reservation"] + pair["candidate_receipt"]["reservation"]
        pairs.append({**{k:v for k,v in case.items() if k != "wire"}, **pair,
                      "order": ["control", "candidate"] if index % 2 == 0 else ["candidate", "control"]})
    require(len({(f,o) for f,o,_ in independent}) == len(independent),
            "Duplicate independent owned observation")
    require(total <= MAX_RESERVATION, "Reservation cap exceeded")
    families = {f for f,_,_ in independent}
    repair_families = {f for f,_,tags in independent if "repair" in tags}
    covered = {tag for _,_,tags in independent for tag in tags}
    blockers = []
    if len(independent) < 6 or len(families) < 3:
        blockers.append("independent_population_below_six_owners_three_families")
    if len(repair_families) < 2:
        blockers.append("repair_opportunities_below_two_families")
    if STRATA - covered:
        blockers.append("missing_independent_strata:" + ",".join(sorted(STRATA - covered)))
    return {"schema": "nemovox-108-d3-private-preparation/v1",
            "baseline_commit": BASELINE, "candidate_commit": candidate_commit,
            "instruction_sha256": comparison_instruction_identity(),
            "input_sha256": digest(spec), "pairs": pairs,
            "independent_owner_count_claimed": len(independent),
            "independent_family_count_claimed": len(families),
            "structural_blockers": blockers,
            "prospective_attempts": 2 * len(pairs), "aggregate_reservation": total,
            "authorized_attempts": 0, "authorized_tokens": 0,
            "status": "blocked" if blockers else "requires_central_admission_and_budget_authorization"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--inputs-sha256", required=True)
    parser.add_argument("--candidate-commit", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = Path.cwd().resolve()
    require(Path(__file__).resolve() == root / "scripts/prepare_issue108_d3.py",
            "Expected candidate repository root")
    from nvidia_transcribe import review_execution
    require(Path(review_execution.__file__).resolve().is_relative_to(root / "src"),
            "Candidate import identity mismatch")
    require(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
            == args.candidate_commit, "Candidate commit mismatch")
    require(not subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=root, text=True).strip(), "Candidate worktree not clean")
    raw = args.inputs.read_bytes()
    require(sha(raw) == args.inputs_sha256, "Frozen input digest mismatch")
    require(args.output.parent.is_dir() and not args.output.parent.stat().st_mode & 0o077,
            "Private output directory required")
    plan = prepare(json.loads(raw), args.candidate_commit)
    import os
    fd = os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()

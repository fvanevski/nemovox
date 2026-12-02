"""Final bounded issue 52 choice-vocabulary qualification.

Historical archives are read-only evidence. No new recordings, no retries for
semantic outcomes, no changes to alternatives, ownership, schema, or settings.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tarfile

from nvidia_transcribe import review_execution as execution
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from scripts.evaluate_comparator_ownership import (
    assert_choice_binding_delta, authenticate_source, candidate_messages,
    dump, read, run_arm, sha, verify_ab, AB_FREEZE,
)
from scripts.qualify_comparator_controls import run_controls

PRIOR_C_SHA = "c1368dd0d9b7dec31ef857e5c62fc54f401c06a7b2850d08754a4a7f7e2e6bf9"
PRIOR_C_HEAD = "556d9ef31b10b857dfa811a6aab231bdf27cd4eb"
C_FREEZE_SHA = "95ea8770974cd87e33e3c6ece4e1cd6da7cf595ad3bbfa92031c719986f6ef54"
PRIMARY = "cdc5a03e35d7c55a412fe5b88f34d6060c923bc38ddc8db9d8bc96f646bb17d2"


def prepare_case(old):
    case = deepcopy(old)
    original, current = candidate_messages(case["request"])
    assert_choice_binding_delta(case["candidate"], current)
    case.update(original=original, candidate=current)
    return case


def archive_inputs(path):
    if sha(path) != PRIOR_C_SHA:
        raise ValueError("wrong prior C evidence archive")
    with tarfile.open(path, "r:gz") as archive:
        def member(name):
            entry = archive.getmember(name)
            if not entry.isfile():
                raise ValueError("not a regular archive member")
            return archive.extractfile(entry).read()
        frozen_bytes = member("independent/frozen.json")
        if hashlib.sha256(frozen_bytes).hexdigest() != C_FREEZE_SHA:
            raise ValueError("wrong C freeze")
        frozen = json.loads(frozen_bytes)
        if frozen["source_commit"] != PRIOR_C_HEAD or len(frozen["cases"]) != 2:
            raise ValueError("wrong prior C case identity")
        requests = json.loads(member("independent/controlled/requests.json"))
        comparisons = [r for r in requests if r["kind"] == "actual_comparison"]
        if len(comparisons) != 1:
            raise ValueError("expected one sealed controlled request")
        expected = deepcopy(comparisons[0])
        previous = deepcopy(expected["messages"])
        marker = "Avoid repeated whitespace and long reasoning in the final answer."
        expected["messages"][0]["content"] = previous[0]["content"].replace(
            marker, execution.CHOICE_BINDING + marker)
        assert_choice_binding_delta(previous, expected["messages"])
    return frozen["cases"], expected


def main():
    parser = argparse.ArgumentParser()
    for field in ("prior-c-archive", "ab-frozen", "output-dir", "expected-commit", "model-resources"):
        parser.add_argument("--" + field, required=True)
    parser.add_argument("--review-resource")
    args = parser.parse_args()
    head = authenticate_source(args.expected_commit)
    verification = verify_ab(args.ab_frozen, AB_FREEZE)
    ab = read(args.ab_frozen)
    primary = [c for c in ab["cases"] if c["spec"]["request_sha256"] == PRIMARY]
    atomic = [c for c in ab["cases"] if c["passages"]]
    if len(primary) != 1 or len(atomic) != 1 or primary[0] is atomic[0]:
        raise ValueError("unexpected sealed primary/atomic cohort")
    independent, expected = archive_inputs(args.prior_c_archive)
    cases = [("primary", prepare_case(primary[0])), ("atomic", prepare_case(atomic[0]))]
    cases += [(f"independent-{i:02d}", prepare_case(c)) for i, c in enumerate(independent)]
    resource = load_model_resources(args.model_resources).resolve(
        "translation_review", resource_name=args.review_resource)
    if any(c["resource"] != resource.fingerprint() for _, c in cases):
        raise ValueError("different admitted model resource")
    if any(c["max_tokens"] != 8192 for c in independent):
        raise ValueError("unexpected controlled max_tokens binding")
    out = Path(args.output_dir)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    dump(out / "sealed-plan.json", {
        "source_commit": head, "prior_c_sha256": PRIOR_C_SHA,
        "ab_verification": verification,
        "cases": [{"name": n, "case": c} for n, c in cases],
        "control_expected_request": {k: expected[k] for k in ("messages", "schema")},
        "control_max_tokens": 8192,
        "call_order": ["controlled-original", "controlled-holdout"] + [n for n, _ in cases],
    })
    plan_sha = sha(out / "sealed-plan.json")
    outcomes = []
    with managed_text_client(ModelLifecycle(), resource, timeout_s=600., reasoning_effort="xhigh",
                             wire_protocol="ninfer_messages") as client:
        for name, holdout in (("controlled-original", False), ("controlled-holdout", True)):
            ok = run_controls(client, resource, out / name, max_tokens=8192,
                              holdout=holdout, expected_request=None if holdout else expected)
            outcomes.append({"name": name, "pass": ok})
        # Preserve the predeclared natural cases even if one control is negative.
        for name, case in cases:
            ok = run_arm(client, case, "candidate", out / (name + ".json"))
            outcomes.append({"name": name, "parsed_and_observed": ok})
    if sha(out / "sealed-plan.json") != plan_sha or sha(args.ab_frozen) != AB_FREEZE:
        raise ValueError("sealed inputs changed")
    if sha(args.prior_c_archive) != PRIOR_C_SHA:
        raise ValueError("prior archive changed")
    authenticate_source(args.expected_commit)
    dump(out / "outcomes.json", {"plan_sha256": plan_sha, "outcomes": outcomes,
                                 "production_admission": False})
    if not all(item.get("pass", item.get("parsed_and_observed", False)) for item in outcomes):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

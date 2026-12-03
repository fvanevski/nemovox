"""Private, diagnostic-only capability plans, execution journal and summaries.

No model calls, production routing or assessment authority in this module.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
import inspect
import subprocess
import sys
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
import time

SCHEMA = "nemovox-capability-plan/v1"
DIRECTIONS = {"zh-en", "ja-en", "fr-en"}
SPLITS = {"exposed", "authored", "validation", "holdout"}
TASKS = {"direct", "contextual", "pairwise", "scalar_qe", "interpret",
         "evidence", "edit"}
CHOICES = {"A", "B", "equivalent", "both_bad", "ambiguous", "abstain"}
ERRORS = {"omission", "addition", "agency", "polarity", "number", "condition",
          "modality", "reference", "chronology", "dialect", "idiom", "pragmatics",
          "discourse", "naturalness", "other"}
METRICS = ("input_tokens", "output_tokens", "thinking_tokens", "cache_tokens",
           "wall_s", "load_s", "infer_s", "release_s", "peak_alloc_mib",
           "peak_resident_mib", "ttft_s", "jit_s", "draft_acceptance")
TERMINAL = {"succeeded", "failed", "interrupted", "ineligible"}
PHASE_SPLITS = {"development": {"authored", "exposed"},
                "validation": {"validation"}, "holdout": {"holdout"}}
ASSESSMENT_STATUS = {"adequate", "material_error", "unknown"}


def require(ok, code):
    if not ok:
        raise ValueError(code)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def hexid(value, size=64):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{%d}" % size, value) is not None


def ident(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", value) is not None


def text(value):
    return isinstance(value, str) and bool(value.strip()) and len(value) <= 100000


def keys(obj, expected):
    require(isinstance(obj, dict) and set(obj) == set(expected.split()), "invalid_fields")


def unique(rows, field="id"):
    require(isinstance(rows, list), "invalid_rows")
    result = {}
    for row in rows:
        require(isinstance(row, dict) and ident(row.get(field)), "invalid_id")
        require(row[field] not in result, "duplicate_id")
        result[row[field]] = row
    return result


def private_root(path):
    path = Path(path).absolute()
    st = path.lstat()
    require(stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid()
            and not st.st_mode & 0o077 and path.resolve() == path, "private_root_required")
    return path


def private_file(path):
    path = Path(path).absolute()
    private_root(path.parent)
    st = path.lstat()
    require(stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid()
            and not st.st_mode & 0o077 and st.st_nlink == 1, "private_file_required")
    return path


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate_json_key")
        result[key] = value
    return result


def read_private(path):
    path = private_file(path)
    with path.open(encoding="utf-8") as f:
        return json.load(f, object_pairs_hook=_pairs,
                         parse_constant=lambda _: require(False, "nonfinite_json"))


def write_private(path, obj):
    path = Path(path)
    private_root(path.parent)
    payload = canonical(obj)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())


def allocation(rows, owners):
    require(isinstance(rows, list), "invalid_allocation")
    for row in rows:
        keys(row, "id english")
        require(text(row["english"]), "empty_allocation")
    require([row["id"] for row in rows] == owners, "owner_allocation_mismatch")


def validate(plan):
    require(isinstance(plan, dict), "invalid_plan")
    evaluation = plan.get("purpose") == "evaluation"
    keys(plan, "schema code_sha purpose blind_seed selection_sha256 parents specimens adapters work"
         + (" phase policy_sha256 context_catalog cohort_commitments" if evaluation else ""))
    require(plan["schema"] == SCHEMA and hexid(plan["code_sha"], 40), "plan_identity")
    if evaluation:
        require(plan["phase"] in PHASE_SPLITS and hexid(plan["policy_sha256"]), "evaluation_phase")
    require(plan["purpose"] in {"preflight", "evaluation"} and hexid(plan["blind_seed"])
            and hexid(plan["selection_sha256"]), "plan_policy")
    parents = unique(plan["parents"])
    media, recording = {}, {}
    for parent in parents.values():
        keys(parent, "id media_sha256 recording_sha256 split clearance_sha256")
        split = parent["split"]
        require(split in SPLITS, "invalid_split")
        for field, seen in (("media_sha256", media), ("recording_sha256", recording)):
            value = parent[field]
            require(hexid(value), "parent_identity_required")
            require(value not in seen, "duplicate_parent_or_split_leakage")
            seen[value] = split
        if split in {"validation", "holdout"}:
            require(hexid(parent["clearance_sha256"]), "exposure_clearance_required")
        else:
            require(parent["clearance_sha256"] is None, "unexpected_clearance")
    specimens = unique(plan["specimens"])
    owner_keys = set()
    for spec in specimens.values():
        keys(spec, "id parent direction source_status source_authority_sha256 owners")
        require(spec["parent"] in parents and spec["direction"] in DIRECTIONS, "specimen_identity")
        require(spec["source_status"] in {"qualified", "unknown", "authored"}, "source_status")
        split = parents[spec["parent"]]["split"]
        if evaluation:
            require(split in PHASE_SPLITS[plan["phase"]], "specimen_phase_mismatch")
        require((spec["source_status"] == "authored") == (split == "authored"), "authored_split")
        require((hexid(spec["source_authority_sha256"]) if spec["source_status"] == "qualified"
                 else spec["source_authority_sha256"] is None), "source_authority")
        owners = unique(spec["owners"])
        require(0 < len(owners) <= 32, "owner_count")
        for owner in owners.values():
            keys(owner, "id source")
            require(text(owner["source"]), "source_text")
            k = (spec["parent"], owner["id"])
            require(k not in owner_keys, "duplicate_owner")
            owner_keys.add(k)
    if evaluation:
        commitments = plan["cohort_commitments"]
        keys(commitments, "development validation holdout")
        require(all(value is None or hexid(value) for value in commitments.values()),
                "cohort_commitment_shape")
        require(commitments[plan["phase"]] == cohort_sha256(plan), "cohort_commitment_mismatch")
        if plan["phase"] in {"validation", "holdout"}:
            require(hexid(commitments["validation"]) and hexid(commitments["holdout"]),
                    "natural_cohort_commitments_required")
    # Target-bearing few-shot examples are independently admitted development
    # material, never natural validation/holdout references. Other context
    # types require their own prospective native contract, not this loophole.
    catalog = {}
    if evaluation:
        catalog = unique(plan["context_catalog"])
        seen_context = set()
        target_source_hashes = {digest(o["source"]) for s in specimens.values() for o in s["owners"]}
        for ex in catalog.values():
            keys(ex, "id parent owner direction source_sha256 target_sha256 authority_sha256")
            require(ex["parent"] in parents and parents[ex["parent"]]["split"] in
                    PHASE_SPLITS["development"], "context_split_provenance")
            require(ident(ex["owner"]) and ex["direction"] in DIRECTIONS and
                    all(hexid(ex[k]) for k in ("source_sha256", "target_sha256", "authority_sha256")),
                    "context_catalog_identity")
            identity = (ex["parent"], ex["owner"])
            require(identity not in seen_context and identity not in owner_keys
                    and ex["source_sha256"] not in target_source_hashes, "context_reference_leakage")
            seen_context.add(identity)
    adapters = unique(plan["adapters"])
    for adapter in adapters.values():
        keys(adapter, "id tasks identity settings")
        require(isinstance(adapter["tasks"], list) and adapter["tasks"]
                and len(set(adapter["tasks"])) == len(adapter["tasks"])
                and set(adapter["tasks"]) <= TASKS, "adapter_tasks")
        require(isinstance(adapter["identity"], dict) and adapter["identity"]
                and isinstance(adapter["settings"], dict), "adapter_identity")
        # Identity/settings are private, but must never contain credentials.
        def clean(obj):
            if isinstance(obj, dict):
                for key, value in obj.items():
                    require(key.lower() not in {"api_key", "authorization", "password", "secret",
                                                "access_token", "token", "credential"}, "secret_field")
                    clean(value)
            elif isinstance(obj, list):
                for value in obj:
                    clean(value)
        clean(adapter)
    work = unique(plan["work"])
    seen = set()
    require(bool(work), "empty_plan")
    for row in work.values():
        keys(row, "id specimen adapter task repeat input")
        require(row["specimen"] in specimens and row["adapter"] in adapters
                and row["task"] in adapters[row["adapter"]]["tasks"], "unsupported_task")
        require(type(row["repeat"]) is int and 0 <= row["repeat"] <= 9, "repeat")
        spec = specimens[row["specimen"]]
        split = parents[spec["parent"]]["split"]
        require(plan["purpose"] != "preflight" or split == "authored", "preflight_not_authored")
        task, inp = row["task"], row["input"]
        owners = list(unique(spec["owners"]))
        if task == "direct":
            keys(inp, "")
        elif task == "contextual":
            keys(inp, "examples")
            examples = unique(inp["examples"])
            require(0 < len(examples) <= 4, "context_count")
            for ex in examples.values():
                keys(ex, "id source target authority_sha256")
                require(text(ex["source"]) and text(ex["target"]) and hexid(ex["authority_sha256"]),
                        "context_authority")
                require(ex["id"] not in owners and ex["source"] not in
                        [o["source"] for o in spec["owners"]], "context_reference_leakage")
                if evaluation:
                    admitted = catalog.get(ex["id"])
                    require(admitted is not None and admitted["direction"] == spec["direction"]
                            and admitted["parent"] != spec["parent"]
                            and admitted["source_sha256"] == digest(ex["source"])
                            and admitted["target_sha256"] == digest(ex["target"])
                            and admitted["authority_sha256"] == ex["authority_sha256"],
                            "context_provenance_mismatch")
        elif task == "pairwise":
            keys(inp, "alternatives")
            alternatives = unique(inp["alternatives"])
            require(len(alternatives) == 2, "two_alternatives")
            for alt in alternatives.values():
                keys(alt, "id allocation")
                require(alt["id"] not in CHOICES, "reserved_option_id")
                allocation(alt["allocation"], owners)
        elif task in {"scalar_qe", "edit"}:
            keys(inp, "hypothesis")
            allocation(inp["hypothesis"], owners)
        elif task == "evidence":
            keys(inp, "observation")
            require(text(inp["observation"]), "observation_required")
        else:
            keys(inp, "")
        # Alternative ordering is not a different opportunity; option
        # counterbalancing is controlled only by the declared repeat.
        normalized = ({"alternatives": sorted(inp["alternatives"], key=lambda x: x["id"])}
                      if task == "pairwise" else inp)
        k = (row["specimen"], row["adapter"], task, row["repeat"], digest(normalized))
        require(k not in seen, "duplicate_work")
        seen.add(k)
    return plan


def configuration_sha256(plan):
    """Frozen model/configuration/policy identity; no holdout source or labels."""
    return digest({"code_sha": plan["code_sha"], "policy_sha256": plan["policy_sha256"],
                   "blind_seed": plan["blind_seed"],
                   "adapters": sorted(plan["adapters"], key=lambda a: a["id"])})


def cohort_sha256(plan):
    """Commit exact qualified source/owner specimens without exposing other phases."""
    return digest(sorted(plan["specimens"], key=lambda s: s["id"]))


def registry_sha256(plan):
    return digest({"parents": sorted(plan["parents"], key=lambda p: p["id"]),
                   "context_catalog": sorted(plan["context_catalog"], key=lambda e: e["id"]),
                   "cohort_commitments": plan["cohort_commitments"]})


def verify_admission(plan, expected, admission, approved_sha256):
    """The digest is supplied by Central from a separate approved record.

    A matching digest proves binding, not the reviewer's identity or actual
    independence. The external authorization and private source/clearance
    documents must be adjudicated before the digest is supplied to execution.
    """
    require(hexid(approved_sha256) and isinstance(admission, dict)
            and digest(admission) == approved_sha256, "evaluation_admission_required")
    keys(admission, "phase plan_sha256 selection_sha256 registry_sha256 configuration_sha256 "
         "validation_plan_sha256 validation_review_sha256 validation_configuration_sha256 "
         "validation_selection_sha256 validation_registry_sha256")
    require(admission["phase"] == plan["phase"] and admission["plan_sha256"] == expected
            and admission["selection_sha256"] == plan["selection_sha256"]
            and admission["registry_sha256"] == registry_sha256(plan)
            and admission["configuration_sha256"] == configuration_sha256(plan),
            "evaluation_admission_mismatch")
    prior = ("validation_plan_sha256", "validation_review_sha256",
             "validation_configuration_sha256", "validation_selection_sha256",
             "validation_registry_sha256")
    if plan["phase"] == "holdout":
        require(all(hexid(admission[k]) for k in prior)
                and admission["validation_plan_sha256"] != expected
                and admission["validation_configuration_sha256"] == admission["configuration_sha256"]
                and admission["validation_selection_sha256"] == admission["selection_sha256"]
                and admission["validation_registry_sha256"] == admission["registry_sha256"],
                "holdout_validation_freeze_mismatch")
    else:
        require(all(admission[k] is None for k in prior), "unexpected_validation_release")


def verify_git_source(root, expected, paths):
    """Authenticate actual tracked bytes and exact checkout identity."""
    root = Path(root).resolve(strict=True)
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    try:
        require(Path(git("rev-parse", "--show-toplevel")).resolve() == root
                and git("rev-parse", "HEAD") == expected, "execution_head_mismatch")
        require(not git("status", "--porcelain=v1", "--untracked-files=no")
                and not git("status", "--porcelain=v1", "--untracked-files=all", "--", "src", "scripts"),
                "execution_source_dirty")
        for path in paths:
            path = Path(path).absolute()
            require(path.resolve(strict=True) == path and path.is_file()
                    and path.is_relative_to(root), "execution_source_path")
            relative = path.relative_to(root).as_posix()
            require(git("hash-object", "--no-filters", str(path)) ==
                    git("rev-parse", "--verify", "HEAD:" + relative), "execution_source_blob")
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError("execution_source_unverified") from exc


def verify_execution_source(plan, adapters):
    root = Path(__file__).resolve().parents[1]
    paths = {Path(__file__).absolute()}
    for adapter in adapters.values():
        paths.add(Path(inspect.getfile(type(adapter))).absolute())
        paths.add(Path(inspect.getfile(adapter.execute)).absolute())
    # Include already imported project modules, catching wrong-worktree imports
    # rather than trusting the path of the CLI alone.
    for name, module in list(sys.modules.items()):
        if name == "scripts" or name.startswith("scripts.") or name == "nvidia_transcribe" or name.startswith("nvidia_transcribe."):
            location = getattr(module, "__file__", None)
            if location:
                paths.add(Path(location).absolute())
    verify_git_source(root, plan["code_sha"], sorted(paths))


def request_for(plan, row):
    spec = next(x for x in plan["specimens"] if x["id"] == row["specimen"])
    inp = row["input"]
    request = {"task": row["task"], "direction": spec["direction"], "owners": spec["owners"]}
    mapping = None
    if row["task"] == "pairwise":
        # Independent of candidate/adapter; repeats counterbalance the same item.
        ordered = sorted(inp["alternatives"], key=lambda a: a["id"])
        bit = int(digest([plan["blind_seed"], spec["id"], [a["id"] for a in ordered]])[-1], 16) % 2
        if (bit + row["repeat"]) % 2:
            ordered.reverse()
        mapping = {label: alt["id"] for label, alt in zip(("A", "B"), ordered)}
        request["options"] = {label: alt["allocation"] for label, alt in zip(("A", "B"), ordered)}
    elif row["task"] == "contextual":
        request["examples"] = [{k: ex[k] for k in ("id", "source", "target")}
                               for ex in inp["examples"]]
    else:
        request.update(inp)
    return request, mapping


def validate_result(request, result):
    owners = [x["id"] for x in request["owners"]]
    task = request["task"]
    if task in {"direct", "contextual"}:
        # Native joint generation is a proposal for the entire unit, NOT an
        # invented per-occurrence allocation. Allocation is a separate task.
        keys(result, "owners text")
        require(result["owners"] == owners and text(result["text"]), "generation_binding")
    elif task == "pairwise":
        keys(result, "owners choice")
        require(result["owners"] == owners and result["choice"] in CHOICES, "choice_binding")
    elif task == "scalar_qe":
        keys(result, "owners score direction")
        score = result["score"]
        require(result["owners"] == owners and result["direction"] in {"higher_better", "lower_better"}
                and (score is None or type(score) in (int, float) and math.isfinite(score)),
                "scalar_binding")
    elif task == "edit":
        keys(result, "allocation")
        allocation(result["allocation"], owners)
    else:
        keys(result, "owners assessment")
        require(result["owners"] == owners and text(result["assessment"]), "assessment_binding")


def validate_receipt(request, receipt):
    keys(receipt, "result response response_boundary metrics observed")
    require(receipt["response_boundary"] in {"native_parsed", "normalized", "mock"}
            and isinstance(receipt["response"], dict) and bool(receipt["response"])
            and isinstance(receipt["observed"], dict) and bool(receipt["observed"]), "receipt_required")
    keys(receipt["metrics"], " ".join(METRICS))
    for value in receipt["metrics"].values():
        require(value is None or type(value) in (int, float) and math.isfinite(value) and value >= 0,
                "invalid_metric")
    validate_result(request, receipt["result"])
    canonical(receipt)


@contextmanager
def journal(root, plan, expected, *, admission_sha256=None):
    root = private_root(root)
    validate(plan)
    require(hexid(expected) and digest(plan) == expected, "plan_digest_mismatch")
    require((hexid(admission_sha256) if plan["purpose"] == "evaluation"
             else admission_sha256 is None), "journal_admission_required")
    old_umask = os.umask(0o077)
    fd = None
    db = None
    try:
        fd = os.open(root / "run.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        st = os.fstat(fd)
        require(stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid()
                and not st.st_mode & 0o077 and st.st_nlink == 1, "journal_lock_permissions")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / "journal.sqlite"
        if path.exists() or path.is_symlink():
            private_file(path)
        for suffix in ("-journal", "-wal", "-shm"):
            side = Path(str(path) + suffix)
            if side.exists() or side.is_symlink():
                private_file(side)
        db = sqlite3.connect(path)
        db.execute("PRAGMA synchronous=FULL")
        db.execute("CREATE TABLE IF NOT EXISTS meta (plan TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS work (id TEXT PRIMARY KEY, state TEXT NOT NULL, receipt TEXT)")
        if plan["purpose"] == "evaluation":
            db.execute("CREATE TABLE IF NOT EXISTS admission (sha256 TEXT NOT NULL)")
        with db:
            rows = db.execute("SELECT plan FROM meta").fetchall()
            if not rows:
                require(db.execute("SELECT count(*) FROM work").fetchone()[0] == 0, "orphan_journal")
                db.execute("INSERT INTO meta VALUES (?)", (expected,))
                if plan["purpose"] == "evaluation":
                    require(not db.execute("SELECT sha256 FROM admission").fetchall(),
                            "orphan_admission")
                    db.execute("INSERT INTO admission VALUES (?)", (admission_sha256,))
                db.executemany("INSERT INTO work VALUES (?, 'pending', NULL)",
                               [(r["id"],) for r in plan["work"]])
            else:
                require(rows == [(expected,)], "journal_plan_mismatch")
            if plan["purpose"] == "evaluation":
                require(db.execute("SELECT sha256 FROM admission").fetchall() == [(admission_sha256,)],
                        "journal_admission_mismatch")
            actual = db.execute("SELECT id,state,receipt FROM work").fetchall()
            require({r[0] for r in actual} == {r["id"] for r in plan["work"]}, "journal_work_mismatch")
            for row_id, state, receipt in actual:
                require(state in TERMINAL | {"pending", "running"}, "journal_state")
                require((receipt is not None) == (state in TERMINAL), "journal_receipt_missing")
                if receipt is not None:
                    obj = json.loads(receipt)
                    require(obj["id"] == row_id and obj["plan_sha256"] == expected
                            and obj["state"] == state
                            and obj["receipt_sha256"] == digest({k:v for k,v in obj.items()
                                                                 if k != "receipt_sha256"}),
                            "journal_receipt_identity")
            # A crash never authorizes replay of uncertain work.
            for row_id, state, _ in actual:
                if state == "running":
                    finish(db, expected, row_id, "interrupted", {"reason": "prior_running"})
        yield db
    finally:
        if db is not None:
            db.close()
        if fd is not None:
            os.close(fd)
        os.umask(old_umask)


def finish(db, plan_sha, row_id, state, detail):
    obj = {"id": row_id, "plan_sha256": plan_sha, "state": state, "detail": detail}
    obj["receipt_sha256"] = digest(obj)
    db.execute("UPDATE work SET state=?, receipt=? WHERE id=?",
               (state, canonical(obj).decode(), row_id))


def run(plan, expected, root, adapters, *, admission=None, admission_sha256=None):
    """Adapter interface: identity/settings + execute([(id, request), ...]) -> receipts.
    One admitted batch per adapter; no retry of an attempted batch.
    """
    validate(plan)
    require(hexid(expected) and digest(plan) == expected, "plan_digest_mismatch")
    if plan["purpose"] == "evaluation":
        verify_admission(plan, expected, admission, admission_sha256)
        verify_execution_source(plan, adapters)
    else:
        require(admission is None and admission_sha256 is None, "unexpected_evaluation_admission")
    specs = {x["id"]: x for x in plan["specimens"]}
    with journal(root, plan, expected, admission_sha256=admission_sha256) as db:
        pending = {r[0] for r in db.execute("SELECT id FROM work WHERE state='pending'")}
        for config in plan["adapters"]:
            rows = [r for r in plan["work"] if r["adapter"] == config["id"] and r["id"] in pending]
            if not rows:
                continue
            adapter = adapters.get(config["id"])
            require(adapter is not None and adapter.identity == config["identity"]
                    and adapter.settings == config["settings"], "adapter_identity_mismatch")
            eligible = []
            with db:
                for row in rows:
                    if specs[row["specimen"]]["source_status"] == "unknown":
                        finish(db, expected, row["id"], "ineligible", {"reason": "unknown_source"})
                    else:
                        eligible.append(row)
                        db.execute("UPDATE work SET state='running' WHERE id=?", (row["id"],))
            if not eligible:
                continue
            requests = {row["id"]: request_for(plan, row) for row in eligible}
            t0 = time.monotonic()
            try:
                receipts = adapter.execute([(rid, deepcopy(req)) for rid, (req, _) in requests.items()])
                require(isinstance(receipts, dict) and set(receipts) == set(requests),
                        "batch_receipt_coverage")
            except Exception as exc:
                # Never echo raw errors (may contain private inputs/credentials).
                with db:
                    for row in eligible:
                        finish(db, expected, row["id"], "failed",
                               {"reason": type(exc).__name__, "batch_wall_s": time.monotonic()-t0,
                                "adapter_sha256": digest(config),
                                "request_sha256": digest(requests[row["id"]][0])})
                # A batch may have failed during lifecycle release. Do not
                # admit another adapter until the operator verifies recovery.
                break
            with db:
                for rid, (req, mapping) in requests.items():
                    receipt = receipts[rid]
                    try:
                        validate_receipt(req, receipt)
                        require(plan["purpose"] == "preflight" or receipt["response_boundary"] != "mock",
                                "mock_not_evaluation")
                        detail = {"adapter_sha256": digest(config), "request": req,
                                  "request_sha256": digest(req), "option_mapping": mapping,
                                  "receipt": receipt, "response_sha256": digest(receipt["response"])}
                        finish(db, expected, rid, "succeeded", detail)
                    except (ValueError, TypeError, KeyError) as exc:
                        # Retain malformed parsed response privately if JSON-safe.
                        try:
                            canonical(receipt)
                        except (ValueError, TypeError):
                            receipt = None
                        finish(db, expected, rid, "failed",
                               {"reason": type(exc).__name__, "request_sha256": digest(req),
                                "private_invalid_receipt": receipt})
        return summarize(db, plan)


def summarize(db, plan):
    specs = {x["id"]: x for x in plan["specimens"]}
    parents = {x["id"]: x for x in plan["parents"]}
    rows = {x["id"]: x for x in plan["work"]}
    groups = defaultdict(lambda: {"states": defaultdict(int), "owners": 0,
                                  "metrics": defaultdict(list)})
    for rid, state, receipt in db.execute("SELECT id,state,receipt FROM work"):
        row = rows[rid]
        spec = specs[row["specimen"]]
        group = groups[(row["adapter"], row["task"], spec["direction"], parents[spec["parent"]]["split"])]
        group["states"][state] += 1
        group["owners"] += len(spec["owners"])
        if state == "succeeded":
            metrics = json.loads(receipt)["detail"]["receipt"]["metrics"]
            for name, value in metrics.items():
                if value is not None:
                    group["metrics"][name].append(value)
    result = []
    for (adapter, task, direction, split), group in sorted(groups.items()):
        successes = group["states"].get("succeeded", 0)
        measures = {}
        for name in METRICS:
            vals = group["metrics"][name]
            measures[name] = {"n": len(vals), "missing": successes-len(vals),
                              "mean": sum(vals)/len(vals) if vals else None}
        result.append({"adapter": adapter, "task": task, "direction": direction, "split": split,
                       "states": dict(group["states"]), "planned_owner_occurrences": group["owners"],
                       "metrics": measures})
    return {"plan_sha256": digest(plan), "purpose": plan["purpose"], "groups": result,
            "matched_cost": matched_cost(db, plan), "semantic_outcomes": "NOT_ASSESSED"}


def matched_cost(db, plan):
    """Compare only identical frozen task inputs/repeats, never unmatched means."""
    from itertools import combinations

    specs = {s["id"]: s for s in plan["specimens"]}
    parents = {p["id"]: p for p in plan["parents"]}
    states = {rid: (state, json.loads(receipt) if receipt else None)
              for rid, state, receipt in db.execute("SELECT id,state,receipt FROM work")}
    blocks = defaultdict(dict)
    for row in plan["work"]:
        request, _ = request_for(plan, row)
        key = (row["specimen"], row["task"], row["repeat"], digest(request))
        require(row["adapter"] not in blocks[key], "duplicate_matched_opportunity")
        blocks[key][row["adapter"]] = states[row["id"]]
    groups = defaultdict(lambda: {"matched": 0, "both_succeeded": 0,
                                  "state_pairs": defaultdict(int), "deltas": defaultdict(list)})
    for (sid, task, repeat, _), block in blocks.items():
        spec = specs[sid]
        for left, right in combinations(sorted(block), 2):
            group = groups[(left, right, task, spec["direction"], parents[spec["parent"]]["split"])]
            ls, lr = block[left]
            rs, rr = block[right]
            group["matched"] += 1
            group["state_pairs"][ls + "/" + rs] += 1
            if ls != "succeeded" or rs != "succeeded":
                continue
            group["both_succeeded"] += 1
            lm = lr["detail"]["receipt"]["metrics"]
            rm = rr["detail"]["receipt"]["metrics"]
            for name in METRICS:
                if lm[name] is not None and rm[name] is not None:
                    group["deltas"][name].append(rm[name] - lm[name])
    return [{"left": k[0], "right": k[1], "task": k[2], "direction": k[3], "split": k[4],
             "matched": g["matched"], "both_succeeded": g["both_succeeded"],
             "state_pairs": dict(g["state_pairs"]),
             "right_minus_left": {name: {"n": len(vals), "mean": sum(vals)/len(vals) if vals else None}
                                  for name in METRICS for vals in [g["deltas"][name]]}}
            for k,g in sorted(groups.items())]


def assessment_summary(plan, expected, records, terminal_receipts):
    """Separate atomic comparisons, passage assessments and owner coverage.

    A missing terminal receipt is unrecorded, not assumed pending or failed.
    Repetitions are observations, not additional independent owners/units.
    """
    validate(plan)
    require(digest(plan) == expected and plan["purpose"] == "evaluation", "assessment_plan")
    keys(records, "plan_sha256 assessments passages decisions")
    require(records["plan_sha256"] == expected, "assessment_plan")
    rows = {x["id"]: x for x in plan["work"]}
    specs = {x["id"]: x for x in plan["specimens"]}
    parents = {x["id"]: x for x in plan["parents"]}
    configs = {x["id"]: x for x in plan["adapters"]}
    require(isinstance(terminal_receipts, dict) and set(terminal_receipts) <= set(rows),
            "assessment_receipt_coverage")
    groups = defaultdict(lambda: {"counts": defaultdict(int), "owners": set(), "units": set()})
    work_groups, successes = {}, {}
    for rid, row in rows.items():
        spec = specs[row["specimen"]]
        key = (row["adapter"], row["task"], spec["direction"], parents[spec["parent"]]["split"])
        group = groups[key]
        work_groups[rid] = group["counts"]
        counts = group["counts"]
        owners = [o["id"] for o in spec["owners"]]
        group["owners"].update((spec["parent"], owner) for owner in owners)
        normalized = ({"alternatives": sorted(row["input"]["alternatives"], key=lambda a: a["id"])}
                      if row["task"] == "pairwise" else row["input"])
        group["units"].add((spec["id"], digest(normalized)))
        counts["planned_work"] += 1
        counts["planned_owner_observations"] += len(owners)
        counts["planned_atomic_decisions" if row["task"] == "pairwise" else "planned_passages"] += 1
        receipt = terminal_receipts.get(rid)
        state = "unrecorded"
        if receipt is not None:
            keys(receipt, "id plan_sha256 state detail receipt_sha256")
            state = receipt["state"]
            require(state in TERMINAL and receipt["plan_sha256"] == expected and receipt["id"] == rid
                    and receipt["receipt_sha256"] == digest({k: v for k, v in receipt.items()
                                                             if k != "receipt_sha256"}),
                    "assessment_receipt")
        counts["work_" + state] += 1
        counts["owner_observations_" + state] += len(owners)
        if state != "succeeded":
            continue
        require(spec["source_status"] != "unknown", "assessment_unknown_source")
        req, mapping = request_for(plan, row)
        detail = receipt["detail"]
        keys(detail, "adapter_sha256 request request_sha256 option_mapping receipt response_sha256")
        require(detail["adapter_sha256"] == digest(configs[row["adapter"]])
                and detail["request"] == req and detail["request_sha256"] == digest(req)
                and detail["option_mapping"] == mapping, "assessment_request_binding")
        validate_receipt(req, detail["receipt"])
        require(detail["receipt"]["response_boundary"] != "mock"
                and detail["response_sha256"] == digest(detail["receipt"]["response"]),
                "assessment_response_binding")
        successes[rid] = receipt
        if row["task"] == "pairwise":
            counts["eligible_atomic_decisions"] += 1
            counts["missing_atomic_decisions"] += 1
            choice = detail["receipt"]["result"]["choice"]
            counts["observed_choice_" + (choice if choice not in {"A", "B"} else "option")] += 1
        else:
            counts["eligible_owner_assessments"] += len(owners)
            counts["missing_owner_assessments"] += len(owners)
            counts["eligible_passages"] += 1
            counts["missing_passages"] += 1

    def bound(item):
        rid = item["work_id"]
        require(rid in successes and item["receipt_sha256"] == successes[rid]["receipt_sha256"]
                and hexid(item["authority_sha256"]), "assessment_receipt")
        return rid, rows[rid], work_groups[rid]

    def status(item, counts, prefix):
        require(item["status"] in ASSESSMENT_STATUS and isinstance(item["errors"], list)
                and len(set(item["errors"])) == len(item["errors"]) and set(item["errors"]) <= ERRORS
                and bool(item["errors"]) == (item["status"] == "material_error"), "assessment_status")
        counts[prefix + "_" + item["status"]] += 1
        for error in item["errors"]:
            counts[prefix + "_error_" + error] += 1

    seen_owners, seen_passages, seen_decisions = set(), set(), set()
    for name in ("assessments", "passages", "decisions"):
        require(isinstance(records[name], list), "assessment_rows")
    for item in records["assessments"]:
        keys(item, "work_id owner receipt_sha256 authority_sha256 status errors")
        rid, row, counts = bound(item)
        require(row["task"] != "pairwise" and item["owner"] in
                [o["id"] for o in specs[row["specimen"]]["owners"]], "assessment_owner")
        key = (rid, item["owner"])
        require(key not in seen_owners, "duplicate_assessment")
        seen_owners.add(key)
        status(item, counts, "owner")
        counts["assessed_owners"] += 1
        counts["missing_owner_assessments"] -= 1
    for item in records["passages"]:
        keys(item, "work_id receipt_sha256 authority_sha256 status errors")
        rid, row, counts = bound(item)
        require(row["task"] != "pairwise" and rid not in seen_passages, "duplicate_or_invalid_passage")
        seen_passages.add(rid)
        status(item, counts, "passage")
        counts["assessed_passages"] += 1
        counts["missing_passages"] -= 1
    for item in records["decisions"]:
        keys(item, "work_id receipt_sha256 authority_sha256 option_assessment_sha256 preference")
        rid, row, counts = bound(item)
        require(row["task"] == "pairwise" and rid not in seen_decisions
                and hexid(item["option_assessment_sha256"]), "duplicate_or_invalid_decision")
        seen_decisions.add(rid)
        detail = successes[rid]["detail"]
        mapping = detail["option_mapping"]
        pref = item["preference"]
        require(pref in set(mapping.values()) | (CHOICES - {"A", "B"}) | {None},
                "preference_binding")
        choice = detail["receipt"]["result"]["choice"]
        actual = mapping.get(choice, choice)
        counts["assessed_atomic_decisions"] += 1
        counts["missing_atomic_decisions"] -= 1
        counts["preference_unknown" if pref is None else
               "preference_correct" if pref == actual else "preference_incorrect"] += 1
        if pref is not None:
            category = "decisive" if pref in mapping.values() else pref
            counts["expected_" + category] += 1
            if pref == "both_bad" and actual in mapping.values():
                counts["false_accept_both_bad"] += 1
            if pref in mapping.values() and actual != pref:
                counts["missed_decisive_preference"] += 1

    # Explicit zero coverage and absence categories, including groups with no
    # submitted assessments; never silently shrink the denominator.
    common = ("assessed_owners", "eligible_owner_assessments", "missing_owner_assessments",
              "owner_adequate", "owner_material_error", "owner_unknown",
              "eligible_passages", "assessed_passages", "missing_passages",
              "passage_adequate", "passage_material_error", "passage_unknown",
              "eligible_atomic_decisions", "assessed_atomic_decisions", "missing_atomic_decisions",
              "preference_correct", "preference_incorrect", "preference_unknown")
    result = []
    for k, g in sorted(groups.items()):
        counts = g["counts"]
        for field in common:
            counts.setdefault(field, 0)
        for state in TERMINAL | {"unrecorded"}:
            counts.setdefault("work_" + state, 0)
            counts.setdefault("owner_observations_" + state, 0)
        counts["distinct_planned_owners"] = len(g["owners"])
        counts["distinct_planned_units"] = len(g["units"])
        result.append({"adapter": k[0], "task": k[1], "direction": k[2], "split": k[3],
                       "counts": dict(counts)})
    return result

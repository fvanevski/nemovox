"""Private, diagnostic-only capability plans, execution journal and summaries.

No model calls, production routing or assessment authority in this module.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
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
    keys(plan, "schema code_sha purpose blind_seed selection_sha256 parents specimens adapters work")
    require(plan["schema"] == SCHEMA and hexid(plan["code_sha"], 40), "plan_identity")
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
        elif task == "pairwise":
            keys(inp, "alternatives")
            alternatives = unique(inp["alternatives"])
            require(len(alternatives) == 2, "two_alternatives")
            for alt in alternatives.values():
                keys(alt, "id allocation")
                allocation(alt["allocation"], owners)
        elif task in {"scalar_qe", "edit"}:
            keys(inp, "hypothesis")
            allocation(inp["hypothesis"], owners)
        elif task == "evidence":
            keys(inp, "observation")
            require(text(inp["observation"]), "observation_required")
        else:
            keys(inp, "")
        k = (row["specimen"], row["adapter"], task, row["repeat"], digest(inp))
        require(k not in seen, "duplicate_work")
        seen.add(k)
    return plan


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
def journal(root, plan, expected):
    root = private_root(root)
    validate(plan)
    require(hexid(expected) and digest(plan) == expected, "plan_digest_mismatch")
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
        with db:
            rows = db.execute("SELECT plan FROM meta").fetchall()
            if not rows:
                require(db.execute("SELECT count(*) FROM work").fetchone()[0] == 0, "orphan_journal")
                db.execute("INSERT INTO meta VALUES (?)", (expected,))
                db.executemany("INSERT INTO work VALUES (?, 'pending', NULL)",
                               [(r["id"],) for r in plan["work"]])
            else:
                require(rows == [(expected,)], "journal_plan_mismatch")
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


def run(plan, expected, root, adapters):
    """Adapter interface: identity/settings + execute([(id, request), ...]) -> receipts.
    One admitted batch per adapter; no retry of an attempted batch.
    """
    validate(plan)
    specs = {x["id"]: x for x in plan["specimens"]}
    with journal(root, plan, expected) as db:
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
                receipts = adapter.execute([(rid, req) for rid, (req, _) in requests.items()])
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
    """Independent worksheet aggregation; never called by model adapters.
    Each assessment binds exact terminal receipt and one owner. No scores from
    authored/exposed material are pooled with natural splits.
    """
    validate(plan)
    require(digest(plan) == expected and plan["purpose"] == "evaluation", "assessment_plan")
    keys(records, "plan_sha256 assessments")
    require(records["plan_sha256"] == expected, "assessment_plan")
    rows = {x["id"]: x for x in plan["work"]}
    specs = {x["id"]: x for x in plan["specimens"]}
    parents = {x["id"]: x for x in plan["parents"]}
    groups = defaultdict(lambda: defaultdict(int))
    seen = set()
    for item in records["assessments"]:
        keys(item, "work_id owner receipt_sha256 authority_sha256 status errors preference")
        rid = item["work_id"]
        require(rid in rows and rid in terminal_receipts, "assessment_work")
        receipt = terminal_receipts[rid]
        require(receipt["state"] == "succeeded" and receipt["plan_sha256"] == expected
                and receipt["id"] == rid and receipt["receipt_sha256"] == item["receipt_sha256"]
                and receipt["receipt_sha256"] == digest({k:v for k,v in receipt.items()
                                                         if k != "receipt_sha256"})
                and hexid(item["authority_sha256"]), "assessment_receipt")
        row = rows[rid]
        spec = specs[row["specimen"]]
        require(item["owner"] in [x["id"] for x in spec["owners"]], "assessment_owner")
        key = (rid, item["owner"])
        require(key not in seen, "duplicate_assessment")
        seen.add(key)
        require(item["status"] in {"adequate", "material_error", "unknown"}
                and isinstance(item["errors"], list) and set(item["errors"]) <= ERRORS
                and (bool(item["errors"]) == (item["status"] == "material_error")), "assessment_status")
        group = groups[(row["adapter"], row["task"], spec["direction"], parents[spec["parent"]]["split"])]
        group[item["status"]] += 1
        pref = item["preference"]
        if row["task"] == "pairwise":
            mapping = receipt["detail"]["option_mapping"]
            require(pref in set(mapping.values()) | (CHOICES - {"A", "B"}) | {None}, "preference_binding")
            choice = receipt["detail"]["receipt"]["result"]["choice"]
            actual = mapping.get(choice, choice)
            group["preference_unknown" if pref is None else
                  "preference_correct" if pref == actual else "preference_incorrect"] += 1
        else:
            require(pref is None, "unexpected_preference")
    return [{"adapter": k[0], "task": k[1], "direction": k[2], "split": k[3],
             "counts": dict(v)} for k,v in sorted(groups.items())]

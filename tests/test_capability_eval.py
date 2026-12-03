import copy
import json
import os
import sqlite3

import pytest

from scripts.capability_eval import (digest, journal, run, validate, request_for, write_private,
                                     read_private, assessment_summary)
from scripts.capability_adapters import metrics, asset_identity, verify_asset, file_sha
from scripts.capability_preflight import smoke_plan


@pytest.fixture
def plan():
    return smoke_plan("a"*40, {"identity": "riva"}, {"identity": "ninfer"})


@pytest.fixture
def root(tmp_path):
    tmp_path.chmod(0o700)
    return tmp_path


class Fake:
    def __init__(self, config, bad=False):
        self.identity = config["identity"]
        self.settings = config["settings"]
        self.calls = []
        self.bad = bad

    def execute(self, batch):
        self.calls.extend(rid for rid, _ in batch)
        out = {}
        for rid, req in batch:
            owners = [o["id"] for o in req["owners"]]
            result = ({"owners": owners, "choice": "A"} if req["task"] == "pairwise"
                      else {"owners": owners, "text": "example"})
            if self.bad:
                result["owners"] = owners[:-1]
            out[rid] = {"result": result, "response": {"observed": True}, "response_boundary": "mock",
                        "metrics": metrics(wall_s=1), "observed": {"route": "mock"}}
        return out


def adapters(plan, bad=False):
    return {a["id"]: Fake(a, bad) for a in plan["adapters"]}


def test_pending_only_and_unknown_metrics(plan, root):
    fake = adapters(plan)
    result = run(plan, digest(plan), root, fake)
    assert sum(g["states"]["succeeded"] for g in result["groups"]) == 4
    assert all(g["metrics"]["output_tokens"]["mean"] is None for g in result["groups"])
    assert result["semantic_outcomes"] == "NOT_ASSESSED"
    assert run(plan, digest(plan), root, fake) == result
    assert sum(len(a.calls) for a in fake.values()) == 4


def test_interrupted_not_replayed(plan, root):
    with journal(root, plan, digest(plan)) as db:
        with db:
            db.execute("UPDATE work SET state='running' WHERE id='riva-0'")
    fake = adapters(plan)
    result = run(plan, digest(plan), root, fake)
    assert "riva-0" not in fake["riva"].calls
    assert sum(g["states"].get("interrupted", 0) for g in result["groups"]) == 1


def test_malformed_allocation_is_terminal(plan, root):
    fake = adapters(plan, True)
    result = run(plan, digest(plan), root, fake)
    assert sum(g["states"]["failed"] for g in result["groups"]) == 4
    run(plan, digest(plan), root, fake)
    assert sum(len(a.calls) for a in fake.values()) == 4


def test_missing_receipt_and_wrong_identity(plan, root):
    fake = adapters(plan)
    fake["riva"].identity = {}
    with pytest.raises(ValueError, match="adapter_identity_mismatch"):
        run(plan, digest(plan), root, fake)
    fake = adapters(plan)
    fake["riva"].execute = lambda batch: {}
    result = run(plan, digest(plan), root, fake)
    assert sum(g["states"].get("failed", 0) for g in result["groups"]) == 3
    assert sum(g["states"].get("pending", 0) for g in result["groups"]) == 1
    assert not fake["ninfer"].calls


def test_frozen_digest_and_journal_mismatch(plan, root):
    fake = adapters(plan)
    with pytest.raises(ValueError, match="plan_digest_mismatch"):
        run(plan, "b"*64, root, fake)
    run(plan, digest(plan), root, fake)
    plan["blind_seed"] = "c"*64
    with pytest.raises(ValueError, match="journal_plan_mismatch"):
        run(plan, digest(plan), root, fake)


def test_blind_mapping_counterbalanced(plan):
    row = plan["work"][-1]
    req, mapping = request_for(plan, row)
    other, swapped = request_for(plan, {**row, "repeat": 1})
    assert mapping["A"] == swapped["B"]
    assert req["options"]["A"] == other["options"]["B"]
    assert "alternatives" not in req
    assert "option-x" not in json.dumps(req)


@pytest.mark.parametrize("field", ["media_sha256", "recording_sha256"])
def test_parent_leakage(plan, field):
    plan["parents"][1][field] = plan["parents"][0][field]
    with pytest.raises(ValueError, match="duplicate_parent"):
        validate(plan)


def test_reference_and_partial_option_rejected(plan):
    broken = copy.deepcopy(plan)
    broken["work"][1]["input"]["examples"][0]["source"] = broken["specimens"][1]["owners"][0]["source"]
    with pytest.raises(ValueError, match="context_reference"):
        validate(broken)
    plan["work"][-1]["input"]["alternatives"][0]["allocation"].pop()
    with pytest.raises(ValueError, match="owner_allocation"):
        validate(plan)


def test_unknown_natural_source_ineligible(plan, root, monkeypatch):
    import scripts.capability_eval as module
    plan = natural_plan(plan)
    plan["specimens"][0]["source_status"] = "unknown"
    plan["specimens"][0]["source_authority_sha256"] = None
    from scripts.capability_eval import cohort_sha256
    plan["cohort_commitments"]["validation"] = cohort_sha256(plan)
    fake = adapters(plan)
    monkeypatch.setattr(module, "verify_execution_source", lambda *_: None)
    record = approval(plan)
    result = run(plan, digest(plan), root, fake, admission=record, admission_sha256=digest(record))
    assert "riva-0" not in fake["riva"].calls
    assert sum(g["states"].get("ineligible", 0) for g in result["groups"]) == 1
    assert sum(g["states"].get("failed", 0) for g in result["groups"]) == 3  # mock not evaluation


def test_private_permissions_and_duplicate_keys(root):
    file = root / "private.json"
    write_private(file, {"a": 1})
    assert file.stat().st_mode & 0o777 == 0o600
    assert read_private(file) == {"a": 1}
    with pytest.raises(FileExistsError):
        write_private(file, {})
    file.write_text('{"a":1,"a":2}')
    with pytest.raises(ValueError, match="duplicate_json_key"):
        read_private(file)
    file.chmod(0o644)
    with pytest.raises(ValueError, match="private_file"):
        read_private(file)


def test_asset_stable_identity_and_mismatch(root):
    asset = root / "model"
    asset.mkdir()
    f = asset / "config.json"
    f.write_text("{}")
    row = {"path": "config.json", "size": 2, "sha256": file_sha(f), "mtime_ns": 1}
    inv = {"assets": {"x": {"asset_names": ["control"], "status": "content_hashed",
                             "resolved_path": str(asset), "files": [row]}}}
    identity = asset_identity(inv, "control")
    row["mtime_ns"] = 2
    assert asset_identity(inv, "control") == identity
    verify_asset(identity)
    f.write_text("[]")
    with pytest.raises(ValueError, match="asset_content_mismatch"):
        verify_asset(identity)


def test_secret_fields_and_unsupported_tasks(plan):
    p = copy.deepcopy(plan)
    p["adapters"][0]["identity"]["api_key"] = "secret"
    with pytest.raises(ValueError, match="secret_field"):
        validate(p)
    plan["work"][0]["task"] = "scalar_qe"
    with pytest.raises(ValueError, match="unsupported_task"):
        validate(plan)


def test_journal_tamper_missing_receipt(plan, root):
    run(plan, digest(plan), root, adapters(plan))
    with sqlite3.connect(root / "journal.sqlite") as db:
        db.execute("UPDATE work SET receipt=NULL WHERE id='riva-0'")
    with pytest.raises(ValueError, match="journal_receipt_missing"):
        run(plan, digest(plan), root, adapters(plan))


def test_assessment_no_preflight_scoring(plan):
    with pytest.raises(ValueError, match="assessment_plan"):
        assessment_summary(plan, digest(plan), {"plan_sha256": digest(plan), "assessments": []}, {})


def test_matched_cost_only_same_request(plan, root):
    twin = copy.deepcopy(plan["adapters"][0])
    twin["id"] = "riva-twin"
    plan["adapters"].append(twin)
    row = {**plan["work"][0], "id": "twin-0", "adapter": "riva-twin"}
    plan["work"].append(row)
    summary = run(plan, digest(plan), root, adapters(plan))
    pairs = summary["matched_cost"]
    assert len(pairs) == 1
    assert pairs[0]["matched"] == 1 and pairs[0]["both_succeeded"] == 1
    assert pairs[0]["right_minus_left"]["wall_s"] == {"n": 1, "mean": 0}
    assert pairs[0]["right_minus_left"]["output_tokens"] == {"n": 0, "mean": None}


def test_scalar_unknown_not_zero():
    from scripts.capability_eval import validate_result
    req = {"task": "scalar_qe", "owners": [{"id": "x", "source": "a"}]}
    validate_result(req, {"owners": ["x"], "score": None, "direction": "lower_better"})
    with pytest.raises(ValueError, match="scalar_binding"):
        validate_result(req, {"owners": ["x"], "score": float("nan"), "direction": "lower_better"})


def test_mocked_riva_native_worker_batch(plan, monkeypatch):
    import contextlib
    from types import SimpleNamespace
    import scripts.capability_adapters as module
    cfg = plan["adapters"][0]
    identity = {"artifact": {}, "runtime": {"test": True}, "worker_python_sha256": "a"*64}
    res = SimpleNamespace(worker_python="/worker", name="riva", checkpoint_path="/model")
    calls = []
    monkeypatch.setattr(module, "verify_asset", lambda _: None)
    monkeypatch.setattr(module, "worker_runtime", lambda _: identity["runtime"])
    monkeypatch.setattr(module, "file_sha", lambda _: "a"*64)
    monkeypatch.setattr(module, "gpu", lambda _: {"compute_capability": "12.0"})
    @contextlib.contextmanager
    def lease(**kwargs):
        calls.append("enter")
        try:
            yield
        finally:
            calls.append("exit")
    def worker(args, **kwargs):
        payload = json.loads(kwargs["input"])
        assert payload["device"] == "cuda:0" and payload["max_new_tokens"] == 128
        assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        return SimpleNamespace(stdout=json.dumps({
            "status": "ok", "device_used": "cuda:0", "dtype": "torch.bfloat16",
            "results": [{"utterance_id": item["utterance_id"], "translated_text": "sample",
                         "input_tokens": 12, "latency_s": 1,
                         "context_example_ids": [e["id"] for e in item["context_examples"]]}
                        for item in payload["items"]]}))
    monkeypatch.setattr(module.subprocess, "run", worker)
    batch = [(row["id"], request_for(plan, row)[0]) for row in plan["work"][:3]]
    adapter = module.RivaAdapter(res, identity, cfg["settings"], SimpleNamespace(worker=lease))
    results = adapter.execute(batch)
    assert calls == ["enter", "exit"] and list(results) == [rid for rid, _ in batch]
    assert results["riva-1"]["observed"]["native_request"]["context_examples"]
    assert results["riva-2"]["result"]["owners"] == ["owner-2", "owner-3"]
    assert results["riva-0"]["metrics"]["output_tokens"] is None
    def wrong_device(args, **kwargs):
        reply = worker(args, **kwargs)
        native = json.loads(reply.stdout)
        native["device_used"] = "cpu"
        return SimpleNamespace(stdout=json.dumps(native))
    monkeypatch.setattr(module.subprocess, "run", wrong_device)
    with pytest.raises(ValueError, match="riva_actual_runtime"):
        adapter.execute(batch)


def test_ninfer_busy_service_never_acquired(plan, monkeypatch):
    import scripts.capability_adapters as module
    from types import SimpleNamespace
    cfg = plan["adapters"][1]
    identity = {"artifact": {}, "unit": "unit", "binary_sha256": "a"*64,
                "argv_sha256": digest(["binary", "model"])}
    monkeypatch.setattr(module, "verify_asset", lambda _: None)
    monkeypatch.setattr(module, "file_sha", lambda _: "a"*64)
    monkeypatch.setattr(module, "unit_argv", lambda _: ["binary", "model"])
    monkeypatch.setattr(module, "_owned", lambda *_: True)
    monkeypatch.setattr(module, "_unit", lambda _: {"ActiveState": "active"})
    lifecycle = SimpleNamespace(endpoint=lambda _: pytest.fail("acquired busy service"))
    adapter = module.NInferAdapter(SimpleNamespace(), identity, cfg["settings"], lifecycle, "binary", "model")
    with pytest.raises(ValueError, match="busy_or_unowned_service"):
        adapter.execute([])


def natural_plan(plan, phase="validation"):
    """Synthetic natural-phase records only; no real corpus or authority claim."""
    p = copy.deepcopy(plan)
    p.update(purpose="evaluation", phase=phase, policy_sha256=digest("fixture policy"))
    for parent in p["parents"]:
        parent["split"] = phase
        parent["clearance_sha256"] = digest(parent["id"])
    for spec in p["specimens"]:
        spec["source_status"] = "qualified"
        spec["source_authority_sha256"] = digest(spec["id"])
    example = p["work"][1]["input"]["examples"][0]
    p["parents"].append({"id": "example-parent", "media_sha256": digest("example media"),
                         "recording_sha256": digest("example recording"), "split": "authored",
                         "clearance_sha256": None})
    p["context_catalog"] = [{"id": example["id"], "parent": "example-parent", "owner": "example-owner",
                             "direction": "ja-en", "source_sha256": digest(example["source"]),
                             "target_sha256": digest(example["target"]),
                             "authority_sha256": example["authority_sha256"]}]
    from scripts.capability_eval import cohort_sha256
    p["cohort_commitments"] = {"development": None, "validation": digest("fixture validation"),
                               "holdout": digest("fixture holdout")}
    p["cohort_commitments"][phase] = cohort_sha256(p)
    return validate(p)


def approval(plan):
    from scripts.capability_eval import configuration_sha256, registry_sha256
    cfg = configuration_sha256(plan)
    reg = registry_sha256(plan)
    holdout = plan["phase"] == "holdout"
    return {"phase": plan["phase"], "plan_sha256": digest(plan),
            "configuration_sha256": cfg, "selection_sha256": plan["selection_sha256"],
            "registry_sha256": reg,
            "validation_plan_sha256": digest("separate validation plan") if holdout else None,
            "validation_review_sha256": digest("independent validation review") if holdout else None,
            "validation_configuration_sha256": cfg if holdout else None,
            "validation_selection_sha256": plan["selection_sha256"] if holdout else None,
            "validation_registry_sha256": reg if holdout else None}


def test_phase_isolation_and_holdout_admission(plan, root, monkeypatch):
    import scripts.capability_eval as module
    p = natural_plan(plan, "holdout")
    mixed = copy.deepcopy(p)
    mixed["parents"][0]["split"] = "validation"
    with pytest.raises(ValueError, match="specimen_phase_mismatch"):
        validate(mixed)
    fake = adapters(p)
    monkeypatch.setattr(module, "verify_execution_source", lambda *_: None)
    with pytest.raises(ValueError, match="evaluation_admission_required"):
        run(p, digest(p), root, fake)
    record = approval(p)
    bad = {**record, "validation_configuration_sha256": digest("different model or settings")}
    with pytest.raises(ValueError, match="holdout_validation_freeze_mismatch"):
        run(p, digest(p), root, fake, admission=bad, admission_sha256=digest(bad))
    with pytest.raises(ValueError, match="evaluation_admission_required"):
        run(p, digest(p), root, fake, admission=record, admission_sha256=digest("unapproved"))
    assert not any(a.calls for a in fake.values())
    assert not (root / "journal.sqlite").exists()
    run(p, digest(p), root, fake, admission=record, admission_sha256=digest(record))
    assert sum(len(a.calls) for a in fake.values()) == 4


def test_context_catalog_rejects_holdout_and_payload_drift(plan):
    p = natural_plan(plan)
    bad = copy.deepcopy(p)
    bad["parents"][-1].update(split="holdout", clearance_sha256=digest("clearance"))
    with pytest.raises(ValueError, match="context_split_provenance"):
        validate(bad)
    bad = copy.deepcopy(p)
    bad["work"][1]["input"]["examples"][0]["target"] = "different target"
    with pytest.raises(ValueError, match="context_provenance_mismatch"):
        validate(bad)
    bad = copy.deepcopy(p)
    bad["context_catalog"][0]["source_sha256"] = digest(p["specimens"][0]["owners"][0]["source"])
    with pytest.raises(ValueError, match="context_reference_leakage"):
        validate(bad)
    bad = copy.deepcopy(p)
    bad["context_catalog"] = []
    with pytest.raises(ValueError, match="context_provenance_mismatch"):
        validate(bad)


def test_execution_gate_precedes_any_call_or_journal(plan, root, monkeypatch):
    import scripts.capability_eval as module
    p = natural_plan(plan)
    record = approval(p)
    fake = adapters(p)
    def reject(*_):
        raise ValueError("execution_head_mismatch")
    monkeypatch.setattr(module, "verify_execution_source", reject)
    with pytest.raises(ValueError, match="execution_head_mismatch"):
        run(p, digest(p), root, fake, admission=record, admission_sha256=digest(record))
    assert not any(a.calls for a in fake.values())
    assert not (root / "journal.sqlite").exists()


def test_exact_git_source_real_fixture(tmp_path):
    import subprocess
    from scripts.capability_eval import verify_git_source
    def git(*args):
        return subprocess.check_output(["git", "-C", str(tmp_path), *args],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    git("init", "-q")
    src = tmp_path / "scripts"
    src.mkdir()
    path = src / "example.py"
    path.write_text("x = 1\n")
    git("add", "scripts/example.py")
    git("-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
        "commit", "-qm", "fixture")
    head = git("rev-parse", "HEAD")
    verify_git_source(tmp_path, head, [path])
    with pytest.raises(ValueError, match="execution_head_mismatch"):
        verify_git_source(tmp_path, "0"*40, [path])
    path.write_text("x = 2\n")
    with pytest.raises(ValueError, match="execution_source_dirty"):
        verify_git_source(tmp_path, head, [path])
    path.write_text("x = 1\n")
    untracked = src / "untracked.py"
    untracked.write_text("x = 3\n")
    with pytest.raises(ValueError, match="execution_source_dirty"):
        verify_git_source(tmp_path, head, [path])
    untracked.unlink()
    outside = tmp_path.parent / "outside.py"
    outside.write_text("x = 4\n")
    with pytest.raises(ValueError, match="execution_source_path"):
        verify_git_source(tmp_path, head, [outside])


def test_resume_rejects_changed_approval(plan, root, monkeypatch):
    import scripts.capability_eval as module
    p = natural_plan(plan, "holdout")
    fake = adapters(p)
    monkeypatch.setattr(module, "verify_execution_source", lambda *_: None)
    record = approval(p)
    run(p, digest(p), root, fake, admission=record, admission_sha256=digest(record))
    changed = {**record, "validation_review_sha256": digest("different review")}
    with pytest.raises(ValueError, match="journal_admission_mismatch"):
        run(p, digest(p), root, fake, admission=changed, admission_sha256=digest(changed))
    assert sum(len(a.calls) for a in fake.values()) == 4


def successful_receipt(plan, row):
    req, mapping = request_for(plan, row)
    fake = Fake(next(a for a in plan["adapters"] if a["id"] == row["adapter"]))
    native = fake.execute([(row["id"], req)])[row["id"]]
    # Synthetic receipt shape to exercise assessment; never live evidence.
    native["response_boundary"] = "normalized"
    config = next(a for a in plan["adapters"] if a["id"] == row["adapter"])
    receipt = {"id": row["id"], "plan_sha256": digest(plan), "state": "succeeded",
               "detail": {"adapter_sha256": digest(config), "request": req,
                          "request_sha256": digest(req), "option_mapping": mapping,
                          "receipt": native, "response_sha256": digest(native["response"])}}
    receipt["receipt_sha256"] = digest(receipt)
    return receipt


def assessment_records(plan):
    return {"plan_sha256": digest(plan), "assessments": [], "passages": [], "decisions": []}


def test_assessment_coverage_and_atomic_choice(plan):
    p = natural_plan(plan)
    # Three different denominators: multi-owner generation, a single atomic
    # comparator choice, and unrecorded planned work.
    receipts = {r["id"]: successful_receipt(p, r) for r in p["work"] if r["id"] in {"riva-2", "ninfer-0"}}
    rec = assessment_records(p)
    summary = assessment_summary(p, digest(p), rec, receipts)
    by = {(g["adapter"], g["direction"]): g["counts"] for g in summary}
    assert by["riva", "fr-en"]["missing_owner_assessments"] == 2
    assert by["riva", "fr-en"]["missing_passages"] == 1
    assert by["ninfer", "fr-en"]["missing_atomic_decisions"] == 1
    assert by["riva", "zh-en"]["work_unrecorded"] == 1
    base = {"authority_sha256": digest("fixture authority")}
    riva = {**base, "work_id": "riva-2", "receipt_sha256": receipts["riva-2"]["receipt_sha256"]}
    rec["assessments"] = [{**riva, "owner": "owner-2", "status": "adequate", "errors": []}]
    rec["passages"] = [{**riva, "status": "material_error", "errors": ["omission"]}]
    decision = {**base, "work_id": "ninfer-0", "receipt_sha256": receipts["ninfer-0"]["receipt_sha256"],
                "option_assessment_sha256": digest("fixture independently assessed alternatives"),
                "preference": "both_bad"}
    rec["decisions"] = [decision]
    summary = assessment_summary(p, digest(p), rec, receipts)
    by = {(g["adapter"], g["direction"]): g["counts"] for g in summary}
    assert by["riva", "fr-en"]["assessed_owners"] == 1
    assert by["riva", "fr-en"]["missing_owner_assessments"] == 1
    assert by["riva", "fr-en"]["passage_material_error"] == 1
    assert by["ninfer", "fr-en"]["planned_owner_observations"] == 2
    assert by["ninfer", "fr-en"]["planned_atomic_decisions"] == 1
    assert by["ninfer", "fr-en"]["preference_incorrect"] == 1
    assert by["ninfer", "fr-en"]["false_accept_both_bad"] == 1
    rec["decisions"].append(decision)
    with pytest.raises(ValueError, match="duplicate_or_invalid_decision"):
        assessment_summary(p, digest(p), rec, receipts)


def test_assessment_receipt_rebinding_rejected(plan):
    p = natural_plan(plan)
    row = p["work"][-1]
    receipt = successful_receipt(p, row)
    receipt["detail"]["option_mapping"] = dict(reversed(list(receipt["detail"]["option_mapping"].items())))
    # Reversal of insertion order alone is not a different mapping.
    receipt["detail"]["option_mapping"] = {"A": receipt["detail"]["option_mapping"]["B"],
                                          "B": receipt["detail"]["option_mapping"]["A"]}
    receipt["receipt_sha256"] = digest({k:v for k,v in receipt.items() if k != "receipt_sha256"})
    with pytest.raises(ValueError, match="assessment_request_binding"):
        assessment_summary(p, digest(p), assessment_records(p), {row["id"]: receipt})


def test_assessment_repeat_not_independent_owner_count(plan):
    p = natural_plan(plan)
    repeat = {**p["work"][-1], "id": "ninfer-repeat", "repeat": 1}
    p["work"].append(repeat)
    result = assessment_summary(p, digest(p), assessment_records(p), {})
    pair = next(g["counts"] for g in result if g["task"] == "pairwise")
    assert pair["planned_atomic_decisions"] == 2
    assert pair["distinct_planned_units"] == 1
    assert pair["distinct_planned_owners"] == 2
    assert pair["planned_owner_observations"] == 4


def test_pairwise_option_order_not_second_opportunity(plan):
    row = copy.deepcopy(plan["work"][-1])
    row["id"] = "duplicate-reordered"
    row["input"]["alternatives"].reverse()
    plan["work"].append(row)
    with pytest.raises(ValueError, match="duplicate_work"):
        validate(plan)


def test_validation_and_holdout_share_exact_prospective_cohort_commitments(plan):
    from scripts.capability_eval import cohort_sha256, registry_sha256, configuration_sha256, verify_admission
    validation = natural_plan(plan)
    holdout = natural_plan(plan, "holdout")
    # Different physical/logical parents and opaque specimen IDs. Only
    # metadata and digests of the other phase enter each phase plan.
    for parent in holdout["parents"][:-1]:
        parent["id"] += "-held"
        parent["media_sha256"] = digest([parent["id"], "media"])
        parent["recording_sha256"] = digest([parent["id"], "recording"])
        parent["clearance_sha256"] = digest([parent["id"], "clearance"])
    for spec in holdout["specimens"]:
        spec["id"] += "-held"
        spec["parent"] += "-held"
        spec["source_authority_sha256"] = digest(spec["id"])
    for work in holdout["work"]:
        work["specimen"] += "-held"
    registry = validation["parents"] + holdout["parents"][:-1]
    commitments = {"development": None, "validation": cohort_sha256(validation),
                   "holdout": cohort_sha256(holdout)}
    for p in (validation, holdout):
        p["parents"] = copy.deepcopy(registry)
        p["cohort_commitments"] = dict(commitments)
        validate(p)
    assert registry_sha256(validation) == registry_sha256(holdout)
    assert configuration_sha256(validation) == configuration_sha256(holdout)
    release = approval(holdout)
    release["validation_plan_sha256"] = digest(validation)
    release["validation_registry_sha256"] = registry_sha256(validation)
    release["validation_configuration_sha256"] = configuration_sha256(validation)
    verify_admission(holdout, digest(holdout), release, digest(release))
    changed = copy.deepcopy(holdout)
    changed["specimens"][0]["owners"][0]["source"] = "different source after validation"
    with pytest.raises(ValueError, match="cohort_commitment_mismatch"):
        validate(changed)
    changed["cohort_commitments"]["holdout"] = cohort_sha256(changed)
    validate(changed)
    changed_release = approval(changed)
    changed_release["validation_registry_sha256"] = registry_sha256(validation)
    with pytest.raises(ValueError, match="holdout_validation_freeze_mismatch"):
        verify_admission(changed, digest(changed), changed_release, digest(changed_release))


def test_assessment_unknown_failed_and_ineligible_not_adequate(plan):
    from scripts.capability_eval import cohort_sha256
    p = natural_plan(plan)
    p["specimens"][1]["source_status"] = "unknown"
    p["specimens"][1]["source_authority_sha256"] = None
    p["cohort_commitments"]["validation"] = cohort_sha256(p)
    rows = {r["id"]: r for r in p["work"]}
    receipts = {"riva-2": successful_receipt(p, rows["riva-2"])}
    for rid, state in (("riva-0", "failed"), ("riva-1", "ineligible")):
        receipt = {"id": rid, "plan_sha256": digest(p), "state": state, "detail": {"reason": "fixture"}}
        receipt["receipt_sha256"] = digest(receipt)
        receipts[rid] = receipt
    rec = assessment_records(p)
    rec["assessments"] = [{"work_id": "riva-2", "owner": "owner-2", "status": "unknown",
                           "errors": [], "receipt_sha256": receipts["riva-2"]["receipt_sha256"],
                           "authority_sha256": digest("fixture authority")}]
    result = assessment_summary(p, digest(p), rec, receipts)
    by = {(g["adapter"], g["direction"]): g["counts"] for g in result}
    assert by["riva", "zh-en"]["owner_observations_failed"] == 1
    assert by["riva", "ja-en"]["owner_observations_ineligible"] == 1
    assert by["riva", "fr-en"]["owner_unknown"] == 1
    assert by["riva", "fr-en"]["owner_adequate"] == 0
    assert by["riva", "fr-en"]["missing_owner_assessments"] == 1
    assert by["ninfer", "fr-en"]["work_unrecorded"] == 1

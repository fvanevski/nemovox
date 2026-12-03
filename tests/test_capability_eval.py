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


def test_unknown_natural_source_ineligible(plan, root):
    plan["purpose"] = "evaluation"
    plan["parents"][0]["split"] = "validation"
    plan["parents"][0]["clearance_sha256"] = "f"*64
    plan["specimens"][0]["source_status"] = "unknown"
    fake = adapters(plan)
    result = run(plan, digest(plan), root, fake)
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

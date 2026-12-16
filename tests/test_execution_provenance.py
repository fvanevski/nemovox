"""Deterministic attribution invariants, separate from semantic authority."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

from nvidia_transcribe import execution_provenance as p


def test_producing_retained_and_tamper(tmp_path):
    path = tmp_path / "translated.contract.json"
    path.write_text("first")
    first = p.Scope(tmp_path, "selection", p.digest)
    assert first.bind(path, "selected", "generated")
    a = p.resolve(tmp_path, path, "selected")
    assert a["state"] == "verified"
    assert a["producer"]["callable_state"] == "matched_callable_subset"
    second = p.Scope(tmp_path, "selection", p.digest)
    previous = second.retain(path, "selected")
    path.write_text("second")
    assert second.bind(path, "selected", "projection", inputs=[previous])
    b = p.resolve(tmp_path, path, "selected")
    assert b["state"] == "verified"
    assert b["inputs"][0]["producer_sha256"] == a["producer_sha256"]
    assert b["producer_sha256"] != a["producer_sha256"]
    path.write_text("tampered")
    assert p.resolve(tmp_path, path, "selected")["state"] == "mismatch"


def test_historic_detached_and_job_binding(tmp_path):
    original = tmp_path / "original"
    child = tmp_path / "child"
    original.mkdir()
    child.mkdir()
    target = original / "translated.contract.json"
    target.write_text("historic")
    assert p.resolve(original, target, "selected")["state"] == "missing"
    scope = p.Scope(original, "selection", p.digest, job_id="1" * 32)
    assert scope.bind(target, "selected", "generated")
    assert p.resolve(original, target, "selected", expected_job="2" * 32)["state"] == "detached"
    shutil.copyfile(target, child / target.name)
    shutil.copyfile(original / p.MANIFEST, child / p.MANIFEST)
    assert p.resolve(child, child / target.name, "selected")["state"] == "detached"
    assert not p.Scope(child, "selection", p.digest).bind(child / target.name, "selected", "generated")


def test_actual_loaded_code_and_repository_movement(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    package = root / "src/nvidia_transcribe"
    package.mkdir(parents=True)
    code = package / "producer.py"
    code.write_text("def run():\n    return 'observed'\n")
    shim = package / "execution_provenance.py"
    shim.write_text("# test package observation")
    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], check=True,
                              capture_output=True, text=True).stdout.strip()
    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
        "-c", "commit.gpgSign=false", "commit", "-qm", "first")
    namespace = {"__name__": "nvidia_transcribe.producer"}
    exec(compile(code.read_bytes(), str(code), "exec", dont_inherit=True), namespace)
    fn = namespace["run"]
    monkeypatch.setattr(p, "__file__", str(shim))
    monkeypatch.setattr(p, "_PROCESS", None)
    first = p.capture("selection", fn)
    assert first["callable_state"] == "matched_callable_subset"
    assert first["process"]["package"]["repository"]["package_tree_match"] is True
    code.write_text("def run():\n    return 'different'\n")
    git("add", ".")
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
        "-c", "commit.gpgSign=false", "commit", "-qm", "second")
    after = p.capture("selection", fn)
    assert after["callable_state"] == "mismatch"
    assert after["repository_moved"] is True
    assert after["selected_source_moved"] is True
    assert after["process"]["invocation_id"] == first["process"]["invocation_id"]
    assert fn() == "observed"
    (package / "untracked.py").write_text("pass\n")
    monkeypatch.setattr(p, "_PROCESS", None)
    fresh = p.capture("selection", fn)
    assert fresh["process"]["package"]["repository"]["untracked_source_count"] == 1
    assert fresh["process"]["package"]["repository"]["package_tree_match"] is False
    assert fresh["process"]["invocation_id"] != first["process"]["invocation_id"]


def test_installed_no_git_metadata(tmp_path, monkeypatch):
    package = tmp_path / "installed"
    package.mkdir()
    code = package / "producer.py"
    code.write_text("def run():\n    return 1\n")
    namespace = {"__name__": "nvidia_transcribe.producer"}
    exec(compile(code.read_bytes(), str(code), "exec", dont_inherit=True), namespace)
    monkeypatch.setattr(p, "__file__", str(package / "execution_provenance.py"))
    monkeypatch.setattr(p, "_PROCESS", None)
    producer = p.producer_summary(p.capture("selection", namespace["run"]))
    assert producer["repository_status"] == "unavailable"
    assert producer["commit"] is None
    assert producer["package_sha256"]
    assert producer["callable_state"] == "matched_callable_subset"


def test_checkpoint_observation_noop_and_continuation(tmp_path):
    path = tmp_path / "translation.checkpoint.json"
    path.write_text("historic")
    with p.observe_checkpoint(path, "translation", "mt_checkpoint", p.digest):
        pass
    assert p.resolve(tmp_path, path, "mt_checkpoint")["state"] == "missing"
    with p.observe_checkpoint(path, "translation", "mt_checkpoint", p.digest):
        path.write_text("first new")
    a = p.resolve(tmp_path, path, "mt_checkpoint")
    assert a["state"] == "verified"
    assert a["inputs"][0]["state"] == "missing"
    with p.observe_checkpoint(path, "translation", "mt_checkpoint", p.digest):
        pass
    assert p.resolve(tmp_path, path, "mt_checkpoint") == a
    with p.observe_checkpoint(path, "translation", "mt_checkpoint", p.digest):
        path.write_text("continuation")
    b = p.resolve(tmp_path, path, "mt_checkpoint")
    assert b["inputs"][0]["receipt_sha256"] == a["receipt_sha256"]
    with p.observe_checkpoint(path, "translation", "mt_checkpoint", p.digest, resume=False):
        path.write_text("fresh")
    assert p.resolve(tmp_path, path, "mt_checkpoint")["inputs"] == []


def test_tamper_privacy_and_capture_cost(tmp_path):
    target = tmp_path / "private-name.contract.json"
    target.write_text("SECRET dialogue")
    start = time.perf_counter()
    scope = p.Scope(tmp_path, "selection", p.digest)
    captured = time.perf_counter()
    assert scope.bind(target, "selected", "generated")
    finished = time.perf_counter()
    manifest = tmp_path / p.MANIFEST
    raw = manifest.read_text()
    assert "SECRET" not in raw and "private-name" not in raw and str(tmp_path) not in raw
    print("ISSUE99_COST " + json.dumps({
        "scope_count": 1, "artifact_count": 1, "artifact_bytes": target.stat().st_size,
        "capture_wall_s": captured - start, "bind_wall_s": finished - captured,
        "manifest_bytes": manifest.stat().st_size,
        "root_marker_bytes": (tmp_path / p.MARKER).stat().st_size}, sort_keys=True))
    doc = json.loads(raw)
    doc["producers"][scope.id]["role"] = "review"
    manifest.write_text(json.dumps(doc))
    assert p.resolve(tmp_path, target, "selected")["state"] == "mismatch"

def test_history_resolves_multiple_continuations_and_detects_old_tamper(tmp_path):
    path = tmp_path / "translation.checkpoint.json"
    ids = []
    for i in range(3):
        with p.observe_checkpoint(path, "translation", "mt_checkpoint", p.digest):
            path.write_text(str(i))
        ids.append(p.resolve(tmp_path, path, "mt_checkpoint")["receipt_sha256"])
    receipt = p.resolve(tmp_path, path, "mt_checkpoint")
    assert receipt["retained_lineage_state"] == "verified"
    assert {r["receipt_sha256"] for r in receipt["retained_lineage"]} == set(ids[:2])
    doc = json.loads((tmp_path / p.MANIFEST).read_text())
    doc["retained"][ids[0]]["operation"] = "generated"
    (tmp_path / p.MANIFEST).write_text(json.dumps(doc))
    assert p.resolve(tmp_path, path, "mt_checkpoint")["state"] == "mismatch"


def test_missing_expected_input_and_nonfinite_cli_options(tmp_path):
    expected = hashlib.sha256(b"read before removal").hexdigest()
    missing = p.input_reference(tmp_path / "gone.json", "recording", expected_sha=expected)
    assert missing["state"] == "missing"
    assert missing["expected_artifact_sha256"] == expected
    with p.cli_context(["--target-cps", "nan"], {"target_cps":float("nan")}, p.digest):
        producer = p.producer_summary(p.capture("selection", p.digest))
        assert producer["normalized_request_sha256"] is None
        assert producer["command_sha256"]


def test_recording_generation_and_reused_original(tmp_path):
    def recording(media, *, output_dir, resume=True):
        root = Path(output_dir)
        if not resume:
            for name in ("recording.contract.json", "manifest.json", "native-dialogue.raw.json"):
                (root / name).write_text(name)
        (root / "transcript.txt").write_text("transcript")
        return {"resume":"reused" if resume else "computed"}
    p.recording_call(recording, "fixture", output_dir=tmp_path, resume=False)
    original = p.resolve(tmp_path, tmp_path / "recording.contract.json", "recording")
    assert original["state"] == "verified"
    assert original["operation"] == "generated"
    p.recording_call(recording, "fixture", output_dir=tmp_path, resume=True)
    assert p.resolve(tmp_path, tmp_path / "recording.contract.json", "recording") == original
    transcript = p.resolve(tmp_path, tmp_path / "transcript.txt", "source_transcript")
    assert transcript["operation"] == "projection"
    assert transcript["inputs"][0]["producer_sha256"] == original["producer_sha256"]

"""CPU rolling identity, lifecycle and private failure isolation."""
from dataclasses import replace
from pathlib import Path
import json
import subprocess
import sys
import pytest
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.basalt_runtime import Qwen4Snapshot, private_config_text, available, ENGINE, MODEL, SERVER

def installation(tmp_path):
    root = tmp_path / "basalt"
    root.mkdir()
    (root/"bin").mkdir()
    binary = root/"bin/basalt"
    for p in (binary, root/"bin/basalt-vision"):
        p.write_bytes(b"engine-a")
        p.chmod(0o700)
    (root/"serve").mkdir()
    (root/"serve/__init__.py").write_text("# fixture\n")
    (root/"data/profiles").mkdir(parents=True)
    (root/"data/profiles/qwen4-test.prof").write_bytes(b"profile")
    subprocess.run(["git","init","-q",str(root)],check=True)
    subprocess.run(["git","-C",str(root),"add","serve","data"],check=True)
    subprocess.run(["git","-C",str(root),"-c","user.name=Fixture","-c","user.email=fixture@example.invalid","-c","commit.gpgsign=false","commit","-qm","fixture"],check=True)
    checkpoint = tmp_path/"qwen4.basalt"
    checkpoint.write_bytes(b"model-a")
    config = tmp_path/"qwen4.json"
    config.write_text(json.dumps({"version":2,"engine":ENGINE,"models":[{**MODEL,"model":str(checkpoint)}],"server":SERVER}))
    resource = replace(load_model_resources(environ={}).resolve("translation_review"),
                       engine_path=str(binary), worker_python=sys.executable,
                       checkpoint_path=str(checkpoint), runtime_config_path=str(config), runtime_cwd=str(root))
    return resource,binary,checkpoint,config

def test_rolling_bytes_change_execution_not_binding(tmp_path):
    resource,binary,checkpoint,config=installation(tmp_path)
    assert available(resource)
    before=Qwen4Snapshot.observe(resource)
    assert before.identity==Qwen4Snapshot.observe(resource).identity
    binding=resource.fingerprint()
    binary.write_bytes(b"engine-b")
    with pytest.raises(ValueError,match="changed_during_execution"):
        before.check()
    after=Qwen4Snapshot.observe(resource)
    assert before.identity!=after.identity and resource.fingerprint()==binding
    checkpoint.write_bytes(b"model-b")
    later=Qwen4Snapshot.observe(resource)
    assert later.identity!=after.identity
    assert later.receipt()["publisher_revision_binding"]=="UNVERIFIED_OPERATOR_MANAGED"

def test_retargeted_pack_link_rejected_within_session(tmp_path):
    resource,binary,checkpoint,config=installation(tmp_path)
    link=tmp_path/"current.basalt"
    link.symlink_to(checkpoint)
    doc=json.loads(config.read_text());doc["models"][0]["model"]=str(link)
    config.write_text(json.dumps(doc))
    resource=replace(resource,checkpoint_path=str(link))
    old=Qwen4Snapshot.observe(resource)
    other=tmp_path/"other.basalt";other.write_bytes(checkpoint.read_bytes())
    link.unlink();link.symlink_to(other)
    with pytest.raises(ValueError,match="changed_during_execution"):
        old.check()

@pytest.mark.parametrize("section,key,value",[
    ("server","host","0.0.0.0"),("models","gpu","1"),("models","vision","off"),
    ("models","alias","other"),("models","max-context",True),
    ("engine","drafter","mtp"),("server","debug",True)])
def test_rolling_role_invariants(tmp_path,section,key,value):
    resource,_,_,config=installation(tmp_path)
    doc=json.loads(config.read_text())
    (doc[section][0] if section=="models" else doc[section])[key]=value
    config.write_text(json.dumps(doc))
    assert not available(resource)
    with pytest.raises(ValueError):
        Qwen4Snapshot.observe(resource)

def test_private_config_preserves_every_value(tmp_path):
    resource,_,_,config=installation(tmp_path)
    original=config.read_text()
    snap=Qwen4Snapshot.observe(resource)
    assert json.loads(private_config_text(snap))==json.loads(original)
    assert config.read_text()==original

def test_review_cache_identity_changes_only_after_new_snapshot(tmp_path):
    from nvidia_transcribe.resource_lifecycle import _DeferredTextClient,ResourceLifecycleError
    resource,binary,_,_=installation(tmp_path)
    client=_DeferredTextClient(object(),resource,wire_protocol="basalt_messages")
    assert client.execution_receipt["identity"]==client.execution_fingerprint
    binary.write_bytes(b"engine-c")
    with pytest.raises(ResourceLifecycleError,match="changed_during_execution"):
        client.check_execution_identity()
    assert _DeferredTextClient(object(),resource,wire_protocol="basalt_messages").execution_fingerprint!=client.execution_fingerprint

def test_compatible_cache_config_update_changes_identity(tmp_path):
    resource,_,_,config=installation(tmp_path)
    initial=Qwen4Snapshot.observe(resource)
    doc=json.loads(config.read_text());doc["engine"]["prompt-cache"]=2
    config.write_text(json.dumps(doc))
    with pytest.raises(ValueError,match="changed_during_execution"):
        initial.check()
    updated=Qwen4Snapshot.observe(resource)
    assert initial.identity!=updated.identity
    assert updated.receipt()["requested_engine"]["prompt-cache"]==2

def test_readiness_requires_same_registered_pack(tmp_path):
    resource,_,_,config=installation(tmp_path)
    other=tmp_path/"other.basalt";other.write_bytes(b"other")
    doc=json.loads(config.read_text());doc["models"][0]["model"]=str(other)
    config.write_text(json.dumps(doc))
    assert not available(resource)
    with pytest.raises(ValueError,match="pack_binding"):
        Qwen4Snapshot.observe(resource)
    assert available(replace(resource,checkpoint_path=str(other)))

def test_default_checkpoint_binding_matches_examples():
    root=Path(__file__).resolve().parents[1]
    example=json.loads((root/"configs/model-resources.example.json").read_text())
    config=json.loads((root/"configs/qwen4-basalt.example.json").read_text())
    actual=load_model_resources(environ={}).resolve("translation_review")
    assert actual.checkpoint_path==example["resources"]["qwen4_local"]["checkpoint_path"]==config["models"][0]["model"]

def test_snapshot_declared_context_limit(tmp_path):
    resource,_,_,_=installation(tmp_path)
    snap=Qwen4Snapshot.observe(resource)
    assert snap.context_limit==snap.receipt()["declared_context_limit"]==262144

@pytest.mark.parametrize("outcome", [
    "normal", "explicit_close", "request_failure", "body_failure", "cancelled", "release_failure",
    "pipeline_request_failure", "pipeline_invalid_response", "pipeline_success",
    "failed_then_reacquired",
])
def test_owned_review_scope_reports_actual_exit_and_preserves_failed_scratch(
        tmp_path, monkeypatch, outcome):
    """Exercise deferred client -> owned Qwen4 scope with no GPU or HTTP."""
    from contextlib import nullcontext
    from nvidia_transcribe import basalt_messages_client, resource_lifecycle, specialist_runtime

    resource, _, _, _ = installation(tmp_path)
    root = tmp_path / "owned-scratch-0"
    roots = []
    state = {"active": False}

    def scratch(kind):
        path = tmp_path / f"owned-scratch-{len(roots)}"
        path.mkdir(mode=0o700)
        roots.append(path)
        return path
    events = []

    class FakeUnit:
        group = "/owned"
        invocation = "b"*32

        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            state["active"] = True
            events.append("start")

        def state(self):
            return {"ActiveState": "active", "SubState": "running"}

        def assert_listener(self, port, exe):
            assert state["active"] and port == 18081

        def release(self, port=None):
            assert port == 18081
            events.append("release")
            if outcome == "release_failure":
                raise ValueError("synthetic release failure")
            state["active"] = False

        def finalize(self):
            events.append("finalize")

    class FakeSampler:
        before = {"free_mib": 30000}

        def __init__(self, minimum):
            assert minimum > 0

        def start(self, unit):
            pass

        def check(self):
            pass

        def finish_sampling(self):
            pass

        def capture_release_boundary(self, group):
            assert group == "/owned"

        def finish(self, group):
            assert group == "/owned" and not state["active"]
            return {"gpu_restored": True}

    class FakeClient:
        def __init__(self, **kwargs):
            assert kwargs["owned_local_model"] is True

        def complete(self, **kwargs):
            (roots[-1] / "requests-private.jsonl").write_text("synthetic request\n")
            if (outcome in ("request_failure", "pipeline_request_failure")
                    or (outcome == "failed_then_reacquired" and len(roots) == 1)):
                raise RuntimeError("synthetic request failure")
            if outcome == "pipeline_success":
                import json
                payload = json.loads(kwargs["messages"][-1]["content"])
                items = [{
                    "utterance_id": target["utterance_id"],
                    "corrected_text": "Hello.",
                    "reason": "source evidence",
                    "discourse_terms": [],
                    "evidence_request": {"kind": "none", "reference_id": "",
                                         "question": "", "reason": "text sufficient", "focus": "none"},
                } for target in payload["target_utterances"]]
                return {"choices": [{"finish_reason": "stop",
                                     "message": {"content": json.dumps({"reviews": items})}}]}
            return {"choices": []}

    monkeypatch.setattr(specialist_runtime, "scratch", scratch)
    monkeypatch.setattr(specialist_runtime, "OwnedUnit", FakeUnit)
    monkeypatch.setattr(specialist_runtime, "SampledGPU", FakeSampler)
    monkeypatch.setattr(specialist_runtime, "listeners", lambda port: ["owned"] if state["active"] else [])
    monkeypatch.setattr(specialist_runtime, "_health", lambda *args: {"model": "chat"})
    monkeypatch.setattr(specialist_runtime, "_assert_basalt_owner", lambda *args: None)
    from nvidia_transcribe import owned_model_unit
    monkeypatch.setattr(owned_model_unit, "verify_listeners", lambda *args: None)
    monkeypatch.setattr(basalt_messages_client, "BasaltMessagesTextClient", FakeClient)
    manager = resource_lifecycle.ModelLifecycle(lock_path=tmp_path / "lease")
    monkeypatch.setattr(manager, "_lock", lambda: nullcontext())

    if outcome.startswith("pipeline_") or outcome == "failed_then_reacquired":
        import json
        from nvidia_transcribe import subtitle_pipeline as pipeline
        from nvidia_transcribe.moss_recording import build_native_recording
        from nvidia_transcribe.translation_review import (
            TranslationReviewConfig, review_translated_utterances,
        )
        from specialist_fakes import install_mt, resources

        recording = build_native_recording({"path": "clip.wav"}, "zh", {"model": "local"},
            {"text": "[1][S01]你好。[2]", "generated_tokens": 120, "max_new_tokens": 4096,
             "prompt_len": 200, "max_input_tokens": 131072}, 30.0, "audio")
        assert len(recording["utterances"]) == 1
        row = recording["utterances"][0]
        cfg = TranslationReviewConfig(profile="balanced", wire_protocol="basalt_messages",
            thinking_budget=2048, reasoning_effort="xhigh", max_tokens=4096)

        if outcome == "failed_then_reacquired":
            with resource_lifecycle.managed_text_client(
                    manager, resource, wire_protocol="basalt_messages") as client:
                reviewed, summary = review_translated_utterances(
                    [{**row, "translated_text": "Hello.", "machine_translated_text": "Hello."}],
                    source_language="zh", config=cfg, text_client=client)
                assert summary["status"] == "completed_with_errors"
                assert reviewed[0]["translated_text"] == "Hello."
                client.close()  # the actual resource-switch boundary
                assert manager.selected_stages[0]["stage_completed"] is False
                assert (root / "requests-private.jsonl").is_file()
                assert client.complete(messages=[]) == {"choices": []}
            assert events == ["start", "release", "finalize"] * 2
            assert [stage["stage_completed"] for stage in manager.selected_stages] == [False, True]
            assert all(stage["gpu_restored"] for stage in manager.selected_stages)
            assert not state["active"]
            assert (root / "selected.json").is_file()
            assert not roots[1].exists()
            return

        # Exercise the real subtitle pipeline, including actual specialist MT
        # receipt validation, required review failure publication, and cleanup.
        raw = tmp_path / "recording.contract.json"
        raw.write_text(json.dumps(recording), encoding="utf-8")
        calls = install_mt(monkeypatch, {row["id"]: "Hello."})
        bindings = resources()
        bindings.update(translation_review=resource, visual_inspection=resource)
        outdir = tmp_path / "job"
        args = dict(recording_contract_path=raw, output_dir=outdir,
                    config=pipeline.SubtitlePipelineConfig(source_quality="off",
                        review_evidence="off", translation_review=cfg),
                    lifecycle=manager, lifecycle_resources=bindings)
        if outcome == "pipeline_success":
            pipeline.generate_subtitles(**args)
            assert not root.exists()
            expected_completed = True
        else:
            with pytest.raises(RuntimeError, match="Required contextual English review did not complete"):
                pipeline.generate_subtitles(**args)
            assert (root / "selected.json").is_file()
            assert (root / "requests-private.jsonl").is_file()
            assert not (outdir / "subtitles.metadata.json").exists()
            expected_completed = False
        translated = json.loads((outdir / "translated.contract.json").read_text())
        summary = translated["translation_review"]
        assert summary["status"] == ("completed" if expected_completed else "completed_with_errors")
        assert summary["owned_selected_stages"] == manager.selected_stages
        assert translated["utterances"][0]["machine_translated_text"] == "Hello."
        assert translated["utterances"][0]["translated_text"] == "Hello."
        assert not (outdir / "translation.incomplete.json").exists()
        assert len(calls) == 1
        assert events == ["start", "release", "finalize"]
        assert not state["active"]
        assert len(manager.selected_stages) == 1
        receipt = manager.selected_stages[0]
        assert receipt["gpu_restored"] is True and receipt["ready"] is True
        assert receipt["stage_completed"] is expected_completed
        return

    def run():
        with resource_lifecycle.managed_text_client(
                manager, resource, wire_protocol="basalt_messages") as client:
            assert client.complete(messages=[]) == {"choices": []}
            if outcome == "body_failure":
                raise RuntimeError("synthetic caller failure")
            if outcome == "cancelled":
                raise KeyboardInterrupt("synthetic cancellation")
            if outcome == "explicit_close":
                client.close()  # same normal release route used before acoustic evidence

    if outcome in ("normal", "explicit_close"):
        run()
        assert not root.exists()
        expected_completed = True
    elif outcome == "release_failure":
        with pytest.raises(resource_lifecycle.ResourceLifecycleError) as exc:
            run()
        assert exc.value.status == "selected_release_unverified"
        assert manager.selected_stages == []
        assert events == ["start", "release"]
        assert (root / "selected.json").is_file()
        assert (root / "requests-private.jsonl").is_file()
        return
    else:
        expected_exception = KeyboardInterrupt if outcome == "cancelled" else RuntimeError
        with pytest.raises(expected_exception, match="synthetic"):
            run()
        assert (root / "selected.json").is_file()
        assert (root / "requests-private.jsonl").is_file()
        expected_completed = False

    assert events == ["start", "release", "finalize"]
    assert not state["active"]
    assert len(manager.selected_stages) == 1
    receipt = manager.selected_stages[0]
    assert receipt["gpu_restored"] is True and receipt["ready"] is True
    assert receipt["stage_completed"] is expected_completed

@pytest.mark.parametrize("resume", [True, False])
def test_canonical_review_blocks_retained_uncertain_attempt_before_acquisition(tmp_path, resume):
    from nvidia_transcribe.basalt_messages_client import NativeAttemptJournal
    from nvidia_transcribe.resource_lifecycle import _DeferredTextClient, ResourceLifecycleError
    from nvidia_transcribe.moss_recording import build_native_recording
    from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances

    resource, _, _, _ = installation(tmp_path)
    checkpoint = tmp_path / "review.checkpoint.json"
    journal = NativeAttemptJournal(checkpoint)
    journal.begin({"request_sha256": "a"*64, "client_request_id": "uncertain",
                   "native_session": "previous", "max_tokens": 8192})
    prior = journal.pending.read_bytes()
    # No lifecycle endpoint exists: the canonical caller must reject the
    # unresolved intent before reading progress or acquiring a GPU.
    client = _DeferredTextClient(object(), resource, wire_protocol="basalt_messages")
    recording = build_native_recording({"path": "clip.wav"}, "zh", {"model": "local"},
        {"text": "[1][S01]你好。[2]", "generated_tokens": 120, "max_new_tokens": 4096,
         "prompt_len": 200, "max_input_tokens": 131072}, 30.0, "audio")
    row = {**recording["utterances"][0], "translated_text": "Hello.",
           "machine_translated_text": "Hello."}
    config = TranslationReviewConfig(profile="balanced", wire_protocol="basalt_messages",
        thinking_budget=2048, reasoning_effort="xhigh", max_tokens=8192)
    with pytest.raises(ResourceLifecycleError) as exc:
        review_translated_utterances([row], source_language="zh", config=config,
            text_client=client, checkpoint_path=checkpoint, resume=resume)
    assert exc.value.status == "basalt_unresolved_attempt"
    assert journal.pending.read_bytes() == prior and not checkpoint.exists()

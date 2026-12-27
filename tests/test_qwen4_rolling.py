"""CPU-only rolling installation identity and request-log isolation."""
from dataclasses import replace
from pathlib import Path

import pytest

from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.qwen4_runtime import Qwen4Snapshot, private_config_text, available, PORT, ENDPOINT


def installation(tmp_path):
    binary = tmp_path / "ninfer-serve"
    binary.write_bytes(b"engine-a")
    binary.chmod(0o700)
    checkpoint = tmp_path / "qwen4.ninfer"
    checkpoint.write_bytes(b"model-a")
    config = tmp_path / "qwen4.toml"
    config.write_text(f'''[engine]
device = 0
max_context = 262144
max_concurrency = 1
[model]
path = "{checkpoint}"
vision = true
[server]
host = "127.0.0.1"
port = 8001
model_id = "chat"
[speculative]
backend = "dflash2"
draft_tokens = 7
proposal_head = "full"
length_policy = "adaptive"
[logging]
request_jsonl = "/tmp/original.jsonl" # keep other settings
level = "info"
''')
    resource = replace(load_model_resources(environ={}).resources["qwen4_local"],
                       engine_path=str(binary), checkpoint_path=str(checkpoint),
                       runtime_config_path=str(config), runtime_cwd=str(tmp_path))
    return resource, binary, checkpoint, config


def test_rolling_bytes_change_execution_not_binding(tmp_path):
    resource, binary, checkpoint, config = installation(tmp_path)
    assert available(resource)
    before = Qwen4Snapshot.observe(resource)
    assert before.identity == Qwen4Snapshot.observe(resource).identity
    old = resource.fingerprint()
    binary.write_bytes(b"engine-b")
    with pytest.raises(ValueError, match="changed_during_execution"):
        before.check()
    after = Qwen4Snapshot.observe(resource)
    assert resource.fingerprint() == old and before.identity != after.identity
    checkpoint.write_bytes(b"model-b")
    later = Qwen4Snapshot.observe(resource)
    assert later.identity != after.identity
    assert later.receipt()["publisher_revision_binding"] == "UNVERIFIED_OPERATOR_MANAGED"
    assert later.receipt()["files"]["checkpoint"]["installation_identity"] != after.receipt()["files"]["checkpoint"]["installation_identity"]
    assert later.receipt()["files"]["checkpoint"]["content_verification"] == "not_performed"
    assert "sha256" not in later.receipt()["files"]["checkpoint"]


def test_retargeted_installation_link_rejected_within_session(tmp_path):
    resource, binary, checkpoint, config = installation(tmp_path)
    link = tmp_path / "current-engine"
    link.symlink_to(binary)
    resource = replace(resource,engine_path=str(link))
    old = Qwen4Snapshot.observe(resource)
    replacement = tmp_path / "new-engine"
    replacement.write_bytes(binary.read_bytes())
    replacement.chmod(0o700)
    link.unlink()
    link.symlink_to(replacement)
    with pytest.raises(ValueError,match="changed_during_execution"):
        old.check()
    assert Qwen4Snapshot.observe(resource).identity != old.identity


@pytest.mark.parametrize("old,new,reason", [
    ('host = "127.0.0.1"', 'host = "0.0.0.0"', "owned_endpoint"),
    ("device = 0", "device = 1", "config_device"),
    ("vision = true", "vision = false", "vision_required"),
    ('model_id = "chat"', 'model_id = "other"', "owned_endpoint"),
])
def test_rolling_does_not_waive_role_invariants(tmp_path,old,new,reason):
    resource,binary,checkpoint,config = installation(tmp_path)
    config.write_text(config.read_text().replace(old,new))
    with pytest.raises(ValueError,match=reason):
        Qwen4Snapshot.observe(resource)


def test_private_config_preserves_every_other_value(tmp_path):
    import tomllib
    resource,binary,checkpoint,config = installation(tmp_path)
    original = config.read_text()
    snap = Qwen4Snapshot.observe(resource)
    out = private_config_text(snap.config_text,snap.checkpoint,tmp_path/"private.jsonl",api_key="a"*64)
    expected = tomllib.loads(original)
    expected["logging"]["request_jsonl"] = str(tmp_path/"private.jsonl")
    expected["server"].update(port=PORT,api_key="a"*64)
    assert tomllib.loads(out) == expected
    assert config.read_text() == original
    assert snap.identity == Qwen4Snapshot.observe(resource).identity


def test_review_cache_identity_changes_only_after_new_snapshot(tmp_path):
    from nvidia_transcribe.resource_lifecycle import _DeferredTextClient, ResourceLifecycleError
    resource,binary,checkpoint,config = installation(tmp_path)
    client = _DeferredTextClient(object(),resource,wire_protocol="ninfer_messages")
    old = client.execution_fingerprint
    assert client.execution_receipt["identity"] == old
    # No endpoint or GPU acquired to bind the cache identity.
    binary.write_bytes(b"engine-c")
    with pytest.raises(ResourceLifecycleError,match="changed_during_execution"):
        client.check_execution_identity()
    replacement = _DeferredTextClient(object(),resource,wire_protocol="ninfer_messages")
    assert replacement.execution_fingerprint != old


def test_config_model_alias_cannot_retarget_within_session(tmp_path):
    resource,binary,checkpoint,config = installation(tmp_path)
    alias = tmp_path/"configured-model.ninfer"
    alias.symlink_to(checkpoint)
    config.write_text(config.read_text().replace(str(checkpoint),str(alias)))
    old = Qwen4Snapshot.observe(resource)
    other = tmp_path/"other.ninfer"
    other.write_bytes(b"other-model")
    alias.unlink()
    alias.symlink_to(other)
    with pytest.raises(ValueError,match="changed_during_execution"):
        old.check()
    with pytest.raises(ValueError,match="checkpoint_binding"):
        Qwen4Snapshot.observe(resource)


def test_dflash2_policy_and_rolling_compatible_draft_update(tmp_path):
    resource, binary, checkpoint, config = installation(tmp_path)
    initial = Qwen4Snapshot.observe(resource)
    assert initial.receipt()["requested_speculative"] == {
        "backend":"dflash2", "draft_tokens":7, "proposal_head":"full", "length_policy":"adaptive"}
    config.write_text(config.read_text().replace("draft_tokens = 7", "draft_tokens = 5"))
    with pytest.raises(ValueError,match="changed_during_execution"):
        initial.check()
    updated = Qwen4Snapshot.observe(resource)
    assert updated.identity != initial.identity
    assert updated.receipt()["requested_speculative"]["draft_tokens"] == 5
    config.write_text(config.read_text().replace('backend = "dflash2"', 'backend = "mtp"'))
    with pytest.raises(ValueError, match="speculative_profile"):
        Qwen4Snapshot.observe(resource)

def test_readiness_requires_same_registered_and_toml_checkpoint(tmp_path):
    resource, binary, checkpoint, config = installation(tmp_path)
    other = tmp_path / "other.ninfer"
    other.write_bytes(b"another")
    config.write_text(config.read_text().replace(str(checkpoint), str(other)))
    assert not available(resource)
    with pytest.raises(ValueError, match="checkpoint_binding"):
        Qwen4Snapshot.observe(resource)
    assert available(replace(resource, checkpoint_path=str(other)))

def test_default_checkpoint_binding_matches_examples():
    import json
    from pathlib import Path
    import tomllib

    root = Path(__file__).resolve().parents[1]
    example = json.loads((root / "configs/model-resources.example.json").read_text())
    toml = tomllib.loads((root / "configs/qwen4-d7-vl.example.toml").read_text())
    registry = load_model_resources(environ={})
    assert registry.resolve("translation_review").checkpoint_path == example["resources"]["qwen4_basalt"]["checkpoint_path"]
    actual = registry.resources["qwen4_local"]
    assert actual.checkpoint_path == example["resources"]["qwen4_local"]["checkpoint_path"]
    assert actual.checkpoint_path == toml["model"]["path"]


def test_snapshot_declared_context_limit(tmp_path):
    resource, _, _, config = installation(tmp_path)
    snapshot = Qwen4Snapshot.observe(resource)
    assert snapshot.context_limit == 262144
    assert snapshot.receipt()["declared_context_limit"] == 262144
    config.write_text(config.read_text().replace("max_context = 262144", "max_context = true"))
    with pytest.raises(ValueError, match="context_limit"):
        Qwen4Snapshot.observe(resource)


@pytest.mark.parametrize("outcome", [
    "normal", "explicit_close", "request_failure", "body_failure", "cancelled", "release_failure",
    "pipeline_request_failure", "pipeline_invalid_response", "pipeline_success",
    "pipeline_ownership_failure", "failed_then_reacquired",
])
def test_owned_review_scope_reports_actual_exit_and_preserves_failed_scratch(
        tmp_path, monkeypatch, outcome):
    """Exercise deferred client -> owned Qwen4 scope with no GPU or HTTP."""
    from contextlib import nullcontext
    from nvidia_transcribe import ninfer_messages_client, resource_lifecycle, specialist_runtime

    resource, _, _, _ = installation(tmp_path)
    root = tmp_path / "owned-scratch-0"
    roots = []
    state = {"active": False, "post_completed": False}

    def scratch(kind):
        path = tmp_path / f"owned-scratch-{len(roots)}"
        path.mkdir(mode=0o700)
        roots.append(path)
        return path
    events = []
    session_keys = []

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
            assert state["active"] and port == PORT
            return self.state()

        def release(self, port=None):
            assert port == PORT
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
            import tomllib
            guard=self.guard=kwargs["owner_guard"]
            config=tomllib.loads((roots[-1]/"selected.toml").read_text())
            assert config["server"]["port"]==PORT and guard.endpoint==ENDPOINT
            assert config["server"]["api_key"]==guard._api_key
            assert guard._api_key not in session_keys and len(guard._api_key)==64
            session_keys.append(guard._api_key)

        def complete(self, **kwargs):
            # Like both real clients: ownership is checked around the request.
            self.guard()
            try:
                return self.respond(**kwargs)
            finally:
                self.guard()

        def respond(self, **kwargs):
            (roots[-1] / "requests-private.jsonl").write_text("synthetic request\n")
            if (outcome in ("request_failure", "pipeline_request_failure")
                    or (outcome == "failed_then_reacquired" and len(roots) == 1)):
                raise RuntimeError("synthetic request failure")
            if outcome in ("pipeline_success", "pipeline_ownership_failure"):
                state["post_completed"] = True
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
    monkeypatch.setattr(specialist_runtime, "_health", lambda *args: True)
    def check_owner(*args):
        if outcome == "pipeline_ownership_failure" and state["post_completed"]:
            raise ValueError("selected_listener_not_owned")
    monkeypatch.setattr(specialist_runtime, "_assert_reasoning_owner", check_owner)
    from nvidia_transcribe import owned_model_unit
    monkeypatch.setattr(owned_model_unit, "verify_listeners", lambda *args: None)
    monkeypatch.setattr(ninfer_messages_client, "NInferMessagesTextClient", FakeClient)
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
        cfg = TranslationReviewConfig(profile="balanced", wire_protocol="ninfer_messages",
            thinking_budget=2048, reasoning_effort="xhigh", max_tokens=4096)

        if outcome == "failed_then_reacquired":
            with resource_lifecycle.managed_text_client(
                    manager, resource, wire_protocol="ninfer_messages") as client:
                reviewed, summary = review_translated_utterances(
                    [{**row, "translated_text": "Hello.", "machine_translated_text": "Hello."}],
                    source_language="zh", config=cfg, text_client=client, checkpoint_path=tmp_path/"failed-review.json")
                assert summary["status"] == "completed_with_errors"
                assert reviewed[0]["translated_text"] == "Hello."
                client.close()  # the actual resource-switch boundary
                assert manager.selected_stages[0]["stage_completed"] is False
                assert (root / "requests-private.jsonl").is_file()
                assert client.complete(messages=[]) == {"choices": []}
            assert events == ["start", "release", "finalize"] * 2
            assert [stage["stage_completed"] for stage in manager.selected_stages] == [False, True]
            assert all(stage["gpu_restored"] for stage in manager.selected_stages)
            assert len(set(session_keys))==2
            assert all(key not in repr(manager.selected_stages) for key in session_keys)
            assert not state["active"]
            assert (root / "selected.toml").is_file()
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
            if outcome == "pipeline_ownership_failure":
                with pytest.raises(resource_lifecycle.ResourceLifecycleError) as exc:
                    pipeline.generate_subtitles(**args)
                assert exc.value.status == "ninfer_ownership_or_identity_changed"
            else:
                with pytest.raises(RuntimeError, match="Required contextual English review did not complete"):
                    pipeline.generate_subtitles(**args)
            assert (root / "selected.toml").is_file()
            assert (root / "requests-private.jsonl").is_file()
            assert not (outdir / "subtitles.metadata.json").exists()
            expected_completed = False
        translated = json.loads((outdir / "translated.contract.json").read_text())
        summary = translated["translation_review"]
        assert summary["status"] == ("completed" if expected_completed else "completed_with_errors")
        if outcome == "pipeline_ownership_failure":
            assert summary["resource_blocked_reason"] == "ninfer_ownership_or_identity_changed"
            assert state["post_completed"]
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
                manager, resource, wire_protocol="ninfer_messages") as client:
            client.bind_native_attempt_journal(tmp_path/"direct-review.json")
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
        assert (root / "selected.toml").is_file()
        assert (root / "requests-private.jsonl").is_file()
        return
    else:
        expected_exception = KeyboardInterrupt if outcome == "cancelled" else RuntimeError
        with pytest.raises(expected_exception, match="synthetic"):
            run()
        assert (root / "selected.toml").is_file()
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
    from nvidia_transcribe.ninfer_native_contract import NInferAttemptJournal
    from nvidia_transcribe.resource_lifecycle import _DeferredTextClient, ResourceLifecycleError
    from nvidia_transcribe.moss_recording import build_native_recording
    from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances

    resource, _, _, _ = installation(tmp_path)
    checkpoint = tmp_path / "review.checkpoint.json"
    journal = NInferAttemptJournal(checkpoint)
    journal.begin(request_sha256="a"*64,client_request_id="uncertain",session_id="previous",cap=8192)
    prior = journal.pending.read_bytes()
    # No lifecycle endpoint exists: the canonical caller must reject the
    # unresolved intent before reading progress or acquiring a GPU.
    client = _DeferredTextClient(object(), resource, wire_protocol="ninfer_messages")
    recording = build_native_recording({"path": "clip.wav"}, "zh", {"model": "local"},
        {"text": "[1][S01]你好。[2]", "generated_tokens": 120, "max_new_tokens": 4096,
         "prompt_len": 200, "max_input_tokens": 131072}, 30.0, "audio")
    row = {**recording["utterances"][0], "translated_text": "Hello.",
           "machine_translated_text": "Hello."}
    config = TranslationReviewConfig(profile="balanced", wire_protocol="ninfer_messages",
        thinking_budget=2048, reasoning_effort="xhigh", max_tokens=8192)
    with pytest.raises(ResourceLifecycleError) as exc:
        review_translated_utterances([row], source_language="zh", config=config,
            text_client=client, checkpoint_path=checkpoint, resume=resume)
    assert exc.value.status == "ninfer_unresolved_attempt"
    assert journal.pending.read_bytes() == prior and not checkpoint.exists()


@pytest.mark.parametrize("failure", ["listener", "sampling", "missing_pid", "malformed_state",
                                     "timeout", "typed_lifecycle"])
def test_owner_guard_failure_is_sticky_and_not_missing_visual_evidence(tmp_path, failure):
    import subprocess
    from nvidia_transcribe.specialist_runtime import _OwnedReviewGuard
    from nvidia_transcribe.resource_lifecycle import ResourceLifecycleError
    from nvidia_transcribe.review_evidence import ReviewEvidenceProvider
    from hashlib import sha256

    errors = {
        "listener": ValueError("selected_listener_not_owned"),
        "sampling": ValueError("selected_gpu_sample_failure"),
        "missing_pid": OSError("process disappeared"),
        "malformed_state": KeyError("MainPID"),
        "timeout": subprocess.TimeoutExpired(["systemctl"], 10),
        "typed_lifecycle": ResourceLifecycleError("qwen4_installation_changed_during_execution"),
    }
    observations = []
    def check():
        observations.append("check")
        if len(observations) == 1:
            raise errors[failure]
    guard = _OwnedReviewGuard(check, tmp_path, "session")
    media = tmp_path / "media.bin"
    media.write_bytes(b"synthetic")
    resource, _, _, _ = installation(tmp_path)
    provider = ReviewEvidenceProvider(
        media_path=media, contract={"source": {"content_sha256": sha256(media.read_bytes()).hexdigest()},
            "native_dialogue": {"decoded_duration_s": 3.}, "source_language": "fr",
            "utterances": [{"id": "a", "source_start": 1., "source_end": 2.}]},
        lifecycle=None, review_resource=resource, visual_resource=resource,
        acoustic_resource=None, review_client=None)
    # Exercise the real collect exception boundary, without media extraction
    # or any provider response.
    provider._visual = lambda *args: guard()
    request = {"kind": "visual", "reference_id": "a", "question": "Describe scene", "focus": "scene"}
    with pytest.raises(ResourceLifecycleError) as exc:
        provider.collect("a", request)
    expected = ("qwen4_installation_changed_during_execution" if failure == "typed_lifecycle"
                else "ninfer_ownership_or_identity_changed")
    assert exc.value.status == expected
    assert guard.failed and provider.cache == {}
    with pytest.raises(ResourceLifecycleError, match="Prior ownership check failed"):
        guard()
    assert observations == ["check"]


def test_application_failure_marker_does_not_forge_ownership_loss(tmp_path):
    from nvidia_transcribe.specialist_runtime import _OwnedReviewGuard
    calls = []
    guard = _OwnedReviewGuard(lambda: calls.append(1), tmp_path, "session")
    guard.mark_failed()
    guard()
    assert guard.failed and calls == [1]


@pytest.mark.parametrize("template_port", [8001, PORT])
def test_session_derivative_replaces_resident_key_without_touching_template(tmp_path, template_port):
    import tomllib
    resource, _, _, config = installation(tmp_path)
    text=config.read_text().replace("port = 8001",f"port = {template_port}\napi_key = \"resident-secret\"")
    config.write_text(text)
    snap=Qwen4Snapshot.observe(resource)
    for key in ("a"*64,"b"*64):
        derived=private_config_text(text,snap.checkpoint,tmp_path/"request.jsonl",api_key=key)
        expected=tomllib.loads(text)
        expected["server"].update(port=PORT,api_key=key)
        expected["logging"]["request_jsonl"]=str(tmp_path/"request.jsonl")
        assert tomllib.loads(derived)==expected
        assert "resident-secret" not in derived and config.read_text()==text
        assert key not in repr(snap.receipt())
    with pytest.raises(ValueError,match="session_key"):
        private_config_text(text,snap.checkpoint,tmp_path/"request.jsonl",api_key="resident-secret")


@pytest.mark.parametrize("fault", [None, "no_auth", "wrong_auth", "no_model_auth", "bad_identity"])
def test_actual_http_readiness_requires_owned_authenticated_binding(monkeypatch,fault):
    import io
    import json
    import urllib.error
    from urllib.parse import urlsplit
    from nvidia_transcribe import specialist_runtime as runtime

    secret="c"*64
    calls=[]
    class Response(io.BytesIO):
        status=200
    class Opener:
        def open(self,req,timeout):
            url=urlsplit(req.full_url)
            assert url.hostname=="127.0.0.1" and url.port==PORT and timeout==3
            auth=req.get_header("Authorization")
            calls.append((url.path,req.get_method(),auth))
            if url.path=="/health":
                assert auth is None
                return Response(b'{"ready":true}')
            if auth=="Bearer "+secret:
                assert url.path=="/v1/models"
                return Response(json.dumps({"data":[{"id":"other" if fault=="bad_identity" else "chat"}]}).encode())
            if req.get_method()=="POST":
                assert req.data==b"{}"
            if ((fault=="no_auth" and auth is None and url.path=="/v1/messages")
                    or (fault=="wrong_auth" and auth is not None and url.path=="/v1/chat/completions")
                    or (fault=="no_model_auth" and url.path=="/v1/models")):
                return Response(b"{}")
            raise urllib.error.HTTPError(req.full_url,401,"Unauthorized",{},io.BytesIO(b"{}"))
    monkeypatch.setattr(runtime.urllib.request,"build_opener",lambda *args:Opener())
    if fault:
        with pytest.raises(ValueError,match="auth_not_enforced|model_identity"):
            runtime._health(secret)
    else:
        expected={"health":200,"models_authenticated":200,
            "missing_credentials":{"/v1/models":401,"/v1/messages":401,"/v1/chat/completions":401},
            "wrong_credentials":{"/v1/models":401,"/v1/messages":401,"/v1/chat/completions":401}}
        assert runtime._health(secret)==expected
        assert calls==[("/health","GET",None),
            ("/v1/models","GET",None),("/v1/models","GET","Bearer invalid-nemovox-session-key"),
            ("/v1/messages","POST",None),("/v1/messages","POST","Bearer invalid-nemovox-session-key"),
            ("/v1/chat/completions","POST",None),("/v1/chat/completions","POST","Bearer invalid-nemovox-session-key"),
            ("/v1/models","GET","Bearer "+secret)]

def test_explicit_non_speculative_profile_has_distinct_execution_identity(tmp_path):
    import tomllib
    resource, _, _, config = installation(tmp_path)
    baseline = Qwen4Snapshot.observe(resource)
    text = config.read_text().replace(
        'backend = "dflash2"\ndraft_tokens = 7\nproposal_head = "full"\nlength_policy = "adaptive"',
        'backend = "none"\ndraft_tokens = 0\nlength_policy = "default"')
    config.write_text(text)
    candidate = Qwen4Snapshot.observe(resource)
    assert candidate.identity != baseline.identity
    assert candidate.binding == baseline.binding
    private = private_config_text(text, candidate.checkpoint, tmp_path/"private.jsonl", api_key="a"*64)
    assert tomllib.loads(private)["speculative"] == tomllib.loads(text)["speculative"]
    with pytest.raises(ValueError, match="changed_during_execution"):
        baseline.check()
    for illegal in ("draft_tokens = 3", "draft_tokens = true", 'draft_tokens = 0\nproposal_head = "full"'):
        config.write_text(text.replace("draft_tokens = 0", illegal))
        assert not available(resource)
        with pytest.raises(ValueError, match="speculative_profile"):
            Qwen4Snapshot.observe(resource)



def test_checkpoint_never_opened_during_snapshot_or_managed_cache_only_exit(tmp_path, monkeypatch):
    from nvidia_transcribe import qwen4_runtime
    from nvidia_transcribe.resource_lifecycle import managed_text_client
    resource, binary, checkpoint, config = installation(tmp_path)
    actual_open = Path.open
    actual_hash = qwen4_runtime.file_sha
    hashed = []

    def guarded_open(path, *args, **kwargs):
        assert path.resolve() != checkpoint, "checkpoint payload read on admission path"
        return actual_open(path, *args, **kwargs)

    def guarded_hash(path):
        assert Path(path).resolve() != checkpoint, "checkpoint payload hash on admission path"
        hashed.append(Path(path))
        return actual_hash(path)

    monkeypatch.setattr(Path, "open", guarded_open)
    monkeypatch.setattr(qwen4_runtime, "file_sha", guarded_hash)
    snapshot = Qwen4Snapshot.observe(resource)
    snapshot.check(content=True)
    with managed_text_client(object(), resource) as client:
        assert client.execution_fingerprint == snapshot.identity
        receipt = client.execution_receipt
        assert receipt["policy"] == "ninfer_qwen4_installation/v5"
        assert receipt["files"]["checkpoint"]["content_verification"] == "not_performed"
        assert "sha256" not in receipt["files"]["checkpoint"]
        assert str(checkpoint) not in repr(receipt)
        assert receipt["files"]["checkpoint"]["stat"]["bytes"] == 7
        assert receipt["files"]["engine"]["sha256"] == actual_hash(binary)
        assert receipt["files"]["config"]["sha256"] == actual_hash(config)
    assert set(hashed) == {binary, config}


@pytest.mark.parametrize("change", ["same_size_write", "replace_same_bytes", "retarget"])
def test_checkpoint_installation_change_invalidates_continuity(tmp_path, change):
    import os
    resource, _, checkpoint, config = installation(tmp_path)
    alias = tmp_path / "model-alias.ninfer"
    alias.symlink_to(checkpoint)
    resource = replace(resource, checkpoint_path=str(alias))
    config.write_text(config.read_text().replace(str(checkpoint), str(alias)))
    old = Qwen4Snapshot.observe(resource)
    before = checkpoint.stat()
    if change == "same_size_write":
        checkpoint.write_bytes(b"model-z")
        os.utime(checkpoint, ns=(before.st_atime_ns, before.st_mtime_ns))
    elif change == "replace_same_bytes":
        other = tmp_path / "replacement"
        other.write_bytes(checkpoint.read_bytes())
        os.utime(other, ns=(before.st_atime_ns, before.st_mtime_ns))
        other.replace(checkpoint)
    else:
        other = tmp_path / "different.ninfer"
        other.write_bytes(checkpoint.read_bytes())
        alias.unlink()
        alias.symlink_to(other)
    with pytest.raises(ValueError, match="changed_during_execution"):
        old.check(content=True)
    fresh = Qwen4Snapshot.observe(resource)
    assert fresh.binding == old.binding
    assert fresh.identity != old.identity
    assert fresh.receipt()["files"]["checkpoint"]["installation_identity"] != old.receipt()["files"]["checkpoint"]["installation_identity"]
    assert fresh.identity == Qwen4Snapshot.observe(resource).identity


def test_checkout_change_without_rebuild_does_not_stop_or_reidentify(tmp_path, monkeypatch):
    # The source checkout is a diagnostic: a pull that leaves the built engine
    # and config unchanged changes nothing that runs.
    from nvidia_transcribe import qwen4_runtime
    resource, binary, _, _ = installation(tmp_path)
    head = {"commit": "a" * 40}
    monkeypatch.setattr(qwen4_runtime, "source_observation", lambda cwd: dict(head))
    old = Qwen4Snapshot.observe(resource)
    head["commit"] = "b" * 40
    old.check(content=True)
    fresh = Qwen4Snapshot.observe(resource)
    assert fresh.identity == old.identity
    assert old.receipt()["observed_source"]["commit"] == "a" * 40
    # A rebuilt engine is still caught by content.
    binary.write_bytes(b"engine-b")
    with pytest.raises(ValueError, match="changed_during_execution"):
        old.check(content=True)

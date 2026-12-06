"""CPU-only rolling installation identity and request-log isolation."""
from dataclasses import replace
from pathlib import Path

import pytest

from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.qwen4_runtime import Qwen4Snapshot, private_config_text, available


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
    resource = replace(load_model_resources(environ={}).resolve("translation_review"),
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
    assert later.receipt()["files"]["checkpoint"]["sha256"] != after.receipt()["files"]["checkpoint"]["sha256"]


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
    out = private_config_text(snap.config_text,snap.checkpoint,tmp_path/"private.jsonl")
    expected = tomllib.loads(original)
    expected["logging"]["request_jsonl"] = str(tmp_path/"private.jsonl")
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
    with pytest.raises(ValueError, match="dflash2_required"):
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
    actual = load_model_resources(environ={}).resolve("translation_review")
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

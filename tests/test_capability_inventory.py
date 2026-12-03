import hashlib
import json
from types import SimpleNamespace

import pytest

from scripts import capability_inventory as inv


def test_full_manifest_binds_weights_and_metadata(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"synthetic weights")
    (tmp_path / "config.json").write_text("{}")
    first = inv.manifest(tmp_path, full=True)
    assert first["status"] == "content_hashed"
    by_path = {row["path"]: row for row in first["files"]}
    assert by_path["model.safetensors"]["sha256"] == hashlib.sha256(b"synthetic weights").hexdigest()
    (tmp_path / "model.safetensors").write_bytes(b"different")
    assert inv.manifest(tmp_path, full=True)["manifest_sha256"] != first["manifest_sha256"]


def test_metadata_only_not_weight_identity(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "tokenizer_config.json").write_text("{}")
    result = inv.manifest(tmp_path)
    assert result["status"] == "metadata_only"
    files = {row["path"]: row for row in result["files"]}
    assert files["model.safetensors"]["sha256"] is None
    assert files["tokenizer_config.json"]["sha256"] is not None


def test_missing_and_outside_symlink_are_not_complete(tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.write_text("synthetic secret")
    (root / "link").symlink_to(outside)
    assert inv.manifest(root, full=True)["status"] == "partial"
    assert inv.manifest(root / "missing", full=True)["status"] == "unavailable"


def test_hf_blob_link_inside_admitted_model_root(tmp_path):
    root = tmp_path / "models"
    root.mkdir()
    checkpoint = root / "snapshot"
    checkpoint.mkdir()
    blob = root / "blob"
    blob.write_bytes(b"synthetic")
    (checkpoint / "model.safetensors").symlink_to(blob)
    assert inv.manifest(checkpoint, full=True, model_root=root)["status"] == "content_hashed"


def test_directory_symlink_not_silently_ignored(tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    (root / "sub").symlink_to(tmp_path, target_is_directory=True)
    assert inv.manifest(root, full=True)["status"] == "partial"


def test_endpoint_projection_does_not_export_credentials():
    resource = SimpleNamespace(name="text", adapter="openai_chat", model="chat",
        device=None, checkpoint_path=None, worker_python=None,
        endpoint="http://user:synthetic-secret@127.0.0.1:8001/private?token=synthetic-secret",
        api_key_env="SYNTHETIC_KEY", fingerprint=lambda: "digest")
    result = inv.resource_projection(resource)
    assert result["endpoint"] == {"scheme": "http", "loopback": True, "port": 8001}
    assert result["credential_configured"] is True
    assert "synthetic-secret" not in json.dumps(result)
    assert "SYNTHETIC_KEY" not in json.dumps(result)


def test_private_output_no_overwrite(tmp_path, monkeypatch):
    tmp_path.chmod(0o700)
    monkeypatch.setattr(inv, "collect", lambda *args: {"schema": inv.SCHEMA})
    output = tmp_path / "result.json"
    assert inv.main(["--output", str(output)]) == 0
    assert output.stat().st_mode & 0o777 == 0o600
    with pytest.raises(SystemExit):
        inv.main(["--output", str(output)])
    assert json.loads(output.read_text()) == {"schema": inv.SCHEMA}


def test_public_output_parent_rejected(tmp_path, monkeypatch):
    tmp_path.chmod(0o755)
    monkeypatch.setattr(inv, "collect", lambda *args: pytest.fail("must not collect"))
    with pytest.raises(SystemExit):
        inv.main(["--output", str(tmp_path / "result.json")])

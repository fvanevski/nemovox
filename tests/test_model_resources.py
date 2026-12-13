"""CPU coverage of role/resource validation, precedence, and identity."""
import json

import pytest

from nvidia_transcribe.model_resources import (
    ResourceConfigError, load_model_resources,
)


def _file(tmp_path, payload):
    path = tmp_path / "model-resources.local.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_default_resource_roles_preserve_current_local_services():
    reg = load_model_resources(environ={})
    assert reg.resolve("asr").adapter == "moss_events"
    assert reg.resolve("asr").endpoint is None
    assert reg.resolve("asr").device == "cuda:0"
    assert {"source_refinement", "text_translation"}.isdisjoint(reg.roles)
    assert "text_local" not in reg.resources
    assert reg.resolve("translation_review").adapter == "ninfer_qwen4"
    assert reg.resolve("visual_inspection") == reg.resolve("translation_review")
    assert "speech_activity" not in reg.roles


def test_configured_reasoning_binding_is_single_and_cannot_be_overridden(tmp_path):
    path = _file(tmp_path, {
        "version": 1,
        "resources": {"reviewer": {"adapter": "ninfer_qwen4", "endpoint": "http://127.0.0.1:18082/v1", "model": "chat"}},
        "roles": {"translation_review": "reviewer"},
    })
    reg = load_model_resources(path, environ={})
    assert reg.resolve("translation_review").name == "reviewer"
    assert reg.resolve("visual_inspection") == reg.resolve("translation_review")
    with pytest.raises(ResourceConfigError, match="configured Qwen4"):
        reg.resolve("translation_review", resource_name="qwen4_local")


@pytest.mark.parametrize("document", [
    {"version": 2},
    {"version": 1, "roles": {"unexpected": "text_local"}},
    {"version": 1, "roles": {"source_refinement": "moss_local"}},
    {"version": 1, "roles": {"text_translation": "missing"}},
    {"version": 1, "roles": {"text_translation": ["unhashable"]}},
    {"version": 1, "roles": {"text_translation": ""}},
    {"version": 1, "resources": {"malformed": {"adapter": "ninfer_qwen4", "endpoint": "file:///x", "model": "chat"}}},
    {"version": 1, "resources": {"x": {"adapter": "ninfer_qwen4", "endpoint": "http://user:pass@host/v1", "model": "chat"}}},
    {"version": 1, "resources": {"x": {"adapter": "ninfer_qwen4", "endpoint": "http://host:bad/v1", "model": "chat"}}},
    {"version": 1, "resources": {"x": {"adapter": "ninfer_qwen4", "endpoint": "http://host/v1", "model": "chat", "token": "secret"}}},
    {"version": 1, "resources": {"x": {"adapter": "qwen_forced_aligner", "checkpoint_path": "/nope", "worker_python": "/nope", "device": "cuda:2"}}},
])
def test_invalid_resource_config_fails_closed(tmp_path, document):
    with pytest.raises(ResourceConfigError):
        load_model_resources(_file(tmp_path, document), environ={})


def test_local_path_check_is_lazy_and_explicit(tmp_path):
    path = _file(tmp_path, {"version": 1, "resources": {
        "moss_local": {"checkpoint_path": str(tmp_path / "missing")}}})
    reg = load_model_resources(path, environ={})
    assert reg.resolve("asr").checkpoint_path.endswith("missing")
    with pytest.raises(ResourceConfigError, match="unavailable"):
        reg.resolve("asr", require_local_paths=True)


def test_safe_bindings_and_credentials_never_expose_values():
    reg = load_model_resources(environ={})
    for value in reg.public_bindings().values():
        assert set(value) == {"resource", "adapter", "fingerprint"}
        assert "workspace" not in str(value)
    with pytest.raises(ResourceConfigError, match="Unknown task role"):
        reg.resolve("make_coffee")


def test_overrides_do_not_mutate_registry():
    reg = load_model_resources(environ={})
    orig = reg.resolve("translation_review")
    with pytest.raises(ResourceConfigError, match="endpoint/model overrides"):
        reg.resolve("translation_review", endpoint="http://localhost:8444/v1")
    assert reg.resolve("translation_review") == orig


@pytest.mark.parametrize("key", ["TEXT_BASE_URL", "TEXT_MODEL"])
def test_explicit_empty_env_override_fails_closed(key):
    with pytest.raises(ResourceConfigError, match="Retired generic text"):
        load_model_resources(environ={key: " "})


@pytest.mark.parametrize("key", ["SWIFTU_BASE_URL", "SWIFTU_MODEL"])
def test_retired_text_environment_alias_fails_closed(key):
    with pytest.raises(ResourceConfigError, match="Retired SWIFTU"):
        load_model_resources(environ={key: "old-value"})


@pytest.mark.parametrize("adapter,fields", [
    ("titanet", {"model": "titanet_small", "device": "cuda:0"}),
    ("titanet", {"model": "titanet_small", "checkpoint_path": "/some/checkpoint"}),
    ("openai_chat", {"model": "chat", "endpoint": "http://localhost:8001/v1", "device": "cuda:0"}),
    ("openai_chat", {"model": "chat", "endpoint": "http://localhost:8001/v1", "worker_python": "/tmp/python"}),
    ("riva_worker", {"checkpoint_path": "/tmp/riva", "worker_python": "/tmp/python", "device": "not-a-device"}),
    ("qwen_forced_aligner", {"checkpoint_path": "/tmp/qwen", "worker_python": "/tmp/python", "api_key_env": "TOKEN"}),
    ("nemotron_ctc", {"model": "asr", "endpoint": "http://localhost:8190/v1", "device": "cpu"}),
])
def test_rejects_unsupported_adapter_fields_and_silent_device_fallback(tmp_path, adapter, fields):
    path = _file(tmp_path, {"version": 1, "resources": {"invalid_resource": {"adapter": adapter, **fields}}})
    with pytest.raises(ResourceConfigError):
        load_model_resources(path, environ={})


def test_translation_review_requires_selected_adapter_and_rejects_retired_role(tmp_path):
    registry = load_model_resources(environ={})
    review = registry.resolve("translation_review")
    assert review.adapter == "ninfer_qwen4"
    assert review.name == "qwen4_local"
    with pytest.raises(ResourceConfigError):
        load_model_resources(_file(tmp_path, {"version": 1, "roles": {"translation_review": "text_local"}}), environ={})
    with pytest.raises(ResourceConfigError):
        load_model_resources(_file(tmp_path, {"version": 1, "roles": {"riva_translation": "text_local"}}), environ={})




@pytest.mark.parametrize("key", ["ASR_MODEL", "ASR_BASE_URL"])
def test_retired_recognition_environment_rejected(key):
    with pytest.raises(ResourceConfigError):
        load_model_resources(environ={key: "old"})


def test_optional_activity_explicit_cpu(tmp_path):
    spec = {"adapter": "firered_aed", "model": "FireRed AED",
            "checkpoint_path": "/local/model", "worker_python": "/local/python", "device": "cpu"}
    doc = {"version": 1, "resources": {"detector": spec}, "roles": {"speech_activity": "detector"}}
    assert load_model_resources(_file(tmp_path, doc), environ={}).resolve("speech_activity").device == "cpu"
    spec["device"] = "cuda:0"
    with pytest.raises(ResourceConfigError):
        load_model_resources(_file(tmp_path, doc), environ={})


def test_retired_condensation_role_is_not_admitted(tmp_path):
    path = _file(tmp_path, {"version": 1, "roles": {"subtitle_condensation": "text_local"}})
    with pytest.raises(ResourceConfigError, match="Unknown roles"):
        load_model_resources(path, environ={})


@pytest.mark.parametrize("role", ["source_refinement", "text_translation"])
def test_retired_roles_are_not_resolvable(role):
    with pytest.raises(ResourceConfigError, match="Unknown task role"):
        load_model_resources(environ={}).resolve(role)


def test_generic_adapter_rejected_even_when_unbound(tmp_path):
    path = _file(tmp_path, {"version": 1, "resources": {
        "old": {"adapter": "openai_chat", "endpoint": "http://127.0.0.1:8001/v1", "model": "chat"}}})
    with pytest.raises(ResourceConfigError, match="unknown adapter"):
        load_model_resources(path, environ={})


@pytest.mark.parametrize("endpoint", ["http://127.0.0.1:9000/v1", "http://localhost:18082/v1", "http://127.0.0.1:8001/v1", "https://remote.example/v1"])
def test_qwen_endpoint_is_exact(tmp_path, endpoint):
    path = _file(tmp_path, {"version": 1, "resources": {"qwen4_local": {"endpoint": endpoint}}})
    with pytest.raises(ResourceConfigError, match="exact owned loopback"):
        load_model_resources(path, environ={})

"""Deterministic lifecycle admission and shared lease regressions."""
import json

import pytest

from nvidia_transcribe.model_resources import ModelResource, load_model_resources
from nvidia_transcribe import resource_lifecycle as lifecycle


@pytest.fixture
def manager(tmp_path):
    path = tmp_path / "lifecycle.json"
    path.write_text(json.dumps({"version": 1, "services": {}}))
    return lifecycle.ModelLifecycle(config_path=path, lock_path=tmp_path / "locks" / "models.lock")


@pytest.mark.parametrize("surface", ["inspect", "endpoint", "client"])
def test_external_generic_resource_rejected_without_host_access(manager, monkeypatch, surface):
    resource = ModelResource("old", "openai_chat", model="chat", endpoint="http://127.0.0.1:8001/v1")
    monkeypatch.setattr(manager, "_lock", lambda **kw: pytest.fail("Generic resource attempted acquisition"))
    if surface == "inspect":
        with pytest.raises(lifecycle.ResourceLifecycleError, match="openai_chat"):
            manager.inspect(resource)
    elif surface == "endpoint":
        with pytest.raises(lifecycle.ResourceLifecycleError, match="openai_chat"):
            with manager.endpoint(resource):
                pytest.fail("External resource admitted")
    else:
        with pytest.raises(ValueError, match="wire protocol"):
            with lifecycle.managed_text_client(manager, resource):
                pytest.fail("External client admitted")


def test_empty_lifecycle_config_has_no_service_authority(manager):
    assert lifecycle._service_config(manager.config_path) is None


def test_idle_recovery_remains_journal_bound(manager, monkeypatch):
    from nvidia_transcribe import owned_model_unit
    calls = []
    monkeypatch.setattr(owned_model_unit, "recover_selected", lambda path: calls.append(path))
    assert manager.reconcile_idle_owned() == {"status": "idle_reconciled"}
    assert calls == [manager.selected_journal]


@pytest.mark.parametrize("document", [
    {"version": 3, "services": {}},
    {"version": 1, "services": []},
    {"version": 1, "services": {"text_local": {"unit": "unrelated.service"}}},
    {"version": 1, "services": {"text_local": {"unit": "nemovox-explicit-text.service", "startup_timeout_s": 0}}},
    {"version": 1, "services": {"text_local": {"unit": "nemovox-explicit-text.service", "device": "cpu"}}},
])
def test_invalid_config_fails_closed(tmp_path, document):
    config = tmp_path / "invalid.json"
    config.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(lifecycle.ResourceLifecycleError) as error:
        lifecycle._service_config(config)
    assert error.value.status == "invalid_lifecycle_config"


def test_worker_requires_gpu_capacity_and_never_implicitly_uses_cpu(manager, monkeypatch):
    monkeypatch.setattr(lifecycle, "_free_vram_mb", lambda: 3000)
    with pytest.raises(lifecycle.ResourceLifecycleError) as error:
        with manager.worker(resource_name="hy_mt3_local"):
            pass
    assert error.value.status == "gpu_capacity_blocked"
    monkeypatch.setattr(lifecycle, "_free_vram_mb", lambda: 10000)
    with manager.worker(resource_name="hy_mt3_local"):
        pass


def test_offline_constructor_never_reads_invalid_lifecycle_config(tmp_path):
    # The rerender path instantiates a manager but never acquires a model.
    missing = tmp_path / "missing.json"
    manager = lifecycle.ModelLifecycle(config_path=missing, lock_path=tmp_path / "no-touch.lock")
    assert not (tmp_path / "no-touch.lock").exists()
    with pytest.raises(lifecycle.ResourceLifecycleError) as error:
        with manager.worker(resource_name="hy_mt3_local"):
            pytest.fail("Invalid lifecycle configuration admitted")
    assert error.value.status == "invalid_lifecycle_config"


def test_lock_restores_sigterm_handler_and_rejects_symlink(tmp_path):
    import signal
    manager = lifecycle.ModelLifecycle(lock_path=tmp_path / "resources.lock")
    prior = signal.getsignal(signal.SIGTERM)
    with pytest.raises(KeyboardInterrupt):
        with manager._lock():
            handler = signal.getsignal(signal.SIGTERM)
            assert callable(handler)
            handler(signal.SIGTERM, None)
    assert signal.getsignal(signal.SIGTERM) is prior
    assert manager.lock_path.is_file()

    manager.lock_path.unlink()
    destination = tmp_path / "other-file"
    destination.write_text("preserve", encoding="utf-8")
    manager.lock_path.symlink_to(destination)
    with pytest.raises(lifecycle.ResourceLifecycleError) as error:
        with manager._lock():
            pass
    assert error.value.status == "resource_lock_unavailable"
    assert destination.read_text(encoding="utf-8") == "preserve"


def test_resource_lease_wait_is_bounded(tmp_path, monkeypatch):
    import fcntl
    import os
    lock = tmp_path / "busy.lock"
    fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monkeypatch.setenv("NEMOVOX_LIFECYCLE_LOCK_TIMEOUT_S", "0.1")
        contender = lifecycle.ModelLifecycle(lock_path=lock)
        with pytest.raises(lifecycle.ResourceLifecycleError) as error:
            with contender._lock():
                pass
        assert error.value.status == "resource_lease_timeout"
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def test_reconcile_does_not_preempt_another_cli_lease(manager, monkeypatch):
    import fcntl
    import os
    manager.lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(manager.lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from nvidia_transcribe import owned_model_unit
        monkeypatch.setattr(owned_model_unit, "recover_selected", lambda *args: pytest.fail("Recovery may not preempt a running stage"))
        assert manager.reconcile_idle_owned() == {"status": "active_model_stage"}
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)



def test_cuda_worker_shortens_shared_lease_wait_without_preemption(manager, monkeypatch):
    monkeypatch.setattr(lifecycle, "_free_vram_mb", lambda: 20000)
    monkeypatch.setenv("NEMOVOX_LIFECYCLE_LOCK_TIMEOUT_S", "1")
    contender = lifecycle.ModelLifecycle(lock_path=manager.lock_path)
    with manager.worker(resource_name="whisper_local", lock_timeout_s=.1):
        with pytest.raises(lifecycle.ResourceLifecycleError) as error:
            with contender.worker(resource_name="hy_mt3_local", lock_timeout_s=.01):
                pytest.fail("Worker preempted active shared lease")
        assert error.value.status == "resource_lease_timeout"
    with contender.worker(resource_name="whisper_local", lock_timeout_s=.1):
        pass


@pytest.mark.parametrize("override", [-1., float("nan"), float("inf"), True])
def test_invalid_lease_wait_override_rejected(manager, override):
    with pytest.raises(lifecycle.ResourceLifecycleError) as error:
        with manager.worker(resource_name="whisper_local", lock_timeout_s=override):
            pytest.fail("Invalid override admitted")
    assert error.value.status == "invalid_lifecycle_lock_timeout"


def test_retired_application_review_unit_is_not_admitted(tmp_path):
    path = tmp_path / "lifecycle.json"
    path.write_text(json.dumps({"version": 1, "services": {"text_local": {
        "unit": "nemovox-text-review.service"}}}))
    with pytest.raises(lifecycle.ResourceLifecycleError) as exc:
        lifecycle._service_config(path)
    assert exc.value.status == "invalid_lifecycle_config"

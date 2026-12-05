"""CPU-only tests of the selected specialist compiler-cache boundary."""
from pathlib import Path

import pytest

from nvidia_transcribe import specialist_cache as cache


def identity(**changes):
    return {"schema": "nemovox-specialist-compile-cache/v1",
            "driver": "driver-a", "runtime": "runtime-a", **changes}


def test_namespace_persists_across_private_job_lifetimes(tmp_path):
    root = tmp_path / "cache"
    a, first = cache.prepare_cache(root, "hy_mt3_worker", identity(), tmp_path / "job-a")
    assert not any(first["preexisting_entries"].values())
    p = Path(a["TRITON_CACHE_DIR"]) / "compiled-artifact"
    p.write_bytes(b"test-cache")
    b, second = cache.prepare_cache(root, "hy_mt3_worker", identity(), tmp_path / "job-b")
    assert first["namespace_key"] == second["namespace_key"]
    assert first["namespace"] == second["namespace"]
    assert second["preexisting_entries"]["TRITON_CACHE_DIR"]
    assert p.read_bytes() == b"test-cache"
    for var in cache.CACHE_DIRS:
        assert a[var] == b[var]
        assert Path(a[var]).is_relative_to(root / "nemovox")
    assert a["VLLM_ASSETS_CACHE"] != b["VLLM_ASSETS_CACHE"]
    assert Path(a["VLLM_ASSETS_CACHE"]).is_relative_to(tmp_path / "job-a")


def test_namespace_invalidates_runtime_or_driver_and_separates_models(tmp_path):
    root = tmp_path / "cache"
    job = tmp_path / "job"
    _, a = cache.prepare_cache(root, "hy_mt3_worker", identity(), job)
    _, b = cache.prepare_cache(root, "hy_mt3_worker", identity(driver="driver-b"), job)
    _, c = cache.prepare_cache(root, "hy_mt3_worker", identity(runtime="runtime-b"), job)
    _, d = cache.prepare_cache(root, "plamo_worker", identity(), job)
    assert len({x["namespace"] for x in (a, b, c, d)}) == 4


def test_refuses_symlink_namespace_without_touching_target(tmp_path):
    root = tmp_path / "cache"
    root.mkdir()
    target = tmp_path / "elsewhere"
    target.mkdir()
    (root / "nemovox").symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="directory_type"):
        cache.prepare_cache(root, "hy_mt3_worker", identity(), tmp_path / "job")
    assert list(target.iterdir()) == []


def test_refuses_group_writable_private_namespace(tmp_path):
    root = tmp_path / "cache"
    root.mkdir()
    path = root / "nemovox"
    path.mkdir()
    path.chmod(0o770)
    with pytest.raises(ValueError, match="private_directory"):
        cache.prepare_cache(root, "hy_mt3_worker", identity(), tmp_path / "job")
    assert path.stat().st_mode & 0o777 == 0o770


def test_configure_cache_sets_only_selected_cache_environment(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import os

    monkeypatch.setattr(cache, "CACHE_ROOT", tmp_path / "cache")
    monkeypatch.setattr(cache, "runtime_identity", lambda adapter, versions: identity())
    # Avoid modifying the interpreter's real module table, including torch
    # imports by unrelated tests in the full CPU suite.
    monkeypatch.setattr(cache, "sys", SimpleNamespace(modules={}))
    preserved = {"HOME": "/private/job/home", "HF_HOME": "/private/job/hf",
                 "XDG_CACHE_HOME": "/private/job/cache", "TMPDIR": "/private/job"}
    for k, v in preserved.items():
        monkeypatch.setenv(k, v)
    for k in (*cache.CACHE_DIRS, "VLLM_ASSETS_CACHE"):
        monkeypatch.setenv(k, "/unused")
    receipt = cache.configure_cache("hy_mt3_worker", {}, tmp_path / "job")
    assert all(os.environ[k] == v for k, v in preserved.items())
    assert all(os.environ[k] == v for k, v in receipt["configured_environment"].items())
    monkeypatch.setattr(cache, "sys", SimpleNamespace(modules={"vllm": object()}))
    with pytest.raises(ValueError, match="engine_imported_before_configuration"):
        cache.configure_cache("hy_mt3_worker", {}, tmp_path / "job")

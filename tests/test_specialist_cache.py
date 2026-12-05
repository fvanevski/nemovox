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
    for k in (*cache.CACHE_DIRS, *cache.CACHE_POLICY, "VLLM_ASSETS_CACHE"):
        monkeypatch.setenv(k, "/unused")
    receipt = cache.configure_cache("hy_mt3_worker", {}, tmp_path / "job")
    assert all(os.environ[k] == v for k, v in preserved.items())
    assert all(os.environ[k] == v for k, v in receipt["configured_environment"].items())
    monkeypatch.setattr(cache, "sys", SimpleNamespace(modules={"vllm": object()}))
    with pytest.raises(ValueError, match="engine_imported_before_configuration"):
        cache.configure_cache("hy_mt3_worker", {}, tmp_path / "job")


def test_driver_and_startup_plan_policy(tmp_path):
    env, receipt = cache.prepare_cache(tmp_path / "cache", "hy_mt3_worker",
                                       identity(), tmp_path / "job")
    assert env["TORCH_CUDA_ARCH_LIST"] == "12.0"
    assert env["CUDA_CACHE_MAXSIZE"] == "4294967296"
    assert env["VLLM_ENABLE_STARTUP_PLAN"] == "1"
    assert Path(env["CUDA_CACHE_PATH"]) == Path(receipt["namespace"]) / "cuda"


def test_overlay_content_addressed_publication_and_reuse(tmp_path, monkeypatch):
    import shutil

    package = tmp_path / "installed" / "vllm"
    a, b = cache.vllm_sources(package)
    a.parent.mkdir(parents=True)
    a.write_bytes(b"old-base")
    b.write_bytes(b"old-utils")
    extra = package / "extension.so"
    extra.write_bytes(b"native-code")
    monkeypatch.setattr(cache, "has_fix", lambda x, y: False)
    monkeypatch.setattr(cache, "patch_sources", lambda x, y: (b"patched-base", b"patched-utils"))
    builds = []

    def fake_build(root):
        builds.append(root)
        dest = root / "overlay"
        dest.mkdir(mode=0o700)
        shutil.copytree(package, dest / "vllm")
        pa, pb = cache.vllm_sources(dest / "vllm")
        pa.write_bytes(b"patched-base")
        pb.write_bytes(b"patched-utils")
        return dest, {}

    monkeypatch.setattr(cache, "host_overlay", fake_build)
    identity = cache.digest(cache.package_inventory(package))
    root = tmp_path / "cache"
    path1, proof1 = cache.prepare_stable_overlay(root, package, identity)
    path2, proof2 = cache.prepare_stable_overlay(root, package, identity)
    assert path1 == path2 and proof1["reused"] is False and proof2["reused"] is True
    assert len(builds) == 1 and a.read_bytes() == b"old-base"
    assert proof1["overlay_package_sha256"] == proof2["overlay_package_sha256"]
    # Every copied executable/data file is checked, not just the patched two.
    (path1 / "vllm" / "extension.so").write_bytes(b"changed-code")
    with pytest.raises(ValueError, match="cached_bytes"):
        cache.prepare_stable_overlay(root, package, identity)
    extra.write_bytes(b"new-native-code")
    with pytest.raises(ValueError, match="source_changed"):
        cache.prepare_stable_overlay(root, package, identity)
    changed = cache.digest(cache.package_inventory(package))
    path3, proof3 = cache.prepare_stable_overlay(root, package, changed)
    assert path3 != path1 and proof3["reused"] is False


def test_overlay_refuses_partial_or_linked_copy(tmp_path, monkeypatch):
    package = tmp_path / "vllm"
    a, b = cache.vllm_sources(package)
    a.parent.mkdir(parents=True)
    a.write_bytes(b"old-base")
    b.write_bytes(b"old-utils")
    monkeypatch.setattr(cache, "has_fix", lambda x, y: False)
    monkeypatch.setattr(cache, "patch_sources", lambda x, y: (b"patched-base", b"patched-utils"))

    def incomplete_build(root):
        dest = root / "overlay"
        dest.mkdir(mode=0o700)
        pa, pb = cache.vllm_sources(dest / "vllm")
        pa.parent.mkdir(parents=True)
        pa.write_bytes(b"patched-base")
        pb.symlink_to(b)
        return dest, {}

    monkeypatch.setattr(cache, "host_overlay", incomplete_build)
    root = tmp_path / "cache"
    with pytest.raises(ValueError, match="overlay_file"):
        cache.prepare_stable_overlay(root, package, cache.digest(cache.package_inventory(package)))
    assert list((root / "nemovox" / "overlays").glob("*/overlay")) == []


def test_effective_graph_settings_discriminate_cache_namespace(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from nvidia_transcribe.specialist_profiles import execution_settings

    monkeypatch.setattr(cache, "CACHE_ROOT", tmp_path / "cache")
    monkeypatch.setattr(cache, "runtime_identity", lambda adapter, versions: identity())
    monkeypatch.setattr(cache, "sys", SimpleNamespace(modules={}))
    for k in (*cache.CACHE_DIRS, *cache.CACHE_POLICY, "VLLM_ASSETS_CACHE"):
        monkeypatch.setenv(k, "/unused")
    base = cache.configure_cache("hy_mt3_worker", {}, tmp_path / "job",
                                 settings=execution_settings("hy_mt3_worker"))
    full = cache.configure_cache("hy_mt3_worker", {}, tmp_path / "job",
                                 settings=execution_settings("hy_mt3_worker", "FULL_AND_PIECEWISE"))
    none = cache.configure_cache("hy_mt3_worker", {}, tmp_path / "job",
                                 settings=execution_settings("hy_mt3_worker", "NONE"))
    assert base["namespace"] == full["namespace"]
    assert full["namespace"] != none["namespace"]


def test_copied_overlay_cannot_adopt_unverified_bytecode(tmp_path):
    package = tmp_path / "vllm"
    package.mkdir()
    (package / "module.py").write_text("pass", encoding="utf-8")
    cache_dir = package / "__pycache__"
    cache_dir.mkdir()
    (cache_dir / "module.pyc").write_bytes(b"unchecked-bytecode")
    assert set(cache.package_inventory(package)) == {"module.py"}
    with pytest.raises(ValueError, match="overlay_unverified_code"):
        cache.package_inventory(package, copied=True)

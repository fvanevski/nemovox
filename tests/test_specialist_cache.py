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




def test_compiled_code_does_not_depend_on_the_callers_shell(tmp_path, monkeypatch):
    """A new terminal's PATH once forced a four-minute recompile of an unchanged model."""
    from types import SimpleNamespace
    from nvidia_transcribe import specialist_runtime
    seen = []
    for n, path in enumerate(("/session-1/bin:/usr/bin", "/session-2/bin:/usr/bin")):
        monkeypatch.setenv("PATH", path)
        monkeypatch.setenv("CUDA_HOME", "/opt/cuda")
        # What importing cv2 does to this process.
        monkeypatch.setenv("LD_LIBRARY_PATH", "/site-packages/cv2/../../lib64:/opt/cuda/lib64" if n else "/opt/cuda/lib64")
        root = tmp_path / str(n)
        root.mkdir()
        argv = specialist_runtime._worker_argv(SimpleNamespace(worker_python="/py"), root)
        seen.append([a for a in argv if a.startswith(("PATH=", "CUDA_HOME=", "LD_LIBRARY_PATH="))])
    assert seen[0] == seen[1] == ["CUDA_HOME=/opt/cuda", "LD_LIBRARY_PATH=/opt/cuda/lib64",
                                  "PATH=/usr/local/bin:/usr/bin:/bin"]


def test_only_inputs_to_compiled_code_select_a_namespace(tmp_path, monkeypatch):
    package = tmp_path / "vllm"
    package.mkdir()
    (package / "a.py").write_text("one")
    monkeypatch.setattr(cache, "installed_vllm", lambda: package)
    monkeypatch.setattr(cache, "capture", lambda argv: "1, GPU, uuid")
    monkeypatch.setattr(cache, "_tool", lambda name, path=None: [name, "v1"])
    first = cache.runtime_identity("hy_mt3_worker", {"vllm": "1"})
    assert "kernel" not in first and "worker_sources" not in first
    assert cache.runtime_identity("hy_mt3_worker", {"vllm": "1"}) == first
    changes = (lambda: (package / "a.py").write_text("two"),
               lambda: monkeypatch.setattr(cache, "capture", lambda argv: "2, GPU, uuid"),
               lambda: monkeypatch.setattr(cache, "_tool", lambda name, path=None: [name, "v2" if name == "c++" else "v1"]),
               lambda: monkeypatch.setattr(cache, "_tool", lambda name, path=None: [name, "v2" if name == "nvcc" else "v1"]))
    seen = [first]
    for change in changes:
        change()
        seen.append(cache.runtime_identity("hy_mt3_worker", {"vllm": "1"}))
    assert len({cache.digest(x) for x in seen}) == 5
    assert first["cache_policy"] == cache.CACHE_POLICY and first["selected_settings"]


def test_the_toolkit_is_found_without_cuda_home(tmp_path, monkeypatch):
    from nvidia_transcribe import specialist_runtime
    nvcc = tmp_path / "cuda" / "bin" / "nvcc"
    nvcc.parent.mkdir(parents=True)
    nvcc.write_text("#!/bin/sh\n")
    nvcc.chmod(0o755)
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)
    shim = tmp_path / "shims" / "nvcc"
    shim.parent.mkdir()
    (tmp_path / "sccache").write_text("#!/bin/sh\n")
    (tmp_path / "sccache").chmod(0o755)
    shim.symlink_to(tmp_path / "sccache")
    monkeypatch.setenv("PATH", str(shim.parent))
    assert specialist_runtime.cuda_home() is None
    monkeypatch.setenv("PATH", f"{shim.parent}:{nvcc.parent}")
    assert specialist_runtime.cuda_home() == str(tmp_path / "cuda")
    monkeypatch.setenv("CUDA_PATH", "/other")
    assert specialist_runtime.cuda_home() == "/other"
    monkeypatch.setenv("CUDA_HOME", "/opt/cuda")
    assert specialist_runtime.cuda_home() == "/opt/cuda"


def test_checkpoint_bytes_are_hashed_once_per_installation(tmp_path, monkeypatch):
    import copy
    import hashlib
    import json
    import os
    from nvidia_transcribe import selected_models as m
    root = tmp_path / "model"
    root.mkdir()
    weights = root / "weights.bin"
    weights.write_bytes(b"weights")
    files = [{"path": "weights.bin", "size_bytes": 7, "lfs_sha256": hashlib.sha256(b"weights").hexdigest(),
              "git_blob_sha1": None}]
    spec = {**copy.deepcopy(m.MT["hy_mt3_worker"]), "destination": str(root),
            "manifest": {"sha": m.digest(files), "bytes": 7}}
    monkeypatch.setitem(m.MT, "hy_mt3_worker", spec)
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({"artifacts": [{**{k: spec[k] for k in ("id", "repo", "revision", "destination")},
        "status": "metadata_verified", "private": False, "gated": False, "files": files,
        "manifest_sha256": m.digest(files), "selected_bytes": 7}]}))
    metadata.chmod(0o600)
    monkeypatch.setattr(m, "METADATA_SHA256", m.file_sha(metadata))
    record = tmp_path / "record.json"
    admit = lambda: m.admit_mt("hy_mt3_worker", str(root), metadata, record)[1]
    assert admit() is True and admit() is False
    # Same size and restored mtime still changes ctime: the bytes are read and refused.
    before = weights.stat()
    weights.write_bytes(b"WEIGHTS")
    os.utime(weights, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(ValueError, match="lfs_content_mismatch"):
        admit()
    weights.write_bytes(b"weights")
    assert admit() is True and admit() is False
    # An unexpected file is refused without needing a hash.
    (root / "extra.py").write_text("x")
    with pytest.raises(ValueError, match="unexpected_artifact_file"):
        admit()
    (root / "extra.py").unlink()
    # A record that is unreadable, or readable by others, proves nothing.
    record.write_text("{")
    assert admit() is True
    record.chmod(0o644)
    assert admit() is True and admit() is False

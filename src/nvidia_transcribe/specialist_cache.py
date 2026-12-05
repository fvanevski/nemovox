"""Private, persistent compiler caches for admitted specialist workers.

These are executable-code caches, not translation checkpoints. The owner
trusts the generated contents; never adopt another user's or model's cache.
"""
from __future__ import annotations

import importlib.metadata as md
import importlib.util
import os
from pathlib import Path
import platform
import hashlib
import tempfile
import stat
import sys

from nvidia_transcribe.owned_model_unit import capture
from nvidia_transcribe.selected_models import MT, digest, file_sha, require, selected_identity
from nvidia_transcribe.specialist_rope import vllm_sources, has_fix, patch_sources, host_overlay

CACHE_ROOT = Path("/workspace/.cache/models/vllm")
CACHE_DIRS = {
    "VLLM_CACHE_ROOT": "vllm",
    "TRITON_CACHE_DIR": "triton",
    "TORCHINDUCTOR_CACHE_DIR": "torchinductor",
    "FLASHINFER_WORKSPACE_BASE": "flashinfer",
    "CUDA_CACHE_PATH": "cuda",
}
CACHE_POLICY = {
    "TORCH_CUDA_ARCH_LIST": "12.0",
    "CUDA_CACHE_MAXSIZE": "4294967296",
    "VLLM_ENABLE_STARTUP_PLAN": "1",
}


def installed_vllm():
    spec = importlib.util.find_spec("vllm")
    require(spec is not None and spec.origin, "specialist_cache_vllm_identity")
    return Path(spec.origin).resolve().parent


def package_inventory(package, *, copied=False):
    """Hash actual package bytes, excluding the same noninputs as copytree."""
    package = Path(package)
    require(package.is_dir() and not package.is_symlink(), "specialist_overlay_package")
    rows = {}
    def walk_error(exc):
        raise exc
    for current, directories, files in os.walk(package, onerror=walk_error):
        # The installed source tree may contain bytecode or VCS metadata,
        # but the stable executable copy must not acquire unverified bytecode.
        excluded = {"__pycache__", ".git"}
        require(not copied or not excluded.intersection(directories + files),
                "specialist_overlay_unverified_code")
        directories[:] = sorted(d for d in directories if d not in excluded)
        for directory in directories:
            require(not (Path(current) / directory).is_symlink(), "specialist_overlay_directory_link")
        for name in sorted(files):
            if name in {"__pycache__", ".git"}:
                continue
            path = Path(current) / name
            require(path.is_file() and (not copied or not path.is_symlink()), "specialist_overlay_file")
            rows[path.relative_to(package).as_posix()] = file_sha(path)
    require(bool(rows), "specialist_overlay_empty_package")
    return rows


def runtime_identity(adapter, versions):
    """Discriminate admitted models/settings and observed compiler runtimes."""
    package = installed_vllm()
    base, utils = vllm_sources(package)
    # Include versions of the actual worker's installed distributions, not
    # package versions in a possibly different orchestrator interpreter.
    installed = sorted((d.metadata["Name"].lower(), d.version)
                       for d in md.distributions() if d.metadata["Name"])
    gpu = capture(["nvidia-smi", "--query-gpu=driver_version,name,uuid",
                   "--format=csv,noheader"]).splitlines()
    require(len(gpu) == 1 and len(gpu[0].split(",")) == 3,
            "specialist_cache_gpu_identity")
    source = Path(__file__).parent
    return {
        "schema": "nemovox-specialist-compile-cache/v2",
        "selected_identity": selected_identity(adapter),
        "packages": versions,
        "installed_distributions": installed,
        "python": {"path": sys.executable, "version": sys.version,
                   "sha256": file_sha(sys.executable)},
        "gpu": gpu[0],
        "machine": platform.machine(),
        "kernel": platform.release(),
        "compiler_environment": {k: os.environ.get(k) for k in
                                 ("PATH", "CUDA_HOME", "LD_LIBRARY_PATH")},
        "vllm_installed_sources": [file_sha(base), file_sha(utils)],
        "vllm_package": str(package),
        "vllm_package_sha256": digest(package_inventory(package)),
        "cache_policy": CACHE_POLICY,
        "selected_settings": MT[adapter]["settings"],
        "worker_sources": {name: file_sha(source / name) for name in
                           ("specialist_cache.py", "specialist_rope.py",
                            "_specialist_mt_worker.py", "specialist_prompts.py",
                            "specialist_profiles.py")},
    }


def _directory(path, *, private):
    """Create only missing directories; refuse links/unsafe existing paths."""
    try:
        s = path.lstat()
    except FileNotFoundError:
        path.mkdir(mode=0o700)
        s = path.lstat()
    require(stat.S_ISDIR(s.st_mode), "specialist_cache_directory_type")
    uid = os.getuid()
    # Permit a trusted sticky system parent (e.g. /tmp for CPU tests);
    # all non-sticky parents must be non-writable by other users.
    trusted_parent = (s.st_uid in {0, uid} and not s.st_mode & 0o022)
    sticky_system_parent = s.st_uid == 0 and bool(s.st_mode & stat.S_ISVTX)
    if private:
        require(s.st_uid == uid and not s.st_mode & 0o077,
                "specialist_cache_private_directory")
    else:
        require(trusted_parent or sticky_system_parent, "specialist_cache_untrusted_parent")


def prepare_cache(root, adapter, identity, job_root):
    """Build a stable model/runtime namespace, independent of job scratch."""
    root = Path(root)
    require(root.is_absolute() and ".." not in root.parts, "specialist_cache_root")
    for parent in reversed(root.parents):
        _directory(parent, private=False)
    _directory(root, private=False)
    key = digest(identity)
    path = root / "nemovox" / MT[adapter]["id"] / key
    for directory in (root / "nemovox", path.parent, path):
        _directory(directory, private=True)
    env = dict(CACHE_POLICY)
    prior_entries = {}
    for variable, relative in CACHE_DIRS.items():
        directory = path / relative
        _directory(directory, private=True)
        env[variable] = str(directory)
        prior_entries[variable] = any(directory.iterdir())
    # Downloaded assets remain job-local even though vLLM's default asset
    # directory would otherwise inherit the persistent root.
    env["VLLM_ASSETS_CACHE"] = str(Path(job_root) / "home" / "cache" / "vllm-assets")
    return env, {"schema": identity["schema"], "namespace_key": key,
                 "namespace": str(path), "preexisting_entries": prior_entries}


def prepare_stable_overlay(root, package, expected_package_sha256):
    """Use a stable content-addressed path; never trust an unchecked overlay.

    Caller holds the normal owned worker lease. A partial build is private,
    and only a verified complete package is published at the stable path.
    """
    root = Path(root)
    package = Path(package)
    for parent in reversed(root.parents):
        _directory(parent, private=False)
    _directory(root, private=False)
    overlays = root / "nemovox" / "overlays"
    _directory(overlays.parent, private=True)
    _directory(overlays, private=True)
    source = package_inventory(package)
    require(digest(source) == expected_package_sha256, "specialist_overlay_source_changed")
    a, b = vllm_sources(package)
    x, y = a.read_bytes(), b.read_bytes()
    if has_fix(x, y):
        return host_overlay(root)
    px, py = patch_sources(x, y)
    expected = dict(source)
    expected[a.relative_to(package).as_posix()] = hashlib.sha256(px).hexdigest()
    expected[b.relative_to(package).as_posix()] = hashlib.sha256(py).hexdigest()
    key = digest({"source": source, "expected": expected,
                  "patch_sha256": file_sha(Path(__file__).with_name("specialist_rope.py"))})
    parent = overlays / key
    _directory(parent, private=True)
    dest = parent / "overlay"
    reused = dest.exists() or dest.is_symlink()
    if reused:
        _directory(dest, private=True)
        _directory(dest / "vllm", private=False)
        require(package_inventory(dest / "vllm", copied=True) == expected,
                "specialist_overlay_cached_bytes")
    else:
        # host_overlay uses the existing exact preimage patch and storage check.
        with tempfile.TemporaryDirectory(prefix=".stage-", dir=parent) as temp:
            staged, _ = host_overlay(Path(temp))
            require(staged is not None and package_inventory(staged / "vllm", copied=True) == expected,
                    "specialist_overlay_staged_bytes")
            require(package_inventory(package) == source, "specialist_overlay_source_changed")
            os.rename(staged, dest)
    require(package_inventory(package) == source, "specialist_overlay_source_changed")
    pa, pb = vllm_sources(dest / "vllm")
    return dest, {"mode": "stable_private_upstream_backport",
                  "base_sha256": file_sha(pa), "utils_sha256": file_sha(pb),
                  "overlay_key": key, "overlay_package_sha256": digest(expected),
                  "installed_package_sha256": expected_package_sha256,
                  "reused": reused, "path": str(dest)}


def configure_cache(adapter, versions, job_root, *, settings=None):
    """Called inside the isolated interpreter before engine/compiler imports."""
    require(not any(name in sys.modules for name in ("vllm", "torch", "triton", "flashinfer")),
            "specialist_cache_engine_imported_before_configuration")
    identity = runtime_identity(adapter, versions)
    if settings is not None:
        identity["selected_settings"] = settings
    env, receipt = prepare_cache(CACHE_ROOT, adapter, identity, job_root)
    os.environ.update(env)
    return {**receipt, "configured_environment": env,
            "vllm_package_sha256": identity.get("vllm_package_sha256")}


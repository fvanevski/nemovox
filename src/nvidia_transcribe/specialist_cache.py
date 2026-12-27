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
import shutil
import stat
import sys

from nvidia_transcribe.owned_model_unit import capture
from nvidia_transcribe.selected_models import MT, digest, file_sha, require, selected_identity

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


def package_inventory(package):
    """Hash actual package bytes, excluding bytecode and VCS metadata."""
    package = Path(package)
    require(package.is_dir() and not package.is_symlink(), "specialist_package_package")
    rows = {}
    def walk_error(exc):
        raise exc
    for current, directories, files in os.walk(package, onerror=walk_error):
        directories[:] = sorted(d for d in directories if d not in {"__pycache__", ".git"})
        for directory in directories:
            require(not (Path(current) / directory).is_symlink(), "specialist_package_directory_link")
        for name in sorted(files):
            if name in {"__pycache__", ".git"}:
                continue
            path = Path(current) / name
            require(path.is_file(), "specialist_package_file")
            rows[path.relative_to(package).as_posix()] = file_sha(path)
    require(bool(rows), "specialist_package_empty_package")
    return rows


def _tool(name, path=None):
    found = shutil.which(name, path=path)
    return None if found is None else [os.path.realpath(found), file_sha(os.path.realpath(found))]


def runtime_identity(adapter, versions):
    """Discriminate what can change compiled code: model, settings, runtime and compilers.

    The kernel, prompts and worker orchestration cannot, so they do not discard
    a compiled model.
    """
    package = installed_vllm()
    # Include versions of the actual worker's installed distributions, not
    # package versions in a possibly different orchestrator interpreter.
    installed = sorted((d.metadata["Name"].lower(), d.version)
                       for d in md.distributions() if d.metadata["Name"])
    gpu = capture(["nvidia-smi", "--query-gpu=driver_version,name,uuid",
                   "--format=csv,noheader"]).splitlines()
    require(len(gpu) == 1 and len(gpu[0].split(",")) == 3,
            "specialist_cache_gpu_identity")
    return {
        "schema": "nemovox-specialist-compile-cache/v3",
        "selected_identity": selected_identity(adapter),
        "packages": versions,
        "installed_distributions": installed,
        "python": {"path": sys.executable, "version": sys.version,
                   "sha256": file_sha(sys.executable)},
        "gpu": gpu[0],
        "machine": platform.machine(),
        "compiler_environment": {k: os.environ.get(k) for k in
                                 ("PATH", "CUDA_HOME", "LD_LIBRARY_PATH")},
        "compilers": {name: _tool(name) for name in ("cc", "c++", "ninja")},
        "nvcc": _tool("nvcc", os.path.join(os.environ["CUDA_HOME"], "bin") if os.environ.get("CUDA_HOME") else None),
        "vllm_package": str(package),
        "vllm_package_sha256": digest(package_inventory(package)),
        "cache_policy": CACHE_POLICY,
        "selected_settings": MT[adapter]["settings"],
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


def verified_record(adapter):
    """Where the last fully hashed installation of this checkpoint is recorded."""
    for parent in reversed(CACHE_ROOT.parents):
        _directory(parent, private=False)
    _directory(CACHE_ROOT, private=False)
    path = CACHE_ROOT / "nemovox" / "verified"
    for directory in (path.parent, path):
        _directory(directory, private=True)
    return path / (MT[adapter]["id"] + ".json")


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

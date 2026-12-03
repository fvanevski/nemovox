"""Read-only, private host inventory for capability evaluation (issue #58).

No model imports, network requests, service mutations, or implicit downloads.
The inventory is observation, not capability qualification or runtime admission.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
from urllib.parse import urlsplit

from nvidia_transcribe.model_resources import load_model_resources


SCHEMA = "nemovox-capability-inventory/v1"
PACKAGES = (
    "torch", "transformers", "accelerate", "safetensors", "tokenizers",
    "vllm", "flashinfer-python", "flashinfer-cubin", "compressed-tensors",
    "nvidia-modelopt", "nvidia-cutlass", "llama-cpp-python", "huggingface-hub",
)
METADATA_LIMIT = 32 * 1024 * 1024
METADATA_NAMES = {
    "config.json", "generation_config.json", "tokenizer.json",
    "tokenizer_config.json", "special_tokens_map.json", "vocab.json",
    "merges.txt", "tokenizer.model", "spiece.model", "chat_template.jinja",
    "adapter_config.json", "quantize_config.json", "quant_config.json",
}


def digest(value):
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")).hexdigest()


def stable_hash(path):
    """Hash bytes without claiming an immutable filesystem snapshot."""
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("not a regular file")
        h = hashlib.file_digest(stream, "sha256").hexdigest()
        after = os.fstat(stream.fileno())
    current = path.stat()
    identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    if identity(before) != identity(after) or identity(after) != identity(current):
        raise ValueError("file changed during hash")
    return h


def manifest(path, *, full=False, model_root=None):
    path = Path(path).expanduser()
    result = {"path": str(path), "hash_policy": "all" if full else "metadata_only"}
    rows, problems = [], []
    try:
        root = path.resolve(strict=True)
        if not root.is_dir() and not root.is_file():
            raise ValueError("unsupported asset type")
    except (OSError, ValueError) as exc:
        return {**result, "status": "unavailable", "error_type": type(exc).__name__,
                "files": [], "manifest_sha256": None}
    allowed = [root if root.is_dir() else root.parent]
    if model_root is not None:
        approved_root = Path(model_root).resolve()
        if root.is_relative_to(approved_root):
            allowed.append(approved_root)

    def onerror(exc):
        problems.append({"path": str(exc.filename), "reason": type(exc).__name__})

    def visit(item, rel):
        row = {"path": rel, "sha256": None}
        try:
            target = item.resolve(strict=True)
            if not any(target.is_relative_to(a) for a in allowed):
                raise ValueError("target_outside_admitted_root")
            st = target.stat()
            if not stat.S_ISREG(st.st_mode):
                raise ValueError("not_regular_file")
            row.update(size=st.st_size, mtime_ns=st.st_mtime_ns,
                       symlink=item.is_symlink())
            if row["symlink"]:
                row["resolved_target"] = str(target)
            if full or (item.name in METADATA_NAMES or
                        item.name.endswith(".index.json") or
                        item.name.lower().startswith(("license", "readme"))):
                if full or st.st_size <= METADATA_LIMIT:
                    row["sha256"] = stable_hash(target)
                    if item.resolve(strict=True) != target:
                        raise ValueError("link_changed_during_hash")
            if row["sha256"] is None:
                row["hash_status"] = "not_requested_or_metadata_limit"
            else:
                row["hash_status"] = "hashed"
        except (OSError, ValueError) as exc:
            row["sha256"] = None
            row["hash_status"] = "unverified"
            problems.append({"path": rel, "reason": type(exc).__name__})
        rows.append(row)

    if root.is_file():
        visit(root, root.name)
    else:
        for directory, dirs, files in os.walk(root, followlinks=False, onerror=onerror):
            dirs.sort()
            files.sort()
            parent = Path(directory)
            for name in list(dirs):
                child = parent / name
                if child.is_symlink() or name == ".git":
                    dirs.remove(name)
                    if child.is_symlink():
                        problems.append({"path": str(child.relative_to(root)),
                                         "reason": "directory_symlink_not_traversed"})
            for name in files:
                child = parent / name
                visit(child, child.relative_to(root).as_posix())
    rows.sort(key=lambda row: row["path"])
    if not rows:
        problems.append({"path": ".", "reason": "empty_asset"})
    status = ("partial" if problems else
              "content_hashed" if full and all(row["sha256"] for row in rows)
              else "metadata_only")
    return {**result, "resolved_path": str(root), "status": status,
            "files": rows, "problems": problems, "manifest_sha256": digest(rows),
            "total_bytes_observed": sum(row.get("size", 0) for row in rows)}


def command(args, timeout=20):
    """Capture only explicitly selected, non-secret command output."""
    try:
        completed = subprocess.run(args, capture_output=True, text=True,
                                   timeout=timeout, check=False)
        return {"status": "observed" if completed.returncode == 0 else "failed",
                "returncode": completed.returncode,
                "stdout": completed.stdout.strip() if completed.returncode == 0 else None}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": "unavailable", "error_type": type(exc).__name__}


def worker_metadata(interpreter):
    if not interpreter:
        return None
    # -I prevents candidate PYTHONPATH from shadowing worker metadata; -B
    # prevents bytecode writes. No torch/model code is imported.
    script = (
        "import importlib.metadata as m,json,sys\n"
        "out={}\n"
        "for name in sys.argv[1:]:\n"
        " try: out[name]=m.version(name)\n"
        " except m.PackageNotFoundError: out[name]=None\n"
        "print(json.dumps({'python':sys.version.split()[0],'packages':out}))"
    )
    observed = command([interpreter, "-I", "-B", "-c", script, *PACKAGES])
    if observed["status"] == "observed":
        try:
            return {"status": "observed", **json.loads(observed["stdout"])}
        except (ValueError, TypeError):
            return {"status": "invalid_metadata_output"}
    return observed


def endpoint_projection(endpoint):
    if not endpoint:
        return None
    try:
        parsed = urlsplit(endpoint)
        return {"scheme": parsed.scheme,
                "loopback": parsed.hostname in {"localhost", "127.0.0.1", "::1"},
                "port": parsed.port}
    except ValueError:
        return {"status": "invalid"}


def resource_projection(resource):
    # Never include credentials, arbitrary environment values, URL userinfo,
    # query/path fragments, or raw resource/lifecycle config.
    return {"name": resource.name, "adapter": resource.adapter,
            "model": resource.model, "device": resource.device,
            "checkpoint_path": resource.checkpoint_path,
            "worker_python": resource.worker_python,
            "endpoint": endpoint_projection(resource.endpoint),
            "credential_configured": bool(resource.api_key_env),
            "fingerprint": resource.fingerprint()}


def directory_catalog(root, *, depth=3, limit=2000):
    rows, issues = [], []
    root = Path(root)
    def walk(parent, remaining):
        if remaining == 0 or len(rows) >= limit:
            return
        try:
            for child in sorted(parent.iterdir()):
                if len(rows) >= limit:
                    break
                if child.is_symlink():
                    rows.append({"path": child.relative_to(root).as_posix(), "kind": "symlink"})
                elif child.is_dir():
                    rows.append({"path": child.relative_to(root).as_posix(), "kind": "directory"})
                    if child.name not in {".git", "blobs", ".cache"}:
                        walk(child, remaining - 1)
        except OSError as exc:
            issues.append({"path": str(parent), "reason": type(exc).__name__})
    walk(root, depth)
    return {"root": str(root), "depth": depth, "limit": limit,
            "status": "bounded_catalog", "limit_reached": len(rows) >= limit,
            "rows": rows, "problems": issues}


def collect(config, model_root, extra_assets, full_names):
    registry = load_model_resources(config)
    roles = {}
    assets = dict(extra_assets)
    workers = {}
    for role in sorted(registry.roles):
        resource = registry.resolve(role)
        roles[role] = resource_projection(resource)
        if resource.checkpoint_path:
            key = "role-" + role
            if key in assets:
                raise ValueError("extra asset collides with configured role")
            assets[key] = resource.checkpoint_path
        if resource.worker_python and resource.worker_python not in workers:
            workers[resource.worker_python] = worker_metadata(resource.worker_python)
    if set(full_names) - assets.keys():
        raise ValueError("unknown --hash-asset name")
    # Alias roles sharing the same resolved location use one scan, with the
    # strongest explicitly requested hash policy for that location.
    groups = {}
    for name, path in assets.items():
        resolved = str(Path(path).expanduser().resolve())
        groups.setdefault(resolved, []).append(name)
    manifests = {}
    for path, names in groups.items():
        item = manifest(path, full=bool(set(names) & set(full_names)), model_root=model_root)
        manifests[path] = {"asset_names": sorted(names), **item}
    try:
        disk = dict(zip(("total", "used", "free"), shutil.disk_usage(model_root)))
    except OSError:
        disk = None
    try:
        mem = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key in {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree"}:
                mem[key + "_kib"] = int(value.split()[0])
    except (OSError, ValueError, IndexError):
        mem = None
    return {"schema": SCHEMA, "qualification": "not_evaluated",
            "roles": roles, "visual_inherits_review": registry.visual_inherits_review,
            "assets": manifests, "model_catalog": directory_catalog(model_root),
            "worker_metadata": workers, "orchestrator_metadata": worker_metadata(sys.executable),
            "hardware": {"gpu": command(["nvidia-smi",
                "--query-gpu=index,name,compute_cap,driver_version,memory.total,memory.free,memory.used",
                "--format=csv,noheader,nounits"]),
                "cuda_toolkit": command(["nvcc", "--version"]),
                "gpu_processes": command(["nvidia-smi",
                    "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"]),
                "disk_bytes": disk, "ram": mem},
            "runtime_execution": "unverified_no_inference",
            "limitations": ["registry is resolved with invoking process environment, not proof of live unit",
                            "directory catalog is bounded and not a content identity",
                            "manifest hashes are point-in-time; metadata-only is not exact weight identity",
                            "actual kernel, offload, engine arguments, lineage and licenses require corroboration"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resources")
    parser.add_argument("--model-root", type=Path, default=Path("/workspace/models"))
    parser.add_argument("--asset", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--hash-asset", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    assets = {}
    for value in args.asset:
        name, sep, path = value.partition("=")
        if not sep or not name or not path or name in assets:
            parser.error("asset must be unique NAME=PATH")
        assets[name] = path
    # Require caller-provisioned owner-only destination. No overwrite or
    # symlink-following output, no public stdout containing inventory.
    parent = args.output.parent
    st = parent.stat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
        parser.error("output parent must be an owner-only directory")
    if args.output.exists() or args.output.is_symlink():
        parser.error("output already exists")
    data = collect(args.resources, args.model_root, assets, args.hash_asset)
    fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Rolling Basalt installation identity and explicit owned configuration.

Observed bytes are not publisher/build provenance. The operator supplies the
local checkout, interpreter, pack and application-specific settings; no
external endpoint adoption or download. Same identity through all review
acquisitions, including post-acoustic continuation.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess

from nvidia_transcribe.selected_models import digest, file_sha, require, stat_identity
from nvidia_transcribe.semantic_processing import unique_object

ENDPOINT = "http://127.0.0.1:18081/v1"
PORT = 18081
MAX_CONTEXT = 262144
POLICY = "basalt_qwen4_rolling/v1"

# The selected B0 resource profile. A bounded subset of cache and reserve
# settings can be explicitly configured; altered profiles require operational
# requalification, not implied semantic superiority.
ENGINE = {
    "resident-experts": True,
    "drafter": "dflash2",
    "spec": 8,
    "prefill": "auto",
    "ple-io": "direct",
    "ple-row-cache": 1048576,
    "ple-inflight": 256,
    "prompt-cache": 4,
    "prompt-cache-every": 16384,
    "prompt-cache-root": 2048,
    "vram-reserve-mib": 3072,
    "ram-reserve-mib": 4096,
    "conversation-cache-mib": 0,
    "conversation-cache-disk-mib": 0,
    "conversation-cache-min-free-mib": 4096,
    "checkpoint-pool-mib": 1024
}
MODEL = {
    "alias": "chat",
    "gpu": "0",
    "kv": "int8",
    "max-context": 262144,
    "max-running": 1,
    "vision": "dynamic",
    "video-max-tokens": 4096,
    "reasoning-budget-tokens": 2048,
    "reasoning-effort": "xhigh",
    "answer-room": "auto",
    "fit-max-tokens": False,
    "thinking-loop-tokens": 256,
    "temperature": 0,
    "top-p": 1,
    "top-k": 0,
    "grammar": True
}
SERVER = {
    "host": "127.0.0.1",
    "port": 18081,
    "debug": False,
    "totals-file": "off"
}
TUNABLES = {
    "prompt-cache": (0, 4), "prompt-cache-every": (2048, 65536),
    "prompt-cache-root": (1024, 16384), "checkpoint-pool-mib": (256, 2048),
    "vram-reserve-mib": (3072, 8192), "ram-reserve-mib": (4096, 8192),
    "ple-row-cache": (65536, 1048576), "ple-inflight": (16, 256),
}


def validate_config(text, checkpoint):
    config = json.loads(text, object_pairs_hook=unique_object)
    require(isinstance(config, dict) and set(config) == {"version", "engine", "models", "server"}
            and type(config["version"]) is int and config["version"] == 2,
            "basalt_config_shape")
    engine, models, server = config["engine"], config["models"], config["server"]
    require(isinstance(engine, dict) and set(engine) == set(ENGINE), "basalt_engine_settings")
    for key, expected in ENGINE.items():
        value = engine[key]
        require(type(value) is type(expected), "basalt_engine_setting_type")
        if key in TUNABLES:
            low, high = TUNABLES[key]
            require(low <= value <= high, "basalt_engine_setting_bound:"+key)
        else:
            require(value == expected, "basalt_engine_setting:"+key)
    require(isinstance(models, list) and len(models) == 1 and isinstance(models[0], dict)
            and set(models[0]) == set(MODEL) | {"model"}, "basalt_single_model")
    model = models[0]
    for key, expected in MODEL.items():
        require((type(model[key]) is type(expected) or
                 (key in {"temperature", "top-p"} and type(model[key]) in (int, float)))
                and model[key] == expected,
                "basalt_model_setting:"+key)
    path = model["model"]
    require(isinstance(path, str) and Path(path).is_absolute()
            and str(Path(path).resolve(strict=True)) == str(checkpoint),
            "basalt_pack_binding")
    require(isinstance(server, dict) and set(server) == set(SERVER)
            and all(type(server[k]) is type(v) and server[k] == v for k, v in SERVER.items()),
            "basalt_private_server")
    return config


def locations(resource):
    root = Path(resource.runtime_cwd)
    return {"engine": resource.engine_path, "python": resource.worker_python,
            "vision": str(root/"bin/basalt-vision"), "config": resource.runtime_config_path,
            "checkpoint": resource.checkpoint_path}


def available(resource):
    try:
        loc = locations(resource)
        if not all(Path(p).is_file() for p in loc.values()):
            return False
        if not all(os.access(loc[k], os.X_OK) for k in ("engine", "python", "vision")):
            return False
        if not (Path(resource.runtime_cwd)/"serve").is_dir():
            return False
        validate_config(Path(loc["config"]).read_text(encoding="utf-8"),
                        Path(loc["checkpoint"]).resolve(strict=True))
        return True
    except (OSError, ValueError, TypeError, AttributeError, KeyError):
        return False


@dataclass(frozen=True)
class ObservedFile:
    locator: str
    path: str
    stat: tuple
    sha256: str

    @classmethod
    def observe(cls, locator):
        link = Path(locator)
        require(link.is_absolute(), "basalt_absolute_asset")
        path = link.resolve(strict=True)
        before = tuple(stat_identity(path))
        require(before[2] > 0, "basalt_empty_asset")
        value = cls(str(link), str(path), before, file_sha(path))
        value.check()
        return value

    def check(self):
        require(str(Path(self.locator).resolve(strict=True)) == self.path
                and tuple(stat_identity(self.path)) == self.stat,
                "basalt_installation_changed_during_execution")

    def public_identity(self):
        return {"bytes": self.stat[2], "sha256": self.sha256}


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True,
                                   timeout=30, stderr=subprocess.PIPE).strip()


def checkout(root):
    commit = git(root, "rev-parse", "HEAD")
    tree = git(root, "rev-parse", "HEAD^{tree}")
    require(not git(root, "status", "--porcelain", "--untracked-files=no")
            and not git(root, "status", "--porcelain", "--untracked-files=all", "--", "serve", "data/profiles"),
            "basalt_runtime_source_not_clean")
    return {"commit": commit, "tree": tree}


def packages(python):
    data = json.loads(subprocess.check_output([python, "-I", "-c",
        "import importlib.metadata as m,json; print(json.dumps({d.metadata['Name']:d.version for d in m.distributions()},sort_keys=True))"],
        text=True, timeout=30, stderr=subprocess.PIPE), object_pairs_hook=unique_object)
    require(isinstance(data, dict) and data, "basalt_package_inventory")
    return data


def ancillary(root):
    paths = {p.relative_to(root).as_posix(): p for p in (root/"data/profiles").glob("*.prof")}
    require(any(k.startswith("data/profiles/qwen4") for k in paths), "basalt_qwen4_profiles_missing")
    # Bind the actual server Python source and installed bytecode (if present)
    # rather than merely assuming that a Git commit proves imported bytes.
    paths.update({p.relative_to(root).as_posix(): p for p in (root/"serve").rglob("*")
                  if p.is_file() and p.suffix in (".py", ".pyc")})
    require(any(k.startswith("serve/") and k.endswith(".py") for k in paths), "basalt_server_source_missing")
    return paths


@dataclass(frozen=True)
class Qwen4Snapshot:
    binding: str
    cwd_locator: str
    cwd: str
    files: dict
    config_text: str
    model_locator: str
    source: dict
    dependencies: dict

    @classmethod
    def observe(cls, resource):
        require(resource.adapter == "basalt_qwen4" and resource.model == "chat"
                and resource.endpoint == ENDPOINT, "selected_basalt_resource")
        root = Path(resource.runtime_cwd).resolve(strict=True)
        require(Path(resource.runtime_cwd).is_absolute() and root.is_dir()
                and Path(resource.engine_path).resolve(strict=True) == root/"bin/basalt",
                "basalt_runtime_cwd")
        source = checkout(root)
        files = {k: ObservedFile.observe(v) for k, v in locations(resource).items()}
        for k in ("engine", "python", "vision"):
            require(os.access(files[k].path, os.X_OK), "basalt_executable")
        for key, path in ancillary(root).items():
            require(path.resolve(strict=True).is_relative_to(root), "basalt_ancillary_escape")
            files[key] = ObservedFile.observe(path)
        text = Path(files["config"].path).read_text(encoding="utf-8")
        config = validate_config(text, files["checkpoint"].path)
        result = cls(resource.fingerprint(), resource.runtime_cwd, str(root), files,
                     text, config["models"][0]["model"], source,
                     packages(files["python"].locator))
        result.check(source=True)
        return result

    @property
    def engine(self):
        return self.files["engine"]

    @property
    def python(self):
        return self.files["python"]

    @property
    def checkpoint(self):
        return self.files["checkpoint"]

    @property
    def context_limit(self):
        return MAX_CONTEXT

    def check(self, *, source=False):
        require(str(Path(self.cwd_locator).resolve(strict=True)) == self.cwd,
                "basalt_installation_changed_during_execution")
        for file in self.files.values():
            file.check()
        require(str(Path(self.model_locator).resolve(strict=True)) == self.checkpoint.path,
                "basalt_pack_binding_changed")
        if source:
            require(checkout(self.cwd) == self.source
                    and packages(self.python.locator) == self.dependencies
                    and set(ancillary(Path(self.cwd))) ==
                        {k for k in self.files if k.startswith(("serve/", "data/profiles/"))},
                    "basalt_source_or_dependency_drift")

    @property
    def identity(self):
        return digest({"policy": POLICY, "binding": self.binding, "cwd": self.cwd,
                       "files": {k: v.public_identity() for k, v in self.files.items()},
                       "source": self.source, "dependencies": self.dependencies})

    def receipt(self):
        config = validate_config(self.config_text, self.checkpoint.path)
        return {"policy": POLICY, "identity": self.identity, "binding": self.binding,
                "model_family": "Qwen4-35B-A3B-NVFP4-Basalt",
                "files": {k: v.public_identity() for k, v in self.files.items()},
                "source": self.source, "dependencies": self.dependencies,
                "declared_context_limit": self.context_limit,
                "requested_speculative": {"backend": "dflash2", "spec": 8},
                "requested_engine": config["engine"],
                "publisher_revision_binding": "UNVERIFIED_OPERATOR_MANAGED",
                "binary_source_binding": "UNVERIFIED"}


def private_config_text(snapshot):
    # The configured file is application-owned; never borrow or modify the
    # operator's agent config. Its complete settings already forbid shared
    # logging and persistent conversation caching.
    snapshot.check()
    config = validate_config(snapshot.config_text, snapshot.checkpoint.path)
    return json.dumps(config, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False) + "\n"

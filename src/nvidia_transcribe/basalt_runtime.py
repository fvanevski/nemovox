"""Operator-managed Basalt installation continuity, not weight attestation.

A Basalt resource names a checkout, its engine binary, a server configuration
and one ``.basalt`` pack. The same rules apply as for the NInfer installation:
the engine, Python server and configuration are bound by content, the pack by
resolved path and filesystem identity. Nothing is installed or downloaded, and
the operator's own configuration file is never used directly for serving.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

from nvidia_transcribe.qwen4_runtime import ObservedCheckpoint, ObservedFile, source_observation
from nvidia_transcribe.selected_models import QWEN4_ENDPOINT, QWEN4_PORT, digest, file_sha, require
from nvidia_transcribe.semantic_processing import unique_object

POLICY = "basalt_installation/v1"
MIN_FREE_MIB = 24000
RUNTIME_MAX_S = 18000
# The private session keeps only these server settings from the operator's file.
# Listeners, origins, credentials, idle unloading and shared totals are its own.
_SERVER_KEYS = frozenset({"force-call-on-reopen", "max-payload-mib", "queue-timeout"})


def python_path(resource):
    return str(Path(resource.runtime_cwd) / ".venv/bin/python")


def validate_config(text, checkpoint):
    config = json.loads(text, object_pairs_hook=unique_object)
    require(isinstance(config, dict) and config.get("version") == 2
            and set(config) <= {"version", "server", "engine", "models"}
            and all(isinstance(config.get(k, {}), dict) for k in ("server", "engine")),
            "basalt_config_shape")
    models = config.get("models")
    require(isinstance(models, list) and len(models) == 1 and isinstance(models[0], dict),
            "basalt_config_single_model")
    model = models[0]
    require(model.get("alias") == "chat", "basalt_config_model_alias")
    path = model.get("model")
    require(isinstance(path, str) and Path(path).is_absolute()
            and str(Path(path).resolve(strict=True)) == str(checkpoint),
            "basalt_config_checkpoint_binding")
    require(type(model.get("max-context")) is int and 256 < model["max-context"] <= 262144,
            "basalt_config_context_limit")
    require(model.get("max-running", 1) == 1, "basalt_config_single_flight")
    require(not ({"api-key", "api-key-file"} & set(config.get("server", {}))), "basalt_config_credentials")
    return config


def private_config_text(text, checkpoint):
    """The owned session's configuration: the operator's model and engine settings,
    on the owned loopback port, with nothing written to a shared location."""
    config = validate_config(text, checkpoint)
    server = {k: v for k, v in config.get("server", {}).items() if k in _SERVER_KEYS}
    server.update({"host": "127.0.0.1", "port": QWEN4_PORT, "request-lines": True})
    # A conversation cache on disk would keep dialogue after the session ends.
    engine = {**config.get("engine", {}), "conversation-cache-disk-mib": 0}
    return json.dumps({**config, "server": server, "engine": engine}, ensure_ascii=False, indent=1) + "\n"


def server_source(root):
    """Content of the Python server that actually answers requests."""
    value = hashlib.sha256()
    count = 0
    for path in sorted((Path(root) / "serve").rglob("*.py")):
        value.update(path.relative_to(root).as_posix().encode() + b"\0" + file_sha(path).encode() + b"\0")
        count += 1
    require(count > 0, "basalt_server_source_missing")
    return {"files": count, "sha256": value.hexdigest()}


def available(resource):
    """Cheap read-only readiness for the registry and Studio; not admission."""
    try:
        python = python_path(resource)
        if not (os.access(resource.engine_path, os.X_OK) and os.access(python, os.X_OK)
                and (Path(resource.runtime_cwd) / "serve/server.py").is_file()
                and Path(resource.checkpoint_path).is_file()):
            return False
        validate_config(Path(resource.runtime_config_path).read_text(encoding="utf-8"),
                        Path(resource.checkpoint_path).resolve(strict=True))
        return True
    except (OSError, ValueError, TypeError, AttributeError):
        return False


@dataclass(frozen=True)
class BasaltSnapshot:
    binding: str
    cwd_locator: str
    cwd: str
    engine: ObservedFile
    python: ObservedFile
    config: ObservedFile
    checkpoint: ObservedCheckpoint
    server: dict
    config_text: str
    model_locator: str
    observed_source: dict | None

    @classmethod
    def observe(cls, resource):
        require(resource.adapter == "basalt" and resource.model == "chat"
                and resource.endpoint == QWEN4_ENDPOINT, "selected_basalt_resource")
        cwd = Path(resource.runtime_cwd).resolve(strict=True)
        require(Path(resource.runtime_cwd).is_absolute() and cwd.is_dir(), "basalt_runtime_cwd")
        engine = ObservedFile.observe(resource.engine_path)
        python = ObservedFile.observe(python_path(resource))
        require(os.access(engine.path, os.X_OK) and os.access(python.path, os.X_OK), "basalt_executable")
        config = ObservedFile.observe(resource.runtime_config_path)
        checkpoint = ObservedCheckpoint.observe(resource.checkpoint_path)
        text = Path(config.path).read_text(encoding="utf-8")
        parsed = validate_config(text, checkpoint.path)
        result = cls(resource.fingerprint(), resource.runtime_cwd, str(cwd), engine, python, config, checkpoint,
                     server_source(cwd), text, parsed["models"][0]["model"], source_observation(str(cwd)))
        result.check()
        return result

    def check(self, *, content=False):
        changed = "basalt_installation_changed_during_execution"
        require(str(Path(self.cwd_locator).resolve(strict=True)) == self.cwd, changed)
        for file in (self.engine, self.python, self.config, self.checkpoint):
            file.check()
        require(str(Path(self.model_locator).resolve(strict=True)) == self.checkpoint.path, changed)
        if content:
            require(all(file_sha(f.path) == f.sha256 for f in (self.engine, self.python, self.config))
                    and server_source(self.cwd) == self.server, changed)

    @property
    def _model(self):
        return json.loads(self.config_text)["models"][0]

    @property
    def context_limit(self):
        return self._model["max-context"]

    @property
    def vision(self):
        return self._model.get("vision", "off") not in ("off", False)

    @property
    def identity(self):
        return digest({"policy": POLICY, "binding": self.binding, "cwd": self.cwd,
                       "engine": self.engine.public_identity(), "python": self.python.public_identity(),
                       "config": self.config.public_identity(), "server": self.server,
                       "checkpoint": self.checkpoint.public_identity()})

    def argv(self, config, key_file):
        """The server process itself, as the installed launcher runs it."""
        return [str(Path(self.python.locator)), "-B", "-m", "serve.server", "--engine-bin", self.engine.path,
                "--config", str(config), "--api-key-file", str(key_file),
                "--totals-file", str(Path(config).with_name("totals.json"))]

    def receipt(self):
        config = json.loads(self.config_text)
        return {"policy": POLICY, "identity": self.identity, "model_family": Path(self.checkpoint.path).name,
                "binding": self.binding,
                "files": {"engine": self.engine.receipt(), "python": self.python.receipt(),
                          "config": self.config.receipt(), "checkpoint": self.checkpoint.receipt()},
                "server_source": self.server, "declared_context_limit": self.context_limit,
                "requested_engine": config.get("engine", {}),
                "requested_model": {k: v for k, v in self._model.items() if k != "model"},
                "observed_source": self.observed_source,
                "publisher_revision_binding": "UNVERIFIED_OPERATOR_MANAGED",
                "binary_source_binding": "UNVERIFIED"}

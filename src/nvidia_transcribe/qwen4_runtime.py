"""Operator-managed Qwen4 installation continuity, not weight attestation.

The configured local installation selects which Qwen4 to run. Observe engine
and configuration content; bind the checkpoint's resolved path and filesystem
identity without reading its payload. No installation, download, endpoint
adoption or implicit model substitution. Neither a stat observation nor a file
hash attests the weights actually loaded by the inference engine.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import tomllib
import subprocess
import stat

from nvidia_transcribe.selected_models import QWEN4, QWEN4_PORT, QWEN4_ENDPOINT, digest, file_sha, require, stat_identity

PORT=QWEN4_PORT
ENDPOINT=QWEN4_ENDPOINT


def locations(resource):
    return {
        "engine": resource.engine_path or QWEN4["engine_path"],
        "config": resource.runtime_config_path or QWEN4["runtime_config_path"],
        "checkpoint": resource.checkpoint_path or QWEN4["checkpoint_path"],
    }


def available(resource):
    """Cheap read-only Studio/registry readiness; not actual admission."""
    try:
        loc = locations(resource)
        if not (all(Path(p).is_file() for p in loc.values())
                and Path(resource.runtime_cwd or QWEN4["cwd"]).is_dir()
                and os.access(loc["engine"], os.X_OK)):
            return False
        # Cheap presence is not loaded identity. Reuse the same TOML/path
        # invariant as full admission, without hashing multi-GB checkpoints.
        validate_config(Path(loc["config"]).read_text(encoding="utf-8"),
                        Path(loc["checkpoint"]).resolve(strict=True))
        return True
    except (OSError, ValueError, TypeError, AttributeError):
        return False


@dataclass(frozen=True)
class ObservedAsset:
    locator: str
    path: str
    stat: tuple

    @staticmethod
    def _location(locator):
        link = Path(locator)
        require(link.is_absolute(), "qwen4_absolute_asset")
        path = link.resolve(strict=True)
        require(stat.S_ISREG(path.stat().st_mode), "qwen4_regular_asset")
        before = tuple(stat_identity(path))
        require(before[2] > 0, "qwen4_empty_asset")
        return str(link), str(path), before

    def check(self):
        require(str(Path(self.locator).resolve(strict=True)) == self.path
                and tuple(stat_identity(self.path)) == self.stat,
                "qwen4_installation_changed_during_execution")

    def public_identity(self):
        return {"path": self.path, **self.receipt()}


@dataclass(frozen=True)
class ObservedFile(ObservedAsset):
    """Content-bound executable or configuration, not a model checkpoint."""
    sha256: str

    @classmethod
    def observe(cls, locator):
        link, path, before = cls._location(locator)
        value = cls(link, path, before, file_sha(path))
        value.check()
        return value

    def receipt(self):
        return {"bytes": self.stat[2], "sha256": self.sha256}


@dataclass(frozen=True)
class ObservedCheckpoint(ObservedAsset):
    """Installation-continuity observation; never reads checkpoint contents."""

    @classmethod
    def observe(cls, locator):
        value = cls(*cls._location(locator))
        value.check()
        return value

    def receipt(self):
        return {"bytes": self.stat[2],
                "identity_kind": "resolved_path_and_stat/v1",
                "installation_identity": digest({"path": self.path, "stat": self.stat}),
                "stat": dict(zip(("device", "inode", "bytes", "mtime_ns", "ctime_ns"), self.stat, strict=True)),
                "content_verification": "not_performed"}


def validate_config(text, checkpoint):
    config = tomllib.loads(text)
    server = config.get("server", {})
    engine = config.get("engine", {})
    model = config.get("model", {})
    require(server.get("host") == "127.0.0.1"
            and type(server.get("port")) is int and server["port"] in (8001, PORT)
            and isinstance(server.get("api_key", ""), str)
            and server.get("model_id") == "chat", "qwen4_config_owned_endpoint")
    require(type(engine.get("device")) is int and engine["device"] == 0,
            "qwen4_config_device")
    require(type(engine.get("max_context")) is int and 256 < engine["max_context"] <= 262144,
            "qwen4_config_context_limit")
    require(type(engine.get("max_concurrency")) is int and engine["max_concurrency"] == 1,
            "qwen4_config_single_flight")
    path = model.get("path")
    require(isinstance(path, str) and Path(path).is_absolute()
            and str(Path(path).resolve(strict=True)) == str(checkpoint.path if isinstance(checkpoint, ObservedAsset) else checkpoint),
            "qwen4_config_checkpoint_binding")
    require(model.get("vision") is True, "qwen4_config_vision_required")
    speculative = config.get("speculative", {})
    # Upstream supports an explicit non-speculative profile. It is an
    # operator-selected, identity-bound runtime, never a per-request fallback.
    require(isinstance(speculative, dict), "qwen4_config_speculative_profile")
    backend = speculative.get("backend")
    if backend == "none":
        require(set(speculative) <= {"backend", "draft_tokens", "length_policy"}
                and type(speculative.get("draft_tokens", 0)) is int
                and speculative.get("draft_tokens", 0) == 0
                and speculative.get("length_policy", "default") == "default",
                "qwen4_config_speculative_profile")
    else:
        require(backend == QWEN4["speculative_backend"]
                and type(speculative.get("draft_tokens")) is int
                and speculative["draft_tokens"] > 0,
                "qwen4_config_speculative_profile")
    logging = config.get("logging", {})
    require(isinstance(logging, dict)
            and ("request_jsonl" not in logging or isinstance(logging["request_jsonl"], str)),
            "qwen4_config_request_log")
    return config


def _private_table(text, table, updates):
    """Edit only named scalar fields; the full parsed derivative is checked."""
    current = tomllib.loads(text)
    section = re.search(r"(?m)^[ \t]*\[" + re.escape(table) + r"\][ \t]*(?:#[^\n]*)?$", text)
    values = {k: k + " = " + json.dumps(v) for k, v in updates.items()}
    if section:
        end = re.search(r"(?m)^[ \t]*\[", text[section.end():])
        stop = section.end() + end.start() if end else len(text)
        body = text[section.end():stop]
        for key, value in values.items():
            if key in current.get(table, {}):
                body, count = re.subn(r"(?m)^[ \t]*" + re.escape(key) + r"[ \t]*=[^\n]*$",
                                      lambda _: value, body)
                require(count == 1, "qwen4_private_table_derivative")
            else:
                body = "\n" + value + "\n" + body
        return text[:section.end()] + body + text[stop:]
    require(table not in current, "qwen4_private_table_shape")
    return text.rstrip() + "\n\n[" + table + "]\n" + "\n".join(values.values()) + "\n"


def private_config_text(text, checkpoint, request_log, *, api_key):
    """Derive an authenticated private session from the observed host template.

    The template is never used directly for serving. Only the owned port, fresh
    credential and private request-log destination may differ. No shared key,
    resident endpoint or external resource is adopted.
    """
    expected = validate_config(text, checkpoint)
    require(isinstance(api_key, str) and re.fullmatch(r"[0-9a-f]{64}", api_key),
            "qwen4_private_session_key")
    server = {"port": PORT, "api_key": api_key}
    logging = {"request_jsonl": str(request_log)}
    expected["server"].update(server)
    expected.setdefault("logging", {}).update(logging)
    new = _private_table(text, "server", server)
    new = _private_table(new, "logging", logging)
    require(json.dumps(tomllib.loads(new),sort_keys=True) == json.dumps(expected,sort_keys=True),
            "qwen4_private_config_derivative")
    return new


def source_observation(cwd):
    # A source checkout observation is not a source-to-binary attestation.
    if not (Path(cwd)/".git").exists():
        return None
    def git(*args):
        return subprocess.check_output(["git","-C",cwd,*args],timeout=15)
    return {"commit":git("rev-parse","HEAD").decode().strip(),
            "tree":git("rev-parse","HEAD^{tree}").decode().strip(),
            "tracked_diff_sha256":__import__("hashlib").sha256(git("diff","--binary","HEAD","--")).hexdigest(),
            "binary_source_binding":"UNVERIFIED"}


@dataclass(frozen=True)
class Qwen4Snapshot:
    binding: str
    cwd_locator: str
    cwd: str
    engine: ObservedFile
    config: ObservedFile
    checkpoint: ObservedCheckpoint
    config_text: str
    model_locator: str
    observed_source: dict | None

    @classmethod
    def observe(cls, resource):
        require(resource.adapter == "ninfer_qwen4" and resource.model == "chat"
                and resource.endpoint == ENDPOINT,
                "selected_qwen4_resource")
        loc = locations(resource)
        cwd_locator = resource.runtime_cwd or QWEN4["cwd"]
        cwd = Path(cwd_locator).resolve(strict=True)
        require(Path(cwd_locator).is_absolute() and cwd.is_dir(), "qwen4_runtime_cwd")
        engine = ObservedFile.observe(loc["engine"])
        require(os.access(engine.path, os.X_OK), "qwen4_engine_executable")
        config = ObservedFile.observe(loc["config"])
        checkpoint = ObservedCheckpoint.observe(loc["checkpoint"])
        text = Path(config.path).read_text(encoding="utf-8")
        parsed = validate_config(text, checkpoint)
        result = cls(resource.fingerprint(), cwd_locator, str(cwd),
                     engine, config, checkpoint, text, parsed['model']['path'], source_observation(str(cwd)))
        result.check()
        return result

    def check(self, *, content=False):
        require(str(Path(self.cwd_locator).resolve(strict=True)) == self.cwd,
                "qwen4_installation_changed_during_execution")
        for file in (self.engine, self.config, self.checkpoint):
            file.check()
        require(str(Path(self.model_locator).resolve(strict=True)) == self.checkpoint.path,
                "qwen4_installation_changed_during_execution")

        # The checkout's commit/tree is a diagnostic, not a gate: nothing binds
        # the built binary to it, so a pull without a rebuild changes nothing
        # that runs. The engine and config are bound by content instead.
        if content:
            require(file_sha(self.config.path)==self.config.sha256 and file_sha(self.engine.path)==self.engine.sha256,
                    "qwen4_installation_changed_during_execution")

    @property
    def identity(self):
        return digest({"policy": QWEN4["identity_policy"], "binding": self.binding,
                       "cwd": self.cwd, "engine": self.engine.public_identity(),
                       "config": self.config.public_identity(),
                       "checkpoint": self.checkpoint.public_identity()})

    @property
    def context_limit(self):
        return tomllib.loads(self.config_text)["engine"]["max_context"]

    def receipt(self):
        # Path-free installation observations; only engine/config are content-bound.
        return {"policy": QWEN4["identity_policy"], "identity": self.identity,
                "model_family": QWEN4["model"], "binding": self.binding,
                "files": {name: obj.receipt()
                          for name, obj in (("engine", self.engine), ("config", self.config),
                                            ("checkpoint", self.checkpoint))},
                "declared_context_limit": self.context_limit,
                "requested_speculative": tomllib.loads(self.config_text)["speculative"],
                "observed_source":self.observed_source,
                "requested_engine":tomllib.loads(self.config_text)["engine"],
                "publisher_revision_binding": "UNVERIFIED_OPERATOR_MANAGED",
                "binary_source_binding": "UNVERIFIED"}

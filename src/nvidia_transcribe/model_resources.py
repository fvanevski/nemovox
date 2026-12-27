"""Host model-resource bindings, independent of processing-task semantics.

This module performs configuration resolution only. It does not instantiate models,
contact endpoints, download checkpoints, or control GPU services. Adapters own
protocol-specific behavior; a role declares the adapters it accepts.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit

from nvidia_transcribe.reasoning_uses import BUILT_IN, ReasoningUses
from nvidia_transcribe.selected_models import MT, QWEN4, QWEN4_ENDPOINT, WORKER_PYTHON, DEFAULT_METADATA, selected_identity


class ResourceConfigError(ValueError):
    """Invalid, absent, or incompatible model-resource configuration."""


# Local runtimes that can serve the application's reasoning calls. Both speak the
# Messages protocol on the owned loopback endpoint, one at a time.
REASONING_ADAPTERS = frozenset({"ninfer_qwen4", "basalt"})

# Stage requirements, not model names. Specialized adapters remain distinct.
ROLE_ADAPTERS: dict[str, frozenset[str]] = {
    "asr": frozenset({"moss_events"}),
    "speech_activity": frozenset({"firered_aed"}),
    "source_overlap": frozenset({"pyannote_powerset"}),
    "source_challenger": frozenset({"whisper_challenger"}),
    "source_voice": frozenset({"wespeaker_embedding"}),
    "translation_review": REASONING_ADAPTERS,
    "visual_inspection": REASONING_ADAPTERS,
    "primary_translation": frozenset({"hy_mt3_worker"}),
    "fallback_translation": frozenset({"plamo_worker"}),
}
RESOURCE_FIELDS = frozenset({"adapter", "model", "endpoint", "checkpoint_path", "worker_python", "device", "manifest_path", "engine_path", "runtime_config_path", "runtime_cwd"})
# A field that the selected adapter ignores must be rejected rather than silently
# suggesting it controls inference (particularly device and credential settings).
_ADAPTER_FIELDS = {
    "firered_aed": frozenset({"adapter", "model", "checkpoint_path", "worker_python", "device"}),
    "pyannote_powerset": frozenset({"adapter", "model", "checkpoint_path", "worker_python", "device"}),
    "whisper_challenger": frozenset({"adapter", "model", "checkpoint_path", "worker_python", "device"}),
    "wespeaker_embedding": frozenset({"adapter", "model", "checkpoint_path", "worker_python", "device"}),
    "moss_events": frozenset({"adapter", "model", "checkpoint_path", "worker_python", "device"}),
    **{a: frozenset({"adapter", "model", "checkpoint_path", "worker_python", "device", "manifest_path"}) for a in MT},
    **{a: frozenset({"adapter", "endpoint", "model", "checkpoint_path", "engine_path", "runtime_config_path", "runtime_cwd"})
       for a in REASONING_ADAPTERS},
}
_RESOURCE_DEFAULTS: dict[str, dict[str, str]] = {
    **{name: {"adapter": adapter, "model": MT[adapter]["repo"],
              "checkpoint_path": MT[adapter]["destination"], "worker_python": WORKER_PYTHON,
              "device": "cuda:0", "manifest_path": DEFAULT_METADATA}
       for name, adapter in (("hy_mt3_local", "hy_mt3_worker"), ("plamo_local", "plamo_worker"))},
    "qwen4_local": {"adapter": "ninfer_qwen4", "endpoint": QWEN4_ENDPOINT, "model": "chat"},
    "qwen4_basalt": {
        "adapter": "basalt", "endpoint": QWEN4_ENDPOINT, "model": "chat",
        "runtime_cwd": "/workspace/basalt",
        "engine_path": "/workspace/basalt/bin/basalt",
        "runtime_config_path": "/workspace/basalt/basalt_config.qwen4-unbound-dflash2.json",
        "checkpoint_path": "/workspace/models/nokeepai-Qwen4-35B-A3B-Unbound-Basalt/"
                           "Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt",
    },
    "moss_local": {
        "adapter": "moss_events",
        "model": "OpenMOSS-Team/MOSS-Transcribe-Diarize",
        "checkpoint_path": "/workspace/models/MOSS-Transcribe-Diarize",
        "worker_python": "/workspace/nvidia-transcribe/.venv-moss/bin/python",
        "device": "cuda:0",
    },
}
_ROLE_DEFAULTS = {
    "asr": "moss_local",
    "translation_review": "qwen4_basalt",
    "primary_translation": "hy_mt3_local",
    "fallback_translation": "plamo_local",
}
# Uses that the default review model serves worse than NInfer (#189 evaluation).
# They belong to the default allocation: a configuration that names its own
# review resource gets every use on it unless its reasoning section says otherwise.
_REASONING_DEFAULTS = {name: {"resource": "qwen4_local"} for name in ("picture_cards", "visual_addressee")}
_ID = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")


@dataclass(frozen=True)
class ModelResource:
    name: str
    adapter: str
    model: str | None = None
    endpoint: str | None = None
    checkpoint_path: str | None = None
    worker_python: str | None = None
    device: str | None = None
    manifest_path: str | None = None
    engine_path: str | None = None
    runtime_config_path: str | None = None
    runtime_cwd: str | None = None

    def fingerprint(self) -> str:
        """Configured binding identity; rolling Qwen4 execution has a separate installation identity."""
        fields = (self.adapter, self.model, self.endpoint, self.checkpoint_path,
                  self.worker_python, self.device, None)  # Preserve accepted credential-free binding digests.
        if self.adapter in MT or self.adapter == "ninfer_qwen4":
            fields += (self.manifest_path, selected_identity(self.adapter))
        if self.adapter in REASONING_ADAPTERS:
            fields += (self.engine_path, self.runtime_config_path, self.runtime_cwd)
        return hashlib.sha256(json.dumps(fields, separators=(",", ":")).encode()).hexdigest()

def _validate_resource(name: str, spec: Mapping[str, Any]) -> ModelResource:
    if not isinstance(name, str) or not _ID.fullmatch(name):
        raise ResourceConfigError(f"Invalid resource name {name!r}")
    unexpected = set(spec) - RESOURCE_FIELDS
    if unexpected:
        raise ResourceConfigError(f"Resource {name!r} has unsupported keys: {sorted(unexpected)}")
    if not all(isinstance(v, str) and v.strip() for v in spec.values()):
        raise ResourceConfigError(f"Resource {name!r} fields must be nonempty strings")
    adapter = spec.get("adapter")
    if adapter not in _ADAPTER_FIELDS:
        raise ResourceConfigError(f"Resource {name!r} has unknown adapter {adapter!r}")
    unused = set(spec) - _ADAPTER_FIELDS[adapter]
    if unused:
        raise ResourceConfigError(
            f"Resource {name!r} adapter {adapter!r} cannot use fields: {sorted(unused)}")
    endpoint = spec.get("endpoint")
    if endpoint is not None:
        parsed = urlsplit(endpoint)
        if (parsed.scheme not in ("http", "https") or not parsed.hostname or
                parsed.username or parsed.password or parsed.query or parsed.fragment):
            raise ResourceConfigError(f"Resource {name!r} endpoint must be an HTTP(S) base URL without credentials/query")
        try:
            _ = parsed.port
        except ValueError as exc:
            raise ResourceConfigError(f"Resource {name!r} has invalid endpoint port") from exc
    if adapter in MT:
        admitted=MT[adapter]
        if not (spec.get("model")==admitted["repo"] and spec.get("checkpoint_path")==admitted["destination"]
                and spec.get("worker_python")==WORKER_PYTHON and spec.get("device")=="cuda:0"
                and Path(spec.get("manifest_path","")).is_absolute()):
            raise ResourceConfigError("Specialist MT requires the admitted model, revision path, interpreter, CUDA device and local manifest")
    if adapter == "ninfer_qwen4":
        if endpoint!=QWEN4_ENDPOINT or spec.get("model")!="chat":
            raise ResourceConfigError("Qwen4 requires the exact owned loopback endpoint 127.0.0.1:18082/v1 and served identity; migrate only the NemoVox registry")
        # A host may advance either artifact or relocate the installed engine
        # without a source commit. Installation continuity is admitted at execution.
        spec = dict(spec)
        for key, default in (("engine_path", QWEN4["engine_path"]),
                             ("runtime_config_path", QWEN4["runtime_config_path"]),
                             ("runtime_cwd", QWEN4["cwd"]),
                             ("checkpoint_path", QWEN4["checkpoint_path"])):
            spec.setdefault(key, default)
            if not Path(spec[key]).is_absolute():
                raise ResourceConfigError("Qwen4 requires absolute local installation paths")
    if adapter == "basalt":
        if endpoint != QWEN4_ENDPOINT or spec.get("model") != "chat":
            raise ResourceConfigError("Basalt requires the owned loopback endpoint 127.0.0.1:18082/v1 and served identity chat")
        # No built-in installation: every Basalt resource names its own files.
        if not all(Path(spec.get(key, "")).is_absolute() for key in
                   ("engine_path", "runtime_config_path", "runtime_cwd", "checkpoint_path")):
            raise ResourceConfigError("Basalt requires absolute engine_path, runtime_config_path, runtime_cwd and checkpoint_path")
    if adapter == "moss_events" and not (spec.get("model") and spec.get("checkpoint_path")
            and spec.get("worker_python") and spec.get("device") == "cuda:0"):
        raise ResourceConfigError("MOSS requires model, local checkpoint_path, worker_python and explicit cuda:0")
    if adapter == "firered_aed" and not (spec.get("model") and spec.get("checkpoint_path")
            and spec.get("worker_python") and spec.get("device") == "cpu"):
        raise ResourceConfigError("FireRed AED requires model, local checkpoint_path, worker_python and explicit cpu")
    if adapter == "wespeaker_embedding" and not (
            spec.get("model") and spec.get("checkpoint_path") and spec.get("worker_python")
            and spec.get("device") == "cpu"):
        raise ResourceConfigError("WeSpeaker voice evidence requires model, local checkpoint_path, worker_python and explicit cpu")
    if adapter in {"pyannote_powerset", "whisper_challenger"} and not (
            spec.get("model") and spec.get("checkpoint_path") and spec.get("worker_python")
            and spec.get("device") in {"cpu", "cuda:0"}):
        raise ResourceConfigError(f"{adapter} requires model, local checkpoint_path, worker_python and explicit cpu or cuda:0")
    return ModelResource(name=name, **dict(spec))


@dataclass(frozen=True)
class ModelResources:
    resources: Mapping[str, ModelResource]
    roles: Mapping[str, str]
    visual_inherits_review: bool = True
    reasoning: ReasoningUses = BUILT_IN

    def check_reasoning_installed(self) -> None:
        """Every separately chosen reasoning resource is present before work starts."""
        for name, resource in self.reasoning.resources.items():
            if not reasoning_available(resource):
                raise ResourceConfigError(f"Reasoning resource {name!r} local assets unavailable")

    def resolve(self, role: str, *, resource_name: str | None = None,
                endpoint: str | None = None, model: str | None = None,
                require_local_paths: bool = False) -> ModelResource:
        if role not in ROLE_ADAPTERS:
            raise ResourceConfigError(f"Unknown task role {role!r}")
        if role in {"translation_review", "visual_inspection"} and resource_name is not None and resource_name != self.roles.get(role):
            raise ResourceConfigError("Reasoning roles must use their configured binding")
        name = resource_name if resource_name is not None else self.roles.get(role)
        if not isinstance(name, str) or not _ID.fullmatch(name):
            raise ResourceConfigError(f"Role {role!r} has invalid resource name {name!r}")
        if name not in self.resources:
            raise ResourceConfigError(f"Role {role!r} references unknown resource {name!r}")
        resource = self.resources[name]
        if resource.adapter not in ROLE_ADAPTERS[role]:
            raise ResourceConfigError(f"Role {role!r} cannot use {resource.adapter!r} resource {name!r}")
        if endpoint is not None or model is not None:
            raise ResourceConfigError("Select a configured local worker resource instead of endpoint/model overrides")
        if require_local_paths:
            for attr in ("checkpoint_path", "worker_python", "manifest_path"):
                location = getattr(resource, attr)
                if location and not Path(location).exists():
                    raise ResourceConfigError(
                        f"Resource {name!r} {attr} is unavailable (configure an installed local path)")
            if resource.adapter in REASONING_ADAPTERS and not reasoning_available(resource):
                raise ResourceConfigError(f"Selected reasoning resource {name!r} local assets unavailable")
        return resource

    def public_bindings(self) -> dict[str, dict[str, str]]:
        """Troubleshooting inventory with no tokens, endpoint hostnames, or local paths."""
        result = {}
        for role, name in self.roles.items():
            resource = self.resolve(role)
            result[role] = {"resource": name, "adapter": resource.adapter, "fingerprint": resource.fingerprint()[:12]}
        return result


def reasoning_available(resource: ModelResource) -> bool:
    if resource.adapter == "basalt":
        from nvidia_transcribe.basalt_runtime import available
    else:
        from nvidia_transcribe.qwen4_runtime import available
    return available(resource)


def load_model_resources(
    path: str | Path | None = None, *, environ: Mapping[str, str] | None = None
) -> ModelResources:
    """Resolve the configured local worker registry without inference."""
    env = os.environ if environ is None else environ
    if {"ASR_BASE_URL", "ASR_MODEL"} & env.keys():
        raise ResourceConfigError("Retired ASR endpoint overrides; configure a MOSS local worker resource")
    if {"SWIFTU_BASE_URL", "SWIFTU_MODEL"} & env.keys():
        raise ResourceConfigError("Retired SWIFTU_* environment settings; remove them")
    if {"TEXT_BASE_URL", "TEXT_MODEL"} & env.keys():
        raise ResourceConfigError("Retired generic text endpoint overrides; remove TEXT_BASE_URL and TEXT_MODEL")
    requested = path if path is not None else env.get("NEMOVOX_MODEL_RESOURCES")
    resources = {name: dict(spec) for name, spec in _RESOURCE_DEFAULTS.items()}
    roles = dict(_ROLE_DEFAULTS)
    reasoning: Any = {}
    role_overrides: dict[str, str] = {}
    if requested:
        config_path = Path(requested).expanduser()
        try:
            doc = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ResourceConfigError(f"Cannot load model resource config {config_path.name!r}: {exc}") from exc
        if not isinstance(doc, dict) or set(doc) - {"version", "resources", "roles", "reasoning"}:
            raise ResourceConfigError("Resource config must contain only version, resources, roles, reasoning")
        if doc.get("version") != 1:
            raise ResourceConfigError("Unsupported model resource config version; expected 1")
        overrides = doc.get("resources", {})
        role_overrides = doc.get("roles", {})
        reasoning = doc.get("reasoning", {})
        if not isinstance(overrides, dict) or not isinstance(role_overrides, dict):
            raise ResourceConfigError("resources and roles must be objects")
        for name, spec in overrides.items():
            if not isinstance(spec, dict):
                raise ResourceConfigError(f"Resource {name!r} definition must be an object")
            prior = resources.get(name, {})
            merged = {**prior, **spec}
            if name == "moss_local" and "model" in spec and spec["model"] != prior.get("model"):
                if "checkpoint_path" not in spec or "worker_python" not in spec:
                    raise ResourceConfigError("A different local recognition model requires explicit checkpoint and worker paths")
            resources[name] = merged
        if set(role_overrides) - ROLE_ADAPTERS.keys():
            raise ResourceConfigError(f"Unknown roles: {sorted(set(role_overrides) - ROLE_ADAPTERS.keys())}")
        for role, name in role_overrides.items():
            if not isinstance(name, str) or not _ID.fullmatch(name):
                raise ResourceConfigError(f"Role {role!r} must reference a valid resource name")
        roles.update(role_overrides)

    # Inherit the selected review resource unless vision is explicitly bound.
    visual_inherits_review = "visual_inspection" not in roles
    roles.setdefault("visual_inspection", roles["translation_review"])
    validated = {name: _validate_resource(name, spec) for name, spec in resources.items()}
    if isinstance(reasoning, dict) and "translation_review" not in role_overrides:
        reasoning = {**_REASONING_DEFAULTS, **{
            name: {**_REASONING_DEFAULTS.get(name, {}), **spec} if isinstance(spec, dict) and spec else spec
            for name, spec in reasoning.items()}}
    try:
        uses = ReasoningUses.from_mapping(reasoning, validated)
    except ValueError as exc:
        raise ResourceConfigError(str(exc)) from exc
    for name, resource in uses.resources.items():
        if resource.adapter not in REASONING_ADAPTERS:
            raise ResourceConfigError(f"Reasoning uses cannot run on {resource.adapter!r} resource {name!r}")
    registry = ModelResources(resources=validated, roles=roles, visual_inherits_review=visual_inherits_review,
                              reasoning=uses)
    for role in ROLE_ADAPTERS:
        if role in {"speech_activity", "source_overlap", "source_challenger", "source_voice"} and role not in roles:
            continue
        registry.resolve(role)
    # The selected review session also owns visual inference. A distinct
    # configured identity cannot be silently replaced by the review binding.
    if registry.resolve("visual_inspection").fingerprint() != registry.resolve("translation_review").fingerprint():
        raise ResourceConfigError("Selected visual_inspection must share the translation_review binding; set reasoning.visual_evidence.resource to use another")
    return registry

"""Every reasoning-model call in the application, and how each one runs.

One table names each use with its built-in effort, thinking limit and answer
limit. The ``reasoning`` section of the model-resource configuration can change
any of these per use, and can point a use at another configured reasoning
resource. Anything the section omits keeps its built-in value.

This module only resolves settings. It starts nothing and holds no paths,
endpoints or credentials of its own; the managed client owns acquisition.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from nvidia_transcribe.semantic_processing import EFFORTS, StageInference

# Requests are refused above this by the Messages client's bounded length retry.
RETRY_TOKENS = 32768
FIELDS = frozenset({"resource", "effort", "thinking_budget", "max_tokens"})


@dataclass(frozen=True)
class ReasoningUse:
    effort: str
    thinking_budget: int
    # None: the call site sizes its own answer (one row per image, for example)
    # and the thinking limit is added on top.
    max_tokens: int | None
    resource: str | None = None
    configured: bool = False

    def controls(self, *, answer_tokens: int | None = None, retry: bool = False) -> StageInference:
        cap = self.max_tokens
        if cap is None:
            if answer_tokens is None:
                raise ValueError("This reasoning use sizes its own answer")
            cap = fit(self.thinking_budget, answer_tokens)
        return StageInference(self.effort, self.thinking_budget, cap,
                              RETRY_TOKENS if retry and cap < RETRY_TOKENS else None)


def fit(thinking_budget: int, answer_tokens: int) -> int:
    """The smallest completion limit that keeps this thinking and answer room."""
    cap = max(256, thinking_budget + answer_tokens)
    while thinking_budget and thinking_budget > cap - min(max(512, cap // 4), cap // 2) - 16:
        cap += 256
    return cap


USES: Mapping[str, ReasoningUse] = {
    # Recognition
    "recognition_names": ReasoningUse("low", 2048, 8192),
    "burned_captions": ReasoningUse("none", 0, None),
    # Pictures
    "picture_cards": ReasoningUse("none", 0, None),
    "visual_addressee": ReasoningUse("high", 8192, 12288),
    "visual_evidence": ReasoningUse("xhigh", 8192, 12288),
    # Review: one call owns a whole batch of decisions
    "proposal": ReasoningUse("high", 16384, 24576),
    # Low effort wrote as well as high here (#202). It does not suit "proposal",
    # where it asks for evidence more often, or "comparison", where it rejects
    # good corrections.
    "evidence_proposal": ReasoningUse("low", 16384, 24576),
    "comparison": ReasoningUse("high", 16384, 24576),
    "corrective_generation": ReasoningUse("high", 8192, 12288),
    "corrective_assessment": ReasoningUse("xhigh", 8192, 12288),
    "term_consistency": ReasoningUse("high", 16384, 24576),
    "sign_translation": ReasoningUse("high", 2048, 8192),
    # Optional semantic stages
    "narrative_context": ReasoningUse("xhigh", 2048, 16384),
    "continuity_smoothing": ReasoningUse("xhigh", 1024, 8192),
    "interpretation": ReasoningUse("low", 2048, 8192),
    "adjudication": ReasoningUse("low", 1024, 8192),
}
VISUAL_USES = frozenset({"burned_captions", "picture_cards", "visual_addressee", "visual_evidence"})


def _merge(name: str, spec: Any) -> ReasoningUse:
    default = USES[name]
    if not isinstance(spec, dict) or not spec:
        raise ValueError(f"reasoning.{name} must be a nonempty object")
    extra = set(spec) - FIELDS
    if extra:
        raise ValueError(f"reasoning.{name} has unsupported keys: {sorted(extra)}")
    resource = spec.get("resource")
    if "resource" in spec and (not isinstance(resource, str) or not resource):
        raise ValueError(f"reasoning.{name}.resource must name a configured resource")
    effort = spec.get("effort", default.effort)
    if effort not in EFFORTS:
        raise ValueError(f"reasoning.{name}.effort must be one of {sorted(EFFORTS)}")
    budget = spec.get("thinking_budget", 0 if effort == "none" else default.thinking_budget)
    if type(budget) is not int:
        raise ValueError(f"reasoning.{name}.thinking_budget must be an integer")
    if "max_tokens" in spec:
        cap = spec["max_tokens"]
        if type(cap) is not int:
            raise ValueError(f"reasoning.{name}.max_tokens must be an integer")
    elif default.max_tokens is None or budget == default.thinking_budget:
        cap = default.max_tokens
    else:
        # A changed thinking limit keeps the built-in room for the answer.
        cap = fit(budget, default.max_tokens - default.thinking_budget)
    use = ReasoningUse(effort, budget, cap, resource, configured=bool(set(spec) - {"resource"}))
    try:
        use.controls(answer_tokens=512)
    except ValueError as exc:
        raise ValueError(f"reasoning.{name}: {exc}") from exc
    return use


@dataclass(frozen=True)
class ReasoningUses:
    """The effective settings of every use, with any separately chosen resources."""
    uses: Mapping[str, ReasoningUse] = field(default_factory=lambda: dict(USES))
    # Name -> ModelResource, only for resources the section names.
    resources: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, section: Any, resources: Mapping[str, Any]) -> "ReasoningUses":
        if not isinstance(section, dict):
            raise ValueError("reasoning must be an object")
        unknown = set(section) - set(USES)
        if unknown:
            raise ValueError(f"Unknown reasoning uses: {sorted(unknown)}; expected {sorted(USES)}")
        uses = {**USES, **{name: _merge(name, spec) for name, spec in section.items()}}
        named = {use.resource for use in uses.values() if use.resource is not None}
        missing = named - set(resources)
        if missing:
            raise ValueError(f"reasoning names unknown resources: {sorted(missing)}")
        return cls(uses, {name: resources[name] for name in sorted(named)})

    def controls(self, name: str, **kwargs) -> StageInference:
        return self.uses[name].controls(**kwargs)

    def configured(self, name: str) -> bool:
        return self.uses[name].configured

    def resource(self, name: str) -> Any:
        """The use's own resource, or None for the stage's default resource."""
        chosen = self.uses[name].resource
        return None if chosen is None else self.resources[chosen]


BUILT_IN = ReasoningUses()


def uses_of(client: Any) -> ReasoningUses:
    uses = getattr(client, "reasoning_uses", None)
    return uses if isinstance(uses, ReasoningUses) else BUILT_IN


def for_use(client: Any, name: str) -> Any:
    """The client this use must call; a plain client serves every use itself."""
    return client.for_use(name) if isinstance(getattr(client, "reasoning_uses", None), ReasoningUses) else client


def controls_for(client: Any, name: str, **kwargs) -> StageInference:
    return uses_of(client).controls(name, **kwargs)


def identity_for(client: Any, name: str) -> dict[str, Any]:
    """What a checkpoint binds for one use: its settings and actual runtime."""
    use = uses_of(client).uses[name]
    return {"effort": use.effort, "thinking_budget": use.thinking_budget, "max_tokens": use.max_tokens,
            "runtime": getattr(for_use(client, name), "execution_fingerprint", None)}


def recorded_controls(request: Any, name: str) -> StageInference:
    """The settings a retained request was made with, for offline validation.

    The current configuration must not decide whether an earlier answer is valid.
    """
    if not isinstance(request, dict) or "reasoning_effort" not in request:
        return BUILT_IN.controls(name)
    return StageInference(request["reasoning_effort"], request.get("thinking_budget"), request.get("max_tokens"))

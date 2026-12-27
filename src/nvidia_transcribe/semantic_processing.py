"""Validated controls for the single native review pipeline.

Configuration is declarative. It grants no source, comparison or resource
authority. None means the existing stage envelope, not an implicit retry or
resource substitution. Model-mediated optional semantic stages remain disabled
by default; report-only caption admission is automatic when observations exist.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from typing import Any
import json
from pathlib import Path

SCHEMA_VERSION = 1
EFFORTS = frozenset({"none", "low", "medium", "high", "xhigh"})
STAGES = ("proposal", "comparison", "interpretation", "adjudication")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _object(value, cls):
    _require(isinstance(value, dict), f"{cls.__name__} must be an object")
    extra = set(value) - {field.name for field in fields(cls)}
    _require(not extra, f"Unknown {cls.__name__} fields: {sorted(extra)}")
    return value


def _integer(value, low, high, name):
    _require(type(value) is int and low <= value <= high,
             f"{name} must be an integer in {low}..{high}")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


@dataclass(frozen=True)
class StageInference:
    effort: str
    thinking_budget: int
    max_tokens: int
    retry_max_tokens: int | None = None

    def __post_init__(self):
        _require(isinstance(self.effort, str) and self.effort in EFFORTS,
                 "Unsupported reasoning effort")
        _integer(self.max_tokens, 256, 262144, "max_tokens")
        _integer(self.thinking_budget, 0, self.max_tokens - 256, "thinking_budget")
        _require((self.effort == "none" and self.thinking_budget == 0)
                 or (self.effort != "none" and self.thinking_budget >= 1024),
                 "Thinking disabled requires none/0; enabled requires >=1024 tokens")
        if self.thinking_budget:
            reserve = min(max(512, self.max_tokens // 4), self.max_tokens // 2)
            _require(self.thinking_budget <= self.max_tokens - reserve - 16,
                     "Thinking budget exceeds application answer reserve")
        if self.retry_max_tokens is not None:
            _integer(self.retry_max_tokens, self.max_tokens + 1, 32768, "retry_max_tokens")

    @classmethod
    def from_mapping(cls, value):
        data = _object(value, cls)
        _require({"effort", "thinking_budget", "max_tokens"} <= set(data),
                 "Explicit stage controls require effort, thinking_budget and max_tokens")
        return cls(**data)

    def wire(self, *, include_retry=True):
        return {"reasoning_effort": self.effort, "thinking_budget": self.thinking_budget,
                "strict_reasoning_effort": True,
                **({"retry_max_tokens": self.retry_max_tokens}
                   if include_retry and self.retry_max_tokens is not None else {})}


@dataclass(frozen=True)
class SemanticProcessingConfig:
    version: int = SCHEMA_VERSION
    interpretation: str = "off"
    hypotheses: int = 1
    adjudication: str = "off"
    realization_use_interpretation: bool = False
    comparison_use_interpretation: bool = False
    uncertainty_policy: str = "advisory"
    proposal_source_projection: str = "standard"
    meaning_policy: str = "standard"
    context_mode: str | None = None
    context_max_bytes: int | None = None
    context_before: int | None = None
    context_after: int | None = None
    batch_size: int | None = None
    proposal: StageInference | None = None
    comparison: StageInference | None = None
    interpretation_inference: StageInference | None = None
    adjudication_inference: StageInference | None = None
    narrative_context: str = "off"
    narrative_reconcile: bool = False
    staged_selection: bool = False
    comparison_context: str = "recording"
    continuity_smoothing: bool = False
    advisory_gap_nomination: bool | None = None  # automatic report-only admission
    primary_pressure_conditioning: bool = False
    # None delegates opportunity admission to the ordinary automatic route.
    # Explicit caps (including zero) are advanced diagnostic/resource controls.
    corrective_realization_limit: int | None = None

    def __post_init__(self):
        _require(type(self.version) is int and self.version == SCHEMA_VERSION,
                 "Unsupported semantic configuration version")
        for name, choices in (
            ("interpretation", ("off", "source")),
            ("adjudication", ("off", "source_supported")),
            ("uncertainty_policy", ("advisory", "preserve_primary_on_unresolved")),
            ("proposal_source_projection", ("standard", "mask_targets", "source_only")),
            ("meaning_policy", ("standard", "meaning_contrast")),
            ("context_mode", (None, "english", "bilingual")),
            ("narrative_context", ("off", "global", "progressive")),
            ("comparison_context", ("recording", "local", "source", "practical")),
        ):
            _require(getattr(self, name) in choices, f"Unsupported {name}")
        _integer(self.hypotheses, 1, 2, "hypotheses")
        for name in ("realization_use_interpretation", "comparison_use_interpretation", "narrative_reconcile", "staged_selection", "continuity_smoothing"):
            _require(type(getattr(self, name)) is bool, f"{name} must be boolean")
        for name, low, high in (("context_max_bytes", 1024, 180000),
                                ("context_before", 0, 64), ("context_after", 0, 64),
                                ("batch_size", 1, 64)):
            value = getattr(self, name)
            if value is not None:
                _integer(value, low, high, name)
        for name in ("proposal", "comparison", "interpretation_inference", "adjudication_inference"):
            value = getattr(self, name)
            _require(value is None or isinstance(value, StageInference),
                     f"{name} requires validated stage controls")
        _require(type(self.primary_pressure_conditioning) is bool, "primary_pressure_conditioning must be boolean")
        if self.corrective_realization_limit is not None:
            _integer(self.corrective_realization_limit, 0, 32, "corrective_realization_limit")
        if self.corrective_realization_limit:
            _require(not self.staged_selection and not self.continuity_smoothing
                     and self.uncertainty_policy == "advisory"
                     and self.context_mode != "english",
                     "Corrective realization requires ordinary native source-grounded selection")
        _require(self.advisory_gap_nomination is None or type(self.advisory_gap_nomination) is bool,
                 "advisory_gap_nomination must be boolean or null")
        if self.primary_pressure_conditioning:
            _require(self.staged_selection and self.comparison_context == "practical"
                     and self.interpretation == "off" and not self.continuity_smoothing
                     and self.context_mode != "english", "Primary pressure conditioning requires practical bilingual review")
        if self.interpretation == "off":
            _require(self.hypotheses == 1 and self.adjudication == "off"
                     and not self.realization_use_interpretation
                     and not self.comparison_use_interpretation
                     and self.uncertainty_policy == "advisory"
                     and self.interpretation_inference is None
                     and self.adjudication_inference is None,
                     "Interpretation-dependent controls require interpretation=source")
        if self.adjudication == "off":
            _require(self.uncertainty_policy == "advisory" and self.adjudication_inference is None,
                     "Adjudication-dependent controls require source_supported adjudication")
        _require(self.comparison_context != "practical" or self.staged_selection,
                 "Practical source context requires preferred selection")
        _require(self.comparison_context != "practical" or self.narrative_context == "off",
                 "Practical raw-source context is an alternative to narrative catalog exposure")
        _require(not self.continuity_smoothing or self.staged_selection,
                 "Continuity smoothing requires explicit staged selection eligibility")
        _require(self.narrative_context == "off" or self.comparison_context != "local",
                 "Narrative catalog exposure is not local-only context")
        _require(not self.narrative_reconcile or self.narrative_context == "progressive",
                 "Narrative reconciliation requires progressive construction")
        _require(not (self.context_mode == "english" and
                      (self.interpretation == "source" or self.proposal_source_projection == "source_only"
                       or self.narrative_context != "off" or self.comparison_context in ("source", "practical"))),
                 "Source-only processing requires bilingual recording context")

    @classmethod
    def from_mapping(cls, value: Any):
        data = dict(_object(value, cls))
        for name in ("proposal", "comparison", "interpretation_inference", "adjudication_inference"):
            if data.get(name) is not None:
                data[name] = StageInference.from_mapping(data[name])
        return cls(**data)

    @classmethod
    def from_file(cls, path):
        path = Path(path)
        # This is a small configuration document, never arbitrary prompt text.
        with path.open("rb") as handle:
            raw = handle.read(65537)
        _require(len(raw) <= 65536, "Semantic configuration exceeds 64 KiB")
        return cls.from_mapping(json.loads(raw, object_pairs_hook=unique_object))

    def as_dict(self):
        data = asdict(self)
        # Disabled feature must not change existing native checkpoint identities.
        if self.narrative_context == "off":
            del data["narrative_context"]
        if not self.narrative_reconcile:
            del data["narrative_reconcile"]
        if not self.staged_selection:
            del data["staged_selection"]
        if not self.continuity_smoothing:
            del data["continuity_smoothing"]
        if self.comparison_context == "recording":
            del data["comparison_context"]
        # Explicit false is an override, not the automatic default. The
        # review signature excludes this field in every mode.
        if self.advisory_gap_nomination is None:
            del data["advisory_gap_nomination"]
        if not self.primary_pressure_conditioning:
            del data["primary_pressure_conditioning"]
        if self.corrective_realization_limit is None:
            del data["corrective_realization_limit"]
        return data

    @property
    def active(self):
        # Report-only automatic/default or explicit opt-out does not activate
        # review or require native source ownership on bypass routes.
        policy = replace(self, advisory_gap_nomination=None) if self.advisory_gap_nomination is False else self
        if policy.corrective_realization_limit == 0:
            policy = replace(policy, corrective_realization_limit=None)
        return policy != SemanticProcessingConfig()

    def validate_route(self, *, translator, review_profile, wire_protocol=None,
                       context_mode=None, native=None, same_language=False):
        if not self.active:
            return
        _require(translator == "specialist" and review_profile != "off" and not same_language,
                 "Semantic controls require active specialist translation review")
        if wire_protocol is not None:
            _require(wire_protocol == "ninfer_messages", "Semantic controls require native Messages")
        if native is not None:
            _require(native, "Semantic controls require native source occurrence ownership")
        mode = self.context_mode or context_mode
        if self.corrective_realization_limit:
            _require(mode != "english", "Corrective realization requires bilingual source context")
        if (self.interpretation == "source" or self.proposal_source_projection == "source_only"
                or self.narrative_context != "off" or self.comparison_context in ("source", "practical")):
            _require(mode != "english", "Source-only processing requires bilingual recording context")

    # A per-run setting here wins over the host's ``reasoning`` section.
    def interpretation_controls(self, uses):
        return self.interpretation_inference or uses.controls("interpretation")

    def adjudication_controls(self, uses):
        return self.adjudication_inference or uses.controls("adjudication")

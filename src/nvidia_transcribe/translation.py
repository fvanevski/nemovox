"""Local multilingual subtitle translation backends and utterance-ID-anchored contract."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nvidia_transcribe.refinement import GlossaryConfig
from nvidia_transcribe.resource_lifecycle import ModelLifecycle

VALID_TRANSLATION_BACKENDS = ("specialist", "none")
DEDICATED_TRANSLATION_BACKENDS = frozenset({"specialist"})
VALID_TRANSLATION_STYLES = ("natural", "literal", "expressive")

def is_english_source_to_english(source_language: str | None, target_language: str | None) -> bool:
    """Recognize already-English speech destined for English subtitle rendering."""
    def base(value: str | None) -> str:
        return (value or "").strip().lower().replace("_", "-").split("-", 1)[0]

    return base(source_language) in {"en", "eng", "english"} and base(target_language) in {"en", "eng", "english"}


@dataclass(frozen=True)
class TranslationConfig:
    backend: str = "specialist"
    style: str = "natural"
    target_language: str = "en"
    connected_hypotheses: bool = False
    resource_fingerprint: str = ""


def _src_text(utt: dict[str, Any]) -> str:
    txt = utt.get("refined_text")
    if txt is not None and str(txt).strip():
        return str(txt).strip()
    return str(utt.get("source_text") or "").strip()


def translate_utterances(
    utterances: list[dict[str, Any]],
    *,
    source_language: str | None,
    config: TranslationConfig | None = None,
    glossary: GlossaryConfig | None = None,
    lifecycle: ModelLifecycle | None = None,
    specialist_resources: Any = None,
    checkpoint_path: str | Path | None = None,
    resume: bool = True,
    signs: Any = (),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Translate utterances into target English subtitles while preserving source IDs and timing.

    ``signs`` are optional on-screen text rows that share the specialist batch;
    their results are returned under ``sign_translations`` in the summary.
    """
    cfg = config or TranslationConfig()
    if cfg.backend not in VALID_TRANSLATION_BACKENDS:
        raise ValueError(f"Unsupported translator backend {cfg.backend!r}")
    if cfg.style not in VALID_TRANSLATION_STYLES:
        raise ValueError(f"Unsupported translation style {cfg.style!r}")

    out_utts = [{**u} for u in utterances]
    for u in out_utts:
        u.pop("translation_unit_candidate", None)
        u.pop("translation_unit", None)
    for i, u in enumerate(out_utts):
        uid = str(u.get("utterance_id") or u.get("id") or f"utt-{i:04d}")
        u["grouped_utterance_ids"] = [uid]

    if cfg.backend == "none":
        for u in out_utts:
            u["translated_text"] = _src_text(u)
            u["translation_status"] = "bypassed_source_kept"
        return out_utts, {"backend": "none", "style": cfg.style, "total_utterances": len(out_utts)}

    gl = glossary or GlossaryConfig()
    if cfg.backend == "specialist":
        from nvidia_transcribe.specialist_translation import translate_specialist
        return translate_specialist(out_utts, source_language=source_language, config=cfg,
            glossary=gl, resources=specialist_resources, lifecycle=lifecycle,
            checkpoint_path=checkpoint_path, resume=resume, signs=signs)

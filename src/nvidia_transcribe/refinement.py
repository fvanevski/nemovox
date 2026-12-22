"""Experimental localized transcript refinement and structured patch proposals (Phase C).

Strictly non-authoritative: emits structured patch proposals referencing
immutable ``source_unit_ids`` with ``status="proposed_only"``. Never mutates
canonical recording transcripts automatically.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from nvidia_transcribe.metrics import compute_cer, compute_wer, normalize_latin_words, normalize_zh_chars


@dataclass(frozen=True)
class PatchProposal:
    proposal_id: str
    case_id: str
    language: str
    method: str  # "C1_contextual_audio" | "C2_text_reasoning_only" | "C2_audio_verified"
    source_unit_ids: list[str]
    utterance_id: str | None
    source_start_s: float | None
    source_end_s: float | None
    before_text: str
    proposed_text: str
    changed: bool
    audio_verified: bool
    reasoning_content: str | None
    rationale: str
    status: str = "proposed_only"  # Experimental safety boundary: NEVER auto-applied.

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _levenshtein(a: list[str], b: list[str]) -> int:
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[m]


def select_suspicious_utterances(
    utterances: list[dict[str, Any]],
    *,
    glossary_terms: list[str] | None = None,
    max_candidates: int = 20,
) -> list[dict[str, Any]]:
    """Bounded localization: flag only genuinely suspicious or uncertain utterances."""
    glossary_low = [t.strip().lower() for t in (glossary_terms or []) if t.strip()]
    flagged: list[dict[str, Any]] = []

    for utt in utterances:
        text = str(utt.get("source_text") or "").strip()
        if not text:
            continue
        reasons: list[str] = []
        prov = utt.get("timestamp_provenance") or {}
        timing_status = prov.get("timing_status") or "unknown"
        if timing_status in {"partial", "failed", "unavailable"}:
            reasons.append(f"timing_{timing_status}")

        has_cjk = any(0x4E00 <= ord(ch) <= 0x9FFF for ch in text)
        has_latin = any("a" <= ch.lower() <= "z" for ch in text)
        if has_cjk and has_latin:
            reasons.append("mixed_cjk_latin")

        words = [w for w in re.split(r"\s+", text) if w]
        if len(text) <= 4 or (not has_cjk and len(words) <= 2):
            reasons.append("very_short_fragment")

        if glossary_low:
            tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ']{3,}", text.lower())
            for tok in tokens:
                for g in glossary_low:
                    if tok != g and abs(len(tok) - len(g)) <= 2 and _levenshtein(list(tok), list(g)) <= 2:
                        reasons.append(f"glossary_near_miss:{tok}->{g}")
                        break

        if reasons:
            flagged.append(
                {
                    "utterance_id": utt.get("utterance_id") or utt.get("id"),
                    "source_start": utt.get("source_start"),
                    "source_end": utt.get("source_end"),
                    "source_text": text,
                    "reasons": reasons,
                }
            )
            if len(flagged) >= max_candidates:
                break
    return flagged


def build_c2_text_probe_messages(
    *,
    target_text: str,
    language: str,
    prev_text: str = "",
    next_text: str = "",
    glossary_terms: list[str] | None = None,
) -> list[dict[str, str]]:
    """Build deterministic text-only reasoning prompt for suspect-span detection (C2a)."""
    lang_label = "Mandarin Chinese" if language == "zh" else ("French" if language == "fr" else language)
    terms_str = ", ".join(glossary_terms) if glossary_terms else "(none)"
    sys_msg = (
        "You are an ASR transcript auditor. Inspect ONLY the target segment using neighboring context "
        "and domain terms. If the target looks completely accurate, respond with changed=false and keep "
        "proposed_text identical to target_text. Never translate into another language. "
        "Return strict JSON with keys: changed (bool), proposed_text (string), confidence (0..1 float), rationale (string)."
    )
    user_msg = (
        f"Language: {lang_label}\n"
        f"Known glossary/proper nouns: {terms_str}\n"
        f"Previous segment: {prev_text or '(none)'}\n"
        f"Target segment: {target_text}\n"
        f"Next segment: {next_text or '(none)'}\n"
        "Respond with JSON only."
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def parse_c2_probe_response(raw_response: dict[str, Any], *, fallback_text: str) -> dict[str, Any]:
    """Parse OpenAI-compatible vLLM chat completion including Nemotron reasoning_content safely."""
    choices = raw_response.get("choices") or []
    if not choices:
        return {
            "status": "empty_choices",
            "reasoning_content": None,
            "changed": False,
            "proposed_text": fallback_text,
            "rationale": "empty_choices",
        }
    msg = choices[0].get("message") or {}
    content = str(msg.get("content") or "").strip()
    reasoning = msg.get("reasoning_content")
    if reasoning is None:
        reasoning = msg.get("reasoning")
    reasoning_str = str(reasoning).strip() if reasoning else None

    # Handle fallback <think>...</think> inline tags if reasoning-parser didn't split them
    if reasoning_str is None and "<think>" in content and "</think>" in content:
        m = re.search(r"<think>(.*?)</think>(.*)", content, flags=re.DOTALL)
        if m:
            reasoning_str = m.group(1).strip()
            content = m.group(2).strip()

    # Extract first valid JSON object using raw_decode so repeated trailing blocks don't fail parsing
    first_brace = content.find("{")
    if first_brace < 0:
        return {
            "status": "parse_error",
            "reasoning_content": reasoning_str,
            "raw_content": content,
            "degenerate_repetition": False,
            "changed": False,
            "proposed_text": fallback_text,
            "rationale": "no_json_object_in_response",
        }
    try:
        decoder = json.JSONDecoder()
        parsed, end_idx = decoder.raw_decode(content, first_brace)
    except json.JSONDecodeError as exc:
        return {
            "status": "parse_error",
            "reasoning_content": reasoning_str,
            "raw_content": content,
            "degenerate_repetition": False,
            "changed": False,
            "proposed_text": fallback_text,
            "rationale": f"json_decode_error: {exc}",
        }

    trailing = content[end_idx:].strip()
    degenerate_repetition = bool(trailing) and trailing.startswith("{")
    prop_text = str(parsed.get("proposed_text") or fallback_text).strip()
    text_differs = prop_text != fallback_text.strip()
    changed = bool(parsed.get("changed")) and text_differs
    flag_contradiction = (not bool(parsed.get("changed"))) and text_differs
    return {
        "status": "ok",
        "reasoning_content": reasoning_str,
        "degenerate_repetition": degenerate_repetition,
        "flag_contradiction": flag_contradiction,
        "changed": changed,
        "proposed_text": prop_text if changed else fallback_text,
        "confidence": parsed.get("confidence"),
        "rationale": str(parsed.get("rationale") or ""),
    }


def evaluate_refinement_against_reference(
    *,
    before_text: str,
    proposed_text: str,
    reference_text: str | None,
    language: str,
) -> dict[str, Any]:
    """Compute exact WER/CER deltas, fixes, regressions, and false-correction classification."""
    changed = proposed_text.strip() != before_text.strip()
    if reference_text is None:
        return {
            "reference_verified": False,
            "changed": changed,
            "before_metric": None,
            "after_metric": None,
            "fixed_to_exact_match": None,
            "false_correction": None,
            "outcome": "unverified_changed" if changed else "unverified_unchanged",
        }

    if language == "zh":
        m_before = compute_cer(reference_text, before_text)
        m_after = compute_cer(reference_text, proposed_text)
        b_exact = normalize_zh_chars(before_text) == normalize_zh_chars(reference_text)
        a_exact = normalize_zh_chars(proposed_text) == normalize_zh_chars(reference_text)
        metric_name = "cer"
        val_before = m_before["cer"]
        val_after = m_after["cer"]
        edits_before = m_before["edits"]
        edits_after = m_after["edits"]
    else:
        m_before = compute_wer(reference_text, before_text)
        m_after = compute_wer(reference_text, proposed_text)
        b_exact = normalize_latin_words(before_text) == normalize_latin_words(reference_text)
        a_exact = normalize_latin_words(proposed_text) == normalize_latin_words(reference_text)
        metric_name = "wer"
        val_before = m_before["wer"]
        val_after = m_after["wer"]
        edits_before = m_before["edits"]
        edits_after = m_after["edits"]

    false_correction = bool(b_exact and changed and not a_exact)
    if not changed:
        outcome = "unchanged_correct" if b_exact else "missed_error"
    elif false_correction:
        outcome = "false_correction"
    elif edits_after < edits_before:
        outcome = "improved"
    elif edits_after > edits_before:
        outcome = "degraded"
    else:
        outcome = "neutral_edit"

    return {
        "reference_verified": True,
        "metric_name": metric_name,
        "changed": changed,
        "before_metric": val_before,
        "after_metric": val_after,
        "edits_before": edits_before,
        "edits_after": edits_after,
        "net_edits_reduced": edits_before - edits_after,
        "initially_exact": b_exact,
        "after_exact": a_exact,
        "false_correction": false_correction,
        "outcome": outcome,
    }


# --------------------------------------------------------------------------- #
# Optional batched contextual source refinement
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class GlossaryConfig:
    characters: tuple[str, ...] = ()
    terms: tuple[str, ...] = ()
    notes: str | None = None
    translation_examples: tuple[tuple[str, str], ...] = ()
    # Application-derived name romanizations from the spoken reading the
    # recognizer heard (recognition hints). Not operator authority.
    reading_examples: tuple[tuple[str, str], ...] = ()

    def all_terms(self) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for item in (*self.characters, *self.terms):
            t = str(item).strip()
            if t and t.lower() not in seen:
                seen.add(t.lower())
                out.append(t)
        return out

    def digest(self) -> str:
        import hashlib

        payload = json.dumps(
            {"characters": list(self.characters), "terms": list(self.terms), "notes": self.notes or "",
             "translation_examples": list(self.translation_examples),
             **({"reading_examples": list(self.reading_examples)} if self.reading_examples else {})},
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def load_glossary(path_or_terms: str | Path | Sequence[str] | None) -> GlossaryConfig:
    """Load character/term glossary from YAML, JSON, or a comma-separated/list of terms."""
    if path_or_terms is None:
        return GlossaryConfig()
    if isinstance(path_or_terms, (list, tuple)):
        return GlossaryConfig(terms=tuple(str(x).strip() for x in path_or_terms if str(x).strip()))
    p = Path(str(path_or_terms))
    if p.is_file():
        raw_text = p.read_text(encoding="utf-8")
        if p.suffix.lower() in (".yaml", ".yml"):
            import yaml

            data = yaml.safe_load(raw_text) or {}
        else:
            data = json.loads(raw_text)
        if isinstance(data, list):
            return GlossaryConfig(terms=tuple(str(x).strip() for x in data if str(x).strip()))
        if not isinstance(data, dict):
            raise ValueError(f"Glossary file {p.name!r} must contain a mapping or list")
        chars_raw = data.get("characters") or []
        terms_raw = data.get("terms") or []
        if not isinstance(chars_raw, list) or not isinstance(terms_raw, list):
            raise ValueError(f"Glossary file {p.name!r} character and term fields must be lists")
        chars = tuple(str(x).strip() for x in chars_raw if str(x).strip())
        terms = tuple(str(x).strip() for x in terms_raw if str(x).strip())
        notes = str(data.get("notes")).strip() if data.get("notes") else None
        examples = data.get("translation_examples", [])
        if (not isinstance(examples, list) or len(examples)>128
                or any(not isinstance(x, dict) or set(x)!={"source","target"}
                       or any(not isinstance(x[k],str) or not x[k].strip() or len(x[k])>512
                              for k in ("source","target")) for x in examples)):
            raise ValueError("translation_examples must be bounded explicit source/target pairs")
        pairs = tuple((x["source"].strip(),x["target"].strip()) for x in examples)
        if len({a for a,b in pairs})!=len(pairs):
            raise ValueError("Duplicate source translation example")
        return GlossaryConfig(characters=chars, terms=terms, notes=notes, translation_examples=pairs)
    terms = tuple(x.strip() for x in str(path_or_terms).split(",") if x.strip())
    return GlossaryConfig(terms=terms)


def _copy_utt_unrefined(u: dict[str, Any]) -> dict[str, Any]:
    raw_txt = str(u.get("source_text") or "")
    return {
        **u,
        "raw_source_text": u.get("raw_source_text") or raw_txt,
        "refined_text": raw_txt,
        "refinement_profile": "off",
        "refinement_applied": False,
        "refinement_edit_type": "none",
        "refinement_rationale": "",
        "refinement_confidence": 1.0,
        "refinement_screen_status": "skipped_profile_off",
    }


def preserve_source_utterances(utterances: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Emit the established source-preserving projection, without inference."""
    out = [_copy_utt_unrefined(u) for u in utterances]
    return out, {"backend": "off", "profile": "off", "total_utterances": len(out), "changed_count": 0}

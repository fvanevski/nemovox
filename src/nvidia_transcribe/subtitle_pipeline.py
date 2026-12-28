"""End-to-end multilingual subtitle generation pipeline and re-render orchestrator."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from nvidia_transcribe.adaptive_admission import requested
from nvidia_transcribe import series_glossary, recognition_hints, sign_translation, source_track, adaptive_semantics as adaptive
from nvidia_transcribe.contract import normalize_language_code
from nvidia_transcribe import execution_provenance as provenance
from nvidia_transcribe.model_resources import ModelResource
from nvidia_transcribe.moss_recording import is_moss_contract, validate_moss_contract
from nvidia_transcribe.opening_drift import recognize_recording
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, ResourceLifecycleError, managed_text_client
from nvidia_transcribe import source_assessment
from nvidia_transcribe.source_assessment import assess_native_dialogue
from nvidia_transcribe.speech_activity import OBSERVATION_NAME, assess_recording_activity
from nvidia_transcribe.refinement import (
    GlossaryConfig,
    load_glossary,
    preserve_source_utterances,
)
from nvidia_transcribe.subtitles import SubtitleConfig, render_subtitles
from nvidia_transcribe.translation import (
    TranslationConfig,
    DEDICATED_TRANSLATION_BACKENDS, VALID_TRANSLATION_BACKENDS,
    is_english_source_to_english,
    translate_utterances,
)
from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances
from nvidia_transcribe.model_resources import REASONING_ADAPTERS
from nvidia_transcribe.ninfer_messages_client import (
    QUALITY_COMPLETION_TOKENS, QUALITY_EFFORT, QUALITY_THINKING_TOKENS, QUALITY_TIMEOUT_S)
from nvidia_transcribe.utterances import apply_validation_overlay


@dataclass(frozen=True)
class SubtitlePipelineConfig:
    source_language: str | None = None
    target_language: str = "en"
    audio_stream_index: int = 0
    translation: TranslationConfig = TranslationConfig(backend="specialist")
    translation_review: TranslationReviewConfig | None = None
    subtitles: SubtitleConfig = SubtitleConfig()
    formats: tuple[str, ...] = ("srt", "ass")
    episode_stem: str | None = None
    sidecar_dir: str | None = None
    overwrite_sidecar: bool = False
    resume: bool = True
    resume_translation: bool = True
    resume_translation_review: bool = True
    re_render_only: bool = False
    source_quality: str = "auto"  # configured selective recovery; otherwise native geometry
    validation_overlay_path: str | Path | None = None
    review_evidence: str = "auto"
    visual_max_frames: int = 6
    adaptive_semantics: str = "auto"
    # Automatic series glossary selection and accumulation; "off" is a
    # diagnostic override, not a user activation requirement.
    series_glossary: str = "auto"
    # Automatic recognition hotwords for recurring homophone substitutions
    # (Mandarin, Japanese); "off" is a diagnostic override.
    recognition_hints: str = "auto"
    # On-screen signs of an admitted source track: "auto" delivers them in every
    # format, "ass" keeps them out of the SRT, "off" is a diagnostic override.
    signs: str = "auto"

    def __post_init__(self):
        if self.signs not in ("auto","ass","off"):
            raise ValueError("Unsupported on-screen sign policy")
        if self.recognition_hints not in ("auto","off"):
            raise ValueError("Unsupported recognition hint policy")
        if self.series_glossary not in ("auto","off"):
            raise ValueError("Unsupported series glossary policy")
        if self.adaptive_semantics not in ("auto","off"):
            raise ValueError("Unsupported adaptive semantic mode")
        if self.translation_review is None:
            object.__setattr__(self, "translation_review", TranslationReviewConfig(
                profile="balanced" if self.translation.backend == "specialist" else "off"))
        if self.translation_review.semantic_processing.primary_pressure_conditioning and (
                not requested(self.subtitles.schedule_aware_dwell) or not {"srt","ass"}<=set(self.formats)):
            raise ValueError("Primary pressure conditioning requires schedule-aware dwell and both formats")


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def _format_utterance_transcript_lines(utterances: Sequence[dict[str, Any]], key: str, fallback_key: str | None = None,
                                       notes: dict[str, str] | None = None) -> str:
    lines: list[str] = []
    for i, u in enumerate(utterances):
        if key == "translated_text" and (
            u.get("merged_into")
            or u.get("fragment_suppressed")
            or u.get("overlay_suppressed")
            or u.get("suppressed_duplicate_of")
        ):
            continue
        uid = u.get("utterance_id") or u.get("id") or f"utt-{i:04d}"
        spk = u.get("speaker_id") or u.get("global_speaker_id") or "SPK_UNK"
        s = u.get("source_start")
        e = u.get("source_end")
        ts = f"{s:7.2f}s - {e:7.2f}s" if s is not None and e is not None else "   untimed        "
        txt = u.get(key)
        if (txt is None or not str(txt).strip()) and fallback_key:
            txt = u.get(fallback_key)
        lines.append(f"[{uid}] [{ts}] {spk}: {str(txt or '').strip()}{(notes or {}).get(uid, '')}")
    return "\n".join(lines) + ("\n" if lines else "")


def _format_canonical_transcript(utterances, source_quality) -> str:
    """Canonical source lines, each unresolved source-track reading marked after its line."""
    listed = ((source_quality or {}).get("source_track") or {}).get("unresolved_alternatives") or []
    # A line recovered in several parts carries the track's text once, after the last part.
    notes = {x["event_ids"][-1]: f" ⟦track: {x['track_alternative']}⟧" for x in listed}
    return _format_utterance_transcript_lines(utterances, "refined_text", "source_text", notes)


def _pre_overlay_review_rows(rows, review, translation):
    """Reconstruct the admitted model selection, not the operator's edits.

    The specialist MT validator separately verifies source/order/receipt
    identity; selected-unit validation below checks the historical English
    allocation. Neither projection changes the actual display rows.
    """
    from nvidia_transcribe import connected_units
    order = translation.get("source_order")
    by_id = {connected_units.uid(row): row for row in rows}
    if (not isinstance(order, list) or len(by_id) != len(rows)
            or len(order) != len(rows) or set(order) != set(by_id)):
        raise RuntimeError("Invalid pre-overlay review order")
    historical = []
    for uid in order:
        row = dict(by_id[uid])
        if (row.get("timestamp_provenance") or {}).get("timing_source") == "viewing_validation_overlay":
            interval = row.get("pre_overlay_mt_interval")
            if not isinstance(interval, list) or len(interval) != 2:
                raise RuntimeError("Missing pre-overlay review interval")
            row["source_start"], row["source_end"] = interval
        edited = row.get("overlay_text_edited") or row.get("overlay_suppressed")
        if edited:
            prior = row.get("pre_overlay_translated_text")
            if not isinstance(prior, str) or not prior.strip():
                raise RuntimeError("Missing pre-overlay review translation")
            row["translated_text"] = prior
        if "pre_overlay_translation_unit" in row:
            if "translation_unit" in row:
                raise RuntimeError("Conflicting pre-overlay review allocation")
            row["translation_unit"] = row["pre_overlay_translation_unit"]
        historical.append(row)
    connected_units.validate_selected_units(historical,
        require_complete=(bool(review.get("budget_limited_groups"))
                          or review.get("translation_unit_schema") == connected_units.SCHEMA))
    return historical


def validate_deferred_review(rows, review, translation, *, allow_viewing_overlay=False):
    """Verify deferred primary preservation and explicit limited review lineage."""
    limits = review.get("budget_limited_groups", [])
    if (allow_viewing_overlay and translation.get("backend") == "specialist"
            and (limits or review.get("status") in
                 ("completed_with_deferred_comparisons", "completed_with_deferred_evidence"))):
        rows = _pre_overlay_review_rows(rows, review, translation)
    by_id = {str(r.get("utterance_id") or r.get("id")): r for r in rows}
    seen = set()
    if not isinstance(limits, list):
        raise RuntimeError("Invalid budget-limited review summary")
    if limits:
        from nvidia_transcribe import connected_units
        from nvidia_transcribe.review_execution import evaluate_findings
        owned_groups = {tuple(connected_units.uid(rows[i]) for i in group)
                        for group in connected_units.groups(rows)}
    else:
        owned_groups = set()
    for limit in limits:
        if (not isinstance(limit, dict) or set(limit) != {"policy", "target_ids", "exhausted_ids"}
                or limit["policy"] != "compare_initial_under_budget_limit"
                or not isinstance(limit["target_ids"], list) or not limit["target_ids"]
                or not isinstance(limit["exhausted_ids"], list) or not limit["exhausted_ids"]
                or len(set(limit["target_ids"])) != len(limit["target_ids"])
                or len(set(limit["exhausted_ids"])) != len(limit["exhausted_ids"])
                or not set(limit["exhausted_ids"]) <= set(limit["target_ids"])
                or not set(limit["target_ids"]) <= set(by_id)
                or tuple(limit["target_ids"]) not in owned_groups
                or seen.intersection(limit["target_ids"])):
            raise RuntimeError("Invalid budget-limited review allocation")
        for uid in limit["target_ids"]:
            row = by_id[uid]
            ob = row.get("translation_review_evidence")
            nomination = row.get("translation_review_evidence_assessment") or {}
            if (row.get("translation_review_budget_limited") != limit
                    or row.get("translation_review_discourse_terms")
                    or row.get("translation_review_supplement_request_sha256")
                    or row.get("translation_review_caption_interpretation")
                    or row.get("translation_review_corrective_realization")
                    or (uid in limit["exhausted_ids"] and
                        (not isinstance(ob, dict) or set(ob) != {"target_id", "request", "provider", "status"}
                         or ob.get("target_id") != uid or nomination.get("target_id") != uid
                         or nomination.get("kind") not in ("visual", "acoustic")
                         or ob.get("request") != {k: nomination.get(k) for k in
                                                  ("kind", "reference_id", "question", "focus")}
                         or ob.get("status") != "batch_budget_exhausted"))
                    or (uid not in limit["exhausted_ids"] and
                        (ob is not None or nomination.get("kind") != "none"))):
                raise RuntimeError("Invalid budget-limited review receipt")
            if row.get("translated_text") != row.get("machine_translated_text"):
                comparison = row.get("translation_comparative_review") or {}
                try:
                    if not isinstance(comparison, dict):
                        raise TypeError("Invalid budget-limited comparative review")
                    if comparison.get("selection_policy") == "preferred":
                        from nvidia_transcribe.preferred_selection import validate_receipt
                        derived = validate_receipt(comparison)
                    elif "meaning_dispositions" in comparison:
                        from nvidia_transcribe.corrective_realization import reduce_candidate_assessment
                        derived = reduce_candidate_assessment(
                            {"owned_meaning": comparison["allocation_adequacy"],
                             "findings": comparison["findings"],
                             "reason": comparison["reason"]},
                            None,
                            prefer_adequate_proposal=comparison.get("selection_authority") == "adequate_proposal",
                            less_deficient_proposal=comparison.get("selection_authority") == "less_deficient_proposal",
                        )
                        if (set(comparison) - {"utterance_id", "atomic_verdict_id"} != set(derived)
                                or any(comparison[k] != v for k, v in derived.items())):
                            raise ValueError("Candidate admission receipt mismatch")
                    elif "allocation_adequacy" in comparison:
                        from nvidia_transcribe.physical_authority import reduce_assessment
                        derived = reduce_assessment(
                            {"allocation_adequacy": comparison["allocation_adequacy"],
                             "findings": comparison["findings"],
                             "reason": comparison["reason"]},
                            None,
                            prefer_adequate_proposal=comparison.get("selection_authority") == "adequate_proposal",
                        )
                        if (set(comparison) - {"utterance_id", "atomic_verdict_id"} != set(derived)
                                or any(comparison[k] != v for k, v in derived.items())):
                            raise ValueError("Typed adequacy receipt mismatch")
                    else:
                        if comparison.get("selection_policy") is not None:
                            raise ValueError("Unsupported selection policy")
                        derived = evaluate_findings({k: comparison[k] for k in ("findings", "reason")})
                except (KeyError, ValueError, TypeError) as exc:
                    raise RuntimeError("Invalid budget-limited review findings") from exc
                if (derived["choice"] != "proposal" or comparison.get("choice") != "proposal"
                        or comparison.get("utterance_id") != uid
                        or row.get("translation_review_status") != "corrected"
                        or row.get("translated_text") != row.get("translation_reviewed_text")
                        or not row.get("translation_review_comparison_request_sha256")):
                    raise RuntimeError("Invalid budget-limited review selection")
        seen.update(limit["target_ids"])
    if seen != {uid for uid, row in by_id.items() if "translation_review_budget_limited" in row}:
        raise RuntimeError("Missing budget-limited review allocation")
    if review.get("status") not in ("completed_with_deferred_comparisons","completed_with_deferred_evidence"):
        return
    comparison=set(review.get("deferred_comparison_ids") or [])
    evidence={x["target_id"] for x in review.get("supplementary_proposal_errors",[])}
    def uid(row):
        return str(row.get("utterance_id") or row.get("id"))
    observed_comparison={uid(r) for r in rows if r.get("translation_review_status")==
                         "review_deferred_comparative_preserved_machine_translation"}
    observed_evidence={uid(r) for r in rows if r.get("translation_review_status")==
                       "review_deferred_evidence_preserved_machine_translation"}
    pending=comparison|evidence
    if (not pending or comparison&evidence or comparison!=observed_comparison
            or evidence!=observed_evidence or translation.get("errors")
            or review.get("reviewed",0)+len(pending)!=len(rows)
            or any(not str(r.get("machine_translated_text") or "").strip()
                   or (uid(r) in pending and r.get("translated_text")!=r.get("machine_translated_text"))
                   for r in rows)):
        raise RuntimeError("Deferred comparative review lacks complete preserved primary MT")


def _review_binding_admitted(cfg, lifecycle_resources) -> bool:
    """The exact owned reasoning binding the review gate requires, checked before any hint request."""
    review = (lifecycle_resources or {}).get("translation_review")
    visual = (lifecycle_resources or {}).get("visual_inspection", review)
    return (review is not None and review.adapter in REASONING_ADAPTERS and visual is not None
            and visual.fingerprint() == review.fingerprint()
            and cfg.translation_review.resource_fingerprint in ("", None, review.fingerprint()))


def _recognize_with_hints(media, *, out_dir, cfg, asr_resource, lifecycle, lifecycle_resources,
                          text_client, first=None, first_dir=None):
    """Recognition with the tiered hints; returns contract, receipt, input refs and a note."""
    def run_pass(*, output_dir):
        return provenance.recording_call(recognize_recording, media, output_dir=output_dir,
            resource=asr_resource, lifecycle=lifecycle, source_language=cfg.source_language,
            audio_stream_index=cfg.audio_stream_index, resume=cfg.resume,
            activity_resource=(lifecycle_resources or {}).get("speech_activity"))

    def run_clips(windows, *, first, output_dir, hotwords):
        return provenance.recording_clips_call(recognition_hints.recognize_clips, media, windows, source=first["source"], hotwords=hotwords,
            output_dir=output_dir, resource=asr_resource, lifecycle=lifecycle, language=cfg.source_language,
            audio_stream_index=cfg.audio_stream_index, resume=cfg.resume)

    hint_resource = (lifecycle_resources or {}).get("translation_review")
    hint_client = None
    if (lifecycle is not None and text_client is None and cfg.translation_review.profile != "off"
            and _review_binding_admitted(cfg, lifecycle_resources)):
        def hint_client():
            # Same owned reasoning resource and lifecycle as review; acquired
            # only when the source-track and series tiers yield nothing.
            return managed_text_client(lifecycle, hint_resource,
                timeout_s=cfg.translation_review.timeout_s,
                wire_protocol=cfg.translation_review.wire_protocol, uses=cfg.translation_review.reasoning)
    burned_provider = None
    if hint_client is not None and cfg.recognition_hints != "off":
        def burned_provider(first_pass):
            from nvidia_transcribe.burned_caption_reader import acquire_burned_captions
            dur = (first_pass.get("native_dialogue") or {}).get("decoded_duration_s")
            if not dur:
                dur = (first_pass.get("source") or {}).get("duration_s")
            if not dur:
                return None
            return acquire_burned_captions(
                media,
                output_dir=out_dir,
                language=normalize_language_code(cfg.source_language),
                duration_s=float(dur),
                text_client=hint_client,
                resume=cfg.resume,
                utterances=first_pass.get("utterances") or [],
            )
    contract, receipt, recording_dirs = recognition_hints.recognize(
        media, output_dir=out_dir, policy=cfg.recognition_hints,
        language=normalize_language_code(cfg.source_language), run_pass=run_pass, run_clips=run_clips,
        resume=cfg.resume,
        text_client=hint_client, first=first, first_dir=first_dir,
        burned_caption_provider=burned_provider)
    note = ""
    if receipt is not None and receipt["hotwords"]:
        note = f"{len(receipt['hotwords'])} recognition hotwords ({receipt['tier']}): {receipt['status']}"
        unresolved = (receipt.get("splice_counts") or {}).get("unresolved_clips")
        if unresolved:
            note += f"; {unresolved} of {receipt['splice_counts']['clips']} clips unresolved"
    refs = [provenance.input_reference(d / "recording.contract.json", "recording") for d in recording_dirs]
    if receipt is not None:
        refs.append(provenance.input_reference(out_dir / recognition_hints.PLAN_NAME, "recognition_hints"))
        if (receipt.get("source_track_alignment") or {}).get("status") == "recorded":
            refs.append(provenance.input_reference(out_dir / source_track.NAME, "source_track_alignment"))
        if (receipt.get("source_track_signs") or {}).get("status") == "recorded":
            refs.append(provenance.input_reference(out_dir / source_track.SIGNS_NAME, "source_track_signs"))
    return contract, receipt, refs, note


def _unresolved_track_literals(contract):
    """Track readings of nominated events that no admission rule settled, by event."""
    return source_track.review_advisories(contract)


def _track_record(receipt, out_dir, key, name):
    """A recognition-bound record of the admitted source track, when one was written."""
    summary = (receipt or {}).get(key) or {}
    if summary.get("status") != "recorded":
        return None
    record = json.loads((Path(out_dir) / name).read_text(encoding="utf-8"))
    if source_track.digest(record) != summary.get("sha256"):
        raise ValueError(f"{name} changed after recognition")
    return record


def _track_alignment(receipt, out_dir):
    return _track_record(receipt, out_dir, "source_track_alignment", source_track.NAME)


def _effective_track_alignment(contract, receipt, out_dir):
    track = (contract.get("source_quality") or {}).get("source_track") or {}
    ref = track.get("alignment_artifact")
    if ref is None:
        return _track_alignment(receipt, out_dir)
    root = Path(out_dir).resolve()
    path = (root / ref).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Source-quality alignment artifact is outside the job")
    alignment = json.loads(path.read_text(encoding="utf-8"))
    if source_track.digest(alignment) != track["alignment_sha256"]:
        raise ValueError("Source-quality alignment artifact digest mismatch")
    return alignment


def generate_subtitles(
    media_path: str | Path | None = None,
    *,
    recording_contract_path: str | Path | None = None,
    output_dir: str | Path,
    config: SubtitlePipelineConfig | None = None,
    glossary: GlossaryConfig | str | Path | None = None,
    text_client: Any = None,
    progress_callback: Callable[[str], None] | None = None,
    lifecycle: ModelLifecycle | None = None,
    lifecycle_resources: Mapping[str, ModelResource] | None = None,
) -> dict[str, Any]:
    """Run staged ASR -> primary translation -> optional English review -> subtitle rendering.

    Can start from raw ``media_path`` OR resume directly from ``recording_contract_path``
    without loading the recognition model model. Explicit CPU-only re-rendering requires
    an existing ``translated.contract.json``; missing input never starts inference.
    """
    t0 = time.perf_counter()
    cfg = config or SubtitlePipelineConfig()
    if cfg.translation.backend not in VALID_TRANSLATION_BACKENDS:
        raise ValueError("Unsupported translation backend")
    out_dir = Path(output_dir)
    translated_path = out_dir / "translated.contract.json"
    pending_path = out_dir / "translation.incomplete.json"
    if cfg.re_render_only and pending_path.exists():
        raise ValueError("Offline re-render blocked by incomplete current translation attempt")
    if cfg.re_render_only and not translated_path.is_file():
        raise FileNotFoundError(f"Offline re-render requires an existing translated contract: {translated_path}")
    if cfg.review_evidence not in ("auto", "off"):
        raise ValueError("Unsupported adaptive review evidence policy")
    if cfg.source_quality not in ("auto", "on", "off"):
        raise ValueError("Unsupported source quality mode")
    if cfg.translation_review.profile != "off" and cfg.translation.backend not in DEDICATED_TRANSLATION_BACKENDS:
        raise ValueError("Contextual English post-edit requires dedicated primary translation")
    if cfg.re_render_only and cfg.translation_review.semantic_processing.active:
        raise ValueError("Offline rerender uses retained effective semantic configuration")
    cfg.translation_review.semantic_processing.validate_route(
        translator=cfg.translation.backend, review_profile=cfg.translation_review.profile,
        context_mode=cfg.translation_review.context_mode)
    asr_resource = (lifecycle_resources or {}).get("asr")
    retained_contract = None
    if recording_contract_path is not None and not cfg.re_render_only:
        rc_input = Path(recording_contract_path)
        if not rc_input.is_file():
            raise FileNotFoundError(f"Recording contract not found: {rc_input}")
        retained_input_bytes = rc_input.read_bytes()
        retained_contract = json.loads(retained_input_bytes.decode("utf-8"))
        if not isinstance(retained_contract, dict) or not isinstance(retained_contract.get("utterances"), list):
            raise ValueError("Recording contract must contain utterances")
    native_source = not cfg.re_render_only and (
        retained_contract is None or is_moss_contract(retained_contract))
    retained_canonical = False
    from nvidia_transcribe.source_recovery_runtime import (configured, recover_source, validate_interpretation, withhold_unsupported,
                                                         build_interpretation)
    from nvidia_transcribe import source_recovery as source_recovery_policy
    source_recovery_enabled = (native_source and cfg.source_quality != "off"
                               and media_path is not None and configured(lifecycle_resources))
    if native_source:
        if retained_contract is not None:
            if retained_contract.get("source_interpretation") is not None:
                raise ValueError("Use the original native recording contract for source recovery; use offline rerender for selected translated output")
            validate_moss_contract(retained_contract, media_path=media_path, source_language=cfg.source_language)
        elif (asr_resource is None or getattr(asr_resource, "adapter", None) != "moss_events"
              or lifecycle is None):
            raise ValueError("Fresh recording requires a managed MOSS local worker resource")
        if cfg.source_quality == "on" and (media_path is None
                or not lifecycle_resources or "speech_activity" not in lifecycle_resources):
            raise ValueError("Explicit acoustic assessment requires original media and a configured speech_activity resource")
    elif not cfg.re_render_only:
        if cfg.source_quality == "on":
            raise ValueError("Acoustic assessment requires a native dialogue recording")
        # Imported contracts remain a downstream entry point, never a reason to
        # re-acquire old lexical observations or resurrect a retired backend.
        quality = retained_contract.get("source_quality") or {}
        if quality.get("schema") == "nemovox-current-source-quality/v1":
            if (quality.get("status") not in ("complete", "partial")
                    or not quality.get("media_fingerprint_sha256")
                    or quality["media_fingerprint_sha256"] != retained_contract["source"].get("fingerprint_sha256")
                    or quality.get("source_language") != retained_contract.get("source_language")):
                raise ValueError("Retained canonical source quality identity mismatch")
            retained_canonical = True
    if cfg.translation_review.semantic_processing.active:
        if not native_source and not retained_canonical:
            raise ValueError("Configured semantic mechanisms require native source ownership")
        if lifecycle is None or not lifecycle_resources or getattr(lifecycle_resources.get("translation_review"), "adapter", None) not in REASONING_ADAPTERS:
            raise ValueError("Configured semantic mechanisms require the owned reasoning binding")
    if (cfg.translation_review.profile != "off" and (native_source or retained_canonical or cfg.translation.backend=="specialist")
            and lifecycle is not None and lifecycle_resources and "translation_review" in lifecycle_resources):
        cfg = replace(cfg, translation_review=replace(cfg.translation_review,
            wire_protocol="ninfer_messages", thinking_budget=QUALITY_THINKING_TOKENS,
            reasoning_effort=QUALITY_EFFORT,
            max_tokens=max(cfg.translation_review.max_tokens,QUALITY_COMPLETION_TOKENS),
            timeout_s=max(cfg.translation_review.timeout_s,QUALITY_TIMEOUT_S)))
    out_dir.mkdir(parents=True, exist_ok=True)
    if not cfg.re_render_only and cfg.translation.backend=="specialist":
        (out_dir/"subtitles.metadata.json").unlink(missing_ok=True)
        _atomic_write(pending_path,json.dumps({"schema":"translation-incomplete/v1","backend":"specialist"}))
    gl = glossary if isinstance(glossary, GlossaryConfig) else load_glossary(glossary)
    series_identity = series_episode = series_snapshot = operator_glossary = None

    def _log(msg: str) -> None:
        if progress_callback is not None:
            progress_callback(msg)

    recognition_receipt = None
    translated_signs = None
    if not cfg.re_render_only:
        # A record of an earlier run never outlives the track that produced it.
        (out_dir / sign_translation.NAME).unlink(missing_ok=True)

    def _event(stage: str, status: str, detail: str = "") -> None:
        if progress_callback is not None:
            progress_callback("NEMOVOX_EVENT " + json.dumps({
                "schema": "nemovox-progress/v1", "stage": stage,
                "status": status, "detail": detail,
            }, ensure_ascii=False))

    def _review_stage():
        if cfg.translation_review.profile == "off":
            return nullcontext(None)
        if lifecycle is None or text_client is not None or not lifecycle_resources:
            return nullcontext(text_client)
        resource = lifecycle_resources.get("translation_review")
        if resource is None:
            raise ValueError("Review requires a configured reasoning resource")
        return managed_text_client(lifecycle, resource,
            timeout_s=cfg.translation_review.timeout_s,
            reasoning_effort=cfg.translation_review.reasoning_effort,
            wire_protocol=cfg.translation_review.wire_protocol, recover_verified_errors=True,
            uses=cfg.translation_review.reasoning)

    from nvidia_transcribe import presentation as presentation_mod
    from nvidia_transcribe.presentation import (
        admit_observations,
        observe_media,
        project_burned_caption_observations,
        verify_media_source,
    )
    from nvidia_transcribe.caption_context import merge_frame_observations, static_context
    observations_path = out_dir / "presentation.observations.json"
    inspect_for_ass = (cfg.subtitles.ass_layout == "auto"
                       and "ass" in {f.strip().lower() for f in cfg.formats})
    presentation_observations = None
    presentation_loaded = False

    def bind_presentation(operation, prior=()):
        scope = provenance.Scope(out_dir, "source", generate_subtitles, observe_media,
                                 merge_frame_observations,
                                 project_burned_caption_observations)
        scope.bind(observations_path, "presentation", operation, inputs=prior)

    layout_measurement = {}

    def occurrence_intervals(contract_doc):
        from nvidia_transcribe.subtitles import _resolve_utterance_timing
        return [t[:2] for t in map(_resolve_utterance_timing,contract_doc.get("utterances") or [])
                if t[0] is not None]

    @contextmanager
    def measuring_layout(contract_doc):
        """Measure the picture on the CPU while the translation model has the GPU."""
        source=contract_doc.get("source") or {}
        if (not inspect_for_ass or media_path is None or not source.get("fingerprint_sha256")
                or presentation_loaded or (cfg.resume and observations_path.is_file())):
            yield
            return
        from concurrent.futures import ThreadPoolExecutor
        stop=threading.Event()
        inputs=(source,occurrence_intervals(contract_doc))
        with ThreadPoolExecutor(1) as pool:
            layout_measurement.update(inputs=inputs,future=pool.submit(observe_media,media_path,source,
                intervals=inputs[1],cancelled=stop.is_set))
            try:
                yield
            except BaseException:
                stop.set()
                raise

    def load_presentation(contract_doc, *, acquire):
        nonlocal presentation_observations, presentation_loaded
        source = contract_doc.get("source") or {}
        if presentation_loaded:
            return presentation_observations
        presentation_loaded=True
        if observations_path.is_file() and (cfg.re_render_only or cfg.resume):
            retained=json.loads(observations_path.read_text(encoding="utf-8"))
            try:
                presentation_observations=admit_observations(retained,source)
            except ValueError:
                if cfg.re_render_only or media_path is None:
                    raise
                presentation_observations=None
            if media_path is not None and presentation_observations is not None:
                verify_media_source(media_path,source)
        if (acquire and presentation_observations is None and media_path is not None
                and source.get("fingerprint_sha256")):
            intervals=occurrence_intervals(contract_doc)
            measured=layout_measurement.pop("future",None)
            presentation_observations=(measured.result() if measured is not None
                and layout_measurement["inputs"]==(source,intervals)
                else observe_media(media_path,source,intervals=intervals))
            _atomic_write(observations_path,json.dumps(presentation_observations,ensure_ascii=False,indent=2))
            bind_presentation("generated")
        if not cfg.re_render_only and presentation_observations is not None:
            from nvidia_transcribe.burned_caption_reader import DETECTION_NAME, READER_NAME
            projected=project_burned_caption_observations(
                presentation_observations,
                detection_path=out_dir/DETECTION_NAME,
                reader_path=out_dir/READER_NAME,
                source=source,
            )
            if projected!=presentation_observations:
                prior_ref=([provenance.input_reference(observations_path,"presentation")]
                           if observations_path.is_file() else [])
                presentation_observations=projected
                _atomic_write(observations_path,json.dumps(presentation_observations,ensure_ascii=False,indent=2))
                bind_presentation("projection",prior_ref)
        return presentation_observations

    def review_presentation(contract_doc, *, acquire):
        # A finished review adds the captions it read to the shared document.
        # They are its output: a rerun must see the input the first run saw.
        return static_context(load_presentation(contract_doc, acquire=acquire))

    refined_path = out_dir / "refined.contract.json"
    quality_resume="not_requested"
    salvage_review_error = False

    if cfg.re_render_only:
        _log("Stage 1-3: Reusing existing translated.contract.json (--re-render)")
        for skipped in ("source_quality", "translation", "review"):
            _event(skipped, "skipped", "Offline re-render uses retained contract")
        retained_contract_bytes = translated_path.read_bytes()
        selected_ref = provenance.input_reference(translated_path, "selected",
            expected_sha=hashlib.sha256(retained_contract_bytes).hexdigest())
        translated_contract = json.loads(retained_contract_bytes)
        validate_interpretation(translated_contract)
        if cfg.signs != "off":
            translated_signs = sign_translation.retained(out_dir)
        from nvidia_transcribe.specialist_translation import validate_translated_rows
        validate_translated_rows(translated_contract['utterances'],translated_contract.get('translation') or {},
                                 allow_viewing_overlay=(translated_contract.get('validation_overlay') or {}).get('status')=='applied')
        ref_summary: dict[str, Any] = {"status": "reused_translated_contract"}
        trans_summary: dict[str, Any] = {"status": "reused_translated_contract"}
        review_summary: dict[str, Any] = {"status": "reused_translated_contract"}
        retained_review = translated_contract.get("translation_review") or {}
        validate_deferred_review(translated_contract["utterances"],retained_review,
            translated_contract.get("translation") or {},
            allow_viewing_overlay=(translated_contract.get("validation_overlay") or {}).get("status")=="applied")
        if retained_review.get("budget_limited_groups"):
            review_summary["budget_limited_groups"] = retained_review["budget_limited_groups"]
            review_summary["supplementary_evidence_unresolved_count"] = retained_review.get("supplementary_evidence_unresolved_count")
        if retained_review.get("status") in ("completed_with_deferred_comparisons","completed_with_deferred_evidence"):
            review_summary["retained_review_status"] = retained_review["status"]
            review_summary["deferred_comparison_ids"] = retained_review.get("deferred_comparison_ids",[])
            review_summary["supplementary_proposal_errors"] = retained_review.get("supplementary_proposal_errors",[])
        elif retained_review.get("status") == "completed_with_errors":
            salvage_review_error = True
            if cfg.validation_overlay_path is not None:
                raise ValueError("Failed-review salvage must preserve the translated contract; overlay not allowed")
            review_summary.update(
                retained_review_status="completed_with_errors",
                errors=retained_review.get("errors", []),
                resource_blocked_reason=retained_review.get("resource_blocked_reason"),
            )
            # A failed or interrupted new render must not inherit an earlier
            # successful salvage receipt. Existing subtitle files are retained.
            (out_dir / "subtitles.metadata.json").unlink(missing_ok=True)
            _log("Offline salvage: required English review remains failed; rendering retained translations")
            _event("review", "failed", "Retained required review failed; offline salvage only")
    else:
        # Stage 1: Load existing recording contract or run recording-level ASR.
        if recording_contract_path is not None:
            rc_path = Path(recording_contract_path)
            if not rc_path.is_file():
                raise FileNotFoundError(f"Recording contract not found: {rc_path}")
            _log(f"Stage 1/4: Loading existing recording contract {rc_path}")
            contract = retained_contract
            source_refs = provenance.recording_input_references(out_dir, rc_path,
                hashlib.sha256(retained_input_bytes).hexdigest())
            if (native_source and media_path is not None and cfg.recognition_hints != "off"
                    and recognition_hints.supported(normalize_language_code(cfg.source_language))):
                # Studio recognizes in its own step; the hint tiers and the hinted
                # pass are the same as for a media-only run.
                _event("asr", "running", "Recognition hints for the retained recording")
                contract, recognition_receipt, hint_refs, hint_note = _recognize_with_hints(
                    Path(media_path), out_dir=out_dir, cfg=cfg, asr_resource=asr_resource,
                    lifecycle=lifecycle, lifecycle_resources=lifecycle_resources, text_client=text_client,
                    first=retained_contract, first_dir=rc_path.parent)
                source_refs += hint_refs[1:]
                if hint_note:
                    _log(f"Recognition hints: {hint_note}")
                _event("asr", "complete", hint_note)
            # Retained recordings preserve their actual dialogue IDs.
            default_stem = Path(str((contract.get("source") or {}).get("path") or rc_path)).stem
        else:
            if media_path is None:
                raise ValueError("Must supply either media_path or --recording-contract.")
            m_path = Path(media_path)
            if not m_path.is_file():
                raise FileNotFoundError(f"Media file not found: {m_path}")
            _event("asr", "running", "Recognizing recording-level dialogue events")

            contract, recognition_receipt, source_refs, hint_note = _recognize_with_hints(
                m_path, out_dir=out_dir, cfg=cfg, asr_resource=asr_resource, lifecycle=lifecycle,
                lifecycle_resources=lifecycle_resources, text_client=text_client)
            if hint_note:
                _log(f"Recognition hints: {hint_note}")
            _event("asr", "complete", hint_note)
            default_stem = m_path.stem

        if native_source and cfg.source_quality != "off":
            source_scope = provenance.Scope(out_dir, "source", generate_subtitles, recover_source,
                assess_recording_activity, assess_native_dialogue,
                effective_config_sha256=provenance.effective_digest(cfg, lifecycle_resources))
            _event("source_quality", "running", "Assessing observed dialogue coverage")
            native_contract = contract
            activity_path = None
            # The recognition step already observed this recording's speech for its opening check.
            prior_activity = (rc_path.parent if recording_contract_path is not None
                              else out_dir / "asr") / OBSERVATION_NAME
            if source_recovery_enabled:
                # An interrupted recovery cannot leave a stale successful render receipt.
                (out_dir / "subtitles.metadata.json").unlink(missing_ok=True)
                contract, report, quality_resume = recover_source(contract, media_path=media_path,
                    resources=lifecycle_resources, lifecycle=lifecycle, output_dir=out_dir,
                    resume=cfg.resume, track_alignment=_track_alignment(recognition_receipt, out_dir),
                    prior_activity=prior_activity)
                activity_path = out_dir / "source-recovery" / "speech-activity.raw.json"
            elif cfg.source_quality == "on":
                report, quality_resume = assess_recording_activity(contract, media_path=media_path,
                    resource=lifecycle_resources["speech_activity"], output_dir=out_dir,
                    resume=cfg.resume, prior=prior_activity)
                activity_path = out_dir / "speech-activity.raw.json"
            else:
                report = assess_native_dialogue(contract)
                quality_resume = "computed_geometry"
            alignment = None if "source_track" in report else _track_alignment(recognition_receipt, out_dir)
            if alignment is not None:
                # Without acoustic acquisition only the same-reading rule can admit.
                activity = None
                if activity_path is not None and Path(activity_path).is_file():
                    activity = json.loads(Path(activity_path).read_text(encoding="utf-8"))["activity"]
                block = source_assessment.nominate_track_differences(
                    native_contract, alignment, language=alignment["language"], activity=activity)
                rows, decisions, dispositions = source_track.admit(
                    native_contract["utterances"], block, language=alignment["language"],
                    independent=None, lineage_policy=source_recovery_policy.POLICY)
                block = {**block, "admission_policy": source_track.ADMISSION_POLICY,
                         "dispositions": dispositions}
                report = {**report, "source_track": block}
                if decisions:
                    contract = build_interpretation(native_contract, rows, decisions,
                                                    acquisition={"status": "source_track_only"})
                    report = {**report, "applied_corrections": len(decisions),
                              "selected_source_sha256":
                                  contract["source_interpretation"]["selected_source_sha256"]}
            contract, report = withhold_unsupported(native_contract, contract, report)
            block = report.get("source_track") or {}
            if "dispositions" in block:
                report = {**report, "source_track": {**block, "unresolved_alternatives":
                    source_track.unresolved_alternatives(native_contract["utterances"], contract["utterances"],
                                                         block, native_contract["source_language"])}}
            contract = {**contract, "source_quality": report}
            alignment_ref = block.get("alignment_artifact")
            if alignment_ref is not None:
                source_refs = [*source_refs, provenance.input_reference(out_dir / alignment_ref,
                                                                         "source_track_alignment")]
            _atomic_write(out_dir / "source-quality.json", json.dumps(report, ensure_ascii=False, indent=2))
            _atomic_write(out_dir / "canonical-source.contract.json", json.dumps(contract, ensure_ascii=False, indent=2))
            source_scope.bind(out_dir / "source-quality.json", "source_quality", "projection", inputs=source_refs)
            source_scope.bind(out_dir / "canonical-source.contract.json", "canonical_source", "projection",
                inputs=source_refs + [source_scope.retain(out_dir / "source-quality.json", "source_quality")])
            source_refs = [source_scope.retain(out_dir / "canonical-source.contract.json", "canonical_source")]
            _event("source_quality", "complete", report["scope"] +
                   f"; {report.get('applied_corrections', 0)} admitted source decisions")
        else:
            _event("source_quality", "skipped", "Explicit skip or imported recording evidence")
        src_lang = contract.get("source_language") if native_source else cfg.source_language or contract.get("source_language")
        series_identity = series_glossary.identify(
            (contract.get("source") or {}).get("path") or media_path, src_lang)
        series_episode = series_glossary.episode_of(contract.get("source"))
        if glossary is None and cfg.series_glossary == "auto":
            selected_glossary = series_glossary.select_operator_glossary(series_identity)
            if selected_glossary is not None:
                gl = load_glossary(selected_glossary)
                operator_glossary = selected_glossary.name
        readings = [(r["source"], r["target"]) for r in (recognition_receipt or {}).get("name_readings") or []
                    if (recognition_receipt or {}).get("status") == "hinted_spliced"]
        if readings:
            gl = replace(gl, reading_examples=tuple(readings))
        if cfg.translation_review.profile != "off":
            series_snapshot = series_glossary.freeze(out_dir, series_identity, series_episode,
                                                     enabled=cfg.series_glossary == "auto")
        cfg.translation_review.semantic_processing.validate_route(
            translator=cfg.translation.backend, review_profile=cfg.translation_review.profile,
            context_mode=cfg.translation_review.context_mode,
            same_language=is_english_source_to_english(src_lang,cfg.target_language))
        if (cfg.translation.backend=="specialist" and cfg.translation_review.profile!="off"
                and not is_english_source_to_english(src_lang,cfg.target_language)):
            review_resource=(lifecycle_resources or {}).get("translation_review")
            visual_resource=(lifecycle_resources or {}).get("visual_inspection",review_resource)
            if review_resource is not None and not cfg.translation_review.resource_fingerprint:
                cfg = replace(cfg, translation_review=replace(cfg.translation_review,
                    resource_fingerprint=review_resource.fingerprint()))
            if (lifecycle is None or text_client is not None or review_resource is None
                    or review_resource.adapter not in REASONING_ADAPTERS or visual_resource is None
                    or visual_resource.fingerprint()!=review_resource.fingerprint()
                    or cfg.translation_review.resource_fingerprint!=review_resource.fingerprint()):
                raise ValueError("Selected specialist review requires the exact owned reasoning binding")
        raw_utterances = list(contract.get("utterances") or [])

        # Preserve the established source projection without a text model.
        _log("Stage 2/4: Preserving raw ASR transcript")
        refined_utts, ref_summary = preserve_source_utterances(raw_utterances)
        refined_contract = {
            **contract,
            "utterances": refined_utts,
            "refinement": ref_summary,
        }
        _atomic_write(refined_path, json.dumps(refined_contract, ensure_ascii=False, indent=2))
        source_scope = provenance.Scope(out_dir, "source", generate_subtitles, preserve_source_utterances)
        source_scope.bind(refined_path, "refined", "projection", inputs=source_refs)
        selection_refs = [source_scope.retain(refined_path, "refined")]

        # Stage 3: Dedicated machine translation of unchanged ASR by default
        _event("translation", "running")
        _log(f"Stage 3/4: Translation ({src_lang} -> {cfg.target_language}, backend={cfg.translation.backend}, style={cfg.translation.style})")
        # Nomination sees source-bound uncertainty before requesting any
        # alternative. No extra joint requests for review-off or English bypass.
        translation_input = refined_utts
        if native_source and cfg.translation.backend in DEDICATED_TRANSLATION_BACKENDS:
            from nvidia_transcribe.review_uncertainty import bind_review_uncertainty
            translation_input = bind_review_uncertainty(refined_utts, contract.get("source_quality"))
        primary_config = replace(cfg.translation, connected_hypotheses=(
            native_source and cfg.translation.backend in DEDICATED_TRANSLATION_BACKENDS
            and cfg.translation_review.profile != "off"
            and cfg.translation_review.wire_protocol == "ninfer_messages"))
        signs = None
        if (cfg.signs != "off" and primary_config.backend == "specialist"
                and not is_english_source_to_english(src_lang, cfg.target_language)):
            signs = _track_record(recognition_receipt, out_dir, "source_track_signs", source_track.SIGNS_NAME)
            if (signs is None and media_path is not None and lifecycle is not None
                    and lifecycle_resources and "translation_review" in lifecycle_resources
                    and text_client is None):
                from nvidia_transcribe import picture_cards
                if picture_cards._has_video_stream(Path(media_path)):
                    card_resource = lifecycle_resources.get("visual_inspection", lifecycle_resources["translation_review"])
                    with managed_text_client(
                        lifecycle, card_resource, timeout_s=cfg.translation_review.timeout_s,
                        wire_protocol=cfg.translation_review.wire_protocol, uses=cfg.translation_review.reasoning,
                    ) as card_client:
                        card_rec = picture_cards.scan_picture_cards(
                            media_path, client=card_client, output_dir=out_dir, resume=cfg.resume,
                        )
                    if card_rec.get("signs"):
                        signs = card_rec
                        _log(f"Picture story cards: {len(card_rec['signs'])} confirmed "
                             f"({len(card_rec.get('uncertain_cards') or [])} uncertain, "
                             f"{len(card_rec.get('filtered_cards') or [])} filtered)")
        card_text = {}
        if signs is not None and media_path is not None and "ass" in cfg.formats and signs["signs"]:
            card_text = presentation_mod.observe_card_text(media_path, contract.get("source") or {},
                [(s["cue_id"], s["start"], s["end"]) for s in signs["signs"]])
        from nvidia_transcribe.specialist_translation import translate_specialist
        mt_observer = (provenance.observe_checkpoint(out_dir / "translation.checkpoint.json",
            "translation", "mt_checkpoint", translate_utterances, translate_specialist,
            resume=cfg.resume_translation, config_sha=provenance.effective_digest(primary_config, lifecycle_resources))
            if primary_config.backend == "specialist" and not is_english_source_to_english(src_lang, cfg.target_language)
            else nullcontext())
        with measuring_layout(contract), mt_observer:
            translated_utts, trans_summary = translate_utterances(
                translation_input,
                source_language=src_lang,
                config=primary_config,
                glossary=gl,
                lifecycle=lifecycle,
                **({"specialist_resources":lifecycle_resources} if cfg.translation.backend=="specialist" else {}),
                checkpoint_path=out_dir / "translation.checkpoint.json",
                resume=cfg.resume_translation,
                **({"signs": sign_translation.mt_rows(signs)} if signs is not None else {}),
            )
        sign_drafts = trans_summary.pop("sign_translations", {})
        # Report the actual specialist or source-preserving result.
        translation_errors = trans_summary.get("errors") or []
        translation_skipped = (
            cfg.translation.backend == "none" or
            (cfg.translation.backend in DEDICATED_TRANSLATION_BACKENDS and
             is_english_source_to_english(src_lang, cfg.target_language))
        )
        if not translation_skipped:
            selection_refs.append(provenance.input_reference(out_dir / "translation.checkpoint.json", "mt_checkpoint"))
        _event("translation",
               "skipped" if translation_skipped else
               "failed" if translation_errors else "complete",
               (f"completed_with_errors: {len(translation_errors)} translation error(s); "
                "fallback source text retained") if translation_errors else
               str(trans_summary.get("status", "")))
        # Retain the first-stage MT independently of all text-model edits.
        if (cfg.translation.backend in DEDICATED_TRANSLATION_BACKENDS
                and is_english_source_to_english(src_lang, cfg.target_language)):
            # Already-English speech must not enter a text-based source correction.
            for u in translated_utts:
                u["translation_review_status"] = "skipped_same_language"
            review_summary = {
                "status": "skipped_same_language", "profile": cfg.translation_review.profile,
                "reviewed": 0, "changed": 0,
            }
            _event("review", "skipped", "Same-language translation bypass")
        elif cfg.translation.backend in DEDICATED_TRANSLATION_BACKENDS:
            if cfg.translation_review.profile != "off":
                _event("review", "running")
            _log(f"Stage 3b/4: Contextual English post-edit (profile={cfg.translation_review.profile})")
            from nvidia_transcribe.review_uncertainty import bind_review_uncertainty
            translated_utts=bind_review_uncertainty(translated_utts,contract.get("source_quality"))
            use_review_evidence = (
                native_source and cfg.review_evidence == "auto" and cfg.translation_review.profile != "off"
                and cfg.translation_review.max_evidence_requests_per_batch > 0
                and cfg.translation_review.wire_protocol == "ninfer_messages" and lifecycle is not None
                and lifecycle_resources and "translation_review" in lifecycle_resources and text_client is None)
            auto_semantics = (cfg.adaptive_semantics == "auto"
                and (native_source or retained_canonical)
                and adaptive.ordinary(cfg.translation_review,translated_utts))
            pressure_budgets=None
            physical_context=None
            if cfg.translation_review.semantic_processing.primary_pressure_conditioning:
                from nvidia_transcribe.pressure_conditioning import preview
                # The preview must not latch an empty presentation document
                # ahead of a consumer that would ordinarily acquire it.
                pressure_budgets=preview(refined_contract,translated_utts,cfg.subtitles,
                    review_presentation(contract,
                        acquire=cfg.subtitles.ass_layout=="auto" or use_review_evidence))
            elif auto_semantics and adaptive.pressure_allowed(
                    cfg.translation_review,cfg.subtitles,cfg.formats):
                loaded_presentation=review_presentation(contract,
                        acquire=cfg.subtitles.ass_layout=="auto" or use_review_evidence)
                pressure_budgets=adaptive.pressure_budgets(refined_contract,translated_utts,cfg.subtitles,
                    loaded_presentation) or None
                if cfg.validation_overlay_path is None:
                    from nvidia_transcribe.allocation_physics import physical_context_for
                    physical_context=physical_context_for(
                        {**refined_contract,"target_language":cfg.target_language,"translation":trans_summary},
                        translated_utts,cfg.subtitles,loaded_presentation)
            selected_stage_offset=len(getattr(lifecycle,"selected_stages",[]))
            track_literals=_unresolved_track_literals(contract)
            with _review_stage() as stage_client:
                evidence_provider = None
                if use_review_evidence:
                    from nvidia_transcribe.review_evidence import ReviewEvidenceProvider
                    review_resource = lifecycle_resources["translation_review"]
                    evidence_provider = ReviewEvidenceProvider(media_path=media_path, contract=contract,
                        lifecycle=lifecycle, review_resource=review_resource,
                        visual_resource=lifecycle_resources.get("visual_inspection", review_resource),
                        acoustic_resource=asr_resource, review_client=stage_client,
                        max_frames=cfg.visual_max_frames,
                        presentation_observations=review_presentation(contract,acquire=True),
                        source_track=_effective_track_alignment(contract, recognition_receipt, out_dir))
                from nvidia_transcribe.review_execution import ReviewProgress
                review_observer = (provenance.observe_checkpoint(out_dir / "translation-review.checkpoint.json",
                    "review", "review_checkpoint", review_translated_utterances, ReviewProgress.save,
                    resume=cfg.resume_translation_review,
                    config_sha=provenance.effective_digest(cfg.translation_review, lifecycle_resources))
                    if cfg.translation_review.profile != "off" else nullcontext())
                with review_observer:
                    translated_utts, review_summary = review_translated_utterances(
                        translated_utts, source_language=src_lang, config=cfg.translation_review,
                        glossary=gl, text_client=stage_client,
                        checkpoint_path=out_dir / "translation-review.checkpoint.json",
                        resume=cfg.resume_translation_review,
                        **({"adaptive_semantics":True} if auto_semantics else {}),
                        **({"physical_display_budgets":pressure_budgets} if pressure_budgets is not None else {}),
                        **({"physical_context":physical_context} if physical_context is not None else {}),
                        **({"recording_media_sha256": contract["source"]["content_sha256"]}
                           if cfg.translation_review.semantic_processing.narrative_context != "off" else {}),
                        **({"evidence_provider": evidence_provider} if evidence_provider is not None else {}),
                        **({"series_terms": series_snapshot["terms"]}
                           if series_snapshot is not None and series_snapshot["terms"] else {}),
                        **({"source_track_literals": track_literals} if track_literals else {}),
                        **({"visual_addressee_media_path": media_path}
                           if media_path and cfg.review_evidence != "off" else {}),
                    )
                if signs is not None:
                    # Same session, after every dialogue decision; reads the selected dialogue only.
                    reviewable = review_summary.get("status") not in ("disabled", "completed_with_errors")
                    translated_signs = sign_translation.finish(signs, sign_drafts,
                        contract={"utterances": translated_utts, "translation_review": review_summary},
                        glossary=gl, client=stage_client if reviewable else None,
                        checkpoint=out_dir / sign_translation.CHECKPOINT_NAME,
                        resume=cfg.resume_translation_review,
                        series_terms=series_snapshot["terms"] if series_snapshot is not None else ())
                    for entry in translated_signs["signs"]:
                        if entry["cue_id"] in card_text:
                            entry["picture_text"] = card_text[entry["cue_id"]]
                    _atomic_write(out_dir / sign_translation.NAME,
                                  json.dumps(translated_signs, ensure_ascii=False, indent=2))
                    _log(f"On-screen signs: {translated_signs['counts']}")
            if cfg.translation_review.profile != "off":
                selection_refs.append(provenance.input_reference(
                    out_dir / "translation-review.checkpoint.json", "review_checkpoint"))
            if not auto_semantics:
                review_summary["adaptive_semantics"] = {"policy":adaptive.POLICY,
                    "mode":"off" if cfg.adaptive_semantics=="off" else "inapplicable_or_advanced_override",
                    "batches":{}}
            if presentation_observations is not None and cfg.translation_review.profile != "off":
                # Also without evidence: drop what an earlier review read, so the
                # renderer gets the document this review was measured against.
                merged=merge_frame_observations(static_context(presentation_observations),
                    review_summary.get("supplementary_evidence",[]),contract.get("source") or {})
                admit_observations(merged,contract.get("source") or {})
                if merged!=presentation_observations:
                    presentation_prior = provenance.input_reference(observations_path, "presentation")
                    presentation_observations=merged
                    _atomic_write(observations_path,json.dumps(merged,ensure_ascii=False,indent=2))
                    bind_presentation("projection", [presentation_prior] + selection_refs[-1:])
            if cfg.translation.backend=="specialist":
                review_summary["owned_selected_stages"]=getattr(lifecycle,"selected_stages",[])[selected_stage_offset:]
            validate_deferred_review(translated_utts,review_summary,trans_summary)
            _event("review",
                   "skipped" if review_summary.get("status") == "disabled" else
                   "failed" if review_summary.get("status") == "completed_with_errors" else "complete",
                   str(review_summary.get("status", "")))
        else:
            review_summary = {"status": "not_applicable_legacy_translation"}
            _event("review", "skipped", "Not a dedicated translation review path")
        translated_contract = {
            **refined_contract,
            "target_language": cfg.target_language,
            "utterances": translated_utts,
            "translation": trans_summary,
            "translation_review": review_summary,
        }
        if cfg.translation.backend=="specialist":
            from nvidia_transcribe.specialist_translation import validate_translated_rows
            validate_translated_rows(translated_utts,trans_summary)
        review_failed = (cfg.translation_review.profile != "off"
                         and review_summary.get("status") == "completed_with_errors")
        if review_failed:
            # Invalidate an older successful render receipt before publishing
            # the failed contract, even if the new failure repeats its bytes.
            (out_dir / "subtitles.metadata.json").unlink(missing_ok=True)
        selection_scope = provenance.Scope(out_dir, "selection", generate_subtitles, translate_utterances,
            review_translated_utterances, effective_config_sha256=provenance.effective_digest(cfg, lifecycle_resources))
        _atomic_write(translated_path, json.dumps(translated_contract, ensure_ascii=False, indent=2))
        selection_scope.bind(translated_path, "selected", "projection", inputs=selection_refs)
        selected_ref = selection_scope.retain(translated_path, "selected")
        pending_path.unlink(missing_ok=True)
        if review_failed:
            if review_summary.get("resource_blocked_reason"):
                raise ResourceLifecycleError(
                    review_summary["resource_blocked_reason"],
                    "Required English review model unavailable; "
                    "machine translations preserved in translated.contract.json",
                )
            raise RuntimeError("Required contextual English review did not complete; "
                               "machine translations were preserved in translated.contract.json")
        native_rows = (contract.get("source_interpretation") or {}).get("native_utterances", translated_utts)
        _atomic_write(out_dir / "raw_source_transcript.txt", _format_utterance_transcript_lines(native_rows, "raw_source_text", "source_text"))
        _atomic_write(out_dir / "refined_source_transcript.txt", _format_canonical_transcript(translated_utts, contract.get("source_quality")))
        _atomic_write(out_dir / "final_english_subtitles.txt", _format_utterance_transcript_lines(translated_utts, "translated_text"))
        for name, kind in (("raw_source_transcript.txt", "raw_source"),
                           ("refined_source_transcript.txt", "refined_source"),
                           ("final_english_subtitles.txt", "final_english")):
            selection_scope.bind(out_dir / name, kind, "projection", inputs=[selected_ref])

    # Determine episode stem cleanly
    src_path_meta = (translated_contract.get("source") or {}).get("path")
    ep_stem = cfg.episode_stem or (Path(media_path).stem if media_path else (Path(str(src_path_meta)).stem if src_path_meta else "subtitles"))

    overlay_summary: dict[str, Any] = {"status": "none"}
    if cfg.validation_overlay_path is not None:
        if translated_contract.get("source_interpretation") is not None:
            raise ValueError("Viewing overlays cannot override an evidence-bound source interpretation")
        from nvidia_transcribe import connected_units
        connected_units.validate_selected_units(translated_contract.get("utterances") or [],
            require_complete=(translated_contract.get("translation_review") or {}).get("translation_unit_schema") == connected_units.SCHEMA)
        from nvidia_transcribe.physical_authority import validate_contract_reconciliation
        validate_contract_reconciliation(translated_contract)
        overlay_doc = json.loads(Path(cfg.validation_overlay_path).read_text(encoding="utf-8"))
        translated_contract, overlay_summary = apply_validation_overlay(translated_contract, overlay_doc)
        overlaid_utts = translated_contract.get("utterances") or []
        connected_units.validate_selected_units(overlaid_utts,
            require_complete=(translated_contract.get("translation_review") or {}).get("translation_unit_schema") == connected_units.SCHEMA)
        from nvidia_transcribe.specialist_translation import validate_translated_rows
        validate_translated_rows(overlaid_utts,translated_contract.get("translation") or {},allow_viewing_overlay=True)
        validate_deferred_review(overlaid_utts,translated_contract.get("translation_review") or {},
            translated_contract.get("translation") or {},
            allow_viewing_overlay=(translated_contract.get("validation_overlay") or {}).get("status")=="applied")
        validate_contract_reconciliation(translated_contract)
        overlay_scope = provenance.Scope(out_dir, "selection", generate_subtitles, apply_validation_overlay)
        _atomic_write(translated_path, json.dumps(translated_contract, ensure_ascii=False, indent=2))
        overlay_scope.bind(translated_path, "selected", "projection", inputs=[selected_ref])
        selected_ref = overlay_scope.retain(translated_path, "selected")
        _atomic_write(out_dir / "raw_source_transcript.txt", _format_utterance_transcript_lines(overlaid_utts, "raw_source_text", "source_text"))
        _atomic_write(out_dir / "refined_source_transcript.txt", _format_canonical_transcript(overlaid_utts, translated_contract.get("source_quality")))
        _atomic_write(out_dir / "final_english_subtitles.txt", _format_utterance_transcript_lines(overlaid_utts, "translated_text"))
        for name, kind in (("raw_source_transcript.txt", "raw_source"),
                           ("refined_source_transcript.txt", "refined_source"),
                           ("final_english_subtitles.txt", "final_english")):
            overlay_scope.bind(out_dir / name, kind, "projection", inputs=[selected_ref])

    # Media observations are a separate recording-bound artifact: offline
    # rendering (including salvage) must not rewrite selected English.
    # Review and renderer share the same admitted document, sampled at most
    # once. Offline rendering without media remains inference/acquisition-free.
    load_presentation(translated_contract,acquire=inspect_for_ass)

    validate_interpretation(translated_contract)
    # Stage 4: Render English SRT & ASS subtitles
    _event("render", "running")
    _log(f"Stage 4/4: Rendering subtitles ({','.join(cfg.formats)}) -> {ep_stem}.{cfg.target_language}.*")
    render_scope = provenance.Scope(out_dir, "render", generate_subtitles, render_subtitles,
        effective_config_sha256=provenance.effective_digest(cfg.subtitles))
    render_refs = [selected_ref]
    if presentation_observations is not None:
        render_refs.append(provenance.input_reference(observations_path, "presentation"))
    if translated_signs is not None:
        render_refs.append(provenance.input_reference(out_dir / sign_translation.NAME, "translated_signs"))
    render_operation = "offline_render" if cfg.re_render_only else "generated"
    render_res = render_subtitles(
        translated_contract,
        output_dir=out_dir,
        episode_stem=ep_stem,
        target_language=cfg.target_language,
        formats=cfg.formats,
        config=cfg.subtitles,
        sidecar_dir=Path(cfg.sidecar_dir) if cfg.sidecar_dir else None,
        overwrite_sidecar=cfg.overwrite_sidecar,
        presentation_observations=presentation_observations,
        require_reconciled_delivery=not cfg.re_render_only and cfg.validation_overlay_path is None,
        signs=translated_signs,
        sign_formats=("ass",) if cfg.signs == "ass" else ("srt", "ass"),
    )

    elapsed_s = round(time.perf_counter() - t0, 3)
    metadata = {
        "episode_stem": ep_stem,
        "render_config": asdict(cfg.subtitles),
        "adaptive_admission": render_res["adaptive_admission"],
        **({"physical_reconciliation_check":render_res["physical_reconciliation_check"]}
           if "physical_reconciliation_check" in render_res else {}),
        "source_language": cfg.source_language or translated_contract.get("source_language"),
        "target_language": cfg.target_language,
        "files": {
            "raw_source_transcript": str(out_dir / "raw_source_transcript.txt"),
            "refined_source_transcript": str(out_dir / "refined_source_transcript.txt"),
            "final_english_subtitles": str(out_dir / "final_english_subtitles.txt"),
            "refined_contract": str(refined_path),
            "translated_contract": str(translated_path),
            **({"presentation_observations": str(observations_path)} if presentation_observations is not None else {}),
            **render_res["outputs"],
        },
        "sidecars": render_res["sidecars"],
        "source_quality": translated_contract.get("source_quality", {"status": "not_run"}),
        "source_quality_resume":quality_resume,
        "refinement": ref_summary,
        "translation": trans_summary,
        "translation_review": review_summary,
        "validation_overlay": overlay_summary,
        "subtitles": render_res["stats"],
        **({"schedule_aware_dwell": render_res["schedule_aware_dwell"]}
           if "schedule_aware_dwell" in render_res else {}),
        "presentation": {**render_res["presentation"],
                         **({"observations_sha256": hashlib.sha256(observations_path.read_bytes()).hexdigest()}
                            if presentation_observations is not None else {})},
        "subtitle_conflicts": render_res["conflicts"][:200],
        "cue_lineage": render_res.get("cue_lineage", []),
        "srt_cue_lineage": render_res.get("srt_cue_lineage", []),
        **({"sign_cues": render_res["sign_cues"]} if "sign_cues" in render_res else {}),
        "total_wall_time_s": elapsed_s,
    }
    if render_res.get("no_renderable_dialogue"):
        # Retain the local diagnostic files and the actual conflict report,
        # but never publish a successful job or export empty sidecars.
        metadata["render_status"]="failed_no_renderable_dialogue"
        _atomic_write(out_dir / "subtitles.metadata.json",json.dumps(metadata,ensure_ascii=False,indent=2))
        render_scope.bind(out_dir / "subtitles.metadata.json", "render_metadata", render_operation,
                          inputs=render_refs)
        _event("render","failed","Recognized dialogue has no usable subtitle timing")
        raise RuntimeError("Recognized dialogue has no usable subtitle timing; diagnostic artifacts preserved")
    if salvage_review_error:
        # Successful rendering is not successful required review. Bind this
        # receipt to actual retained contract bytes and local subtitle outputs.
        # Basenames make the receipt verifiable after moving a whole job.
        if translated_path.read_bytes() != retained_contract_bytes:
            raise RuntimeError("Retained translated contract changed during offline salvage")
        outputs = {}
        for fmt, filename in render_res["outputs"].items():
            path = Path(filename)
            if path.resolve().parent != out_dir.resolve():
                raise ValueError("Salvage render output must be inside the job directory")
            outputs[fmt] = {"name": path.name,
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        if not outputs:
            raise ValueError("Salvage render requires at least one subtitle output")
        metadata["render_status"] = "rendered_with_review_errors"
        metadata["salvage_render_receipt"] = {
            "schema": "nemovox-failed-review-render/v1",
            "translated_contract_sha256": hashlib.sha256(retained_contract_bytes).hexdigest(),
            "outputs": outputs,
        }
    if not cfg.re_render_only and (series_identity is not None or operator_glossary is not None):
        harvest = None
        if (cfg.series_glossary == "auto" and not salvage_review_error and series_identity is not None
                and series_episode is not None and cfg.translation_review.profile != "off"):
            try:
                harvest = series_glossary.harvest(series_identity, series_episode, translated_contract)
            except (OSError, ValueError) as exc:
                # Accumulation is post-delivery bookkeeping; the delivered job stands.
                harvest = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                _log(f"Series glossary not updated: {exc}")
        metadata["series_glossary"] = {
            "policy": cfg.series_glossary, "identity": series_identity,
            "operator_glossary": operator_glossary,
            **({"snapshot_sha256": series_snapshot["sha256"], "advisory_terms": len(series_snapshot["terms"])}
               if series_snapshot is not None else {}),
            "harvest": harvest,
        }
    if recognition_receipt is not None:
        metadata["recognition_hints"] = {
            "policy": cfg.recognition_hints, "status": recognition_receipt.get("status"),
            "tier": recognition_receipt.get("tier"),
            "hotwords": [h["text"] for h in recognition_receipt["hotwords"]],
            "receipt": str(out_dir / recognition_hints.PLAN_NAME),
            "name_readings": recognition_receipt.get("name_readings") or [],
            **{k: recognition_receipt[k] for k in ("source_track_alignment", "source_track_signs")
               if k in recognition_receipt},
        }
    if translated_signs is not None:
        metadata["signs"] = sign_translation.summary(translated_signs)
    if cfg.re_render_only:
        metadata["offline_render_receipt"] = {
            "schema": "nemovox-offline-render/v1",
            "input_contract_sha256": hashlib.sha256(retained_contract_bytes).hexdigest(),
            "output_contract_sha256": hashlib.sha256(translated_path.read_bytes()).hexdigest(),
            "observations_sha256": hashlib.sha256(observations_path.read_bytes()).hexdigest()
                if presentation_observations is not None else None,
            **({"signs_sha256": hashlib.sha256((out_dir / sign_translation.NAME).read_bytes()).hexdigest()}
               if translated_signs is not None else {}),
            "outputs": {fmt: {"name": Path(filename).name,
                              "sha256": hashlib.sha256(Path(filename).read_bytes()).hexdigest()}
                        for fmt, filename in render_res["outputs"].items()},
        }
    _atomic_write(out_dir / "subtitles.metadata.json", json.dumps(metadata, ensure_ascii=False, indent=2))
    for fmt, filename in render_res["outputs"].items():
        render_scope.bind(Path(filename), fmt, render_operation, inputs=render_refs)
    render_scope.bind(out_dir / "subtitles.metadata.json", "render_metadata", render_operation,
                      inputs=render_refs + [render_scope.retain(Path(filename), fmt)
                                           for fmt, filename in render_res["outputs"].items()])
    _event("render", "complete", "Offline salvage; review remains failed" if salvage_review_error else "")
    return metadata

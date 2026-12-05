#!/usr/bin/env python3
"""Replay only contextual review on an already exposed, retained #60 case.

Development regression, not fresh semantic acceptance. No primary translation,
source recovery, source rewrite, new reference text or production output.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path

from nvidia_transcribe import connected_units
from nvidia_transcribe._specialist_mt_worker import write_private
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.refinement import load_glossary
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.review_evidence import ReviewEvidenceProvider
from nvidia_transcribe.selected_models import file_sha, require
from nvidia_transcribe.specialist_translation import source_binding, validate_translated_rows
from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "media", "presentation", "resources", "lifecycle", "output-dir"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--baseline-sha256", required=True)
    p.add_argument("--glossary")
    p.add_argument("--context-max-bytes", type=int, required=True)
    p.add_argument("--evidence-budget", type=int, required=True)
    p.add_argument("--visual-max-frames", type=int, required=True)
    p.add_argument("--visual-thinking-budget", type=int, required=True)
    args = p.parse_args()
    os.umask(0o077)
    require(file_sha(args.baseline) == args.baseline_sha256, "original_first_delivery_digest")
    baseline = json.loads(args.baseline.read_text())
    rows = baseline["utterances"]
    require(baseline["translation"]["backend"] == "specialist"
            and baseline["translation_review"]["status"] == "completed",
            "original_completed_specialist_contract")
    validate_translated_rows(rows, baseline["translation"])
    connected_units.validate_selected_units(rows, require_complete=True)
    original = baseline["translation_review"]
    policy = original["review_policy"]
    require(policy["wire_protocol"] == "ninfer_messages", "original_native_review")
    gl = load_glossary(args.glossary)
    require(gl.digest() == original["glossary_digest"], "original_glossary_digest")
    require(file_sha(args.media) == baseline["source"]["content_sha256"], "original_media_digest")
    registry = load_model_resources(args.resources)
    review = registry.resolve("specialist_review", require_local_paths=True)
    acoustic = registry.resolve("asr", require_local_paths=True)
    cfg = TranslationReviewConfig(
        profile=original["profile"], style=original["style"],
        target_language=policy["target_language"],
        context_utterances_before=policy["context_before"],
        context_utterances_after=policy["context_after"], batch_size=original["batch_size"],
        base_url=review.endpoint, model=review.model,
        resource_fingerprint=review.fingerprint(),
        timeout_s=600., max_tokens=policy["max_tokens"], use_json_schema=True,
        temperature=policy["temperature"], reasoning_effort=policy["reasoning_effort"],
        wire_protocol=policy["wire_protocol"], thinking_budget=policy["thinking_budget"],
        context_mode=original["recording_context_receipts"][0]["representation"],
        context_max_bytes=args.context_max_bytes,
        max_evidence_requests_per_batch=args.evidence_budget)
    out = args.output_dir.absolute()
    out.mkdir(mode=0o700, parents=False, exist_ok=False)
    require(out.resolve() == out, "private_replay_output")
    write_private(out/"attempt.json", {
        "purpose":"exposed_development_regression",
        "baseline_sha256":args.baseline_sha256,
        "context_max_bytes":args.context_max_bytes,
        "evidence_budget":args.evidence_budget,
        "visual_max_frames":args.visual_max_frames,
        "visual_thinking_budget":args.visual_thinking_budget})
    lifecycle = ModelLifecycle(config_path=args.lifecycle)
    with managed_text_client(lifecycle, review, timeout_s=cfg.timeout_s,
                             reasoning_effort=cfg.reasoning_effort,
                             wire_protocol=cfg.wire_protocol) as client:
        provider = ReviewEvidenceProvider(
            media_path=args.media, contract=baseline, lifecycle=lifecycle,
            review_resource=review, visual_resource=review, acoustic_resource=acoustic,
            review_client=client, max_frames=args.visual_max_frames,
            visual_thinking_budget=args.visual_thinking_budget,
            presentation_observations=json.loads(args.presentation.read_text()))
        reviewed, summary = review_translated_utterances(
            deepcopy(rows), source_language=baseline["source_language"],
            config=cfg, glossary=gl, text_client=client,
            checkpoint_path=out/"translation-review.checkpoint.json", resume=False,
            evidence_provider=provider)
    require(len(reviewed) == len(rows), "review_occurrence_count")
    for before, after in zip(rows, reviewed, strict=True):
        require(source_binding(before) == source_binding(after)
                and before["mt_receipt"] == after["mt_receipt"]
                and before["machine_translated_text"] == after["machine_translated_text"]
                and before.get("speaker_id") == after.get("speaker_id")
                and before.get("source_start") == after.get("source_start")
                and before.get("source_end") == after.get("source_end"),
                "review_source_and_primary_authority")
    validate_translated_rows(reviewed, baseline["translation"])
    connected_units.validate_selected_units(reviewed, require_complete=True)
    summary["owned_selected_stages"] = lifecycle.selected_stages
    write_private(out/"reviewed-private.json", {"utterances":reviewed,"translation_review":summary})
    write_private(out/"paired-private.json", {
        "purpose":"exposed_development_regression",
        "rows":[{"id":old["id"],"source":old["source_text"],
                 "primary":old["machine_translated_text"],
                 "old_final":old["translated_text"],"new_final":new["translated_text"],
                 "old_status":old.get("translation_review_status"),
                 "new_status":new.get("translation_review_status"),
                 "old_reason":old.get("translation_review_reason"),
                 "new_reason":new.get("translation_review_reason"),
                 "old_comparison":old.get("translation_comparative_review"),
                 "new_comparison":new.get("translation_comparative_review")}
                for old,new in zip(rows,reviewed,strict=True)]})
    print(json.dumps({"purpose":"exposed_development_regression",
                      "status":summary["status"],"occurrences":len(rows),
                      "reviewed":summary["reviewed"],"changed":summary["changed"],
                      "api_calls":summary["api_calls"]}))
    return 0 if summary["status"] == "completed" and summary["reviewed"] == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())

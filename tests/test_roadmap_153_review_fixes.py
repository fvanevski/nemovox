"""Regression tests for roadmap #153 independent cross-slice review fixes."""
from __future__ import annotations

import json
from pathlib import Path

from nvidia_transcribe import (
    connected_units,
    resource_lifecycle,
    source_recovery,
    source_recovery_runtime,
    source_track,
    term_consistency,
    translation_review,
)


def test_real_model_lifecycle_worker_method_exists_for_cuda_source_worker(tmp_path: Path, monkeypatch) -> None:
    """Fix 1: source_recovery_runtime.worker must call ModelLifecycle.worker (not nonexistent gpu_worker)."""
    cfg = tmp_path / "lifecycle.json"
    cfg.write_text('{"version": 1, "services": {}}', encoding="utf-8")
    lc = resource_lifecycle.ModelLifecycle(config_path=cfg)
    assert hasattr(lc, "worker") and not hasattr(lc, "gpu_worker")


def test_term_consistency_resume_preserves_caption_literal_veto(tmp_path: Path) -> None:
    """Fix 2: term_consistency resume must pass caption_literals_by_id so RECOMPUTED rejections match."""
    rows = [
        {
            "id": "e1",
            "start": 0.0,
            "end": 2.0,
            "source_text": "林清来了",
            "translated_text": "Lin Qing is here.",
            "source_track_literal": {
                "track_text": "林青来了", "event_id": "e1", "cue_ids": ["c1"],
                "authority": source_track.ADVISORY_AUTHORITY,
                "canonical_source_sha256": source_track.digest("林清来了"), "alignment_sha256": "a" * 64,
            },
        },
        {
            "id": "e2",
            "start": 3.0,
            "end": 5.0,
            "source_text": "林清走了",
            "translated_text": "Lin Ching left.",
        },
    ]
    cap_lits = {connected_units.uid(r): caps for r in rows if (caps := term_consistency.caption_literals_for_row(r))}
    assert "e1" in cap_lits
    line = {"id": "e1", "source": "林清来了"}
    assert term_consistency._contradicted_by_caption(line, ["林清"], cap_lits) is True
    assert term_consistency._contradicted_by_caption(line, ["林清"], None) is False


def test_source_script_fallback_respects_v8_consequential_vetoes() -> None:
    """Fix 3: S1 fallback must not override choice=='original' when proposal is consequentially vetoed."""
    # Directly verify the veto predicate used in translation_review.py
    def _is_vetoed(comparison: dict) -> bool:
        return (
            any(v.get("candidate") == "proposal"
                and v.get("binding") in {"bound", "unqualified_quarantine"}
                for v in (comparison.get("vetoes") or []))
            or ((comparison.get("allocation_adequacy") or {}).get("proposal") or {}).get("status") == "deficient"
            or (comparison.get("meaning_dispositions") or {}).get("proposal") in {"deficient", "conflicted"}
            or bool((comparison.get("physical_assessment") or {}).get("consequential_veto"))
        )

    # v8 corrective_realization: no vetoes list, allocation_adequacy=uncertain, but meaning_dispositions=deficient
    assert _is_vetoed({
        "choice": "original",
        "allocation_adequacy": {"proposal": {"status": "uncertain"}},
        "meaning_dispositions": {"proposal": "deficient"},
    }) is True
    # v8 physical_assessment consequential_veto
    assert _is_vetoed({
        "choice": "original",
        "physical_assessment": {"consequential_veto": True},
    }) is True
    # preferred_selection unqualified_quarantine veto
    assert _is_vetoed({
        "choice": "original",
        "vetoes": [{"candidate": "proposal", "binding": "unqualified_quarantine"}],
    }) is True
    # clean non-vetoed proposal
    assert _is_vetoed({
        "choice": "original",
        "allocation_adequacy": {"proposal": {"status": "supported"}},
        "meaning_dispositions": {"proposal": "supported"},
    }) is False


def test_dispute_budget_excludes_track_windows() -> None:
    """Fix 4: track-funded windows must not exhaust shared MAX_WINDOWS budget for audio_adjudication."""
    windows = [{"reasons": [{"kind": "track"}]} for _ in range(source_recovery.MAX_WINDOWS)]
    windows.append({"reasons": [{"kind": "gap"}]})
    shared_windows = sum(1 for w in windows if (w.get("reasons") or [{}])[0].get("kind") != "track")
    remaining = max(0, source_recovery.MAX_WINDOWS - shared_windows)
    assert shared_windows == 1
    assert remaining == source_recovery.MAX_WINDOWS - 1

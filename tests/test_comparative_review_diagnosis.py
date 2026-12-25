"""Sanitized U1 tests for #168: reconstructing incomplete comparative review decisions."""
from __future__ import annotations

import json
import pytest

from nvidia_transcribe import corrective_realization, review_execution as rx


def _make_comparison_request(owner_ids, *, candidate_admission=True):
    """Build a valid strengthened comparison request using sanitized synthetic dialogue."""
    rows = []
    comparisons = []
    passage_checks = []
    idx = 1
    for owner in owner_ids:
        if owner.startswith("passage:"):
            u1, u2 = f"u-{idx:03d}", f"u-{idx + 1:03d}"
            idx += 2
            rows.append({"utterance_id": u1, "source_text": "第一句原文", "machine_translation": "First draft.", "proposed_translation": "First revised."})
            rows.append({"utterance_id": u2, "source_text": "第二句原文", "machine_translation": "Second draft.", "proposed_translation": "Second revised."})
            actual_owner = "passage:" + rx.text_digest(json.dumps([u1, u2]))
            passage_checks.append({"utterance_id": actual_owner, "target_ids": [u1, u2]})
        else:
            u1 = owner
            rows.append({"utterance_id": u1, "source_text": "单句原文", "machine_translation": "Draft line.", "proposed_translation": "Revised line."})
            comparisons.append({"utterance_id": u1})
    verdict_ids = [c["utterance_id"] for c in comparisons] + [p["utterance_id"] for p in passage_checks]
    base_payload = {
        "comparisons": comparisons,
        "passage_checks": passage_checks,
        "complete_target_passage": rows,
        "caption_interpretations": [],
        "supplementary_observations": [],
    }
    messages = [
        {"role": "system", "content": "Review system."},
        {"role": "user", "content": json.dumps(base_payload, ensure_ascii=False)},
    ]
    alternate, aliases, schema = rx.comparison_messages(
        messages, verdict_ids, accessibility=True, candidate_admission=candidate_admission,
    )
    return alternate, aliases, schema


def _valid_candidate_decision(*, findings):
    return {
        "owned_meaning": {
            "original": {"status": "deficient", "basis": "Draft misses a key phrase."},
            "proposal": {"status": "supported", "basis": "Proposal renders both clauses accurately."},
        },
        "findings": findings,
        "reason": "Proposal fixes the lexical defect without introducing new issues.",
    }


def test_wire_schema_never_leaks_canonical_passage_hashes():
    _, aliases, schema = _make_comparison_request(["passage:placeholder", "u-solo"])
    req_keys = schema["properties"]["decisions"]["required"]
    assert req_keys == ["d01", "d02"]
    assert any(v.startswith("passage:") for v in aliases.values())
    assert all(not k.startswith("passage:") for k in req_keys)


def test_u2_admits_distinct_basis_and_deduplicates_identical_while_rejecting_contradiction():
    """U2 admits shared generic labels across distinct source_basis spans and deduplicates exact copies,
    while still rejecting contradictory judgments on the same (dimension, criterion, source_basis)."""
    alternate, aliases, schema = _make_comparison_request(["passage:placeholder", "u-solo"])
    payload = json.loads(alternate[-1]["content"])

    distinct_basis_decision = _valid_candidate_decision(findings=[
        {
            "dimension": "meaning",
            "materiality": "consequential",
            "criterion": "lexical_specificity",
            "source_basis": "first clause source phrase",
            "original": "deficient",
            "proposal": "supported",
        },
        {
            "dimension": "meaning",
            "materiality": "consequential",
            "criterion": "lexical_specificity",
            "source_basis": "second clause source phrase",
            "original": "deficient",
            "proposal": "supported",
        },
    ])
    exact_dup_decision = _valid_candidate_decision(findings=[
        {
            "dimension": "meaning",
            "materiality": "consequential",
            "criterion": "lexical_accuracy",
            "source_basis": "single clause source phrase",
            "original": "deficient",
            "proposal": "supported",
        },
        {
            "dimension": "meaning",
            "materiality": "consequential",
            "criterion": "lexical_accuracy",
            "source_basis": "single clause source phrase",
            "original": "deficient",
            "proposal": "supported",
        },
    ])
    reply = {
        "choices": [{
            "finish_reason": "stop",
            "message": {"content": json.dumps({"decisions": {"d01": distinct_basis_decision, "d02": exact_dup_decision}})},
        }]
    }
    rejected: dict[str, str] = {}
    admitted = rx.keyed_decisions(reply, aliases, schema=schema, payload=payload, rejected_errors=rejected)
    assert rejected == {}
    assert set(admitted) == set(aliases.values())
    assert len(admitted[aliases["d01"]]["findings"]) == 2
    assert len(admitted[aliases["d02"]]["findings"]) == 1  # exact duplicate deduplicated

    # Contradictory findings on the exact same (dimension, criterion, source_basis) MUST remain rejected!
    contradictory_decision = _valid_candidate_decision(findings=[
        {
            "dimension": "readability",
            "materiality": "minor",
            "criterion": "grammatical coherence",
            "source_basis": "same clause source phrase",
            "original": "deficient",
            "proposal": "supported",
        },
        {
            "dimension": "readability",
            "materiality": "minor",
            "criterion": "grammatical coherence",
            "source_basis": "same clause source phrase",
            "original": "supported",
            "proposal": "deficient",
        },
    ])
    reply_bad = {
        "choices": [{
            "finish_reason": "stop",
            "message": {"content": json.dumps({"decisions": {"d01": contradictory_decision, "d02": exact_dup_decision}})},
        }]
    }
    rejected_bad: dict[str, str] = {}
    admitted_bad = rx.keyed_decisions(reply_bad, aliases, schema=schema, payload=payload, rejected_errors=rejected_bad)
    assert aliases["d02"] in admitted_bad
    assert aliases["d01"] not in admitted_bad
    assert rejected_bad == {aliases["d01"]: "duplicate_keyed_comparison_criterion"}

    # U1 diagnostic reconstructs the rejected contradictory decision and explicit unavailable fields.
    ckpt = {
        "schema": rx.SCHEMA,
        "records": {
            "batch-1": {
                "record": {
                    "entries": {
                        "u-001": {"deferred_comparison": {
                            "request_sha256": "req-dup",
                            "outcome": "deferred_preserved_primary",
                            "missing_verdict_ids": [aliases["d01"]],
                        }},
                    },
                    "requests": {
                        "req-dup": {
                            "stage": "comparison",
                            "messages": alternate,
                            "schema": schema,
                            "response": reply_bad["choices"],
                            "diagnostics": {"completion_attempts": [{
                                "stop_reason": "end_turn",
                                "native_finish_reason": "stop_token",
                                "output_tokens": 900,
                                "max_tokens": 8192,
                                "constraint_complete": True,
                            }]},
                            "transport_error": None,
                        }
                    },
                }
            }
        },
    }
    diag = rx.reconstruct_comparative_outcomes(ckpt)
    assert diag["request_counts"]["partial"] == 1
    assert diag["request_counts"]["canonical_id_leaks"] == 0
    assert diag["decision_counts"] == {
        "total": 2,
        "admitted": 1,
        "missing": 0,
        "invalid": 1,
        "limit_reached": 0,
        "transport_or_unknown": 0,
    }
    assert diag["invalid_reasons"] == {"duplicate_keyed_comparison_criterion": 1}
    assert diag["duplicate_criterion_basis"] == {"distinct_source_basis": 0, "same_source_basis": 1}
    assert diag["deferred_utterances"][0]["failure_chain"][0]["error"] == "duplicate_keyed_comparison_criterion"
    assert "prompt_tokens" in diag["requests"][0]["unavailable_fields"]
    assert diag["requests"][0]["usage_stop"]["prompt_tokens"] is None


def test_u1_independently_counts_missing_limit_reached_transport_and_canonical_leaks():
    alt1, aliases1, schema1 = _make_comparison_request(["u-a", "u-b"])
    good = _valid_candidate_decision(findings=[{
        "dimension": "meaning", "materiality": "consequential", "criterion": "accuracy",
        "source_basis": "source", "original": "deficient", "proposal": "supported",
    }])
    leaked_schema = json.loads(json.dumps(schema1))
    leaked_schema["properties"]["decisions"]["required"] = ["passage:deadbeef", "d02"]

    ckpt = {
        "schema": rx.SCHEMA,
        "records": {
            "batch-mix": {
                "record": {
                    "entries": {},
                    "requests": {
                        # 1. Missing wire key (d02 omitted)
                        "req-missing": {
                            "stage": "comparison",
                            "messages": alt1,
                            "schema": schema1,
                            "response": [{"finish_reason": "stop", "message": {"content": json.dumps({"decisions": {"d01": good}})}}],
                            "diagnostics": {"completion_attempts": [{"stop_reason": "end_turn"}]},
                            "transport_error": None,
                        },
                        # 2. Limit reached (finish_reason == "length")
                        "req-limit": {
                            "stage": "comparison_recovery",
                            "messages": alt1,
                            "schema": schema1,
                            "response": [{"finish_reason": "length", "message": {"content": "{\"decisions\":"}}],
                            "diagnostics": {"completion_attempts": [{"stop_reason": "max_tokens", "output_tokens": 8192, "max_tokens": 8192}]},
                            "transport_error": None,
                        },
                        # 3. Transport / unknown error + leaked canonical key in schema
                        "req-transport": {
                            "stage": "comparison_recovery",
                            "messages": alt1,
                            "schema": leaked_schema,
                            "response": None,
                            "diagnostics": {},
                            "transport_error": {"type": "ReadTimeout", "reason": "timed out"},
                        },
                    },
                }
            }
        },
    }
    diag = rx.reconstruct_comparative_outcomes(ckpt)
    assert diag["request_counts"]["total"] == 3
    assert diag["request_counts"]["initial"] == 1
    assert diag["request_counts"]["recovery"] == 2
    assert diag["request_counts"]["partial"] == 1
    assert diag["request_counts"]["limit_reached"] == 1
    assert diag["request_counts"]["transport_or_unknown"] == 1
    assert diag["request_counts"]["canonical_id_leaks"] == 1
    assert diag["decision_counts"] == {
        "total": 6,
        "admitted": 1,
        "missing": 1,
        "invalid": 0,
        "limit_reached": 2,
        "transport_or_unknown": 2,
    }

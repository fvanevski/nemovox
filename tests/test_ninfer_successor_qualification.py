"""Deterministic regressions for qualification predicates, never live inference."""
from copy import deepcopy

import pytest

from scripts.qualify_ninfer_successor import lineage_matches, no_review_recovery_or_retry


def test_empty_recovery_receipts_are_not_integer_counters():
    report = {"completion_retries": 0, "comparison_recoveries": [],
              "proposal_recoveries": [], "review_execution": {
                  "recovery_comparison_requests": 0,
                  "evidence_proposal_recovery_requests": 0}}
    assert no_review_recovery_or_retry(report)
    for key, bad in (("completion_retries", 1), ("comparison_recoveries", [{}]),
                     ("proposal_recoveries", [{}]), ("comparison_recoveries", 0)):
        changed = deepcopy(report)
        changed[key] = bad
        assert not no_review_recovery_or_retry(changed)
    for key in report["review_execution"]:
        changed = deepcopy(report)
        changed["review_execution"][key] = 1
        assert not no_review_recovery_or_retry(changed)


def grouped_fixture():
    unit = {"unit_id": "joint", "selection": "jointly_adjudicated",
            "constituents": [{"id": "a"}, {"id": "b"}]}
    independent = {"unit_id": "singleton", "selection": "independent",
                   "constituents": [{"id": "c"}]}
    rows = [
        {"id": "a", "translated_text": "The doctor called", "source_start": 1.,
         "source_end": 2., "translation_unit": unit},
        {"id": "b", "translated_text": "the pharmacist.", "source_start": 2.1,
         "source_end": 3., "translation_unit": unit},
        {"id": "c", "translated_text": "The key is under the mat.", "source_start": 5.,
         "source_end": 6., "translation_unit": independent},
    ]
    lineage = []
    for row in rows:
        grouped = row["id"] in ("a", "b")
        ids = ["a", "b"] if grouped else ["c"]
        interval = [row["source_start"], row["source_end"]]
        lineage.append({
            "occurrence_id": row["id"], "display_occurrence_ids": ids,
            "display_event_id": 0 if grouped else 1,
            "translation_unit_id": row["translation_unit"]["unit_id"],
            "unit_occurrence_ids": ids,
            "actual_event_interval": interval, "effective_event_interval": interval,
            "display_allocation_interval": [1., 3.] if grouped else [5., 6.],
            "display_interval": [1., 3.] if grouped else [5., 6.39],
            "disposition": "displayed",
            "text": "The doctor called the pharmacist." if grouped else row["translated_text"],
            "conflicts": ["display_grouped_continuation"] if grouped else [],
        })
    return rows, lineage


def test_grouped_display_preserves_exact_selected_allocation():
    rows, lineage = grouped_fixture()
    assert lineage_matches(rows, lineage)


@pytest.mark.parametrize("defect", [
    "duplicate", "missing", "reverse_members", "wrong_text", "wrong_unit",
    "wrong_interval", "wrong_display_event", "missing_grouping_marker",
    "cross_unit", "redistributed",
])
def test_grouped_lineage_rejects_invalid_authority(defect):
    rows, lineage = grouped_fixture()
    if defect == "duplicate":
        lineage[1] = deepcopy(lineage[0])
    elif defect == "missing":
        lineage.pop()
    elif defect == "reverse_members":
        for r in lineage[:2]:
            r["display_occurrence_ids"] = ["b", "a"]
    elif defect == "wrong_text":
        lineage[0]["text"] = "The pharmacist called the doctor."
    elif defect == "wrong_unit":
        lineage[0]["translation_unit_id"] = "unrelated"
    elif defect == "wrong_interval":
        lineage[0]["actual_event_interval"] = [1., 3.]
    elif defect == "wrong_display_event":
        lineage[1]["display_event_id"] = 1
    elif defect == "missing_grouping_marker":
        lineage[0]["conflicts"] = []
    elif defect == "cross_unit":
        rows[1]["translation_unit"] = rows[2]["translation_unit"]
    elif defect == "redistributed":
        lineage[0]["display_text_segments"] = [{"occurrence_id": "a"}]
    assert not lineage_matches(rows, lineage)

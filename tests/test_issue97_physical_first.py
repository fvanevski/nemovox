"""Prospective issue #97 physical-first regression suite (no GPU)."""
from pathlib import Path
from copy import deepcopy
import json
import pytest

from scripts.issue97_preflight import (synthetic_scene, complete_groups, fixed_trial,
    physical_trials, capture_pairs, validate_preflight_binding)
from scripts.reference_qc import read
from scripts.qualify_issue97 import safe_root
from nvidia_transcribe import connected_units


def suite():
    return read(Path(__file__).resolve().parents[1]/".handoff/issue-97/slice-3-synthetic.json")


def test_multilingual_matched_contrasts_preserve_exact_wire():
    for spec in suite()["packs"]:
        cohort,alternatives=synthetic_scene(spec)
        pair=capture_pairs(cohort,alternatives)
        a,b=pair["control"],pair["candidate"]
        assert a["messages"][1:]==b["messages"][1:]
        assert a["messages"][0]["content"]!=b["messages"][0]["content"]
        assert {k:v for k,v in a.items() if k!="messages"}=={k:v for k,v in b.items() if k!="messages"}


def test_offline_fixed_allocation_preserves_other_rows():
    spec=next(s for s in suite()["physical"] if s["id"]=="connected-boundary")
    cohort,alternatives=synthetic_scene(spec)
    groups=complete_groups(cohort)
    assert groups==[["C1","C2"]]
    rows,report,admitted,_=fixed_trial(cohort,alternatives,groups[0])
    assert report["status"]=="completed"
    assert admitted
    assert rows[0]==cohort["rows"][0]
    connected_units.validate_selected_units(rows,require_complete=True)


def test_actual_physical_preflight_has_real_severe_and_protected_gain(tmp_path):
    # Test real emitted bytes, not a nominal interval/character calculation.
    # No candidate inference or tuning on native results.
    all_results=[]
    for spec in suite()["physical"]:
        cohort,alternatives=synthetic_scene(spec)
        d=safe_root(tmp_path/spec["id"])
        all_results.extend(physical_trials(d,cohort,alternatives))
    good=[r for r in all_results if r["status"]=="physical_gain"]
    assert good, all_results
    assert all(r["baseline_severe"] and r["gain"]["physical_gain"] for r in good)
    assert any(r["topology"]["split"] or r["topology"]["connected"] or r["topology"]["merged"]
               for r in good), all_results


def test_partial_connected_allocation_rejected():
    spec=next(s for s in suite()["physical"] if s["id"]=="connected-boundary")
    cohort,_=synthetic_scene(spec)
    cohort["targets"]=["C1"]
    with pytest.raises(ValueError,match="Partial owned allocation"):
        complete_groups(cohort)

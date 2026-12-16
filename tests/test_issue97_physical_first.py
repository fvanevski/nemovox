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


def test_protected_controls_and_manifest_binding(tmp_path):
    from scripts.issue97_preflight import artifact_inventory, verify_artifacts
    from scripts.reference_qc import write_new, sha_file
    from scripts.qualify_issue97 import render_snapshot
    root=safe_root(tmp_path/"controls")
    for spec in suite()["controls"]:
        cohort,alternatives=synthetic_scene(spec)
        dest=root/spec["id"]
        dest.mkdir(mode=0o700)
        records=physical_trials(dest,cohort,alternatives)
        if spec["id"]=="no-op-control":
            assert records[0]["status"]=="not_severe"
            second=render_snapshot(dest/"identical",cohort,cohort["rows"],{"status":"disabled"})
            first=read(dest/"baseline-physical.json")
            assert all(first[f]["sha256"]==second[f]["sha256"] for f in ("ass","srt"))
        else:
            assert len(complete_groups(cohort))==1
            assert all("Oguard" not in x["members"] for x in records)
    write_new(root/"preflight-manifest.json",{"items":artifact_inventory(root)})
    document={"artifact_manifest_sha256":sha_file(root/"preflight-manifest.json")}
    verify_artifacts(root/"preflight.json",document)
    (root/"tampered").write_text("extra")
    with pytest.raises(ValueError,match="artifact drift"):
        verify_artifacts(root/"preflight.json",document)


def test_false_physical_gate_blocks_native(tmp_path):
    from types import SimpleNamespace
    from scripts.reference_qc import write_new, sha_file
    from scripts.issue97_preflight import SCHEMA
    path=tmp_path/"preflight.json"
    tmp_path.chmod(0o700)
    write_new(path,{"schema":SCHEMA,"source_commit":"a"*40,"physical_gate":False})
    args=SimpleNamespace(preflight=str(path),preflight_sha256=sha_file(path),commit="a"*40)
    with pytest.raises(ValueError,match="Physical-first"):
        validate_preflight_binding(args,{})



def test_preflight_source_reuse_only_for_accepted_runtime_delta(monkeypatch):
    from types import SimpleNamespace
    from scripts import issue97_preflight as p
    root=Path(p.__file__).resolve().parents[1]
    candidate="d"*40
    doc={"source_commit":p.ACCEPTED_PREFLIGHT_COMMIT,
         "source":{"commit":p.ACCEPTED_PREFLIGHT_COMMIT}}
    args=SimpleNamespace(root=str(root),commit=candidate,preflight_sha256=p.ACCEPTED_PREFLIGHT_SHA)
    seen=[]
    def run(argv,check):
        assert check
        assert argv[-2:]==[p.RUNTIME_REFINEMENT_COMMIT,candidate]
        seen.append("ancestry")
    def diff(argv):
        assert argv[-3:]==[p.RUNTIME_REFINEMENT_COMMIT,candidate,"--"]
        seen.append("diff")
        return b"scripts/issue97_preflight.py\0.handoff/issue-97/slice-3-runtime.md\0"
    monkeypatch.setattr(p.subprocess,"run",run)
    monkeypatch.setattr(p.subprocess,"check_output",diff)
    binding=p.preflight_source_binding(args,doc)
    assert binding=={"producer_commit":p.ACCEPTED_PREFLIGHT_COMMIT,
                    "execution_commit":candidate,"mode":"accepted_runtime_only_reuse",
                    "reviewed_runtime_commit":p.RUNTIME_REFINEMENT_COMMIT}
    assert seen==["ancestry","diff"]
    args.preflight_sha256="e"*64
    with pytest.raises(ValueError,match="Unadmitted"):
        p.preflight_source_binding(args,doc)
    args.preflight_sha256=p.ACCEPTED_PREFLIGHT_SHA
    monkeypatch.setattr(p.subprocess,"check_output",lambda *a:b"src/nvidia_transcribe/subtitles.py\0")
    with pytest.raises(ValueError,match="Physical producer changed"):
        p.preflight_source_binding(args,doc)
    args.commit=p.ACCEPTED_PREFLIGHT_COMMIT
    assert p.preflight_source_binding(args,doc)["mode"]=="exact"

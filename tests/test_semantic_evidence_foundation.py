"""Foundation diagnostics: real canonical validators, no model calls."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from scripts.semantic_evidence import (assess, choice_screen, make_cases, mt_inventory,
                                       private_bundle, render_inventory)
from scripts.evaluate_semantic_review import replay_comparisons
from test_semantic_evaluation import comparison_fixture
from test_specialist_translation import fake_worker, row, translate
from nvidia_transcribe import subtitles


def test_policy_screen_does_not_promote_readability_repair():
    findings = [
        {"dimension": "meaning", "criterion": "polarity", "source_basis": "negation",
         "original": "deficient", "proposal": "supported"},
        {"dimension": "readability", "criterion": "fluency", "source_basis": "English",
         "original": "supported", "proposal": "deficient"},
    ]
    decision = {"findings": findings, "reason": "Synthetic contrast.", "replayed_choice": "original"}
    result = choice_screen(decision)
    assert result["meaning_priority_screen"] == "repair_candidate"
    assert not result["production_admission"]
    findings.append({"dimension": "meaning", "criterion": "agency", "source_basis": "agent",
                     "original": "supported", "proposal": "uncertain"})
    assert choice_screen(decision)["meaning_priority_screen"] == "original"


def test_frozen_assessment_mapping_and_missing_labels():
    contract, checkpoint = comparison_fixture(True)
    contract["source_language"] = "ja"
    cases, mapping = make_cases(contract, replay_comparisons(contract, checkpoint))
    case, = cases["cases"]
    assert "findings" not in case and "selected" not in case and len(case["A"]) == 2
    cid = case["case_id"]
    labels = {"schema": "nemovox-private-assessment-labels/v1", "cases_sha256": "frozen",
              "labels": [{"case_id": cid, "A": "adequate", "B": "material_defect",
                          "source_assessment": "supported", "first_demonstrated_boundary": "primary_mt",
                          "exposure": "development", "rationale": "Synthetic assessor label.",
                          "competing_explanations": ["uncertain context"]}]}
    result = assess(cases, mapping, labels, "frozen")
    assert result["labeled"] == 1
    assert result["results"][0]["grades"][mapping[cid]["A"]] == "adequate"
    assert {x["policy"] for x in result["policy_effect_counts"]} == {"actual_selection", "strict_dominance", "meaning_priority_screen"}
    assert assess(cases, mapping, {**labels, "labels": []}, "frozen")["unlabeled_case_ids"] == [cid]
    with pytest.raises(ValueError, match="binding"):
        assess(cases, mapping, labels, "different")
    with pytest.raises(ValueError, match="duplicate"):
        assess(cases, mapping, {**labels, "labels": labels["labels"] * 2}, "frozen")


def test_failed_optional_connected_receipts_not_lost(tmp_path, monkeypatch):
    from nvidia_transcribe.connected_units import request_record
    a, b = row(1, "Je veux"), row(2, "partir.")
    b["source_start"], b["source_end"] = 3.1, 4.0
    cid = request_record([a, b], [])["candidate_id"]
    fake_worker(monkeypatch, {cid})
    path = tmp_path / "mt.json"
    out, summary = translate([a, b], path, connected=True)
    contract = {"utterances": out, "translation": summary}
    checkpoint = json.loads(path.read_text())
    report = mt_inventory(contract, checkpoint)
    assert report["unavailable_connected_receipts_observed"]
    failed, = [x for x in report["owners"] if x["kind"] == "connected"]
    assert failed["id"] == cid and failed["terminal_state"] == "length"
    assert not mt_inventory(contract, None)["unavailable_connected_receipts_observed"]
    missing = deepcopy(checkpoint)
    key = next(k for k, e in missing["items"].items() if e["request"]["owners"][0]["id"] == cid)
    del missing["items"][key]
    with pytest.raises(ValueError, match="failure accounting"):
        mt_inventory(contract, missing)


def test_physical_render_lineage_and_tampered_text(tmp_path):
    contract = {"source": {"duration_s": 10}, "utterances": [
        {"id": "a", "source_text": "Bonjour.", "translated_text": "Hello.",
         "source_start": 1.0, "source_end": 3.0, "speaker_id": "S01"},
    ]}
    rendered = subtitles.render_subtitles(contract, output_dir=tmp_path, episode_stem="fixture",
                                          config=subtitles.SubtitleConfig(ass_layout="standard"))
    metadata = {"files": rendered["outputs"], "subtitles": rendered["stats"],
                "cue_lineage": rendered["cue_lineage"], "srt_cue_lineage": rendered["srt_cue_lineage"]}
    files = {k: Path(v).read_bytes() for k, v in rendered["outputs"].items()}
    result = render_inventory(contract, metadata, files)
    assert result["formats"]["srt"]["state"] == "physical_events_reconciled"
    assert result["formats"]["ass"]["event_count"] == 1
    forged = deepcopy(metadata)
    forged["srt_cue_lineage"][0]["text"] = "Bye."
    with pytest.raises(ValueError, match="selected-text conservation"):
        render_inventory(contract, forged, {**files, "srt": files["srt"].replace(b"Hello.", b"Bye.")})
    with pytest.raises(ValueError, match="Physical subtitle"):
        render_inventory(contract, metadata, {**files, "srt": files["srt"].replace(b"Hello.", b"Bye.")})


def test_private_manifest_and_exclusive_output(tmp_path):
    output = tmp_path / "private"
    manifest = private_bundle(output, {"projection.json": {"synthetic": True}}, {"original.srt": b"fixture"})
    assert output.stat().st_mode & 0o777 == 0o700
    for record in manifest["files"]:
        path = output / record["path"]
        assert path.stat().st_mode & 0o777 == 0o600
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
    with pytest.raises(FileExistsError):
        private_bundle(output, {}, {})
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    with pytest.raises(ValueError, match="outside a Git"):
        private_bundle(repo / "private", {}, {})

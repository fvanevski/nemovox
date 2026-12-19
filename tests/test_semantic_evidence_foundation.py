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


def test_foundation_export_from_real_native_contract_and_fake_transports(tmp_path, monkeypatch):
    # Exercise the same source, MT, review, progress, selected-unit and render
    # producers as ordinary use; only actual external inference is faked.
    from nvidia_transcribe.moss_recording import build_native_recording
    from nvidia_transcribe.translation_review import review_translated_utterances
    from test_recording_review import Model, config
    from scripts import semantic_evidence
    from scripts.evaluate_semantic_review import main

    source = build_native_recording(
        {"path": "synthetic.wav", "content_sha256": "1"*64, "fingerprint_sha256": "3"*64,
         "selected_audio_stream": 0, "duration_s": 10.0},
        "fr", {"model": "fixture"},
        {"text": "[2][S0]Bonjour.[5]", "generated_tokens": 100,
         "max_new_tokens": 4096, "prompt_len": 200, "max_input_tokens": 131072},
        10.0, "2"*64)
    fake_worker(monkeypatch)
    mt_path = tmp_path / "mt.json"
    rows, translation = translate(source["utterances"], mt_path)
    progress = tmp_path / "review.json"
    client = Model(lambda target, payload: {"corrected_text": "Hello."})
    reviewed, review = review_translated_utterances(rows, source_language="fr",
        config=config(), text_client=client, checkpoint_path=progress)
    assert review["status"] == "completed"
    assert reviewed[0]["translated_text"] == "Hello."
    contract = {**source, "utterances": reviewed, "translation": translation,
                "translation_review": review, "target_language": "en"}
    contract_path = tmp_path / "translated.json"
    contract_path.write_text(json.dumps(contract), encoding="utf-8")
    rendered = subtitles.render_subtitles(contract, output_dir=tmp_path, episode_stem="native",
                                          config=subtitles.SubtitleConfig(ass_layout="standard"))
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps({"files": rendered["outputs"], "subtitles": rendered["stats"],
                "cue_lineage": rendered["cue_lineage"], "srt_cue_lineage": rendered["srt_cue_lineage"]}),
                encoding="utf-8")
    # Execution identity has a separate admission test; this synthetic case
    # deliberately does not manufacture a Git repository/commit.
    monkeypatch.setattr(semantic_evidence, "admit_source", lambda root, sha: {"scope": "synthetic_fixture"})
    output = tmp_path / "bundle"
    argv = ["export-foundation", "--source-root", str(tmp_path), "--expected-commit", "1"*40,
            "--output", str(output)]
    for name, path in (("contract", contract_path), ("checkpoint", progress), ("mt-checkpoint", mt_path),
                       ("metadata", metadata_path), ("srt", Path(rendered["outputs"]["srt"])),
                       ("ass", Path(rendered["outputs"]["ass"]))):
        argv += ["--"+name, str(path), "--"+name+"-sha256", hashlib.sha256(path.read_bytes()).hexdigest()]
    calls = len(client.calls)
    assert main(argv) == 0
    assert len(client.calls) == calls
    report = json.loads((output / "decision-evidence.json").read_text())
    assert report["comparison"]["decision_count"] == 1
    from nvidia_transcribe.studio_review import review_page
    page = review_page(contract, json.loads(progress.read_text()), offset=0, limit=1)
    assert page["state"] == "validated" and page["decision_count"] == 1
    projected, = page["items"]
    original, = report["comparison"]["decisions"]
    assert projected["allocation"] == original["allocation"]
    assert projected["findings"] == original["findings"]
    assert "native_diagnostics" not in projected and "messages" not in projected
    assert page["next_offset"] is None
    assert report["occurrences"][0]["observed"]["machine_translated_text"] == rows[0]["machine_translated_text"]
    assert report["render"]["formats"]["srt"]["state"] == "physical_events_reconciled"
    assert report["mt"]["state"] == "validated_with_checkpoint"
    ledger = report["source_evidence_opportunities"]
    entry, = ledger["occurrences"]
    assert entry["id"] == reviewed[0]["id"]
    assert entry["native"]["source_text"] == source["utterances"][0]["source_text"]
    assert entry["effective"]["source_text"] == reviewed[0]["source_text"]
    assert entry["nomination"]["kind"] == "none"
    assert entry["acquisition_status"] == "not_nominated"
    assert entry["batch_key"] in json.loads(progress.read_text())["records"]
    assert entry["delivery"]["ass"][0]["disposition"] == "displayed"
    assert entry["delivery"]["srt"][0]["disposition"] == "displayed"
    assert ledger["presentation_status"] == "unavailable"
    assert ledger["semantic_truth_assessed"] is False
    assert semantic_evidence.verify_bundle(output)["verified_members"] == 8
    from nvidia_transcribe.presentation import SCHEMA as PRESENTATION_SCHEMA
    presentation_path = tmp_path / "presentation.json"
    region = [0.2, 0.9, 0.8, 0.96]
    presentation_path.write_text(json.dumps({
        "schema": PRESENTATION_SCHEMA, "media_fingerprint_sha256": "3"*64,
        "media_content_sha256": "1"*64, "duration_s": 10.0, "frame_size": [1920, 800],
        "active_picture": [0, 0, 1, 1], "samples": [
            {"time_s": 3, "caption_candidates": [region]},
            {"time_s": 9, "caption_candidates": [region]}],
        "status": "sampled"}))
    with_presentation = argv + ["--presentation", str(presentation_path),
        "--presentation-sha256", hashlib.sha256(presentation_path.read_bytes()).hexdigest()]
    with_presentation[with_presentation.index("--output")+1] = str(tmp_path / "bound")
    with pytest.raises(ValueError, match="Presentation bytes do not bind"):
        main(with_presentation)
    metadata = json.loads(metadata_path.read_text())
    metadata["presentation"] = {"observations_sha256":
                                hashlib.sha256(presentation_path.read_bytes()).hexdigest()}
    metadata_path.write_text(json.dumps(metadata))
    with_presentation[with_presentation.index("--metadata-sha256")+1] = hashlib.sha256(
        metadata_path.read_bytes()).hexdigest()
    assert main(with_presentation) == 0
    bound = json.loads((tmp_path / "bound/decision-evidence.json").read_text())
    opportunity, = bound["source_evidence_opportunities"]["occurrences"]
    assert opportunity["local_candidate_samples"] == [{"time_s": 3, "caption_candidates": [region]}]
    assert bound["source_evidence_opportunities"]["presentation_status"] == "sampled"
    assert len(client.calls) == calls
    (output / "original.srt").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="digest mismatch"):
        semantic_evidence.verify_bundle(output)


def test_export_source_admission_rejects_wrong_commit(tmp_path, monkeypatch):
    from scripts import semantic_evidence
    monkeypatch.setattr(semantic_evidence.subprocess, "check_output", lambda *a, **kw: "2"*40)
    with pytest.raises(ValueError, match="Wrong foundation execution source"):
        semantic_evidence.admit_source(tmp_path, "1"*40)


def test_studio_review_keeps_atomic_allocations_and_rejects_tampered_receipts(monkeypatch):
    from nvidia_transcribe.studio_review import review_page
    from nvidia_transcribe.recording_context import digest
    # This fixture exercises the actual keyed native wire contract, not a
    # complete MOSS source envelope; that admission is covered above.
    monkeypatch.setattr("nvidia_transcribe.moss_recording.validate_moss_contract", lambda _: None)
    contract, checkpoint = comparison_fixture(True)
    contract["translation_review"] = {"review_policy":{"wire_protocol":"ninfer_messages"}}
    page = review_page(contract, checkpoint, offset=0, limit=1)
    item, = page["items"]
    assert item["atomic"] and len(item["allocation"]) == 2
    assert page["decision_count"] == 1 and page["total"] == 1 and page["next_offset"] is None
    broken = deepcopy(checkpoint)
    record = broken["records"]["batch"]["record"]
    next(iter(record["requests"].values()))["response"] = []
    broken["records"]["batch"]["sha256"] = digest(record)
    with pytest.raises(ValueError, match="request digest mismatch"):
        review_page(contract, broken, offset=0, limit=1)
    assert review_page(contract, {"schema":"old"}, offset=0, limit=1)["state"] == "incompatible"


@pytest.mark.parametrize("status,reason", [
    ("review_deferred_comparative_preserved_machine_translation", None),
    ("review_rejected_unresolved_source_preserved_machine_translation", "unresolved_source"),
    ("unchanged", None),
])
def test_studio_uncompared_projection_preserves_observed_proposal_and_veto(monkeypatch, status, reason):
    from nvidia_transcribe.studio_review import review_page
    # Exercise the current replay and projection, without asserting that this
    # minimal synthetic occurrence is a complete MOSS recording envelope.
    monkeypatch.setattr("nvidia_transcribe.moss_recording.validate_moss_contract", lambda _: None)
    contract, checkpoint = comparison_fixture(True)
    contract["translation_review"] = {"review_policy": {"wire_protocol": "ninfer_messages"}}
    proposal = "Primary." if status == "unchanged" else "Alternative."
    row = {"id": "uncompared", "source_text": "Source.", "source_start": 8, "source_end": 9,
           "machine_translated_text": "Primary.", "translated_text": "Primary.",
           "translation_reviewed_text": proposal, "translation_review_status": status,
           "translation_review_rejection_reason": reason, "translation_review_reason": "Private diagnostic"}
    contract["utterances"].append(row)
    page = review_page(contract, checkpoint, offset=1, limit=1)
    item, = page["items"]
    allocation, = item["allocation"]
    assert item["owner"] == "uncompared" and not item["atomic"]
    assert item["comparison_state"] != "compared" and not item["findings"]
    assert "request_sha256" not in item and "replayed_choice" not in item and "reason" not in item
    assert allocation["proposal"] == proposal and allocation["selected"] == "Primary."
    assert allocation["rejection_reason"] == reason
    assert "translation_review_reason" not in allocation
    row["translation_reviewed_text"] = {"raw_request": "not permitted"}
    with pytest.raises(ValueError, match="Invalid retained review projection"):
        review_page(contract, checkpoint, offset=1, limit=1)

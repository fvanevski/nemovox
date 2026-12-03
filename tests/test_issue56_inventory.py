"""Synthetic controls; no private material or model calls."""
import io
import json
import tarfile

import pytest

from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_execution import keyed_schema, text_digest
from scripts.evaluate_issue56_inventory import inventory, read_archive, sha


def fixture(atomic=False):
    ids = ["a", "b"] if atomic else ["a"]
    owner = "passage:" + text_digest(json.dumps(ids)) if atomic else ids[0]
    aliases, schema = keyed_schema([owner])
    key = next(iter(aliases))
    wire = [{"utterance_id": uid, "source_text": "source " + uid,
             "machine_translation": "primary " + uid,
             "proposed_translation": "proposal " + uid} for uid in ids]
    if atomic:
        wire[1]["proposed_translation"] = wire[1]["machine_translation"]
    payload = {"ordered_passage": [{"key": key, "atomic": atomic, "constituents": wire}]}
    decision = {"choice": "original", "reason": "synthetic reason"}
    req = {"stage": "comparison", "messages": [{"role": "user", "content": json.dumps(payload)}],
           "schema": schema, "response": [{"finish_reason": "stop", "message": {
               "content": json.dumps({"decisions": {key: decision}})}}],
           "diagnostics": {}, "transport_error": None}
    ref = digest(req)
    batch = "synthetic"
    verdict = {"utterance_id": "a", **decision}
    if atomic:
        verdict["atomic_verdict_id"] = owner
    entry = {"comparison_request_sha256": ref, "comparative_review": verdict,
             "corrected_text": wire[0]["proposed_translation"]}
    context = digest({"synthetic": "context"})
    record = {"base_sha256": batch, "context_sha256": context,
              "requests": {ref: req}, "entries": {"a": entry}}
    if atomic:
        record["entries"]["b"] = {"corrected_text": wire[1]["proposed_translation"]}
    doc = {"schema": "native-review-progress/v5",
           "records": {batch: {"record": record, "sha256": digest(record)}}}
    rows = [{"id": r["utterance_id"], "source_text": r["source_text"],
             "machine_translated_text": r["machine_translation"],
             "translated_text": r["machine_translation"]} for r in wire]
    rows[0].update(translation_review_comparison_request_sha256=ref,
                   translation_review_batch_sha256=context,
                   translation_comparative_review=verdict)
    return {"utterances": rows}, doc


@pytest.mark.parametrize("atomic", [False, True])
def test_partition_and_blind_worksheet(atomic):
    contract, checkpoint = fixture(atomic)
    result, worksheet = inventory(contract, checkpoint)
    assert result["statistics"]["occurrences"] == (2 if atomic else 1)
    assert result["statistics"]["final_bound_verdicts"] == 1
    assert len(worksheet) == 1
    assert worksheet[0]["members"] == (["a", "b"] if atomic else ["a"])
    assert worksheet[0]["assessment"]["source_support"] == "unassessed"
    assert "synthetic reason" not in json.dumps(worksheet)
    assert "decision" not in worksheet[0]


def test_record_tampering_fails():
    contract, checkpoint = fixture()
    checkpoint["records"]["synthetic"]["record"]["entries"] = {}
    with pytest.raises(ValueError, match="record digest"):
        inventory(contract, checkpoint)


def test_source_mismatch_fails():
    contract, checkpoint = fixture()
    contract["utterances"][0]["source_text"] = "changed source"
    with pytest.raises(ValueError, match="wire source"):
        inventory(contract, checkpoint)


def test_wrong_final_binding_fails():
    contract, checkpoint = fixture()
    contract["utterances"][0]["translation_review_comparison_request_sha256"] = "wrong"
    with pytest.raises(ValueError, match="unresolved final"):
        inventory(contract, checkpoint)


def test_final_choice_mismatch_fails():
    contract, checkpoint = fixture()
    # The fixture shares this dict with the entry; replace, don't mutate.
    contract["utterances"][0]["translation_comparative_review"] = {
        "utterance_id": "a", "choice": "proposal", "reason": "different"}
    with pytest.raises(ValueError, match="final verdict"):
        inventory(contract, checkpoint)


def test_archive_admission(tmp_path):
    path = tmp_path / "archive.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        member = tarfile.TarInfo("case/data.json")
        member.size = 2
        tar.addfile(member, io.BytesIO(b"{}"))
    assert read_archive(path, sha(path.read_bytes())) == {"case/data.json": b"{}"}
    with pytest.raises(ValueError, match="archive digest"):
        read_archive(path, "0" * 64)


def test_archive_traversal_rejected(tmp_path):
    path = tmp_path / "archive.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        member = tarfile.TarInfo("../escape")
        member.size = 2
        tar.addfile(member, io.BytesIO(b"{}"))
    with pytest.raises(ValueError, match="unsafe archive"):
        read_archive(path, sha(path.read_bytes()))

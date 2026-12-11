"""Pure offline archive admission regressions; no NemoVox model imports."""
import io
import json
from pathlib import Path
import tarfile

import pytest

from scripts.prepare_realization_evidence import authenticate, prepare, sha_bytes


def archive(tmp_path, payload, *, manifest_override=None):
    manifest = {"members": [{"path": name, "bytes": len(data), "sha256": sha_bytes(data)}
                            for name, data in payload]}
    if manifest_override is not None:
        manifest = manifest_override
    raw = json.dumps(manifest).encode()
    path = tmp_path / "input.tar.gz"
    with tarfile.open(path, "w:gz") as stream:
        for name, data in [*payload, ("manifest.json", raw)]:
            member = tarfile.TarInfo(name)
            member.size = len(data)
            stream.addfile(member, io.BytesIO(data))
    return path, (sha_bytes(path.read_bytes()), sha_bytes(raw), len(payload), None)


def test_exact_copy_and_missingness(tmp_path):
    raw = b'{"utterances":[{"source_text":"private"}]}'
    path, spec = archive(tmp_path, [("job/translated.contract.json", raw), ("unrelated.wav", b"media")])
    root = tmp_path / "prepared"
    assert not prepare({"slice2": path}, root, {"slice2": spec, "slice3": spec})
    assert (root / "retained/slice2/job/translated.contract.json").read_bytes() == raw
    assert not (root / "retained/slice2/unrelated.wav").exists()
    summary = json.loads((root / "screened-summary.json").read_text())
    assert summary["archives"]["slice2"]["state"] == "AUTHENTICATED"
    assert summary["archives"]["slice3"]["state"] == "MISSING"
    assert summary["selected_members"] == 1 and summary["new_model_attempts"] == 0
    assert not summary["cohort_frozen"] and not summary["scored_execution"]
    assert "private" not in json.dumps(summary["archives"])
    with pytest.raises(FileExistsError):
        prepare({"slice2": path}, root, {"slice2": spec})


def test_archive_identity_mismatch(tmp_path):
    path, spec = archive(tmp_path, [("translated.contract.json", b"{}")])
    with pytest.raises(ValueError, match="archive_identity"):
        authenticate(path, "slice2", ("0" * 64, *spec[1:]))


@pytest.mark.parametrize("name", ["../translated.contract.json", "/translated.contract.json",
                                  "bad/../translated.contract.json", "a//translated.contract.json"])
def test_unsafe_archive_name(tmp_path, name):
    path, spec = archive(tmp_path, [(name, b"{}")])
    with pytest.raises(ValueError, match="unsafe_archive_member"):
        authenticate(path, "slice2", spec)


def test_duplicate_manifest_rows_and_invalid_payload(tmp_path):
    name = "translated.contract.json"
    row = {"path": name, "bytes": 2, "sha256": sha_bytes(b"{}")}
    path, spec = archive(tmp_path, [(name, b"{}")], manifest_override={"members": [row, row]})
    with pytest.raises(ValueError, match="manifest_record_identity"):
        authenticate(path, "slice2", spec)
    path, spec = archive(tmp_path, [(name, b"{}")],
                         manifest_override={"members": [{**row, "sha256": "0" * 64}]})
    with pytest.raises(ValueError, match="payload_identity"):
        authenticate(path, "slice2", spec)

"""Media already matched to its digest is read again only after it changes."""
import hashlib
import os

import pytest

from nvidia_transcribe import media, review_evidence as rv


@pytest.fixture
def clip(tmp_path, monkeypatch):
    path = tmp_path / "clip.mkv"
    path.write_bytes(b"original")
    reads = []
    real = media.compute_file_sha256
    monkeypatch.setattr(media, "compute_file_sha256", lambda p: reads.append(p) or real(p))
    return path, hashlib.sha256(b"original").hexdigest(), reads


def test_an_untouched_file_is_read_once(clip):
    path, sha, reads = clip
    verified = media.VerifiedFile(path, sha)
    assert all(verified.unchanged() for _ in range(5)) and len(reads) == 1


def test_same_size_edit_with_restored_mtime_is_caught(clip):
    path, sha, _ = clip
    verified = media.VerifiedFile(path, sha)
    assert verified.unchanged()
    before = path.stat()
    path.write_bytes(b"0riginal")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert not verified.unchanged()
    assert not verified.unchanged()  # a mismatch is never remembered as good


def test_replaced_file_is_read_again(clip, tmp_path):
    path, sha, reads = clip
    verified = media.VerifiedFile(path, sha)
    assert verified.unchanged()
    same = tmp_path / "same.mkv"
    same.write_bytes(b"original")
    same.replace(path)
    assert verified.unchanged() and len(reads) == 2
    other = tmp_path / "other.mkv"
    other.write_bytes(b"replaced")
    other.replace(path)
    assert not verified.unchanged()


def test_evidence_from_media_changed_during_acquisition_is_refused(clip, monkeypatch):
    path, sha, reads = clip
    contract = {"source": {"content_sha256": sha}, "native_dialogue": {"decoded_duration_s": 60.0},
                "source_language": "zh", "utterances": [{"id": f"event-{i}", "source_start": i, "source_end": i + 1}
                                                         for i in range(4)]}
    provider = rv.ReviewEvidenceProvider(media_path=path, contract=contract, lifecycle=None, review_resource=None,
                                         visual_resource=None, acoustic_resource=None, review_client=None)

    def listen(start, end):
        if start == 3:
            path.write_bytes(b"0riginal")
        return {"status": "observed", "kind": "acoustic"}

    monkeypatch.setattr(provider, "_acoustic", listen)
    ask = lambda i: provider.collect(f"event-{i}", {"kind": "acoustic", "reference_id": f"event-{i}",
                                                    "question": "What is said?"})
    assert [ask(i)["status"] for i in range(3)] == ["observed"] * 3 and len(reads) == 1
    with pytest.raises(ValueError, match="changed during acquisition"):
        ask(3)

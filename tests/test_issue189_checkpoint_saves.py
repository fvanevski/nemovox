"""#189 B3: fewer checkpoint saves without losing anything a model or GPU produced."""
from copy import deepcopy
import json

import pytest

from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_execution import ReviewProgress
from test_issue189_batched_evidence import Evidence, review, silent
from test_recording_review import Provider


class Killed(BaseException):
    """The process dies: no handler may save anything afterwards."""


def killed_at(monkeypatch, nth):
    """Let *nth* saves reach the disk, then die at the next one."""
    real, count = ReviewProgress.save, [0]

    def save(self):
        if count[0] == nth:
            raise Killed
        count[0] += 1
        real(self)
    monkeypatch.setattr(ReviewProgress, "save", save)
    return count


def document(tmp_path):
    return json.loads((tmp_path / "cp.json").read_text())


def test_a_batch_saves_each_result_once(tmp_path, monkeypatch):
    count = killed_at(monkeypatch, 10**6)
    provider = Provider()
    review(tmp_path, Evidence(), provider)
    assert len(provider.requests) == 4
    # Proposals, four acquisitions, the evidence response, its decisions,
    # the comparison, and at most one closing save.
    assert count[0] <= 9
    for wrapped in document(tmp_path)["records"].values():
        assert wrapped["sha256"] == digest(wrapped["record"])


def test_death_at_any_save_resumes_to_the_same_review(tmp_path, monkeypatch):
    (tmp_path / "whole").mkdir()
    whole = Evidence()
    _, expected, _ = review(tmp_path / "whole", whole)
    final = document(tmp_path / "whole")
    for nth in range(20):
        folder = tmp_path / str(nth)
        folder.mkdir()
        first, media = Evidence(), Provider()
        with monkeypatch.context() as patch:
            killed_at(patch, nth)
            try:
                review(folder, first, media)
            except Killed:
                pass
            else:
                break
        saved = deepcopy(document(folder)) if (folder / "cp.json").exists() else {"records": {}}
        stored = [r for w in saved["records"].values() for r in w["record"]["requests"].values()]
        # Only the response whose own save was interrupted may be missing.
        assert len(first.calls) - len(stored) in (0, 1)
        entries = [e for w in saved["records"].values() for e in (w["record"]["entries"] or {}).values()]
        kept = sum("supplementary_observation" in e for e in entries)
        assert len(media.requests) - kept in (0, 1)
        again, media2 = Evidence(), Provider()
        _, out, report = review(folder, again, media2)
        assert report["status"] == "completed"
        assert [r["translated_text"] for r in out] == [r["translated_text"] for r in expected]
        assert len(media2.requests) == 4 - kept
        assert document(folder)["records"].keys() == final["records"].keys()
        _, _, summary = review(folder, silent())
        assert summary["api_calls"] == 0
    else:
        pytest.fail("the review never finished")
    assert nth >= 5


def test_deferred_change_is_written_by_the_next_save_or_flush(tmp_path):
    progress = ReviewProgress(tmp_path / "cp.json", False)
    record = progress.admit({"b": 1}, [], [])
    progress.defer(record, {"a": {"x": 1}})
    assert not progress.path.exists()
    progress.flush()
    assert next(iter(ReviewProgress(progress.path, True).records.values()))["entries"] == {"a": {"x": 1}}
    before = progress.path.stat().st_ino
    progress.flush()
    assert progress.path.stat().st_ino == before

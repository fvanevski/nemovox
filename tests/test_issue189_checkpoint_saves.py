"""#189 B3: fewer checkpoint saves without losing anything a model or GPU produced."""
from copy import deepcopy
import json

import pytest

from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_execution import ReviewProgress
from test_issue114_corrective_realization import CorrectiveModel, cfg as corrective_config
from test_issue114_corrective_realization import fixture_rows as corrective_rows
from test_issue119_caption_packs import nominate_all, rows_for
from test_issue189_batched_evidence import Evidence, fixture_rows, review, silent
from test_recording_review import FixtureVision, Model, Provider, config, run, visual_fixture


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


class Nothing(Provider):
    """Every acquisition settles without an observation, but still uses a slot."""

    def collect(self, uid, request):
        self.requests.append((uid, request))
        return {"target_id": uid, "request": request, "status": "media_unavailable", "provider": self.identity}


@pytest.mark.parametrize("provider_type,budget", [(Provider, 4), (Nothing, 2)])
def test_death_before_any_model_call_or_acquisition_repeats_nothing(tmp_path, monkeypatch, provider_type, budget):
    """Whatever finished before the next external step is on disk when that step starts."""
    def attempt(folder, limit):
        rows, _ = fixture_rows()
        model, provider, steps = Evidence(), provider_type(), [0]

        def counted(call):
            def step(*args, **kwargs):
                if steps[0] == limit:
                    raise Killed
                steps[0] += 1
                return call(*args, **kwargs)
            return step
        model.complete, provider.collect = counted(model.complete), counted(provider.collect)
        folder.mkdir(exist_ok=True)
        result = None
        try:
            result = run(rows, model, evidence_provider=provider, checkpoint_path=folder / "cp.json",
                         cfg=config(max_evidence_requests_per_batch=budget))
        except Killed:
            pass
        return result, model.calls, provider.requests

    (expected, report), calls, media = attempt(tmp_path / "whole", None)
    assert report["status"] == "completed" and len(media) == budget
    assert bool(report["budget_limited_groups"]) is (provider_type is Nothing)
    for limit in range(len(calls) + len(media)):
        folder = tmp_path / str(limit)
        result, calls1, media1 = attempt(folder, limit)
        assert result is None
        # A budget spent inside an unfinished acquisition loop restarts, as it always has.
        if provider_type is Nothing and 0 < len(media1) < budget:
            continue
        (rows, _), calls2, media2 = attempt(folder, None)
        assert calls1 + calls2 == calls and media1 + media2 == media
        assert rows == expected


def test_packed_captions_are_saved_before_the_next_model_call(tmp_path, monkeypatch):
    rows = rows_for(5)
    vision = FixtureVision({"observations": [], "visible_text": [], "caption_absent_frame_ids": ["frame-1"]})
    path, seen = tmp_path / "cp.json", []

    def propose(t, p):
        if "supplementary_observations" in p:
            record, = (w["record"] for w in document(tmp_path)["records"].values())
            seen.append([uid for uid, e in record["entries"].items() if "supplementary_observation" in e])
        return nominate_all()(t, p)
    run(rows, Model(propose), checkpoint_path=path,
        evidence_provider=visual_fixture(tmp_path, monkeypatch, rows, vision))
    assert len(vision.calls) == 2 and seen and all(ids == [r["id"] for r in rows] for ids in seen)


def test_corrective_reservation_is_on_disk_when_its_request_starts(tmp_path):
    path, states = tmp_path / "cp.json", []

    class Watching(CorrectiveModel):
        def complete_without_recovery(self, **kwargs):
            states.append([slot["status"] for w in document(tmp_path)["records"].values()
                           for owner in w["record"].get("corrective_realization", {}).values()
                           for slot in owner["attempts"].values()])
            return super().complete_without_recovery(**kwargs)
    run(corrective_rows(), Watching(), cfg=corrective_config(), checkpoint_path=path)
    assert states and all(s.count("reserved") == 1 for s in states)


def test_failed_batch_writes_its_deferred_changes(tmp_path):
    class Broken(Evidence):
        def complete(self, *, messages, **kw):
            if "target_utterances" not in json.loads(messages[-1]["content"]):
                raise RuntimeError("synthetic")
            return super().complete(messages=messages, **kw)
    _, _, report = review(tmp_path, Broken(), Nothing())
    assert report["status"] == "completed_with_errors"
    record, = (w["record"] for w in document(tmp_path)["records"].values())
    assert all(e.get("supplement_done") is True for e in record["entries"].values())


def test_failed_write_stays_pending(tmp_path, monkeypatch):
    progress = ReviewProgress(tmp_path / "cp.json", False)
    progress.defer(progress.admit({"b": 1}, [], []), {"a": {}})
    with monkeypatch.context() as patch:
        patch.setattr("nvidia_transcribe.review_execution.os.fsync", lambda _: (_ for _ in ()).throw(OSError("full")))
        with pytest.raises(OSError):
            progress.flush()
    assert not progress.path.exists()
    progress.flush()
    assert progress.path.exists()


def test_frames_keep_their_requested_order(tmp_path, monkeypatch):
    import hashlib
    import subprocess
    import time
    from nvidia_transcribe import review_evidence
    rows = rows_for(1)
    vision = FixtureVision({"observations": [], "visible_text": [], "caption_absent_frame_ids": ["frame-1"]})
    provider = visual_fixture(tmp_path, monkeypatch, rows, vision)
    started = []

    def extract(command, **_):
        seek = command[command.index("-ss") + 1]
        started.append(seek)
        time.sleep(0.03 / len(started))  # later frames finish first
        return subprocess.CompletedProcess(command, 0, stdout=b"\xff\xd8\xff" + seek.encode())
    monkeypatch.setattr(review_evidence.subprocess, "run", extract)
    out, _ = run(rows, Model(nominate_all()), evidence_provider=provider, checkpoint_path=tmp_path / "cp.json")
    frames = out[0]["translation_review_evidence"]["frames"]
    seeks = [f["requested_seek_s"] for f in frames]
    assert len(frames) > 2 and seeks == sorted(seeks)
    assert [f["sha256"] for f in frames] == [hashlib.sha256(b"\xff\xd8\xff" + f"{s:.3f}".encode()).hexdigest() for s in seeks]

"""Caption reads stop once this run's reads show the video has no captions."""
import pytest

from nvidia_transcribe import review_evidence as rv
from nvidia_transcribe.caption_context import CAPTION_FOCUS, CAPTION_QUESTION
from nvidia_transcribe.translation_review import _TERMINAL_EVIDENCE, _track_answerable

CAPTION = {"kind": "visual", "reference_id": "event-00000", "question": CAPTION_QUESTION, "focus": CAPTION_FOCUS}
SCENE = {"kind": "visual", "reference_id": "event-00000", "question": "Who is there?", "focus": "scene"}


def provider(candidate_samples=0, samples=24):
    p = rv.ReviewEvidenceProvider(media_path=None, contract={"utterances": []}, lifecycle=None,
                                  review_resource=None, visual_resource=None, acoustic_resource=None,
                                  review_client=None)
    p.presentation = {"status": "sampled",
                      "samples": [{"caption_candidates": [[0, .8, 1, .9]] if i < candidate_samples else []}
                                  for i in range(samples)]}
    return p


def read(n, *, focus=CAPTION_FOCUS, absent=True, caption=False, frames=5):
    ids = [f"frame-{i}" for i in range(frames)]
    return {"status": "observed", "kind": "visual", "focus": focus, "observation_sha256": f"obs-{focus}-{n}",
            "frames": [{"id": f, "sha256": f"sha-{n}-{f}"} for f in ids],
            "visible_text": [{"text_kind": "dialogue_caption", "literal_text": "x"}] if caption else [],
            **({"caption_absent_frame_ids": ids} if absent else {})}


def test_three_all_absent_caption_reads_suppress_further_caption_reads():
    p = provider(candidate_samples=1)
    for n in range(2):
        p._note_caption_evidence(read(n))
    assert p.caption_read_suppressed("event-00000", CAPTION) is None      # two reads are not enough
    p._note_caption_evidence(read(2))
    admission = p.caption_read_suppressed("event-00000", CAPTION)
    assert admission == {"policy": "caption-read-admission/v1", "prior_caption_reads": 3,
                         "prior_absent_frames": 15, "presentation_candidate_sample_share": round(1 / 24, 4)}
    # Other visual reads are kept.
    assert p.caption_read_suppressed("event-00000", SCENE) is None


def test_suppressed_read_is_terminal_and_accounted():
    p = provider()
    for n in range(3):
        p._note_caption_evidence(read(n))
    p.rows = {"event-00000": {"id": "event-00000", "source_start": 1.0, "source_end": 2.0}}
    p.available, p.duration = True, 30.0
    receipt = p.collect("event-00000", CAPTION)
    assert receipt["status"] == "caption_read_suppressed" and receipt["status"] in _TERMINAL_EVIDENCE
    assert p.telemetry["caption_reads_suppressed"] == 1 and p.telemetry["visual_attempts"] == 0


@pytest.mark.parametrize("setup", [
    lambda p: [p._note_caption_evidence(read(n, frames=3)) for n in range(3)],        # 9 absent frames
    lambda p: [p._note_caption_evidence(read(n, absent=False)) for n in range(3)],    # no absence reported
    lambda p: [p._note_caption_evidence(read(n)) for n in range(3)] and None
              or p._note_caption_evidence(read(9, focus="scene", absent=False, caption=True)),  # a caption seen
])
def test_suppression_needs_enough_absence_and_no_caption(setup):
    p = provider()
    setup(p)
    assert p.caption_read_suppressed("event-00000", CAPTION) is None


def test_presentation_candidates_or_no_presentation_keep_caption_reads():
    p = provider(candidate_samples=3)            # 3 of 24 samples: above the declared share
    for n in range(3):
        p._note_caption_evidence(read(n))
    assert p.caption_read_suppressed("event-00000", CAPTION) is None
    p.presentation = None
    assert p.caption_read_suppressed("event-00000", CAPTION) is None


def test_a_caption_seen_later_lifts_suppression():
    p = provider()
    for n in range(3):
        p._note_caption_evidence(read(n))
    assert p.caption_read_suppressed("event-00000", CAPTION) is not None
    p._note_caption_evidence(read(7, focus="scene", absent=False, caption=True))
    assert p.caption_read_suppressed("event-00000", CAPTION) is None


def test_retained_caption_reads_rebuild_the_state_on_resume():
    p = provider()
    p.rows = {f"event-0000{n}": {"id": f"event-0000{n}", "source_start": n + 1.0, "source_end": n + 2.0}
              for n in range(3)}
    p.duration = 30.0
    p.validate_retained_visual = lambda receipt: None
    for n in range(3):
        p.restore({**read(n), "target_id": "event-00000", "request": {**CAPTION, "reference_id": f"event-0000{n}"},
                   "provider": p.identity})
    assert p.caption_read_suppressed("event-00000", CAPTION) is not None


class Stub:
    def __init__(self, suppressed=None, literal=None):
        self.s, self.l = suppressed, literal

    def caption_read_suppressed(self, uid, request):
        return self.s

    def track_literal(self, uid, request):
        return self.l


def test_review_takes_no_budget_slot_for_a_suppressed_or_track_answered_read():
    item = {"evidence_request": CAPTION}
    assert _track_answerable(Stub(suppressed={"policy": "x"}), "event-00000", item)
    assert _track_answerable(Stub(literal={"status": "observed"}), "event-00000", item)
    assert not _track_answerable(Stub(), "event-00000", item)
    assert not _track_answerable(Stub(suppressed={"policy": "x"}), "event-00000",
                                 {"evidence_request": {"kind": "none"}})

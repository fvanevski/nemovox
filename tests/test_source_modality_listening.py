"""A2 structural regressions; no acoustic or human-truth claims from fixtures."""
from pathlib import Path
import wave

import pytest

from scripts.qualify_source_modality import clip, label_of, review_labels, SCHEMA


def test_exact_pcm_crop_and_context(tmp_path):
    src = tmp_path / "full.wav"
    pcm = b"".join(i.to_bytes(2, "little", signed=True) for i in range(16000))
    with wave.open(str(src), "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        w.writeframes(pcm)
    with wave.open(str(src), "rb") as w:
        target = clip(w, tmp_path / "target.wav", [.25, .5], 0)
        context = clip(w, tmp_path / "context.wav", [.25, .5], 1.5)
    assert target["start_sample"] == 4000 and target["end_sample"] == 8000
    with wave.open(str(tmp_path / "target.wav"), "rb") as w:
        assert w.readframes(4000) == pcm[8000:16000]
    assert context["start_sample"] == 0 and context["end_sample"] == 16000


@pytest.mark.parametrize("mode,link,delivery,want", [
    ("song_only", "bound", "exclude_narratively_ineligible_song", "song_only_ineligible"),
    ("song_only", "uncertain", "exclude_narratively_ineligible_song", "mixed_or_uncertain"),
    ("mixed", "bound", "exclude_narratively_ineligible_song", "mixed_or_uncertain"),
    ("speech", "bound", "retain", "dialogue"),
    ("song_only", "bound", "retain", "mixed_or_uncertain"),
    ("speech", "bound", "uncertain", "dialogue"),
    ("no_vocal", "bound", "exclude_narratively_ineligible_song", "other_or_unassessed"),
])
def test_exclusion_requires_modality_linkage_and_delivery(mode, link, delivery, want):
    assert label_of({"mode": mode, "linkage": link, "delivery": delivery}) == want


def test_assessment_binding_and_duplicate_rejection():
    plan = {"pack_id": "sealed", "key": {"q": {"case_id": "x", "occurrence_id": "native",
            "contract_sha256": "a"*64, "target": {"sha256": "b"*64}, "context": {"sha256": "c"*64}}}}
    row = {"id": "q", "mode": "song_only", "linkage": "bound",
           "delivery": "exclude_narratively_ineligible_song", "audio_note": "test observation",
           "eligibility_note": "test reason", "audio_first": True}
    review = {"schema": SCHEMA, "pack_id": "sealed", "observer": "test",
              "qualification": "synthetic", "exposure": "none",
              "direct_listening": True, "answers": [row]}
    assert review_labels(review, plan)[0]["occurrence_id"] == "native"
    with pytest.raises(ValueError, match="duplicate"):
        review_labels({**review, "answers": [row, row]}, plan)
    with pytest.raises(ValueError, match="identity"):
        review_labels({**review, "pack_id": "other"}, plan)
    with pytest.raises(ValueError, match="Incomplete"):
        review_labels({**review, "answers": [{**row, "audio_first": False}]}, plan)

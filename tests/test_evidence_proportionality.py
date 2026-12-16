"""Issue 98: conservative complete-allocation evidence admission."""
from copy import deepcopy

import pytest

from nvidia_transcribe import evidence_proportionality as ep
from nvidia_transcribe.caption_context import CAPTION_QUESTION
from nvidia_transcribe.review_execution import visual_digest


def entry(uid="a"):
    request = {"kind": "visual", "focus": "caption", "question": CAPTION_QUESTION,
               "reference_id": uid}
    receipt = {"target_id": uid, "request": request.copy(), "kind": "visual",
               "status": "observed", "focus": "caption", "frames": [{"id": "f"}],
               "visible_text": [], "observations": [{"description": "A room."}]}
    receipt["observation_sha256"] = visual_digest(receipt)
    return {"evidence_request": {**request, "reason": "Lexical ambiguity."},
            "supplementary_observation": receipt}


def test_atomic_caption_disposition_and_validation():
    entries = {"a": entry(), "b": {"evidence_request": {"kind": "none"}}}
    ids = ["a", "b"]
    marker = ep.caption_disposition(ids, entries)
    assert marker["target_ids"] == ids
    assert marker["disposition"] == "caption_literal_not_observed"
    ep.validate_group(ids, entries, enabled=True)
    for item in entries.values():
        item.update(supplement_done=True, caption_reconsideration=deepcopy(marker))
    ep.validate_group(ids, entries, enabled=True)
    with pytest.raises(ValueError):
        ep.validate_group(ids, entries, enabled=False)
    del entries["b"]["caption_reconsideration"]
    with pytest.raises(ValueError):
        ep.validate_group(ids, entries, enabled=True)


@pytest.mark.parametrize("change", [
    {"visible_text": [{"text_kind": "other_text"}]},
    {"visible_text": [{"text_kind": "dialogue_caption", "source_language_match": False}]},
    {"visible_text": [{"text_kind": "dialogue_caption", "source_language_match": True}]},
    {"status": "retryable"},
    {"status": "batch_budget_exhausted"},
    {"kind": "acoustic"},
    {"focus": "scene"},
    {"target_id": "other"},
    {"frames": []},
    {"observations": []},
])
def test_ambiguous_positive_mixed_or_incomplete_bypasses(change):
    entries = {"a": entry(), "b": entry("b")}
    obs = entries["b"]["supplementary_observation"]
    obs.update(change)
    obs["observation_sha256"] = visual_digest(obs)
    assert ep.caption_disposition(["a", "b"], entries) is None


def test_corruption_and_missing_marker_rejected():
    item = entry()
    item["supplement_done"] = True
    with pytest.raises(ValueError):
        ep.validate_group(["a"], {"a": item}, enabled=True)
    item["supplementary_observation"]["observation_sha256"] = "0" * 64
    assert ep.caption_disposition(["a"], {"a": item}) is None


def test_explicit_frame_absence_is_not_required_or_invented():
    item = entry()
    obs = item["supplementary_observation"]
    obs["observations"] = []
    obs["caption_absent_frame_ids"] = ["f"]
    obs["observation_sha256"] = visual_digest(obs)
    marker = ep.caption_disposition(["a"], {"a": item})
    assert marker["observations"] == [{"target_id": "a", "observation_sha256": obs["observation_sha256"]}]
    assert obs["caption_absent_frame_ids"] == ["f"]


def test_capability_and_activation_boundaries():
    from types import SimpleNamespace
    provider = SimpleNamespace(identity={"available": True, "acoustic_resource": "crop"})
    assert ep.active(True, provider)
    assert not ep.active(False, provider)
    assert not ep.active(True, None)
    assert "not independent acoustic truth" in ep.capability_guidance(provider)
    assert "prosody" in ep.capability_guidance(provider)
    provider.identity["acoustic_resource"] = None
    assert "unavailable" in ep.capability_guidance(provider)
    provider.identity["available"] = False
    assert not ep.active(True, provider)

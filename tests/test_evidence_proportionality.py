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
               "visible_text": [], "observations": [], "caption_absent_frame_ids": ["f"]}
    receipt["observation_sha256"] = visual_digest(receipt)
    return {"evidence_request": {**request, "reason": "Optional lexical precision only.",
                                 ep.RISK_FIELD: "none_identified"},
            "supplementary_observation": receipt}


def test_atomic_caption_disposition_and_validation():
    entries = {"a": entry(), "b": {"evidence_request": {"kind": "none", ep.RISK_FIELD: "none_identified"}}}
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
    {"observations": [{"description": "A room."}]},
    {"caption_absent_frame_ids": []},
    {"caption_absent_frame_ids": ["other"]},
    {"caption_absent_frame_ids": ["f", "f"]},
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


def test_explicit_frame_absence_is_preserved_not_invented():
    item = entry()
    obs = item["supplementary_observation"]
    obs["observations"] = []
    obs["caption_absent_frame_ids"] = ["f"]
    obs["observation_sha256"] = visual_digest(obs)
    marker = ep.caption_disposition(["a"], {"a": item})
    assert marker["observations"] == [{"target_id": "a", "observation_sha256": obs["observation_sha256"]}]
    assert obs["caption_absent_frame_ids"] == ["f"]


def test_activation_boundaries():
    from types import SimpleNamespace
    provider = SimpleNamespace(identity={"available": True})
    assert ep.active(True, provider)
    assert not ep.active(False, provider)
    assert not ep.active(True, None)
    provider.identity["available"] = False
    assert not ep.active(True, provider)


@pytest.mark.parametrize("risk", [None, "unresolved", "unknown"])
def test_residual_material_risk_or_missing_signal_vetoes_entire_owner(risk):
    entries = {"a": entry(), "b": {"evidence_request": {"kind": "none", ep.RISK_FIELD: risk}}}
    assert ep.caption_disposition(["a","b"], entries) is None
    entries["a"]["evidence_request"][ep.RISK_FIELD] = risk
    assert ep.caption_disposition(["a"], entries) is None


def test_residual_schema_only_when_active():
    from nvidia_transcribe.translation_review import _evidence_request_schema, _advisory_decision, ProposalDecisionError
    for v in _evidence_request_schema(True, assess_residual=True)["anyOf"]:
        assert ep.RISK_FIELD in v["required"]
        assert v["properties"][ep.RISK_FIELD]["enum"] == list(ep.RISK_VALUES)
    for v in _evidence_request_schema(True)["anyOf"]:
        assert ep.RISK_FIELD not in v["properties"]
    item = entry()
    item["discourse_terms"] = []
    item["evidence_request"][ep.RISK_FIELD] = "certain"
    with pytest.raises(ProposalDecisionError):
        _advisory_decision(item, allow_evidence=True, reference_ids=["a"])


def test_missing_risk_signal_is_not_positive_adequacy():
    item=entry()
    del item["evidence_request"][ep.RISK_FIELD]
    assert ep.caption_disposition(["a"], {"a":item}) is None


def test_pure_absence_and_material_risk_are_independent():
    item=entry()
    assert ep.caption_disposition(["a"], {"a":item}) is not None
    obs=item["supplementary_observation"]
    obs["observations"]=[{"description":"Participants interact."}]
    obs["observation_sha256"]=visual_digest(obs)
    assert ep.caption_disposition(["a"], {"a":item}) is None

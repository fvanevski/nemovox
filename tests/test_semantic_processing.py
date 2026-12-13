"""CPU contracts for the canonical configurable source interpretation."""
from copy import deepcopy
import json

import pytest

from nvidia_transcribe.semantic_processing import SemanticProcessingConfig, StageInference
from nvidia_transcribe.source_interpretation import (
    source_view, stage_messages, interpret_batch, condition_messages, restrict_advisory,
    preserve_group,
)
from nvidia_transcribe.recording_context import RecordingContext
from nvidia_transcribe.review_execution import ReviewProgress


def rows():
    return [{"id": uid, "source_text": source, "speaker_id": "s",
             "source_start": i, "source_end": i + 1,
             "source_unit_ids": [uid + "-word"],
             "timestamp_provenance": {"backend": "moss_events", "native_event_index": i},
             "machine_translated_text": "PRIVATE_MT_" + uid,
             "translated_text": "PRIVATE_PROPOSAL_" + uid,
             "translation_unit_candidate": {"text": "PRIVATE_JOINT"},
             "translation_review_status": "corrected"}
            for i, (uid, source) in enumerate((("a", "bonjour"), ("b", "rappel"), ("c", "merci")))]


def view():
    data = rows()
    return source_view(data, 1, 3, RecordingContext(data, "bilingual", 160000).for_targets(1, 3),
                       before=1, after=0, source_language="fr", hypotheses=2)


def settings(**kw):
    return SemanticProcessingConfig.from_mapping({"interpretation": "source",
            "hypotheses": 2, "adjudication": "source_supported", **kw})


class Client:
    def __init__(self, *, invalid=None):
        self.calls = []
        self.invalid = invalid

    def complete(self, **kw):
        self.calls.append(deepcopy(kw))
        payload = json.loads(kw["messages"][-1]["content"])
        source = {r["id"]: r["source_text"] for r in payload["source_rows"]}
        stage = "adjudication" if "hypotheses" in payload else "interpretation"
        result = {}
        for key, uid in payload["owned_keys"].items():
            support = [{"source_id": uid, "quote": source[uid]}]
            result[key] = ({"core": "a supported core", "h1": "first reading", "h2": "second reading",
                            "material_uncertainty": "", "incidental_uncertainty": "detail",
                            "support": support} if stage == "interpretation" else
                           {"choice": "unresolved" if uid == "b" else "h1", "core": "core",
                            "reason": "source evidence", "support": support})
        if self.invalid == "foreign":
            result[next(iter(result))]["support"] = [{"source_id": "unknown", "quote": "x"}]
        return {"choices": [{"finish_reason": "stop", "message": {
            "content": json.dumps({stage: result})}}], "_client_request_diagnostics": {
                "completion_attempts": [{"response_id": "test"}]}}


@pytest.mark.parametrize("value", [
    {"version": True}, {"unexpected": 1}, {"hypotheses": 2},
    {"adjudication": "source_supported"}, {"realization_use_interpretation": True},
    {"interpretation": "source", "comparison_use_interpretation": 1},
    {"interpretation": "source", "uncertainty_policy": "preserve_primary_on_unresolved"},
    {"interpretation": "source", "context_mode": "english"},
    {"proposal": {"effort": "low", "thinking_budget": 2048, "max_tokens": 2048}},
    {"comparison": {"effort": "none", "thinking_budget": 1024, "max_tokens": 4096}},
])
def test_invalid_compositions(value):
    with pytest.raises(ValueError):
        SemanticProcessingConfig.from_mapping(value)


def test_defaults_and_explicit_stage_controls():
    cfg = SemanticProcessingConfig()
    assert not cfg.active
    assert SemanticProcessingConfig.from_mapping(cfg.as_dict()) == cfg
    cfg = settings(proposal={"effort": "none", "thinking_budget": 0, "max_tokens": 4096})
    assert cfg.proposal.wire() == {"reasoning_effort": "none", "thinking_budget": 0,
                                   "strict_reasoning_effort": True}
    with pytest.raises(ValueError, match="active specialist"):
        cfg.validate_route(translator="specialist", review_profile="off")


def test_measured_pressure_mode_does_not_enable_semantic_prerequisites():
    assert not SemanticProcessingConfig().measured_pressure_eligible
    off=SemanticProcessingConfig(primary_pressure_conditioning=False)
    assert not off.active and off.as_dict()["primary_pressure_conditioning"] is False
    assert SemanticProcessingConfig.from_mapping(off.as_dict())==off
    practical=SemanticProcessingConfig(staged_selection=True,comparison_context="practical")
    assert practical.measured_pressure_eligible
    assert "primary_pressure_conditioning" not in practical.as_dict()
    for disabled in (False,True):
        assert not SemanticProcessingConfig(staged_selection=True,comparison_context="practical",
            primary_pressure_conditioning=disabled).measured_pressure_eligible
    with pytest.raises(ValueError,match="Primary pressure"):
        SemanticProcessingConfig(primary_pressure_conditioning=True)


def test_source_projection_is_owned_and_source_only():
    v = view()
    assert list(v["owned_keys"].values()) == ["b", "c"]
    assert [r["id"] for r in v["source_rows"]] == ["a", "b", "c"]
    assert "PRIVATE_" not in json.dumps(stage_messages(v, "interpretation"))
    assert all(r["source_anchor_sha256"] for r in v["source_rows"])


def test_advisory_binding_and_resume(tmp_path):
    checkpoint = tmp_path / "review.json"
    progress = ReviewProgress(checkpoint, False)
    v = view()
    state = progress.admit({"view": v}, [], [])
    client = Client()
    cfg = settings()
    advisory, executed = interpret_batch(client, progress, state, v, cfg)
    assert len(executed) == len(client.calls) == 2
    assert advisory["b"]["disposition"] == "unresolved"
    assert advisory["c"]["source_truth_accepted"] is False
    assert client.calls[0]["thinking_budget"] == 2048
    assert client.calls[1]["thinking_budget"] == 1024
    progress = ReviewProgress(checkpoint, True)
    state = progress.admit({"view": v}, [], [])
    second = Client()
    replay, executed = interpret_batch(second, progress, state, v, cfg)
    assert replay == advisory and not second.calls and not executed
    original = [{"role": "system", "content": "review"}, {"role": "user",
                 "content": json.dumps({"original": "A", "proposal": "B"})}]
    augmented = condition_messages(original, advisory, ["b", "c"])
    payload = json.loads(augmented[-1]["content"])
    restrict_advisory(payload, {"c"})
    assert set(payload["source_interpretation_advisory"]) == {"c"}
    assert payload["original"] == "A" and payload["proposal"] == "B"
    assert "source_interpretation_advisory" not in json.loads(original[-1]["content"])


def test_invalid_receipt_is_not_replayed(tmp_path):
    progress = ReviewProgress(tmp_path / "review.json", False)
    v = view()
    state = progress.admit({"view": v}, [], [])
    client = Client(invalid="foreign")
    with pytest.raises(ValueError, match="Invalid source citation"):
        interpret_batch(client, progress, state, v, settings())
    second = Client()
    with pytest.raises(ValueError, match="Invalid source citation"):
        interpret_batch(second, progress, state, v, settings())
    assert len(client.calls) == 1 and not second.calls


def test_pending_attempt_cannot_replay(tmp_path):
    progress = ReviewProgress(tmp_path / "review.json", False)
    v = view()
    state = progress.admit({"view": v}, [], [])
    client = Client()
    class Broken:
        def complete(self, **kw):
            raise RuntimeError("transport lost")
    with pytest.raises(RuntimeError):
        interpret_batch(Broken(), progress, state, v, settings())
    with pytest.raises(ValueError, match="Unresolved interpretation attempt"):
        interpret_batch(client, progress, state, v, settings())
    assert not client.calls


def test_optional_policy_preserves_whole_group():
    data = rows()
    original = deepcopy(data)
    advisory = {"b": {"disposition": "unresolved"}, "c": {"disposition": "h1"}}
    assert preserve_group(data, [1, 2], advisory, "advisory") == 0
    assert data == original
    assert preserve_group(data, [1, 2], advisory, "preserve_primary_on_unresolved") == 2
    assert data[0] == original[0]
    for row in data[1:]:
        assert row["translated_text"] == row["machine_translated_text"]
        assert row["translation_review_interpretation_policy"]["target_ids"] == ["b", "c"]
        assert row["source_text"] == original[data.index(row)]["source_text"]


def test_missing_stage_is_not_reconstructed_after_existing_proposal(tmp_path):
    progress = ReviewProgress(tmp_path / "review.json", False)
    v = view()
    state = progress.admit({"view": v}, [], [])
    state["proposal_request_sha256"] = "retained-proposal"
    progress.save()
    client = Client()
    with pytest.raises(ValueError, match="Missing retained interpretation stage"):
        interpret_batch(client, progress, state, v, settings())
    assert not client.calls


class MissingCitationClient(Client):
    def __init__(self, *, always=False, stage="interpretation"):
        super().__init__()
        self.always = always
        self.stage = stage
        self.invalid_count = 0

    def complete(self, **kw):
        response = super().complete(**kw)
        value = json.loads(response["choices"][0]["message"]["content"])
        if self.stage in value and (self.always or not self.invalid_count):
            item = value[self.stage][next(iter(value[self.stage]))]
            item["support"] = [{"source_id": "a", "quote": "bonjour"}]
            self.invalid_count += 1
            response["choices"][0]["message"]["content"] = json.dumps(value)
        return response


@pytest.mark.parametrize("stage", ["interpretation", "adjudication"])
def test_missing_owner_citation_has_one_bound_recovery_and_replay(tmp_path, stage):
    path = tmp_path / "review.json"
    v = view()
    progress = ReviewProgress(path, False)
    state = progress.admit({"view": v}, [], [])
    client = MissingCitationClient(stage=stage)
    cfg = settings()
    advisory, attempts = interpret_batch(client, progress, state, v, cfg)
    assert len(client.calls) == len(attempts) == 3
    assert state["interpretation_stages"][stage]["recovery"]["status"] == "received"
    record = state["interpretation_stages"][stage]
    ref = record["recovery"]["request_sha256"]
    assert ref != record["request_sha256"]
    assert state["requests"][ref]["stage"] == stage + "_recovery"
    field = "hypothesis_request_sha256" if stage == "interpretation" else "adjudication_request_sha256"
    assert all(value[field] == ref for value in advisory.values())
    initial_index = 0 if stage == "interpretation" else 1
    first, recovery = client.calls[initial_index:initial_index+2]
    assert first["messages"][1] == recovery["messages"][1]
    assert first["response_format"] == recovery["response_format"]
    assert first["max_tokens"] == recovery["max_tokens"]
    assert "retry_max_tokens" not in recovery
    replay_progress = ReviewProgress(path, True)
    replay_state = replay_progress.admit({"view": v}, [], [])
    replay = Client()
    again, attempts = interpret_batch(replay, replay_progress, replay_state, v, cfg)
    assert again == advisory and not replay.calls and not attempts


def test_failed_citation_recovery_counts_both_attempts_and_never_repeats(tmp_path):
    v = view()
    progress = ReviewProgress(tmp_path / "review.json", False)
    state = progress.admit({"view": v}, [], [])
    client = MissingCitationClient(always=True)
    attempts = []
    with pytest.raises(ValueError, match="Owned source citation missing"):
        interpret_batch(client, progress, state, v, settings(), executed=attempts)
    assert [stage for stage, _ in attempts] == ["interpretation", "interpretation_recovery"]
    assert len(state["requests"]) == len(client.calls) == 2
    replay = Client()
    with pytest.raises(ValueError, match="Owned source citation missing"):
        interpret_batch(replay, progress, state, v, settings())
    assert not replay.calls
    del state["interpretation_stages"]["interpretation"]["recovery"]
    with pytest.raises(ValueError, match="no retained recovery"):
        interpret_batch(replay, progress, state, v, settings())
    assert not replay.calls


def test_missing_owner_and_invalid_foreign_citation_does_not_recover(tmp_path):
    v = view()
    progress = ReviewProgress(tmp_path / "review.json", False)
    state = progress.admit({"view": v}, [], [])
    class Both(MissingCitationClient):
        def complete(self, **kw):
            response = super().complete(**kw)
            body = json.loads(response["choices"][0]["message"]["content"])
            body["interpretation"]["i02"]["support"] = [{"source_id": "foreign", "quote": "x"}]
            response["choices"][0]["message"]["content"] = json.dumps(body)
            return response
    client = Both()
    attempts = []
    with pytest.raises(ValueError, match="Invalid source citation"):
        interpret_batch(client, progress, state, v, settings(), executed=attempts)
    assert len(client.calls) == len(attempts) == 1


def test_caption_override_is_report_only_and_roundtrips():
    from nvidia_transcribe.caption_gap_advisory import project
    auto = SemanticProcessingConfig()
    off = SemanticProcessingConfig(advisory_gap_nomination=False)
    assert not auto.active and not off.active
    assert "advisory_gap_nomination" not in auto.as_dict()
    assert off.as_dict()["advisory_gap_nomination"] is False
    assert SemanticProcessingConfig.from_mapping(off.as_dict()) == off
    for cfg in (auto, off):
        cfg.validate_route(translator="none", review_profile="off", native=False)
    with pytest.raises(ValueError, match="active specialist"):
        SemanticProcessingConfig(advisory_gap_nomination=True).validate_route(
            translator="none", review_profile="off", native=False)
    # No receipt means no opportunity, not an instruction to acquire one.
    for receipts in ([], [{"status":"unavailable"}, {"status":"observed","kind":"acoustic"}]):
        summary, candidates = project([], receipts, None)
        assert summary["state"] == "no_observed_visual_receipts" and candidates is None
        summary, candidates = project([], receipts, False)
        assert summary["state"] == "disabled" and candidates is None
    summary, candidates = project([], [], True)
    assert summary["mode"] == "request" and candidates == []

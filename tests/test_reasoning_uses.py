"""Per-use reasoning settings, and running uses on different resources (#189)."""
from contextlib import contextmanager
import json
from pathlib import Path

import pytest

from nvidia_transcribe import resource_lifecycle as lifecycle
from nvidia_transcribe.model_resources import ResourceConfigError, load_model_resources
from nvidia_transcribe.reasoning_uses import (BUILT_IN, USES, ReasoningUses, controls_for, fit, for_use,
                                              identity_for, recorded_controls)
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig, StageInference
from nvidia_transcribe import translation_review as tr

BASALT = {"adapter": "basalt", "endpoint": "http://127.0.0.1:18082/v1", "model": "chat",
          "engine_path": "/b/bin/basalt", "runtime_config_path": "/b/c.json", "runtime_cwd": "/b",
          "checkpoint_path": "/m/x.basalt"}


def load(tmp_path, **doc):
    path = tmp_path / "resources.json"
    path.write_text(json.dumps({"version": 1, **doc}))
    return load_model_resources(path, environ={})


def test_every_built_in_use_is_valid_and_the_visual_limits_are_raised():
    for use in USES.values():
        use.controls(answer_tokens=256)
    for name in ("visual_evidence", "visual_addressee"):
        assert BUILT_IN.controls(name).thinking_budget == 8192
    assert not any(use.resource for use in USES.values())


def test_omitted_fields_and_uses_keep_their_built_in_values(tmp_path):
    review = {"translation_review": "qwen4_local"}
    uses = load(tmp_path, roles=review, reasoning={"term_consistency": {"effort": "low"}}).reasoning
    assert uses.controls("term_consistency") == StageInference("low", 16384, 24576)
    assert uses.uses["proposal"] is USES["proposal"]
    assert load(tmp_path, roles=review).reasoning.uses == dict(USES)


def test_default_allocation_keeps_cards_and_addressee_on_ninfer(tmp_path):
    def names(**doc):
        uses = load(tmp_path, **doc).reasoning.uses
        return {name: use.resource for name, use in uses.items() if use.resource}
    split = {"picture_cards": "qwen4_local", "visual_addressee": "qwen4_local"}
    assert load(tmp_path).resolve("translation_review").adapter == "basalt"
    assert names() == names(reasoning={"visual_addressee": {"effort": "low"}}) == split
    assert names(reasoning={"picture_cards": {"resource": "qwen4_basalt"}}) == {**split, "picture_cards": "qwen4_basalt"}
    # A configuration that names its own review model gets every use on it.
    assert names(roles={"translation_review": "qwen4_local"}) == {}


def test_changed_thinking_keeps_room_for_the_answer(tmp_path):
    uses = load(tmp_path, reasoning={"corrective_generation": {"thinking_budget": 8192},
                                     "picture_cards": {"effort": "low", "thinking_budget": 2048},
                                     "comparison": {"effort": "none"}}).reasoning
    assert uses.controls("corrective_generation").max_tokens - 8192 >= 2048
    assert uses.controls("picture_cards", answer_tokens=512).max_tokens >= 2048 + 512
    assert uses.controls("comparison") == StageInference("none", 0, 8192)
    assert fit(0, 256) == 256


@pytest.mark.parametrize("section, message", [
    ([], "must be an object"),
    ({"proposals": {"effort": "low"}}, "Unknown reasoning uses"),
    ({"proposal": {}}, "nonempty object"),
    ({"proposal": {"temperature": 1}}, "unsupported keys"),
    ({"proposal": {"effort": "max"}}, "effort"),
    ({"proposal": {"thinking_budget": "8192"}}, "integer"),
    ({"proposal": {"thinking_budget": 512}}, "Thinking"),
    ({"proposal": {"thinking_budget": 16384, "max_tokens": 16640}}, "answer reserve"),
    ({"picture_cards": {"thinking_budget": 2048}}, "Thinking"),
    ({"proposal": {"resource": "missing"}}, "unknown resources"),
    ({"proposal": {"resource": "moss_local"}}, "cannot run on"),
])
def test_invalid_sections_are_refused(tmp_path, section, message):
    with pytest.raises(ResourceConfigError, match=message):
        load(tmp_path, reasoning=section)


def test_a_use_can_name_a_basalt_resource_and_it_must_be_installed(tmp_path):
    registry = load(tmp_path, resources={"other": BASALT}, reasoning={"comparison": {"resource": "other"}})
    assert registry.reasoning.resource("comparison").adapter == "basalt"
    assert registry.reasoning.resource("proposal") is None
    assert registry.reasoning.controls("comparison") == BUILT_IN.controls("comparison")  # only its resource changed
    with pytest.raises(ResourceConfigError, match="local assets unavailable"):
        registry.check_reasoning_installed()
    load(tmp_path, roles={"translation_review": "qwen4_local"}).check_reasoning_installed()


@pytest.mark.parametrize("change", [{"endpoint": "http://127.0.0.1:8001/v1"}, {"model": "other"},
                                    {"runtime_cwd": "relative"}, {"checkpoint_path": None}])
def test_basalt_resources_are_owned_and_name_their_own_files(tmp_path, change):
    spec = {k: v for k, v in {**BASALT, **change}.items() if v is not None}
    with pytest.raises(ResourceConfigError, match="Basalt requires"):
        load(tmp_path, resources={"other": spec})


def test_review_settings_precedence():
    configured = ReasoningUses.from_mapping({"proposal": {"effort": "low", "thinking_budget": 8192},
                                             "comparison": {"thinking_budget": 8192}}, {})
    plain = tr.TranslationReviewConfig()
    cfg = tr.TranslationReviewConfig(reasoning=configured)
    assert tr._proposal_controls(plain).thinking_budget == 16384
    assert (tr._proposal_controls(cfg).effort, tr._proposal_controls(cfg).thinking_budget) == ("low", 8192)
    assert tr._evidence_controls(cfg) == tr._evidence_controls(plain)
    assert tr._comparison_controls(cfg).retry_max_tokens is None
    assert tr._comparison_controls(cfg, retry=True).retry_max_tokens == 32768
    per_run = StageInference("xhigh", 2048, 8192)
    cfg = tr.TranslationReviewConfig(reasoning=configured,
                                     semantic_processing=SemanticProcessingConfig(proposal=per_run))
    assert tr._proposal_controls(cfg) == tr._evidence_controls(cfg) == per_run


def test_offline_checks_use_the_recorded_settings():
    assert recorded_controls({"reasoning_effort": "low", "thinking_budget": 1024, "max_tokens": 4096},
                             "term_consistency") == StageInference("low", 1024, 4096)
    assert recorded_controls(None, "term_consistency") == BUILT_IN.controls("term_consistency")


class Snapshot:
    context_limit = 262144

    def __init__(self, resource):
        self.identity = "id-" + resource.name
        self.vision = resource.name != "blind"

    def check(self, content=False):
        pass

    def receipt(self):
        return {"identity": self.identity}


@pytest.fixture
def stage(tmp_path, monkeypatch):
    """A manager that records sessions, and a transport that answers at once."""
    events = []

    class Guard:
        failed = False

        def __init__(self, name):
            self.name = name

        def __call__(self):
            pass

        def mark_failed(self):
            events.append(("failed", self.name))

    class Manager:
        def __init__(self):
            self.selected_stages = []
            self.running = None

        @contextmanager
        def endpoint(self, resource, qwen_snapshot=None):
            assert self.running is None, "two models on the GPU"
            self.running = resource.name
            events.append(("start", resource.name))
            try:
                yield Guard(resource.name)
            finally:
                self.running = None
                self.selected_stages.append({"name": resource.name})
                events.append(("stop", resource.name))

    class Transport:
        def __init__(self, **kwargs):
            self.guard = kwargs["owner_guard"]
            assert kwargs["attempt_journal"] is not None

        def complete(self, **kwargs):
            events.append(("request", self.guard.name))
            return {"by": self.guard.name}

    from nvidia_transcribe import basalt_messages_client, ninfer_messages_client
    monkeypatch.setattr(lifecycle, "observe_runtime", Snapshot)
    monkeypatch.setattr(ninfer_messages_client, "NInferMessagesTextClient", Transport)
    monkeypatch.setattr(basalt_messages_client, "BasaltMessagesTextClient", Transport)
    registry = load(tmp_path, roles={"translation_review": "qwen4_local"},
                    resources={"other": BASALT, "blind": {**BASALT, "checkpoint_path": "/m/y.basalt"}},
                    reasoning={"comparison": {"resource": "other"}, "term_consistency": {"resource": "other"},
                               "visual_evidence": {"resource": "blind"}})
    return Manager(), registry, events, tmp_path / "review.json"


def test_uses_run_on_their_own_resource_and_never_two_at_once(stage):
    manager, registry, events, checkpoint = stage
    with lifecycle.managed_text_client(manager, registry.resolve("translation_review"),
                                       uses=registry.reasoning) as client:
        client.bind_native_attempt_journal(checkpoint)
        assert for_use(client, "proposal").complete()["by"] == "qwen4_local"
        assert for_use(client, "comparison").complete()["by"] == "other"
        assert for_use(for_use(client, "comparison"), "term_consistency").complete()["by"] == "other"
        # A use without its own resource returns to the stage's, even from another use's view.
        assert for_use(for_use(client, "comparison"), "proposal").complete()["by"] == "qwen4_local"
        assert identity_for(client, "comparison")["runtime"] == "id-other"
        assert identity_for(client, "proposal")["runtime"] == client.execution_fingerprint == "id-qwen4_local"
        client.mark_review_failed()
        for_use(client, "comparison").close()  # frees the GPU whichever session runs
        assert manager.running is None
    assert [e for e in events if e[0] != "request"] == [
        ("start", "qwen4_local"), ("stop", "qwen4_local"), ("start", "other"), ("stop", "other"),
        ("start", "qwen4_local"), ("failed", "qwen4_local"), ("stop", "qwen4_local")]
    assert [s["reasoning_uses"] for s in manager.selected_stages] == [
        ["proposal"], ["comparison", "term_consistency"], ["proposal"]]


def test_a_replacement_session_still_records_its_use(stage, monkeypatch):
    from nvidia_transcribe import ninfer_messages_client as nm
    manager, registry, _, checkpoint = stage
    settled = nm.VerifiedNativeError({"error_code": "settled"})
    settled.recovery_eligible = True
    answer, failures = nm.NInferMessagesTextClient.complete, [settled]
    def complete(self, **kwargs):
        if failures:
            raise failures.pop()
        return {**answer(self, **kwargs), "_client_request_diagnostics": {}}
    monkeypatch.setattr(nm.NInferMessagesTextClient, "complete", complete)
    with lifecycle.managed_text_client(manager, registry.resolve("translation_review"), uses=registry.reasoning,
                                       recover_verified_errors=True) as client:
        client.bind_native_attempt_journal(checkpoint)
        monkeypatch.setattr(client.attempt_journal, "reserve_error_recovery", lambda receipt: True)
        for_use(client, "proposal").complete()
    assert [s["reasoning_uses"] for s in manager.selected_stages] == [["proposal"], ["proposal"]]


def test_an_unresolved_request_blocks_every_resource(stage):
    manager, registry, events, checkpoint = stage
    with lifecycle.managed_text_client(manager, registry.resolve("translation_review"),
                                       uses=registry.reasoning) as client:
        client.bind_native_attempt_journal(checkpoint)
        client.attempt_journal.pending.write_text("unresolved")
        for name in ("proposal", "comparison"):
            with pytest.raises(lifecycle.ResourceLifecycleError, match="ninfer_unresolved_attempt"):
                for_use(client, name).complete()
    assert events == []


def test_a_model_without_vision_is_refused_for_pictures(stage):
    manager, registry, _, _ = stage
    with lifecycle.managed_text_client(manager, registry.resolve("translation_review"),
                                       uses=registry.reasoning) as client:
        with pytest.raises(lifecycle.ResourceLifecycleError, match="visual_evidence"):
            for_use(client, "visual_evidence")


def test_a_plain_client_serves_every_use_with_built_in_settings():
    client = object()
    assert for_use(client, "proposal") is client
    assert controls_for(client, "sign_translation") == BUILT_IN.controls("sign_translation")


def test_the_example_configuration_lists_every_use():
    path = Path(__file__).parents[1] / "configs/model-resources.example.json"
    document = json.loads(path.read_text())
    assert set(document["reasoning"]) == set(USES)
    registry = load_model_resources(path, environ={})
    for name in USES:
        assert registry.reasoning.controls(name, answer_tokens=512) == BUILT_IN.controls(name, answer_tokens=512)
    default = load_model_resources(environ={})
    assert registry.resolve("translation_review").fingerprint() == default.resolve("translation_review").fingerprint()
    assert {n: u.resource for n, u in registry.reasoning.uses.items()} == {
        n: u.resource for n, u in default.reasoning.uses.items()}

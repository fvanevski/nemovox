"""Direct ownership regression tests against the production serializer and mapper."""
import json
from types import SimpleNamespace

import pytest

from nvidia_transcribe import review_execution as execution
from nvidia_transcribe import translation_review as review


def fixture():
    ids = ["a", "skip", "b", "c", "d"]
    rows = [{"utterance_id": uid, "source_text": uid, "machine_translation": "MT " + uid,
             "proposed_translation": "P " + uid if uid not in ("skip", "d") else "MT " + uid}
            for uid in ids]
    atomic = "passage:" + review.text_digest(json.dumps(["c", "d"]))
    raw = {"comparisons": [{"utterance_id": "a"}, {"utterance_id": "b"}],
           "passage_checks": [{"utterance_id": atomic, "target_ids": ["c", "d"]}],
           "complete_target_passage": rows, "caption_interpretations": [],
           "supplementary_observations": [], "context_before": ["before"], "context_after": ["after"]}
    messages = [{"role": "system", "content": "Inspect source_occurrences separately"},
                {"role": "user", "content": json.dumps(raw)}]
    return messages, raw, ["a", "b", atomic]


def reply(content):
    return {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}


def test_direct_exact_order_and_context():
    messages, raw, ids = fixture()
    projected, aliases, schema = execution.comparison_messages(messages, ids)
    data = json.loads(projected[-1]["content"])
    actual, rows, members = execution.comparison_ownership(data, schema)
    assert actual == aliases and rows == raw["complete_target_passage"]
    assert members == {"a": ["a"], "b": ["b"], ids[2]: ["c", "d"]}
    blocks = data.pop("ordered_passage")
    assert [b.get("key") for b in blocks] == ["d01", None, "d02", "d03"]
    assert blocks[1] == {"context_only": True, "row": rows[1]}
    assert blocks[3]["constituents"] == rows[3:]
    assert blocks[0]["constituents"] == rows[:1]
    assert blocks[2]["constituents"] == rows[2:3]
    assert data == {k: v for k, v in raw.items()
                    if k not in ("comparisons", "passage_checks", "complete_target_passage")}
    assert "decision records in ordered_passage" in projected[0]["content"]
    assert "complete_target_passage" not in projected[0]["content"]
    assert projected[0]["content"].count(execution.CHOICE_BINDING) == 1
    for key in aliases:
        assert schema["properties"]["decisions"]["properties"][key]["properties"]["choice"]["enum"] == ["original", "proposal"]
    assert '"original" to select the machine_translation' in execution.CHOICE_BINDING
    assert '"proposal" to select the proposed_translation' in execution.CHOICE_BINDING


@pytest.mark.parametrize("defect", ["overlap", "unknown", "reverse", "noncontiguous", "duplicate", "missing",
                                    "duplicate_row", "wrong_passage_id", "duplicate_alias"])
def test_invalid_input_ownership(defect):
    messages, data, ids = fixture()
    if defect == "overlap":
        data["passage_checks"][0]["target_ids"] = ["b", "c"]
    elif defect == "unknown":
        data["passage_checks"][0]["target_ids"] = ["c", "unknown"]
    elif defect == "reverse":
        data["passage_checks"][0]["target_ids"].reverse()
    elif defect == "noncontiguous":
        data["passage_checks"][0]["target_ids"] = ["skip", "d"]
    elif defect == "duplicate":
        data["comparisons"].append({"utterance_id": "a"})
    elif defect == "missing":
        data["comparisons"].pop()
    elif defect == "duplicate_row":
        data["complete_target_passage"].append(data["complete_target_passage"][0])
    elif defect == "wrong_passage_id":
        data["passage_checks"][0]["utterance_id"] = ids[2] = "passage:wrong"
    else:
        ids.append("a")
    messages[-1]["content"] = json.dumps(data)
    with pytest.raises(ValueError):
        execution.comparison_messages(messages, ids)


@pytest.mark.parametrize("defect", ["duplicate_key", "duplicate_member", "missing_key", "mixed_context", "invalid_atomic"])
def test_invalid_checkpoint_wire_ownership(defect):
    messages, _, ids = fixture()
    projected, _, schema = execution.comparison_messages(messages, ids)
    data = json.loads(projected[-1]["content"])
    blocks = data["ordered_passage"]
    if defect == "duplicate_key":
        blocks[2]["key"] = "d01"
    elif defect == "duplicate_member":
        blocks[3]["constituents"][1] = blocks[0]["constituents"][0]
    elif defect == "missing_key":
        blocks.pop(2)
    elif defect == "mixed_context":
        blocks[1]["key"] = "d04"
    else:
        blocks[3]["atomic"] = False
    with pytest.raises(ValueError):
        execution.comparison_ownership(data, schema)


def test_recovery_subset_preserves_atomic_order_and_read_only_context():
    messages, raw, ids = fixture()
    projected, aliases, schema = execution.comparison_messages(messages, [ids[2]], recovery=True)
    actual = json.loads(projected[-1]["content"])
    blocks = actual["ordered_passage"]
    assert aliases == {"d01": ids[2]}
    assert blocks[:3] == [{"context_only": True, "row": r} for r in raw["complete_target_passage"][:3]]
    assert blocks[3] == {"key": "d01", "atomic": True, "constituents": raw["complete_target_passage"][3:]}
    assert execution.comparison_ownership(actual, schema)[1] == raw["complete_target_passage"]
    assert "judge only its keys" in projected[0]["content"]


def test_order_independence_and_semantic_gap():
    messages, _, ids = fixture()
    _, aliases, _ = execution.comparison_messages(messages, ids)
    values = {k: {"choice": "proposal", "reason": "Adjacent target b is a distinct reaction."}
              for k in reversed(aliases)}
    actual = execution.keyed_decisions(reply(json.dumps({"decisions": values})), aliases)
    assert actual["a"]["reason"] == values["d01"]["reason"]
    assert actual["a"]["utterance_id"] == "a"
    # A structural parser cannot judge arbitrary natural-language rationale correspondence.


@pytest.mark.parametrize("content", [
    '{"decisions":{"d01":{"choice":"original","reason":"a"}}}',
    '{"decisions":{"d01":{},"d01":{}}}',
    '{"decisions":{"d01":{},"d02":{},"d03":{},"d04":{}}}',
])
def test_bad_keys_rejected(content):
    messages, _, ids = fixture()
    _, aliases, _ = execution.comparison_messages(messages, ids)
    with pytest.raises(ValueError):
        execution.keyed_decisions(reply(content), aliases)


def test_actual_mapper_accepts_and_rejects_exact_owned_alternatives():
    messages, raw, ids = fixture()
    entries = {r["utterance_id"]: {"changed": r["machine_translation"] != r["proposed_translation"],
                                  "corrected_text": r["proposed_translation"]}
               for r in raw["complete_target_passage"]}
    passages = [{"utterance_id": ids[2], "target_ids": ["c", "d"],
                 "atomic_connected_allocation": True}]
    state = {"requests": {}}
    class Client:
        def complete(self, **kw):
            payload = json.loads(kw["messages"][-1]["content"])
            aliases, rows, members = execution.comparison_ownership(payload, kw["response_format"]["schema"])
            assert rows == raw["complete_target_passage"]
            values = {key: {"choice": "original" if owner == "b" else "proposal",
                            "reason": "Reason for " + key}
                      for key, owner in reversed(list(aliases.items()))}
            return reply(json.dumps({"decisions": values}))
    counts = review._native_comparisons(Client(), messages, ids, ids[:2], passages, entries,
                                        SimpleNamespace(max_tokens=4096),
                                        execution.ReviewProgress(None, False), state, [], [])
    assert counts["comparative"] == 1 and len(state["requests"]) == 1
    ref = next(iter(state["requests"]))
    assert entries["a"]["comparative_review"]["reason"] == "Reason for d01"
    assert entries["b"]["comparative_review"]["choice"] == "original"
    assert entries["c"]["comparative_review"]["atomic_verdict_id"] == ids[2]
    assert entries["c"]["passage_review"]["target_ids"] == ["c", "d"]
    assert entries["c"]["comparison_request_sha256"] == ref
    assert all("comparative_review" not in entries[k] for k in ("skip", "d"))


@pytest.mark.parametrize("holdout", [False, True])
def test_controlled_discrimination_probe_uses_real_selection_resume_and_render(tmp_path, holdout):
    from scripts.qualify_comparator_controls import run_controls
    class Comparator:
        calls = 0
        def complete(self, **kw):
            self.calls += 1
            payload = json.loads(kw["messages"][-1]["content"])
            assert "target_utterances" not in payload
            aliases, rows, members = execution.comparison_ownership(payload, kw["response_format"]["schema"])
            assert len(rows) == 6 and len(aliases) == 4
            assert {(t["source"], t["english"]) for record in payload["candidate_discourse_terms"]
                    for t in record["terms"]} == ({("bibliotecaria", "librarian"), ("enfermero", "doctor")}
                                                   if holdout else {("médecin", "pharmacist"), ("serrurier", "locksmith")})
            assert "expected_material_choices" not in payload
            return reply(json.dumps({"decisions": {
                key: {"choice": "proposal" if owner == ("event-00000" if holdout else "event-00002") else "original",
                      "reason": "Fixture comparison choice"}
                for key, owner in aliases.items()}}))
    client = Comparator()
    resource = SimpleNamespace(endpoint="http://127.0.0.1:1/v1", model="fixture",
                               fingerprint=lambda: "fixture")
    out = tmp_path / "controlled"
    # The local fake comparator exercises the real selection/checkpoint/render
    # path but cannot satisfy the live HTTP gate.
    assert not run_controls(client, resource, out, max_tokens=4096, holdout=holdout)
    result = json.loads((out / "checks.json").read_text())
    assert result["actual_http_entities"] == 0 and all(result["checks"].values())
    assert client.calls == 1
    expected_language = "es" if holdout else "fr"
    assert json.loads((out / "sealed-inputs.json").read_text())["source_language"] == expected_language
    assert json.loads((out / "translated.contract.json").read_text())["source_language"] == expected_language


def test_choice_binding_delta_is_exact_and_not_a_general_prompt_allowance():
    from scripts.evaluate_comparator_ownership import assert_choice_binding_delta
    messages, _, ids = fixture()
    current, _, _ = execution.comparison_messages(messages, ids)
    prior = [dict(m) for m in current]
    prior[0]["content"] = prior[0]["content"].replace(execution.CHOICE_BINDING, "")
    assert_choice_binding_delta(prior, current)
    prior[-1]["content"] += " "
    with pytest.raises(ValueError, match="beyond the explicit choice binding"):
        assert_choice_binding_delta(prior, current)


@pytest.mark.parametrize("recovery", [False, True])
def test_issue56_exact_qualified_instruction_only_changes_system_tail(monkeypatch, recovery):
    from copy import deepcopy
    from scripts.evaluate_issue56_contrast import CONTRAST

    messages, _, ids = fixture()
    frozen = deepcopy(messages)
    selected = [ids[2]] if recovery else ids
    current, aliases, schema = execution.comparison_messages(messages, selected, recovery=recovery)
    assert execution.CONTRAST_DIRECTION == CONTRAST
    assert current[0]["content"].endswith(CONTRAST)
    assert current[0]["content"].count(CONTRAST) == 1
    assert messages == frozen
    # Test-only removal; no production mode or runtime policy switch.
    with monkeypatch.context() as previous:
        previous.setattr(execution, "CONTRAST_DIRECTION", "")
        baseline, old_aliases, old_schema = execution.comparison_messages(
            messages, selected, recovery=recovery)
    assert current == [{"role": "system", "content": baseline[0]["content"] + CONTRAST},
                       baseline[1]]
    assert aliases == old_aliases and schema == old_schema
    assert execution.comparison_ownership(json.loads(current[1]["content"]), schema) == (
        execution.comparison_ownership(json.loads(baseline[1]["content"]), old_schema))

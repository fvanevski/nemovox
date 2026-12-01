"""Structural tests; semantic reason correctness is an independent judgment."""
import json

import pytest

from scripts.evaluate_comparator_ownership import direct_messages, ownership, replay_mapping
from nvidia_transcribe.review_execution import keyed_schema, keyed_decisions, comparison_messages
from nvidia_transcribe.translation_review import text_digest


def fixture():
    ids = ["a", "skip", "b", "c", "d"]
    rows = [{"utterance_id": uid, "source_text": uid, "machine_translation": "MT " + uid,
             "proposed_translation": "P " + uid if uid != "skip" else "MT skip"} for uid in ids]
    atomic = "passage:" + text_digest(json.dumps(["c", "d"]))
    raw = {"comparisons": [{"utterance_id": "a"}, {"utterance_id": "b"}],
           "passage_checks": [{"utterance_id": atomic, "target_ids": ["c", "d"]}],
           "complete_target_passage": rows, "caption_interpretations": [],
           "supplementary_observations": [], "context_before": ["before"], "context_after": ["after"]}
    messages = [{"role": "system", "content": "Inspect source_occurrences separately"},
                {"role": "user", "content": json.dumps(raw)}]
    return comparison_messages(messages, ["a", "b", atomic])


def reply(content):
    return {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}


def test_direct_exact_order_and_context():
    messages, aliases, schema = fixture()
    result = json.loads(direct_messages(messages, schema)[-1]["content"])
    baseline = json.loads(messages[-1]["content"])
    blocks = result.pop("ordered_passage")
    assert [b.get("key") for b in blocks] == ["d01", None, "d02", "d03"]
    assert blocks[1] == {"context_only": True, "row": baseline["complete_target_passage"][1]}
    assert blocks[3]["constituents"] == baseline["complete_target_passage"][3:]
    assert blocks[0]["constituents"][0] == baseline["complete_target_passage"][0]
    assert blocks[2]["constituents"][0] == baseline["complete_target_passage"][2]
    assert result == {k: v for k, v in baseline.items() if k not in ("comparisons", "complete_target_passage")}
    assert ownership(baseline, schema) == aliases


@pytest.mark.parametrize("defect", ["overlap", "unknown", "reverse", "duplicate", "missing"])
def test_explicit_ownership_mismatch(defect):
    messages, _, schema = fixture()
    data = json.loads(messages[-1]["content"])
    if defect == "overlap":
        data["comparisons"][1]["target_ids"] = ["a"]
    elif defect == "unknown":
        data["comparisons"][1]["target_ids"] = ["unknown"]
    elif defect == "reverse":
        data["comparisons"][2]["target_ids"].reverse()
    elif defect == "duplicate":
        data["comparisons"][1]["key"] = "d01"
    else:
        data["comparisons"].pop()
    with pytest.raises(ValueError):
        ownership(data, schema)


def test_order_independence_and_semantic_gap():
    _, aliases, _ = fixture()
    values = {k: {"choice": "proposal", "reason": "Adjacent target b is a distinct reaction."}
              for k in reversed(aliases)}
    actual = keyed_decisions(reply(json.dumps({"decisions": values})), aliases)
    assert actual["a"]["reason"] == values["d01"]["reason"]
    assert actual["a"]["utterance_id"] == "a"
    # Schema-valid off-target reason is accepted. Do not pretend a parser
    # can distinguish it from a legitimate contextual reference.


@pytest.mark.parametrize("content", [
    '{"decisions":{"d01":{"choice":"original","reason":"a"}}}',
    '{"decisions":{"d01":{},"d01":{}}}',
    '{"decisions":{"d01":{},"d02":{},"d03":{},"d04":{}}}',
])
def test_bad_keys_rejected(content):
    _, aliases, _ = fixture()
    with pytest.raises(ValueError):
        keyed_decisions(reply(content), aliases)

def test_actual_mapper_preserves_atomic_and_individual_ownership():
    messages, aliases, schema = fixture()
    candidate = direct_messages(messages, schema)
    atomic = aliases["d03"]
    case = {"baseline": messages, "candidate": candidate, "aliases": aliases,
            "schema": schema, "max_tokens": 4096,
            "entries": {uid: {"changed": uid not in ("skip", "d"), "corrected_text": "P " + uid}
                        for uid in ("a", "skip", "b", "c", "d")},
            "passages": [{"utterance_id": atomic, "target_ids": ["c", "d"],
                          "atomic_connected_allocation": True}]}
    values = {k: {"choice": "proposal" if k != "d02" else "original",
                  "reason": "Reason for " + k} for k in reversed(aliases)}
    response = reply(json.dumps({"decisions": values}))
    base = replay_mapping(case, "baseline", response)
    direct = replay_mapping(case, "candidate", response)
    assert base["request_sha256"] != direct["request_sha256"]
    for result in (base, direct):
        mapped = result["mapped_entries"]
        assert set(mapped) == {"a", "b", "c"}
        assert mapped["a"]["comparative_review"]["reason"] == "Reason for d01"
        assert mapped["b"]["comparative_review"]["choice"] == "original"
        assert mapped["c"]["comparative_review"]["atomic_verdict_id"] == atomic
        assert mapped["c"]["passage_review"]["target_ids"] == ["c", "d"]
        assert mapped["c"]["comparison_request_sha256"] == result["request_sha256"]

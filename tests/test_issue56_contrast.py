from copy import deepcopy
import json

import pytest

from scripts.evaluate_issue56_contrast import (
    append_system, diverse, parse_proposal, new_comparison, parse_new, call,
)

GROUPS = {"g01": ["u1", "u2"], "g02": ["u3"]}
REQ = {"messages": [{"role": "system", "content": "frozen"},
                    {"role": "user", "content": json.dumps({
                        "recording_context": {"dialogue": []},
                        "target_utterances": [{"utterance_id": u} for u in ("u1","u2","u3")]})}],
       "schema": {"properties": {"reviews": {}}, "required": ["reviews"]}, "budget": 2048}


def reply(value):
    return {"choices": [{"finish_reason": "stop",
                         "message": {"content": json.dumps(value)}}]}


def proposal():
    return {"reviews": [{"utterance_id": u, "corrected_text": u}
                        for u in ("u1", "u2", "u3")],
            "alternatives": [{"owner": "g01", "distinction": "role",
                              "members": [{"utterance_id": "u1", "text": "different"},
                                          {"utterance_id": "u2", "text": "u2"}]}]}


def test_only_declared_treatment_changes():
    before = deepcopy(REQ)
    modified = diverse(REQ, GROUPS)
    assert REQ == before
    assert modified["messages"][1] == REQ["messages"][1]
    assert modified["schema"]["properties"]["reviews"] == REQ["schema"]["properties"]["reviews"]
    assert append_system(REQ, " contrast")["schema"] == REQ["schema"]


@pytest.mark.parametrize("mutation", ["partial", "reverse", "duplicate", "foreign", "identical"])
def test_alternative_fails_closed(mutation):
    value = proposal()
    alt = value["alternatives"][0]
    if mutation == "partial":
        alt["members"].pop()
    elif mutation == "reverse":
        alt["members"].reverse()
    elif mutation == "duplicate":
        value["alternatives"].append(deepcopy(alt))
    elif mutation == "foreign":
        alt["members"][0]["utterance_id"] = "u3"
    else:
        alt["members"][0]["text"] = "u1"
    with pytest.raises(ValueError):
        parse_proposal(reply(value), GROUPS, True)


def test_abstention_and_full_allocation():
    value = proposal()
    parsed = parse_proposal(reply(value), GROUPS, True)
    assert parsed["alternatives"] == {"g01": ["different", "u2"]}
    value["alternatives"] = []
    assert not parse_proposal(reply(value), GROUPS, True)["alternatives"]


def test_new_set_exact_options_and_supplement_exclusion():
    batch = {"proposal": REQ, "groups": GROUPS, "primary": {"u1": "P1", "u2": "P2", "u3": "P3"},
             "supplement_targets": ["u3"]}
    req = new_comparison(batch, parse_proposal(reply(proposal()), GROUPS, True))
    data = json.loads(req["messages"][1]["content"])
    blocks = data["experimental_ordered_passage"]
    assert blocks[0]["options"]["alternative"] == ["different", "u2"]
    assert blocks[1]["context_only"] is True
    assert "target_utterances" not in data
    result = {"decisions": {"g01": {"choice": "alternative", "reason": "test"}}}
    assert parse_new(reply(result), req) == result["decisions"]
    result["decisions"]["g01"]["choice"] = "invented"
    with pytest.raises(ValueError):
        parse_new(reply(result), req)


def test_no_repeat_on_ambiguous_start(tmp_path):
    from scripts.evaluate_issue56_contrast import put, encoded, sha
    put(tmp_path / "x.started.json", {"request_sha256": sha(encoded(REQ)), "request": REQ})
    assert call(None, tmp_path, "x", REQ, None) is None


def test_transport_failure_receipt_prevents_replay(tmp_path):
    class Broken:
        def complete(self, **kwargs):
            raise RuntimeError("private error")
    with pytest.raises(RuntimeError):
        call(Broken(), tmp_path, "x", REQ, None)
    assert call(None, tmp_path, "x", REQ, None) is None
    assert "private error" not in (tmp_path / "x.json").read_text()

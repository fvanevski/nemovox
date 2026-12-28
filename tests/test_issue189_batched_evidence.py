"""#189 B2 / #186 C2: one evidence request decides several complete allocations."""
from copy import deepcopy
import json

import httpx
import pytest

from nvidia_transcribe import connected_units
from nvidia_transcribe import translation_review as tr
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_execution import evidence_decision_groups
from nvidia_transcribe.review_projection import replay_comparisons
from test_recording_review import (Model, Provider, config, evidence_request, exhausted, reply, row, run,
                                   structured_term)


def fixture_rows():
    """One connected pair and two independent rows, all nominating evidence."""
    rows = [row(0, "拿", "Take", start=1, end=2), row(1, "那个", "that.", start=2.1, end=3),
            row(2, "好了。", "All right.", speaker="B", start=10, end=11),
            row(3, "走吧。", "Let us go.", speaker="C", start=20, end=21)]
    for group in connected_units.nominate(rows):
        record = {**connected_units.request_record(group, []), "joint_mt": "Take that.", "joint_input_tokens": 8}
        for r in group:
            r["translation_unit_candidate"] = deepcopy(record)
    assert connected_units.groups(rows) == [[0, 1], [2], [3]]
    return rows, [r["id"] for r in rows]


class Evidence(Model):
    """Record evidence calls; *defect(uid, attempt)* overrides one returned row."""

    def __init__(self, defect=lambda uid, attempt: {}, reply_override=None):
        super().__init__(self.initial_or_refined)
        self.defect = defect
        self.override = reply_override
        self.evidence = []

    def initial_or_refined(self, t, p):
        uid = t["utterance_id"]
        if "supplementary_observations" in p:
            return {"corrected_text": "Refined " + uid, **self.defect(uid, len(self.evidence))}
        return {"corrected_text": "Proposed " + uid, "evidence_request": evidence_request(uid)}

    def complete(self, *, messages, **kw):
        payload = json.loads(messages[-1]["content"])
        if "supplementary_observations" in payload and "target_utterances" in payload:
            self.evidence.append({"payload": payload, "kw": kw, "system": messages[0]["content"]})
            if self.override is not None:
                value = self.override(len(self.evidence), payload)
                if isinstance(value, Exception):
                    raise value
                if value is not None:
                    self.calls.append(payload)
                    return value
        return super().complete(messages=messages, **kw)


def review(tmp_path, model, provider=None, **kw):
    rows, ids = fixture_rows()
    out, report = run(rows, model, evidence_provider=provider or Provider(),
                      cfg=config(max_evidence_requests_per_batch=4, **kw), checkpoint_path=tmp_path / "cp.json")
    return ids, out, report


def silent():
    return Model(lambda *_: pytest.fail("completed evidence regenerated"))


def test_one_call_decides_every_eligible_group_and_replays(tmp_path):
    model = Evidence()
    (a, b, c, d), out, report = review(tmp_path, model)
    call, = model.evidence
    assert report["status"] == "completed"
    assert call["payload"]["decision_groups"] == [[a, b], [c], [d]]
    assert [x["target_id"] for x in call["payload"]["supplementary_observations"]] == [a, b, c, d]
    assert [r["translated_text"] for r in out] == ["Refined " + uid for uid in (a, b, c, d)]
    assert len({r["translation_review_supplement_request_sha256"] for r in out}) == 1
    contract = {"utterances": out, "translation_review": report, "source_language": "zh"}
    doc = json.loads((tmp_path / "cp.json").read_text())
    assert replay_comparisons(contract, doc)["decision_count"] == 3
    _, again, summary = review(tmp_path, silent())
    assert again == out and summary["api_calls"] == 0


def test_only_the_defective_allocation_is_retried(tmp_path):
    model = Evidence(lambda uid, attempt: {"caption_evidence_ids": ["foreign"]}
                     if uid.endswith("00001") and attempt == 1 else {})
    (a, b, c, d), out, report = review(tmp_path, model)
    assert report["status"] == "completed"
    # The connected pair fails whole although only its second row is defective.
    assert [x["payload"]["decision_groups"] for x in model.evidence] == [[[a, b], [c], [d]], [[a, b]]]
    refs = [r["translation_review_supplement_request_sha256"] for r in out]
    assert refs[0] == refs[1] != refs[2] == refs[3]
    assert "The previous response" in model.evidence[1]["system"]
    assert report["review_execution"]["evidence_proposal_recovery_requests"] == 1


def test_persistent_defect_defers_one_allocation_and_resume_asks_only_for_it(tmp_path):
    model = Evidence(lambda uid, attempt: {"corrected_text": " "} if uid.endswith("00002") else {})
    (a, b, c, d), out, report = review(tmp_path, model)
    assert report["status"] == "completed_with_deferred_evidence"
    assert [e["target_id"] for e in report["supplementary_proposal_errors"]] == [c]
    assert out[2]["translated_text"] == "All right."
    assert [out[i]["translated_text"] for i in (0, 1, 3)] == ["Refined " + uid for uid in (a, b, d)]
    provider, resumed = Provider(), Evidence()
    _, final, report = review(tmp_path, resumed, provider)
    assert report["status"] == "completed" and provider.requests == []
    assert [x["payload"]["decision_groups"] for x in resumed.evidence] == [[[c]]]
    assert final[2]["translated_text"] == "Refined " + c


def bad_reply(kind, payload):
    if kind == "exhausted":
        return exhausted()
    value = {"corrected_text": "X", "reason": "r", "discourse_terms": [], "caption_evidence_ids": []}
    keys = list(payload["response_keys"])
    if kind == "missing":
        return reply({"reviews": {k: value for k in keys[1:]}})
    text = ('{"reviews":{' + ",".join(json.dumps(k) + ":" + json.dumps(value) for k in [*keys, keys[0]]) + "}}")
    result = reply({})
    result["choices"][0]["message"]["content"] = text if kind == "duplicate" else "{"
    return result


@pytest.mark.parametrize("kind", ["exhausted", "missing", "duplicate", "invalid_json"])
def test_untrustworthy_envelope_admits_nothing_and_isolates_groups(tmp_path, kind):
    model = Evidence(reply_override=lambda n, p: bad_reply(kind, p) if n == 1 else None)
    (a, b, c, d), out, report = review(tmp_path, model)
    assert report["status"] == "completed"
    assert [x["payload"]["decision_groups"] for x in model.evidence] == [
        [[a, b], [c], [d]], [[a, b]], [[c]], [[d]]]
    assert all(r["translated_text"].startswith("Refined") for r in out)


def test_transport_failure_defers_the_call_without_replay_then_resumes(tmp_path):
    model = Evidence(reply_override=lambda n, p: httpx.ReadTimeout("lost"))
    (a, b, c, d), out, report = review(tmp_path, model)
    assert len(model.evidence) == 1
    assert report["status"] == "completed_with_deferred_evidence"
    assert {e["reason"] for e in report["supplementary_proposal_errors"]} == {"retryable_supplement_transport"}
    provider, resumed = Provider(), Evidence()
    _, _, report = review(tmp_path, resumed, provider)
    assert report["status"] == "completed" and provider.requests == [] and len(resumed.evidence) == 1


def test_crash_during_recovery_keeps_admitted_neighbours(tmp_path):
    class Crash(Evidence):
        def complete(self, **kw):
            if len(self.evidence) == 1 and "The previous response" in kw["messages"][0]["content"]:
                raise KeyboardInterrupt
            return super().complete(**kw)
    with pytest.raises(KeyboardInterrupt):
        review(tmp_path, Crash(lambda uid, n: {"caption_evidence_ids": ["foreign"]}
                               if uid.endswith("00003") else {}))
    provider, resumed = Provider(), Evidence()
    (a, b, c, d), _, report = review(tmp_path, resumed, provider)
    assert report["status"] == "completed" and provider.requests == []
    assert [x["payload"]["decision_groups"] for x in resumed.evidence] == [[[d]]]


def test_defective_term_does_not_cost_an_evidence_retry(tmp_path):
    def defect(uid, attempt):
        if not uid.endswith("00002"):
            return {}
        return {"discourse_terms": [structured_term("好", "Refined", uid, sense="x" * 301)]}
    model = Evidence(defect)
    (a, b, c, d), out, report = review(tmp_path, model)
    assert report["status"] == "completed" and len(model.evidence) == 1
    assessed = {x["target_id"]: x for x in report["discourse_assessments"]}
    assert assessed[c]["withdrawn"] == [{"index": 0, "reason": "invalid_or_overlong_sense"}]
    assert "withdrawn" not in assessed[a]


def test_batched_controls_reach_the_wire(tmp_path):
    model = Evidence()
    review(tmp_path, model)
    kw = model.evidence[0]["kw"]
    expected = tr._proposal_controls(config(max_evidence_requests_per_batch=4))
    assert (kw["max_tokens"], kw["thinking_budget"]) == (expected.max_tokens, expected.thinking_budget)


@pytest.mark.parametrize("change", ["merge", "drop", "reorder"])
def test_rehashed_decision_groups_are_rejected(tmp_path, change):
    (a, b, c, d), out, report = review(tmp_path, Evidence())
    path = tmp_path / "cp.json"
    doc = json.loads(path.read_text())
    wrapped, = doc["records"].values()
    record = wrapped["record"]
    ref = record["entries"][a]["supplement_request_sha256"]
    request = record["requests"].pop(ref)
    payload = json.loads(request["messages"][-1]["content"])
    payload["decision_groups"] = {"merge": [[a, b, c], [d]], "drop": [[a, b], [c]],
                                  "reorder": [[c], [a, b], [d]]}[change]
    request["messages"][-1]["content"] = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    new = digest(request)
    record["requests"][new] = request
    for uid, r in zip((a, b, c, d), out):
        record["entries"][uid]["supplement_request_sha256"] = new
        r["translation_review_supplement_request_sha256"] = new
    wrapped["sha256"] = digest(record)
    path.write_text(json.dumps(doc))
    client = silent()
    _, _, resumed = review(tmp_path, client)
    assert resumed["status"] == "completed_with_errors" and not client.calls
    if change != "merge":  # a merged but complete partition is caught by resume's connected-unit check
        with pytest.raises(ValueError, match="[Ee]vidence decision group"):
            replay_comparisons({"utterances": out, "translation_review": report, "source_language": "zh"}, doc)


def test_decision_groups_require_exact_keyed_partition():
    payload = {"decision_groups": [["a"], ["b"]], "response_keys": {"r01": "a", "r02": "b"},
               "target_utterances": [{"utterance_id": "a"}, {"utterance_id": "b"}]}
    assert evidence_decision_groups(payload) == [["a"], ["b"]]
    for bad in ({"decision_groups": None}, {"decision_groups": [["a"], []]},
                {"decision_groups": [["a", "a"], ["b"]]}, {"response_keys": {"r01": "b", "r02": "a"}}):
        with pytest.raises(ValueError):
            evidence_decision_groups({**payload, **bad})


def test_review_stages_send_their_own_table_entry():
    from nvidia_transcribe.ninfer_messages_client import wire_body
    cfg = tr.TranslationReviewConfig()
    for controls, effort in ((tr._proposal_controls(cfg), "high"), (tr._evidence_controls(cfg), "low"),
                             (tr._comparison_controls(cfg), "high")):
        assert (controls.effort, controls.thinking_budget, controls.max_tokens) == (effort, 16384, 24576)
        body, _ = wire_body([{"role": "user", "content": "x"}], controls.max_tokens, controls.thinking_budget,
                            controls.effort, {"type": "json_schema", "schema": {"type": "object"}}, 0.)
        assert body["thinking"]["budget_tokens"] == 16384 and body["output_config"]["effort"] == effort
    assert tr._effective_comparison(cfg)["thinking_budget"] == 16384

"""Independent production hygiene regressions; no model inference or acquisition."""
import json

import pytest

from nvidia_transcribe import corrective_realization as cr
from nvidia_transcribe import translation_review as tr
from nvidia_transcribe.review_execution import (
    MAX_FINDING_TEXT, MAX_REASON_TEXT, evaluate_findings,
)
from nvidia_transcribe.review_projection import replay_comparisons
from test_issue114_corrective_realization import CorrectiveModel, cfg, fixture_rows
from test_recording_review import reply, run


def finding():
    return {
        "dimension": "meaning", "criterion": "Source relation",
        "source_basis": "Actual source", "materiality": "consequential",
        "original": "deficient", "proposal": "supported",
    }


@pytest.mark.parametrize("size", [1, 1000, 1001, 4000])
def test_diagnostic_reason_bound_is_independent_of_selection(size):
    assert MAX_FINDING_TEXT == 1000 and MAX_REASON_TEXT == 4000
    reason = "r" * size
    gain = finding()
    loss = {**gain, "criterion": "Polarity", "original": "supported", "proposal": "deficient"}
    assert evaluate_findings({"reason": reason, "findings": [gain]})["choice"] == "proposal"
    decision = evaluate_findings({"reason": reason, "findings": [gain, loss]})
    assert decision["choice"] == "original" and decision["reason"] == reason
    # The typed corrective reducer uses the same independent reason bound.
    typed = {"owned_meaning": {
        "original": {"status": "deficient", "basis": "Missing relation"},
        "proposal": {"status": "deficient", "basis": "Changed polarity"},
    }, "findings": [gain, loss], "reason": reason}
    decision = cr.reduce_candidate_assessment(typed, None)
    assert decision["choice"] == "original" and decision["reason"] == reason


@pytest.mark.parametrize("reason", ["", " " * 100, "r" * 4001, None, 123])
def test_invalid_diagnostic_reason_still_rejected(reason):
    with pytest.raises(ValueError, match="invalid_keyed_comparison_value"):
        evaluate_findings({"reason": reason, "findings": [finding()]})


@pytest.mark.parametrize("field", ["criterion", "source_basis"])
def test_structured_finding_bound_preserved(field):
    f = {**finding(), field: "f" * 1000}
    assert evaluate_findings({"reason": "r" * 4000, "findings": [f]})["choice"] == "proposal"
    f[field] += "f"
    with pytest.raises(ValueError, match="invalid_keyed_comparison_finding"):
        evaluate_findings({"reason": "r" * 4000, "findings": [f]})


@pytest.mark.parametrize("role", ["original", "proposal"])
def test_typed_adequacy_basis_bound_preserved(role):
    item = {"owned_meaning": {
        "original": {"status": "deficient", "basis": "a" * 1000},
        "proposal": {"status": "supported", "basis": "b" * 1000},
    }, "findings": [], "reason": "r" * 4000}
    assert cr.reduce_candidate_assessment(item, None)["choice"] == "proposal"
    item["owned_meaning"][role]["basis"] += "x"
    with pytest.raises(ValueError, match="Invalid typed allocation adequacy"):
        cr.reduce_candidate_assessment(item, None)


BAD_TAGS = ["[unintelligible]", "[inaudible]", "[ UNCLEAR ]", "[indistinct]", "[garbled]", "[?]", "[???]"]


def proposal(text, mode, original="Go now."):
    targets = [{"utterance_id": "u", "machine_translation": original}]
    item = {"corrected_text": text, "reason": "Source"}
    if mode == "supplemented":
        item.update(discourse_terms=[], caption_evidence_ids=[])
    aliases = None if mode == "direct" else {"r01": "u"}
    reviews = [{"utterance_id": "u", **item}] if aliases is None else {"r01": item}
    return tr._native_proposals(reply({"reviews": reviews}), targets, aliases,
                                supplemented=mode == "supplemented")


@pytest.mark.parametrize("mode", ["direct", "keyed", "supplemented"])
@pytest.mark.parametrize("tag", BAD_TAGS)
def test_changed_proposals_withdraw_narrow_tags(mode, tag):
    withdrawn = proposal("Go " + tag, mode)["u"]
    assert withdrawn["changed"] is False and withdrawn["corrected_text"] == "Go now."
    assert withdrawn["withdrawn_proposal"] == {"text": "Go " + tag, "reason": "non_diegetic_tag"}
    assert proposal("Go " + tag, mode, original="Go " + tag)["u"]["changed"] is False
    assert proposal("Go [west] now.", mode)["u"]["changed"] is True


@pytest.mark.parametrize("tag", BAD_TAGS)
def test_complete_repair_rejects_narrow_tags(tag):
    base = {"ordered_passage": [{"key": "d01", "constituents": [
        {"utterance_id": "a", "source_text": "走吧。"}]}]}
    msgs, _ = cr._repair_projection(base, ["a"])
    payload = json.loads(msgs[-1]["content"])
    with pytest.raises(ValueError, match="Non-diegetic tag"):
        cr._parse_repair(reply({"result": {"allocation": {"r01": "Go " + tag}}}), payload)
    assert cr._parse_repair(reply({"result": {"allocation": {"r01": "Go [west]."}}}), payload)[0] == ["Go [west]."]
    assert cr._parse_repair(reply({"result": None}), payload) is None


class TaggedRepairModel(CorrectiveModel):
    def complete_without_recovery(self, **kwargs):
        response = super().complete_without_recovery(**kwargs)
        payload = json.loads(kwargs["messages"][-1]["content"])
        if "allocation_keys" in payload and self.generations == 1:
            return reply({"result": {"allocation": {k: "Go [inaudible]."
                for k in payload["allocation_keys"]}}})
        return response


def test_invalid_repair_retains_incumbent_and_replays_without_new_call(tmp_path):
    rows = fixture_rows()
    cp = tmp_path / "review.json"
    model = TaggedRepairModel()
    out, report = run(rows, model, cfg=cfg(), checkpoint_path=cp)
    assert report["status"] == "completed"
    assert model.generations == 2 and report["corrective_realization"]["calls_this_invocation"] == 3
    assert out[0]["translated_text"] == rows[0]["machine_translated_text"]
    assert out[1]["translated_text"] == "Faithful complete 0"
    assert report["corrective_realization"]["receipts"][0]["continuity_fallback"]
    assert report["corrective_realization"]["receipts"][1]["status"] == "repair_admitted"
    assert [(r["source_text"], r["machine_translated_text"]) for r in out] == [
        (r["source_text"], r["machine_translated_text"]) for r in rows]
    checkpoint = json.loads(cp.read_text())
    rejected = [
        entry["result"]["generation"]
        for wrap in checkpoint["records"].values()
        for entry in wrap["record"].get("corrective_realization", {}).values()
    ]
    assert sum(x.get("status") == "settled_invalid" for x in rejected) == 1
    delivery = {"utterances": out, "translation_review": report, "source_language": "zh"}
    assert replay_comparisons(delivery, checkpoint)["decision_count"] == 2
    again = TaggedRepairModel()
    resumed, summary = run(rows, again, cfg=cfg(), checkpoint_path=cp)
    assert resumed == out and summary["api_calls"] == 0 and not again.calls


def test_new_native_policy_still_requires_measured_reconciliation():
    # A validation-policy bump must not accidentally bypass the v7/v8 replay
    # guard for measured physical output or treat it as historical untyped data.
    row = {"id": "a", "translation_review_status": "corrected",
           "translation_comparative_review": {"selection_authority": "measured_physical"}}
    contract = {"utterances": [row], "translation_review": {
        "native_semantic_policy": tr._NATIVE_PROMPT_VERSION}}
    with pytest.raises(ValueError, match="Missing or unexpected final physical reconciliation"):
        replay_comparisons(contract, {"schema": "native-review-progress/v6", "records": {}})


NOTES = ["[non-dialogue: fan-subbers' resource-group watermark]", "[number string, likely watermark]",
         " 【background chatter】 ", "[Music]"]


@pytest.mark.parametrize("mode", ["direct", "keyed", "supplemented"])
@pytest.mark.parametrize("note", NOTES)
def test_changed_proposals_withdraw_whole_bracketed_notes(mode, note):
    withdrawn = proposal(note, mode, original="CH Resource Group")["u"]
    assert withdrawn["changed"] is False and withdrawn["corrected_text"] == "CH Resource Group"
    assert withdrawn["withdrawn_proposal"] == {"text": note, "reason": "annotation_only"}
    # An unchanged primary note stays primary-owned; bracketed words inside speech stay legal.
    assert proposal(note, mode, original=note)["u"]["changed"] is False
    for speech in ("[Sighs] Fine, go.", "Go [west] now.", "The [old] gate opens [again]."):
        assert proposal(speech, mode, original="CH Resource Group")["u"]["changed"] is True


@pytest.mark.parametrize("note", NOTES)
def test_complete_repair_rejects_whole_bracketed_notes(note):
    base = {"ordered_passage": [{"key": "d01", "constituents": [
        {"utterance_id": "a", "source_text": "走吧。"}]}]}
    msgs, _ = cr._repair_projection(base, ["a"])
    payload = json.loads(msgs[-1]["content"])
    with pytest.raises(ValueError, match="Non-diegetic tag"):
        cr._parse_repair(reply({"result": {"allocation": {"r01": note}}}), payload)


def test_bracketed_note_is_withdrawn_without_losing_the_batch(tmp_path):
    from test_recording_review import Model, config, row
    rows = [row(0, "CH资源群", "CH Resource Group"), row(1, "明皇来了。", "Emperor comes.")]
    def propose(t, p):
        return {"corrected_text": "[non-dialogue: watermark]" if t["utterance_id"] == rows[0]["id"]
                else "The Ming Emperor is here."}
    cp = tmp_path / "review.json"
    model = Model(propose)
    out, report = run(rows, model, cfg=config(), checkpoint_path=cp)
    assert report["status"] == "completed" and not report.get("errors")
    assert out[0]["translated_text"] == "CH Resource Group"
    assert out[1]["translated_text"] == "The Ming Emperor is here."
    again = Model(propose)
    resumed, summary = run(rows, again, cfg=config(), checkpoint_path=cp)
    assert resumed == out and summary["api_calls"] == 0 and not again.calls


@pytest.mark.parametrize("mode", ["direct", "keyed", "supplemented"])
def test_a_tagged_proposal_leaves_the_batch_admissible(mode):
    targets = [{"utterance_id": u, "machine_translation": mt} for u, mt in (("a", "Go now."), ("b", "Stay."))]
    tagged = {"corrected_text": "Go [inaudible].", "reason": "x"}
    valid = {"corrected_text": "Stay here.", "reason": "y"}
    if mode == "supplemented":
        for item in (tagged, valid):
            item.update(discourse_terms=[], caption_evidence_ids=[])
    aliases = None if mode == "direct" else {"r01": "a", "r02": "b"}
    reviews = ([{"utterance_id": "a", **tagged}, {"utterance_id": "b", **valid}] if aliases is None
               else {"r01": tagged, "r02": valid})
    out = tr._native_proposals(reply({"reviews": reviews}), targets, aliases, supplemented=mode == "supplemented")
    assert out["a"]["changed"] is False and out["a"]["withdrawn_proposal"]["reason"] == "non_diegetic_tag"
    assert out["b"]["changed"] is True and out["b"]["corrected_text"] == "Stay here."
    assert "withdrawn_proposal" not in out["b"]

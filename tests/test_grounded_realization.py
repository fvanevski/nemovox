"""Controlled regressions; no model services or live calls."""
from copy import deepcopy
import json

import pytest

from nvidia_transcribe import grounded_realization as g, realization_investigation as m
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_execution import keyed_schema
from nvidia_transcribe.semantic_context import text_digest


def reply(body, reason="stop"):
    return {"choices": [{"finish_reason": reason, "message": {"content": json.dumps(body)}}]}


def fixture(two=False):
    rows = [{"utterance_id": "a", "source_text": "Si Paul ne vient pas,", "speaker": "s",
             "start": 1, "end": 2, "machine_translation": "If Paul comes,",
             "proposed_translation": "If Paul does not come,"}]
    if two:
        rows.append({"utterance_id": "b", "source_text": "Léa partira.", "speaker": "s",
                     "start": 2, "end": 3, "machine_translation": "Léa will leave.",
                     "proposed_translation": "Marc will leave."})
    owner = "passage:" + text_digest(json.dumps(["a", "b"])) if two else "a"
    aliases, schema = keyed_schema([owner], preferred=True)
    payload = {"source_language": "fr", "ordered_passage": [{"key": "d01", "atomic": two, "constituents": rows}],
               "supplementary_observations": [], "caption_alternatives": []}
    record = {"stage": "comparison", "messages": [{"role": "system", "content": "test"},
                {"role": "user", "content": json.dumps(payload)}], "schema": schema,
                "response": [], "diagnostics": {}, "transport_error": None}
    case = {"id": "S01", "kind": "synthetic", "record": record, "record_sha256": digest(record),
            "owner_key": "d01", "fixed_selector": True, "early_ablation": False,
            "origin": {"authored_test_only": True}}
    return case


def veto(which, refs=("a",)):
    return {"candidate": which, "kind": "material_source_contradiction", "basis": "material mismatch",
            "source_ids": list(refs)}


def preference(choice, vetoes=(), fallbacks=()):
    return reply({"decisions": {"d01": {"preferred": choice, "vetoes": list(vetoes),
                                        "fallbacks": list(fallbacks)}}})


def test_projection_bound_available_literal_not_source_truth():
    row = {"utterance_id": "a", "source_text": "text", "start": 1, "end": 2}
    cap = {"caption_id": "c", "literal_text": "fragment", "uncertainty": "partial",
           "frame_ids": ["f"], "related_occurrence_ids": ["a"], "source_language_match": True,
           "text_kind": "dialogue_caption"}
    obs = {"kind": "visual", "status": "observed", "visible_text": [cap], "frames": [{"id": "f", "requested_seek_s": 1.5}]}
    payload = {"target_utterances": [row], "supplementary_observations": [obs],
               "caption_literal_alternatives": {"a": [{"caption_id": "c", "literal_text": "fragment", "uncertainty": "partial"}]}}
    messages = [{"role": "system", "content": "control"}, {"role": "user", "content": json.dumps(payload)}]
    conditioned = g.condition(messages)
    assert g.condition(conditioned) == conditioned
    assert g.project(payload)[0]["alternatives"][0]["authority"] == "associated_literal_not_complete_spoken_occurrence"
    g.validate_projection(conditioned, True)
    assert g.FIELD not in json.loads(messages[-1]["content"])
    with pytest.raises(ValueError):
        g.validate_projection(conditioned, False)
    for change in ("foreign", "literal", "absence"):
        bad = deepcopy(payload)
        if change == "foreign":
            bad["caption_literal_alternatives"] = {"b": []}
        elif change == "literal":
            bad["caption_literal_alternatives"]["a"][0]["literal_text"] = "invented"
        else:
            bad["supplementary_observations"][0]["caption_absent_frame_ids"] = ["f"]
        with pytest.raises(ValueError):
            g.project(bad)


def test_early_mt_is_bound_fallible_and_no_claim_about_omitted_content():
    row = {"utterance_id": "a", "source_text": "Si Paul vient", "speaker": "s", "start": 1, "end": 2}
    alt = {"candidate_id": "c", "literal": "Si Paul part", "status": "advisory_literal_not_complete_occurrence",
           "source_truth_accepted": False, "points": [{"literal": "Si Paul part", "frame_sha256": "a"*64,
           "observation_sha256": "b"*64, "caption_id": "caption", "seek_s": 1.5}]}
    ev = {"schema": "nemovox-source-caption-row/v1", "owner": "a", "interval": [1, 2],
          "speaker": "s", "source_text_sha256": digest(row["source_text"]), "alternatives": [alt]}
    ev["sha256"] = digest(ev)
    mt = {"schema": "nemovox-source-caption-mt/v1", "owner": "a", "source_evidence_sha256": ev["sha256"],
          "candidate_id": "c", "literal": alt["literal"], "english": "Paul left.",
          "state": "succeeded", "mt_receipt_sha256": "c"*64}
    row.update(source_caption_evidence=ev, source_caption_mt=[mt])
    data = {"target_utterances": [row]}
    item = g.project(data)[0]["alternatives"][0]
    assert item["literal"] == "Si Paul part" and item["advisory_mt"]["english"] == "Paul left."
    assert item["advisory_mt"]["authority"] == "fallible_translation_of_same_literal"
    bad = deepcopy(data)
    bad["target_utterances"][0]["source_caption_mt"][0]["owner"] = "b"
    with pytest.raises(ValueError):
        g.project(bad)


def test_atomic_generation_rejects_partial_foreign_or_wrong_language():
    payload, owner, schema = m.case_payload(fixture(True))
    req, aliases = m.generation_request(payload, treatment=True)
    assert list(aliases.values()) == ["a", "b"]
    assert "proposed_translation" not in req["messages"][-1]["content"]
    for body in ({"r01": "If Paul does not come,"},
                 {"r01": "If Paul does not come,", "r02": " ", "other": "unknown"},
                 {"r01": "如果保罗不来。", "r02": "Léa will leave."}):
        with pytest.raises(ValueError):
            m.admit_allocation(reply({"allocations": body}), aliases, "zh")
    assert not g.obvious_non_english("Meet 張三 at the gate.", "zh")
    assert not g.obvious_non_english("張三", "zh")
    with pytest.raises(ValueError):
        m.admit_allocation(reply({"allocations": {"r01": "A", "r02": "B"}}, "length"), aliases, "fr")


@pytest.mark.parametrize("choice,vetoes,falls,eligible", [
    ("none", [veto("original"), veto("proposal")], [], True),
    ("none", [], [], False),
    ("none", [veto("original")], [], False),
    ("none", [veto("original"), veto("proposal", ("other",))], [], False),
    ("proposal", [veto("original"), veto("proposal")], [], False),
    ("none", [veto("original"), veto("proposal")], ["proposal"], False),
])
def test_repair_trigger(choice, vetoes, falls, eligible):
    payload, owner, schema = m.case_payload(fixture())
    request = m.comparison_request(payload, owner, schema, treatment=True)
    result = m.admit_preference(preference(choice, vetoes, falls), request)
    assert m.eligible_repair(result) is eligible


def test_repair_two_calls_and_zero_call_replay(tmp_path):
    case = fixture(True)
    primary = ["If Paul comes,", "Léa will leave."]
    previous = ["If Paul does not come,", "Marc will leave."]
    calls = []
    def model(**kw):
        data = json.loads(kw["messages"][-1]["content"])
        calls.append(data)
        if "allocation_keys" in data:
            text = ["If Paul does not come,", "Léa will leave."] if "prior_vetoed_allocations" in data else previous
            return reply({"allocations": dict(zip(data["allocation_keys"], text, strict=True))})
        if "prior_vetoed_allocations" in data:
            return preference("proposal", [veto("original")])
        return preference("none", [veto("original"), veto("proposal")])
    result = m.evaluate_case(case, m.ReceiptStore(tmp_path, model), 1)
    assert result["repair"]["status"] == "diagnostic_admitted"
    assert len(calls) == 8
    assert result["production_admission"] is False
    assert result["repair"]["prior_disposition"]["preferred"] == "none"
    assert result["repair"]["diagnostic_selected"] == [{"id": "a", "english": "If Paul does not come,"},
                                                       {"id": "b", "english": "Léa will leave."}]
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert m.evaluate_case(case, m.ReceiptStore(tmp_path), 1) == result
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize("mode", ["same", "invalid", "unresolved", "vetoed", "fallback"])
def test_failed_repair_preserves_primary_without_retry(tmp_path, mode):
    case = fixture(True)
    calls = []
    def model(**kw):
        data = json.loads(kw["messages"][-1]["content"])
        calls.append(data)
        if "allocation_keys" in data:
            if "prior_vetoed_allocations" in data:
                if mode == "invalid":
                    return reply({"allocations": {"r01": "partial"}})
                if mode != "same":
                    return reply({"allocations": {"r01": "Unless Paul comes,", "r02": "Léa will leave."}})
            return reply({"allocations": {"r01": "If Paul does not come,", "r02": "Marc will leave."}})
        if "prior_vetoed_allocations" in data:
            if mode == "vetoed":
                return preference("proposal", [veto("proposal")])
            if mode == "fallback":
                return preference("proposal", fallbacks=["original"])
            return preference("none")
        return preference("none", [veto("original"), veto("proposal")])
    result = m.evaluate_case(case, m.ReceiptStore(tmp_path, model), 1)
    assert result["repair"]["status"] != "diagnostic_admitted"
    assert result["repair"]["diagnostic_selected"] == result["primary"]
    assert len(calls) == (7 if mode in ("same", "invalid") else 8)
    assert m.evaluate_case(case, m.ReceiptStore(tmp_path), 1) == result


def test_unknown_terminal_blocks_every_replay_and_changed_request(tmp_path):
    payload, _, _ = m.case_payload(fixture())
    request, _ = m.generation_request(payload, treatment=True)
    calls = []
    def broken(**kw):
        calls.append(kw)
        raise RuntimeError("unknown")
    with pytest.raises(RuntimeError, match="unknown"):
        m.ReceiptStore(tmp_path, broken).call("x", request)
    with pytest.raises(m.UnknownAttempt):
        m.ReceiptStore(tmp_path, broken).call("x", request)
    assert len(calls) == 1
    with pytest.raises(m.UnknownAttempt):
        m.ReceiptStore(tmp_path).call("missing", request)
    terminal = m.ReceiptStore(tmp_path, lambda **kw: reply({"allocations": {"r01": "A"}}))
    terminal.call("y", request)
    other = deepcopy(request)
    other["messages"][0]["content"] += " changed"
    with pytest.raises(m.UnknownAttempt):
        m.ReceiptStore(tmp_path, broken).call("y", other)
    assert len(calls) == 1


def test_zero_repair_budget_does_not_invoke_model_for_repair(tmp_path):
    case = fixture(True)
    calls = []
    def model(**kw):
        data = json.loads(kw["messages"][-1]["content"])
        calls.append(data)
        if "allocation_keys" in data:
            return reply({"allocations": {"r01": "If Paul does not come,", "r02": "Marc will leave."}})
        return preference("none", [veto("original"), veto("proposal")])
    result = m.evaluate_case(case, m.ReceiptStore(tmp_path, model), 0)
    assert result["repair"]["eligible"] and not result["repair"]["attempted"]
    assert result["repair"]["status"] == "budget_deferred" and len(calls) == 6
    assert result["repair"]["diagnostic_selected"] == result["primary"]


def test_cosmetic_duplicate_not_a_new_repair_and_wrong_script_not_admitted():
    primary = [{"id": "a", "english": "Open the door."}]
    proposal = [{"id": "a", "english": "Close the door."}]
    assert not m._new_allocation([{"id": "a", "english": "OPEN the door!"}], primary, proposal)
    bad = [{"id": "a", "english": "千万不要打开那扇门。"}]
    selected = m._selection({"selection_status": "admitted", "choice": "proposal"}, primary, bad, "zh")
    assert selected == {"status": "unresolved_preserved_primary", "selected": primary,
                        "guard": "obvious_non_english_script"}


def test_terminal_retained_before_post_dispatch_adjudication(tmp_path):
    payload, _, _ = m.case_payload(fixture())
    request, _ = m.generation_request(payload, treatment=True)
    answer = reply({"allocations": {"r01": "Unless Paul comes,"}})
    def failed_observation(response):
        assert response == answer
        raise ValueError("cost or identity guard")
    with pytest.raises(ValueError, match="cost or identity guard"):
        m.ReceiptStore(tmp_path, lambda **kw: answer, failed_observation).call("x", request)
    assert (tmp_path / "x.terminal.json").is_file()
    # A terminal response is recoverable, not evidence of campaign acceptance.
    assert m.ReceiptStore(tmp_path).call("x", request) == answer

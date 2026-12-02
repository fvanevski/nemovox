"""Source-semantic diagnostic contracts: no production behavior changes."""
from copy import deepcopy
import hashlib
import json
import pytest

from scripts import qualify_source_semantics as qa, source_semantic_contract as sc
from nvidia_transcribe.recording_context import digest, encode
from nvidia_transcribe import review_execution as ex


@pytest.fixture
def cases():
    return qa.novel_cases()[0]


def source_records(case):
    dialogue = {r[0]: r[4] for r in sc.source_payload(case)["source_dialogue"]["dialogue"]}
    return {key: {"claims": [{"dimension": "other", "reading": "Diagnostic fixture reading.",
              "status": "unresolved", "citations": [{"id": o["target_ids"][0],
              "quote": dialogue[o["target_ids"][0]]}]}], "prior_links": []}
            for key, o in case["owners"].items()}


def reply(value, finish="stop"):
    return {"choices": [{"finish_reason": finish, "message": {"role": "assistant",
                  "content": encode(value)}}]}


def decision_values(case, choices, *, assessed=True):
    result = {}
    for key, owner in case["owners"].items():
        choice = choices.get(key, owner["primary"])
        primary = owner["options"][owner["primary"]]
        selected = owner["options"][choice]
        d = {"choice": choice, "reason": "Fixture selection."}
        if assessed:
            d["members"] = {row["id"]: {"label": "gain" if row != old else "preserved",
                                        "reason": "Fixture member."}
                            for row, old in zip(selected, primary, strict=True)}
            d["relationship"] = {"label": "preserved", "reason": "Fixture relationship."}
        result[key] = d
    return result


def test_source_blind_whitelist_and_separate_primary_visible(cases):
    for case in cases:
        sc.validate_case(case)
        blind = sc.source_request(case)
        visible = sc.source_request(case, primary_visible=True)
        a = json.loads(blind["messages"][-1]["content"])
        b = json.loads(visible["messages"][-1]["content"])
        assert a["source_dialogue"]["columns"] == ["id", "speaker", "start", "end", "source"]
        assert b["source_dialogue"]["columns"][-1] == "provisional_english"
        assert a["source_dialogue"]["dialogue"] == [r[:-1] for r in b["source_dialogue"]["dialogue"]]
        assert a["eligible_prior_ids"] == list(case["prior"])
        assert set(a) == {"source_language", "source_dialogue", "owners", "eligible_prior_ids"}
        for anchor in case["prior"].values():
            assert anchor["selected"] not in blind["messages"][-1]["content"]
            assert anchor["selected"] not in visible["messages"][-1]["content"]
        assert blind["schema"] == visible["schema"]


def test_exact_allocation_options_and_binary_ablation(cases):
    case = cases[0]
    request = sc.compare_request(case, assessed=True)
    p = json.loads(request["messages"][-1]["content"])
    assert all("machine_translation" not in r and "proposed_translation" not in r
               for b in p["ordered_passage"] if "key" in b for r in b["constituents"])
    choices = p["diagnostic_options"]["d01"]["allocations"]
    assert [v["choice"] for v in choices] == ["00", "01", "10", "11"]
    assert choices[1]["members"] == [choices[0]["members"][0], choices[3]["members"][1]]
    assert choices[2]["members"] == [choices[3]["members"][0], choices[0]["members"][1]]
    binary = sc.compare_request(case, assessed=True, binary_only=True)
    b = json.loads(binary["messages"][-1]["content"])
    assert b["diagnostic_options"]["d01"]["allocations"] == [choices[0], choices[3]]
    assert b["diagnostic_options"]["d02"] == p["diagnostic_options"]["d02"]
    reversed_req = sc.compare_request(case, assessed=True, reverse=True)
    rev = json.loads(reversed_req["messages"][-1]["content"])
    assert rev["diagnostic_options"]["d01"]["allocations"] == list(reversed(choices))
    assert reversed_req["schema"] == request["schema"]
    for req in (request, binary, reversed_req):
        sc.verify_comparison_request(case, req)
        sc.preflight(req["schema"])
    p["diagnostic_options"]["d01"]["allocations"][1]["members"][0]["english"] = "Forged"
    request["messages"][-1]["content"] = encode(p)
    with pytest.raises(ValueError, match="projection mismatch"):
        sc.verify_comparison_request(case, request)


def test_source_claim_and_applicability_citations_are_owned(cases):
    case = cases[0]
    records = source_records(case)
    for key, link in qa.FORCED_LINKS[case["label"]].items():
        records[key]["prior_links"] = [deepcopy(link)]
    sc.verify_records(case, records)
    linked = sc.reveal_prior(case, records)
    assert set(linked) == {"d02", "d03"}
    assert linked["d02"][0]["prior_selected"] == case["prior"]["syn-00"]["selected"]
    assert linked["d03"][0]["authority"] == "fallible_prior_selection_not_independent_source"
    before = sc.compare_request(case, assessed=True, records=records)
    after = sc.compare_request(case, assessed=True, records=records, linked=True)
    a, b = (json.loads(x["messages"][-1]["content"]) for x in (before, after))
    assert b.pop("linked_prior_selections") == linked
    assert a == b and before["schema"] == after["schema"]
    bad = deepcopy(records)
    bad["d01"]["claims"][0]["citations"][0]["quote"] = "Never observed"
    with pytest.raises(ValueError, match="not observed"):
        sc.verify_records(case, bad)
    bad = deepcopy(records)
    bad["d02"]["prior_links"][0]["anchor_id"] = "syn-04"
    with pytest.raises(ValueError, match="Invalid prior applicability"):
        sc.verify_records(case, bad)
    bad = deepcopy(records)
    bad["d01"]["claims"][0]["citations"] = [{"id": "syn-00", "quote": "douille"}]
    with pytest.raises(ValueError, match="owned source"):
        sc.verify_records(case, bad)


def test_structured_veto_and_exact_mixed_selection(cases):
    case = cases[1]
    request = sc.compare_request(case, assessed=True)
    values = decision_values(case, {"d03": "01"})
    result = sc.map_decisions(case, request, reply({"decisions": values}))
    assert result["d03"]["effective_choice"] == "01"
    assert result["d03"]["selected_allocation"] == case["owners"]["d03"]["options"]["01"]
    assert not result["d03"]["production_delivery"]
    values = decision_values(case, {"d03": "11"})
    uid = case["owners"]["d03"]["target_ids"][0]
    values["d03"]["members"][uid]["label"] = "loss"
    result = sc.map_decisions(case, request, reply({"decisions": values}))
    assert result["d03"]["raw"]["choice"] == "11"
    assert result["d03"]["effective_choice"] == "00"
    assert result["d03"]["veto"]
    assert result["d03"]["selected_allocation"] == case["owners"]["d03"]["options"]["00"]
    binary = sc.compare_request(case, assessed=True, binary_only=True)
    with pytest.raises(ValueError, match="categorical"):
        sc.map_decisions(case, binary, reply({"decisions": decision_values(case, {"d03": "01"})}))


def test_schema_value_independence_and_preflight(cases):
    req = sc.compare_request(cases[0], assessed=True, samecall=True)
    props = req["schema"]["properties"]["decisions"]["properties"]
    assert props["d01"] is not props["d02"]
    assert props["d01"]["properties"]["source_reading"] is not props["d02"]["properties"]["source_reading"]
    sc.preflight(req["schema"])
    props["d01"]["required"].append("source_reading")
    assert props["d02"]["required"].count("source_reading") == 1
    with pytest.raises(ValueError, match="required"):
        sc.preflight(req["schema"])


def test_invalid_or_incomplete_response_never_mapped(cases):
    case = cases[0]
    req = sc.compare_request(case)
    vals = decision_values(case, {}, assessed=False)
    with pytest.raises(ValueError, match="Incomplete"):
        sc.map_decisions(case, req, reply({"decisions": vals}, finish="length"))
    del vals["d02"]
    with pytest.raises(ValueError, match="Unexpected response fields"):
        sc.map_decisions(case, req, reply({"decisions": vals}))
    forged = deepcopy(case)
    forged["owners"]["d01"]["options"]["01"][0]["english"] = "Unevaluated text"
    with pytest.raises(ValueError, match="Frozen diagnostic options"):
        sc.validate_case(forged)


def native_entry(source, uid, index, start, end, speaker="S0"):
    return {"id": uid, "source_text": source, "source_start": start, "source_end": end,
            "speaker_id": speaker,
            "timestamp_provenance": {"backend": "moss_events", "native_event_index": index}}


def test_fresh_pair_is_diagnostic_and_uses_old_eligibility():
    case = qa.synthetic("fr", [
        ("S0", "Il se peut.", "It may be.", "It is possible."),
        ("S0", "La porte est fermée.", "The door is open.", "The door is closed.")
    ], [[0], [1]], [], "fixture")
    req = deepcopy(case["request"])
    p = json.loads(req["messages"][-1]["content"])
    p["recording_context"]["dialogue"][0][2:4] = [1, 2]
    p["recording_context"]["dialogue"][1][2:4] = [2.1, 3]
    req["messages"][-1]["content"] = encode(p)
    req["response"] = reply({"decisions": {"d01": {"choice": "proposal", "reason": "Fixture."},
                                           "d02": {"choice": "proposal", "reason": "Fixture."}}})["choices"]
    item = {"request": req, "wire": {"fixture": True}}
    rows = [native_entry("Il se peut.", "syn-00", 0, 1, 2),
            native_entry("La porte est fermée.", "syn-01", 1, 2.1, 3)]
    original = deepcopy(rows)
    pair, picked = qa.fresh_pair({"utterances": rows}, {}, [(0, item)], "synthetic_test")
    assert picked is item and pair["historical"]["diagnostic_regrouped"]
    assert pair["historical"]["eligibility"] == ["terminal_punctuation"]
    assert list(pair["owners"]["d01"]["options"]) == ["00", "01", "10", "11"]
    assert rows == original
    assert sc.validate_case(pair) == pair
    rows[1]["speaker_id"] = "S1"
    assert qa.fresh_pair({"utterances": rows}, {}, [(0, item)], "synthetic_test") == (None, None)


def test_native_witness_and_record_digest():
    schema = sc.obj({"answer": sc.TEXT})
    messages = [{"role": "system", "content": "Fixture"},
                {"role": "user", "content": "{}"}]
    body = {"system": "Fixture", "messages": messages[1:],
            "output_config": {"format": {"type": "json_schema", "schema": schema}}}
    raw = {"stop_reason": "end_turn", "content": [{"type": "thinking", "thinking": "Fixture reasoning"},
              {"type": "text", "text": '{"answer":"Fixture"}'}]}
    def entity(name, value):
        data = encode(value).encode()
        return {name+"_hex": data.hex(), name+"_sha256": hashlib.sha256(data).hexdigest()}
    wire = [{"status": 200, **entity("request", body), **entity("response", raw)}]
    req = {"stage": "comparison", "messages": messages, "schema": schema,
           "response": qa.response_choices(raw), "transport_error": None}
    state = {"requests": {digest(req): req}}
    cp = {"records": {"a": {"record": state, "sha256": digest(state)}}}
    assert qa.checked_requests(cp, wire)[digest(req)]["wire"] == wire[0]
    tampered = deepcopy(wire)
    tampered[0]["response_sha256"] = "0"*64
    with pytest.raises(ValueError, match="digest mismatch"):
        qa.checked_requests(cp, tampered)

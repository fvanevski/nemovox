"""Slice 3 controlled research protocol regressions, without native inference."""
from copy import deepcopy
import json

import pytest

from nvidia_transcribe import controlled_realization as m, realization_investigation as t
from nvidia_transcribe.recording_context import digest


def fixture():
    row = {"utterance_id": "u1", "speaker": "s", "start": 1, "end": 2,
           "source_text": "Fermez la porte.", "machine_translation": "Open the door.",
           "proposed_translation": "Unlock the door.", "native_dialogue": True,
           "source_quality_status": "unresolved_wording", "unresolved_source_evidence": None}
    literal = "Fermez la porte."
    frame = "a"*64
    alt = {"candidate_id": "c", "literal": literal, "status": "advisory_literal_not_complete_occurrence",
           "source_truth_accepted": False,
           "points": [{"literal": literal, "seek_s": 1.5, "frame_sha256": frame,
                       "caption_id": "v1", "observation_sha256": "b"*64}],
           "acoustic_observations": [{"case_id": "a", "crop_sha256": "d"*64,
              "moss": [{"id": "m", "source_text": literal, "source_start": 1, "source_end": 2}],
              "independent": []}]}
    ev = {"schema": "nemovox-source-caption-row/v1", "owner": "u1", "source_text_sha256": digest(literal),
          "interval": [1, 2], "speaker": "s", "alternatives": [alt], "deferred_alternatives": 0}
    ev["sha256"] = digest(ev)
    row["source_caption_evidence"] = ev
    row["source_caption_mt"] = [{"schema": "nemovox-source-caption-mt/v1", "owner": "u1",
        "source_evidence_sha256": ev["sha256"], "candidate_id": "c", "literal": literal,
        "id": "mt", "english": "Open the door.", "state": "succeeded", "mt_receipt_sha256": "e"*64}]
    cap = {"caption_id": "v2", "literal_text": literal, "text_kind": "dialogue_caption", "language": "fr",
           "source_language_match": True, "frame_ids": ["f"], "frame_sha256": [frame],
           "related_occurrence_ids": ["u1"], "reference_occurrence_id": "u1",
           "association_basis": "requested_seek_intersects_observed_event", "uncertainty": "",
           "independently_confirmed": False}
    obs = {"target_id": "u1", "request": {"kind": "visual", "reference_id": "u1",
        "question": "Read the source-language dialogue caption.", "focus": "caption"},
        "status": "observed", "kind": "visual", "frames": [{"id": "f", "requested_seek_s": 1.6, "sha256": frame}],
        "observations": [], "visible_text": [cap], "focus": "caption", "caption_absent_frame_ids": [],
        "independently_confirmed": False, "visual_stream": {"selector": "0:V:0", "container_index": 0}}
    obs["observation_sha256"] = digest(obs)
    return {"fixture_origin": m.ORIGIN, "source_language": "fr", "context_before": [], "context_after": [],
            "ordered_passage": [{"key": "d01", "atomic": False, "constituents": [row]}],
            "supplementary_observations": [obs], "caption_alternatives": [{"id": "u1",
                "alternatives": [{"caption_id": "v2", "literal_text": literal, "uncertainty": ""}]}]}


def response(body, finish="stop"):
    return {"choices": [{"finish_reason": finish, "message": {"content": json.dumps(body)}}]}


def state(value, refs=("u1",)):
    return {"state": value, "basis": "Source relation assessment", "source_ids": list(refs),
            "defects": [{"kind": "material_source_contradiction", "basis": "Contrary action",
                         "source_ids": list(refs)}] if value == "materially_defective" else []}


def result(a, b, choice):
    return {"candidates": {"original": state(a), "proposal": state(b)}, "preferred": choice}


def test_compact_deduplicates_frame_and_literal_preserving_actual_bindings_and_mt():
    data = fixture()
    before = deepcopy(data)
    c = m.compact(data)
    assert data == before
    assert "source_caption_mt" not in c["ordered_passage"][0]["constituents"][0]
    assert "supplementary_observations" not in c
    literal, = c["evidence_by_owner"][0]["visual_literals"]
    assert literal["literal"] == "Fermez la porte."
    assert len(literal["frames"]) == 1 and len(literal["frames"]["a"*64]) == 2
    assert literal["advisory_mt"][0]["english"] == "Open the door."
    assert len(c["evidence_by_owner"][0]["acoustic_observations"]) == 1
    bad = deepcopy(data)
    bad["supplementary_observations"][0]["visible_text"][0]["related_occurrence_ids"] = ["foreign"]
    with pytest.raises(ValueError):
        m.compact(bad)


def test_generation_isolates_representation_authority_mask_and_repair_conditioning():
    data = fixture()
    a, _ = m.generation(data, "A")
    b, _ = m.generation(data, "B")
    c, _ = m.generation(data, "C")
    mask, _ = m.generation(data, "mask")
    fresh, _ = m.generation(data, "fresh")
    targeted, _ = m.generation(data, "targeted", {"actual_assessment": "fixture"})
    assert a["schema"] == b["schema"] == c["schema"] == mask["schema"] == fresh["schema"] == targeted["schema"]
    assert a["messages"][0] == b["messages"][0]
    assert b["messages"][0] != c["messages"][0]
    assert b["messages"][-1] == c["messages"][-1]
    assert mask == fresh
    x, y = [json.loads(z["messages"][-1]["content"]) for z in (fresh, targeted)]
    assert y.pop("prior_defective_allocations") == {"actual_assessment": "fixture"}
    assert x == y and "machine_translation" not in json.dumps(x)
    assert "proposed_translation" not in json.dumps(x)


@pytest.mark.parametrize("a,b,choice,eligible", [
    ("defensible", "defensible", "original", False),
    ("defensible", "materially_defective", "original", False),
    ("materially_defective", "defensible", "proposal", False),
    ("materially_defective", "materially_defective", "none", True),
    ("evidence_unresolved", "evidence_unresolved", "none", False),
])
def test_absolute_adequacy_and_repair_trigger(a,b,choice,eligible):
    payload = fixture()
    d = m.admit_adequacy(response(result(a,b,choice)), m.adequacy_request(payload))
    assert m.repair_eligible(d,m._alloc(payload,"original"),m._alloc(payload,"proposal")) is eligible


@pytest.mark.parametrize("mode", ["foreign", "missing", "contradictory", "no_defect", "length"])
def test_adequacy_rejects_incomplete_unbound_or_conflicting_state(mode):
    body = result("materially_defective", "materially_defective", "none")
    if mode == "foreign":
        body["candidates"]["original"]["defects"][0]["source_ids"] = ["outside"]
    elif mode == "missing":
        del body["candidates"]["proposal"]
    elif mode == "contradictory":
        body["preferred"] = "proposal"
    elif mode == "no_defect":
        body["candidates"]["original"]["defects"] = []
    with pytest.raises(ValueError):
        m.admit_adequacy(response(body, "length" if mode == "length" else "stop"),
                         m.adequacy_request(fixture()))


def test_paired_repair_and_replay_no_new_calls(tmp_path):
    case = {"id": "C01", "payload": fixture(), "fixed_selector": True, "mask_primary": True}
    calls = []
    def model(**kw):
        data = json.loads(kw["messages"][-1]["content"])
        calls.append(data)
        if "allocation_keys" in data:
            return response({"allocations": {"r01": "Close the door."}})
        if "candidate_allocations" in data:
            assert "machine_translation" not in json.dumps(data)
            assert "proposed_translation" not in json.dumps(data)
            assert "prior_defective_allocations" not in data
            return response({"candidates": {"replacement": state("defensible")}, "preferred": "replacement"})
        if "candidates" in kw["response_format"]["schema"]["properties"]:
            return response(result("materially_defective", "materially_defective", "none"))
        return response({"decisions": {"d01": {"preferred": "none", "fallbacks": [],
            "vetoes": [{"candidate": name, "kind": "material_source_contradiction",
                         "basis": "Wrong action", "source_ids": ["u1"]} for name in ("original","proposal")]}}})
    out = m.evaluate_case(case, t.ReceiptStore(tmp_path, model), 3)
    assert out["repair"]["eligible"] and out["repair"]["attempted"]
    assert len(calls) == 10 and not out["production_admission"]
    assert all(x["status"] == "diagnostic_admitted" for x in out["repair"]["arms"].values())
    before = {p.name:p.read_bytes() for p in tmp_path.iterdir()}
    assert m.evaluate_case(case, t.ReceiptStore(tmp_path), 3) == out
    assert {p.name:p.read_bytes() for p in tmp_path.iterdir()} == before


def test_no_repair_budget_preserves_disposition_and_unknown_intent_stops(tmp_path):
    payload = fixture()
    d = m.admit_adequacy(response(result("materially_defective","materially_defective","none")),
                         m.adequacy_request(payload))
    assert m.repair_eligible(d,m._alloc(payload,"original"),m._alloc(payload,"proposal"))
    def fail(**kw):
        raise RuntimeError("unknown dispatch")
    req,_ = m.generation(payload,"A")
    with pytest.raises(RuntimeError):
        t.ReceiptStore(tmp_path,fail).call("test",req)
    with pytest.raises(t.UnknownAttempt):
        t.ReceiptStore(tmp_path,lambda **kw: pytest.fail("replayed")).call("test",req)


def test_missing_reference_and_target_only_defect_not_repairable():
    payload = fixture()
    req = m.adequacy_request(payload)
    unbound = result("defensible","evidence_unresolved","original")
    unbound["candidates"]["original"]["source_ids"] = []
    with pytest.raises(ValueError):
        m.admit_adequacy(response(unbound), req)
    wrong_script = result("materially_defective","materially_defective","none")
    for item in wrong_script["candidates"].values():
        item["defects"][0]["kind"] = "malformed_allocation"
    d = m.admit_adequacy(response(wrong_script), req)
    assert not m.repair_eligible(d,m._alloc(payload,"original"),m._alloc(payload,"proposal"))


@pytest.mark.parametrize("budget,mode,expected_calls,expected_status", [
    (0,"new",6,"budget_deferred"),
    (1,"duplicate",8,"paired_complete"),
    (1,"invalid",8,"paired_complete"),
    (1,"rejected",10,"paired_complete"),
])
def test_repair_budget_and_invalid_terminal_preserve_fallback(tmp_path,budget,mode,expected_calls,expected_status):
    case = {"id": "C01", "payload": fixture(), "fixed_selector": True, "mask_primary": True}
    calls = []
    def model(**kw):
        data = json.loads(kw["messages"][-1]["content"])
        calls.append(data)
        if "allocation_keys" in data:
            if mode == "duplicate":
                return response({"allocations": {"r01": "OPEN THE DOOR!"}})
            if mode == "invalid":
                return response({"allocations": {"foreign": "Close the door."}})
            return response({"allocations": {"r01": "Close the door."}})
        if "candidate_allocations" in data:
            return response({"candidates": {"replacement": state("evidence_unresolved")}, "preferred": "none"})
        if "candidates" in kw["response_format"]["schema"]["properties"]:
            return response(result("materially_defective","materially_defective","none"))
        return response({"decisions":{"d01":{"preferred":"none","fallbacks":[],"vetoes":[]}}})
    out = m.evaluate_case(case,t.ReceiptStore(tmp_path,model),budget)
    assert out["repair"]["eligible"] and out["repair"]["status"] == expected_status
    assert out["repair"]["attempted"] is bool(budget) and len(calls) == expected_calls
    for arm in out["repair"]["arms"].values():
        assert arm["status"] != "diagnostic_admitted"
        assert arm["diagnostic_selected"] == out["repair"]["diagnostic_fallback"]
    assert m.evaluate_case(case,t.ReceiptStore(tmp_path),budget) == out


def test_cost_screen_no_missing_as_zero():
    stage = {"uncached_work_tokens":10,"native_wall_s":1.0,"stage_wall_s":2.0}
    stats = m.cost_summary({"C01-A-generation":stage,"C01-B-generation":stage},[])
    pair = stats["B_over_A"]
    assert pair["complete_pairs"] == 1 and pair["missing_pairs"] == 11
    assert pair["treatment_over_control"]["uncached_work_tokens"] == 1
    assert not pair["screen_pass"] and not stats["targeted_over_fresh_full_pair"]["screen_pass"]

"""CPU regressions for experimental source interpretation and ownership."""
from copy import deepcopy
import json

import pytest

from scripts import issue60_interpretation_first as i
from scripts import issue60_phase0_calibration as p
from scripts import issue60_capability_ceiling as c


def fixture():
    v24 = p.load_v24()
    return v24, i.normalize_frozen(p.authored_case(v24, i.NOVEL[0]))


def reply(key, item, stage):
    return {"choices": [{"finish_reason": "stop", "message": {
        "content": json.dumps({stage: {key: item}})}}]}


def test_source_stage_no_alternatives_or_labels():
    _, case = fixture()
    data = i.source_only(case)
    wire = json.dumps(data, ensure_ascii=False)
    unit = case["units"][0]
    assert unit["proposal"] not in wire
    assert unit["row"]["machine_translated_text"] not in wire
    assert "primary_grade" not in wire and "proposed_translation" not in wire
    assert list(data["owned_keys"].values()) == [unit["owner"]]
    assert data["recording_context"]["columns"] == c.COLS[:5]


def test_advisory_append_preserves_exact_comparison_and_ownership():
    _, case = fixture()
    owner = case["units"][0]["owner"]
    interpretation = {owner: {"disposition": "unresolved", "meaning": None,
                              "uncertainty": "unknown", "support_ids": [], "reason": "unclear"}}
    out = i.augmented(case, interpretation, "compare")
    assert case["schema"] == out["schema"]
    actual = c.payload(out)
    assert actual.pop("source_interpretation_advisory") == interpretation
    assert actual == c.payload(case)
    assert out["messages"][0]["content"].startswith(case["messages"][0]["content"])
    assert c.review_execution.comparison_ownership(actual, out["schema"])[0] == case["aliases"]


def test_strict_interpretation_and_adjudication():
    v24, case = fixture()
    h = i.source_case(case, "hypotheses")
    key, owner = next(iter(c.payload(h)["owned_keys"].items()))
    item = {"h1": "a contextual meaning", "h2": "", "uncertainty": "",
            "support_ids": [owner]}
    hypotheses = i.interpretation_projection(h, reply(key, item, "hypotheses"), v24, None)
    bad = {**item, "support_ids": ["invented"]}
    with pytest.raises(ValueError):
        i.interpretation_projection(h, reply(key, bad, "hypotheses"), v24, None)
    a = i.source_case(case, "adjudications", hypotheses)
    with pytest.raises(ValueError):
        i.interpretation_projection(a, reply(key, {"choice": "h2", "reason": "unsupported",
                                    "support_ids": [owner]}, "adjudications"), v24, None)
    value = {"choice": "unresolved", "reason": "uncertain", "support_ids": []}
    adjudicated = i.interpretation_projection(a, reply(key, value, "adjudications"), v24, None)
    assert i.advisory(h, hypotheses, adjudicated)[owner]["meaning"] is None


def test_unknown_owners_and_duplicate_json_rejected():
    v24, case = fixture()
    h = i.source_case(case, "hypotheses")
    with pytest.raises(ValueError):
        i.interpretation_projection(h, reply("unknown", {}, "hypotheses"), v24, None)
    with pytest.raises(ValueError):
        json.loads('{"x":1,"x":2}', object_pairs_hook=i.unique_pairs)


def test_unresolved_preserves_primary_without_rewriting_guard_receipt():
    _, case = fixture()
    unit = case["units"][0]
    decision = {"id": i.unit_id(unit), "selected": "proposal",
                "selected_sha256": p.sha_text(unit["proposal"]), "guard_status": "corrected"}
    old = deepcopy(decision)
    result = i.preserve_unresolved([decision], [unit],
                                  {unit["owner"]: {"disposition": "unresolved"}})[0]
    assert decision == old
    assert result["selected"] == "proposal"
    assert result["policy_selected"] == "original"
    assert result["policy_selected_sha256"] == p.sha_text(unit["row"]["machine_translated_text"])


def test_novel_control_geometry_and_source_isolation():
    v24 = p.load_v24()
    assert len(i.NOVEL) == 6
    for spec in i.NOVEL:
        case = i.normalize_frozen(p.authored_case(v24, spec))
        source = i.source_only(case)
        assert len(source["owned_keys"]) == 1
        assert "grade" not in json.dumps(source)


def test_durable_json_freeze_comparison():
    assert i.json_value({"profiles": {"L": ("low", 2048)}}) == {
        "profiles": {"L": ["low", 2048]}}


def test_assessment_context_excludes_english_alternatives_and_candidate_citation_flags():
    _, case = fixture()
    evidence = i.assessment_context(case)
    unit = case["units"][0]
    assert all("machine_translation" not in row and "proposed_translation" not in row
               for row in evidence["target_rows"])
    assert any(row["utterance_id"] == unit["owner"] for row in evidence["target_rows"])

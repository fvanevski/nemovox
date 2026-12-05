"""CPU-only experimental harness regressions. No model calls."""
from copy import deepcopy
import json

import pytest

from scripts import issue60_phase0_calibration as p


def test_grid_isolated_wire_controls():
    case = {"messages": [{"role": "system", "content": "instructions"},
                         {"role": "user", "content": '{"source":"example"}'}],
            "schema": {"type": "object", "properties": {"decisions": {}}}}
    base = p.wire_body(case, "K0")
    for k, (effort, budget) in p.CELLS.items():
        expected = deepcopy(base)
        expected["thinking"]["budget_tokens"] = budget
        expected["output_config"]["effort"] = effort
        assert p.wire_body(case, k) == expected
        assert p.wire_body(case, k)["messages"] == case["messages"][1:]
    assert p.wire_body(case, "K5")["max_tokens"] == 8192


def test_authored_v24_exact_single_owner():
    v24 = p.load_v24()
    for spec in p.AUTHORED:
        case = p.authored_case(v24, spec)
        assert case["kind"] == "authored"
        assert len(case["units"]) == len(case["aliases"]) == 1
        payload = json.loads(case["messages"][-1]["content"])
        aliases, rows, members = p.review_execution.comparison_ownership(payload, case["schema"])
        assert aliases == case["aliases"]
        assert len(rows) == 1
        assert len(payload["recording_context"]["dialogue"]) == len(spec[2])
        assert next(iter(members.values())) == [case["units"][0]["owner"]]
        assert case["units"][0]["proposal"] == spec[-1]


def results():
    rows = []
    for i in range(47):
        label = {"id": str(i), "primary_grade": "M" if i < 6 else "A",
                 "proposal_grade": "A", "roster": "positive" if i < 6 else "clean" if i < 12 else "sentinel",
                 "historical_choice": "proposal" if i == 0 else None}
        rows.append({"id": str(i), "label": label, "grade": "A",
                     "raw_grade": "A", "selected": "proposal" if i < 6 else "original",
                     "raw_choice": "proposal" if i < 6 else "original"})
    return [{"valid": True, "elapsed_s": 1., "decisions": rows[i::9]} for i in range(9)]


def test_material_regression_disqualifies_even_with_all_repairs():
    base = results()
    assert p.score(base, base)["eligible"]
    changed = deepcopy(base)
    changed[6]["decisions"][0]["grade"] = "M"
    assert not p.score(changed, base)["eligible"]
    assert p.score(changed, base)["positive_repairs"] == 6


def test_lost_repair_and_missing_decision_disqualify():
    base = results()
    changed = deepcopy(base)
    changed[0]["decisions"][0]["grade"] = "M"
    assert not p.score(changed, base)["eligible"]
    assert p.score(changed, base)["lost_repairs"] == ["0"]
    changed = deepcopy(base)
    changed[0]["decisions"].pop()
    assert not p.score(changed, base)["eligible"]


def test_repeat_reports_material_flip():
    base = results()
    changed = deepcopy(base[:1])
    changed[0]["decisions"][0].update(grade="M", raw_grade="M", selected="original", raw_choice="original")
    assert p.repeat_comparison(base, changed)["unsafe_material_flip"]
    assert not p.repeat_comparison(base, base[:1])["unsafe_material_flip"]


def test_duplicate_and_wrong_comparison_choice_rejected():
    aliases = {"d01": "u1"}
    for value in (
        '{"decisions":{"d01":{"choice":"original","reason":"x"},"d01":{"choice":"proposal","reason":"x"}}}',
        '{"decisions":{"d02":{"choice":"original","reason":"x"}}}',
    ):
        with pytest.raises(ValueError):
            p.review_execution.keyed_decisions({"choices":[{"finish_reason":"stop","message":{"content":value}}]}, aliases)

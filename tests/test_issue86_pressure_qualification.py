from scripts.qualify_issue86_pressure import CASES, preflight

def test_frozen_pressure_opportunity_geometry():
    result = preflight()
    assert set(result) == {case[0] for case in CASES}
    assert all(x["primary_cps"]-x["proposal_cps"]>=1 for x in result.values())

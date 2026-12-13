from scripts.qualify_issue86_pressure import CASES, preflight

def test_frozen_pressure_opportunity_geometry():
    result = preflight()
    assert set(result) == {case[0] for case in CASES}
    assert all(x["primary_cps"]-x["proposal_cps"]>=1 for x in result.values())


def test_continuation_limits_preserve_unknown_attempt_reserve():
    from scripts.qualify_issue86_pressure import CONTINUATION_LIMITS, ARM, TOTAL, ARM_RESERVED, TOTAL_RESERVED
    assert CONTINUATION_LIMITS=={"reserved":18,"native_wall_s":420,"work_tokens":240000,"wall_s":1080}
    assert CONTINUATION_LIMITS["reserved"]+2<=TOTAL_RESERVED
    assert CONTINUATION_LIMITS["reserved"]==6*ARM_RESERVED
    assert all(CONTINUATION_LIMITS[k]+2*ARM[k]==TOTAL[k] for k in ("native_wall_s","work_tokens","wall_s"))


def test_continuation_rejects_wrong_archive_before_native_acquisition(tmp_path):
    import pytest
    from scripts.qualify_issue86_pressure import prior_failure, PRIOR_FAILURE_BYTES
    path=tmp_path/"archive.tar.gz"
    path.write_bytes(b"x"*PRIOR_FAILURE_BYTES)
    with pytest.raises(ValueError,match="identity mismatch"):
        prior_failure(path)

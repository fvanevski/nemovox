import json
import pytest
from pathlib import Path
from copy import deepcopy

from scripts.capability_eval import digest,write_private
from scripts.capability_c8_runtime import c8_contract,ROOT
from scripts.capability_c8_basalt_continuation import (
    contract, bound_config, sha, verify_release, retry_allowed, ensure_unattempted,
)

def test_exact_recovered_configuration_and_invocation(tmp_path):
    c=contract();old=c8_contract();before=deepcopy(old)
    template=ROOT/c["config"]["path"]
    assert len(template.read_bytes())==868
    assert sha(template.read_bytes())==c["config"]["sha256"]
    assert json.loads(template.read_bytes())["models"][0]["vision"]=="off"
    assert "video-max-tokens" not in json.loads(template.read_bytes())["models"][0]
    path=tmp_path/"config.json"
    cfg=bound_config(old,c,path,template)
    assert old==before and path.read_bytes()==template.read_bytes()
    assert path.stat().st_mode & 0o777==0o600
    expected=deepcopy(old["basalt"])
    expected["argv"][3]=str(path)
    expected["files"][2]=[str(path),868,c["config"]["sha256"]]
    assert cfg==expected
    assert bound_config(old,c,path,template)==cfg
    path.write_text("{}")
    with pytest.raises(ValueError,match="private_config_drift"):
        bound_config(old,c,path,template)

def test_exact_release_and_config_binding():
    c=contract();code="a"*40
    r={"schema":"nemovox-issue59-c8-basalt-release/v1","code_sha":code,
       "contract_sha256":digest(c),"prior_plan_sha256":c["plan_sha256"],
       "config_sha256":c["config"]["sha256"]}
    verify_release(r,digest(r),code,c)
    for field in ("prior_plan_sha256","config_sha256","contract_sha256"):
        bad={**r,field:"b"*64}
        with pytest.raises(ValueError,match="continuation_release_binding"):
            verify_release(bad,digest(bad),code,c)

def test_no_attempt_and_startup_only_recovery(tmp_path):
    d=tmp_path
    plan={"requests":[{"id":"probe-1","request":{"task":"pairwise"}}]}
    ensure_unattempted(d,plan)
    write_private(d/"attempt.json",{"plan_sha256":digest(plan),"arm":"basalt"})
    with pytest.raises(ValueError,match="prior_basalt_attempt_exists"):
        ensure_unattempted(d,plan)
    write_private(d/"stage.json",{"failure_kind":"ValueError","stage_completed":False,"counts":{}})
    write_private(d/"gpu-samples.json",{"summary":{"resource_restored":True,
                  "owned_cleanup_proved":True,"owned_workload_started":True}})
    write_private(d/"release.json",{"released":True,"port_free":True})
    retry_allowed(d,plan)
    write_private(d/"probe-1.attempt",{"request_sha256":digest(plan["requests"][0]["request"])})
    with pytest.raises(ValueError,match="retry_request_boundary"):
        retry_allowed(d,plan)

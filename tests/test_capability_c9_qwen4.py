from copy import deepcopy
import json
import pytest
import tomllib
from scripts.capability_c9_qwen4 import config_bytes,payload,receipt,members,member
from scripts.capability_c9_ai import contract
from scripts.capability_eval import digest

def raw_config(c):
    return ("\n".join("["+k+"]\n"+"\n".join(n+" = "+json.dumps(v) for n,v in vals.items()) for k,vals in c["config"].items())+"\n").encode()

def test_config_derivative_changes_only_private_log(tmp_path):
    c=contract()["qwen4"];raw=raw_config(c);log=tmp_path/"private.jsonl"
    result=tomllib.loads(config_bytes(raw,c,log).decode())
    expected=deepcopy(c["config"]);expected["logging"]["request_jsonl"]=str(log)
    assert result==expected and result["model"]["vision"] is True
    with pytest.raises(ValueError):config_bytes(raw.replace(b"262144",b"65536"),c,log)

def test_native_messages_exact_budget_and_schema():
    c=contract()["qwen4"]
    r={"task":"pairwise","direction":"fr-en","owners":[{"id":"x","source":"bonjour"}],
       "options":{"A":[{"id":"x","english":"hi"}],"B":[{"id":"x","english":"bye"}]}}
    body=payload(r,c)
    assert body["thinking"]=={"type":"enabled","budget_tokens":1024}
    assert body["max_tokens"]==1536 and body["temperature"]==0
    assert body["output_config"]["effort"]=="low"
    assert body["output_config"]["format"]["type"]=="json_schema"
    native={"type":"message","model":"chat","stop_reason":"end_turn",
        "content":[{"type":"thinking","thinking":"private"},{"type":"text","text":'{"choice":"A"}'}],
        "usage":{"input_tokens":30,"output_tokens":20,"output_tokens_details":{"thinking_tokens":10}}}
    rr=receipt(r,body,native,1.,2.,"test",c)
    assert rr["result"]=={"owners":["x"],"choice":"A"} and rr["metrics"]["thinking_tokens"]==10
    for change in ({"model":"wrong"},{"stop_reason":"max_tokens"},{"content":[{"type":"tool_use"}]}):
        assert not receipt(r,body,{**native,**change},1.,2.,"test",c)["result"]

def test_cgroup_membership_not_process_group(monkeypatch,tmp_path):
    from pathlib import Path
    from scripts import capability_c9_qwen4 as q
    g=tmp_path/"unit";g.mkdir();(g/"cgroup.procs").write_text("1\n")
    child=g/"child";child.mkdir();(child/"cgroup.procs").write_text("2\n")
    monkeypatch.setattr(q,"cg_path",lambda _:g)
    assert q.members("/test.service")==[1,2]


def test_transient_launch_has_bounded_lifetime_and_complete_cgroup_accounting(tmp_path):
    from scripts.capability_c9_qwen4 import OwnedUnit
    c=contract()["qwen4"];config=tmp_path/"evaluation.toml"
    u=OwnedUnit(tmp_path,c,config);argv=u.launch_argv(tmp_path/"private.log")
    assert "--property=KillMode=control-group" in argv
    assert "--property=RuntimeMaxSec=18000s" in argv
    assert "--property=MemoryAccounting=yes" in argv and "--property=IOAccounting=yes" in argv
    assert argv[-3:]==[c["files"]["engine"]["path"],"--config",str(config)]
    assert c["files"]["launcher"]["path"] not in argv

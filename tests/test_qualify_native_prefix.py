from copy import deepcopy

import pytest

from scripts.qualify_native_prefix import (variant, synthetic, build_sessions, COHORTS,
                                           ORDER, MAX_CAP, MAX_POSTS, MAX_SESSIONS,
                                           body_kwargs, canonical_body)
from nvidia_transcribe.ninfer_messages_client import wire_bytes


def test_only_system_organization_changes():
    policy="Common policy with spaces. "
    body={"system":"Stage-specific start. "+policy+"Stage-specific end.",
          "messages":[{"role":"user","content":"private source only"}],
          "output_config":{"format":{"type":"json_schema","schema":{"type":"object"}}},
          "thinking":{"type":"disabled"}}
    preimage=deepcopy(body)
    a=variant(body,"A","proposal",policy=policy)
    b=variant(body,"B","proposal",policy=policy)
    c=variant(body,"C","proposal",policy=policy)
    assert a==preimage==body
    assert b["system"]==policy+"\n\nStage-specific start. Stage-specific end."
    assert "".join(x["text"] for x in c["system"])==b["system"]
    assert c["system"][0]["cache_control"]=={"type":"ephemeral"}
    assert set(c["system"][1])=={"type","text"}
    for item in (b,c):
        assert {k:v for k,v in item.items() if k!="system"}=={k:v for k,v in body.items() if k!="system"}
        assert "cache_control" not in item
    assert variant(body,"C","vision",policy=policy)==body


@pytest.mark.parametrize("system",["absent","shared shared"])
def test_missing_or_multiple_policy_rejected(system):
    with pytest.raises(ValueError,match="common_policy_not_exactly_once"):
        variant({"system":system},"C","comparison",policy="shared")


def test_control_schedule_and_budget():
    from nvidia_transcribe.translation_review import _NATIVE_SEMANTIC_POLICY as policy
    def call(stage,cap):
        body={"system":"stage "+policy+" tail","max_tokens":cap,
              "messages":[],"thinking":{"type":"disabled"}}
        return {"stage":stage,"body":body}
    natural=[call("proposal",8192),call("comparison",8192)]
    engineering=[*natural,call("disabled",512),call("vision",3072)]
    schedule=build_sessions({COHORTS[0]:natural,COHORTS[1]:engineering})
    assert len(schedule)==MAX_SESSIONS==13
    assert [s["arm"] for s in schedule[1:7]]==list(ORDER)
    assert [s["arm"] for s in schedule[7:]]==list(ORDER)
    assert sum(len(s["calls"]) for s in schedule)==MAX_POSTS==43
    assert sum(c["wire"]["max_tokens"] for s in schedule for c in s["calls"])==MAX_CAP==221696
    controls=synthetic()
    assert controls[0]["wire"]==controls[1]["wire"]
    assert controls[2]["wire"]["system"]!=controls[0]["wire"]["system"]
    assert controls[3]["wire"]==controls[4]["wire"]
    assert "".join(b["text"] for b in controls[6]["wire"]["system"])==controls[5]["wire"]["system"]
    for c in controls:
        assert wire_bytes(canonical_body(body_kwargs(c["control"])))==wire_bytes(c["control"])


def test_systemless_disabled_control_roundtrip():
    from nvidia_transcribe.ninfer_messages_client import wire_body
    body=wire_body([{"role":"user","content":"Return ready."}],512,0,"none",
                   {"type":"json_schema","schema":{"type":"object"}},0.0)[0]
    assert "system" not in body
    assert wire_bytes(canonical_body(body_kwargs(body)))==wire_bytes(body)
    assert variant(body,"C","disabled")==body


def test_short_control_has_substantial_instruction_prefix():
    controls=synthetic()
    assert 6000 < len(controls[0]["wire"]["system"].encode()) < 16384
    assert controls[0]["wire"]==controls[1]["wire"]
    assert controls[2]["wire"]["messages"]==controls[0]["wire"]["messages"]
    assert controls[2]["wire"]["system"]!=controls[0]["wire"]["system"]

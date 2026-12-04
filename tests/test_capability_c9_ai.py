import json
from copy import deepcopy
import pytest
from scripts.capability_c9_ai import (batch_plan,validate_answer,native_answer,consensus,expectation,choose_disputes,
    calibration,authorize_natural,contract,MODELS,project,command)
from scripts.capability_eval import write_private

def test_authored_coverage_and_blinding():
    w,k=batch_plan({},{},"a","authored")
    assert len(w)==6 and len(k)==36
    assert sum(len(v["items"]) for v in w.values())==36
    assert "provisional_preference" not in json.dumps(w)
    rows={oid:{"choice":"abstain"} for oid in k}
    assert not any(v["gate"] for v in calibration(rows,k).values())

def test_natural_blind_and_no_reference():
    p={f"{l}-{s}":{"items":[]} for l in ("fr","ja","zh") for s in ("priority","remaining")}
    p["fr-priority"]["items"]=[{"id":"old","T1":"hi","T2":"hi","alternatives":{"A":"a","B":"b","C":"c"},"reference":"secret"}]
    m={"old":{"record_id":"private","labels":dict(zip("ABC",MODELS)),"batch":"fr-priority"}}
    wa,ka=batch_plan(p,m,"a","natural");wb,kb=batch_plan(p,m,"b","natural")
    assert set(ka).isdisjoint(kb) and "secret" not in json.dumps(wa) and "private" not in json.dumps(wa)
    assert "mapping" not in json.dumps(wb)

def test_native_no_tool_or_fallback():
    events=[{"type":"thread.started","thread_id":"t"},{"type":"turn.started"},
        {"type":"item.completed","item":{"type":"agent_message","text":"{}"}},{"type":"turn.completed","usage":{}}]
    raw=lambda x:"\n".join(json.dumps(e) for e in x)
    assert native_answer("codex","gpt-6.2",raw(events))[0]=="{}"
    bad=deepcopy(events);bad[2]["item"]["type"]="command_execution"
    with pytest.raises(ValueError):native_answer("codex","gpt-6.2",raw(bad))
    agy=[{"event":"init","conversation_id":"t","init":{"model":"gemini-4-neon-medium","permission_mode":"strict"}},
         {"event":"result","result":{"conversation_id":"t","status":"SUCCESS","num_turns":1,"response":"{}"}}]
    assert native_answer("agy","gemini-4-neon-medium",raw(agy))[0]=="{}"
    with pytest.raises(ValueError):native_answer("agy","other",raw(agy))

def test_strict_judgment_and_coverage():
    req={"batch":"b","phase":"natural","items":[{"id":"x","T1":None}]}
    cand={"status":"adequate","error":None,"note":"preserves stated meaning"}
    row={"id":"x","source_status":"assessable","t1_status":"unverifiable","source_note":"","candidates":{l:cand for l in "ABC"}}
    doc={"batch":"b","rows":[row]};assert validate_answer(doc,req)==doc
    bad=deepcopy(doc);bad["rows"][0]["t1_status"]="consistent"
    with pytest.raises(ValueError):validate_answer(bad,req)
    with pytest.raises(ValueError):validate_answer({"batch":"b","rows":[]},req)

def test_no_dispute_promotion_and_material_category_conflict():
    a={"source":"assessable","t1":"consistent","ratings":{m:{"status":"adequate","error":None} for m in MODELS}}
    b=deepcopy(a);b["ratings"][MODELS[1]]={"status":"material_error","error":"omission"}
    joined=consensus(a,b);assert joined["ratings"][MODELS[1]]["status"]=="contested"
    assert expectation(joined["source"],{m:v["status"] for m,v in joined["ratings"].items()}) is None
    a["ratings"][MODELS[1]]={"status":"material_error","error":"agency"}
    assert consensus(a,b)["ratings"][MODELS[1]]["status"]=="contested"
    assert consensus(a,None) is None
    assert choose_disputes({"x":a},{"x":b},{"id":{"record_id":"x","batch":"fr-priority"}})=={"x"}

def test_authority_is_required_and_scoped(tmp_path):
    c=contract();i={"judge":"a","family":"OpenAI GPT-6.2","route":"codex","model_requested":"gpt-6.2"}
    with pytest.raises(ValueError):authorize_natural(None,i,c)
    a={"schema":"nemovox-c9-ai-processing-authority/v1","cohort_sha256":c["cohort_sha256"],**i,
       "processing_basis":"test fixture only, not real authorization","provider_terms_basis":"test fixture only, not real authorization",
       "operator_confirmed_no_new_cost":True}
    f=tmp_path/"authority.json";write_private(f,a)
    assert len(authorize_natural(f,i,c))==64
    with pytest.raises(ValueError):authorize_natural(f,{**i,"judge":"b"},c)

def test_command_does_not_put_prompt_in_argv():
    i={"executable":"/bin/codex","route":"codex","model_requested":"gpt-6.2"}
    argv,stdin=command(i,"private test prompt")
    assert stdin=="private test prompt" and "private test prompt" not in argv

def test_missing_not_zero_accuracy():
    g=project({},{"x":{"record_id":"x","batch":"fr-priority"}},{"requests":[]},{},{})
    assert g["fr"]["all"]["source"]=={"missing":1}
    assert g["fr"]["all"]["common_reasoning"]=={}


def test_unsafe_native_permission_rejected():
    from scripts.capability_c9_ai import native_answer
    events=[{"event":"init","conversation_id":"x","init":{"model":"gemini-4-neon-medium","permission_mode":"always-proceed"}},
            {"event":"result","result":{"conversation_id":"x","status":"SUCCESS","num_turns":1,"response":"{}"}}]
    with pytest.raises(ValueError,match="agy_permission_mode"):
        native_answer("agy","gemini-4-neon-medium","\n".join(json.dumps(x) for x in events))


def test_operator_supersession_is_not_evidence_transfer():
    a=contract()["allocation"]
    assert a["reasoning_challenger"]["model"]=="neroued/Qwen4-35B-A3B-NInfer"
    assert a["reasoning_challenger"]["status"]=="OPERATOR_SELECTED_NOT_QUALIFIED"
    assert a["retired_reasoning"]["status"]=="SUPERSEDED_HISTORICAL_ONLY"
    assert a["qualification"]=="NOT_ESTABLISHED"


def test_native_command_isolated_and_no_prompt_argv():
    for i in ({"executable":"/bin/codex","route":"codex","model_requested":"gpt-6.2-sol"},
              {"executable":"/bin/agy","route":"agy","model_requested":"gemini-4-neon-medium"}):
        argv,stdin=command(i,"only supplied data")
        assert "only supplied data" in stdin and not any("only supplied data" in x for x in argv)
        assert not any("dangerously" in x or x=="--ignore-rules" for x in argv)
        if i["route"]=="codex":
            assert "--ephemeral" in argv and "--ignore-user-config" in argv and "shell_tool" in argv
        else:
            settings=json.loads(argv[argv.index("--settings")+1])
            assert settings["toolPermission"]=="strict" and "mcp(*)" in settings["permissions"]["deny"]
            assert settings["useG1Credits"] is False

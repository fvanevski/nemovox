"""Deterministic experiment checks, no model acquisition or network."""
from copy import deepcopy
import json
import pytest
from scripts import qualify_reasoning_budget as q
from nvidia_transcribe.review_execution import keyed_schema

def body(stage):
    budget=2048 if stage=="proposal" else 1024
    return q.native.wire_body([{"role":"system","content":"fixed policy"},
        {"role":"user","content":"fixed data"}],q.CAP,budget,"xhigh",
        {"type":"json_schema","schema":{"type":"object","properties":{"ok":{"type":"boolean"}}}},0.0)[0]

def test_treatments_only_change_budget_and_effort():
    for stage,arms in (("proposal",("A","B","C")),("comparison",("A","C"))):
        control=body(stage)
        for arm in arms:
            changed=q.variant(control,stage,arm)
            assert changed["messages"]==control["messages"]
            assert changed["system"]==control["system"]
            assert changed["output_config"]["format"]==control["output_config"]["format"]
            assert changed["max_tokens"]==8192
            assert changed["temperature"]==0.0
            assert changed["thinking"].get("budget_tokens",0)==({"A":2048 if stage=="proposal" else 1024,"B":1024,"C":0}[arm])
            assert ("effort" in changed["output_config"])==(arm!="C")
        assert q.variant(control,stage,"A")==control
    with pytest.raises(ValueError): q.variant(body("comparison"),"comparison","B")
    bad=body("proposal"); bad["max_tokens"]=16384
    with pytest.raises(ValueError): q.variant(bad,"proposal","A")

def test_schedule_maximum_and_deterministic_optional_gap():
    bodies={("fr","proposal"):body("proposal"),("fr","comparison"):body("comparison"),
            ("ja","comparison"):body("comparison"),("zh","comparison"):body("comparison")}
    rows=q.build_schedule(bodies)
    assert len(rows)==18 and sum(r["wire"]["max_tokens"] for r in rows)==147456
    assert [(r["arm"],r["rep"]) for r in rows[:6]]==[("A",1),("B",1),("C",1),("C",2),("B",2),("A",2)]
    assert q.build_schedule(bodies)==rows
    del bodies["ja","comparison"]
    assert len(q.build_schedule(bodies))==14
    assert all(r["language"]!="ja" for r in q.build_schedule(bodies))

def test_binding_rejects_changed_source_or_blinded_alternative():
    _,schema=keyed_schema(["u1"])
    row={"utterance_id":"u1","source_text":"source","speaker":"s","start":1,"end":2,
         "machine_translation":"primary","proposed_translation":"proposal"}
    payload={"ordered_passage":[{"key":"d01","atomic":False,"constituents":[row]}],"supplementary_observations":[]}
    control=q.native.wire_body([{"role":"system","content":"fixed policy"},
        {"role":"user","content":json.dumps(payload)}],8192,1024,"xhigh",
        {"type":"json_schema","schema":schema},0.0)[0]
    cases={"schema":"nemovox-private-assessment-cases/v1","cases":[{"case_id":"case",
        "source":[{"id":"u1","text":"source","speaker_id":"s","start":1,"end":2}],
        "A":["primary"],"B":["proposal"]}]}
    mapping={"case":{"owner":"u1","A":"primary","B":"proposal"}}
    assert q.bind_cases(cases,mapping,control,1)==[row]
    bad=deepcopy(cases); bad["cases"][0]["B"]=["invented"]
    with pytest.raises(ValueError): q.bind_cases(bad,mapping,control,1)
    bad=deepcopy(cases); bad["cases"][0]["source"][0]["speaker_id"]="other"
    with pytest.raises(ValueError): q.bind_cases(bad,mapping,control,1)

def test_cost_screen_rejects_partial_and_no_gain():
    schedule=q.build_schedule({("fr","proposal"):body("proposal"),("fr","comparison"):body("comparison")})
    assert all(r["cost_screen"]=="INCOMPLETE" for r in q.cost_screen([],schedule))
    def make(call):
        return {**{k:call[k] for k in ("language","stage","arm","rep")},
                "result":{"application_check":"PASS_SCOPED","receipt":{
                    "wall_s":10.0,"output_tokens":1000,"prompt_tokens":100,
                    "computed_prefill_tokens":100,"model_thinking_tokens":100,
                    "thinking_control_tokens":0}},
                "release":{"wall_s":20.0,"sampled_owned_peak_mib":27000},"correlation":{}}
    sessions=[make(c) for c in schedule]
    assert all(r["cost_screen"]=="FAIL" for r in q.cost_screen(sessions,schedule))
    for s in sessions:
        if s["arm"]!="A":
            s["result"]["receipt"].update(wall_s=8.0,output_tokens=800)
    assert all(r["cost_screen"]=="PASS" for r in q.cost_screen(sessions,schedule))
    sessions[1]["result"]["application_check"]="FAIL_PRESERVED"
    assert q.cost_screen(sessions,schedule)[0]["cost_screen"]=="FAIL"

def test_disabled_native_null_reported_thinking_and_lf_inclusive_correlation(tmp_path):
    """Missing disabled-mode reported thinking is legal, not fabricated zero."""
    (tmp_path/"call").mkdir()
    answer={"type":"message","model":"chat","id":"msg_fixture","stop_reason":"end_turn",
            "usage":{"input_tokens":100,"cache_read_input_tokens":0,"output_tokens":50}}
    raw=q.encode(answer)
    (tmp_path/"call"/"response.http.json").write_bytes(raw)
    env={"artifact_type":"ninfer_serve_request_log","schema_version":33,
         "server_instance_id":"serve_fixture","timestamp_unix_ms":1}
    request={"response_id":"msg_fixture","http_request_id":"req_fixture","request_id":1,
             "engine_request_id":2,"requested_output_tokens":8192,
             "requested_output_tokens_source":"client","requested_reasoning_effort":None,
             "enable_thinking":False,"thinking_budget":None,"sampling":{"temperature":0.0}}
    result={"thinking_budget":None,"prompt_tokens":100,"prefix_cache_hit_tokens":0,
            "completion_tokens":50,"computed_prefill_tokens":100,"model_thinking_tokens":0,
            "thinking_control_tokens":0,"thinking_control_applied":False,"finish_reason":"stop_token"}
    start={**env,"event":"request_start","request":request}
    done={**env,"event":"request_done","timestamp_unix_ms":2,"request":request,
          "result":result,"generation":{"engine_request_id":2},
          "constraint":{"complete":True,"terminated":True}}
    records=[{**env,"event":"startup_config"},{**env,"event":"server_start"},start,done]
    lines=[q.encode(obj)+b"\n" for obj in records]
    path=tmp_path/"native-requests-private.jsonl"
    path.write_bytes(b"".join(lines))
    p=q.project(start,done,"msg_fixture")
    receipt=q.correlate_native(answer=answer,log=p,cap=8192,budget=0,effort="none",context_limit=262144)
    receipt.update(server_instance_id="serve_fixture",native_request_id=1,engine_request_id=2,
                   native_start_sha256=q.sha(lines[2]),native_log_sha256=q.sha(lines[3]),
                   response_sha256=q.sha(raw),declared_context_limit=262144)
    assert receipt["reported_thinking_tokens"] is None
    got=q.correlate_session(path,{"receipt":receipt})
    assert got["production_contract_recorrelated"] is True
    assert got["native_done_sha256"]==q.sha(lines[3])
    assert len(got["startup_events"])==2
    wrong={**receipt,"reported_thinking_tokens":0}
    with pytest.raises(ValueError,match="native_terminal_control_correlation"):
        q.correlate_session(path,{"receipt":wrong})
    path.write_bytes(b"".join(lines)+lines[3])
    with pytest.raises(ValueError):
        q.correlate_session(path,{"receipt":receipt})


def test_private_receipts_use_distinct_exclusive_files(tmp_path):
    q.write(tmp_path/"session-summary.json",{"result":"original"})
    q.write(tmp_path/"session-correlation.json",{"production_contract_recorrelated":True})
    with pytest.raises(FileExistsError):
        q.write(tmp_path/"session-summary.json",{"result":"replacement"})
    assert json.loads((tmp_path/"session-summary.json").read_bytes())=={"result":"original"}

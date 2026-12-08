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

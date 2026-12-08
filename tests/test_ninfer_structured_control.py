"""Deterministic cross-stack adapter evidence tests, no historical import or GPU."""
from copy import deepcopy
import json

import pytest

from scripts import ninfer_structured_control as n
from scripts import structured_comparison_diagnostic as s


def plan():
    return {"schema":"nemovox-structured-developmental-diagnostic/v1",
            "controls":n.CONTROLS,"call_limit":4,"scope":"blinded_model_mediated_text_relative_only",
            "schedule":[{"sequence":i,"language":lang,"arm":arm,"owners":s.COHORT[lang]["owners"],
             "request_sha256":lang,"wire_sha256":s.COHORT[lang]["wire"][arm],
             "input":{"messages":[{"role":"system","content":"Instruction"},{"role":"user","content":"Exact alternatives"}],
                      "schema":{"type":"object"}}} for i,(lang,arm) in enumerate(n.BASALT_ORDER,1)]}


def test_schedule_exactly_reverses_stack_language_and_representation_order():
    p=plan()
    tasks=n.tasks_from_plan(p)
    assert [(t["language"],t["arm"]) for t in tasks]==n.NINFER_ORDER
    for t in tasks:
        old=next(r for r in p["schedule"] if (r["language"],r["arm"])==(t["language"],t["arm"]))
        assert t["input"]==old["input"] and t["basalt_wire_sha256"]==old["wire_sha256"]
    p["schedule"][0]["wire_sha256"]="tampered"
    with pytest.raises(ValueError,match="identity"):
        n.tasks_from_plan(p)


def test_expected_body_preserves_exact_text_schema_and_requested_controls():
    arm=plan()["schedule"][0]["input"]
    b=n.expected_body(arm)
    assert b["system"]=="Instruction" and b["messages"]==arm["messages"][1:]
    assert b["output_config"]=={"effort":"xhigh","format":{"type":"json_schema","schema":arm["schema"]}}
    assert b["thinking"]=={"type":"enabled","budget_tokens":1024}
    assert b["max_tokens"]==8192
    bad=deepcopy(arm)
    bad["messages"].append({"role":"system","content":"late"})
    with pytest.raises(ValueError,match="system prefix"):
        n.expected_body(bad)


def test_verify_native_terminal_does_not_fabricate_cache_or_thinking():
    raw={"type":"message","model":"chat","id":"msg-1","stop_reason":"end_turn",
         "usage":{"input_tokens":20,"output_tokens":10},"content":[{"type":"text","text":"{}"}]}
    att={"response_id":"msg-1","stop_reason":"end_turn","max_tokens":8192,
         "thinking_budget_sent":1024,"reasoning_effort_sent":"xhigh","response_format_sent":True,
         "usage":raw["usage"],"response_sha256":n.sha(json.dumps(raw,ensure_ascii=False,sort_keys=True).encode())}
    reply={"choices":[{"finish_reason":"stop","message":{"content":"{}"}}],
           "_client_request_diagnostics":{"protocol":"ninfer_anthropic_messages","completion_attempts":[att]}}
    data=n.verify_normalized(json.dumps(raw).encode(),reply)
    assert data["usage"]==raw["usage"] and "cache_read_input_tokens" not in data["usage"]
    bad=deepcopy(reply);bad["choices"][0]["message"]["content"]="altered"
    with pytest.raises(ValueError,match="projection"):
        n.verify_normalized(json.dumps(raw).encode(),bad)


def test_exact_private_file_and_no_overwrite(tmp_path):
    p=tmp_path/"x"
    n.write(p,b"frozen")
    assert n.exact_file(p,n.sha(b"frozen"))==b"frozen"
    with pytest.raises(FileExistsError):n.write(p,b"replacement")
    with pytest.raises(ValueError,match="hash"):n.exact_file(p,n.sha(b"other"))


def test_native_adapter_digest_tampering_fails():
    raw={"type":"message","model":"chat","id":"msg-1","stop_reason":"end_turn",
         "usage":{"input_tokens":20,"output_tokens":10},"content":[{"type":"text","text":"{}"}]}
    reply={"choices":[{"finish_reason":"stop","message":{"content":"{}"}}],
           "_client_request_diagnostics":{"protocol":"ninfer_anthropic_messages","completion_attempts":[{
               "response_id":"msg-1","response_sha256":"wrong","usage":raw["usage"],
               "stop_reason":"end_turn","max_tokens":8192,"thinking_budget_sent":1024,
               "reasoning_effort_sent":"xhigh","response_format_sent":True}]}}
    with pytest.raises(ValueError,match="identity mismatch"):
        n.verify_normalized(json.dumps(raw).encode(),reply)


def test_current_operator_config_is_exact_and_default_budget_is_not_request_budget():
    # TOML encoder limited to the actual supplied scalar shape, not generation.
    def as_toml(config):
        return "\n".join("["+section+"]\n"+"\n".join(
            key+" = "+json.dumps(value) for key,value in values.items()
        ) for section,values in config.items())
    config=deepcopy(n.CURRENT_CONFIG)
    assert n.admit_current_config(as_toml(config))==config
    assert config["generation"]["thinking_budget"]==16384
    assert n.expected_body(plan()["schedule"][0]["input"])["thinking"]["budget_tokens"]==1024
    config["speculative"]["proposal_head"]="changed"
    with pytest.raises(ValueError,match="launch settings"):
        n.admit_current_config(as_toml(config))
    config=deepcopy(n.CURRENT_CONFIG)
    config["engine"]["device"]=False
    with pytest.raises(ValueError,match="launch settings"):
        n.admit_current_config(as_toml(config))

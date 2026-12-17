"""CPU-only exact admission and context intervention tests."""
import importlib.util
from pathlib import Path
import sys
import json
import pytest

HERE=Path(__file__).resolve().parents[1]/".handoff/issue-113"
sys.path.insert(0,str(HERE))
try:
    import context_qualification as cq
finally:
    sys.path.pop(0)
from nvidia_transcribe.specialist_prompts import hy_mt3_request, plamo_request
from nvidia_transcribe.selected_models import MT


def test_context_only_target_and_owner():
    rows=cq.novel()["rows"]
    item=cq.contextual(rows,1)
    req=item["request"]
    prompt=hy_mt3_request(req,MT["hy_mt3_worker"]["id"])
    payload=json.loads(prompt["messages"][0]["content"].split("\n")[-1])
    assert payload["target"]==rows[1]["source"]
    assert payload["before"]==[rows[0]["source"]]
    assert payload["after"]==[r["source"] for r in rows[2:6]]
    assert "key" not in req and req["owners"]==[{"id":rows[1]["id"],"source":rows[1]["source"]}]
    assert prompt["max_tokens"]==128
    with pytest.raises(ValueError):
        plamo_request(req,MT["plamo_worker"]["id"])


def test_direct_unchanged_and_context_rejects_duplicate():
    rows=cq.novel()["rows"]
    direct=cq.direct(rows[1])["request"]
    assert hy_mt3_request(direct,"model")["messages"][0]["content"] == (
        "Translate the following text into English. Note that you should only output the translated result without any additional explanation:\n"
        +rows[1]["source"])
    req=cq.contextual(rows,1)["request"]
    req["context"]["before"].append(req["owners"][0])
    with pytest.raises(ValueError):
        hy_mt3_request(req,"model")


def test_budget_and_new_control_inventory():
    doc=cq.novel()
    assert len(doc["rows"])==24 and len(doc["keys"])==12
    assert doc["b_indices"]==doc["c_indices"]==list(range(1,24,2))
    assert cq.BUDGET["mt_requests"]==24+48+12
    assert cq.BUDGET["mt_context"]==cq.BUDGET["mt_requests"]*2048
    assert cq.BUDGET["mt_output"]==cq.BUDGET["mt_requests"]*128
    assert cq.BUDGET["review_requests"]==2*(12+12+12)
    assert cq.BUDGET["review_output"]==cq.MAX_REVIEW*cq.CAP


def test_review_preservation_and_guard(tmp_path):
    rows=[{"id":"x","start":0.0,"end":1.0,"source":"甲","english":"A"},
          {"id":"y","start":1.0,"end":2.0,"source":"乙","english":"B"}]
    p=cq.projection(rows)
    changed=[dict(r) for r in p]
    changed[0]["translated_text"]="A revised"
    cq.preserved(p,changed,{"x"})
    changed[1]["translated_text"]="bad"
    with pytest.raises(RuntimeError):
        cq.preserved(p,changed,{"x"})
    guard=cq.ReviewGuard({"x"},tmp_path,tmp_path,float("inf"))
    messages=[{"role":"system","content":"test"},{"role":"user","content":
               json.dumps({"target_utterances":[{"utterance_id":"x"}],
                           "context_before":[],"context_after":[]})}]
    kwargs={"temperature":0.0,"thinking_budget":cq.THINK,"reasoning_effort":"high"}
    projected=guard.admit(messages,cq.CAP,kwargs)
    assert "NOT ASR" in projected[0]["content"]
    with pytest.raises(RuntimeError):
        guard.admit(messages,cq.CAP,kwargs)


def test_proposal_rejects_english_and_retries(tmp_path):
    guard=cq.ReviewGuard({"x"},tmp_path,tmp_path,float("inf"))
    messages=[{"role":"system","content":"test"},{"role":"user","content":json.dumps(
        {"target_utterances":[{"utterance_id":"x","machine_translation":"leak"}],
         "context_before":[],"context_after":[]})}]
    kwargs={"temperature":0.0,"thinking_budget":cq.THINK,"reasoning_effort":"high"}
    with pytest.raises(RuntimeError):
        guard.admit(messages,cq.CAP,kwargs)
    with pytest.raises(RuntimeError):
        guard.admit(messages,cq.CAP,dict(kwargs,retry_max_tokens=4096))

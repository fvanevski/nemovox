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
    assert cq.BUDGET["review_requests"]==2*(24+24+12)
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
    guard=cq.ReviewGuard(rows,{"x"},tmp_path,tmp_path,float("inf"))
    mask=lambda r: {k:v for k,v in r.items() if k!="machine_translation"}
    messages=[{"role":"system","content":"test"},{"role":"user","content":
               json.dumps({"target_utterances":[mask(guard.entries[0])],
                           "context_before":[],"context_after":[mask(guard.entries[1])]})}]
    kwargs={"temperature":0.0,"thinking_budget":cq.THINK,"reasoning_effort":"high"}
    projected=guard.admit(messages,cq.CAP,kwargs)
    assert "NOT ASR" in projected[0]["content"]
    with pytest.raises(RuntimeError):
        guard.admit(messages,cq.CAP,kwargs)


def test_proposal_rejects_english_and_retries(tmp_path):
    rows=[{"id":"x","start":0.0,"end":1.0,"source":"甲","english":"A"}]
    guard=cq.ReviewGuard(rows,{"x"},tmp_path,tmp_path,float("inf"))
    messages=[{"role":"system","content":"test"},{"role":"user","content":json.dumps(
        {"target_utterances":[guard.entries[0]],
         "context_before":[],"context_after":[]})}]
    kwargs={"temperature":0.0,"thinking_budget":cq.THINK,"reasoning_effort":"high"}
    with pytest.raises(RuntimeError):
        guard.admit(messages,cq.CAP,kwargs)
    with pytest.raises(RuntimeError):
        guard.admit(messages,cq.CAP,dict(kwargs,retry_max_tokens=4096))


def test_real_review_reducer_against_guard(tmp_path):
    """Exercise actual proposal/comparison payloads, not a hand-shaped facsimile."""
    from nvidia_transcribe.translation_review import TranslationReviewConfig,review_translated_utterances
    rows=[{"id":"before","start":0.0,"end":1.0,"source":"他叫林照。","english":"His name is Lin Zhao."},
          {"id":"target","start":1.0,"end":2.0,"source":"林照到了。","english":"The light arrived."},
          {"id":"after","start":2.0,"end":3.0,"source":"快请药师进来。","english":"Invite the apothecary in."}]
    guard=cq.ReviewGuard(rows,{"target"},tmp_path,tmp_path,float("inf"))
    cfg=TranslationReviewConfig(profile="balanced",batch_size=1,max_tokens=cq.CAP,
            thinking_budget=cq.THINK,reasoning_effort="high",max_evidence_requests_per_batch=0)
    class Fake:
        def complete(self,*,messages,max_tokens,**kwargs):
            kwargs=cq.qualification_controls(kwargs)
            messages=guard.admit(messages,max_tokens,kwargs)
            payload=json.loads(messages[1]["content"])
            assert "NOT ASR" in messages[0]["content"]
            stage=guard.active[1]
            guard.active=None
            if stage=="proposal":
                result={"reviews":[{"utterance_id":"target","corrected_text":"Lin Zhao has arrived.",
                                   "reason":"The preceding source identifies his personal name."}]}
            else:
                result={"decisions":[{"utterance_id":"target","choice":"proposal","reason":"Correct referent."}]}
            return {"choices":[{"finish_reason":"stop","message":{"content":json.dumps(result)}}]}
    inputs=cq.projection(rows)
    out,summary=review_translated_utterances(inputs,source_language="zh",config=cfg,
                 text_client=Fake(),target_utterance_ids={"target"},resume=False)
    cq.preserved(inputs,out,{"target"})
    assert summary["status"]=="completed", summary["errors"]
    assert summary["reviewed"]==1 and out[1]["translated_text"]=="Lin Zhao has arrived."
    assert guard.seen=={("target","proposal"),("target","comparison")}


def test_mt_guard_snapshot_and_no_fallback(tmp_path):
    from types import SimpleNamespace
    rows=cq.novel()["rows"]
    items=[cq.contextual(rows,1)]
    guard=cq.MTGuard(items,float("inf"),tmp_path)
    # Avoid nonfinite monotonic arithmetic in the real guard.
    import time
    guard.deadline=time.monotonic()+600
    hy=SimpleNamespace(adapter="hy_mt3_worker",name="hy_mt3_local")
    plamo=SimpleNamespace(adapter="plamo_worker",name="plamo_local")
    items[0]["request"]["context"]["before"][0]["source"]="mutated"
    with pytest.raises(RuntimeError):
        guard.reserve(hy,items)
    original=guard.items
    with pytest.raises(RuntimeError):
        guard.reserve(plamo,original)
    guard.reserve(hy,original)
    with pytest.raises(RuntimeError):
        guard.reserve(hy,original)


def test_canonical_optional_retry_suppression_is_qualification_only():
    from nvidia_transcribe.ninfer_messages_client import QUALITY_RETRY_TOKENS
    original={"retry_max_tokens":QUALITY_RETRY_TOKENS,"temperature":0.0}
    assert cq.qualification_controls(original)=={"temperature":0.0}
    assert original["retry_max_tokens"]==QUALITY_RETRY_TOKENS
    with pytest.raises(RuntimeError):
        cq.qualification_controls({"retry_max_tokens":4096})

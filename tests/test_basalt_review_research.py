"""CPU-only regressions for the research transport and prospective matrix."""
import copy
import json
import time

import pytest

from scripts import basalt_review_client as b
from scripts import evaluate_basalt_review as ev
from scripts import qualify_basalt_protocol as probe
from nvidia_transcribe.resource_lifecycle import ResourceLifecycleError


def metrics(n,prompt=0,reused=0,output=0,rows=None):
    return {"engine":{"model":"chat","max_context":262144,"version":"0.7.0","spec":8,"kv":"int8"},
        "live":{"state":"idle","queued":0,"queue":[],"slots":{"total":1,"active":0,"queue_depth":0}},
        "totals":{"since":123,"requests":n,"prompt":prompt,"reused":reused,"written":output},
        "requests":rows or []}


def pair(finish="stop",stop="end_turn"):
    row={"id":"r_0001","path":"/v1/messages","slot":0,"time":100.5,"finish":finish,
         "prompt_tokens":25000,"reused":20000,"output_tokens":400}
    wire={"type":"message","role":"assistant","model":"chat","id":"msg_1","stop_reason":stop,
          "content":[{"type":"text","text":'{"label":"ok"}'}],
          "usage":{"input_tokens":5000,"cache_read_input_tokens":20000,"output_tokens":400}}
    return metrics(0),metrics(1,25000,20000,400,[row]),wire


def test_cached_native_correlation():
    before,after,wire=pair()
    summary,answer,row=b.correlate(before,after,wire,8192,100,101)
    assert summary["prompt_tokens"]==25000 and summary["cached_tokens"]==20000
    assert summary["reported_thinking_tokens"] is None
    assert row["id"]=="r_0001" and answer=='{"label":"ok"}'


@pytest.mark.parametrize("finish",["error","cancel","disconnect","length"])
def test_native_failure_never_admits_wire_stop(finish):
    before,after,wire=pair(finish)
    with pytest.raises(ResourceLifecycleError):b.correlate(before,after,wire,8192,100,101)


def test_length_is_not_complete():
    before,after,wire=pair("length","max_tokens")
    assert b.correlate(before,after,wire,8192,100,101)[0]["wire_truncated"]


@pytest.mark.parametrize("mutation",["extra","counter","cache","path","slot","time","epoch","busy","history"])
def test_ambiguous_native_receipt_rejected(mutation):
    before,after,wire=pair()
    if mutation=="extra":after["totals"]["requests"]=2;after["requests"][0]["id"]="r_0002"
    elif mutation=="counter":after["totals"]["written"]=401
    elif mutation=="cache":wire["usage"]["cache_read_input_tokens"]=19999
    elif mutation=="path":after["requests"][0]["path"]="/v1/chat/completions"
    elif mutation=="slot":after["requests"][0]["slot"]=1
    elif mutation=="time":after["requests"][0]["time"]=200
    elif mutation=="epoch":after["totals"]["since"]=124
    elif mutation=="busy":after["live"]["slots"]["active"]=1
    else:
        before=copy.deepcopy(after);after["totals"].update(requests=2,prompt=50000,reused=40000,written=800)
        after["requests"][0]["id"]="r_0002"
    with pytest.raises(ResourceLifecycleError):b.correlate(before,after,wire,8192,100,101)


def test_full_prompt_capacity_counts_cached():
    before,after,wire=pair()
    with pytest.raises(ResourceLifecycleError):b.correlate(before,after,wire,240000,100,101)


def test_log_requires_actual_native_terminal_and_explicit_clamp():
    _,after,_=pair()
    row=after["requests"][0]
    log=b"[server] s1 done  pp=25000/20000c 0.1s tg=400 550t/s end=stop\n"
    assert b.log_projection(log,row,8192,2048)["effective_thinking_cap"]==2048
    with pytest.raises(ResourceLifecycleError):b.log_projection(log+log,row,8192,2048)
    clamp=b"[server] thinking budget 240 tokens, output cap 512 (answer-room auto)\n[server] thinking budget reached (240 tokens), wrapping up\n"+log
    with pytest.raises(ResourceLifecycleError):b.log_projection(clamp,row,512,2048)
    got=b.log_projection(clamp,row,512,2048,admission=True)
    assert got["effective_thinking_cap"]==240 and got["budget_reached_tokens"]==240


def test_budget_charges_retry_and_poison_blocks_reacquisition():
    budget=b.Budget(2,24576,60)
    budget.charge(8192);budget.charge(16384)
    with pytest.raises(ResourceLifecycleError):budget.charge(1)
    budget.poison(RuntimeError("unknown transport outcome"))
    with pytest.raises(ResourceLifecycleError):budget.check()


def test_wire_normalizes_explicit_controls_and_disables_thinking():
    fmt={"type":"json_schema","schema":{"type":"object"}}
    messages=[{"role":"system","content":"rules"},{"role":"user","content":"data"}]
    body,images=b.wire_body(messages,8192,2048,"xhigh",fmt,0.)
    assert body["system"]=="rules" and body["output_config"]["effort"]=="xhigh"
    assert body["thinking"]=={"type":"enabled","budget_tokens":2048} and not images
    assert b.wire_body(messages,512,0,"none",fmt,0.)[0]["thinking"]=={"type":"disabled"}
    with pytest.raises(ResourceLifecycleError):b.wire_body(messages,8192,0,"xhigh",fmt,0.)


def test_four_arms_and_matrix():
    records=[{"language":lang,"id":f"{lang}{i}"} for lang in ("fr","ja","zh") for i in range(2)]
    m=ev.matrix(records)
    assert len(m)==24 and len({(x["recording"],x["arm"]) for x in m})==24
    for arm in ev.ARMS:
        cfg=ev.policy(arm,"id","http://127.0.0.1:18081/v1")
        p=ev.review._proposal_controls(cfg);c=ev.review._comparison_controls(cfg)
        assert (p.thinking_budget,p.max_tokens,p.retry_max_tokens)==(
            (2048,8192,16384) if arm.endswith("0") else (8192,16384,32768))
        assert (c.thinking_budget,c.max_tokens,c.retry_max_tokens)==(
            (1024,8192,None) if arm.endswith("0") else (4096,16384,None))
        assert cfg.max_evidence_requests_per_batch==3 and cfg.semantic_processing.interpretation=="off"


def test_release_cannot_be_satisfied_by_unadmitted_probe():
    plan={"source":{"commit":"a"*40},"runtime":{"basalt_identity":"identity"}}
    admission={"schema":"nemovox-basalt-targeted-admission/v1","source":plan["source"],"basalt_identity":"identity",
               "cache_hit_observed":True,"binding_budget_observed":True,
               "budget":{"failed":None,"posts":3}}
    release={"schema":"nemovox-basalt-screening-release/v1","plan_sha256":"p",
             "admission_sha256":"a","source_commit":"a"*40,"decision":"AUTHORIZED_FROZEN_SCREENING",
             "criteria":{"quality_cost_ceiling_ratio":1.25,"efficiency_max_ratio":0.8,"hard_integrity_required":True},
             "central_record":"decision record"}
    ev.validate_release(plan,admission,release,"p","a")
    for field in ("cache_hit_observed","binding_budget_observed"):
        bad={**admission,field:False}
        with pytest.raises(ValueError):ev.validate_release(plan,bad,release,"p","a")
    with pytest.raises(ValueError):ev.validate_release(plan,admission,release,"other","a")


def test_inventory_rejects_duplicate_or_reference_contamination():
    recs=[{"id":f"{lang}{i}","recording_group":f"{lang}{i}","language":lang,
           "media":{"sha256":f"{lang}{i}"},"selected_ids":list(range(12))}
          for lang in ("fr","ja","zh") for i in range(2)]
    ev.validate_records(recs)
    recs[1]["media"]["sha256"]=recs[0]["media"]["sha256"]
    with pytest.raises(ValueError):ev.validate_records(recs)
    with pytest.raises(ValueError):ev.admit_record({"reference":"answer key"})


def test_blind_identical_allocation_is_one_alternative():
    from scripts.assess_basalt_screening import blind_unit
    rec={"id":"fr1","language":"fr"}
    row={"id":"a","source_text":"Le livre.","source_start":0.,"source_end":1.,"speaker_id":"s",
         "timestamp_provenance":{"native_event_index":0}}
    value=[{"id":"a","english":"The book."}]
    packet,key=blind_unit(rec,"integrated",["a"],{"a":row},
                          {"N0":value,"B0":value,"B1":None})
    assert len(packet["alternatives"])==1 and key["owners"]["N0"]==key["owners"]["B0"]
    assert key["owners"]["B1"] is None and "owners" not in packet


def test_native_log_accepts_reported_expert_cache_fields():
    _,after,_=pair()
    log=b"[server] s1 done  pp=25000/20000c 0.1s tg=400 550t/s end=stop  hit=99.1%  pcie=0.4%  ssd=0.5%\n"
    assert b.log_projection(log,after["requests"][0],8192,2048)["effective_thinking_cap"]==2048


def test_research_client_retries_only_proven_length(tmp_path,monkeypatch):
    class Install:
        identity="test"
        receipt={}
    budget=b.Budget(3,32768,60)
    client=b.BasaltClient(Install(),tmp_path/"wire",budget)
    seen=[]
    def attempt(body,**kwargs):
        seen.append(body["max_tokens"])
        budget.charge(body["max_tokens"])
        length=len(seen)==1
        return {"wire_truncated":length,"wire_complete":not length,
                "prompt_tokens":100,"completion_tokens":200,"reported_thinking_tokens":None,
                "stop":"max_tokens" if length else "end_turn"}, "answer","",{}
    monkeypatch.setattr(client,"_attempt",attempt)
    reply=client.complete(messages=[{"role":"user","content":"data"}],max_tokens=8192,
                         response_format={"type":"json_schema","schema":{"type":"object"}},
                         reasoning_effort="xhigh",thinking_budget=2048,retry_max_tokens=16384)
    assert seen==[8192,16384] and reply["choices"][0]["finish_reason"]=="stop"
    assert budget.posts==2


def test_research_unknown_attempt_is_never_replayed(tmp_path,monkeypatch):
    class Install:
        identity="test"
        receipt={}
    budget=b.Budget(3,32768,60)
    client=b.BasaltClient(Install(),tmp_path/"wire",budget)
    seen=[]
    def attempt(body,**kwargs):
        budget.charge(body["max_tokens"]);seen.append(body["max_tokens"])
        raise RuntimeError("ambiguous transport")
    monkeypatch.setattr(client,"_attempt",attempt)
    args=dict(messages=[{"role":"user","content":"data"}],max_tokens=8192,
              response_format={"type":"json_schema","schema":{"type":"object"}},
              reasoning_effort="xhigh",thinking_budget=2048,retry_max_tokens=16384)
    for _ in range(2):
        with pytest.raises(ResourceLifecycleError):client.complete(**args)
    assert seen==[8192] and budget.failed is not None

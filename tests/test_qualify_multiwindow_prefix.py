from copy import deepcopy
import json

import pytest

from scripts.qualify_multiwindow_prefix import (split_comparison, variant, opportunity,
    schedule, ORDER, MIN_PREFIX_BYTES, MAX_POSTS, MAX_CAP, verified_record_projection)
from nvidia_transcribe.review_execution import keyed_schema
from nvidia_transcribe.ninfer_messages_client import wire_body, wire_bytes


def fixture(windows=4, size=13000):
    context={"coverage":"complete","total_occurrences":1,"included_occurrences":1,
             "dialogue":[["context",None,0,1,"é"*size,"English"]]}
    result=[]
    for n in range(windows):
        uid=f"u{n}"
        aliases,schema=keyed_schema([uid])
        payload={"recording_context":context,"ordered_passage":[
            {"key":"d01","atomic":False,"constituents":[{
                "utterance_id":uid,"source_text":"source",
                "machine_translation":"original","proposed_translation":"proposal"}]}]}
        cmp=wire_body([{"role":"system","content":"Compare exact alternatives."},
                       {"role":"user","content":json.dumps(payload,ensure_ascii=False,separators=(",",":"))}],
                      8192,1024,"low",{"type":"json_schema","schema":schema},0.0)[0]
        ps={"type":"object","properties":{"reviews":{"items":{"properties":{"utterance_id":{"enum":[uid]}}}}}}
        prop=wire_body([{"role":"system","content":"Propose from source."},
                        {"role":"user","content":json.dumps({"target":uid})}],
                       8192,2048,"low",{"type":"json_schema","schema":ps},0.0)[0]
        for i,(stage,body) in enumerate((("proposal",prop),("comparison",cmp))):
            row={"stage":stage,"base_record":str(n),"max_tokens":8192,"constraint_complete":True,
                 "stop_reason":"end_turn","cached_prompt_tokens":0,"prompt_tokens":15000,
                 "computed_prefill_tokens":15000,"native_request_id":2*n+i+1,
                 "logical_ref":f"{n}-{i}"}
            result.append((row,body))
    return result


def test_split_preserves_exact_json_text_and_other_fields():
    seq=fixture()
    body=seq[1][1]
    original=deepcopy(body)
    prefix,tail=split_comparison(body)
    assert prefix.endswith("}") and tail.startswith(",")
    assert prefix+tail==body["messages"][0]["content"]
    a,u,m=[variant(body,"comparison",arm) for arm in ("A","U","M")]
    assert a==original==body
    assert [b["text"] for b in u["messages"][0]["content"]]==[prefix,tail]
    assert m["messages"][0]["content"][0].pop("cache_control")=={"type":"ephemeral"}
    assert u==m
    assert variant(seq[0][1],"proposal","M")==seq[0][1]
    for b in (u,m):
        assert {k:v for k,v in b.items() if k!="messages"}=={k:v for k,v in original.items() if k!="messages"}


def test_opportunity_schedule_exact_and_bounded():
    seq=fixture()
    report=opportunity(seq)
    assert report["windows"]==4 and report["stable_context_prefix_bytes"]>=MIN_PREFIX_BYTES
    sessions,posts,cap=schedule(seq)
    assert [s["arm"] for s in sessions]==list(ORDER)
    assert posts==MAX_POSTS==48 and cap==MAX_CAP==393216
    for s in sessions:
        assert all(c["wire"]==c["control"] for c in s["calls"] if c["stage"]=="proposal")
        for c in s["calls"]:
            assert c["control_sha256"] and c["wire_sha256"]


def test_three_window_budget():
    seq=fixture(3)
    assert opportunity(seq)["windows"]==3
    _,posts,cap=schedule(seq)
    assert posts==36 and cap==294912


def test_reject_small_context_and_system_divergence():
    with pytest.raises(ValueError,match="insufficient_repeated_context_byte_opportunity"):
        opportunity(fixture(size=100))
    seq=fixture()
    seq[3][1]["system"]+=" changed"
    with pytest.raises(ValueError,match="comparison_prefix_or_thinking_differs"):
        opportunity(seq)


def test_reject_context_change_and_missing_original_wire():
    seq=fixture()
    obj=json.loads(seq[3][1]["messages"][0]["content"])
    obj["recording_context"]["dialogue"][0][4]+=" changed"
    seq[3][1]["messages"][0]["content"]=json.dumps(obj,ensure_ascii=False,separators=(",",":"))
    with pytest.raises(ValueError,match="comparison_prefix_or_thinking_differs"):
        opportunity(seq)
    seq=fixture()
    seq[2]=(seq[2][0],None)
    with pytest.raises(ValueError,match="wire_or_cap_unadmitted"):
        opportunity(seq)


def test_reject_nonleading_or_inconsistent_context():
    body=fixture()[1][1]
    text=json.loads(body["messages"][0]["content"])
    body["messages"][0]["content"]=json.dumps({"first":1,**text},separators=(",",":"))
    with pytest.raises(ValueError,match="recording_context_not_leading"):
        split_comparison(body)
    text["recording_context"]["coverage"]="bounded"
    body["messages"][0]["content"]=json.dumps(text,separators=(",",":"))
    with pytest.raises(ValueError,match="invalid_leading_context"):
        split_comparison(body)


def test_reject_missing_native_preimage(tmp_path):
    log=tmp_path/"log.jsonl"
    log.write_bytes(b'{"event":"request_start"}\n{"event":"request_done"}\n')
    with pytest.raises(ValueError,match="native_start_done_complete_hash_join"):
        verified_record_projection([{"native_start_sha256":"0"*64,"native_log_sha256":"1"*64}],log)


def test_identical_bounded_context_can_qualify_without_changing_evidence():
    seq=fixture()
    for r,b in seq:
        if r["stage"]=="comparison":
            data=json.loads(b["messages"][0]["content"])
            data["recording_context"].update(coverage="bounded",total_occurrences=100)
            b["messages"][0]["content"]=json.dumps(data,ensure_ascii=False,separators=(",",":"))
    assert opportunity(seq)["recording_context_coverage"]=="bounded"
    u=variant(seq[1][1],"comparison","U")
    assert "".join(p["text"] for p in u["messages"][0]["content"])==seq[1][1]["messages"][0]["content"]


def test_cost_projection_separates_marker_utility_from_unmarked_gate():
    from scripts.qualify_multiwindow_prefix import cost_projection
    sessions,posts,cap=schedule(fixture())
    summary=[]
    for spec in sessions:
        arm=spec["arm"]
        rows=[]
        for i,c in enumerate(spec["calls"]):
            hit=4000 if arm=="M" and i>1 and c["stage"]=="comparison" else 0
            rows.append({"stage":c["stage"],"application_check":"PASS_SCOPED",
                         "receipt":{"request_sha256":c["wire_sha256"],"constraint_complete":True,
                             "prompt_tokens":10000,"cached_prompt_tokens":hit,
                             "computed_prefill_tokens":10000-hit,"output_tokens":1000,
                             "model_thinking_tokens":500,"thinking_control_tokens":10,
                             "wall_s":.8 if arm=="M" else 1.0}})
        summary.append({"arm":arm,"rep":spec["rep"],"rows":rows,
                        "owned_stage_receipts":[{"wall_s":18.0 if arm=="M" else 20.0,
                            "startup_s":10.0,"sampled_owned_peak_mib":27000,
                            "gpu_restored":True,"stage_completed":True}]})
    report=cost_projection({"schedule":sessions},summary)
    assert report["U_M_prompt_count_parity"]
    assert report["marker_mechanism_gate"]
    assert report["M_numeric_qualification"]
    assert not report["U_numeric_qualification"]
    assert report["incremental_later_comparison_cached_tokens_per_rep"]==[12000,12000]
    assert report["arm_totals"]["M"]["full"]["computed_prefill_tokens"]==136000
    # A numerical pass never automatically qualifies semantics.
    assert report["semantic_acceptance"]=="NOT_ADJUDICATED"
    summary[2]["rows"][1]["receipt"]["prompt_tokens"]+=1
    assert not cost_projection({"schedule":sessions},summary)["M_numeric_qualification"]

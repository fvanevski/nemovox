import json

import pytest

from nvidia_transcribe import review_evidence
from scripts import diagnose_source_uncertainty as b
from test_recording_review import row, visual_fixture, FixtureVision, caption_only_body, evidence_request


def terminal():
    result={k:"a"*64 for k in ("request_sha256","response_sha256","native_start_sha256","native_log_sha256")}
    result.update(session_id="session-1",client_request_id="nemovox-1",response_id="msg-1",
                  http_request_id="http-1",server_instance_id="server-1",
                  native_request_id=7,engine_request_id=8,max_tokens=3072,thinking_budget_sent=1024,
                  prompt_tokens=150,uncached_prompt_tokens=100,cached_prompt_tokens=50,
                  output_tokens=60,computed_prefill_tokens=100,model_thinking_tokens=30,
                  thinking_control_tokens=2,reported_thinking_tokens=32,wall_s=1.5,
                  stop_reason="end_turn",native_finish_reason="stop_token",
                  reasoning_effort_sent="xhigh",application_validity_assessed=False,
                  secret="must-not-copy",reasoning_content="must-not-copy")
    return result


@pytest.mark.parametrize("failure",["empty","malformed_json","length","unbound_frame"])
def test_rejected_visual_terminal_preserved_without_evidence(tmp_path,monkeypatch,failure):
    rows=[row(0,"杯子。","Cup.",start=1,end=2)]
    uid=rows[0]["id"]
    class Vision(FixtureVision):
        def complete(self,**kw):
            response=super().complete(**kw)
            if failure=="malformed_json":
                response["choices"][0]["message"]["content"]="{"
            if failure=="length":
                response["choices"][0]["finish_reason"]="length"
            response["_client_request_diagnostics"]={"completion_attempts":[terminal()],
                                                    "raw_response":"must-not-copy"}
            return response
    body=caption_only_body()
    if failure=="empty":
        body["visible_text"]=[]
    if failure=="unbound_frame":
        body["visible_text"][0]["frame_ids"]=["unknown"]
    vision=Vision(body)
    provider=visual_fixture(tmp_path,monkeypatch,rows,vision)
    request={k:v for k,v in evidence_request(uid).items() if k!="reason"}
    obs=provider.collect(uid,request)
    assert obs["status"]=="acquisition_failed"
    assert "observation_sha256" not in obs and provider.cache=={}
    receipt=obs["model_receipt"]
    assert receipt["application_validity"]=="rejected"
    assert receipt["accounting_status"]=="native_terminal_retained"
    actual,=receipt["completion_attempts"]
    assert actual["native_request_id"]==7 and actual["wall_s"]==1.5
    assert actual["uncached_prompt_tokens"]+actual["output_tokens"]==160
    assert "must-not-copy" not in json.dumps(receipt)
    provider.restore(obs)
    assert provider.cache=={} and len(vision.calls)==1


def test_receipt_unknown_is_not_zero_or_observation():
    bad=terminal()
    bad["prompt_tokens"]=99
    for response in ({},{"_client_request_diagnostics":{"completion_attempts":[bad]}}):
        receipt=review_evidence.rejected_visual_receipt(response)
        assert receipt["accounting_status"]=="unavailable"
        assert receipt["application_validity"]=="rejected"
        assert receipt["completion_attempts"]==[]


def test_exact_pcm_reuse_requires_original_language_and_same_bytes():
    old={"artifact":"retained","key":{"identity":{"model":"fixture"},"inputs":{"language":"zh"},
            "pcm_sha256":{"w":"a"*64}},"result":{"w":{"language":"zh","segments":[]}}}
    result=b.exact_reuse([old],"a"*64)
    assert result["kind"]=="retained_independent_model" and result["prior_id"]=="w"
    assert b.exact_reuse([old],"b"*64) is None
    assert b.exact_reuse([{**old,"key":{**old["key"],"inputs":{"language":"ja"}}}],"a"*64) is None


def test_frozen_nomination_geometry_and_no_fabricated_gap():
    rows=[{"id":f"u{i}","source_start":i*3.0,"source_end":i*3.0+1} for i in range(10)]
    records=[]; nominations=[]
    for i in range(14):
        kind="source_hypothesis" if i<10 else "reference_gap"
        uid=f"case-{i}"
        record={"id":uid,"occurrence":f"u{i}" if i<10 else None,"gap":{"start":40+i,"end":41+i}}
        sha=b.raw_sha(json.dumps(record).encode())
        records.append({"line":i+1,"sha256":sha,"record":record})
        nominations.append({"id":uid,"kind":kind,"class":"fixture",
            "records":[{"member":"findings.jsonl","line":i+1,"sha256":sha}],
            "source_ids":[f"u{i}"] if i<10 else [],
            "gap_fields":None if i<10 else {"record":0,"start":["gap","start"],"end":["gap","end"]}})
    cases=b.make_cases(nominations,{"findings.jsonl":records},rows,100,[])
    assert len(cases)==14 and cases[0]["clip_interval_s"]==[0,3]
    assert cases[-1]["core_interval_s"]==[53,54]
    bad=[*nominations[:-1],{**nominations[-1],"gap_fields":{"record":0,"start":["missing"],"end":["gap","end"]}}]
    with pytest.raises(ValueError):
        b.make_cases(bad,{"findings.jsonl":records},rows,100,[])
    with pytest.raises(ValueError):
        b.make_cases(nominations[:-1],{"findings.jsonl":records},rows,100,[])


def test_unverified_model_label_does_not_claim_source_truth():
    plan={"cases":[{"id":"a"}]}
    blind={"observations":{"a":{"kind":"unavailable_geometry"}}}
    labels={"schema":b.SCHEMA,"blind_sha256":"x","assessor":"fixture","assessed_independent_before_baseline":True,
            "cases":[{"id":"a","assessment":"unverified","spoken_class":"unresolved",
                      "source_observation":"unavailable","basis":"No independent audio","boundary":"unresolved"}]}
    assert b.validate_assessments(plan,blind,labels,"x")["source_truth_accepted"] is False
    labels["cases"][0]["assessment"]="independent_model_support"
    with pytest.raises(ValueError):
        b.validate_assessments(plan,blind,labels,"x")

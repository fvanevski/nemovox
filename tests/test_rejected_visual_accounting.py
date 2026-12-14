import json

import pytest

from nvidia_transcribe import review_evidence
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


def test_rejected_visual_terminal_is_persisted_but_not_admitted(tmp_path,monkeypatch):
    from test_recording_review import Model, run, config
    from nvidia_transcribe.resource_lifecycle import ResourceLifecycleError
    rows=[row(0,"杯子。","Cup.",start=1,end=2)]
    uid=rows[0]["id"]
    class Vision(FixtureVision):
        def complete(self,**kwargs):
            response=super().complete(**kwargs)
            response["_client_request_diagnostics"]={"completion_attempts":[terminal()]}
            return response
    vision=Vision({"observations":[],"visible_text":[]})
    provider=visual_fixture(tmp_path,monkeypatch,rows,vision)
    model=Model(lambda target,p:{"corrected_text":"The cup.","evidence_request":evidence_request(uid)})
    checkpoint=tmp_path/"progress.json"
    out,report=run(rows,model,cfg=config(batch_size=1),evidence_provider=provider,checkpoint_path=checkpoint)
    assert report["status"]=="completed_with_deferred_evidence"
    assert out[0]["translated_text"]=="Cup." and len(model.calls)==1 and len(vision.calls)==1
    observation=out[0]["translation_review_evidence"]
    assert observation["status"]=="acquisition_failed"
    assert report["supplementary_evidence"]==[observation]
    wrapped=next(iter(json.loads(checkpoint.read_text())["records"].values()))
    assert wrapped["record"]["entries"][uid]["supplementary_observation"]==observation
    assert observation["model_receipt"]["completion_attempts"][0]["native_request_id"]==7
    assert "model_receipt" not in json.dumps(model.calls)
    provider=visual_fixture(tmp_path,monkeypatch,rows,
              FixtureVision(error=ResourceLifecycleError("ninfer_native_attempt_unverified")))
    with pytest.raises(ResourceLifecycleError):
        provider.collect(uid,{k:v for k,v in evidence_request(uid).items() if k!="reason"})

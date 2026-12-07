"""Novel preparation and structured findings, with no GPU calls."""
from copy import deepcopy
import json

import pytest

from scripts.novel_comparison import (
    representation_arms, decode_structured, CaptureClient, ComparisonPrepared,
    PreparationLimit, validate_labels, LABEL_SCHEMA, CAP,
)
from test_comparison_order_preparation import mixed_request
from test_comparator_ownership_experiment import reply
from review_fakes import assessment
from nvidia_transcribe.review_execution import comparison_ownership, keyed_decisions


def fixture_arms():
    request = mixed_request()
    return representation_arms(request["messages"],request["schema"])[0]


def test_isolated_order_and_structured_representation():
    arms = fixture_arms()
    a,b,d = (arms[k] for k in ("A","B","D"))
    assert a["schema"] == b["schema"]
    assert a["messages"][0] == b["messages"][0]
    assert b["messages"][1:] == d["messages"][1:]
    assert a["messages"] != b["messages"]
    for k,value in b["schema"]["properties"]["decisions"]["properties"].items():
        new=d["schema"]["properties"]["decisions"]["properties"][k]["properties"]["findings"]["items"]
        assert set(new["required"]) == set(new["properties"])
        assert len(new["required"]) == len(set(new["required"])) == 9
        assert "materiality" not in value["properties"]["findings"]["items"]["properties"]


def test_extended_decoder_preserves_strict_choice_and_rejects_bad_fields():
    arms=fixture_arms()
    b,d=arms["B"],arms["D"]
    aliases,_,_=comparison_ownership(json.loads(b["messages"][-1]["content"]),b["schema"])
    base={k:assessment("proposal","Test") for k in aliases}
    extended=deepcopy(base)
    for item in extended.values():
        for f in item["findings"]:
            f.update(criterion_type="readability" if f["dimension"]=="readability" else "predicate",
                     materiality="immaterial",original_basis="Original meaning",proposal_basis="Proposal meaning")
    def response(values):
        return reply(json.dumps({"decisions":values}))
    choices, findings=decode_structured(response(extended),aliases,d["schema"])
    assert choices == keyed_decisions(response(base),aliases)
    assert all(f["materiality"]=="immaterial" for item in findings.values() for f in item["findings"])
    first=next(iter(extended.values()))["findings"][0]
    first["materiality"]="critical"
    with pytest.raises(ValueError,match="structured finding"):
        decode_structured(response(extended),aliases,d["schema"])


class Client:
    def __init__(self): self.calls=[]
    def complete(self,**kwargs):
        self.calls.append(kwargs)
        return {"_client_request_diagnostics":{"completion_attempts":[{}]}}


def test_capture_never_sends_comparison():
    client=Client()
    wrapped=CaptureClient(client)
    arm=fixture_arms()["A"]
    with pytest.raises(ComparisonPrepared):
        wrapped.complete(messages=arm["messages"], response_format={"type":"json_schema","schema":arm["schema"]},strict_reasoning_effort=True,
                         max_tokens=CAP,thinking_budget=1024,reasoning_effort="xhigh",temperature=0)
    assert client.calls==[] and wrapped.captured["messages"]==arm["messages"]


def test_proposal_budget_and_unknown_route_stop_without_dispatch():
    client=Client()
    wrapped=CaptureClient(client)
    kw=dict(response_format={"type":"json_schema","schema":{"properties":{"reviews":{}}}},strict_reasoning_effort=True,max_tokens=CAP,
            thinking_budget=2048,reasoning_effort="xhigh",temperature=0)
    wrapped.complete(**kw);wrapped.complete(**kw)
    with pytest.raises(PreparationLimit):
        wrapped.complete(**kw)
    with pytest.raises(PreparationLimit):
        wrapped.complete(**{**kw,"response_format":{"type":"json_schema","schema":{"properties":{"other":{}}}}})
    assert len(client.calls)==2


def test_label_binding_and_propositions_no_certification():
    cases={"cases":[{"case_id":"x"}]}
    labels={"schema":LABEL_SCHEMA,"cases_sha256":"frozen","assessor":{
        "id":"reviewer","competence":"declared","independence":"declared","evidence_scope":"source text"},
        "labels":[{"case_id":"x","A":"adequate","B":"material_defect","source_assessment":"supported",
                   "rationale":"test fixture","propositions":[{"criterion_type":"speech_act","proposition":"A question",
                   "source_basis":"fixture","materiality":"material","A":"supported","B":"deficient"}]}]}
    assert validate_labels(cases,labels,"frozen")["labeled"]==1
    with pytest.raises(ValueError,match="binding"):
        validate_labels(cases,labels,"wrong")
    labels["labels"][0]["propositions"]*=2
    with pytest.raises(ValueError,match="Duplicate proposition"):
        validate_labels(cases,labels,"frozen")


def test_canonical_proposal_path_stops_before_comparison_and_preserves_progress(tmp_path):
    from test_recording_review import row, Model, config
    from nvidia_transcribe.translation_review import review_translated_utterances
    from nvidia_transcribe.semantic_processing import SemanticProcessingConfig, StageInference
    from nvidia_transcribe.review_execution import ReviewProgress
    from scripts.novel_comparison import frozen_cases, first_complete_batch

    class NativeFake(Model):
        def complete(self,**kw):
            result=super().complete(**kw)
            result["_client_request_diagnostics"]={"completion_attempts":[{"stop_reason":"end_turn"}]}
            return result
    rows=[row(0,"明天回来。","Come back today."),
          row(1,"好吗？","All right?",speaker="S02")]
    before=deepcopy(rows)
    client=NativeFake(lambda target,p: {"corrected_text":"Come back tomorrow."
                          if target["utterance_id"]==rows[0]["id"] else "All right?"})
    capture=CaptureClient(client)
    cfg=config(max_tokens=CAP,max_evidence_requests_per_batch=0,
          semantic_processing=SemanticProcessingConfig(proposal=StageInference("xhigh",2048,CAP),
              comparison=StageInference("xhigh",1024,CAP)))
    selected=first_complete_batch(rows)
    path=tmp_path/"proposal.json"
    with pytest.raises(ComparisonPrepared):
        review_translated_utterances(rows,source_language="zh",config=cfg,
            text_client=capture,checkpoint_path=path,resume=False,target_utterance_ids=set(selected))
    assert rows==before and len(client.calls)==1
    progress=ReviewProgress(path,True)
    record,=progress.records.values()
    assert set(record["entries"])==set(selected)
    assert all(r["stage"]=="proposal" for r in record["requests"].values())
    arms,_=representation_arms(capture.captured["messages"],capture.captured["response_format"]["schema"])
    cases,mapping=frozen_cases("zh","fixture",arms,rows,selected)
    case,=cases["cases"]
    assert set(case["A"]+case["B"])=={"Come back today.","Come back tomorrow."}
    assert "findings" not in case and "reason" not in case
    assert mapping[case["case_id"]]["members"]==[rows[0]["id"]]
    forged=deepcopy(arms)
    payload=json.loads(forged["A"]["messages"][-1]["content"])
    payload["ordered_passage"][0]["constituents"][0]["start"]=99
    forged["A"]["messages"][-1]["content"]=json.dumps(payload)
    with pytest.raises(ValueError,match="speaker/timing mismatch"):
        frozen_cases("zh","fixture",forged,rows,selected)


def test_plan_requires_explicit_pre_generation_omissions():
    from scripts.novel_comparison import admit_plan, PLAN_SCHEMA
    with pytest.raises(ValueError,match="non-omitted"):
        admit_plan({"schema":PLAN_SCHEMA,"recordings":[{"language":"fr"}]})
    with pytest.raises(ValueError,match="non-omitted"):
        admit_plan({"schema":PLAN_SCHEMA,"recordings":[{"language":"fr"}],
                    "omitted":{"ja":"no source","zh":""}})

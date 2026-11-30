"""Exact historical comparison replay must not mutate or manufacture input."""
import json
from copy import deepcopy

import pytest

from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_execution import ReviewProgress
from scripts.evaluate_comparison_arbitration import prepare


def fixture():
    uid="a"
    source={"id":uid,"source_text":"禁止。","machine_translated_text":"Allowed.",
            "translation_reviewed_text":"Forbidden."}
    target={"utterance_id":uid,"source_text":source["source_text"],
            "machine_translation":source["machine_translated_text"],
            "proposed_translation":source["translation_reviewed_text"]}
    payload={"complete_target_passage":[target],
             "comparisons":[{"key":"d01","target_ids":[uid],"atomic":False}]}
    progress=ReviewProgress(None,False)
    record=progress.admit({"test":1},[],[])
    choice={"choice":"original","reason":"historical reason"}
    request=progress.request(record,"comparison",
        [{"role":"system","content":"Historical comparator."},{"role":"user","content":json.dumps(payload)}],
        {"properties":{"decisions":{"required":["d01"]}}},
        {"choices":[{"finish_reason":"stop","message":{"content":json.dumps({"decisions":{"d01":choice}})}}]})
    record["entries"]={uid:{"corrected_text":"Forbidden.","changed":True,
        "comparison_request_sha256":request,"comparative_review":{"utterance_id":uid,**choice}}}
    source["translation_review_comparison_request_sha256"]=request
    cp={"schema":"native-review-progress/v3","records":{record["base_sha256"]:
        {"record":record,"sha256":digest(record)}}}
    return cp,{"utterances":[source]},request


def test_exact_comparison_replay_binding():
    cp,contract,ref=fixture()
    original=deepcopy(cp)
    request,payload,aliases=prepare(cp,contract,ref)
    assert digest(request)==ref and aliases=={"d01":"a"}
    assert payload["complete_target_passage"][0]["proposed_translation"]=="Forbidden."
    assert cp==original
    for key in ("source_text","machine_translated_text","translation_reviewed_text",
                "translation_review_comparison_request_sha256"):
        altered=deepcopy(contract)
        altered["utterances"][0][key]="wrong"
        with pytest.raises(ValueError):
            prepare(cp,altered,ref)
    wrapped=next(iter(cp["records"].values()))
    wrapped["record"]["entries"]["a"]["corrected_text"]="Wrong."
    with pytest.raises(ValueError,match="wrapper mismatch"):
        prepare(cp,contract,ref)

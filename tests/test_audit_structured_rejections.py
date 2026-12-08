"""Offline explanation must agree with the unchanged D decoder."""
import copy
import json

from scripts import audit_structured_rejections as audit
from scripts import novel_comparison as novel
from nvidia_transcribe.review_execution import keyed_schema, MAX_FINDING_TEXT


def fixture():
    aliases,base=keyed_schema(["event-00001"])
    finding={"dimension":"meaning","criterion":"Speech act","source_basis":"Source",
             "original":"deficient","proposal":"supported","criterion_type":"speech_act",
             "materiality":"material","original_basis":"Statement","proposal_basis":"Question"}
    payload={"decisions":{"d01":{"findings":[finding],"reason":"Supported repair"}}}
    return aliases,novel.structured_schema(base),payload


def result(aliases,schema,payload):
    response={"choices":[{"finish_reason":"stop","message":{"content":json.dumps(payload)}}]}
    return audit.inspect_response(response,aliases,schema)


def test_positive_control():
    a,s,p=fixture()
    r=result(a,s,p)
    assert r["original_decoder_state"]=="complete"
    assert r["violations"]==[]


def test_cross_field_mismatch_is_explicit_and_private():
    a,s,p=fixture()
    p["decisions"]["d01"]["findings"][0]["criterion_type"]="readability"
    r=result(a,s,p)
    assert r["first_rejection_code"]=="invalid_structured_finding"
    assert r["violations"]==[{"code":"dimension_type_mismatch","boundary":"application_only","alias":"d01",
                             "owner":"event-00001","finding_index":0}]
    assert "Supported repair" not in json.dumps(r)


def test_blank_oversize_duplicate_and_unexpected_fields():
    a,s,p=fixture()
    f=p["decisions"]["d01"]["findings"][0]
    f["original_basis"]="x"*(MAX_FINDING_TEXT+1)
    f["source_basis"]=" "
    f["PRIVATE_GENERATED_KEY"]="PRIVATE"
    second=copy.deepcopy(f)
    second["criterion"]="  speech   ACT "
    p["decisions"]["d01"]["findings"].append(second)
    r=result(a,s,p)
    assert r["original_decoder_state"]=="invalid_terminal"
    assert {"text_too_long","blank_text","unexpected_field","duplicate_keyed_comparison_criterion"} <= {x["code"] for x in r["violations"]}
    assert "PRIVATE" not in json.dumps(r)


def test_duplicate_json_key_no_generated_text_in_projection():
    a,s,p=fixture()
    r=audit.inspect_response({"choices":[{"finish_reason":"stop","message":{
        "content":'{"secret":1,"secret":2}'}}]},a,s)
    assert r["first_rejection_code"]=="duplicate_json_key"
    assert "secret" not in json.dumps(r)

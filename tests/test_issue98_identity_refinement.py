"""Focused research-driver isolation, no native execution."""
import json
from copy import deepcopy
import pytest
from scripts.qualify_issue98_identity import controls, validate_new
from nvidia_transcribe import evidence_proportionality as ep


def test_authored_control_does_not_leak_retained_context():
    template={"messages":[{"role":"system","content":" Native boundaries are evidence, not punctuation. For EACH target return evidence_request OLD_NOMINATION_GUIDE"},
                          {"role":"user","content":json.dumps({"recording_context":{
                              "columns":["id","speaker","start","end","source","provisional_english"],
                              "dialogue":[["private-retained"]]},"old_data":"private-retained"})}],
              "response_format":{"schema":{"properties":{"reviews":{"items":{"properties":{
                  "utterance_id":{"enum":["old"]},"evidence_request":{}}}}}}}}
    wire=controls(template)
    assert "private-retained" not in json.dumps(wire)
    assert "private-retained" in json.dumps(template)
    assert ep.CONTEXT_GUIDANCE in wire["messages"][0]["content"]
    assert ep.RISK_GUIDANCE in wire["messages"][0]["content"]
    schema=wire["response_format"]["schema"]["properties"]["reviews"]["items"]["properties"]
    assert schema["utterance_id"]["enum"]==["auth-1"]
    assert schema["evidence_request"]["properties"]["kind"]["enum"]==["none"]


def test_exposed_inputs_cannot_be_admitted_as_novel():
    prior={"excluded_families":["old"],"excluded_media":["old-media"]}
    with pytest.raises(ValueError):
        validate_new([{"exposure":"novel_screened","stratum":"caption_empty",
                      "source_family":"old","media_sha256":"new"}],prior)
    with pytest.raises(ValueError):
        validate_new([{"exposure":"exposed","stratum":"caption_empty",
                      "source_family":"new","media_sha256":"new"}],prior)
    assert validate_new([],prior) is None

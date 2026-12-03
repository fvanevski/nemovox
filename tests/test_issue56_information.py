"""Deterministic regressions for the final #56 diagnostic, no live service."""
from copy import deepcopy
import json

import pytest

from scripts.evaluate_issue56_information import (
    isolate, add_evidence, comparison_for, synthetic, natural_arms,
)
from scripts.evaluate_issue56_contrast import payload
from nvidia_transcribe import review_execution as execution


def fixture():
    joint = {"constituents": [{"id": "a"}, {"id": "b"}],
             "joint_mt": "joint wrong primary", "context_examples": []}
    rows = [{"utterance_id": u, "source_text": u, "connected_hypothesis": deepcopy(joint)}
            for u in ("a", "b")]
    ctx = {"coverage": "complete", "representation": "bilingual",
           "columns": ["id", "speaker", "start", "end", "source", "provisional_english"],
           "total_occurrences": 3, "included_occurrences": 3,
           "dialogue": [[u, "S01", i, i+1, u, "MT "+u] for i,u in enumerate(("a","b","c"))]}
    p = {"recording_context": ctx, "target_utterances": rows,
         "context_before": [], "context_after": [{"utterance_id": "c", "source_text": "c",
             "connected_hypothesis": deepcopy(joint)}],
         "advisory_discourse_terms": [], "advisory_scene_observations": [],
         "caption_context": None, "glossary_characters": [], "glossary_terms": [],
         "series_notes": None, "operator_translation_examples": []}
    schema = {"properties": {"reviews": {"minItems": 2, "maxItems": 2,
        "items": {"properties": {"utterance_id": {"enum": ["a", "b"]}}}}}}
    return {"messages": [{"role":"system","content":"source first"},
            {"role":"user","content":json.dumps(p)}], "schema":schema,"budget":2048}


def test_isolation_only_direct_mt_and_joint_text():
    req = fixture()
    saved = deepcopy(req)
    isolated = isolate(req)
    assert req == saved
    out = payload(isolated)
    assert out["recording_context"]["dialogue"] == [
        ["a","S01",0,1,"a",None], ["b","S01",1,2,"b",None], ["c","S01",2,3,"c","MT c"]]
    for r in out["target_utterances"] + out["context_after"]:
        assert "joint_mt" not in r["connected_hypothesis"]
        assert r["connected_hypothesis"]["constituents"] == [{"id":"a"},{"id":"b"}]
    assert isolated["schema"] == req["schema"] and isolated["messages"][0] == req["messages"][0]
    assert payload(isolate(req, full=True))["recording_context"]["dialogue"][-1] == ["c","S01",2,3,"c"]


def test_unqualified_joint_context_examples_rejected():
    req = fixture()
    data = payload(req)
    data["target_utterances"][0]["connected_hypothesis"]["context_examples"] = ["old translation"]
    req["messages"][1]["content"] = json.dumps(data)
    with pytest.raises(ValueError, match="unqualified joint"):
        isolate(req)


def test_evidence_preserves_source_and_schema():
    req = fixture()
    observations = [{"candidate_occurrence_id":"a","recognition_text":"different"}]
    out = add_evidence(req, observations)
    data = payload(out)
    assert data.pop("retained_recognition_hypotheses") == observations
    assert data == payload(req)
    assert out["schema"] == req["schema"]
    with pytest.raises(ValueError):
        add_evidence(out, observations)


def test_exact_binary_context_and_owner_preservation():
    p = fixture()
    rows = [{"utterance_id":u,"source_text":u,"machine_translation":"MT "+u,
             "proposed_translation":"old "+u} for u in ("a","b")]
    aliases,schema = execution.keyed_schema(["a"])
    raw = {"ordered_passage":[{"key":"d01","atomic":False,"constituents":[rows[0]]},
                              {"context_only":True,"row":rows[1]}],
           "supplementary_observations":[], "caption_interpretations":[],
           "candidate_discourse_terms":[{"stale":True}]}
    c = {"messages":[{"role":"system","content":"v24"},{"role":"user","content":json.dumps(raw)}],
         "schema":schema,"budget":1024}
    batch = {"proposal":p,"comparison":c,"id":"A-03","evidence":[],"irrelevant":[]}
    frozen = deepcopy(batch)
    out, aa = comparison_for(batch, {"a":"new a","b":"new b"}, "ordinary")
    assert aa == aliases and out["schema"] == schema and batch == frozen
    data = payload(out)
    assert data["candidate_discourse_terms"] == []
    assert data["ordered_passage"][1]["context_only"]
    assert data["ordered_passage"][0]["constituents"][0]["machine_translation"] == "MT a"
    assert data["ordered_passage"][0]["constituents"][0]["proposed_translation"] == "new a"
    assert set(natural_arms(batch)) == {"ordinary","target_isolated"}
    with pytest.raises(ValueError):
        comparison_for(batch, {"a":"partial"}, "ordinary")


@pytest.mark.parametrize("lang", ["zh","ja"])
def test_synthetic_isolation_removes_perturbation(lang):
    case = synthetic(fixture(), lang)
    arms = case["arms"]
    assert isolate(arms["correct_mt"]) == isolate(arms["incorrect_mt"]) == arms["isolated"]
    assert payload(arms["isolated"])["recording_context"]["dialogue"][0][-1] is None
    observation, = payload(arms["isolated_misleading"])["retained_recognition_hypotheses"]
    assert observation["recognizer_family"] == "synthetic_control"
    assert "crop_sha256" not in observation


def test_retained_observation_identity_and_rejected_moss():
    from scripts.evaluate_issue56_information import retained, PREFIX
    value = {"window": {"id":"crop", "start_sample":0, "end_sample":32000},
             "crop_sha256":"fixture", "moss_disposition":{"status":"lexical_observations"},
             "moss":[{"id":"row","source_text":"词", "source_language":"zh",
                      "source_start":0.1,"source_end":1.9}], "independent":[]}
    path = PREFIX["D"]+"source-recovery/run/crop/observations.json"
    files = {path: json.dumps(value).encode()}
    contract = {"source_language":"zh","utterances":[{"id":"event-1",
                 "source_start":0.2,"source_end":1.8}]}
    spec = [("event-1","crop","moss","row")]
    result, = retained(files,"D",contract,spec)
    assert result["candidate_occurrence_id"] == "event-1"
    assert result["authority"] == "unadmitted_recognition_hypothesis"
    assert result["recognizer_family"] == "same_family_moss"
    value["moss_disposition"]["status"] = "rejected_capacity"
    with pytest.raises(ValueError, match="rejected/nonlexical"):
        retained({path:json.dumps(value).encode()},"D",contract,spec)
    value["moss_disposition"]["status"] = "lexical_observations"
    contract["utterances"][0].update(source_start=4.,source_end=5.)
    with pytest.raises(ValueError, match="unusable retained observation"):
        retained({path:json.dumps(value).encode()},"D",contract,spec)

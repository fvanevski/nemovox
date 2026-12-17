"""D2 instruction-only and D3 offline matching invariants, no model runtime."""
from copy import deepcopy
import json

import pytest

from nvidia_transcribe import review_execution as re
from nvidia_transcribe.recording_context import digest
from scripts import prepare_issue108_d3 as d3
from test_recording_review import Model, row, run, decisions, ids, exhausted


def capture(messages, owned, **kwargs):
    return re.comparison_messages(messages, owned, **kwargs)


def synthetic_input():
    rows = [
        {"utterance_id": "prior", "source_text": "先说。", "machine_translation": "First.",
         "proposed_translation": "First."},
        {"utterance_id": "a", "source_text": "若回来，", "machine_translation": "Come back.",
         "proposed_translation": "If you return,"},
        {"utterance_id": "b", "source_text": "便有礼物。", "machine_translation": "A gift?",
         "proposed_translation": "then a gift awaits."},
    ]
    owner = "passage:" + re.text_digest(json.dumps(["a", "b"]))
    payload = {"comparisons": [], "passage_checks": [{"utterance_id": owner, "target_ids": ["a", "b"]}],
               "complete_target_passage": rows, "caption_interpretations": [],
               "supplementary_observations": []}
    return [{"role":"system","content":"Compare."},
            {"role":"user","content":json.dumps(payload)}], owner


@pytest.mark.parametrize("recovery", [False, True])
def test_canonical_instruction_only_delta_and_exact_owner(recovery, monkeypatch):
    messages, owner = synthetic_input()
    before = deepcopy(messages)
    actual, aliases, schema = capture(messages, [owner], recovery=recovery)
    with monkeypatch.context() as m:
        m.setattr(re, "refine_comparison_instruction", lambda msg, schema: msg)
        baseline, old_aliases, old_schema = capture(messages, [owner], recovery=recovery)
    assert messages == before
    assert aliases == old_aliases and schema == old_schema
    assert actual[1:] == baseline[1:]
    assert actual[0]["content"].count(re.COMPARATIVE_ENTAILMENT_GUIDANCE) == 1
    assert actual[0]["content"].replace(re.COMPARATIVE_ENTAILMENT_GUIDANCE, "", 1) == baseline[0]["content"]
    assert re.refine_comparison_instruction(baseline, schema) == actual
    payload = json.loads(actual[-1]["content"])
    assert re.comparison_ownership(payload, schema)[2] == {owner:["a","b"]}
    assert payload["ordered_passage"][0]["context_only"] is True
    with pytest.raises(ValueError, match="instruction identity"):
        re.refine_comparison_instruction(actual, schema)
    bad = deepcopy(baseline)
    bad[0]["content"] = bad[0]["content"].replace(re.ALLOCATION_GUIDANCE, "")
    with pytest.raises(ValueError, match="instruction identity"):
        re.refine_comparison_instruction(bad, schema)
    bad = deepcopy(baseline)
    p = json.loads(bad[-1]["content"])
    p["ordered_passage"][1]["joined_english"]["proposal"] = "Not the actual pair."
    bad[-1]["content"] = json.dumps(p)
    with pytest.raises(ValueError, match="Joined English"):
        re.refine_comparison_instruction(bad, schema)


def test_preferred_route_unmodified_and_not_admitted_for_d3():
    messages, owner = synthetic_input()
    actual, _, schema = capture(messages, [owner], preferred=True)
    assert re.COMPARATIVE_ENTAILMENT_GUIDANCE not in actual[0]["content"]
    with pytest.raises(ValueError, match="explicit ordinary"):
        re.refine_comparison_instruction(actual, schema)


def test_instruction_identity_invalidates_prior_batch_but_current_resume_uses_cache(tmp_path, monkeypatch):
    rows = [row(0, "你回来就有礼物。", "Come back. A gift?")]
    path = tmp_path / "review.json"
    proposal = lambda t,p: {"corrected_text":"Return and you get a gift."}
    original_admit = re.ReviewProgress.admit
    def old_admit(self, base, *args, **kwargs):
        base = deepcopy(base)
        del base["config"]["comparison_entailment_sha256"]
        return original_admit(self, base, *args, **kwargs)
    # Emulate accepted pre-D2 batch identity and exact pre-D2 instruction.
    with monkeypatch.context() as m:
        m.setattr(re, "refine_comparison_instruction", lambda msg, schema: msg)
        m.setattr(re.ReviewProgress, "admit", old_admit)
        old, report = run(rows, Model(proposal), checkpoint_path=path)
        assert report["status"] == "completed"
    first_keys = set(json.loads(path.read_text())["records"])
    prompts = []
    class Inspect(Model):
        def complete(self, *, messages, **kwargs):
            prompts.append(messages[0]["content"])
            return super().complete(messages=messages, **kwargs)
    client = Inspect(proposal)
    selected, report = run(rows, client, checkpoint_path=path)
    assert report["status"] == "completed" and report["cache_hits"] == 0
    assert len(prompts) == 2 and re.COMPARATIVE_ENTAILMENT_GUIDANCE not in prompts[0]
    assert prompts[1].count(re.COMPARATIVE_ENTAILMENT_GUIDANCE) == 1
    assert selected[0]["translated_text"] == old[0]["translated_text"] == "Return and you get a gift."
    assert selected[0]["source_text"] == rows[0]["source_text"]
    assert selected[0]["machine_translated_text"] == rows[0]["machine_translated_text"]
    records = json.loads(path.read_text())["records"]
    assert len(set(records) - first_keys) == 1
    no_call = Model(lambda *a:pytest.fail("Current instruction must resume without inference"))
    again, report = run(rows, no_call, checkpoint_path=path)
    assert again == selected and report["cache_hits"] == 1 and not no_call.calls


def test_no_need_does_not_create_extra_comparison():
    rows = [row(0, "走吧。", "Let's go.")]
    model = Model(lambda t,p:{"corrected_text":"Let\'s go."})
    # Authored source-first response happens to equal primary; the app detects no change.
    out, report = run(rows, model)
    assert len(model.calls) == 1 and report["status"] == "completed"
    assert out[0]["translated_text"] == rows[0]["translated_text"]


def test_comparison_recovery_uses_same_refinement():
    rows = [row(0,"一。","One."), row(1,"二。","Two.")]
    prompts = []
    class Inspect(Model):
        def complete(self, *, messages, **kwargs):
            if "ordered_passage" in json.loads(messages[-1]["content"]):
                prompts.append(messages[0]["content"])
            return super().complete(messages=messages, **kwargs)
    client = Inspect(lambda t,p:{"corrected_text":"Correct "+t["utterance_id"]},
                     lambda p,k: exhausted() if len(ids(p)) > 1 else decisions(p))
    _, report = run(rows, client)
    assert report["status"] == "completed"
    assert len(prompts) == 3
    assert all(s.count(re.COMPARATIVE_ENTAILMENT_GUIDANCE) == 1 for s in prompts)


def finding(criterion, original, proposal, materiality="consequential", dimension="meaning"):
    return {"dimension":dimension,"criterion":criterion,"source_basis":"Authored fixture.",
            "original":original,"proposal":proposal,"materiality":materiality}


@pytest.mark.parametrize("extra,expected", [
    (finding("recoverable syntax", "supported", "deficient", "minor", "readability"), "proposal"),
    (finding("unrecoverable syntax", "supported", "deficient", dimension="readability"), "original"),
    (finding("wrong participant", "supported", "deficient"), "original"),
    (finding("unsupported detail", "supported", "uncertain"), "original"),
    (finding("unresolved detail", "uncertain", "uncertain"), "proposal"),
])
def test_existing_materiality_and_harm_contract(extra, expected):
    value = {"findings":[finding("actual relation", "deficient", "supported"), extra],
             "reason":"Authored contrast, not model competence."}
    assert re.evaluate_findings(value)["choice"] == expected


def baseline_wire(monkeypatch):
    messages, owner = synthetic_input()
    with monkeypatch.context() as m:
        m.setattr(re, "refine_comparison_instruction", lambda msg, schema: msg)
        baseline, _, schema = capture(messages, [owner])
    return {"messages":baseline, "max_tokens":4096, "temperature":0.,
            "reasoning_effort":"xhigh", "thinking_budget":1024,
            "strict_reasoning_effort":True,"stop_on_whitespace_loop":True,
            "response_format":{"type":"json_schema","schema":schema}}, owner


def test_d3_offline_native_pair_is_exact_and_gated(monkeypatch):
    wire, owner = baseline_wire(monkeypatch)
    before = deepcopy(wire)
    pair = d3.matched_pair(wire)
    assert wire == before == pair["control"]
    assert pair["candidate"]["messages"][1:] == wire["messages"][1:]
    assert pair["control_receipt"]["native_sha256"] != pair["candidate_receipt"]["native_sha256"]
    case = {"id":"fixture","family":"fixture","exposure":"exposed",
            "admission_sha256":"a"*64,"source_key_sha256":"b"*64,
            "wire_sha256":digest(wire),"wire":wire,"strata":{owner:["repair","connected"]}}
    spec = {"baseline_commit":d3.BASELINE,"cases":[case]}
    plan = d3.prepare(spec, "c"*40)
    assert plan["status"] == "blocked" and plan["authorized_attempts"] == 0
    assert plan["prospective_attempts"] == 2 and plan["independent_owner_count_claimed"] == 0
    assert plan["aggregate_reservation"] == sum(pair[k]["reservation"]
        for k in ("control_receipt","candidate_receipt"))
    bad = deepcopy(spec)
    bad["cases"][0]["wire_sha256"] = "d"*64
    with pytest.raises(ValueError, match="digest mismatch"):
        d3.prepare(bad, "c"*40)
    bad = deepcopy(wire)
    bad["retry_max_tokens"] = 8192
    with pytest.raises(ValueError, match="wire controls"):
        d3.matched_pair(bad)
    with pytest.raises(ValueError, match="instruction identity"):
        d3.matched_pair(pair["candidate"])


@pytest.mark.parametrize("defect", ["missing", "duplicate", "misplaced"])
def test_resealed_current_checkpoint_cannot_bypass_instruction_identity(tmp_path, defect):
    rows = [row(0,"关门。","Close it.")]
    path = tmp_path / "review.json"
    _, report = run(rows, Model(lambda t,p:{"corrected_text":"Close the door."}), checkpoint_path=path)
    assert report["status"] == "completed"
    doc = json.loads(path.read_text())
    wrapped, = doc["records"].values()
    record = wrapped["record"]
    ref, = [k for k,v in record["requests"].items() if v["stage"] == "comparison"]
    request = record["requests"].pop(ref)
    system = request["messages"][0]["content"]
    guidance = re.COMPARATIVE_ENTAILMENT_GUIDANCE
    if defect == "missing":
        system = system.replace(guidance, "")
    elif defect == "duplicate":
        system += guidance
    else:
        system = guidance + system.replace(guidance, "")
    request["messages"][0]["content"] = system
    new_ref = digest(request)
    record["requests"][new_ref] = request
    for item in record["entries"].values():
        if item.get("comparison_request_sha256") == ref:
            item["comparison_request_sha256"] = new_ref
    wrapped["sha256"] = digest(record)
    path.write_text(json.dumps(doc))
    model = Model(lambda *a:pytest.fail("Resealed invalid progress must not regenerate"))
    out, report = run(rows, model, checkpoint_path=path)
    assert report["status"] == "completed_with_errors"
    assert any("comparison instruction mismatch" in e for e in report["errors"])
    assert not model.calls and out[0]["translated_text"] == rows[0]["machine_translated_text"]


@pytest.mark.parametrize("statuses", [("supported","supported"),("uncertain","uncertain"),
                                     ("deficient","deficient")])
def test_equivalence_or_shared_uncertainty_does_not_authorize_change(statuses):
    assert re.evaluate_findings({"findings":[finding("same relation",*statuses)],
        "reason":"No supported improvement."})["choice"] == "original"

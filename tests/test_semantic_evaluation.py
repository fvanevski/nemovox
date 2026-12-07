"""Private evaluation selection is deterministic and connected-unit complete."""
from copy import deepcopy

from scripts.evaluate_semantic_review import select_targets
from nvidia_transcribe import connected_units


def row(i, source, primary, selected, start, end):
    return {"id":f"event-{i:05d}","source_text":source,"machine_translated_text":primary,
            "translated_text":selected,"speaker_id":"S01","source_start":start,"source_end":end,
            "timestamp_provenance":{"backend":"moss_events","native_event_index":i,
                                    "timing_status":"observed_segment"}}


def test_plan_expands_reserved_and_acquisition_targets_to_atomic_candidates():
    rows=[row(0,"拿","Take","Take",1,2),row(1,"杯子。","a cup.","the cup.",2.1,3),
          row(2,"他走了。","He left.","They left.",10,11),
          row(3,"是。","Yes.","Yes.",20,21)]
    for group in connected_units.nominate(rows):
        record={**connected_units.request_record(group,[]),"joint_mt":"Take a cup.","joint_input_tokens":5}
        for r in group:
            r["translation_unit_candidate"]=deepcopy(record)
    ids=[r["id"] for r in rows]
    contract={"source":{"duration_s":30},"utterances":rows,"translation_review":{
        "evidence_assessments":[{"target_id":ids[2],"reference_id":ids[2],"kind":"visual"}]}}
    first=select_targets(contract,[(2.5,2.9)],[ids[3]])
    assert first==select_targets(contract,[(2.5,2.9)],[ids[3]])
    by_id={r["id"]:r["reasons"] for r in first}
    assert by_id[ids[0]]==["connected_allocation_member"]
    assert "reserved_comparison_window_1" in by_id[ids[1]]
    assert {"prior_visual_acquisition","referent_change_candidate"}<=set(by_id[ids[2]])
    assert by_id[ids[3]]==["documented_development_case"]

    bounded = select_targets(contract, [(2.5, 2.9)], [ids[3]], explicit_only=True)
    assert bounded == [
        {"id": ids[0], "reasons": ["connected_allocation_member"]},
        {"id": ids[1], "reasons": ["reserved_comparison_window_1"]},
        {"id": ids[3], "reasons": ["documented_development_case"]},
    ]
    assert ids[2] not in {entry["id"] for entry in bounded}



def test_baseline_admits_interpreted_count_not_forged_native_count():
    import pytest
    from scripts.evaluate_semantic_review import admit_baseline_contract
    from nvidia_transcribe.moss_recording import build_native_recording
    from nvidia_transcribe import source_recovery as p
    from nvidia_transcribe import source_recovery_runtime as rt
    c = build_native_recording({"path":"clip.wav","content_sha256":"media","selected_audio_stream":0},
        "zh",{"model":"test"},{"text":"[2][S0]原始对话[5]","generated_tokens":100,
        "max_new_tokens":4096,"prompt_len":200,"max_input_tokens":131072},30.,"audio")
    observed = {"id":"m","source_text":"额外的话","source_start":7,"source_end":8,"speaker_id":"S0"}
    item = {"window":{"id":"window","start_sample":0,"end_sample":20*p.RATE,
                     "reasons":[{"kind":"gap","interval":[6,9],"native_ids":[]}]},
            "moss":[observed],"independent":[{**observed,"id":"w","no_speech_prob":.01,"avg_logprob":-.3}]}
    rows, decisions = p.reconcile(c,[item],[[2,5],[6,9]],[])
    contract = rt.build_interpretation(c,rows,decisions,acquisition={})
    assert len(rows) == 2 and c["native_dialogue"]["event_count"] == 1
    admit_baseline_contract(contract)
    invalid = deepcopy(contract)
    invalid.pop("source_interpretation")
    with pytest.raises(ValueError):
        admit_baseline_contract(invalid)


def test_request_audit_preserves_real_request_and_omits_full_dialogue(tmp_path):
    import json
    import pytest
    from nvidia_transcribe.recording_context import digest
    from nvidia_transcribe.review_execution import ReviewProgress
    from scripts.evaluate_semantic_review import request_audit
    cp=tmp_path/"review.json"
    progress=ReviewProgress(cp,False)
    record=progress.admit({"test":1},[],[])
    global_context={"representation":"bilingual","coverage":"complete",
                    "included_occurrences":2,"dialogue":[["private source dialogue"]]}
    payload={"recording_context":global_context,
             "ordered_passage":[{"key":"d01","atomic":False,"constituents":[{
                 "utterance_id":"a","source_text":"source","machine_translation":"primary",
                 "proposed_translation":"proposal"}]}],
             "caption_alternatives":[{"id":"a","alternatives":[{"caption_id":"cap-a"}]}]}
    messages=[{"role":"system","content":"Compare meaning."},
              {"role":"user","content":json.dumps(payload)}]
    from review_fakes import assessment
    response=[{"finish_reason":"stop","message":{"content":
        json.dumps({"decisions":{"d01":assessment("proposal", "Preserves condition.")}})}}]
    from nvidia_transcribe.review_execution import keyed_schema
    _, schema = keyed_schema(["a"])
    key=progress.request(record,"comparison",messages,schema,{"choices":response})
    progress.entries(record,{"a":{"comparison_request_sha256":key}})
    audit=request_audit(cp,{"a"})
    assert audit["missing_entry_ids"]==[] and audit["projection_only"]
    batch,=audit["batches"]
    item,=batch["requests"]
    assert item["request_sha256"]==key and item["response"]==response
    assert item["response_sha256"]==digest(response)
    assert item["recording_context"]["sha256"]==digest(global_context)
    assert "recording_context" not in item["payload_projection"]
    assert item["payload_projection"]["caption_alternatives"]==payload["caption_alternatives"]
    assert audit["system_prompts"][item["system_sha256"]]=="Compare meaning."
    assert request_audit(cp,{"a","b"})["missing_entry_ids"]==["b"]
    doc=json.loads(cp.read_text())
    wrapped=next(iter(doc["records"].values()))
    wrapped["record"]["requests"][key]["response"]=[]
    wrapped["sha256"]=digest(wrapped["record"])
    cp.write_text(json.dumps(doc))
    with pytest.raises(ValueError,match="request digest mismatch"):
        request_audit(cp,{"a"})


def test_public_request_audit_includes_failed_unadmitted_attempt(tmp_path):
    import json
    from nvidia_transcribe.recording_context import digest
    from nvidia_transcribe.review_execution import ReviewProgress
    from nvidia_transcribe.media import compute_file_sha256
    from scripts.evaluate_semantic_review import main
    cp=tmp_path/"review.json"
    progress=ReviewProgress(cp,False)
    record=progress.admit({"test":1},[],[])
    payload={"target_utterances":[{"utterance_id":"a"}],
             "recording_context":{"dialogue":[["private"]],"coverage":"complete"}}
    key=progress.request(record,"proposal",
        [{"role":"system","content":"Review."},{"role":"user","content":json.dumps(payload)}],
        {},{"choices":[{"finish_reason":"length","message":{"content":""}}]})
    progress.save()
    contract=tmp_path/"translated.json"
    contract.write_text(json.dumps({"utterances":[{"id":"a"}]}))
    out=tmp_path/"audit.json"
    assert main(["audit","--checkpoint",str(cp),"--checkpoint-sha256",compute_file_sha256(cp),
                 "--contract",str(contract),"--contract-sha256",compute_file_sha256(contract),
                 "--output",str(out)])==0
    audit=json.loads(out.read_text())
    assert audit["missing_entry_ids"]==["a"]
    batch,=audit["batches"]
    assert batch["attempted_ids"]==["a"] and batch["selected_ids"]==[]
    receipt,=batch["requests"]
    assert receipt["request_sha256"]==key
    assert receipt["response"][0]["finish_reason"]=="length"
    assert receipt["response_sha256"]==digest(receipt["response"])
    assert "recording_context" not in receipt["payload_projection"]


def test_prepare_supplement_replay_requires_exact_native_exhaustion(tmp_path):
    import json
    import pytest
    from nvidia_transcribe.recording_context import digest
    from nvidia_transcribe.review_execution import ReviewProgress
    from scripts.evaluate_semantic_review import prepare_supplement_replay
    cp=tmp_path/"review.json"
    progress=ReviewProgress(cp,False)
    record=progress.admit({"test":1},[],[])
    payload={"target_utterances":[{"utterance_id":"a","source_text":"甲",
                                  "machine_translation":"A"}],
             "supplementary_observations":[{"status":"observed","kind":"acoustic"}],
             "admissible_caption_ids":{"a":[]}}
    spec={"type":"object","properties":{"utterance_id":{"type":"string"},
          "corrected_text":{"type":"string"},"reason":{"type":"string"},
          "discourse_terms":{"type":"array"},"caption_evidence_ids":{"type":"array"}},
          "required":["utterance_id","corrected_text","reason","discourse_terms","caption_evidence_ids"]}
    schema={"type":"object","properties":{"reviews":{"type":"array","items":spec}}}
    messages=[{"role":"system","content":"Reconsider."},
              {"role":"user","content":json.dumps(payload)}]
    progress.entries(record,{"a":{}})
    key=progress.request(record,"evidence_proposal",messages,schema,
        {"choices":[{"finish_reason":"length","message":{"content":"partial"}}],
         "_client_request_diagnostics":{"native_stop_reason":"max_tokens"}})
    other=progress.request(record,"evidence_proposal",messages,schema,
        {"choices":[{"finish_reason":"length","message":{"content":"partial"}}]})
    progress.save()
    before=cp.read_bytes()
    request,targets,receipts,alternate,keyed,aliases=prepare_supplement_replay(cp,key)
    assert digest(request)==key and targets==payload["target_utterances"]
    assert receipts==payload["supplementary_observations"] and aliases=={"r01":"a"}
    assert "exhausted its output budget" in alternate[0]["content"]
    assert json.loads(alternate[-1]["content"])=={**payload,"response_keys":aliases}
    assert keyed["properties"]["reviews"]["properties"]["r01"]["properties"]["caption_evidence_ids"]["maxItems"]==0
    assert cp.read_bytes()==before
    with pytest.raises(ValueError,match="genuine native output exhaustion"):
        prepare_supplement_replay(cp,other)

def test_replay_binds_observed_runtime_not_registry_fingerprint():
    from types import SimpleNamespace
    import pytest
    from scripts.evaluate_semantic_review import admit_replay_runtime
    resource = SimpleNamespace(fingerprint=lambda: "binding")
    client = SimpleNamespace(execution_fingerprint="runtime")
    report = {"resource_fingerprint": "runtime",
              "observed_review_runtime": {"binding": "binding", "identity": "runtime"}}
    admit_replay_runtime(report, resource, client)
    with pytest.raises(ValueError, match="Historical review runtime mismatch"):
        admit_replay_runtime(report, resource, SimpleNamespace(execution_fingerprint="changed"))
    with pytest.raises(ValueError, match="Historical review runtime mismatch"):
        admit_replay_runtime({**report, "resource_fingerprint": "binding"}, resource, client)


def comparison_fixture(atomic=False):
    """Synthetic actual keyed schema, complete owner allocation and final refs."""
    import json
    from nvidia_transcribe.recording_context import digest
    from nvidia_transcribe.semantic_context import text_digest
    from nvidia_transcribe.review_execution import SCHEMA, keyed_schema, keyed_decisions
    from review_fakes import assessment

    rows = [row(0, "一", "One.", "First.", 1, 2)]
    if atomic:
        rows.append(row(1, "二", "Two.", "Second.", 2, 3))
    ids = [r["id"] for r in rows]
    owner = "passage:" + text_digest(json.dumps(ids)) if atomic else ids[0]
    aliases, schema = keyed_schema([owner])
    key, = aliases
    payload = {"ordered_passage": [{"key": key, "atomic": atomic,
        "constituents": [{"utterance_id": r["id"], "source_text": r["source_text"],
                          "machine_translation": r["machine_translated_text"],
                          "speaker": r.get("speaker_id") or r.get("global_speaker_id"),
                          "start": r.get("source_start"), "end": r.get("source_end"),
                          "proposed_translation": r["translated_text"]} for r in rows]}]}
    response = [{"finish_reason": "stop", "message": {"content":
        json.dumps({"decisions": {key: assessment("proposal", "Source-supported correction.")}})}}]
    request = {"stage": "comparison", "schema": schema,
               "messages": [{"role": "system", "content": "Compare."},
                            {"role": "user", "content": json.dumps(payload)}],
               "response": response, "diagnostics": {}, "transport_error": None}
    ref = digest(request)
    decision = keyed_decisions({"choices": response}, aliases)[owner]
    entries = {}
    for r in rows:
        uid = r["id"]
        verdict = {**decision, "utterance_id": uid, "atomic_verdict_id": owner} if atomic else decision
        entries[uid] = {"corrected_text": r["translated_text"], "changed": True,
                        "comparison_request_sha256": ref, "comparative_review": verdict}
        if atomic:
            entries[uid]["passage_review"] = {"target_ids": ids, "verdict": decision}
        r.update(translation_review_status="corrected",
                 translation_review_comparison_request_sha256=ref,
                 translation_comparative_review=verdict,
                 translation_reviewed_text=r["translated_text"])
    record = {"base_sha256": "batch", "entries": entries, "requests": {ref: request}}
    return {"utterances": rows}, {"schema": SCHEMA,
        "records": {"batch": {"record": record, "sha256": digest(record)}}}


def test_replay_comparison_reconstructs_one_atomic_decision():
    from scripts.evaluate_semantic_review import replay_comparisons
    for atomic in (False, True):
        contract, checkpoint = comparison_fixture(atomic)
        result = replay_comparisons(contract, checkpoint)
        assert result["decision_count"] == 1
        decision, = result["decisions"]
        assert decision["atomic"] == atomic
        assert decision["replayed_choice"] == "proposal"
        assert [r["id"] for r in decision["allocation"]] == [r["id"] for r in contract["utterances"]]
        assert [r["selected"] for r in decision["allocation"]] == [r["translated_text"] for r in contract["utterances"]]
        assert decision["allocation"][0]["speaker_id"] == "S01"
        assert decision["allocation"][0]["source_start"] == 1


def test_replay_comparison_distinguishes_veto_from_comparator_choice():
    from scripts.evaluate_semantic_review import replay_comparisons
    contract, checkpoint = comparison_fixture()
    row = contract["utterances"][0]
    row.update(translated_text=row["machine_translated_text"],
               translation_review_status="review_rejected_polarity_preserved_machine_translation")
    row.pop("translation_comparative_review")
    result = replay_comparisons(contract, checkpoint)
    decision, = result["decisions"]
    assert decision["replayed_choice"] == "proposal"
    assert decision["allocation"][0]["selected"] == row["machine_translated_text"]
    assert "polarity" in decision["allocation"][0]["selection_status"]


def test_replay_comparison_rejects_tampered_or_incomplete_bindings():
    import pytest
    from nvidia_transcribe.recording_context import digest
    from scripts.evaluate_semantic_review import replay_comparisons
    contract, checkpoint = comparison_fixture(True)
    corrupted = deepcopy(checkpoint)
    record = corrupted["records"]["batch"]["record"]
    next(iter(record["requests"].values()))["response"] = []
    corrupted["records"]["batch"]["sha256"] = digest(record)
    with pytest.raises(ValueError, match="request digest mismatch"):
        replay_comparisons(contract, corrupted)
    changed = deepcopy(contract)
    changed["utterances"][1]["source_text"] = "different"
    with pytest.raises(ValueError, match="source/primary binding"):
        replay_comparisons(changed, checkpoint)
    missing = deepcopy(contract)
    missing["utterances"][0].pop("translation_review_comparison_request_sha256")
    with pytest.raises(ValueError, match="lacks comparison request"):
        replay_comparisons(missing, checkpoint)
    mixed = deepcopy(contract)
    r = mixed["utterances"][1]
    r.update(translated_text=r["machine_translated_text"],
             translation_review_status="review_rejected_dependent_passage_preserved_machine_translation")
    with pytest.raises(ValueError, match="Partially selected atomic comparison"):
        replay_comparisons(mixed, checkpoint)


def test_replay_comparison_reports_rows_without_final_reference():
    from scripts.evaluate_semantic_review import replay_comparisons
    contract, checkpoint = comparison_fixture()
    extra = row(2, "三", "Three.", "Three.", 3, 4)
    extra["translation_review_status"] = "review_deferred_comparative_preserved_machine_translation"
    contract["utterances"].append(extra)
    result = replay_comparisons(contract, checkpoint)
    assert result["rows_without_final_comparison_reference"] == [{
        "id": extra["id"], "status": extra["translation_review_status"],
        "comparison_state": "no_final_contract_reference"}]


def test_replay_comparison_rejects_speaker_timing_drift_in_owned_and_context_rows():
    import json
    import pytest
    from nvidia_transcribe.recording_context import digest
    from scripts.evaluate_semantic_review import replay_comparisons

    contract, checkpoint = comparison_fixture(True)
    context = row(2, "三", "Three.", "Three.", 4, 5)
    context["translation_review_status"] = "unchanged"
    contract["utterances"].append(context)
    wrapped = checkpoint["records"]["batch"]
    record = wrapped["record"]
    old_ref, = record["requests"]
    request = record["requests"].pop(old_ref)
    payload = json.loads(request["messages"][-1]["content"])
    payload["ordered_passage"].append({"context_only": True, "row": {
        "utterance_id": context["id"], "source_text": context["source_text"],
        "machine_translation": context["machine_translated_text"],
        "proposed_translation": context["translated_text"], "speaker": "S01",
        "start": 4, "end": 5}})
    request["messages"][-1]["content"] = json.dumps(payload)
    ref = digest(request)
    record["requests"][ref] = request
    for item in record["entries"].values():
        item["comparison_request_sha256"] = ref
    for r in contract["utterances"][:2]:
        r["translation_review_comparison_request_sha256"] = ref
    wrapped["sha256"] = digest(record)
    assert replay_comparisons(contract, checkpoint)["decision_count"] == 1

    for index in (0, 1, 2):
        for field, value in (("speaker_id", "S09"), ("source_start", 50), ("source_end", 60)):
            altered = deepcopy(contract)
            altered["utterances"][index][field] = value
            with pytest.raises(ValueError, match="speaker/timing binding"):
                replay_comparisons(altered, checkpoint)

    # The production request uses a truthy local speaker or the global one.
    fallback = deepcopy(contract)
    fallback["utterances"][0].update(speaker_id=None, global_speaker_id="S01")
    assert replay_comparisons(fallback, checkpoint)["decisions"][0]["allocation"][0]["speaker_id"] == "S01"


def test_replay_comparison_distinguishes_explicit_unknown_from_absent_wire_metadata():
    import json
    import pytest
    from nvidia_transcribe.recording_context import digest
    from scripts.evaluate_semantic_review import replay_comparisons

    contract, checkpoint = comparison_fixture()
    row = contract["utterances"][0]
    row.update(speaker_id=None, source_start=None, source_end=None)
    wrapped = checkpoint["records"]["batch"]
    record = wrapped["record"]
    old_ref, = record["requests"]
    request = record["requests"].pop(old_ref)
    payload = json.loads(request["messages"][-1]["content"])
    stored = payload["ordered_passage"][0]["constituents"][0]
    stored.update(speaker=None, start=None, end=None)

    def bind():
        request["messages"][-1]["content"] = json.dumps(payload)
        record["requests"].clear()
        ref = digest(request)
        record["requests"][ref] = request
        record["entries"][row["id"]]["comparison_request_sha256"] = ref
        row["translation_review_comparison_request_sha256"] = ref
        wrapped["sha256"] = digest(record)

    bind()
    allocation = replay_comparisons(contract, checkpoint)["decisions"][0]["allocation"][0]
    assert allocation["speaker_id"] is None
    assert allocation["source_start"] is None
    assert allocation["source_end"] is None
    for field in ("speaker", "start", "end"):
        stored.pop(field)
        bind()
        with pytest.raises(ValueError, match="speaker/timing binding"):
            replay_comparisons(contract, checkpoint)
        stored[field] = None

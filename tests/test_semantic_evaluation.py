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
             "comparisons":[{"key":"d01","target_ids":["a"],"atomic":False}],
             "caption_alternatives":[{"id":"a","alternatives":[{"caption_id":"cap-a"}]}]}
    messages=[{"role":"system","content":"Compare meaning."},
              {"role":"user","content":json.dumps(payload)}]
    response=[{"finish_reason":"stop","message":{"content":
        '{"decisions":{"d01":{"choice":"proposal","reason":"Preserves condition."}}}'}}]
    key=progress.request(record,"comparison",messages,{},{"choices":response})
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


def test_prepare_source_nomination_replay_uses_complete_historical_abstention(tmp_path):
    import json
    import pytest
    from types import SimpleNamespace
    from nvidia_transcribe import translation_review
    from nvidia_transcribe.review_execution import ReviewProgress
    from scripts.evaluate_semantic_review import prepare_source_nomination_replay
    rows=[row(0,"甲。","A.","A.",1,2),row(1,"乙。","B.","B.",3,4)]
    ids=[r["id"] for r in rows]
    context={"video_status":"sampled","candidate_sample_count":1,
             "occurrences":[{"id":uid,"status":"unknown"} for uid in ids]}
    provider=SimpleNamespace(identity={"available":True,"duration_s":30,
                                     "visual_resource":"vision","acoustic_resource":"audio"},
                             caption_context=lambda rows,receipts:context)
    entries=[translation_review._entry(r,i) for i,r in enumerate(rows)]
    payload={"target_utterances":[{k:v for k,v in e.items() if k!="machine_translation"} for e in entries],
             "context_before":[],"context_after":[],"caption_context":context}
    none={"kind":"none","reference_id":"","question":"","reason":"No request","focus":"none"}
    body={"reviews":[{"utterance_id":uid,"corrected_text":r["translated_text"],
                     "reason":"Initial proposal","discourse_terms":[],"evidence_request":none}
                    for uid,r in zip(ids,rows)]}
    cp=tmp_path/"progress.json"
    progress=ReviewProgress(cp,False)
    state=progress.admit({"test":1},[],[],context)
    key=progress.request(state,"proposal",
        [{"role":"system","content":"Historical."},{"role":"user","content":json.dumps(payload)}],
        {},{"choices":[{"finish_reason":"stop","message":{"content":json.dumps(body)}}]})
    state["proposal_request_sha256"]=key
    progress.entries(state,{})
    before=cp.read_bytes()
    contract={"source_language":"zh","utterances":rows}
    request,initial,spec=prepare_source_nomination_replay(cp,key,contract,provider,1,ids[0])
    assert set(initial)==set(ids) and set(spec["aliases"].values())==set(ids)
    assert spec["spare"]==1
    assert "Initial proposal" not in json.dumps(spec["messages"])
    assert "machine_translation" not in json.dumps(spec["messages"])
    assert cp.read_bytes()==before
    wrong=deepcopy(contract)
    wrong["utterances"][0]["source_text"]="不同。"
    with pytest.raises(ValueError,match="source context mismatch"):
        prepare_source_nomination_replay(cp,key,wrong,provider,1,ids[0])
    with pytest.raises(ValueError,match="historical abstention"):
        prepare_source_nomination_replay(cp,key,contract,provider,1,"foreign")

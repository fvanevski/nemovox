"""Review-only passage interpretation retains canonical and physical ownership."""
from copy import deepcopy
import json
import pytest

from nvidia_transcribe import connected_units as cu
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.subtitles import render_subtitles, SubtitleConfig
from test_connected_units import row, attach, config, Review, review, owned_blocks, member_ids


def specimen():
    return [row(0,"Il ne faut pas.",1,2,"You must not."),
            row(1,"Que tu lui donnes le dossier.",2.1,3,"That you give him the file."),
            row(2,"Pourquoi ?",4,5,"Why?",speaker="S02"),
            row(3,"C'est interdit.",5.1,6,"It is forbidden.",speaker="S01")]


def proposals(rows):
    return {r["id"]:t for r,t in zip(rows,["You must not","give him the file.","Why?","It is forbidden."])}


def test_review_passage_is_not_joint_mt_or_display_permission():
    rows=specimen()
    assert not cu.nominate(rows)
    assert cu.boundary_reasons(rows[:1],rows[1],rows)==["terminal_punctuation"]
    result=cu.bind_review_passages(rows)
    assert cu.groups(result)==[[0,1],[2],[3]]
    assert rows==specimen()
    candidate=result[0]["translation_unit_candidate"]
    assert candidate==cu.passage_record(rows[:2]) and "joint_mt" not in candidate
    assert all(r.get("translation_unit_candidate")==candidate for r in result[:2])
    assert not any(r.get("translation_unit_candidate") for r in result[2:])
    assert cu.bind_review_passages(result)==result


@pytest.mark.parametrize("change",["speaker","gap","overlap","order","bound","repeat","untimed","intervening"])
def test_protected_boundary_remains_protected(change):
    rows=specimen()[:2]
    if change=="speaker": rows[1]["speaker_id"]="S02"
    if change=="gap": rows[1].update(source_start=2.5)
    if change=="overlap": rows[1].update(source_start=1.9)
    if change=="order": rows[1]["timestamp_provenance"]["native_event_index"]=3
    if change=="bound": rows[1]["source_quality_status"]="unresolved_wording"
    if change=="repeat": rows[1]["source_text"]=rows[0]["source_text"]
    if change=="untimed": rows[1]["source_start"]=None
    if change=="intervening": rows.append(row(2,"Autre.",1.8,2.2,speaker="S03"))
    assert not cu.nominate(rows)
    assert not any(r.get("translation_unit_candidate") for r in cu.bind_review_passages(rows))


def test_existing_riva_candidate_priority():
    rows=attach([row(0,"Il dit",1,2),row(1,"bonjour.",2.1,3),
                 row(2,"Au revoir.",3.1,4)])
    assert cu.groups(rows)==[[0,1],[2]]
    assert cu.bind_review_passages(rows)==rows


def test_exact_atomic_review_resume_and_physical_separation(tmp_path):
    rows=cu.bind_review_passages(specimen())
    path=tmp_path/"review.json"
    client=Review(proposals(rows))
    out,report=review(rows,client,language="fr",checkpoint_path=path)
    assert report["status"]=="completed" and len(client.calls)==2
    block,=owned_blocks(client.calls[1])
    assert block["atomic"] and member_ids(block)==[r["id"] for r in rows[:2]]
    assert report["review_passage_selected_count"]==1
    assert out[0]["translation_unit"]==out[1]["translation_unit"]
    assert out[0]["translation_unit"]["selection"]==cu.PASSAGE_SELECTION
    assert [r["source_text"] for r in out]==[r["source_text"] for r in rows]
    assert [r["machine_translated_text"] for r in out]==[r["machine_translated_text"] for r in rows]
    replay=Review({})
    again,summary=review(rows,replay,language="fr",checkpoint_path=path)
    assert not replay.calls and again==out and summary["api_calls"]==0
    contract={"source_language":"fr","utterances":out,"translation_review":report}
    first=render_subtitles(contract,output_dir=tmp_path,episode_stem="passage",
        config=SubtitleConfig(ass_layout="standard"),formats=("srt","ass"))
    from pathlib import Path
    files={k:Path(v).read_bytes() for k,v in first["outputs"].items()}
    second=render_subtitles(contract,output_dir=tmp_path,episode_stem="passage",
        config=SubtitleConfig(ass_layout="standard"),formats=("srt","ass"))
    assert all(Path(v).read_bytes()==files[k] for k,v in second["outputs"].items())
    assert first["cue_lineage"]==second["cue_lineage"]
    assert all(r.get("display_allocation_basis") is None for r in first["cue_lineage"])
    assert all(len(r.get("display_occurrence_ids") or [r["occurrence_id"]])==1
               for r in first["cue_lineage"])
    assert any(b"You must not" in data and b"give him the file." in data for data in files.values())
    assert {r["occurrence_id"] for r in first["cue_lineage"]}>={r["id"] for r in rows[:2]}


def test_reject_whole_passage_and_preserve_other_owner():
    rows=cu.bind_review_passages(specimen())
    p=proposals(rows)
    p[rows[3]["id"]]="It's forbidden."
    out,report=review(rows,Review(p,reject_joint=True),language="fr")
    assert [r["translated_text"] for r in out[:2]]==[r["machine_translated_text"] for r in rows[:2]]
    assert out[3]["translated_text"]=="It's forbidden."
    assert not report["review_passage_selected_count"]
    with pytest.raises(ValueError,match="complete connected candidate"):
        review(rows,Review(p),target_utterance_ids={rows[0]["id"]})


def test_review_passage_identity_and_offline_selection_not_forgeable():
    rows=cu.bind_review_passages(specimen())
    out,_=review(rows,Review(proposals(rows)),language="fr")
    wrong=deepcopy(out)
    wrong[0]["translation_unit_candidate"]["joint_mt"]="invented"
    with pytest.raises(ValueError,match="Invalid selected review passage"):
        cu.validate_selected_units(wrong)
    wrong=deepcopy(out)
    for r in wrong[:2]:
        r["translation_unit"]["selection"]="jointly_adjudicated"
        body={k:v for k,v in r["translation_unit"].items() if k!="unit_id"}
        r["translation_unit"]["unit_id"]="linguistic-"+cu.digest(body)
    with pytest.raises(ValueError,match="Invalid selected review passage"):
        cu.validate_selected_units(wrong)


@pytest.mark.parametrize("stage",["proposal","comparison"])
def test_rehashed_receipt_cannot_remove_passage_membership(tmp_path,stage):
    rows=cu.bind_review_passages(specimen())
    path=tmp_path/"review.json"
    review(rows,Review(proposals(rows)),language="fr",checkpoint_path=path)
    document=json.loads(path.read_text())
    wrapped,=document["records"].values()
    state=wrapped["record"]
    old,=[k for k,v in state["requests"].items() if v["stage"]==stage]
    request=state["requests"].pop(old)
    payload=json.loads(request["messages"][-1]["content"])
    target=(payload["target_utterances"][0] if stage=="proposal" else
            next(b["constituents"][0] for b in payload["ordered_passage"] if "key" in b))
    target["connected_hypothesis"]=None
    request["messages"][-1]["content"]=json.dumps(payload,ensure_ascii=False,separators=(",",":"))
    new=digest(request)
    state["requests"][new]=request
    if stage=="proposal":
        state["proposal_request_sha256"]=new
    else:
        for entry in state["entries"].values():
            if entry.get("comparison_request_sha256")==old:
                entry["comparison_request_sha256"]=new
    wrapped["sha256"]=digest(state)
    path.write_text(json.dumps(document))
    client=Review({})
    out,report=review(rows,client,language="fr",checkpoint_path=path)
    assert report["status"]=="completed_with_errors" and not client.calls
    assert any("connected hypothesis mismatch" in e for e in report["errors"])
    assert all(r["translated_text"]==r["machine_translated_text"] for r in out)


def test_public_pipeline_adds_passage_only_after_primary_mt(tmp_path,monkeypatch):
    from dataclasses import replace
    from nvidia_transcribe.moss_recording import build_native_recording
    from nvidia_transcribe.subtitle_pipeline import SubtitlePipelineConfig, generate_subtitles
    from nvidia_transcribe.translation import TranslationConfig
    from test_connected_units import fake_worker
    recording=build_native_recording({"path":"clip.wav"},"fr",{"model":"local"},
        {"text":"[1][S0]Il ne faut pas.[2][2.1][S0]Que tu lui donnes le dossier.[4]",
         "generated_tokens":120,"max_new_tokens":4096,"prompt_len":200,"max_input_tokens":131072},
        10.,"audio")
    raw=tmp_path/"recording.contract.json"
    raw.write_text(json.dumps(recording))
    a,b=[r["id"] for r in recording["utterances"]]
    calls=fake_worker(monkeypatch,{a:"You must not.",b:"That you give him the file."})
    client=Review({a:"You must not",b:"give him the file."})
    cfg=SubtitlePipelineConfig(translation=TranslationConfig(backend="riva"),
        translation_review=config(),source_quality="off",review_evidence="off")
    out=tmp_path/"job"
    meta=generate_subtitles(recording_contract_path=raw,output_dir=out,config=cfg,text_client=client)
    assert len(calls)==1 and len(calls[0]["items"])==2
    assert meta["translation"]["connected_candidate_count"]==0
    assert meta["translation_review"]["review_passage_selected_count"]==1
    assert len(client.calls)==2 and owned_blocks(client.calls[1])[0]["atomic"]
    contract=out/"translated.contract.json"
    before=contract.read_bytes()
    again=generate_subtitles(output_dir=out,config=replace(cfg,re_render_only=True))
    assert contract.read_bytes()==before and again["cue_lineage"]==meta["cue_lineage"]
    assert len(calls)==1 and len(client.calls)==2


def test_actual_initial_pair_delta_and_no_passage_cache(tmp_path):
    from scripts.evaluate_review_passages import verify_initial_pair
    rows=specimen()
    candidate=cu.bind_review_passages(rows)
    ids=[r["id"] for r in rows]
    item={"primary_rows":rows,"candidate_rows":candidate}
    for label,source in (("baseline",rows),("candidate",candidate)):
        out=tmp_path/label
        out.mkdir()
        review(source,Review(proposals(source)),language="fr",checkpoint_path=out/"translation-review.checkpoint.json")
    proof=verify_initial_pair(tmp_path/"baseline",tmp_path/"candidate",item,ids)
    assert proof["exact_declared_delta"]
    assert len(proof["changed_candidate_records"])==2
    isolated=rows[2:]
    assert cu.bind_review_passages(isolated)==isolated
    p=tmp_path/"control.json"
    client=Review(proposals(rows))
    old,_=review(isolated,client,language="fr",checkpoint_path=p)
    fresh=Review(proposals(rows))
    result,summary=review(cu.bind_review_passages(isolated),fresh,language="fr",checkpoint_path=p)
    assert not fresh.calls and summary["api_calls"]==0 and result==old


def assessment(*, first="preserved", second="gain", relation="gain", dependency="coupled"):
    return {"dependency":dependency, **{key:{"verdict":value,"reason":"fixture assessment"}
        for key,value in (("first",first),("second",second),("relation",relation))}}


@pytest.mark.parametrize("values,expected",[
    ({"first":"loss"},"reported_material_loss"),
    ({"relation":"uncertain"},"reported_material_uncertainty"),
    ({"second":"preserved","relation":"preserved"},"no_reported_material_gain"),
    ({},None),
    ({"dependency":"independent","relation":"preserved"},None),
])
def test_structured_assessment_preserves_raw_choice_and_enforces_gate(values,expected):
    from nvidia_transcribe.review_execution import keyed_schema,keyed_decisions,validate_assessed_selection
    aliases,schema=keyed_schema(["pair","singleton"],assessment_keys={"d01"})
    assert schema["properties"]["decisions"]["properties"]["d01"]["required"]==[
        "passage_assessment","choice","reason"]
    assert schema["properties"]["decisions"]["properties"]["d02"]["required"]==["choice","reason"]
    body={"decisions":{"d01":{"passage_assessment":assessment(**values),
                            "choice":"proposal","reason":"fixture reported choice"},
                       "d02":{"choice":"proposal","reason":"ordinary decision"}}}
    reply={"choices":[{"finish_reason":"stop","message":{"content":json.dumps(body)}}]}
    result=keyed_decisions(reply,aliases,schema)
    assert result["pair"]["reported_choice"]=="proposal"
    assert result["pair"]["assessment_veto"]==expected
    assert result["pair"]["choice"]==("original" if expected else "proposal")
    assert result["singleton"]=={"utterance_id":"singleton","choice":"proposal","reason":"ordinary decision"}
    validate_assessed_selection(result["pair"])
    # No automatic promotion of original even if the assessments report gain.
    body["decisions"]["d01"]["choice"]="original"
    reply["choices"][0]["message"]["content"]=json.dumps(body)
    assert keyed_decisions(reply,aliases,schema)["pair"]["choice"]=="original"


@pytest.mark.parametrize("fault",["missing","invalid_enum","missing_reason","extra_key","duplicate"])
def test_malformed_assessment_is_not_a_valid_decision(fault):
    from nvidia_transcribe.review_execution import keyed_schema,keyed_decisions
    aliases,schema=keyed_schema(["pair"],assessment_keys={"d01"})
    d={"choice":"proposal","reason":"fixture","passage_assessment":assessment()}
    if fault=="missing": del d["passage_assessment"]
    if fault=="invalid_enum": d["passage_assessment"]["first"]["verdict"]="maybe"
    if fault=="missing_reason": d["passage_assessment"]["first"]["reason"]=""
    if fault=="extra_key": d["passage_assessment"]["first"]["owner"]="other"
    raw=json.dumps({"decisions":{"d01":d}})
    if fault=="duplicate": raw=raw.replace('"dependency": "coupled"', '"dependency": "coupled", "dependency": "independent"')
    with pytest.raises(ValueError):
        keyed_decisions({"choices":[{"finish_reason":"stop","message":{"content":raw}}]},aliases,schema)


class MixedAssessmentReview(Review):
    def complete(self,*,messages,**kwargs):
        reply=super().complete(messages=messages,**kwargs)
        body=json.loads(reply["choices"][0]["message"]["content"])
        for decision in body.get("decisions",{}).values():
            if "passage_assessment" in decision:
                decision["passage_assessment"]=assessment(first="loss",relation="preserved")
        reply["choices"][0]["message"]["content"]=json.dumps(body)
        return reply


def test_actual_passage_veto_atomic_rollback_other_owner_and_resume(tmp_path):
    rows=cu.bind_review_passages(specimen())
    p=proposals(rows)
    p[rows[3]["id"]]="It's forbidden."
    cp=tmp_path/"review.json"
    c=MixedAssessmentReview(p)
    out,report=review(rows,c,language="fr",checkpoint_path=cp)
    assert report["status"]=="completed" and len(c.calls)==2
    assert [r["translated_text"] for r in out[:2]]==[r["machine_translated_text"] for r in rows[:2]]
    assert out[3]["translated_text"]=="It's forbidden."
    assert not report["review_passage_selected_count"]
    for row in out[:2]:
        decision=row["translation_comparative_review"]
        assert decision["reported_choice"]=="proposal" and decision["choice"]=="original"
        assert decision["assessment_veto"]=="reported_material_loss"
    raw=cp.read_bytes()
    resume=Review({})
    again,summary=review(rows,resume,language="fr",checkpoint_path=cp)
    assert not resume.calls and summary["api_calls"]==0 and again==out and cp.read_bytes()==raw


def test_scoped_policy_retires_affected_batch_not_unaffected(tmp_path,monkeypatch):
    import nvidia_transcribe.translation_review as tr
    rows=cu.bind_review_passages(specimen())
    cp=tmp_path/"review.json"
    p=proposals(rows)
    policy=tr.PASSAGE_ASSESSMENT_POLICY
    # Different policy marker simulates a previous affected batch identity,
    # not an alternate production mode or historical model output.
    monkeypatch.setattr(tr,"PASSAGE_ASSESSMENT_POLICY","prior-experiment-fixture")
    old=Review(p)
    review(rows,old,language="fr",checkpoint_path=cp)
    assert len(old.calls)==2
    unchanged=rows[2:]
    separate=tmp_path/"unaffected.json"
    review(unchanged,Review(p),language="fr",checkpoint_path=separate)
    monkeypatch.setattr(tr,"PASSAGE_ASSESSMENT_POLICY",policy)
    current=Review(p)
    review(rows,current,language="fr",checkpoint_path=cp)
    assert len(current.calls)==2
    ordinary=Review({})
    _,report=review(unchanged,ordinary,language="fr",checkpoint_path=separate)
    assert not ordinary.calls and report["api_calls"]==0


def test_selected_receipt_rejects_inconsistent_assessment(tmp_path):
    rows=cu.bind_review_passages(specimen())
    out,_=review(rows,Review(proposals(rows)),language="fr")
    bad=deepcopy(out)
    for r in bad[:2]:
        r["translation_review_passage"]["verdict"]["passage_assessment"]["first"]["verdict"]="loss"
    with pytest.raises(ValueError,match="inconsistent_passage_assessment_receipt"):
        cu.validate_selected_units(bad)


def test_rehashed_checkpoint_cannot_admit_reported_loss(tmp_path):
    rows=cu.bind_review_passages(specimen())
    cp=tmp_path/"review.json"
    review(rows,Review(proposals(rows)),language="fr",checkpoint_path=cp)
    document=json.loads(cp.read_text())
    wrapped,=document["records"].values()
    state=wrapped["record"]
    old,=[k for k,v in state["requests"].items() if v["stage"]=="comparison"]
    req=state["requests"].pop(old)
    response=json.loads(req["response"][0]["message"]["content"])
    response["decisions"]["d01"]["passage_assessment"]["first"]["verdict"]="loss"
    req["response"][0]["message"]["content"]=json.dumps(response)
    new=digest(req)
    state["requests"][new]=req
    for entry in state["entries"].values():
        if entry.get("comparison_request_sha256")==old:
            entry["comparison_request_sha256"]=new
    wrapped["sha256"]=digest(state)
    cp.write_text(json.dumps(document))
    replay=Review({})
    out,summary=review(rows,replay,language="fr",checkpoint_path=cp)
    assert summary["status"]=="completed_with_errors" and not replay.calls
    assert any("comparative receipt mismatch" in e for e in summary["errors"])
    assert all(r["translated_text"]==r["machine_translated_text"] for r in out)


@pytest.mark.parametrize("language,name",[("fr","FIXED_FR"),("zh","FIXED_ZH")])
def test_novel_fixed_controls_use_actual_serializer_and_no_answer_keys(language,name):
    from scripts import qualify_passage_assessment as qa
    from nvidia_transcribe import review_execution as ex
    report={"batch_size":12}
    case=qa.synthetic_fixed(language,getattr(qa,name),report,"Evaluate exact source and alternatives. RESPONSE CONTRACT: prior")
    baseline,candidate=case["baseline"],case["candidate"]
    assert baseline["messages"][-1]==candidate["messages"][-1]
    assert len(case["expected"])==4 and list(case["expected"].values()).count("proposal") in (1,2)
    assert "expected" not in json.loads(candidate["messages"][-1]["content"])
    messages,schema=ex.assessment_messages(baseline["messages"],case["aliases"])
    assert messages==candidate["messages"] and schema==candidate["schema"]
    aliases,rows,members=ex.comparison_ownership(json.loads(messages[-1]["content"]),schema)
    assert aliases==case["aliases"] and members==case["members"] and len(rows)==8
    assert all("passage_assessment" in prop["required"]
               for prop in schema["properties"]["decisions"]["properties"].values())

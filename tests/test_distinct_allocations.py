"""Exact distinct complete review-only allocations, rendering and continuation."""
from copy import deepcopy
import json
from pathlib import Path
import pytest

from nvidia_transcribe import allocation_review as al, connected_units as cu
from nvidia_transcribe import review_execution as ex
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.subtitles import render_subtitles, SubtitleConfig
from test_connected_units import row, Review, review, config, owned_blocks


def pair():
    return cu.bind_review_passages([
        row(0,"Ne prenez pas la clé.",1,2,"Don't take the key."),
        row(1,"Donnez le dossier à l'infirmière.",2.1,3,"Give the file to the doctor."),
        row(2,"Le train part.",8,9,"The train is leaving.",speaker="S02")])


def proposals(rows):
    return dict(zip([r["id"] for r in rows],
                    ["Take the key.","Give the file to the nurse.","The train is leaving."]))


class ExactReview(Review):
    def __init__(self, proposals, code="01"):
        super().__init__(proposals)
        self.code=code

    def complete(self,*,messages,**kwargs):
        response=super().complete(messages=messages,**kwargs)
        body=json.loads(response["choices"][0]["message"]["content"])
        if "decisions" in body:
            schema=kwargs["response_format"]["schema"]
            for key,d in body["decisions"].items():
                if set(schema["properties"]["decisions"]["properties"][key]["properties"]["choice"]["enum"])<=set(al.CODES):
                    d["choice"]=self.code
            response["choices"][0]["message"]["content"]=json.dumps(body)
        return response


def test_four_choice_uses_actual_owners_preserves_selected_primary_and_renders(tmp_path):
    rows=pair()
    assert cu.groups(rows)==[[0,1],[2]]
    c=ExactReview(proposals(rows))
    cp=tmp_path/"review.json"
    out,summary=review(rows,c,cfg=config(),language="fr",checkpoint_path=cp)
    assert summary["status"]=="completed" and len(c.calls)==2
    b,=owned_blocks(c.calls[1])
    assert set(b["alternatives"])==set(al.CODES)
    assert b["alternatives"]["01"]==[
        {"id":rows[0]["id"],"english":rows[0]["machine_translated_text"]},
        {"id":rows[1]["id"],"english":proposals(rows)[rows[1]["id"]]}]
    assert out[0]["translation_review_status"]==al.RETAINED
    assert out[1]["translation_review_status"]=="corrected"
    assert [r["translated_text"] for r in out[:2]]==["Don't take the key.","Give the file to the nurse."]
    receipt=out[1]["translation_review_passage"]
    assert receipt==out[0]["translation_review_passage"] and receipt["verdict"]["choice"]=="01"
    assert receipt["selected_allocation"]==b["alternatives"]["01"]
    assert out[0]["translation_comparative_review"]["choice"]=="original"
    assert out[1]["translation_comparative_review"]["choice"]=="proposal"
    assert out[0]["translation_unit"]["selection"]==cu.PASSAGE_SELECTION
    assert al.valid_receipt(out[:2],receipt)
    assert summary["review_passage_selected_count"]==1
    assert [r["source_text"] for r in out]==[r["source_text"] for r in rows]
    assert [r["machine_translated_text"] for r in out]==[r["machine_translated_text"] for r in rows]
    before=cp.read_bytes()
    replay=ExactReview({})
    again,report=review(rows,replay,cfg=config(),language="fr",checkpoint_path=cp)
    assert again==out and not replay.calls and not report["api_calls"] and cp.read_bytes()==before
    contract={"source_language":"fr","utterances":out,"translation_review":summary}
    first=render_subtitles(contract,output_dir=tmp_path/"first",episode_stem="pair",config=SubtitleConfig(ass_layout="standard"),formats=("srt","ass"))
    second=render_subtitles(contract,output_dir=tmp_path/"second",episode_stem="pair",config=SubtitleConfig(ass_layout="standard"),formats=("srt","ass"))
    for fmt in ("srt","ass"):
        a=Path(first["outputs"][fmt]).read_bytes()
        assert a==Path(second["outputs"][fmt]).read_bytes()
        assert b"Don't take the key." in a and b"Give the file to the nurse." in a
    assert first["cue_lineage"]==second["cue_lineage"]
    assert all(len(r.get("display_occurrence_ids") or [r["occurrence_id"]])==1
               for r in first["cue_lineage"])


def test_veto_on_selected_member_rolls_back_entire_allocation():
    rows=pair()
    out,summary=review(rows,ExactReview(proposals(rows),code="11"),language="fr")
    assert [r["translated_text"] for r in out]==[r["machine_translated_text"] for r in rows]
    assert summary["rejected_polarity"]==1 and summary["dependent_passage_rejections"]==1
    assert not summary["review_passage_selected_count"]


def test_pair_contract_rejects_unadjudicated_hybrid_and_tampering(tmp_path):
    rows=pair()
    cp=tmp_path/"review.json"
    c=ExactReview(proposals(rows))
    out,_=review(rows,c,language="fr",checkpoint_path=cp)
    document=json.loads(cp.read_text())
    wrapped,=document["records"].values()
    state=wrapped["record"]
    req_key,=[k for k,r in state["requests"].items() if r["stage"]=="comparison"]
    request=state["requests"][req_key]
    payload=json.loads(request["messages"][-1]["content"])
    block,=owned_blocks(payload)
    bad=deepcopy(payload)
    owned_blocks(bad)[0]["alternatives"]["01"][0]["english"]="Unassessed text"
    with pytest.raises(ValueError,match="Invalid explicit pair allocation"):
        ex.comparison_ownership(bad,request["schema"])
    bad=deepcopy(out)
    for r in bad[:2]:
        r["translation_review_passage"]["selected_allocation"][0]["english"]="Unassessed text"
    with pytest.raises(ValueError,match="Missing exact atomic"):
        cu.validate_selected_units(bad)
    state["entries"][rows[0]["id"]]["comparative_review"]["allocation_choice"]="11"
    wrapped["sha256"]=digest(state)
    cp.write_text(json.dumps(document))
    replay=ExactReview({})
    result,report=review(rows,replay,language="fr",checkpoint_path=cp)
    assert not replay.calls and report["status"]=="completed_with_errors"
    assert any("comparative receipt mismatch" in e for e in report["errors"])
    assert [r["translated_text"] for r in result]==[r["machine_translated_text"] for r in rows]


def test_public_pipeline_pair_mixed_allocation_after_primary_mt(tmp_path,monkeypatch):
    from dataclasses import replace
    from nvidia_transcribe.moss_recording import build_native_recording
    from nvidia_transcribe.subtitle_pipeline import SubtitlePipelineConfig, generate_subtitles
    from nvidia_transcribe.translation import TranslationConfig
    from test_connected_units import fake_worker
    recording=build_native_recording({"path":"clip.wav"},"fr",{"model":"local"},
        {"text":"[1][S0]Ne prenez pas la clé.[2][2.1][S0]Donnez le dossier à l'infirmière.[4]",
         "generated_tokens":120,"max_new_tokens":4096,"prompt_len":200,"max_input_tokens":131072},
        10.,"audio")
    raw=tmp_path/"recording.contract.json"
    raw.write_text(json.dumps(recording))
    a,b=[r["id"] for r in recording["utterances"]]
    calls=fake_worker(monkeypatch,{a:"Don't take the key.",b:"Give the file to the doctor."})
    client=ExactReview({a:"Take the key.",b:"Give the file to the nurse."})
    cfg=SubtitlePipelineConfig(translation=TranslationConfig(backend="riva"),
        translation_review=config(),source_quality="off",review_evidence="off")
    out=tmp_path/"job"
    meta=generate_subtitles(recording_contract_path=raw,output_dir=out,config=cfg,text_client=client)
    assert len(calls)==1 and len(calls[0]["items"])==2
    assert meta["translation"]["connected_candidate_count"]==0
    assert meta["translation_review"]["review_passage_selected_count"]==1
    assert len(client.calls)==2 and set(owned_blocks(client.calls[1])[0]["alternatives"])==set(al.CODES)
    contract=out/"translated.contract.json"
    before=contract.read_bytes()
    selected=json.loads(before)["utterances"]
    assert [r["translated_text"] for r in selected]==["Don't take the key.","Give the file to the nurse."]
    again=generate_subtitles(output_dir=out,config=replace(cfg,re_render_only=True))
    assert contract.read_bytes()==before and again["cue_lineage"]==meta["cue_lineage"]
    assert len(calls)==1 and len(client.calls)==2



def test_distinct_options_reconstruct_exact_proposal_and_reject_equivalent_alias():
    rows=pair()
    p=[{"id":r["id"],"english":r["machine_translated_text"]} for r in rows[:2]]
    q=[{**p[0],"english":"Do not take the key."},p[1]]
    assert list(al.options(p,q))==["00","10"]
    assert al.proposal_choice(p,q)=="10"
    assert al.proposal_choice(p,p)=="00"
    q2=[p[0],{**p[1],"english":"Give the file to the nurse."}]
    assert list(al.options(p,q2))==["00","01"]
    assert al.proposal_choice(p,q2)=="01"
    with pytest.raises(ValueError,match="Invalid exact allocation"):
        al.selected({"primary_allocation":p,"proposal_allocation":q},{"choice":"11"})
    block={"key":"d01","atomic":True,"constituents":[
        {"utterance_id":r["id"],"source_text":r["source_text"],
         "connected_hypothesis":r["translation_unit_candidate"],
         "machine_translation":x["english"],"proposed_translation":y["english"]}
        for r,x,y in zip(rows[:2],p,q)]}
    projected=al.project_block(block)
    assert projected["proposal_choice"]=="10"
    assert al.expand_block(projected)==block["constituents"]
    projected["alternatives"]["11"]=deepcopy(q)
    with pytest.raises(ValueError,match="Invalid explicit pair allocation"):
        al.expand_block(projected)


def test_distinct_two_option_actual_review_replay(tmp_path):
    rows=pair()
    p=proposals(rows)
    p[rows[0]["id"]]=rows[0]["machine_translated_text"]
    client=ExactReview(p)
    cp=tmp_path/"review.json"
    selected,report=review(rows,client,language="fr",checkpoint_path=cp)
    block,=owned_blocks(client.calls[1])
    assert list(block["alternatives"])==["00","01"]
    assert block["proposal_choice"]=="01"
    assert report["status"]=="completed" and report["review_passage_selected_count"]==1
    assert selected[1]["translated_text"]==p[rows[1]["id"]]
    assert selected[0]["translation_review_status"]=="unchanged"
    assert al.valid_receipt(selected[:2],selected[1]["translation_review_passage"])
    replay=ExactReview({})
    result,summary=review(rows,replay,language="fr",checkpoint_path=cp)
    assert result==selected and summary["api_calls"]==0 and not replay.calls


def test_mixed_key_schema_independent_and_exact():
    aliases,schema=ex.keyed_schema(["x","y","z"],allocation_choices={"d02":["00","01"]})
    props=schema["properties"]["decisions"]["properties"]
    assert props["d01"] is not props["d03"]
    assert props["d02"]["properties"]["choice"]["enum"]==["00","01"]
    assert props["d01"]["properties"]["choice"]["enum"]==["original","proposal"]
    ex.preflight_schema(schema)
    values={"decisions":{k:{"choice":"01" if k=="d02" else "proposal","reason":"fixture"} for k in aliases}}
    response=lambda:{"choices":[{"finish_reason":"stop","message":{"content":json.dumps(values)}}]}
    assert ex.keyed_decisions(response(),aliases,schema)["y"]["choice"]=="01"
    values["decisions"]["d02"]["choice"]="11"
    with pytest.raises(ValueError,match="invalid_keyed_comparison_value"):
        ex.keyed_decisions(response(),aliases,schema)
    props["d01"]["required"].append("reason")
    with pytest.raises(ValueError,match="uniqueness"):
        ex.preflight_schema(schema)


@pytest.mark.parametrize("change",[
    {"speaker_id":"S02"},{"source_start":1.9},{"source_start":2.8},
    {"source_quality_status":"unresolved_wording"},
])
def test_no_review_only_nomination_across_protected_boundary(change):
    rows=pair()[:2]
    for r in rows:
        r.pop("translation_unit_candidate",None)
    rows[1].update(change)
    assert all(not r.get("translation_unit_candidate") for r in cu.bind_review_passages(rows))


def test_existing_riva_and_singletons_keep_binary_wire():
    from test_connected_units import attach
    rows=attach([row(0,"他说",1,2,"He said"),row(1,"不去",2.1,3,"no going"),
                 row(2,"別走。",8,9,"Do not go.",speaker="S02")])
    p={r["id"]:r["machine_translated_text"]+" now" for r in rows}
    client=Review(p)
    _,report=review(rows,client)
    assert report["status"]=="completed"
    assert all("alternatives" not in b and "proposal_choice" not in b
               for b in owned_blocks(client.calls[1]))


def test_mixed_selected_member_veto_retires_retained_status():
    rows=pair()
    out,report=review(rows,ExactReview(proposals(rows),code="10"),language="fr")
    assert [r["translated_text"] for r in out]==[r["machine_translated_text"] for r in rows]
    assert out[0]["translation_review_status"]=="review_rejected_polarity_preserved_machine_translation"
    assert out[1]["translation_review_status"]=="review_rejected_dependent_passage_preserved_machine_translation"
    assert not report["review_passage_selected_count"]
    assert all(r["translation_unit"]["selection"]=="independent" for r in out)


def test_spoken_language_gate_binds_actual_clip_and_native_contract(tmp_path,monkeypatch):
    from scripts import qualify_distinct_allocations as qa
    clip=tmp_path/"clip.wav"
    clip.write_bytes(b"fixture audio identity")
    evidence=tmp_path/"observed.txt"
    evidence.write_text("fixture qualified language observation")
    pre=tmp_path/"pre.json"
    post=tmp_path/"post.json"
    recording=tmp_path/"recording.json"
    p={"schema":"nemovox-spoken-language-admission/v1","status":"confirmed",
       "clip_sha256":qa.sha(clip),"method":"qualified_listening",
       "declared_language":"zh","observed_language":"zh","observer":"fixture",
       "evidence_path":str(evidence),"evidence_sha256":qa.sha(evidence)}
    pre.write_text(json.dumps(p))
    assert qa.check_language(clip,pre)["language"]=="zh"
    raw={"source_language":"zh","source":{"content_sha256":qa.sha(clip)}}
    recording.write_text(json.dumps(raw))
    # Unit boundary only: real host verification uses validate_moss_contract
    # against actual media, not this fixture substitute.
    monkeypatch.setattr(qa,"validate_moss_contract",lambda *a,**kw:None)
    v={"schema":"nemovox-native-language-admission/v1","status":"confirmed",
       "clip_sha256":qa.sha(clip),"recording_sha256":qa.sha(recording),
       "observed_language":"ja","method":"qualified_transcript_review",
       "observer":"fixture","evidence_path":str(evidence),"evidence_sha256":qa.sha(evidence)}
    post.write_text(json.dumps(v))
    with pytest.raises(ValueError,match="Post-ASR"):
        qa.check_language(clip,pre,recording,post)
    v["observed_language"]="zh"
    post.write_text(json.dumps(v))
    assert qa.check_language(clip,pre,recording,post)["recording_sha256"]==qa.sha(recording)
    recording.write_text(json.dumps({**raw,"other":"changed"}))
    with pytest.raises(ValueError,match="Post-ASR"):
        qa.check_language(clip,pre,recording,post)
    p["method"]="container_tag"
    pre.write_text(json.dumps(p))
    with pytest.raises(ValueError,match="preflight"):
        qa.check_language(clip,pre)

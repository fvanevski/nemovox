"""Actual exact pair allocation, rendering, replay and selective context."""
from copy import deepcopy
import json
from pathlib import Path
import pytest

from nvidia_transcribe import allocation_review as al, connected_units as cu, progressive_review as pr
from nvidia_transcribe import review_execution as ex
from nvidia_transcribe.recording_context import RecordingContext, digest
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
                if schema["properties"]["decisions"]["properties"][key]["properties"]["choice"]["enum"]==list(al.CODES):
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


def test_independent_key_values_and_required_preflight():
    from scripts.qualify_progressive_review import assessed_request
    aliases,schema=ex.keyed_schema(["x","y","z"],allocation_keys={"d02"})
    props=schema["properties"]["decisions"]["properties"]
    assert props["d01"] is not props["d03"]
    assert props["d02"]["properties"]["choice"]["enum"]==list(al.CODES)
    assert props["d01"]["properties"]["choice"]["enum"]==["original","proposal"]
    ex.preflight_schema(schema)
    props["d01"]["required"].append("reason")
    with pytest.raises(ValueError,match="uniqueness"):
        ex.preflight_schema(schema)
    _,plain=ex.keyed_schema(["x","y","z"])
    request={"schema":plain,"messages":[{"role":"system","content":"Each value contains choice and a concise specific reason. "},
        {"role":"user","content":json.dumps({"ordered_passage":[{"key":"d01","atomic":True},
                    {"key":"d02","atomic":False},{"key":"d03","atomic":True}]})}]}
    repaired=assessed_request(request,aliases)
    values=repaired["schema"]["properties"]["decisions"]["properties"]
    assert values["d01"]["required"]==values["d03"]["required"]==["passage_assessment","choice","reason"]
    assert values["d02"]["required"]==["choice","reason"]
    assert all(v["required"]==["choice","reason"] for v in plain["properties"]["decisions"]["properties"].values())
    ex.preflight_schema(repaired["schema"])


def test_selective_projection_omits_unrelated_and_multiedit_without_explicit_term():
    rows=[row(0,"Le pharmacien est ici.",1,2,"The doctor is here."),
          row(1,"Le pharmacien attend dehors.",6,7,"The doctor waits outside."),
          row(2,"Le train part demain.",11,12,"The train leaves tomorrow.")]
    ids=[r["id"] for r in rows]
    base=RecordingContext(rows,"bilingual",160000)
    def receipt(index,selected):
        r=rows[index]
        return {"id":ids[index],"basis":"comparatively_selected","source_text":r["source_text"],
            "primary_english":r["machine_translated_text"],"selected_english":selected,
            "source_sha256":digest(r["source_text"]),"primary_sha256":digest(r["machine_translated_text"]),"terms":[]}
    a=receipt(0,"The pharmacist is here.")
    projection=pr.freeze_context(base.for_targets(1,2),{ids[0]:a},ids,1,2,160000)["projection"]
    assert projection and projection["dialogue"][0][1][0]["contrast"]["selected_quote"]=="pharmacist"
    assert pr.freeze_context(base.for_targets(2,3),{ids[0]:a},ids,2,3,160000)["projection"] is None
    b=receipt(0,"The doctor was not here yesterday.")
    assert pr.freeze_context(base.for_targets(1,2),{ids[0]:b},ids,1,2,160000)["projection"] is None
    c=receipt(0,"The doctor is here.")
    c["basis"]="proposal_matches_primary"
    assert pr.freeze_context(base.for_targets(1,2),{ids[0]:c},ids,1,2,160000)["projection"] is None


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


def test_multi_edit_requires_unique_target_primary_link():
    edit=pr._localized_edit("The vessel is here, next to a wall.",
                            "A cooking vessel is there, next to the wall.",
                            "Please clean the vessel before dinner.")
    assert edit is not None and edit["primary_quote"]=="The vessel"
    assert edit["target_primary_quote"]=="the vessel"
    assert edit["selected_quote"]=="A cooking vessel"
    assert pr._localized_edit("The vessel is here, next to a wall.",
                            "A cooking vessel is there, next to the wall.",
                            "Please close the door.") is None

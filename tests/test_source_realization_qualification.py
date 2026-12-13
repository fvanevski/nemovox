from copy import deepcopy
from pathlib import Path
import pytest
from scripts import qualify_source_realization as q

def row(i,source="甲",primary="A.",speaker="S"):
    return {"id":str(i),"source_text":source,"machine_translated_text":primary,
            "translated_text":primary,"speaker_id":speaker,"source_start":i*2.2+1,
            "source_end":i*2.2+3,"timestamp_provenance":{"backend":"moss_events","native_event_index":i}}

def connected(joint):
    rows=[row(0,"甲","A"),row(1,"乙。","B.")]
    c={**q.connected_units.request_record(rows,[]),"joint_mt":joint,"joint_input_tokens":4}
    for r in rows:r["translation_unit_candidate"]=deepcopy(c)
    return rows

def test_opportunity_not_semantic_oracle():
    assert q.route(connected("a b!"),[0,1])["arm"]=="A"
    actual=q.route(connected("A new allocation"),[0,1])
    assert actual["arm"]=="B" and actual["signals"][0]["kind"]=="connected_mt_lexical_disagreement"
    assert q.route(connected("A new allocation"),[0,1],force_off=True)["arm"]=="A"
    assert q.route(connected("A new allocation"),[0,1],bilingual_native=False)["arm"]=="A"
    assert q.route(connected("A new allocation"),[0,1],enabled=False)["arm"] is None
    with pytest.raises(ValueError):q.route(connected("A new allocation"),[0])

def test_bound_uncertainty_and_stale_marker():
    rows=[{**row(0),"source_quality_status":"unresolved_wording"}]
    rows=q.bind_review_uncertainty(rows,{"schema":"nemovox-current-source-quality/v1"})
    assert q.route(rows,[0])["signals"][0]["kind"]=="bound_source_uncertainty"
    rows[0]["source_text"]="changed"
    assert q.route(rows,[0])["arm"]=="A"

def test_only_realization_intervention():
    a=q.configuration("A");b=q.configuration("B")
    assert a.max_evidence_requests_per_batch==b.max_evidence_requests_per_batch==0
    assert a.semantic_processing.proposal==b.semantic_processing.proposal
    assert a.semantic_processing.comparison==b.semantic_processing.comparison
    assert b.semantic_processing.interpretation=="source" and b.semantic_processing.realization_use_interpretation
    assert not b.semantic_processing.comparison_use_interpretation
    assert b.semantic_processing.adjudication=="off" and b.semantic_processing.uncertainty_policy=="advisory"
    assert not b.semantic_processing.staged_selection

def test_fixture_actual_geometry():
    groups=q.fixture_groups(Path(__file__).resolve().parents[1])
    assert len(groups)==4
    assert [q.route(c["utterances"],idx)["arm"] for _,c,idx,_ in groups]==["B","B","B","A"]
    for gid,c,idx,requirements in groups:
        packet=q.source_packet(gid,c,idx,requirements)
        assert all("primary" not in row and "machine_translated_text" not in row for row in packet["source"])

def test_exposure_and_family_exclusion():
    def item(i,lang,kind="fresh"):
        return {"parent_media_sha256":format(i,"064x"),"family_sha256":format(i+100,"064x"),
                "lineage_evidence_sha256":"b"*64,"language":lang,"lineage":"original_recording",
                "reference_exposed":False,"candidate_exposed":False,"reference_conditioned":False,
                "audio_stream":0,"input_kind":kind}
    old=item(1,"zh")
    prior=[{k:old[k] for k in ("parent_media_sha256","family_sha256")}|{"evidence_sha256":"a"*64}]
    same_family={**item(2,"zh"),"family_sha256":old["family_sha256"]}
    inv={"schema":q.SCHEMA,"scope":"fixture","exposure_inventory_complete":True,"exposed":prior,
         "inputs":[old,same_family,item(4,"zh"),item(3,"zh","retained"),item(5,"ja")]}
    selected,rejected=q.choose(inv,prior)
    assert [x["parent_media_sha256"] for x in selected]==[format(i,"064x") for i in (3,4,5)]
    assert len(rejected)==2
    with pytest.raises(ValueError):q.choose({**inv,"exposed":[]},prior)

@pytest.mark.parametrize("a,b,new,repairs,regressions",[
    ("adequate","defective",True,0,1),("defective","defective",True,0,1),
    ("defective","adequate",False,1,0),("uncertain","adequate",False,0,0)])
def test_directional_protected_score(a,b,new,repairs,regressions):
    g={"id":"natural-01","cohort":"natural","language":"zh","route":{"arm":"B"}}
    plan={"groups":[g],"natural_full":False}
    key="natural-01:u";mapping={key:{"left":"A","right":"B"}}
    blind={"owners":{key:{}}}
    labels={"owners":{key:{"gradable":True,"protected":False}}}
    grades={"schema":q.SCHEMA,"blind_sha256":"x","assessed_without_mapping":True,"assessor":"fixture",
            "owners":{key:{"primary":"defective","left":{"proposal":a,"selected":a},
                "right":{"proposal":b,"selected":b},"left_new_material_defect":False,
                "right_new_material_defect":new,"basis":"fixture assessment"}}}
    costs={"natural-01":{"A":{"work_tokens":10,"native_wall_s":1},"B":{"work_tokens":5,"native_wall_s":1}}}
    result=q.evaluate(plan,blind,mapping,labels,grades,"x",{"status":"complete","preservation":True},costs)
    assert result["triggered_natural"]["repairs"]==repairs
    assert result["triggered_natural"]["regressions"]==regressions
    assert result["triggered_natural"]["protected_deteriorations"]==regressions
    assert result["screen_pass"] is False


def test_actual_canonical_proposal_and_comparison_wire_parity(tmp_path):
    import json
    from test_recording_review import Model, reply
    from nvidia_transcribe.translation_review import review_translated_utterances
    rows=[row(0,"一。","One."),row(1,"二。","Two.",speaker="T")]
    targets={r["id"] for r in rows}
    class Interpreter(Model):
        def complete(self,*,messages,**kwargs):
            p=json.loads(messages[-1]["content"])
            if "owned_keys" not in p:
                return super().complete(messages=messages,**kwargs)
            self.calls.append(p)
            values={}
            source={x["id"]:x["source_text"] for x in p["source_rows"]}
            for key,uid in p["owned_keys"].items():
                values[key]={"core":"Meaning "+uid,"h1":"Reading "+uid,"h2":"",
                    "material_uncertainty":"","incidental_uncertainty":"",
                    "support":[{"source_id":uid,"quote":source[uid]}]}
            return reply({"interpretation":values})
    parity=[]
    for arm in ("A","B"):
        client=Interpreter(lambda target,p:{"corrected_text":"Changed "+target["utterance_id"]})
        cp=tmp_path/(arm+".json")
        out,report=review_translated_utterances(deepcopy(rows),source_language="zh",
            config=q.configuration(arm),text_client=client,checkpoint_path=cp,resume=False)
        assert report["status"]=="completed",report["errors"]
        assert len(client.calls)==(3 if arm=="B" else 2)
        assert "source_interpretation_advisory" not in client.calls[-1]
        stages,commitment=q.wire_commitments(q.read(cp),targets,arm)
        parity.append(commitment)
        assert [x["stage"] for x in stages]==(["proposal","comparison"] if arm=="A"
                                              else ["interpretation","proposal","comparison"])
        assert all(r["source_text"]==o["source_text"] for r,o in zip(rows,out))
    assert parity[0]==parity[1]

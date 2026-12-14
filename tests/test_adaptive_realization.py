"""Deterministic current canonical-path tests for B2R; no live inference."""
from copy import deepcopy
import json
import pytest
from nvidia_transcribe import adaptive_realization as a, connected_units
from nvidia_transcribe.translation_review import review_translated_utterances
from scripts.qualify_source_realization import configuration, primary_rows
from test_recording_review import Model, reply, row

def ordinary(tmp_path, *, connected=False, nominate=True):
    rows=[row(0,"账房还在牢里。","The clerk is still in prison.",speaker="S0",start=0,end=1),
          row(1,"要问出谁给他的账册" if connected else "要问出谁给他的账册。",
              "Ask who gave him the ledger.",speaker="S1",start=2,end=3),
          row(2,"不是问掌柜本人。","Not the shopkeeper himself.",speaker="S1" if connected else "S2",
              start=3.2,end=4.5)]
    if connected:
        c={**connected_units.request_record(rows[1:],[]),
           "joint_mt":"Find the ledger's sender, not the shopkeeper.", "joint_input_tokens":20}
        for r in rows[1:]: r["translation_unit_candidate"]=deepcopy(c)
    rows=primary_rows({"utterances":rows})
    def propose(t,p):
        uid=t["utterance_id"]
        reason=("[source-opportunity:roles] Determine the interrogation target."
                if uid==rows[1]["id"] else "[source-opportunity:none] Clear source.")
        value=next(r["machine_translated_text"] for r in rows if r["id"]==uid)
        return {"corrected_text":value,"reason":reason}
    # Model fixture forces its own reason before **propose, so actual prefix
    # traverses the real native parser and retained request.
    model=Model(propose)
    cp=tmp_path/"ordinary.json"
    out,report=review_translated_utterances(rows,source_language="zh",config=configuration("A"),
        text_client=model,checkpoint_path=cp,resume=False,nominate_source_opportunity=nominate)
    assert report["status"]=="completed",report["errors"]
    return rows,out,json.loads(cp.read_text()),cp

def test_explicit_nomination_parser():
    assert a.opportunity("[source-opportunity:roles] Actual reason")=="roles"
    for reason in ("source-opportunity:roles","[source-opportunity:bogus] Text",
                   "[source-opportunity:roles]", "[source-opportunity:none] No need",
                   "Text [source-opportunity:roles] mention", None):
        assert a.opportunity(reason) is None

def test_canonical_nomination_scope_and_mask(tmp_path):
    rows,out,cp,path=ordinary(tmp_path,connected=True)
    nominated=a.nominations(out,{r["id"] for r in out})
    assert len(nominated)==1 and nominated[0]["ids"]==[rows[1]["id"],rows[2]["id"]]
    assert a.nominations(out,{r["id"] for r in out},enabled=False)==[]
    with pytest.raises(ValueError):a.nominations(out,{rows[1]["id"]})
    m,s,ref=a.proposal_request(out,nominated[0],cp)
    p=json.loads(m[-1]["content"])
    assert [r["utterance_id"] for r in p["target_utterances"]]==nominated[0]["ids"]
    assert p["recording_context"]["dialogue"][1][-1] is None
    assert p["recording_context"]["dialogue"][2][-1] is None
    assert p["recording_context"]["dialogue"][0][-1]==rows[0]["machine_translated_text"]
    assert a.NOMINATION_GUIDANCE not in m[0]["content"]
    assert s["properties"]["reviews"]["minItems"]==2
    assert "source_interpretation_advisory" not in p
    assert all(r["source_text"]==n["source_text"] for r,n in zip(rows,out))

def test_incumbent_is_not_relabelled_mt(tmp_path):
    _,out,cp,_=ordinary(tmp_path)
    # Simulate a different actual guarded selection, retaining separate MT.
    out[1]["translated_text"]="Find out who supplied the ledger."
    n,=a.nominations(out,{r["id"] for r in out})
    candidate={n["ids"][0]:"Find out who handed him the account book."}
    m,aliases,schema=a.incumbent_comparison(out,n,candidate,"zh")
    p=json.loads(m[-1]["content"])
    row=p["ordered_passage"][0]["constituents"][0]
    assert row["incumbent_translation"]==out[1]["translated_text"]
    assert row["incumbent_translation"]!=out[1]["machine_translated_text"]
    assert "machine_translation" not in row
    assert p["recording_context"]["dialogue"][1][-1]==out[1]["machine_translated_text"]
    assert "original for incumbent_translation" in m[0]["content"]
    assert a.guard_candidate([out[1]],n["ids"],{n["ids"][0]:out[1]["machine_translated_text"]})=="ordinary_rejected_allocation"
    altered=deepcopy(out);altered[1]["source_text"]+="x"
    with pytest.raises(ValueError):a.proposal_request(altered,n,cp)

def test_optional_invalid_advisory_contained(tmp_path):
    _,out,cp,_=ordinary(tmp_path)
    n,=a.nominations(out,{r["id"] for r in out})
    class Bad:
        calls=0
        def complete(self,**kw):
            self.calls+=1
            return reply({"interpretation":{}})
    client=Bad()
    result=a.attempt(out,n,cp,"zh","C",client)
    assert client.calls==1
    assert result["status"]=="preserved_incumbent"
    assert result["reason"]=="invalid_optional_advisory_withheld"
    assert result["selected"]==result["incumbent"]
    assert not result["source_truth_accepted"]

def test_optional_valid_advisory_and_comparison(tmp_path):
    _,out,cp,_=ordinary(tmp_path,connected=True)
    n,=a.nominations(out,{r["id"] for r in out})
    snapshot=deepcopy(out)
    class Client:
        calls=[]
        def complete(self,*,messages,**kw):
            p=json.loads(messages[-1]["content"]);self.calls.append(p)
            if "owned_keys" in p:
                by_id={r["id"]:r["source_text"] for r in p["source_rows"]}
                return reply({"interpretation":{k:{"core":"Supported core","h1":"Reading",
                    "h2":"","material_uncertainty":"","incidental_uncertainty":"",
                    "support":[{"source_id":uid,"quote":by_id[uid]}]} for k,uid in p["owned_keys"].items()}})
            if "target_utterances" in p:
                assert set(p["source_interpretation_advisory"])==set(n["ids"])
                assert all("support" not in x for x in p["source_interpretation_advisory"].values())
                return reply({"reviews":[{"utterance_id":t["utterance_id"],
                    "corrected_text":"A new complete cue "+str(i),"reason":"Source",
                    "discourse_terms":[],"evidence_request":{"kind":"none","reference_id":"",
                        "question":"","reason":"No acquisition","focus":"none"}}
                    for i,t in enumerate(p["target_utterances"])]})
            alias=p["ordered_passage"][0]["key"]
            return reply({"decisions":{alias:{"findings":[{"dimension":"meaning",
                 "criterion":"Actual supported meaning","source_basis":"Source",
                 "original":"deficient","proposal":"supported"}],"reason":"Improvement"}}})
    client=Client();result=a.attempt(out,n,cp,"zh","C",client)
    assert len(client.calls)==3 and result["status"]=="selected_candidate"
    assert list(result["selected"])==n["ids"]
    assert out==snapshot
    assert result["source_truth_accepted"] is False

def test_invalid_optional_native_transport_not_swallowed(tmp_path):
    _,out,cp,_=ordinary(tmp_path)
    n,=a.nominations(out,{r["id"] for r in out})
    class Transport:
        def complete(self,**kw):raise RuntimeError("unknown")
    with pytest.raises(RuntimeError,match="unknown"):a.attempt(out,n,cp,"zh","B",Transport())

def test_unrequested_nomination_not_a_qualified_input(tmp_path):
    _,out,cp,_=ordinary(tmp_path,nominate=False)
    n,=a.nominations(out,{r["id"] for r in out})
    with pytest.raises(ValueError,match="guidance"):a.proposal_request(out,n,cp)

def test_existing_evidence_is_not_discarded(tmp_path):
    _,out,cp,_=ordinary(tmp_path)
    out[1]["translation_review_evidence"]={"status":"observed"}
    assert a.nominations(out,{r["id"] for r in out})==[]


def test_optional_reconstruction_exact_request_and_terminal(tmp_path):
    _,out,cp,_=ordinary(tmp_path)
    n,=a.nominations(out,{r["id"] for r in out})
    records=[]
    class Capture:
        def complete(self,**kw):
            response=reply({"interpretation":{}})
            projection=a.semantic_response(response)
            records.append({"request_sha256":a.digest(kw),"response":projection,
                            "response_sha256":a.digest(projection)})
            return response
    result=a.attempt(out,n,cp,"zh","C",Capture())
    assert a.replay_attempt(out,n,cp,"zh","C",records,result)==result
    broken=deepcopy(records);broken[0]["request_sha256"]="x"*64
    with pytest.raises(ValueError,match="request identity"):a.replay_attempt(out,n,cp,"zh","C",broken,result)
    broken=deepcopy(records);broken[0]["response"]["choices"][0]["message"]["content"]="{}"
    with pytest.raises(ValueError,match="response identity"):a.replay_attempt(out,n,cp,"zh","C",broken,result)

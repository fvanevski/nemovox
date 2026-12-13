import json
from types import SimpleNamespace

import pytest

from nvidia_transcribe import selection_contrast as contrast
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_execution import FINDINGS_BINDING, keyed_schema
from scripts import qualify_symmetric_selection as r
from scripts import qualify_uncertainty_selection as q


def test_symmetry_controls_are_novel_and_no_keys_enter_model():
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    groups=q.authored_groups(root,"Core RESPONSE CONTRACT: "+FINDINGS_BINDING,
                              fixture_path=root/".handoff/issue-91/a2r-fixtures.json")
    g,=groups
    assert len(g["owners"])==6
    expected=[v["expected"] for v in g["gold"].values()]
    assert expected==[["original"],["proposal"],["original"],["original"],["proposal"],["original"]]
    b,_,bs=contrast.wire(g["messages"],g["schema"],"contrast")
    c,_,cs=contrast.wire(g["messages"],g["schema"],"practical",g["projection"])
    d,_,ds=contrast.wire(g["messages"],g["schema"],"contrast_practical",g["projection"])
    assert b[-1]==g["messages"][-1] and c[-1]==d[-1] and bs==cs==ds
    assert "neither is materially better" in b[0]["content"]
    assert contrast.GUIDANCE not in c[0]["content"]
    assert contrast.POLICY.endswith("/v2")
    assert not {"gold","grades","expected","protected"} & set(json.loads(d[-1]["content"]))


def test_new_parent_selection_excludes_exposed_family_and_duplicate(monkeypatch):
    old={"exposed":[{"parent_media_sha256":"a"*64,"family_sha256":"b"*64,
                     "evidence_sha256":"c"*64}]}
    monkeypatch.setattr(r,"PRIOR_EXPOSURE",digest(old["exposed"]))
    def item(lang,parent,family):
        return {"language":lang,"parent_media_sha256":parent*64,"family_sha256":family*64,
                "lineage_evidence_sha256":"f"*64,"lineage":"original_recording",
                "reference_exposed":False,"candidate_exposed":False,"reference_conditioned":False,
                "audio_stream":0}
    inv={"schema":r.SCHEMA,"scope":"fixture","exposure_inventory_complete":True,"exposed":old["exposed"],
         "inputs":[item("zh","1","b"),item("zh","2","d"),item("zh","3","d"),
                   item("zh","4","e"),item("ja","5","d"),item("ja","6","0")]}
    selected,rejected=r.choose_parents(inv,old)
    assert [x["parent_media_sha256"][0] for x in selected]==["2","4","6"]
    assert len(rejected)==1
    with pytest.raises(ValueError):
        r.choose_parents({**inv,"exposed":[]},old)


def test_proposal_boundary_never_dispatches_comparison(tmp_path):
    uid="u"
    _,schema=keyed_schema([uid])
    payload={"ordered_passage":[{"key":"d01","atomic":False,"constituents":[
             {"utterance_id":uid,"source_text":"原文","machine_translation":"Old","proposed_translation":"New"}]}]}
    class Never:
        def complete(self,**kw):
            raise AssertionError("Comparison dispatched")
    capture=r.ProposalOnlyClient(Never(),tmp_path,{})
    capture.proposals=1; capture.receipt={"verified":True}
    with pytest.raises(r.PoolBoundary):
        capture.complete(messages=[{"role":"system","content":"Core"},
                         {"role":"user","content":json.dumps(payload)}],
                         response_format={"schema":schema},max_tokens=8192,
                         reasoning_effort="xhigh",thinking_budget=1024)
    assert capture.wire["schema"]==schema
    assert (tmp_path/"comparison-wire.json").is_file()
    with pytest.raises(ValueError):
        capture.complete(messages=[{"role":"system","content":"Core"},
                         {"role":"user","content":json.dumps(payload)}],
                         response_format={"schema":schema},max_tokens=8192,
                         reasoning_effort="xhigh",thinking_budget=1024)


def test_proposal_only_refuses_second_or_retry(tmp_path):
    capture=r.ProposalOnlyClient(object(),tmp_path,{})
    kwargs={"messages":[{"role":"user","content":"{}"}],"response_format":{"schema":{"properties":{"reviews":{}}}},
            "retry_max_tokens":16384,"max_tokens":8192,"thinking_budget":2048,"reasoning_effort":"xhigh"}
    with pytest.raises(ValueError):
        capture.complete(**kwargs)
    assert capture.proposals==0
    capture.proposals=1
    kwargs.pop("retry_max_tokens")
    with pytest.raises(ValueError):
        capture.complete(**kwargs)


def test_budget_and_cells_do_not_schedule_old_diagnostics():
    groups=[{"id":"protected","cohort":"authored","arm_order":list(contrast.ARMS)}]
    cells=r.dispatch_cells({"groups":groups})
    assert len(cells)==4 and len({(g["id"],a) for g,a in cells})==4
    with pytest.raises(ValueError):
        r.dispatch_cells({"groups":[{**groups[0],"cohort":"exposed"}]})
    with pytest.raises(ValueError):
        r.dispatch_cells({"groups":groups+groups})
    c=SimpleNamespace(calls=48,cost={"ordinary":{"initial":0,"expansion":0}})
    with pytest.raises(ValueError):
        r.assert_budget(c,"ordinary",False)
    c.calls=0; c.cost["ordinary"]["initial"]=8
    with pytest.raises(ValueError):
        r.assert_budget(c,"ordinary",False)


def test_real_canonical_proposal_capture_and_immutable_binding(tmp_path,monkeypatch):
    """Exercise the actual review producer with a CPU fake, not a model call."""
    from test_recording_review import row, Model
    from nvidia_transcribe.semantic_processing import SemanticProcessingConfig
    from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances
    tmp_path.chmod(0o700)
    rows=[row(i,"门外有人。","A man is outside.") for i in range(6)]
    class Client(Model):
        def check_execution_identity(self):
            return None
        def complete(self,*,messages,**kwargs):
            assert "target_utterances" in json.loads(messages[-1]["content"])
            response=super().complete(messages=messages,**kwargs)
            response["_client_request_diagnostics"]={"completion_attempts":[
                {"wall_s":1.0,"uncached_prompt_tokens":100,"output_tokens":40}]}
            return response
    monkeypatch.setattr(r,"require_campaign_runtime",lambda client,runtime:None)
    monkeypatch.setattr(r,"cost_receipt",lambda x:x)
    client=Client(lambda t,p:{"corrected_text":"Someone is outside."})
    capture=r.ProposalOnlyClient(client,tmp_path,{})
    checkpoint=tmp_path/"proposal.checkpoint.json"
    cfg=TranslationReviewConfig(profile="balanced",max_tokens=8192,max_evidence_requests_per_batch=0,
         semantic_processing=SemanticProcessingConfig(proposal=r.PROPOSAL,comparison=q.CONTROLS))
    with pytest.raises(r.PoolBoundary):
        review_translated_utterances(rows,source_language="zh",config=cfg,text_client=capture,
             checkpoint_path=checkpoint,resume=False,target_utterance_ids={x["id"] for x in rows})
    assert len(client.calls)==1 and capture.proposals==1
    document=r.read(checkpoint)
    group=r.bind_capture(capture.wire,document,rows,list(range(6)),
                          intent=r.read(tmp_path/"proposal-intent.json"),
                          terminal=r.read(tmp_path/"proposal-terminal.json"))
    assert len(group["owners"])==6
    assert group["start"]==0 and group["end"]==6
    from copy import deepcopy
    changed=deepcopy(capture.wire)
    payload=json.loads(changed["messages"][-1]["content"])
    payload["ordered_passage"][0]["constituents"][0]["proposed_translation"]="Not the actual proposal."
    changed["messages"][-1]["content"]=json.dumps(payload)
    with pytest.raises(ValueError):
        r.bind_capture(changed,document,rows,list(range(6)),
                       intent=r.read(tmp_path/"proposal-intent.json"),
                       terminal=r.read(tmp_path/"proposal-terminal.json"))

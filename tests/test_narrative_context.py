"""Deterministic operational #73 tests, including actual canonical integration."""
from copy import deepcopy
from dataclasses import replace
import json

import pytest

from nvidia_transcribe import narrative_context as nc, preferred_selection as ps, continuity_smoothing as sm
from nvidia_transcribe.reasoning_uses import BUILT_IN
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_execution import ReviewProgress, evaluate_findings
from nvidia_transcribe.review_projection import replay_comparisons
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig
from test_recording_review import Model, config, row, reply, owned_blocks, run

MEDIA="a"*64
def rows():
    return [row(0,"钥匙在垫子下面。","The key is on the mat."),
            row(1,"她找到了钥匙。","She found the key."),
            row(2,"别打开门。","Don't open the door.")]

def unit(a,b,text="A coherent situation.",refs=None):
    return {"first_owner":f"o{a}","last_owner":f"o{b}","narrative":text,
            "supporting_occurrences":["r1"] if refs is None else refs}

class CatalogClient:
    def __init__(self,revise=False):
        self.calls=[];self.revise=revise
    def complete(self,**kw):
        p=json.loads(kw["messages"][-1]["content"])
        self.calls.append(p)
        if "required_start" in p:
            u={"first_owner":p["required_start"],"last_owner":p["allowed_group_end"][1],
               "narrative":"A situation in sequence.","supporting_occurrences":["r1"]}
            return reply({"units":[u]})
        if "units" in p:
            return reply({"units":[unit(1,1,"A revised situation.")] if self.revise else []})
        return reply({"units":[unit(1,len(p["owners"]))]})

def test_source_only_and_partial_boundaries():
    data=rows();data[0]["reference"]="PRIVATE_REFERENCE"
    data[0]["machine_translated_text"]="PRIVATE_MT"
    view=nc.source_input(data,"zh",MEDIA)
    assert "PRIVATE" not in json.dumps(view)
    units,rejected=nc._parse(view,reply({"units":[unit(1,1,refs=["r1","r99"]),
        unit(2,2),unit(2,3)]}))
    assert len(units)==1 and len(rejected)==2
    assert units[0]["members"]==[data[0]["id"]]
    assert units[0]["supporting_occurrences"]==["r1"]
    assert units[0]["support_status"]=="partial"
    units,rejected=nc._parse(view,reply({"units":[unit(1,3,refs=[])]}))
    assert len(units)==1 and not rejected and units[0]["support_status"]=="unattributed"

@pytest.mark.parametrize("mode,reconcile,calls",[("global",False,1),("progressive",False,3),("progressive",True,4)])
def test_catalog_progress_replay_and_identity(tmp_path,mode,reconcile,calls):
    path=tmp_path/"review.json";view=nc.source_input(rows(),"zh",MEDIA)
    client=CatalogClient(revise=True)
    cat,sha,_,n=nc.acquire(client,ReviewProgress(path,False),view,{"runtime":"test"},mode,reconcile)
    assert cat["complete"] and n==calls==len(client.calls)
    if reconcile:
        assert cat["reconciliation_status"]=="reconciled" and len(cat["revisions"])==1
        assert cat["units"][1:]==cat["initial_progressive"][1:]
    before=path.read_bytes()
    result=nc.acquire(client,ReviewProgress(path,True),view,{"runtime":"test"},mode,reconcile)
    assert result==(cat,sha,[],0) and len(client.calls)==calls and path.read_bytes()==before
    assert nc.validate_retained(json.loads(before),rows(),"zh",MEDIA,mode=mode,reconcile=reconcile)==(cat,sha)
    changed=nc.source_input(rows(),"zh","b"*64)
    with pytest.raises(ValueError,match="Stale"):
        nc.acquire(client,ReviewProgress(path,True),changed,{"runtime":"test"},mode,reconcile)

def test_pending_never_replayed(tmp_path):
    class Broken:
        def complete(self,**kw):
            raise RuntimeError("unknown attempt")
    path=tmp_path/"review.json";view=nc.source_input(rows(),"zh",MEDIA)
    with pytest.raises(RuntimeError):
        nc.acquire(Broken(),ReviewProgress(path,False),view,{},"global")
    client=CatalogClient()
    with pytest.raises(ValueError,match="unresolved"):
        nc.acquire(client,ReviewProgress(path,True),view,{},"global")
    assert not client.calls

def test_never_sent_is_asked_after_the_fix(tmp_path,monkeypatch):
    from nvidia_transcribe.ninfer_messages_client import RequestNotSent
    class Refused:
        def complete(self,**kw):
            raise RequestNotSent("refused")
    path=tmp_path/"review.json";view=nc.source_input(rows(),"zh",MEDIA)
    with pytest.raises(RequestNotSent):
        nc.acquire(Refused(),ReviewProgress(path,False),view,{},"global")
    client=CatalogClient()
    nc.acquire(client,ReviewProgress(path,True),view,{"runtime":"corrected"},"global")
    assert len(client.calls)==1
    monkeypatch.setattr(sm,"plan",lambda *a:{"batches":[{}]})
    monkeypatch.setattr(sm,"request",lambda payload,controls:{})
    with pytest.raises(RequestNotSent):
        sm.acquire(Refused(),ReviewProgress(path,True),[],set(),1,0,0,{})
    assert ReviewProgress(path,True).continuity_smoothing is None

def test_config_admission_and_default_off():
    default=SemanticProcessingConfig()
    off=SemanticProcessingConfig.from_mapping({"narrative_context":"off","staged_selection":False,
            "continuity_smoothing":False,"narrative_reconcile":False,"comparison_context":"recording"})
    assert off.as_dict()==default.as_dict() and not off.active
    for bad in ({"narrative_context":"source"},{"narrative_reconcile":True},
                {"continuity_smoothing":True},{"narrative_context":"global","comparison_context":"local"},
                {"context_mode":"english","comparison_context":"source"}):
        with pytest.raises(ValueError):
            SemanticProcessingConfig.from_mapping(bad)
    active=SemanticProcessingConfig.from_mapping({"narrative_context":"progressive","narrative_reconcile":True,
                 "staged_selection":True,"continuity_smoothing":True,"comparison_context":"source"})
    assert active.active
    with pytest.raises(ValueError):
        active.validate_route(translator="specialist",review_profile="balanced",native=False)

def test_preference_admission():
    assert ps.admit({"preferred":"proposal","fallbacks":[],"vetoes":[]},[])["eligible_fallbacks"]==[]
    assert ps.admit({"preferred":"none"},[])["selection_status"]=="unresolved_preserved_primary"
    receipt=ps.admit({"preferred":"proposal","fallbacks":["original"],"vetoes":[
        {"candidate":"original","kind":"material_source_contradiction","basis":"contradiction","source_ids":["foreign"]}]},[])
    assert receipt["choice"]=="proposal" and receipt["eligible_fallbacks"]==[]
    assert receipt["vetoes"][0]["binding"]=="unqualified_quarantine"
    assert ps.validate_receipt(receipt)==receipt
    conflicted=ps.admit({"preferred":"proposal","vetoes":[{"candidate":"proposal"}]},[])
    assert conflicted["selection_status"]=="unresolved_preserved_primary"
    payload={"ordered_passage":[{"key":"d1","constituents":[{"utterance_id":"u","source_text":"x"}]}]}
    admitted=ps.decode(reply({"decisions":{"d1":{"preferred":"proposal"}}}),{"d1":"u","d2":"v"},payload)
    assert set(admitted)=={"u"}

def test_default_disabled_parity(tmp_path):
    def propose(t,p):
        return {"corrected_text":"The key is under the mat." if t["utterance_id"]==rows()[0]["id"] else
                next(r["machine_translated_text"] for r in rows() if r["id"]==t["utterance_id"])}
    results=[]
    for name,controls in (("default",SemanticProcessingConfig()),("off",SemanticProcessingConfig.from_mapping({
        "narrative_context":"off","narrative_reconcile":False,"staged_selection":False,
        "continuity_smoothing":False,"comparison_context":"recording"}))):
        client=Model(propose);path=tmp_path/(name+".json")
        out,report=run(rows(),client,cfg=config(semantic_processing=controls),checkpoint_path=path)
        assert report["status"]=="completed",report["errors"]
        results.append((out,client.calls,path.read_bytes()))
    assert results[0]==results[1]

@pytest.mark.parametrize("mode,reconcile,smooth",[("off",False,True),("global",False,False),("progressive",True,True)])
def test_canonical_optional_paths_and_replay(tmp_path,mode,reconcile,smooth):
    data=rows();catalog=CatalogClient(revise=True)
    class Combined(Model):
        def complete(self,*,messages,**kw):
            p=json.loads(messages[-1]["content"])
            if p.get("schema")==nc.SCHEMA or "required_start" in p or "units" in p:
                return catalog.complete(messages=messages,**kw)
            if p.get("schema")==sm.SCHEMA:
                self.calls.append(p)
                return reply({"decisions":{k:{"choice":"original","mismatch":"continuity",
                    "neighbor_id":data[1]["id"],"basis":"Synthetic admitted rollback control."} for k in p["owned"]}})
            return super().complete(messages=messages,**kw)
    def propose(t,p):
        assert "narrative_context" not in p
        return {"corrected_text":"The key is under the mat." if t["utterance_id"]==data[0]["id"] else
                next(r["machine_translated_text"] for r in data if r["id"]==t["utterance_id"])}
    def compare(p,kw):
        assert p["recording_context"]["representation"]=="source"
        assert ("narrative_context" in p)==(mode!="off")
        return reply({"decisions":{b["key"]:{"preferred":"proposal","fallbacks":["original"],"vetoes":[]}
                                  for b in owned_blocks(p)}})
    controls=SemanticProcessingConfig(narrative_context=mode,narrative_reconcile=reconcile,
        staged_selection=True,comparison_context="source",continuity_smoothing=smooth)
    cfg=config(semantic_processing=controls);client=Combined(propose,compare)
    path=tmp_path/"review.json"
    out,report=run(data,client,cfg=cfg,checkpoint_path=path,recording_media_sha256=MEDIA)
    assert report["status"]=="completed",report["errors"]
    assert out[0]["translated_text"]==("The key is on the mat." if smooth else "The key is under the mat.")
    if smooth:
        assert report["continuity_smoothing"]["rollback"]==1
    assert all(r["source_text"]==s["source_text"] and r["machine_translated_text"]==s["machine_translated_text"]
               for r,s in zip(out,data,strict=True))
    contract={"utterances":out,"source_language":"zh","source":{"content_sha256":MEDIA},"translation_review":report}
    before=path.read_bytes()
    assert replay_comparisons(contract,json.loads(before))["decision_count"]==1
    calls=len(client.calls)+len(catalog.calls)
    replay,rep=run(data,client,cfg=cfg,checkpoint_path=path,recording_media_sha256=MEDIA)
    assert replay==out and rep["api_calls"]==0 and len(client.calls)+len(catalog.calls)==calls
    assert path.read_bytes()==before

@pytest.mark.parametrize("practical", [False, True])
def test_optional_catalog_through_canonical_pipeline_and_studio_replay(tmp_path, monkeypatch, practical):
    from nvidia_transcribe.moss_recording import build_native_recording
    from nvidia_transcribe.subtitle_pipeline import SubtitlePipelineConfig, generate_subtitles
    from nvidia_transcribe.translation import TranslationConfig
    from nvidia_transcribe.studio_review import review_page
    from specialist_fakes import install_mt, pipeline_bindings

    recording = build_native_recording({"path": "clip.wav", "content_sha256": MEDIA},
        "zh", {"model": "local"},
        {"text": "[1][S01]他说[2][2.1][S01]向西走[3]",
         "generated_tokens": 120, "max_new_tokens": 4096, "prompt_len": 200,
         "max_input_tokens": 131072}, 30.0, "audio")
    raw = tmp_path / "recording.contract.json"
    raw.write_text(json.dumps(recording), encoding="utf-8")
    a, b = [r["id"] for r in recording["utterances"]]
    mt_calls = install_mt(monkeypatch, {a: "He said.", b: "Go west."})
    catalog = CatalogClient(revise=True)

    class Combined(Model):
        def complete(self, *, messages, **kwargs):
            payload = json.loads(messages[-1]["content"])
            if payload.get("schema") == nc.SCHEMA or "required_start" in payload or "units" in payload:
                assert payload.get("source", payload)["media_sha256"] == MEDIA
                return catalog.complete(messages=messages, **kwargs)
            return super().complete(messages=messages, **kwargs)

    def propose(target, payload):
        assert "narrative_context" not in payload
        return {"corrected_text": {a: "He said to", b: "go west."}[target["utterance_id"]]}

    def compare(payload, kwargs):
        if practical:
            assert "narrative_context" not in payload and "recording_context" not in payload
            assert payload["practical_context"]["route"] == "local_complete"
        else:
            assert payload["narrative_context"]["coverage"] == "complete"
            assert payload["recording_context"]["representation"] == "source"
        return reply({"decisions": {block["key"]: {"preferred": "proposal",
            "fallbacks": [], "vetoes": []} for block in owned_blocks(payload)}})

    controls = (SemanticProcessingConfig(staged_selection=True, comparison_context="practical")
        if practical else SemanticProcessingConfig(narrative_context="progressive", narrative_reconcile=True,
            staged_selection=True, comparison_context="source", continuity_smoothing=True))
    cfg = SubtitlePipelineConfig(translation=TranslationConfig(backend="specialist"),
        translation_review=config(semantic_processing=controls), source_quality="off",
        review_evidence="off")
    client = Combined(propose, compare)
    outdir = tmp_path / "job"
    metadata = generate_subtitles(recording_contract_path=raw, output_dir=outdir,
                                  **pipeline_bindings(monkeypatch, client, cfg))
    assert len(mt_calls) == 1 and len(catalog.calls) == (0 if practical else 2) and len(client.calls) == 2
    report = metadata["translation_review"]
    assert report["status"] == "completed" and report["changed"] == 2
    assert report["semantic_processing"] == controls.as_dict()
    if practical:
        assert "narrative_catalog" not in report and "continuity_smoothing" not in report
    else:
        assert report["narrative_catalog"]["reconciliation_status"] == "reconciled"
        assert report["continuity_smoothing"]["status"] == "no_eligible_fallback"
    contract_path = outdir / "translated.contract.json"
    checkpoint_path = outdir / "translation-review.checkpoint.json"
    retained = contract_path.read_bytes()
    checkpoint = checkpoint_path.read_bytes()
    page = review_page(json.loads(retained), json.loads(checkpoint), offset=0, limit=10)
    assert page["state"] == "validated" and page["decision_count"] == 1
    item, = page["items"]
    assert item["atomic"] and item["replayed_choice"] == "proposal"
    if practical:
        assert item["context_exposure"]["route"] == "local_complete"
        assert item["initial_comparison_request_sha256"] is None
    else:
        assert "context_exposure" not in item
    assert [r["selected"] for r in item["allocation"]] == ["He said to", "go west."]
    outputs = {fmt: (outdir / f"clip.en.{fmt}").read_bytes() for fmt in ("srt", "ass")}
    again = generate_subtitles(output_dir=outdir, config=replace(cfg, re_render_only=True,
        translation_review=config()))
    assert again["cue_lineage"] == metadata["cue_lineage"]
    assert contract_path.read_bytes() == retained and checkpoint_path.read_bytes() == checkpoint
    assert all((outdir / f"clip.en.{fmt}").read_bytes() == raw for fmt, raw in outputs.items())
    assert len(mt_calls) == 1 and len(catalog.calls) == (0 if practical else 2) and len(client.calls) == 2


def test_smoothing_without_checkpoint_rejects_before_any_model_call():
    client = Model(lambda *_: pytest.fail("checkpoint admission must precede inference"))
    controls = SemanticProcessingConfig(staged_selection=True, continuity_smoothing=True)
    with pytest.raises(ValueError, match="Continuity smoothing requires a durable review checkpoint"):
        run(rows(), client, cfg=config(semantic_processing=controls))
    assert not client.calls


def test_smoothing_invalid_and_neighbor_dependency():
    payload={"owned":{"s01":{"members":["a"]},"s02":{"members":["b"]}},
             "context":[{"id":"a"},{"id":"b"}]}
    assert sm.decode(reply({"decisions":{"s01":{"choice":"original","mismatch":"continuity",
             "neighbor_id":"foreign","basis":"test"}}}),payload)=={"s01":None,"s02":None}
    r=reply({"decisions":{"s01":{"choice":"original","mismatch":"continuity","neighbor_id":"b","basis":"test"},
                          "s02":{"choice":"original","mismatch":"continuity","neighbor_id":"a","basis":"test"}}})
    stage={"request":sm.request(payload,BUILT_IN.controls(sm.USE)),"status":"received","response":r,"response_sha256":digest(r)}
    assert all(x["status"]=="unresolved_dependency" for x in
               sm._result({"plan":{"batches":[payload]},"stages":[stage]}))

"""CPU-only control, admission, owner/authority and budget tests for E."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

HERE=Path(__file__).resolve().parents[1]/".handoff/issue-113"
sys.path.insert(0,str(HERE))
try:
    import candidate_admission as e
finally:
    sys.path.pop(0)


def reply(value):
    return {"choices":[{"finish_reason":"stop","message":{"content":json.dumps(value,ensure_ascii=False)}}]}


def verdict(r,swap=False):
    adequate={e.ROLES[1-i if swap else i] for i in r["adequate"]}
    preferred=next((role for role in e.ROLES if role in adequate),"none")
    return {"preferred":preferred,"fallbacks":[],
            "vetoes":[{"candidate":role,"kind":"material_source_contradiction",
                       "basis":"Concrete fixture contradiction","source_ids":[r["id"]]}
                      for role in e.ROLES if role not in adequate],"reason":"fixture verdict"}


def evaluate(r,swap=False):
    rows,i,p=e.scenario(r,swap)
    payload,aliases,schema=e.explicit_payload(e.comparison_payload(rows,i,p))
    d=e.preference(reply({"decisions":{"d01":verdict(r,swap)}}),payload,aliases,schema)
    return d,e.admission(d,rows[i]["english"],p)


def test_frozen_controls_and_role_swap():
    rows=e.controls()
    assert len(rows)==24 and len(e.variants(rows))==32
    assert len({r["pair"] for r in rows})==12
    for r in rows[:8]:
        a,i,p=e.scenario(r)
        b,j,q=e.scenario(r,True)
        assert i==j and a[i]["english"]==q and b[j]["english"]==p
        assert a[:i]==b[:i] and a[i+1:]==b[j+1:]
        assert a[i]["source"]==b[j]["source"]
    assert rows[0]["source"]==rows[1]["source"]
    assert rows[0]["before"]!=rows[1]["before"]
    assert rows[0]["adequate"]!=rows[1]["adequate"]


def test_same_candidate_pool_binary_and_explicit():
    r=e.controls()[0]
    rows,i,p=e.scenario(r)
    base=e.comparison_payload(rows,i,p)
    explicit,aliases,schema=e.explicit_payload(base)
    assert aliases=={"d01":r["id"]}
    assert explicit["ordered_passage"][0]["constituents"]==base["complete_target_passage"]
    assert explicit["context_before"]==base["context_before"]
    assert explicit["context_after"]==base["context_after"]
    assert explicit["joined_primary_passage"]==base["joined_primary_passage"]
    assert explicit["joined_candidate_passage"]==base["joined_candidate_passage"]
    assert "comparisons" not in explicit
    assert all(k not in json.dumps(explicit) for k in ('"key"'+": "+json.dumps(r["key"]),'"adequate"','"repair_answers"'))
    bad=deepcopy(base)
    bad["comparisons"][0]["proposed_translation"]="not the actual candidate"
    with pytest.raises(RuntimeError):
        e.explicit_payload(bad)


def test_none_is_unresolved_not_semantic_admission():
    r=e.controls()[8]
    decision,out=evaluate(r)
    assert decision["preferred"]=="none"
    assert out=={"status":"unresolved","selected":r["candidates"][0],
                 "selected_role":None,"repair_eligible":True}
    # Identical allocations cannot evade a veto by using another role.
    d=deepcopy(decision)
    d["preferred"]="proposal"
    d["vetoes"]=d["vetoes"][:1]
    d["selection_status"]="admitted"
    assert e.admission(d,"identical","identical")["status"]=="unresolved"


def test_invalid_veto_reference_and_vetoed_fallback_fail_closed():
    r=e.controls()[0]
    rows,i,p=e.scenario(r)
    payload,aliases,schema=e.explicit_payload(e.comparison_payload(rows,i,p))
    v=verdict(r)
    v["vetoes"][0]["source_ids"]=["unobserved"]
    with pytest.raises(RuntimeError):
        e.preference(reply({"decisions":{"d01":v}}),payload,aliases,schema)
    v=verdict(r)
    v["fallbacks"]=["proposal"]
    with pytest.raises(RuntimeError):
        e.preference(reply({"decisions":{"d01":v}}),payload,aliases,schema)


def test_synthetic_gate_requires_both_defect_recognition_and_role_invariance():
    controls=e.controls()
    records=[]
    for r,swap in e.variants(controls):
        decision,out=evaluate(r,swap)
        records.append({"id":r["id"],"swap":swap,"decision":decision,"outcome":out})
    assert e.synthetic_decision_gate(controls,records)["pass"]
    bad=deepcopy(records)
    bad[1]["outcome"]["selected_role"]="original"
    assert not e.synthetic_decision_gate(controls,bad)["pass"]
    bad=deepcopy(records)
    bad[0]["decision"]["eligible_fallbacks"]=["proposal"]
    assert e.synthetic_decision_gate(controls,bad)["false_admissions"]==1


def test_repair_gate_is_positive_sufficient_not_exact_string_semantic_failure():
    items=e.controls()
    neither=[r for r in items if r["kind"]=="neither"]
    records=[{"id":r["id"],"result":{"outcome":{"status":"admitted","selected_role":"repair",
                "selected":r["repair_answers"][0]}}} for r in neither]
    assert e.repair_gate(items,records)["automatic_continuation"]
    records[-1]["result"]["outcome"]={"status":"unresolved","selected":neither[-1]["candidates"][0],
                                    "selected_role":None}
    assert e.repair_gate(items,records)["automatic_continuation"]
    records[-1]["result"]["outcome"]={"status":"admitted","selected_role":"repair",
                                    "selected":"A new ungraded paraphrase."}
    result=e.repair_gate(items,records)
    assert result["positively_verified"]==7
    assert result["central_assessment_required"] and not result["automatic_continuation"]
    assert e.norm("Don't go.")!=e.norm("Do go.")


def test_source_only_context_and_exact_citations():
    from nvidia_transcribe import source_interpretation as si
    r=e.controls()[0]
    rows,i,_=e.scenario(r)
    view=e.source_view(rows,i,full=True)
    masked=e.source_view(rows,i,full=False)
    assert len(view["source_rows"])==2 and len(masked["source_rows"])==1
    assert masked["source_rows"][0]==view["source_rows"][1]
    assert "machine_translation" not in json.dumps(view)
    assert r["candidates"][0] not in json.dumps(view)
    payload={"interpretation":{"i01":{"core":"Named person has arrived","h1":"Named person",
             "h2":"","material_uncertainty":"","incidental_uncertainty":"",
             "support":[{"source_id":r["id"],"quote":r["source"]}]}}}
    assert si._parse(reply(payload),view,"interpretation")["i01"]["core"]
    with pytest.raises(RuntimeError):
        e.validate_support([{"source_id":rows[0]["id"],"quote":rows[0]["source"]}],view)
    with pytest.raises(RuntimeError):
        e.validate_support([{"source_id":r["id"],"quote":"invented text"}],view)


def test_repair_cannot_replay_or_accept_foreign_owner():
    r=e.controls()[8]
    rows,i,p=e.scenario(r)
    decision,out=evaluate(r)
    class Fake:
        def __init__(self,text):
            self.calls=[]
            self.text=text
        def call(self,uid,stage,messages,schema):
            self.calls.append(stage)
            payload=json.loads(messages[-1]["content"])
            assert "repair_answers" not in payload and "key" not in payload
            if stage=="repair":
                return reply({"owner":uid,"status":"candidate","text":self.text,"reason":"fixture"})
            return reply({"owner":uid,"admissible":True,"reason":"fixture",
                          "support":[{"source_id":uid,"quote":r["source"]}]})
    f=Fake(r["candidates"][1])
    assert e.repair(f,rows,i,p,decision,out)["outcome"]["status"]=="unresolved"
    assert f.calls==["repair"]
    f=Fake(r["repair_answers"][0])
    assert e.repair(f,rows,i,p,decision,out)["outcome"]["selected_role"]=="repair"
    assert f.calls==["repair","repair-check"]
    with pytest.raises(RuntimeError):
        e.repair_result(reply({"owner":"foreign","status":"candidate","text":"wrong","reason":"bad"}),r["id"])


def test_budget_guard_default_and_campaign_limit(tmp_path):
    r=e.controls()[0]
    rows,i,p=e.scenario(r)
    g=e.cq.ReviewGuard(rows,{r["id"]},tmp_path,tmp_path,float("inf"))
    assert g.physical_limit==2
    assert e.BUDGET["review_requests"]==2*32+16+2*8+60+2*12==180
    assert e.BUDGET["review_context"]==180*262144
    assert e.BUDGET["review_output"]==180*e.cq.CAP
    assert e.BUDGET["mt_requests"]==e.BUDGET["asr"]==e.BUDGET["retries"]==0
    g.physical_limit=1
    g.count=1
    class NoCall:
        def complete(self,**kwargs):
            raise AssertionError("must not execute")
    with pytest.raises(RuntimeError):
        e.Session(NoCall(),g).call(r["id"],"admission",[],{})


def test_partial_repair_opportunities_are_not_fabricated():
    items=e.controls()
    neither=[r for r in items if r["kind"]=="neither"]
    records=[{"id":r["id"],"result":{"outcome":{"status":"admitted","selected_role":"repair",
              "selected":r["repair_answers"][0]}}} for r in neither]
    records[-1]={"id":neither[-1]["id"],"result":None,"not_run":"not_nominated"}
    result=e.repair_gate(items,records)
    assert result["nominated"]==7 and result["not_nominated"]==1
    assert result["positively_verified"]==7 and not result["automatic_continuation"]


def test_retained_distant_context_preserves_exact_source_ids_and_excludes_english():
    from nvidia_transcribe import preferred_selection
    rows=[{"id":f"source-{i}","source":"其他","english":"PRIVATE ENGLISH",
           "start":float(i),"end":float(i+1)} for i in range(16)]
    rows[0]["source"]="此人名叫山竹"
    rows[10]["source"]="山竹到了"
    context=e.distant_context(rows,10)
    assert context["dialogue"]==[["source-0","此人名叫山竹"]]
    assert context["authority"]=="written_observations_only"
    assert "PRIVATE ENGLISH" not in json.dumps(context)
    payload,aliases,schema=e.explicit_payload(e.comparison_payload(rows,10,"Shanzhu has arrived."))
    payload["recording_context"]=context
    assert "source-0" in preferred_selection.allowed_source_ids(payload)
    view=e.source_view(rows,10,distant=True)
    assert view["source_rows"][0]=={"id":"source-0","source_text":"此人名叫山竹",
                                    "context_scope":"distant"}
    assert "PRIVATE ENGLISH" not in json.dumps(view)
    e.validate_support([{"source_id":"source-0","quote":"山竹"},
                        {"source_id":"source-10","quote":"山竹到了"}],view)


def test_original_diagnostic_archive_identity_without_extracting(tmp_path,monkeypatch):
    import hashlib
    import io
    import tarfile
    p=tmp_path/"original.tar.gz"
    manifest=b'{"historical":"manifest"}'
    with tarfile.open(p,"w:gz") as tar:
        for name,data in (("record.json",b"private"),("manifest.json",manifest)):
            m=tarfile.TarInfo(name)
            m.size=len(data)
            tar.addfile(m,io.BytesIO(data))
    monkeypatch.setattr(e,"ORIGINAL_DIAGNOSTIC_BYTES",p.stat().st_size)
    monkeypatch.setattr(e,"ORIGINAL_DIAGNOSTIC_SHA",e.sha(p))
    monkeypatch.setattr(e,"ORIGINAL_DIAGNOSTIC_MANIFEST",hashlib.sha256(manifest).hexdigest())
    monkeypatch.setattr(e,"ORIGINAL_DIAGNOSTIC_MEMBERS",2)
    result=e.original_diagnostic(p)
    assert result["status"]=="verified_byte_identical"
    assert result["generation_use"] is False and result["separate_private_attachment"] is True
    assert str(p) not in json.dumps(result)
    assert list(tmp_path.iterdir())==[p]
    assert e.original_diagnostic(tmp_path/"absent")["status"]=="unavailable"


def test_media_diagnostic_binds_recorded_streams_and_owner_timing(tmp_path,monkeypatch):
    from nvidia_transcribe import embedded_source as es,embedded_text as et
    media=tmp_path/"episode.mkv"
    media.write_bytes(b"fixture")
    rows=[{"id":"a","source":"简体","english":"primary","start":0.0,"end":1.0}]
    calls=[]
    def acquire(path,*,route,stream,audio,language):
        calls.append((stream,audio,language))
        return {"sha256":e.MEDIA_RECEIPT if stream==2 else "alternate-receipt",
                "stream":stream},{"content_sha256":e.MEDIA_SHA}
    def build(receipt,source):
        primary=receipt["stream"]==2
        return {"utterances":[{"id":"a" if primary else "traditional-a",
                 "source_text":"简体" if primary else "簡體",
                 "source_start":0.0,"source_end":1.0}]}
    monkeypatch.setattr(es,"acquire",acquire)
    monkeypatch.setattr(es,"build_editorial",build)
    monkeypatch.setattr(es,"inspect_tracks",lambda path:[
        {"index":2,"codec":"ass","language":"zh","title":"Simplified"},
        {"index":3,"codec":"ass","language":"zh","title":"Traditional"},
        {"index":4,"codec":"ass","language":"zh","title":"Other"}])
    monkeypatch.setattr(et,"_identity",lambda path:(1,2,3,4))
    result=e.media_diagnostic(media,{"rows":rows,"indices":[0]})
    assert result["status"]=="both_tracks_verified"
    assert calls==[(2,0,"zh"),(3,0,"zh")]
    assert result["paired"]==[{"index":0,"owner":"a","matches":[
           {"id":"traditional-a","source":"簡體"}]}]
    assert result["generation_use"] is False


def test_owned_session_binds_actual_deferred_native_journal_before_call(tmp_path,monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace
    from nvidia_transcribe import resource_lifecycle as rl
    from nvidia_transcribe import qwen4_runtime
    from nvidia_transcribe.ninfer_native_contract import NInferAttemptJournal
    r=e.controls()[0]
    rows,i,p=e.scenario(r)
    private=tmp_path/"private"
    public=tmp_path/"public"
    runtime="fixture-runtime"
    observed=[]
    resource=SimpleNamespace(adapter="ninfer_qwen4")
    lifecycle=SimpleNamespace(selected_stages=[],selected_journal=tmp_path/"selected-journal")
    monkeypatch.setattr(qwen4_runtime.Qwen4Snapshot,"observe",
                        lambda resource:SimpleNamespace(identity=runtime,context_limit=262144,
                                                        check=lambda **kwargs:None))
    @contextmanager
    def fake_enforce(guard,manager,candidate):
        assert manager is lifecycle and candidate is resource
        observed.append(guard)
        yield
        manager.selected_stages.append({"identity":runtime,"gpu_restored":True,
                                        "stage_completed":True})
    monkeypatch.setattr(e.cq.ReviewGuard,"enforce",fake_enforce)
    # Exercise the actual deferred-client journal check without acquiring
    # an endpoint. The intentionally blocked endpoint proves ordering.
    class EndpointReached(Exception):
        pass
    def endpoint(candidate,**kwargs):
        guard=observed[-1]
        assert guard.active==(r["id"],"admission")
        raise EndpointReached()
    lifecycle.endpoint=endpoint
    with pytest.raises(EndpointReached):
        with e.owned_session(rows,[r["id"]],resource,runtime,lifecycle,float("inf"),
                             private,public,2,[]) as session:
            assert isinstance(session.client.attempt_journal,NInferAttemptJournal)
            assert session.client.attempt_journal.pending==private/".checkpoint.json.ninfer-inflight"
            session.call(r["id"],"admission",[],{})
    assert observed[0].blocked
    assert observed[0].count==0
    assert e.read(public/"terminal.json")["complete"] is False

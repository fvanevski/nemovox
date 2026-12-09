"""Reference evaluation regression: authority, exact allocation, blinding and scoring."""
import ast
from copy import deepcopy
import json
from pathlib import Path

import pytest

from nvidia_transcribe.recording_context import digest
from scripts import assess_frozen_reference as a, reference_qc as qc


def fixture():
    rows=[{"id":f"u{i}","source":f"private source {i}","speaker":"speaker",
           "start":float(2*i),"end":float(2*i+1),"primary":f"primary {i}"}
          for i in range(8)]
    view={"media_sha256":a.MEDIA["rec_04"],"language":"ja","rows":rows,
          "owners":[{"id":r["id"],"members":[r["id"]]} for r in rows]}
    plan={"view":view,"windows":[["u1","u2","u3"],["u5","u6","u7"]]}
    owners=[o for w in plan["windows"] for o in w]
    pools={o:{"original":[view["rows"][int(o[1:])]["primary"]],"c1":[f"correction {o}"]}
           for o in owners}
    baseline={r["id"]:r["primary"] for r in rows}
    baseline["u1"]="actual baseline external option"
    old={"pools":deepcopy(pools),"choices":{"B":{"u1":"c1"}},"tracks":{},"catalogs":{}}
    new={"pools":deepcopy(pools),"choices":{"B":{o:"c1" for o in owners},
          "C2":{o:"original" for o in owners},"D2":{o:"original" for o in owners}},
          "tracks":{},"catalogs":{},"targeted":{"0":{"owner":"u0","pool":None}}}
    return a.make_frozen("rec_04",plan,baseline,old,new,{"test":True})


def refs():
    return [{"id":f"r{i}","start":float(2*i),"end":float(2*i+1),"text":f"reference {i}"}
            for i in range(8)]


def test_frozen_actual_outside_pool_and_partial_not_imputed():
    f=fixture()
    assert f["cases"]["u1"]["selected"]["A"]==["actual baseline external option"]
    assert f["cases"]["u1"]["selected"]["A"] not in f["cases"]["u1"]["pool"].values()
    assert "S4_B" not in f["cases"]["u2"]["selected"]
    assert f["unavailable_targets"]==[{"owner":"u0","status":"candidate_generation_unavailable"}]
    p=a.prepare_cases(f,refs(),qc.calibration(None),"a"*64)
    one=next(m for m in p["mapping"].values() if m["key"]=="u1")
    assert one["selected"]["A"] not in one["pool"].values()
    assert one["selected"]["S5_C2"]==one["selected"]["S5_D2"]==one["pool"]["original"]
    window=next(m for m in p["mapping"].values() if m["key"]=="window-0")
    assert "S4_B" not in window["selected"]
    assert len(p["batches"])==4
    text=json.dumps(p["questions"])
    assert "S5_C2" not in text and "S4_B" not in text and "C1" not in text
    assert "selected" not in text and "pool" not in text


def test_exact_reference_exception_only_after_frozen_identity(monkeypatch):
    f=fixture();calls=[]
    def extract(media,track,**kw):
        calls.append(track)
        assert track["origin"]=="unknown" and track["index"]==2
        assert qc.track_admission(track,track["media_sha256"])=="diagnostic_only"
        return refs(),"diagnostic_only","b"*64
    monkeypatch.setattr(qc,"extract_reference",extract)
    with pytest.raises(ValueError,match="Frozen assessment identity"):
        a.prepare(f,"f"*64,"unused","ffprobe","ffmpeg")
    assert not calls
    p=a.prepare(f,digest(f),"unused","ffprobe","ffmpeg")
    assert len(calls)==1 and p["reference"]["adequacy_basis"]=="operator_assumed"
    assert p["reference"]["provenance"]=="unknown"
    bad=deepcopy(f);bad["view"]["media_sha256"]="e"*64
    with pytest.raises(ValueError):
        a.prepare(bad,digest(bad),"unused","ffprobe","ffmpeg")
    assert len(calls)==1


def test_shared_event_keeps_ambiguity_and_full_owner_context():
    f=fixture()
    events=[{"id":"shared","start":1.9,"end":5.1,"text":"shared reference"}]
    p=a.prepare_cases(f,events,qc.calibration(None),"a"*64)
    one=next(k for k,m in p["mapping"].items() if m["key"]=="u1")
    assert p["mapping"][one]["alignment"]["status"]=="ambiguous_alignment"
    assert any(r["id"]=="u2" for r in p["questions"][one]["source_context"])
    none=next(k for k,m in p["mapping"].items() if m["key"]=="u7")
    assert none not in p["questions"]
    grade={k:"adequate" for k in p["mapping"][one]["allocations"]}
    result=a.summarize(p,{"controls_pass":True,"labels":{one:{
        "attribution":"attributable","grades":grade}}})
    strict=result["cohorts"]["frozen_owner/strict_timing"]["arms"]["A"]
    context=result["cohorts"]["frozen_owner/strict_plus_contextual"]["arms"]["A"]
    assert strict["unscored"]==6 and context["adequate"]==1
    assert result["cases"][none]["attribution"]=="unalignable"


def response(value,finish="stop"):
    return {"choices":[{"finish_reason":finish,"message":{"content":json.dumps(value)}}]}


def test_independent_grade_admission_and_known_length_terminal():
    questions=a.synthetic_controls()
    out,diag=a.decode_grades(questions,response({
        "x1":{"attribution":"attributable","grades":{"k4":"adequate","k8":"critical_defect",
               "k2":"unknown","foreign":"adequate"}},
        "x2":{"attribution":"ambiguous","grades":{"k3":"adequate"}}},"length"))
    assert out["x1"]["grades"]=={"k4":"adequate","k8":"critical_defect"}
    assert out["x2"]["grades"]=={} and not a.controls_pass(out)
    bad=response({})
    bad["choices"][0]["message"]["content"]='{"x1":'
    assert a.decode_grades(questions,bad)[0]=={}
    bad["choices"][0]["message"]["content"]='{"x1":{}, "x1":{}}'
    assert a.decode_grades(questions,bad)[0]=={}


def test_pair_metrics_no_invented_selection_or_equivalence():
    p=a.prepare_cases(fixture(),refs(),qc.calibration(None),"a"*64)
    labels={}
    for k,m in p["mapping"].items():
        if m["key"]=="u1":
            grades={m["pool"]["original"]:"adequate",m["pool"]["c1"]:"material_defect",
                    m["selected"]["A"]:"minor_defect"}
            labels[k]={"attribution":"attributable","grades":grades}
    report=a.summarize(p,{"controls_pass":True,"labels":labels})
    r=report["cohorts"]["frozen_owner/strict_timing"]
    bc=r["pairs"]["S5_B->S5_C2"]
    assert bc["requested_cases"]==6 and bc["matched_allocations"]==6
    assert bc["scored"]==1 and bc["improved"]==bc["material_repair"]==1
    assert bc["unscored"]==5 and bc["candidate_opportunity_improved"]==1
    cd=r["pairs"]["S5_C2->S5_D2"]
    assert cd["distinct_text"]==0 and cd["same_grade"]==1
    assert r["arms"]["S4_B"]["unavailable"]==5
    assert r["opportunity"]["complete_pools"]==1
    assert r["opportunity"].get("A_pool_scored",0)==0
    assert "actual baseline external option" not in json.dumps(report)


def spec_fixture():
    ev={"port":8002,"model_id":"local-judge","model_family":"Distinct model",
        "model_artifact_sha256":"c"*64,"runtime_identity_sha256":"d"*64,
        "context_limit":65536,"host_local_only":True,"distinct_from_comparator":True}
    spec={k:ev[k] for k in ("port","model_id","model_family","model_artifact_sha256",
                            "runtime_identity_sha256","context_limit")}
    spec["identity_evidence_sha256"]=digest(ev)
    return spec,ev


def test_distinct_judge_identity():
    spec,evidence=spec_fixture()
    a.validate_judge(spec,evidence)
    ev={**evidence,"model_family":"Qwen4-35B"}
    with pytest.raises(ValueError,match="distinct"):
        a.validate_judge({**spec,"model_family":ev["model_family"],
                          "identity_evidence_sha256":digest(ev)},ev)
    with pytest.raises(ValueError):
        a.validate_judge(spec,{**evidence,"port":9999})


def test_judge_control_and_offline_replay(tmp_path,monkeypatch):
    spec,evidence=spec_fixture()
    p=a.prepare_cases(fixture(),refs(),qc.calibration(None),"a"*64)
    attempts=[]
    def fake(sp,method,path,body=None):
        assert sp==spec
        if method=="GET":
            return 200,a.wire_json({"data":[{"id":spec["model_id"],"max_model_len":65536}]})
        assert path=="/v1/chat/completions"
        req=json.loads(body)
        cases=json.loads(req["messages"][-1]["content"])["cases"]
        grades={}
        for case in cases:
            grades[case["id"]]={"attribution":"attributable","grades":{
                x["id"]:("critical_defect" if x["id"] in ("k8","k3","k9") else "adequate")
                for x in case["alternatives"]}}
        attempts.append(req)
        r=response(grades)
        r.update(id=str(len(attempts)),model=spec["model_id"],usage={"total_tokens":20})
        return 200,a.wire_json(r)
    monkeypatch.setattr(a,"http_exchange",fake)
    root=tmp_path/"run"
    result=a.run_judge([p],spec,evidence,root,{"commit":"a"*40,"tree":"b"*40})
    assert result["controls_pass"] and len(attempts)==5 and result["aborted"] is None
    monkeypatch.setattr(a,"http_exchange",lambda *args,**kw:pytest.fail("Offline replay used network"))
    assert a.replay_judge([p],spec,evidence,root,{"commit":"a"*40,"tree":"b"*40})==result
    p2=deepcopy(p);p2["questions"][next(iter(p2["questions"]))]["alternatives"][0]["allocation"]=["tampered"]
    with pytest.raises(ValueError,match="binding"):
        a.replay_judge([p2],spec,evidence,root,{"commit":"a"*40,"tree":"b"*40})


def test_unknown_attempt_preserves_prior_and_does_not_retry(tmp_path,monkeypatch):
    spec,evidence=spec_fixture()
    p=a.prepare_cases(fixture(),refs(),qc.calibration(None),"a"*64)
    calls=[]
    def fake(sp,method,path,body=None):
        if method=="GET":
            return 200,a.wire_json({"data":[{"id":spec["model_id"],"max_model_len":65536}]})
        calls.append(path)
        raise TimeoutError("unknown completion")
    monkeypatch.setattr(a,"http_exchange",fake)
    root=tmp_path/"run"
    result=a.run_judge([p],spec,evidence,root,{"commit":"a"*40,"tree":"b"*40})
    assert len(calls)==1 and not result["controls_pass"]
    assert result["aborted"]["status"]=="UNVERIFIED_ATTEMPT_NO_REPLAY"
    assert not result["receipts"]
    assert a.replay_judge([p],spec,evidence,root,{"commit":"a"*40,"tree":"b"*40})==result


def test_reference_assessment_not_imported_by_production():
    for path in (Path(__file__).resolve().parents[1]/"src").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node,ast.ImportFrom):
                assert "assess_frozen_reference" not in (node.module or "")
                assert all(x.name!="assess_frozen_reference" for x in node.names)
            elif isinstance(node,ast.Import):
                assert all("assess_frozen_reference" not in x.name for x in node.names)


def test_prepared_replay_includes_all_reference_events(monkeypatch):
    f=fixture()
    monkeypatch.setattr(qc,"extract_reference",lambda *a,**k:(refs(),"diagnostic_only","b"*64))
    p=a.prepare(f,digest(f),"unused","ffprobe","ffmpeg")
    a.validate_prepared(p,digest(p),f,digest(f))
    tampered=deepcopy(p)
    tampered["reference_events"][0]["text"]="changed"
    with pytest.raises(ValueError,match="reconstruction"):
        a.validate_prepared(tampered,digest(tampered),f,digest(f))
    tampered=deepcopy(p)
    tampered["questions"][next(iter(tampered["questions"]))]["alternatives"][0]["allocation"]=["changed"]
    with pytest.raises(ValueError,match="reconstruction"):
        a.validate_prepared(tampered,digest(tampered),f,digest(f))


def test_pre_request_binding_drift_stops_without_post(tmp_path,monkeypatch):
    spec,evidence=spec_fixture()
    p=a.prepare_cases(fixture(),refs(),qc.calibration(None),"a"*64)
    gets=[]
    def fake(sp,method,path,body=None):
        assert method=="GET"
        gets.append(path)
        return 200,a.wire_json({"data":[{"id":spec["model_id"] if len(gets)==1 else "other"}]})
    monkeypatch.setattr(a,"http_exchange",fake)
    root=tmp_path/"run"
    result=a.run_judge([p],spec,evidence,root,{"commit":"a"*40,"tree":"b"*40})
    assert result["aborted"]["status"]=="PRE_REQUEST_BINDING_BLOCKED"
    assert not result["receipts"] and not list(root.glob("*.intent.json"))
    assert a.replay_judge([p],spec,evidence,root,{"commit":"a"*40,"tree":"b"*40})==result

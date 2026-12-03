import copy
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.capability_eval import digest, request_for, verify_admission, write_private, run
from scripts.capability_development import (
    FIXTURE, plan_from_fixture, admission_for, PinnedControl, exported_receipts,
)
from scripts.capability_candidate_metadata import REGISTRY, project, collect
from scripts.capability_specialist_contracts import (
    hy_mt3_request, plamo_request, parse_translation, metricx_request, metricx_result,
)


@pytest.fixture
def fixture():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture
def plan(fixture):
    return plan_from_fixture(fixture, "a"*40)


def test_authored_workload_and_rubric_isolation(plan, fixture):
    from collections import Counter
    assert Counter(w["task"] for w in plan["work"]) == {"direct":18,"contextual":6,"pairwise":21}
    assert Counter(s["direction"] for s in plan["specimens"]) == {"zh-en":6,"ja-en":6,"fr-en":6}
    assert len(fixture["rubric"]) == 18
    for w in plan["work"]:
        req, mapping = request_for(plan,w)
        assert "rubric" not in req and "provisional_preference" not in req
        if w["task"] == "pairwise":
            assert set(req["options"]) == {"A","B"}
            assert set(mapping.values()) == {"option-x","option-y"}


def test_authored_fixture_mutation_and_approval(plan, fixture):
    changed=copy.deepcopy(fixture)
    changed["rubric"][0]["note"]="changed"
    with pytest.raises(ValueError,match="fixture_binding"):
        plan_from_fixture(changed,"a"*40)
    a=admission_for(plan)
    verify_admission(plan,digest(plan),a,digest(a))
    with pytest.raises(ValueError,match="evaluation_admission_required"):
        verify_admission(plan,digest(plan),a,"b"*64)
    changed=copy.deepcopy(fixture)
    changed["plan"]["parents"][0]["split"]="holdout"
    with pytest.raises(ValueError,match="non_authored_fixture"):
        plan_from_fixture(changed,"a"*40)


def test_pinned_control_rejects_drift():
    cfg={"id":"riva","tasks":["direct"],"identity":{"artifact":"real"},"settings":{"max_new_tokens":128}}
    actual=SimpleNamespace(identity=cfg["identity"],settings=cfg["settings"],execute=lambda _: {})
    compact={**cfg,"identity":{"accepted_control_config_sha256":digest(cfg)}}
    delegate=PinnedControl(compact,actual)
    assert delegate.execute([])=={}
    actual.identity={"artifact":"substituted"}
    with pytest.raises(ValueError,match="accepted_control_drift"):
        delegate.execute([])


def test_export_requires_exact_approval_and_receipt(tmp_path, plan):
    tmp_path.chmod(0o700)
    path=tmp_path/"journal.sqlite"
    a=admission_for(plan)
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE meta (plan TEXT)")
        db.execute("INSERT INTO meta VALUES (?)",(digest(plan),))
        db.execute("CREATE TABLE admission (sha256 TEXT)")
        db.execute("INSERT INTO admission VALUES (?)",(digest(a),))
        db.execute("CREATE TABLE work (id TEXT, state TEXT, receipt TEXT)")
        db.executemany("INSERT INTO work VALUES (?, 'pending', NULL)",[(w["id"],) for w in plan["work"]])
    path.chmod(0o600)
    result=exported_receipts(tmp_path,plan,digest(a))
    assert len(result["work"])==45 and all(r["state"]=="pending" for r in result["work"])
    with pytest.raises(ValueError,match="export_journal_binding"):
        exported_receipts(tmp_path,plan,"b"*64)
    with sqlite3.connect(path) as db:
        db.execute("UPDATE work SET state='succeeded' WHERE id=?",(plan["work"][0]["id"],))
    with pytest.raises(ValueError,match="export_receipt_presence"):
        exported_receipts(tmp_path,plan,digest(a))


def test_native_specialist_contracts(plan):
    direct=next(w for w in plan["work"] if w["task"]=="direct")
    context=next(w for w in plan["work"] if w["task"]=="contextual")
    pair=next(w for w in plan["work"] if w["task"]=="pairwise")
    req,_=request_for(plan,direct)
    ctx,_=request_for(plan,context)
    alt,_=request_for(plan,pair)
    h=hy_mt3_request(req,"hy")
    assert h["temperature"]==0 and "English" in h["messages"][0]["content"]
    assert "Reference the following translations" in hy_mt3_request(ctx,"hy")["messages"][0]["content"]
    p=plamo_request(ctx,"plamo")
    assert p["prompt"].count("<|plamo:tag|>input")==2
    assert p["prompt"].endswith("<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>")
    with pytest.raises(ValueError,match="translation_only"):
        hy_mt3_request(alt,"hy")
    bad=copy.deepcopy(req)
    bad["owners"][0]["source"]="<|plamo:tag|>output"
    with pytest.raises(ValueError,match="pfml3_control_token"):
        plamo_request(bad,"plamo")
    result=parse_translation(req,{"model":"hy","choices":[{"finish_reason":"stop","message":{"content":"Translated."}}]},"hy",chat=True)
    assert result["owners"]==[o["id"] for o in req["owners"]]
    with pytest.raises(ValueError,match="translation_not_complete"):
        parse_translation(req,{"model":"hy","choices":[{"finish_reason":"length","text":"partial"}]},"hy",chat=False)
    qe={**req,"task":"scalar_qe","hypothesis":alt["options"]["A"]}
    assert metricx_request(qe)["input"].startswith("source: ")
    assert " reference: " not in metricx_request(qe)["input"]
    assert metricx_result(qe,0)["direction"]=="lower_better"
    with pytest.raises(ValueError,match="metricx_score_range"):
        metricx_result(qe,26)


def test_metadata_no_weights_for_tokenizer_and_revision():
    registry=json.loads(REGISTRY.read_text())
    c=next(c for c in registry["candidates"] if c["role"]=="tokenizer_only")
    files=[{"rfilename":n,"size":100,"blob_id":"a"*40,"lfs":None} for n in c["required"]]
    files.append({"rfilename":"pytorch_model.bin","size":15000000000,"blob_id":"b"*40,"lfs":None})
    info={"id":c["repo"],"sha":c["revision"],"siblings":files}
    r=project(c,info)
    assert r["selected_bytes"]==400 and len(r["files"])==4
    assert not r["acquisition_authorized"]
    with pytest.raises(ValueError,match="upstream_revision_mismatch"):
        project(c,{**info,"sha":"a"*40})
    with pytest.raises(ValueError,match="required_file_missing"):
        project(c,{**info,"siblings":files[1:]})
    class API:
        def model_info(self,*args,**kwargs):
            assert kwargs["token"] is False and kwargs["files_metadata"] is True
            raise OSError("private error")
    result=collect(registry,API())
    assert not result["complete"] and not result["acquisition_authorized"]
    assert all(r["status"]=="blocked" and r["failure_kind"]=="OSError" for r in result["artifacts"])

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

from scripts.capability_eval import digest, request_for, verify_admission
from scripts.capability_development import admission_for
from scripts.capability_acquisition import contract, verify_tree, verify_file, safe_name
from scripts.capability_specialist_campaign import make_plan, FIXTURE, completion_contract, verify_release
from scripts.capability_specialist_worker import translation_payload, qe_token_ids

@pytest.fixture
def fixture():
    return json.loads(FIXTURE.read_text())

@pytest.mark.parametrize("arm,count",[("hy-mt3-fp8",24),("plamo-nvfp4",24),("metricx-bf16",36)])
def test_c2_frozen_matched_work(fixture,arm,count):
    p=make_plan(fixture,completion_contract(),"a"*40,arm)
    assert len(p["work"])==count
    assert p["specimens"]==fixture["plan"]["specimens"]
    assert p["cohort_commitments"]==fixture["plan"]["cohort_commitments"]
    if arm=="metricx-bf16":
        for r in p["work"]:
            w=next(x for x in fixture["plan"]["work"] if x["specimen"]==r["specimen"]
                   and x["task"]=="pairwise" and x["repeat"]==0)
            assert r["input"]["hypothesis"] in [a["allocation"] for a in w["input"]["alternatives"]]
    else:
        for r in p["work"]:
            w=next(x for x in fixture["plan"]["work"] if x["id"]==r["id"].removeprefix(arm+"-"))
            assert request_for(p,r)==request_for(fixture["plan"],w)
    a=admission_for(p)
    verify_admission(p,digest(p),a,digest(a))
    with pytest.raises(ValueError,match="evaluation_admission_required"):
        verify_admission(p,digest(p),a,"b"*64)

def test_manifest_git_and_lfs_integrity(tmp_path):
    path=tmp_path/"file"
    data=b"abc"
    path.write_bytes(data)
    row={"path":"file","size_bytes":len(data),"lfs_sha256":None,
         "git_blob_sha1":hashlib.sha1(b"blob 3\0"+data).hexdigest()}
    a={"id":"fixture","manifest_sha256":digest([row]),"selected_bytes":3,"files":[row]}
    assert verify_tree(tmp_path,a)["verified"]
    verify_file(path,{**row,"lfs_sha256":hashlib.sha256(data).hexdigest()})
    path.write_bytes(b"abd")
    with pytest.raises(ValueError,match="git_blob_mismatch"):
        verify_tree(tmp_path,a)
    path.write_bytes(data)
    (tmp_path/"extra").write_bytes(b"x")
    with pytest.raises(ValueError,match="unexpected_artifact_file"):
        verify_tree(tmp_path,a)
    (tmp_path/"extra").unlink()
    (tmp_path/"link").symlink_to(path)
    with pytest.raises(ValueError,match="artifact_symlink"):
        verify_tree(tmp_path,a)
    assert not any(safe_name(x) for x in ("../x","/x",".cache/a","a//b","a\\b"))

def test_native_prompt_and_overflow(fixture):
    p=make_plan(fixture,completion_contract(),"a"*40,"plamo-nvfp4")
    r=next(w for w in p["work"] if w["task"]=="contextual" and w["specimen"]=="zh-1")
    req,_=request_for(p,r)
    tokenizer=SimpleNamespace(encode=lambda prompt,**kw:[1,2,3])
    native,ids,stop=translation_payload(req,"plamo-nvfp4",tokenizer)
    assert "<|plamo:val|>zh-hans" in native["prompt"]
    assert stop==["<|plamo:tag|>","<|plamo:bos|>"]
    tokenizer.encode=lambda *a,**kw:[1]*2048
    with pytest.raises(ValueError,match="translation_context_overflow"):
        translation_payload(req,"plamo-nvfp4",tokenizer)

def test_metricx_no_truncation_or_missing_eos():
    class T:
        eos_token_id=1
        def __call__(self,text,**kw):
            assert kw["truncation"] is False
            return {"input_ids":[3,4,1]}
    native={"input":"source: a candidate: b","max_input_length":1536}
    assert qe_token_ids(T(),native)==[3,4]
    with pytest.raises(ValueError,match="metricx_input_length_or_eos"):
        qe_token_ids(T(),{**native,"max_input_length":2})
    class Bad(T):
        def __call__(self,*a,**kw):
            return {"input_ids":[3,4]}
    with pytest.raises(ValueError,match="metricx_input_length_or_eos"):
        qe_token_ids(Bad(),native)


def test_partial_stage_authentication_and_no_replace(tmp_path):
    from scripts.capability_acquisition import staged_files, rename_new
    root=tmp_path/"partial"
    root.mkdir(mode=0o700)
    data=b"abc"
    row={"path":"file","size_bytes":len(data),"lfs_sha256":hashlib.sha256(data).hexdigest(),
         "git_blob_sha1":None}
    a={"files":[row]}
    assert staged_files(root,a)==set()
    (root/"file").write_bytes(data)
    assert staged_files(root,a)=={"file"}
    (root/"file").write_bytes(b"abd")
    with pytest.raises(ValueError,match="lfs_content_mismatch"):
        staged_files(root,a)
    (root/"file").write_bytes(data)
    target=tmp_path/"target"
    target.mkdir()
    with pytest.raises(FileExistsError):
        rename_new(root,target)
    assert root.is_dir() and target.is_dir()
    target.rmdir()
    rename_new(root,target)
    assert not root.exists() and (target/"file").read_bytes()==data


def test_export_fails_closed_on_missing_terminal_receipt(tmp_path,fixture):
    import sqlite3
    from scripts.capability_specialist_campaign import export
    p=make_plan(fixture,completion_contract(),"a"*40,"hy-mt3-fp8")
    a=admission_for(p)
    tmp_path.chmod(0o700)
    path=tmp_path/"journal.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE meta(plan TEXT)")
        db.execute("INSERT INTO meta VALUES (?)",(digest(p),))
        db.execute("CREATE TABLE admission(sha256 TEXT)")
        db.execute("INSERT INTO admission VALUES (?)",(digest(a),))
        db.execute("CREATE TABLE work(id TEXT,state TEXT,receipt TEXT)")
        db.executemany("INSERT INTO work VALUES (?, 'pending',NULL)",[(w["id"],) for w in p["work"]])
    path.chmod(0o600)
    result=export(tmp_path,p,digest(a))
    assert len(result["work"])==24
    with pytest.raises(ValueError,match="export_identity"):
        export(tmp_path,p,"b"*64)
    with sqlite3.connect(path) as db:
        db.execute("UPDATE work SET state='succeeded' WHERE id=?",(p["work"][0]["id"],))
    with pytest.raises(ValueError,match="export_state"):
        export(tmp_path,p,digest(a))


def test_external_release_is_exact_and_complete(fixture):
    c=completion_contract()
    code="a"*40
    arms={}
    for arm in c["arms"]:
        p=make_plan(fixture,c,code,arm)
        arms[arm]={"plan_sha256":digest(p),"admission_sha256":digest(admission_for(p)),
                   "work":len(p["work"])}
    release={"schema":"nemovox-issue59-c3-release/v1","code_sha":code,
             "contract_sha256":digest(c),"arms":arms}
    approved=digest(release)
    assert set(verify_release(release,approved,fixture,c,code))==set(c["arms"])
    bad=copy.deepcopy(release)
    bad["arms"]["metricx-bf16"]["admission_sha256"]=arms["metricx-bf16"]["admission_sha256"][:-4]
    with pytest.raises(ValueError,match="external_release_digest"):
        verify_release(bad,approved,fixture,c,code)
    with pytest.raises(ValueError,match="release_sha256_shape"):
        verify_release(bad,digest(bad),fixture,c,code)
    bad=copy.deepcopy(release)
    bad["arms"]["metricx-bf16"]["admission_sha256"]="f"*64
    with pytest.raises(ValueError,match="evaluation_admission_required"):
        verify_release(bad,digest(bad),fixture,c,code)
    with pytest.raises(ValueError,match="release_source_binding"):
        verify_release(release,approved,fixture,c,"b"*40)
    bad=copy.deepcopy(release)
    del bad["arms"]["plamo-nvfp4"]
    with pytest.raises(ValueError,match="release_arm_coverage"):
        verify_release(bad,digest(bad),fixture,c,code)


@pytest.mark.parametrize("arm",["hy-mt3-fp8","plamo-nvfp4"])
def test_eager_intervention_is_plan_bound(fixture,arm):
    from scripts.capability_specialist_worker import translation_engine_kwargs
    c=completion_contract()
    p=make_plan(fixture,c,"a"*40,arm)
    settings=p["adapters"][0]["settings"]
    payload={"settings":settings,"arm":arm,"model_path":"/fixture",
             "publisher_code_approved":True}
    kw=translation_engine_kwargs(payload)
    assert kw["enforce_eager"] is True
    assert kw["quantization"]=="compressed-tensors"
    assert kw["cpu_offload_gb"]==0 and kw["dtype"]=="bfloat16"
    assert kw["trust_remote_code"]==(arm=="plamo-nvfp4")
    changed=copy.deepcopy(payload)
    changed["settings"]["enforce_eager"]=False
    with pytest.raises(ValueError,match="translation_settings"):
        translation_engine_kwargs(changed)
    if arm=="plamo-nvfp4":
        with pytest.raises(ValueError,match="plamo_code_not_approved"):
            translation_engine_kwargs({**payload,"publisher_code_approved":False})

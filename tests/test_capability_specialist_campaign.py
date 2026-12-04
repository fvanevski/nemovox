import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

from scripts.capability_eval import digest, request_for, verify_admission
from scripts.capability_development import admission_for
from scripts.capability_acquisition import contract, verify_tree, verify_file, safe_name
from scripts.capability_specialist_campaign import make_plan, FIXTURE
from scripts.capability_specialist_worker import translation_payload, qe_token_ids

@pytest.fixture
def fixture():
    return json.loads(FIXTURE.read_text())

@pytest.mark.parametrize("arm,count",[("hy-mt3-fp8",24),("plamo-nvfp4",24),("metricx-bf16",36)])
def test_c2_frozen_matched_work(fixture,arm,count):
    p=make_plan(fixture,contract(),"a"*40,arm)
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
    p=make_plan(fixture,contract(),"a"*40,"plamo-nvfp4")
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

import copy
import json
from types import SimpleNamespace
import pytest
from scripts.capability_eval import digest, request_for
from scripts.capability_development import admission_for
from scripts.capability_specialist_campaign import FIXTURE
from scripts.capability_specialist_worker import verify_metricx_tokenizer, translation_engine_kwargs
from scripts.capability_c4 import make_plan, verify_release
from scripts.capability_c4_runtime import c4_contract, patch_sources, container_args

class SP:
    def get_piece_size(self): return 250100
    def pad_id(self): return 0
    def eos_id(self): return 1
    def unk_id(self): return 2
    def id_to_piece(self,i): return "▁<extra_id_%d>"%(250099-i)
    def piece_to_id(self,p): return 250099-int(p.split("_")[-1][:-1])
    def encode(self,text,out_type): return [3,4]

class Tok:
    vocab_size=250100
    pad_token_id=0
    eos_token_id=1
    unk_token_id=2
    def __len__(self): return 250100
    def convert_ids_to_tokens(self,i): return SP().id_to_piece(i)
    def convert_tokens_to_ids(self,p):
        return SP().piece_to_id(p) if p.startswith("▁") else 2
    def __call__(self,text,**kw): return {"input_ids":[3,4,1]}

def test_metricx_marker_and_fixed_index():
    inputs=[{"input":"source: a candidate: b","max_input_length":1536}]
    assert Tok().convert_tokens_to_ids("<extra_id_10>")==2
    proof=verify_metricx_tokenizer(Tok(),SP(),inputs)
    assert proof["score_token_id"]==250089 and proof["input_encoding_checks"]==1
    class Moved(Tok):
        def convert_ids_to_tokens(self,i):
            return super().convert_ids_to_tokens(i+1 if i==250089 else i)
    with pytest.raises(ValueError,match="metricx_regression_token"):
        verify_metricx_tokenizer(Moved(),SP(),inputs)
    class Different(Tok):
        def __call__(self,*a,**k): return {"input_ids":[3,5,1]}
    with pytest.raises(ValueError,match="metricx_input_tokenization_mismatch"):
        verify_metricx_tokenizer(Different(),SP(),inputs)

def test_c4_exact_release_and_inputs():
    f=json.loads(FIXTURE.read_text())
    c=c4_contract();code="a"*40
    arms={}
    for p in c["profiles"]:
        plan=make_plan(f,c,code,p["id"])
        assert len(plan["work"])==(36 if p["id"]=="metricx-bf16" else 24)
        assert plan["specimens"]==f["plan"]["specimens"]
        if p["model"]!="metricx-bf16":
            for w in plan["work"]:
                prior=next(x for x in f["plan"]["work"] if x["id"]==w["id"].removeprefix(p["id"]+"-"))
                assert request_for(plan,w)==request_for(f["plan"],prior)
            kw=translation_engine_kwargs({"arm":p["model"],"profile":p["id"],"settings":p["settings"],
                                          "model_path":"/fixture","publisher_code_approved":True})
            assert kw["enforce_eager"] is False and kw["cpu_offload_gb"]==0
            assert kw["quantization"]=="compressed-tensors"
        arms[p["id"]]={"plan_sha256":digest(plan),"admission_sha256":digest(admission_for(plan)),
                       "work":len(plan["work"])}
    release={"schema":"nemovox-issue59-c4-release/v1","code_sha":code,"contract_sha256":digest(c),"arms":arms}
    assert set(verify_release(release,digest(release),f,c,code))==set(arms)
    bad=copy.deepcopy(release)
    bad["arms"]["metricx-bf16"]["admission_sha256"]="a"*60
    with pytest.raises(ValueError,match="external_release_digest"):
        verify_release(bad,digest(release),f,c,code)
    with pytest.raises(ValueError,match="release_sha256_shape"):
        verify_release(bad,digest(bad),f,c,code)

def test_patch_rejects_unknown_preimage():
    with pytest.raises(ValueError,match="upstream_patch_preimage"):
        patch_sources(b"unknown",b"unknown")

def test_container_scope(tmp_path):
    root=tmp_path.resolve()
    args=container_args({"id":"sha256:"+"a"*64},root,[str(root)],{"HOME":str(root),"PATH":"/host"},"fixture")
    assert "--pull=never" in args and "--network=none" in args and "--read-only" in args
    assert "--privileged" not in args and "--ipc=host" not in args and "-p" not in args
    assert "PATH=/host" not in args and "sha256:"+"a"*64 in args


def test_corpus_catalog_does_not_extract(tmp_path):
    import zipfile
    from scripts.capability_c4_corpus import catalog
    p=tmp_path/"fixture.zip"
    with zipfile.ZipFile(p,"w") as z:
        z.writestr("dev/sample.wav",b"not audio")
        z.writestr("test/reference.txt",b"not a reference")
    result=catalog(p,"1.0")
    assert result["contents_opened"] is False and result["extensions"]=={".wav":1,".txt":1}
    assert "dev/sample.wav" not in json.dumps(result)
    with zipfile.ZipFile(p,"w") as z:
        z.writestr("../escape",b"x")
    with pytest.raises(ValueError,match="corpus_member_identity"):
        catalog(p,"1.0")

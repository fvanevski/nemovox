import copy
import json
from pathlib import Path
import pytest
from scripts.capability_eval import digest, request_for
from scripts.capability_development import admission_for
from scripts.capability_specialist_campaign import FIXTURE
from scripts.capability_specialist_worker import translation_engine_kwargs
from scripts.capability_c5 import make_plan, verify_release
from scripts.capability_c5_runtime import c5_contract, container_args, summarize_samples, worker_env

def test_profiles_and_external_release():
    f=json.loads(FIXTURE.read_text()); c=c5_contract(); code="a"*40
    arms={}
    for p in c["profiles"]:
        plan=make_plan(f,c,code,p["id"])
        assert len(plan["work"])==24
        for w in plan["work"]:
            old=next(x for x in f["plan"]["work"] if x["id"]==w["id"].removeprefix(p["id"]+"-"))
            assert request_for(plan,w)==request_for(f["plan"],old)
        assert plan["adapters"][0]["settings"]==p["settings"]
        kw=translation_engine_kwargs({"arm":p["model"],"profile":p["id"],"settings":p["settings"],
                                     "model_path":"/fixture","publisher_code_approved":True})
        assert kw["enforce_eager"] is False and kw["cpu_offload_gb"]==0
        assert kw["compilation_config"]["cudagraph_capture_sizes"]==[1,2,4]
        if p["backend"]=="docker":
            assert plan["adapters"][0]["identity"]["runtime"]["image_id"]==p["image_id"]
        arms[p["id"]]={"plan_sha256":digest(plan),"admission_sha256":digest(admission_for(plan)),"work":24}
    release={"schema":"nemovox-issue59-c5-release/v1","code_sha":code,"contract_sha256":digest(c),"arms":arms}
    assert set(verify_release(release,digest(release),f,c,code))==set(arms)
    with pytest.raises(ValueError,match="external_release_digest"):
        verify_release(release,"b"*64,f,c,code)
    changed=copy.deepcopy(release); changed["arms"].pop(next(iter(arms)))
    with pytest.raises(ValueError,match="release_arm_coverage"):
        verify_release(changed,digest(changed),f,c,code)

def test_cpu_bootstrap_and_live_scope(tmp_path):
    root=tmp_path.resolve()
    record={"id":"sha256:"+"a"*64}
    cpu=container_args(record,root,[],{"HOME":str(root),"PATH":"/host","TMPDIR":"/long"},"fixture",bootstrap=True)
    assert "--gpus" not in cpu and "NVIDIA_VISIBLE_DEVICES=void" in cpu
    assert "--entrypoint" in cpu and "/bin/sh" in cpu and any("command -v python3" in x for x in cpu)
    gpu=container_args(record,root,[],{"HOME":str(root),"PATH":"/host","TMPDIR":"/long"},"fixture",interpreter="/usr/bin/python3")
    assert gpu[gpu.index("--entrypoint")+1]=="/usr/bin/python3" and "--gpus" in gpu
    for args in [cpu,gpu]:
        assert "--pull=never" in args and "--network=none" in args and "--read-only" in args
        assert "TMPDIR=/tmp" in args and "PATH=/host" not in args
        assert "--privileged" not in args and "--ipc=host" not in args and "-p" not in args
    with pytest.raises(ValueError,match="container_interpreter"):
        container_args(record,root,[],{},"fixture",interpreter="python")

def test_short_tmp_separate_from_cache(tmp_path):
    env=worker_env(tmp_path,Path("/workspace/nvx5-short"))
    assert env["TMPDIR"]=="/workspace/nvx5-short"
    assert env["XDG_CACHE_HOME"]==str(tmp_path/"home"/"cache")

def test_telemetry_ownership_and_unknown():
    rows=[{"monotonic_s":0,"device_used_mib":10,"compute_apps":[]},
          {"monotonic_s":1,"device_used_mib":100,"compute_apps":[{"pid":1,"owned":True,"used_mib":60},{"pid":2,"owned":False,"used_mib":20}]},
          {"monotonic_s":2,"device_used_mib":90,"compute_apps":[{"pid":1,"owned":True,"used_mib":40},{"pid":3,"owned":True,"used_mib":30}]}]
    s=summarize_samples(rows,[])
    assert s["device_peak_used_mib"]==100 and s["owned_sampled_single_process_peak_mib"]==60
    assert s["owned_sampled_sum_peak_mib"]==70 and s["unattributed_compute_pids"]==[2]
    assert summarize_samples(rows[:1],[])["owned_sampled_single_process_peak_mib"] is None


def test_corpus_official_link_and_aggregate_hints(tmp_path):
    import zipfile
    from scripts.capability_c5_corpus import publisher_link,layout
    page="https://www.microsoft.com/en-us/download/details.aspx?id=54689"
    link="https://download.microsoft.com/download/a/MSLT_Corpus.zip"
    assert publisher_link(page,f'<a href="{link}">Download</a>')==link
    with pytest.raises(ValueError,match="publisher_link_not_unique"):
        publisher_link(page,'<a href="https://example.com/MSLT_Corpus.zip">Download</a>')
    path=tmp_path/"fixture.zip"
    with zipfile.ZipFile(path,"w") as z:
        z.writestr("dev/fr-fr/opaque.wav",b"not audio")
        z.writestr("test/unknown/opaque.txt",b"not text")
    result=layout(path,"1.0")
    assert result["contents_opened"] is False and result["hints_are_not_parent_or_source_authority"]
    assert "opaque" not in json.dumps(result)

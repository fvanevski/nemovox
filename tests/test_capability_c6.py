import json
from pathlib import Path
import pytest
from scripts.capability_c6_runtime import DesktopSampler, classify, restoration, baseline_of
from scripts.capability_c6 import make_plan, verify_release
from scripts.capability_c6_runtime import c6_contract
from scripts.capability_specialist_campaign import FIXTURE
from scripts.capability_eval import digest, request_for
from scripts.capability_development import admission_for
from scripts.capability_c6_corpus import audit_registry, select, decode_layer, dev_packet

def identity(pid):
    return {"pid":pid,"start_ticks":123,"uid":1000,"exe":"/usr/bin/kwin_wayland" if pid==9 else "/usr/bin/python3"}

def row(apps=(),free=30131):
    return {"monotonic_s":1.0,"device_used_mib":32607-free,"device_free_mib":free,
            "device_total_mib":32607,"compute_apps":list(apps)}

def app(pid=9,owned=False):
    return {"pid":pid,"name":"kwin_wayland" if pid==9 else "python3","used_mib":366,"owned":owned}

def test_desktop_admission_and_restoration(tmp_path):
    a=DesktopSampler(tmp_path/"samples.json",sample_fn=lambda _:row([app()]),identity_fn=identity,uid=1000)
    with a:
        assert a.admitted
    assert a.summary["resource_restored"] and a.summary["protected_baseline"][0]["pid"]==9
    assert a.summary["owned_sampled_single_process_peak_mib"] is None

@pytest.mark.parametrize("apps,free,reason",[
    ([app(7)],30131,"competing_or_unknown_gpu_process"),([app()],23000,"gpu_capacity")])
def test_rejected_entry_still_emits_evidence(tmp_path,apps,free,reason):
    a=DesktopSampler(tmp_path/"samples.json",sample_fn=lambda _:row(apps,free),identity_fn=identity,uid=1000)
    with pytest.raises(ValueError,match=reason):
        with a:pytest.fail("must not start")
    assert (tmp_path/"samples.json").is_file() and not a.summary["admitted"]
    assert not a.summary["owned_workload_started"]

def test_baseline_drift_unknown_and_owned_leak():
    first=classify(row([app()]),identity_fn=identity,uid=1000)
    b=baseline_of(first)
    final=classify(row([app(),app(7,True)]),b,identity_fn=identity,uid=1000)
    assert not restoration(first,final,b,True,False)["resource_restored"]
    final=classify(row([app(),app(7)]),b,identity_fn=identity,uid=1000)
    assert restoration(first,final,b,True,True)["unknown_compute_present"]
    def restarted(pid):return {**identity(pid),"start_ticks":124}
    final=classify(row([app()]),b,identity_fn=restarted,uid=1000)
    assert not restoration(first,final,b,False,True)["baseline_preserved"]
    assert not restoration(first,None,b,True,True)["resource_restored"]

def test_release_exact_two_profiles():
    c=c6_contract();f=json.loads(FIXTURE.read_text());code="a"*40
    arms={}
    for p in c["profiles"]:
        plan=make_plan(f,c,code,p["id"])
        assert len(plan["work"])==24
        for w in plan["work"]:
            old=next(x for x in f["plan"]["work"] if x["id"]==w["id"].removeprefix(p["id"]+"-"))
            assert request_for(plan,w)==request_for(f["plan"],old)
        arms[p["id"]]={"plan_sha256":digest(plan),"admission_sha256":digest(admission_for(plan)),"work":24}
    assert len(arms)==2
    r={"schema":"nemovox-issue59-c6-release/v1","code_sha":code,"contract_sha256":digest(c),"arms":arms}
    assert set(verify_release(r,digest(r),f,c,code))==set(arms)
    with pytest.raises(ValueError,match="external_release_digest"):
        verify_release(r,"b"*64,f,c,code)

def test_roster_is_metadata_only_and_pair_disjoint():
    rows=[]
    for split in ("dev","test"):
        for i in range(3):
            for turn in range(10):
                rows.append({"version":"1.0","language":"fr","split":split,
                    "session":split+str(i),"pair":split+str(i),"speaker":split+str(i),
                    "turn":turn,"audio_crc":len(rows),"audio_bytes":100,"layers":{},
                    "identity_documented":True,"complete_layers":True})
    assert audit_registry(rows)["cross_split_identity_conflicts"]==0
    r=select(rows)
    assert r==select(list(reversed(rows)))
    fr=[x for x in r if x["language"]=="fr"]
    assert all(x["target_coverage_met"] and len(x["chunks"])==21 for x in fr)
    class NoRead:
        def read(self,n):pytest.fail("test text opened")
    assert dev_packet(NoRead(),[fr[1]],"1.0")==[]
    assert decode_layer("test".encode("utf-16-le"))=="test"
    rows[-1]["pair"]=rows[0]["pair"]
    assert audit_registry(rows)["cross_split_identity_conflicts"]==1


def test_partial_registry_retains_incomplete_records_and_never_selects(tmp_path):
    import zipfile
    from scripts.capability_c6_corpus import registry, doc_member
    p=tmp_path/"fixture.zip"
    with zipfile.ZipFile(p,"w") as z:
        z.writestr("dev/FR/a.T0.FR.wav",b"fake audio")
        z.writestr("dev/FR/a.T1.FR.snt",b"not opened")
        z.writestr("dev/FR/a.T2.FR.snt",b"not opened")
        z.writestr("test/FR/corpus.txt",b"not opened")
        z.writestr("README.txt",b"format")
    m={"version":"1.0","authority_sha256":"a"*64,"authority_note":"fixture",
       "t0_regex":r"(?P<stem>(?P<split>dev|test)/(?P<lang>FR)/[^.]+)\.T0\.FR\.wav",
       "suffixes":{"T1":".T1.{lang}.snt","T2":".T2.{lang}.snt","T3":".T3.{target}.snt"},
       "split_values":{"dev":"dev","test":"test"},"language_values":{"FR":"fr"},"pair_scope":"unverified"}
    with zipfile.ZipFile(p) as z:
        assert not doc_member(z.getinfo("test/FR/corpus.txt"))
        assert doc_member(z.getinfo("README.txt"))
        rows,gaps=registry(z,m,"1.0",{"a"*64})
    assert len(rows)==1 and not rows[0]["identity_documented"] and not rows[0]["complete_layers"]
    assert gaps["missing_or_oversize_T3"]==1
    assert all(not x["chunks"] for x in select(rows))

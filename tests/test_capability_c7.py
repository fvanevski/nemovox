import errno
import json
import stat
from pathlib import Path
import pytest
from scripts.capability_c7_runtime import classify,corroborated,C7Sampler,DESKTOP_EXE,CAP_SYS_NICE
from scripts.capability_c7_corpus import lines,select,request,reference_metrics,eligible
from scripts.capability_c7 import provisional_plan,execute_provisional,native_config
from scripts.capability_c7_runtime import c7_contract

def evidence():
    return {"readlink_errno":errno.EACCES,"proc_exe_uid":0,"uids":[1000]*4,"caller_uid":1000,
            "name":"kwin_wayland","argv0":DESKTOP_EXE,"cap_prm":CAP_SYS_NICE,"cap_eff":CAP_SYS_NICE,
            "file_uid":0,"file_mode":stat.S_IFREG|0o755,"file_caps":DESKTOP_EXE+" cap_sys_nice=ep"}

def identity(pid):
    return {"pid":pid,"start_ticks":42,"uid":1000,"mode":"operator_authorized_corroboration",
            "exe":None,"exe_verified":False,"evidence":evidence(),"candidate_file_identity":[1,2,3,4]}

def sample(owner):
    return {"monotonic_s":1.0,"device_used_mib":1996,"device_free_mib":30131,"device_total_mib":32607,
            "compute_apps":[{"pid":9,"name":"kwin_wayland","used_mib":366,"owned":False}]}

def test_corroborated_desktop_and_live_binding(tmp_path):
    assert corroborated(evidence())
    for bad in [{"cap_eff":0},{"argv0":"/usr/bin/python"},{"file_uid":1000},{"readlink_errno":errno.ENOENT},
                {"uids":[1000,0,0,0]},{"file_mode":stat.S_IFREG|0o777}]:
        assert not corroborated({**evidence(),**bad})
    s=C7Sampler(tmp_path/"pre.json",sample_fn=sample,identity_fn=identity,uid=1000)
    with s:assert s.admitted
    assert s.summary["resource_restored"] and s.baseline[9]["exe_verified"] is False
    s2=C7Sampler(tmp_path/"live.json",sample_fn=sample,identity_fn=lambda pid:{**identity(pid),"start_ticks":43},
                 uid=1000,expected=s.baseline)
    with pytest.raises(ValueError,match="protected_instance_changed_since_preflight"):
        with s2:pytest.fail("must not run")
    assert (tmp_path/"live.json").exists() and not s2.admitted

def test_no_name_only_or_unknown_competing_admission(tmp_path):
    x=classify(sample(None),identity_fn=lambda pid:None,uid=1000)
    assert x["compute_apps"][0]["classification"]=="unknown"
    s=C7Sampler(tmp_path/"rejected.json",sample_fn=sample,identity_fn=lambda pid:None,uid=1000)
    with pytest.raises(ValueError,match="competing_or_unknown"):
        with s:pytest.fail("must not run")
    assert (tmp_path/"rejected.json").exists() and not s.started

def test_layer_association_and_test_barrier():
    assert lines("bonjour\r\nmon ami".encode("utf-16-le"))==["bonjour","mon ami"]
    with pytest.raises(ValueError,match="annotation_tag"):lines("<UNSURE/>".encode("utf-16-le"))
    class NeverRead:
        def read(self,*args):pytest.fail("test member opened")
    with pytest.raises(ValueError,match="test_content_forbidden"):eligible(NeverRead(),{"split":"test"})

def test_selection_deterministic_duplicate_and_reference_not_in_request():
    records=[{"id":str(i),"direction":"fr-en","source":"mot "*i+"fin","reference":"private reference",
              "audio_key":[i,100]} for i in range(1,80)]
    records.append({**records[0],"id":"duplicate"})
    a,d,n=select(records);b,_,_=select(list(reversed(records)))
    assert a==b and len(a)==40 and n==79 and d["duplicate_normalized_source"]==1
    assert "private reference" not in json.dumps(request(a[0]))
    assert reference_metrics("Hello world","hello world")=={"token_multiset_f1":1.0,"character_ngram_multiset_f1":1.0}

def test_provisional_attempt_is_not_replayed(tmp_path):
    cfg=native_config("c7-hy-native-dev",c7_contract())
    cohort={"records":[{"id":"x","direction":"fr-en","source":"bonjour","reference":"hello"}]}
    plan=provisional_plan(cohort,cfg,"a"*40,"b"*64)
    class Fail:
        identity=cfg["identity"];settings=cfg["settings"]
        def execute(self,batch):raise RuntimeError("private content")
    assert execute_provisional(plan,Fail(),tmp_path)==2
    result=json.loads((tmp_path/"receipts.json").read_text())
    assert result["work"][0]["state"]=="not_returned"
    with pytest.raises(ValueError,match="provisional_attempt_exists"):
        execute_provisional(plan,Fail(),tmp_path)


def test_operational_projection_reports_missing_and_never_sums_batch(tmp_path):
    from scripts.capability_c7 import operational_projection
    rows=[{"state":"succeeded","receipt":{"metrics":{"input_tokens":n,"output_tokens":None},
           "observed":{"batch_load_s":8.0,"batch_wall_s":12.0,"native_request":{"private":"do not export"}}}}
          for n in (10,20)]
    rows.append({"state":"not_returned","receipt":None})
    result=operational_projection(rows)
    assert result["receipt_count"]==2
    assert result["per_request_metrics"]["input_tokens"]["total"]==30
    assert result["per_request_metrics"]["output_tokens"]["total"] is None
    assert result["per_request_metrics"]["output_tokens"]["missing"]==2
    assert result["batch_metrics"]["batch_load_s"]=={"value":8.0,"reported":2,"consistent":True}
    assert "do not export" not in json.dumps(result)

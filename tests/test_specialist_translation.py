"""CPU invariants for the selected MT path; no real model, systemd or GPU."""
from copy import deepcopy
import json
from types import SimpleNamespace
import pytest

from nvidia_transcribe import specialist_translation as st
from nvidia_transcribe import owned_model_unit as owned
from nvidia_transcribe.model_resources import load_model_resources, ResourceConfigError
from nvidia_transcribe.refinement import GlossaryConfig
from nvidia_transcribe.translation import TranslationConfig, translate_utterances
from nvidia_transcribe.selected_models import digest
from nvidia_transcribe.cli import build_parser

def row(i, text, *, speaker="S01"):
    return {"id":f"e{i}","source_text":text,"speaker_id":speaker,
            "source_start":i*2.0,"source_end":i*2.0+1.0,
            "source_unit_ids":[f"u{i}"],"occurrence_span_ids":[f"o{i}"],
            "recognized_turn_ids":[f"t{i}"],
            "timestamp_provenance":{"backend":"moss_events","native_event_index":i}}

def resources():
    registry=load_model_resources(environ={})
    return {r:registry.resolve(r) for r in ("primary_translation","fallback_translation","translation_review")}

from specialist_fakes import native_row, batch

def fake_worker(monkeypatch, failures=(), fallback_fails=False):
    calls=[]
    def run(resource,items,lifecycle):
        a=resource.adapter
        calls.append((a,[i["id"] for i in items]))
        rows=[native_row(a,i,"length" if (a=="hy_mt3_worker" and i["id"] in failures)
                         or (a=="plamo_worker" and fallback_fails) else "succeeded") for i in items]
        return rows,{**batch(a),"row_sha256_by_id":{r["id"]:st.digest(r) for r in rows}}
    monkeypatch.setattr(st,"run_mt",run)
    return calls

def translate(rows,path,**kw):
    return translate_utterances(rows,source_language=kw.pop("language","fr"),
            config=TranslationConfig(backend="specialist",connected_hypotheses=kw.pop("connected",False)),
            glossary=GlossaryConfig(),specialist_resources=resources(),lifecycle=object(),
            checkpoint_path=path,**kw)

def test_primary_fallback_resume_and_offline_receipt_lineage(tmp_path,monkeypatch):
    src=[row(1,"Bonjour."),row(2,"Merci."),row(3,"Au revoir.")]
    original=deepcopy(src)
    path=tmp_path/"cache.json";calls=fake_worker(monkeypatch,{"e2","e3"})
    out,summary=translate(src,path)
    assert src==original
    assert calls==[("hy_mt3_worker",["e1","e2","e3"]),("plamo_worker",["e2","e3"])]
    assert [r["translation_status"] for r in out]==["translated","translated_fallback","translated_fallback"]
    assert summary["fallback_occurrences"]==2
    assert [len(r["mt_receipt"]["attempts"]) for r in out]==[1,2,2]
    for before,after in zip(src,out,strict=True):
        assert st.source_binding(before)==st.source_binding(after)
    st.validate_translated_rows(out,summary)
    calls.clear();again,reused=translate(src,path)
    assert calls==[] and again==out and reused["cache_hits"]==3
    assert reused["retained_batch_receipts"]==summary["retained_batch_receipts"]
    st.validate_translated_rows(again,reused)
    forged=deepcopy(again);forged[1]["machine_translated_text"]="different"
    with pytest.raises(ValueError,match="machine_translation"):st.validate_translated_rows(forged,reused)
    forged=deepcopy(again);forged[0]["speaker_id"]="S99"
    with pytest.raises(ValueError,match="checkpoint_request"):st.validate_translated_rows(forged,reused)

def test_no_silent_replay_of_terminal_fallback(tmp_path,monkeypatch):
    calls=fake_worker(monkeypatch,{"e1"},True);p=tmp_path/"cache"
    for _ in range(2):
        with pytest.raises(RuntimeError,match="incomplete"):translate([row(1,"Bonjour")],p)
    assert calls==[("hy_mt3_worker",["e1"]),("plamo_worker",["e1"])]
    stored=json.loads(p.read_text())
    assert len(next(iter(stored["items"].values()))["attempts"])==2

def test_runtime_failure_never_routes_to_fallback(tmp_path,monkeypatch):
    calls=[]
    def fail(resource,items,lifecycle):
        calls.append(resource.adapter)
        raise RuntimeError("release uncertain")
    monkeypatch.setattr(st,"run_mt",fail)
    with pytest.raises(RuntimeError,match="release uncertain"):translate([row(1,"Bonjour")],tmp_path/"cache")
    assert calls==["hy_mt3_worker"]

def test_language_boundary_and_english_bypass(tmp_path,monkeypatch):
    calls=fake_worker(monkeypatch)
    with pytest.raises(ValueError,match="admitted only"):translate([row(1,"Bonjour")],tmp_path/"cache",language="ko")
    out,summary=translate_utterances([row(1,"Hello.")],source_language="en",
                config=TranslationConfig(backend="specialist"))
    assert out[0]["translated_text"]=="Hello." and summary["status"]=="bypassed_same_language"
    assert calls==[]

def test_unqualified_optional_connected_failure_does_not_load_fallback(tmp_path,monkeypatch):
    a=row(1,"Je veux");b=row(2,"partir.");b["source_start"]=3.1;b["source_end"]=4.0
    from nvidia_transcribe.connected_units import request_record
    joint=request_record([a,b],[])["candidate_id"]
    calls=fake_worker(monkeypatch,{joint})
    out,summary=translate([a,b],tmp_path/"cache",connected=True)
    assert len(calls)==1 and calls[0][1]==["e1","e2",joint]
    assert summary["connected_candidates_unavailable"]==1
    assert all("translation_unit_candidate" not in r for r in out)

def test_connected_receipt_binds_joint_and_constituents(tmp_path,monkeypatch):
    a=row(1,"Je veux");b=row(2,"partir.");b["source_start"]=3.1;b["source_end"]=4.0
    fake_worker(monkeypatch)
    out,summary=translate([a,b],tmp_path/"cache",connected=True)
    assert summary["connected_candidate_count"]==1
    assert out[0]["translation_unit_candidate"]==out[1]["translation_unit_candidate"]
    st.validate_translated_rows(out,summary)

def test_native_finish_and_model_identity_fail_closed():
    item={"id":"x","request":st.make_request("x","bonjour","fr-en",[])}
    row=native_row("hy_mt3_worker",item,"length");row["state"]="succeeded"
    with pytest.raises(ValueError,match="finish_binding"):st.validate_native_row("hy_mt3_worker",item,row)
    row=native_row("plamo_worker",item,"succeeded");row["native_request_sha256"]="0"*64
    with pytest.raises(ValueError,match="row_identity"):st.validate_native_row("plamo_worker",item,row)

def test_registry_default_and_no_legacy_substitution(tmp_path):
    reg=load_model_resources(environ={})
    assert build_parser().parse_args(["generate-subtitles","--output-dir","out"]).translator=="specialist"
    assert reg.resolve("primary_translation").adapter=="hy_mt3_worker"
    assert reg.resolve("fallback_translation").adapter=="plamo_worker"
    assert reg.resolve("translation_review").adapter=="ninfer_qwen4"
    p=tmp_path/"bad.json";p.write_text(json.dumps({"version":1,"roles":{"primary_translation":"riva_local"}}))
    with pytest.raises(ResourceConfigError):load_model_resources(p,environ={})
    with pytest.raises(ResourceConfigError):reg.resolve("translation_review",endpoint="http://elsewhere/v1")

def test_owned_unit_cannot_release_unknown_invocation(monkeypatch,tmp_path):
    unit=owned.OwnedUnit(tmp_path,"hy",["/bin/true"],tmp_path)
    unit.submitted=True
    monkeypatch.setattr(owned,"unit_state",lambda name:{"LoadState":"not-found"})
    with pytest.raises(ValueError,match="release_identity"):unit.release()

def test_owned_unit_rejects_changed_invocation_and_external_listener(tmp_path,monkeypatch):
    unit=owned.OwnedUnit(tmp_path,"qwen4",["/bin/true"],tmp_path)
    unit.invocation="old"
    monkeypatch.setattr(owned,"unit_argv",lambda name:["/bin/true"])
    state={"LoadState":"loaded","Transient":"yes","Description":unit.description,
           "KillMode":"control-group","InvocationID":"new","ActiveState":"active"}
    with pytest.raises(ValueError,match="invocation_changed"):unit.owned(state)
    with pytest.raises(ValueError,match="listener_not_owned"):
        owned.verify_listeners(["LISTEN 0 12 127.0.0.1:8001 0.0.0.0:* users:((\"x\",pid=99,fd=1))"],8001,lambda p:False)


def test_qwen4_binding_does_not_require_installed_assets_or_pin_revision(tmp_path):
    registry = load_model_resources(environ={})
    review = registry.resolve("translation_review")
    primary = registry.resolve("primary_translation")
    config = tmp_path / "resources.json"
    config.write_text(json.dumps({"version":1,"resources":{"qwen4_local":{
        "engine_path":str(tmp_path/"ninfer-serve"),
        "runtime_config_path":str(tmp_path/"qwen4.toml"),
        "runtime_cwd":str(tmp_path),
        "checkpoint_path":str(tmp_path/"qwen4.ninfer")}}}))
    changed = load_model_resources(config,environ={})
    assert review.fingerprint() != changed.resolve("translation_review").fingerprint()
    assert primary.fingerprint() == changed.resolve("primary_translation").fingerprint()
    # Config resolution and offline work do not hash or require live Qwen4.
    assert changed.public_bindings()["translation_review"]["adapter"] == "ninfer_qwen4"
    with pytest.raises(ResourceConfigError,match="unavailable"):
        changed.resolve("translation_review",require_local_paths=True)


@pytest.mark.parametrize("failure", [False, True])
def test_selected_mt_lease_spans_worker_and_cleanup(tmp_path, monkeypatch, failure):
    """The actual selected runtime owns the worker and releases on failure."""
    from contextlib import contextmanager
    from nvidia_transcribe import specialist_runtime as runtime
    from nvidia_transcribe.resource_lifecycle import ResourceLifecycleError

    events = []
    root = tmp_path / "scratch"
    root.mkdir(mode=0o700)
    class Lifecycle:
        selected_journal = None
        @contextmanager
        def worker(self, *, resource_name, min_free_vram_mb):
            assert resource_name == "hy_mt3_local"
            assert min_free_vram_mb == runtime.MIN_MT_FREE_MIB
            events.append("lease_enter")
            try:
                yield
            finally:
                events.append("lease_exit")

    class Sampler:
        before = {}
        def __init__(self, minimum): events.append("sampler")
        def start(self, unit): events.append("sample_start")
        def check(self): pass

    class Unit:
        def __init__(self, *args, **kwargs): events.append("unit")
        def start(self): events.append("start")
        def wait_worker(self, *, guard):
            events.append("wait")
            raise RuntimeError("worker failure" if failure else "synthetic terminal")
    monkeypatch.setattr(runtime, "scratch", lambda kind: root)
    monkeypatch.setattr(runtime, "SampledGPU", Sampler)
    monkeypatch.setattr(runtime, "OwnedUnit", Unit)
    monkeypatch.setattr(runtime, "_worker_argv", lambda *args: ["synthetic"])
    monkeypatch.setattr(runtime, "_cleanup", lambda *args: events.append("release"))
    resource = resources()["primary_translation"]
    with pytest.raises(RuntimeError, match="Selected MT worker failed"):
        runtime.run_mt(resource, [{"id": "u", "request": st.make_request("u", "Bonjour", "fr-en", [])}], Lifecycle())
    assert events == ["lease_enter", "sampler", "unit", "start", "sample_start", "wait", "release", "lease_exit"]


def test_selected_mt_rejected_lease_prevents_unit_creation(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from nvidia_transcribe import specialist_runtime as runtime
    from nvidia_transcribe.resource_lifecycle import ResourceLifecycleError
    root = tmp_path / "scratch"
    root.mkdir(mode=0o700)
    class Lifecycle:
        @contextmanager
        def worker(self, **kwargs):
            raise ResourceLifecycleError("resource_lease_timeout")
            yield
    monkeypatch.setattr(runtime, "scratch", lambda kind: root)
    monkeypatch.setattr(runtime, "SampledGPU", lambda *args: pytest.fail("Sampler before admission"))
    monkeypatch.setattr(runtime, "OwnedUnit", lambda *args, **kwargs: pytest.fail("Unit before admission"))
    with pytest.raises(ResourceLifecycleError) as err:
        runtime.run_mt(resources()["primary_translation"],
            [{"id": "u", "request": st.make_request("u", "Bonjour", "fr-en", [])}], Lifecycle())
    assert err.value.status == "resource_lease_timeout"

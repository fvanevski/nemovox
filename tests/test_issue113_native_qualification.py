"""Deterministic qualification producer controls; never acquires a model."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import time

import pytest

PATH = Path(__file__).resolve().parents[1]/".handoff/issue-113/native_qualification.py"
spec = importlib.util.spec_from_file_location("native_qualification", PATH)
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)


def item(uid, text):
    return {"id":uid, "request":{"task":"direct", "direction":"zh-en",
                                "owners":[{"id":uid, "source":text}]}}


def resource(adapter):
    return SimpleNamespace(adapter=adapter, name=q.NATIVE[adapter][0])


def test_exact_prospective_population_and_budget():
    assert len(q.control_sources()) == len(set(q.control_sources())) == 24
    n = sum(q.CASE_COUNTS.values())
    assert n == q.BUDGET["primary"] == q.BUDGET["fallback"] == 557
    assert n*2 == q.BUDGET["requests"]
    assert n*2*2048 == q.BUDGET["generation_context_tokens"]
    assert n*(128+256) == q.BUDGET["generated_tokens"]
    for n in (24,211,322):
        ids = q.sample_indices(n)
        assert len(ids) == len(set(ids)) == 24
        assert all(0 <= i < n for i in ids)


def test_native_guard_rejects_unregistered_and_replay(tmp_path):
    g=q.Guard({"a":"甲", "b":"乙"}, time.monotonic()+600, tmp_path)
    hy=resource("hy_mt3_worker")
    pl=resource("plamo_worker")
    with pytest.raises(RuntimeError, match="fallback_not_exact"):
        g.reserve(pl,[item("a","甲")])
    with pytest.raises(RuntimeError, match="unapproved_request"):
        g.reserve(hy,[item("a","错"),item("b","乙")])
    with pytest.raises(RuntimeError, match="primary_population"):
        g.reserve(hy,[item("a","甲")])
    assert g.reserve(hy,[item("a","甲"),item("b","乙")])==0
    assert q.read(tmp_path/"batch-0-intent.json")["reserved_generation_context_tokens"]==4096
    with pytest.raises(RuntimeError, match="unknown_or_active"):
        g.reserve(pl,[item("a","甲")])
    # Only simulate a settled primary state; no generation in this test.
    g.in_flight=None
    g.primary_complete=True
    g.failed={"b"}
    with pytest.raises(RuntimeError, match="fallback_not_exact"):
        g.reserve(pl,[item("a","甲")])
    assert g.reserve(pl,[item("b","乙")])==1
    assert q.read(tmp_path/"batch-1-intent.json")["reserved_generated_tokens"]==256


def test_deadline_prevents_intent(tmp_path):
    g=q.Guard({"a":"甲"}, time.monotonic()+1, tmp_path)
    with pytest.raises(RuntimeError, match="campaign_deadline"):
        g.reserve(resource("hy_mt3_worker"),[item("a","甲")])
    assert not list(tmp_path.iterdir())


def test_natural_key_binding_and_complete_denominator():
    import hashlib
    prepared={}
    cases={}
    for case in ("retained-family-03","retained-family-29"):
        owners=[{"id":str(i),"source_text":"甲"} for i in range(q.CASE_COUNTS[case])]
        prepared[case]=(None,None,None,owners)
        cases[case]=[{"index":i,"owner_id":str(i),"source_sha256":hashlib.sha256("甲".encode()).hexdigest(),
                      "assessment":"assessable","material_propositions":["a material fact"],"ambiguity":""}
                     for i in q.sample_indices(len(owners))]
    doc={"schema":"nemovox-113-source-first-keys/v1",
         "provenance":"private_source_only_before_native_output","cases":cases}
    assert q.validate_natural_keys(doc,prepared)
    cases["retained-family-03"][0]["owner_id"]="wrong"
    with pytest.raises(RuntimeError,match="natural_key_binding"):
        q.validate_natural_keys(doc,prepared)


def test_actual_control_fixture_guard_and_physical_delivery(tmp_path, monkeypatch):
    from nvidia_transcribe import subtitle_pipeline as pipeline
    from nvidia_transcribe.translation_review import TranslationReviewConfig
    from specialist_fakes import install_mt, resources

    media=q.make_controls(tmp_path)
    receipt, owners=q.observe(media,1)
    assert [r["source_text"] for r in owners]==q.control_sources()
    calls=install_mt(monkeypatch,{r["id"]:f"Control cue number {i+1}."
                                  for i,r in enumerate(owners)})
    guard_root=tmp_path/"guard"
    guard_root.mkdir()
    guard=q.Guard({r["id"]:r["source_text"] for r in owners},
                  time.monotonic()+600, guard_root)
    out=tmp_path/"output"
    cfg=pipeline.SubtitlePipelineConfig(source_language="zh",source_route="subtitle",
          subtitle_stream_index=1, translation_review=TranslationReviewConfig(profile="off"))
    with q.enforce(guard):
        pipeline.generate_subtitles(media,output_dir=out,config=cfg,
             lifecycle=SimpleNamespace(selected_stages=[]),lifecycle_resources=resources())
    assert len(calls)==1 and len(calls[0])==24
    assert guard.primary_complete and not guard.failed and guard.in_flight is None
    native=q.read(guard_root/"batch-0-settled.json")
    assert native["attempts"]==24 and native["generated_tokens"]==96
    private=tmp_path/"private"
    private.mkdir()
    report=q.summarize_output(out,{"receipt_sha256":receipt["sha256"]},owners,private)
    assert report["owners"]==24
    assert set(report["physical_events_reconciled"])=={"srt","ass"}
    assert all(v["event_count"]==24 for v in report["physical_events_reconciled"].values())
    assert q.offline(out,guard_root,report["contract_sha256"])["model_attempts"]==0
    assert len(calls)==1


def test_private_pack_bounded_allowlist(tmp_path):
    import tarfile
    root=tmp_path/"campaign"
    root.mkdir(mode=0o700)
    (root/"public").mkdir(mode=0o700)
    private=root/"private"
    private.mkdir(mode=0o700)
    case=private/"controls"
    case.mkdir(mode=0o700)
    member=case/"source-first.json"
    q.write(member,{"case":"controls"})
    member.chmod(0o600)
    secret=private/"never-include.txt"
    secret.write_text("not an allowed member")
    assert q.pack(root)==0
    with tarfile.open(root/"central-review.tar.gz") as tar:
        assert set(tar.getnames())=={"controls/source-first.json","manifest.json"}
    report=q.read(root/"public/private-packet.json")
    assert report["archive_sha256"]==q.sha(root/"central-review.tar.gz")

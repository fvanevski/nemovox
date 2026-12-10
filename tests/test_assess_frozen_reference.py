"""Reference evaluation regression: authority, exact allocation, blinding and scoring."""
import ast
import base64
import http.client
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


def retained_judgement(root, prepared, spec, producer, *, ctx=None, process=None,
                       abort=None, abort_index=0):
    """Write authored synthetic historical artifacts, never execute inference.

    This fixture supplies independently expected terminal/aborted records.
    Request reconstruction uses the historical wire contract; replay must
    authenticate the stored bytes and recover the exact labels/dispositions.
    """
    root.mkdir(mode=0o700)
    schedule = list(enumerate(a.schedule([prepared])))
    labels, failures = {}, {}
    if ctx is not None:
        recovery = ctx["control_recovery"]
        labels = deepcopy(recovery["labels"])
        if recovery["status"] == "RECOVERED_PASS":
            schedule = schedule[1:]
        elif recovery["status"] == "RECOVERED_FAIL":
            schedule = []
            failures["controls"] = "RECOVERED_CONTROL_NOT_PASSED"

    observed = 0
    def observation(phase, *, listing_drift=False, process_drift=False):
        nonlocal observed
        observed += 1
        raw = listing(spec, observed, root="other" if listing_drift else "fixed")
        if process is not None:
            qc.write_new(root / (phase + ".model-observation.json"), {
                "phase": phase, "status": 200,
                "raw_base64": base64.b64encode(raw).decode("ascii"),
                "raw_sha256": a.hash_bytes(raw), "process_before": process})
            qc.write_new(root / (phase + ".process-after.json"),
                         {**process, "start_ticks": "different"} if process_drift else process)
            return cont.stable_listing(spec, 200, raw)
        return digest(a.model_descriptor(spec, 200, raw))

    model_identity = observation("initial") if schedule else None
    binding = {"spec": spec, "model_listing_sha256": model_identity,
               "prepared_sha256": [digest(prepared)], "prompt_sha256": digest(a.JUDGE_PROMPT),
               "producer": producer}
    if ctx is not None:
        binding["continuation"] = ctx
    qc.write_new(root / "judge-binding.json", binding)
    receipts, aborted = [], None
    for i, (name, questions) in schedule:
        stem = f"{i:02d}-{name}"
        req = a.request_for(spec, questions)
        request_sha = a.hash_bytes(a.wire_json(req))
        failing = abort if i == abort_index else None
        if failing != "pre":
            observation("pre-" + name)
            qc.write_new(root / (stem + ".intent.json"), req)
        raw = None
        grades = control_labels() if name == "controls" else {
            key: {"attribution": "attributable",
                  "grades": {v["id"]: "adequate" for v in q["alternatives"]}}
            for key, q in questions.items()}
        if failing not in ("pre", "unknown"):
            reply = response(grades)
            reply.update(id=str(i + 1), model=spec["model_id"], usage={"total_tokens": 20})
            raw = a.wire_json(reply)
            (root / (stem + ".response.raw")).write_bytes(raw)
            observation("post-" + name, listing_drift=failing == "listing",
                        process_drift=failing == "process")
        if failing:
            status = ("PRE_REQUEST_BINDING_BLOCKED" if failing == "pre"
                      else "UNVERIFIED_ATTEMPT_NO_REPLAY")
            aborted = {"name": name, "request_sha256": request_sha, "status": status,
                       "error_sha256": digest("authored fixture: " + failing),
                       "response_sha256": a.hash_bytes(raw) if raw is not None else None}
            qc.write_new(root / "aborted-attempt.json", aborted)
            failures[name] = status
            break
        receipt = {"name": name, "request_sha256": request_sha,
                   "response_sha256": a.hash_bytes(raw), "response_id": str(i + 1),
                   "finish_reason": "stop", "wall_s": 1.0, "usage": {"total_tokens": 20},
                   "http_status": 200, "model_listing_sha256": model_identity}
        qc.write_new(root / (stem + ".receipt.json"), receipt)
        receipts.append(receipt)
        labels.update(grades)

    result = {"schema": a.SCHEMA, "binding_sha256": digest(binding), "labels": labels,
              "receipts": receipts, "failures": failures, "aborted": aborted,
              "controls_pass": a.controls_pass(labels)}
    qc.write_new(root / "judgement.json", result)
    return result


def forbid_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Historical replay attempted live HTTP")
    monkeypatch.setattr(http.client, "HTTPConnection", forbidden)


def test_judge_control_and_offline_replay(tmp_path, monkeypatch):
    spec, evidence = spec_fixture()
    p = a.prepare_cases(fixture(), refs(), qc.calibration(None), "a"*64)
    root = tmp_path / "run"
    producer = {"commit": "a"*40, "tree": "b"*40}
    forbid_network(monkeypatch)
    result = retained_judgement(root, p, spec, producer)
    assert result["controls_pass"] and len(result["receipts"]) == 5
    assert result["aborted"] is None
    assert a.replay_judge([p], spec, evidence, root, producer) == result
    p2 = deepcopy(p)
    p2["questions"][next(iter(p2["questions"]))]["alternatives"][0]["allocation"] = ["tampered"]
    with pytest.raises(ValueError, match="binding"):
        a.replay_judge([p2], spec, evidence, root, producer)
    path = root / "00-controls.response.raw"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="receipt mismatch"):
        a.replay_judge([p], spec, evidence, root, producer)


@pytest.mark.parametrize("abort_index", [0, 1])
def test_unknown_attempt_preserves_prior_and_does_not_retry(tmp_path, monkeypatch, abort_index):
    spec, evidence = spec_fixture()
    p = a.prepare_cases(fixture(), refs(), qc.calibration(None), "a"*64)
    root = tmp_path / "run"
    producer = {"commit": "a"*40, "tree": "b"*40}
    forbid_network(monkeypatch)
    result = retained_judgement(root, p, spec, producer, abort="unknown",
                                abort_index=abort_index)
    assert len(result["receipts"]) == abort_index
    assert result["controls_pass"] == bool(abort_index)
    assert result["aborted"]["status"] == "UNVERIFIED_ATTEMPT_NO_REPLAY"
    assert a.replay_judge([p], spec, evidence, root, producer) == result
    qc.write_new(root / "99-extra.intent.json", {})
    with pytest.raises(ValueError, match="Missing/extra/unresolved judge attempt"):
        a.replay_judge([p], spec, evidence, root, producer)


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


def test_pre_request_binding_drift_stops_without_post(tmp_path, monkeypatch):
    spec, evidence = spec_fixture()
    p = a.prepare_cases(fixture(), refs(), qc.calibration(None), "a"*64)
    root = tmp_path / "run"
    producer = {"commit": "a"*40, "tree": "b"*40}
    forbid_network(monkeypatch)
    result = retained_judgement(root, p, spec, producer, abort="pre")
    assert result["aborted"]["status"] == "PRE_REQUEST_BINDING_BLOCKED"
    assert not result["receipts"] and not list(root.glob("*.intent.json"))
    assert a.replay_judge([p], spec, evidence, root, producer) == result
    qc.write_new(root / "00-controls.intent.json", a.request_for(spec, a.synthetic_controls()))
    with pytest.raises(ValueError, match="Missing/extra/unresolved judge attempt"):
        a.replay_judge([p], spec, evidence, root, producer)


# Slice 6 continuation regressions. Historical fixture and test contracts
# remain in force; this exercises the successor identity and replay path.
from scripts import continue_frozen_reference as cont


def listing(spec, created=1, **kw):
    return a.wire_json({"data": [{"id": spec["model_id"],
                                 "max_model_len": spec["context_limit"],
                                 "created": created, "owned_by": "ninfer", **kw}]})


def control_labels():
    return {"x1": {"attribution": "attributable", "grades": {
        "k4": "adequate", "k2": "minor_defect", "k8": "critical_defect"}},
        "x2": {"attribution": "attributable", "grades": {
            "k3": "material_defect", "k9": "critical_defect"}}}


def test_ninfer_timestamp_only_normalization():
    spec, _ = spec_fixture()
    first = listing(spec, 1, root="weights", permission=[{"id": "fixed"}])
    later = listing(spec, 2, root="weights", permission=[{"id": "fixed"}])
    assert a.hash_bytes(first) != a.hash_bytes(later)
    assert cont.stable_listing(spec, 200, first) == cont.stable_listing(spec, 200, later)
    assert cont.stable_listing(spec, 200, listing(spec, 2, root="other",
        permission=[{"id": "fixed"}])) != cont.stable_listing(spec, 200, first)
    assert cont.stable_listing(spec, 200, listing(spec, 2, root="weights",
        permission=[{"id": "other"}])) != cont.stable_listing(spec, 200, first)
    larger = {**spec, "context_limit": spec["context_limit"] + 1}
    assert cont.stable_listing(spec, 200, listing(larger)) != cont.stable_listing(spec, 200, listing(spec))
    with pytest.raises(ValueError, match="context"):
        cont.stable_listing(larger, 200, listing(spec))
    with pytest.raises(ValueError, match="not served"):
        cont.stable_listing(spec, 200, listing({**spec, "model_id": "other"}))
    for invalid in (True, -1, "now", None):
        with pytest.raises(ValueError, match="created"):
            cont.stable_listing(spec, 200, listing(spec, invalid))
    with pytest.raises(ValueError, match="listing"):
        cont.stable_listing(spec, 200, b'{"data":[null]}')


def test_historical_control_recovery_pass_fail_and_missing(monkeypatch):
    spec, _ = spec_fixture()
    before, after = listing(spec, 1), listing(spec, 2)
    prior = digest(a.model_descriptor(spec, 200, before))
    labels = control_labels()
    response_doc = response(labels)
    response_doc.update(id="retained-control", model=spec["model_id"])
    raw = a.wire_json(response_doc)
    # Use real pinned production length for the fixture, padding outside JSON.
    raw += b" " * (9873 - len(raw))
    monkeypatch.setattr(cont, "OLD_RESPONSE", a.hash_bytes(raw))
    missing = cont.recover_control(spec, None, None, raw, prior)
    assert missing["status"] == "INSUFFICIENT_HISTORICAL_EVIDENCE"
    assert missing["labels"] == {}
    recovered = cont.recover_control(spec, before, after, raw, prior)
    assert recovered["status"] == "RECOVERED_PASS" and recovered["labels"] == labels
    drift = cont.recover_control(spec, before, listing(spec, 2, root="changed"), raw, prior)
    assert drift["status"] == "INSUFFICIENT_HISTORICAL_EVIDENCE"
    with pytest.raises(ValueError, match="original rejection"):
        cont.recover_control(spec, after, before, raw, prior)
    with pytest.raises(ValueError, match="response drift"):
        cont.recover_control(spec, before, after, raw + b" ", prior)
    labels["x1"]["grades"]["k8"] = "adequate"
    response_doc = response(labels)
    response_doc.update(id="retained-control", model=spec["model_id"])
    failed = a.wire_json(response_doc)
    failed += b" " * (9873 - len(failed))
    monkeypatch.setattr(cont, "OLD_RESPONSE", a.hash_bytes(failed))
    negative = cont.recover_control(spec, before, after, failed, prior)
    assert negative["status"] == "RECOVERED_FAIL"
    assert not a.controls_pass(negative["labels"])


def test_historical_witness_uses_exact_retained_bytes(tmp_path):
    raw = b"header\n" + b'{"data":[]}' + b"\ntrailer"
    (tmp_path / "original.log").write_bytes(raw)
    part = b'{"data":[]}'
    receipt = {"path": "original.log", "offset": 7, "length": len(part),
               "source_sha256": a.hash_bytes(raw), "span_sha256": a.hash_bytes(part)}
    assert cont.witness_bytes(tmp_path, receipt) == part
    with pytest.raises(ValueError, match="span drift"):
        cont.witness_bytes(tmp_path, {**receipt, "offset": 6})
    with pytest.raises(ValueError, match="outside"):
        cont.witness_bytes(tmp_path, {**receipt, "path": "../outside"})
    (tmp_path / "original.log").write_bytes(raw + b"changed")
    with pytest.raises(ValueError, match="observation drift"):
        cont.witness_bytes(tmp_path, receipt)


def continuation_fixture(status):
    labels = {} if status == "INSUFFICIENT_HISTORICAL_EVIDENCE" else control_labels()
    if status == "RECOVERED_FAIL":
        labels["x1"]["grades"]["k8"] = "adequate"
    return {"control_recovery": {"status": status, "labels": labels}}


@pytest.mark.parametrize("status,expected", [
    ("RECOVERED_PASS", 4), ("INSUFFICIENT_HISTORICAL_EVIDENCE", 5), ("RECOVERED_FAIL", 0)])
def test_continuation_control_paths_and_offline_replay(tmp_path, monkeypatch, status, expected):
    spec, evidence = spec_fixture()
    prepared = a.prepare_cases(fixture(), refs(), qc.calibration(None), "a"*64)
    ctx = continuation_fixture(status)
    process = {"pid": 123, "port": spec["port"], "start_ticks": "1234"}
    root = tmp_path / "run"
    producer = {"commit": "a"*40, "tree": "b"*40}
    forbid_network(monkeypatch)
    result = retained_judgement(root, prepared, spec, producer, ctx=ctx, process=process)
    assert expected == cont.count_attempts(result)
    assert result["controls_pass"] == (status != "RECOVERED_FAIL")
    assert not result["aborted"]
    if status == "RECOVERED_PASS":
        assert not (root / "00-controls.intent.json").exists()
    if status == "RECOVERED_FAIL":
        assert result["failures"]["controls"] == "RECOVERED_CONTROL_NOT_PASSED"
    session = {"spec": spec, "process": process}
    binding = qc.read(root / "judge-binding.json")
    obs = cont.observations(root, session, result, binding)
    assert len(obs) == (1 + 2 * expected if expected else 0)
    assert a.replay_judge([prepared], spec, evidence, root, producer, continuation=ctx) == result
    if obs:
        path = root / "initial.process-after.json"
        path.write_text(json.dumps({**process, "start_ticks": "other"}))
        with pytest.raises(ValueError, match="process observation"):
            cont.observations(root, session, result, binding)


@pytest.mark.parametrize("boundary", ["listing", "process"])
def test_retained_post_response_drift_preserves_abort(tmp_path, monkeypatch, boundary):
    spec, evidence = spec_fixture()
    prepared = a.prepare_cases(fixture(), refs(), qc.calibration(None), "a"*64)
    ctx = continuation_fixture("INSUFFICIENT_HISTORICAL_EVIDENCE")
    process = {"pid": 123, "port": spec["port"], "start_ticks": "1234"}
    root = tmp_path / "run"
    producer = {"commit": "a"*40, "tree": "b"*40}
    forbid_network(monkeypatch)
    result = retained_judgement(root, prepared, spec, producer, ctx=ctx,
                                process=process, abort=boundary)
    assert not result["receipts"] and not result["controls_pass"]
    assert result["aborted"]["status"] == "UNVERIFIED_ATTEMPT_NO_REPLAY"
    assert result["aborted"]["response_sha256"]
    assert cont.count_attempts(result) == 1
    obs = cont.observations(root, {"spec": spec, "process": process}, result,
                            qc.read(root / "judge-binding.json"))
    assert obs["initial"]["qualified"] and obs["pre-controls"]["qualified"]
    assert not obs["post-controls"]["qualified"]
    assert a.replay_judge([prepared], spec, evidence, root, producer, continuation=ctx) == result
    path = root / "00-controls.response.raw"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Aborted response commitment drift"):
        a.replay_judge([prepared], spec, evidence, root, producer, continuation=ctx)


@pytest.mark.parametrize("module,command,retained", [
    (a, "judge", ("freeze", "prepare", "project")),
    (cont, "run", ("admit", "project")),
])
def test_retired_live_assessor_command_rejected_before_admission(
        module, command, retained, monkeypatch, capsys):
    forbid_network(monkeypatch)
    def forbidden(*args, **kwargs):
        pytest.fail("Retired live command reached source admission")
    monkeypatch.setattr(module, "admit_source", forbidden)
    with pytest.raises(SystemExit) as exc:
        module.main([command])
    assert exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        module.main(["--help"])
    assert exc.value.code == 0
    assert "{" + ",".join(retained) + "}" in capsys.readouterr().out


def test_retired_live_assessor_machinery_absent():
    assert all(not hasattr(a, name) for name in ("run_judge", "http_exchange", "models_identity"))
    assert all(not hasattr(cont, name) for name in ("run", "Observer", "process_snapshot"))


def test_runtime_proof_requires_unchanged_effective_settings(monkeypatch):
    spec, evidence = spec_fixture()
    monkeypatch.setattr(cont, "MODEL_ARTIFACT", spec["model_artifact_sha256"])
    monkeypatch.setattr(cont, "OLD_EVIDENCE", digest(evidence))
    settings = {"model_id": spec["model_id"], "port": spec["port"],
                "context_limit": spec["context_limit"], "model_artifact_sha256": spec["model_artifact_sha256"],
                "backend_identity": "ninfer-test", "quantization": "NVFP4",
                "speculative_decoding": {"draft": 7}, "kv_cache": "k8v4",
                "reasoning_and_generation_settings": {"temperature": 0},
                "effective_launch_options": {"context": spec["context_limit"]}}
    proof = {"backend": "ninfer-serve", "prior_identity_evidence_sha256": digest(evidence),
             "model_artifact_sha256": spec["model_artifact_sha256"], "current_executable_sha256": "a"*64,
             "prior_effective_settings": settings, "current_effective_settings": deepcopy(settings),
             "prior_observations": [{"observation": "prior receipt", "path": "prior.json", "sha256": "b"*64}],
             "current_observations": [{"observation": "current receipt", "path": "current.json", "sha256": "c"*64}]}
    process = {"port": spec["port"], "pid": 123}
    session = cont.make_session(spec, evidence, proof, process)
    assert session["spec"]["model_artifact_sha256"] == spec["model_artifact_sha256"]
    assert session["spec"]["runtime_identity_sha256"] != spec["runtime_identity_sha256"]
    assert session["evidence"]["prior_identity_evidence_sha256"] == digest(evidence)
    bad = deepcopy(proof)
    bad["current_effective_settings"]["kv_cache"] = "different"
    with pytest.raises(ValueError, match="continuity"):
        cont.make_session(spec, evidence, bad, process)


def test_continuation_module_not_imported_by_production():
    for path in (Path(__file__).resolve().parents[1]/"src").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node,ast.ImportFrom):
                assert "continue_frozen_reference" not in (node.module or "")
                assert all(x.name!="continue_frozen_reference" for x in node.names)
            elif isinstance(node,ast.Import):
                assert all("continue_frozen_reference" not in x.name for x in node.names)



def test_runtime_observation_commitments(tmp_path):
    prior = tmp_path / "prior"
    current = tmp_path / "current"
    prior.mkdir()
    current.mkdir()
    (prior / "observed.json").write_bytes(b"prior observation")
    (current / "observed.json").write_bytes(b"current observation")
    proof = {key: [{"path": "observed.json", "observation": key,
                    "sha256": a.hash_bytes((root / "observed.json").read_bytes())}]
             for key, root in (("prior_observations", prior), ("current_observations", current))}
    cont.verify_runtime_observations(proof, prior, current)
    (current / "observed.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="observation identity"):
        cont.verify_runtime_observations(proof, prior, current)

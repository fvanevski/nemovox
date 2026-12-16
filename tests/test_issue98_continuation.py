"""Continuation accounting and frozen scope; no native dispatch."""
import pytest

from nvidia_transcribe.ninfer_messages_client import VerifiedNativeError
from scripts.qualify_issue98 import Ledger, validate_cases


def prior():
    return {"attempts_reserved":5, "visual_reserved":1, "known_work_tokens":69330,
            "unknown_reservation_charge":76971, "elapsed_s":50.966,
            "native_wall_s":23.507, "excluded_media":["old"], "excluded_families":["old-family"]}


def test_verified_failure_distinguishes_terminal_from_unknown_work():
    ledger = Ledger(prior())
    ledger.attempts = 1
    error = VerifiedNativeError({"error_code":"grammar_rejected", "outcome":"verified_error",
        "usage":None, "request_sha256":"a"*64, "session_id":"session",
        "native_request_id":1, "wall_s":5.25})
    assert ledger.record_failure(error, "a"*64, 100)
    r = ledger.report()
    assert r["verified_error_terminals"] == 1
    assert r["successful_terminals"] == 0
    assert r["settled"] == 1
    assert r["unknown_work_attempts"] == 1
    assert r["reserved_without_verified_terminal"] == 0
    assert r["native_wall_s"] == 5.25
    assert r["known_work_tokens"] == 0
    assert r["unknown_reservation_charge"] == 100


def test_unverified_failure_retains_reservation():
    ledger = Ledger(prior())
    ledger.attempts = 1
    assert not ledger.record_failure(RuntimeError("unverified"), "a"*64, 50)
    r = ledger.report()
    assert r["reserved_without_verified_terminal"] == 1
    assert r["unknown_work_attempts"] == 1
    assert r["settled"] == 0
    assert r["unknown_reservation_charge"] == 50


def test_prior_budget_cannot_be_spent_again():
    ledger = Ledger(prior())
    ledger.admit(False, 753699)
    with pytest.raises(ValueError):
        ledger.admit(False, 753700)
    ledger.attempts = 35
    with pytest.raises(ValueError):
        ledger.admit(False, 1)


def test_continuation_requires_novel_distinct_families_and_strata():
    a = {"exposure":"novel_screened", "stratum":"caption_empty",
         "media_sha256":"new", "source_family":"new-family"}
    b = {**a, "media_sha256":"other", "source_family":"other-family",
         "stratum":"caption_positive"}
    validate_cases([a,b], prior())
    for bad in ({**a,"media_sha256":"old"}, {**a,"source_family":"old-family"},
                {**a,"exposure":"exposed"}):
        with pytest.raises(ValueError):
            validate_cases([bad], prior())
    with pytest.raises(ValueError):
        validate_cases([a,{**b,"stratum":"caption_empty"}], prior())


def test_primary_results_persist_before_reasoning_failure(tmp_path, monkeypatch):
    from scripts import qualify_issue98 as q
    from scripts.reference_qc import read
    root = tmp_path / "campaign"
    root.mkdir(mode=0o700)
    calls = []
    def realize(case, directory, arm, registry, plan, ledger, control=None):
        calls.append((case["stratum"], arm))
        rec = {"stage":"supplement", "receipt":{"session_id":"s",
               "native_request_id":1, "uncached_prompt_tokens":10, "output_tokens":5}}
        return {"records":[rec] if arm=="A" else [],
                "report":{q.ep.REPORT_KEY:{"groups":[{}] if case["stratum"]=="caption_empty" and arm=="B" else []}}}
    def fail(*args):
        calls.append(("caption_empty","C"))
        raise RuntimeError("diagnostic failed")
    monkeypatch.setattr(q, "realized", realize)
    monkeypatch.setattr(q, "reasoning_only", fail)
    cases = [{"exposure":"novel_screened","stratum":kind}
             for kind in ("caption_empty","caption_positive")]
    summaries = []
    with pytest.raises(RuntimeError, match="diagnostic failed"):
        q.execute_cases(root, {"cases":cases}, None, Ledger(prior()), summaries)
    assert calls == [("caption_empty","A"),("caption_empty","B"),("caption_empty","D"),
                     ("caption_positive","A"),("caption_positive","B"),("caption_positive","D"),
                     ("caption_empty","C")]
    assert len(summaries)==2
    for i in (1,2):
        case_dir=root/f"case-{i:02d}"
        assert read(case_dir/"AB-summary.json")["state"]=="D_pending"
        assert read(case_dir/"ABD-summary.json")["state"]=="AB_D_completed"
    assert summaries[0]["C_status"]=="started"

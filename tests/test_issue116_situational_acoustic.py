"""CPU-only unit & integration regressions for Issue #116 Phase B situational acoustic adjudication."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from nvidia_transcribe import corrective_realization as cr
from nvidia_transcribe import review_evidence, studio_review, subtitle_pipeline
from nvidia_transcribe.model_resources import ModelResource
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_execution import (
    MAX_FINDING_TEXT,
    MAX_REASON_TEXT,
    acoustic_digest,
    evaluate_findings,
)
from nvidia_transcribe.review_projection import replay_comparisons
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig
from test_recording_review import Model, config, owned_blocks, reply, row, run


def _acoustic_request(uid: str) -> dict:
    return {
        "kind": "acoustic",
        "reference_id": uid,
        "question": "Check the spoken wording on the suspicious homophone span.",
        "reason": "Native ASR has an anomalous homophone that conflicts with context.",
        "focus": "none",
    }


def _cfg(limit: int = 4, **kwargs):
    return config(
        semantic_processing=SemanticProcessingConfig(corrective_realization_limit=limit),
        **kwargs,
    )


class DualAcousticProvider:
    """Deterministic two-recognizer acoustic evidence provider for CPU tests."""

    def __init__(self, moss_text: str, independent_text: str, *, include_independent: bool = True):
        self.moss_text = moss_text
        self.independent_text = independent_text
        self.include_independent = include_independent
        self.identity = {
            "policy": review_evidence._POLICY,
            "media_sha256": "a" * 64,
            "available": True,
            "enabled": True,
            "selected_audio_stream": 0,
            "source_language": "zh",
            "duration_s": 30.0,
            "visual_resource": None,
            "acoustic_resource": "moss-fp",
            "max_frames": 6,
            "visual_thinking_budget": 1024,
        }
        if include_independent:
            self.identity["acoustic_challenger_resource"] = "whisper-challenger-fp"
        self.requests = []
        self.cache = {}
        self.telemetry = {"acoustic_attempts": 0}

    def collect(self, target_id, request):
        self.requests.append((target_id, deepcopy(request)))
        self.telemetry["acoustic_attempts"] += 1
        body = {
            "crop_offset_s": 0.0,
            "requested_crop_end_s": 5.0,
            "crop_sha256": "b" * 64,
            "observations": [{
                "source": self.moss_text,
                "crop_interval": [1.0, 2.5],
                "absolute_interval": [1.0, 2.5],
            }],
            "model_receipt": {"resource_identity": {"adapter": "moss_events"}},
            "native_dialogue": {"decoded_duration_s": 5.0},
        }
        if self.include_independent:
            body["independent_observations"] = [{
                "id": "1",
                "source": self.independent_text,
                "crop_interval": [1.0, 2.5],
                "absolute_interval": [1.0, 2.5],
                "avg_logprob": -0.35,
                "no_speech_prob": 1e-6,
            }]
            body["independent_model_receipt"] = {
                "resource_identity": {"adapter": "whisper_challenger"},
                "duration_s": 5.0,
                "language": "zh",
                "rejected_count": 0,
            }
        return {
            "target_id": target_id,
            "request": request,
            "provider": self.identity,
            "status": "observed",
            "kind": "acoustic",
            **body,
            "observation_sha256": acoustic_digest(body),
            "independently_confirmed": False,
        }


def test_reason_length_decoupled_from_finding_text_bounds():
    assert MAX_FINDING_TEXT == 1000
    assert MAX_REASON_TEXT == 4000
    long_reason = "Diagnostic contrast explanation. " * 50  # > 1000 and <= 4000
    assert MAX_FINDING_TEXT < len(long_reason) <= MAX_REASON_TEXT
    finding = {
        "dimension": "meaning",
        "criterion": "Resolved noun referent",
        "source_basis": "Corroborated independent acoustic evidence.",
        "materiality": "consequential",
        "original": "deficient",
        "proposal": "supported",
    }
    verdict = evaluate_findings({"findings": [finding], "reason": long_reason})
    assert verdict["choice"] == "proposal"
    assert verdict["reason"] == long_reason

    # Excessive reason (>4000) still rejected.
    with pytest.raises(ValueError, match="invalid_keyed_comparison_value"):
        evaluate_findings({"findings": [finding], "reason": "r" * (MAX_REASON_TEXT + 1)})

    # Finding criterion / source_basis remain strictly capped at 1000.
    with pytest.raises(ValueError, match="invalid_keyed_comparison_finding"):
        evaluate_findings({"findings": [{**finding, "source_basis": "s" * (MAX_FINDING_TEXT + 1)}],
                           "reason": "Short."})

    # Consequential regression veto still enforced with long reason.
    item = {
        "owned_meaning": {
            "original": {"status": "deficient", "basis": "Wrong noun."},
            "proposal": {"status": "deficient", "basis": "Flipped polarity."},
        },
        "findings": [
            finding,
            {
                "dimension": "meaning",
                "criterion": "Undisputed negation",
                "source_basis": "Source carries strong negation.",
                "materiality": "consequential",
                "original": "supported",
                "proposal": "deficient",
            },
        ],
        "reason": long_reason,
    }
    decision = cr.reduce_candidate_assessment(item, None)
    assert decision["choice"] == "original"
    assert decision["reason"] == long_reason


def test_acoustic_digest_backward_compatible_and_binds_independent_fields():
    legacy = {
        "crop_offset_s": 1.0,
        "requested_crop_end_s": 6.0,
        "crop_sha256": "c" * 64,
        "observations": [{"source": "原文", "crop_interval": [0.0, 2.0], "absolute_interval": [1.0, 3.0]}],
        "native_dialogue": {"decoded_duration_s": 5.0},
        "model_receipt": {"adapter": "moss_events"},
    }
    assert acoustic_digest(legacy) == digest(legacy)
    dual = {
        **legacy,
        "independent_observations": [{"id": "1", "source": "新文", "crop_interval": [0.0, 2.0],
                                      "absolute_interval": [1.0, 3.0]}],
        "independent_model_receipt": {"language": "zh", "duration_s": 5.0, "rejected_count": 0},
    }
    assert acoustic_digest(dual) != acoustic_digest(legacy)
    tampered = deepcopy(dual)
    tampered["independent_observations"][0]["source"] = "伪造"
    assert acoustic_digest(tampered) != acoustic_digest(dual)


def test_review_evidence_provider_acoustic_runs_cpu_challenger_without_gpu_swap_and_quarantines_loops(tmp_path, monkeypatch):
    media = tmp_path / "clip.wav"
    media.write_bytes(b"RIFF-fake-media-bytes")
    media_sha = hashlib.sha256(media.read_bytes()).hexdigest()
    contract = {
        "source": {"content_sha256": media_sha, "selected_audio_stream": 0},
        "source_language": "zh",
        "native_dialogue": {"decoded_duration_s": 20.0},
        "utterances": [{"id": "u1", "source_text": "再无伤亡之孙", "source_start": 5.0, "source_end": 7.0}],
    }
    moss_res = ModelResource(
        name="moss_local", adapter="moss_events", model="moss",
        checkpoint_path="/tmp/moss", worker_python="/tmp/py", device="cuda:0",
    )
    challenger_res = ModelResource(
        name="whisper_local", adapter="whisper_challenger", model="whisper-large-v3",
        checkpoint_path="/tmp/whisper", worker_python="/tmp/py", device="cpu",
    )
    bad_challenger = ModelResource(
        name="bad", adapter="moss_events", model="moss",
        checkpoint_path="/tmp/moss", worker_python="/tmp/py", device="cuda:0",
    )

    class FakeClient:
        closed = False
        def close(self):
            self.closed = True

    with pytest.raises(ValueError, match="whisper_challenger"):
        review_evidence.ReviewEvidenceProvider(
            media_path=media, contract=contract, lifecycle=object(),
            review_resource=None, visual_resource=None, acoustic_resource=moss_res,
            challenger_resource=bad_challenger, review_client=FakeClient(),
        )

    # Without challenger_resource, identity omits acoustic_challenger_resource.
    legacy_provider = review_evidence.ReviewEvidenceProvider(
        media_path=media, contract=contract, lifecycle=object(),
        review_resource=None, visual_resource=None, acoustic_resource=moss_res,
        review_client=FakeClient(),
    )
    assert "acoustic_challenger_resource" not in legacy_provider.identity

    # With challenger_resource, only the CPU recognizer runs; native MOSS is retained.
    client = FakeClient()
    provider = review_evidence.ReviewEvidenceProvider(
        media_path=media, contract=contract, lifecycle=object(),
        review_resource=None, visual_resource=None, acoustic_resource=moss_res,
        challenger_resource=challenger_res, review_client=client,
    )
    assert provider.identity["acoustic_challenger_resource"] == challenger_res.fingerprint()

    def fake_extract(_path, *, start_s, duration_s, out_wav, audio_stream_index):
        Path(out_wav).write_bytes(b"FAKE-CROP-WAV")
        return duration_s

    worker_calls = []

    def fake_worker(resource, identity, inputs, output, resume, **kw):
        worker_calls.append((resource.name, inputs["language"], len(inputs["items"])))
        cid = inputs["items"][0]["id"]
        return {
            cid: {
                "language": "zh",
                "duration_s": 6.0,
                "segments": [
                    {"id": "1", "source_text": "再无山王之孙", "source_start": 1.0, "source_end": 3.0,
                     "avg_logprob": -0.4, "no_speech_prob": 0.01},
                    {"id": "2", "source_text": "好好" * 10, "source_start": 3.0, "source_end": 5.0,
                     "avg_logprob": -0.4, "no_speech_prob": 0.01},
                ],
            }
        }

    def fake_moss(wav, **kw):
        pytest.fail("CPU-only challenger must not invoke MOSS")

    monkeypatch.setattr(review_evidence, "extract_wav_segment", fake_extract)
    monkeypatch.setattr(review_evidence, "process_moss_media", fake_moss)
    import nvidia_transcribe.source_recovery_runtime as srr
    monkeypatch.setattr(srr, "worker_identity", lambda r: {"resource_fingerprint": r.fingerprint()})
    monkeypatch.setattr(srr, "worker", fake_worker)

    req = {k: v for k, v in _acoustic_request("u1").items() if k != "reason"}
    obs = provider.collect("u1", req)
    assert obs["status"] == "observed" and obs["kind"] == "acoustic"
    assert client.closed is False
    assert obs["observations"] == []
    assert obs["model_receipt"] is None
    assert worker_calls == [("whisper_local", "zh", 1)]
    assert len(obs["independent_observations"]) == 1
    assert obs["independent_observations"][0]["source"] == "再无山王之孙"
    assert obs["independent_model_receipt"]["rejected_count"] == 1  # loop quarantined
    assert obs["observation_sha256"] == acoustic_digest(obs)


def test_h2_gate_and_non_diegetic_tag_rejection():
    valid = {
        "discrepancy_status": "corroborated_resolution",
        "owned": {
            "u1": {
                "undisputed_propositions": ["He will never break the object."],
                "disputed_span": {
                    "native_text": "食盐",
                    "resolved_reading": "誓言",
                    "resolved_meaning": "oath rather than salt",
                    "uncertainty": "low",
                },
                "best_source_reading": "他绝不会违背那道誓言。",
                "evidence_used": ["native:u1", "moss:m1", "independent:i1"],
            }
        },
    }
    source = {
        "native_context": [{"id": "u1", "source_text": "他绝不会违背那道食盐。", "interval": [1, 2]}],
        "acoustic": [{"evidence_id": "independent:i1", "kind": "independent",
                      "text": "他绝不会违背那道誓言。", "interval": [1, 2], "target_id": "u1"}],
    }
    assert cr._h2_gate(valid, source) == (True, "admitted_corroborated_resolution")

    # MOSS-only citation must be blocked deterministically by H2.
    moss_only = deepcopy(valid)
    moss_only["owned"]["u1"]["evidence_used"] = ["native:u1", "moss:m1"]
    assert cr._h2_gate(moss_only, source) == (False, "abstained_no_independent_citation")

    # Empty resolved_meaning must abstain even if discrepancy_status says corroborated_resolution.
    empty_span = deepcopy(valid)
    empty_span["owned"]["u1"]["disputed_span"]["resolved_meaning"] = ""
    assert cr._h2_gate(empty_span, source) == (False, "abstained_no_resolved_span")

    # Non-corroborated statuses must abstain.
    for status in ("no_discrepancy", "unresolved_conflict"):
        other = deepcopy(valid)
        other["discrepancy_status"] = status
        assert cr._h2_gate(other, source) == (False, "abstained_" + status)

    # A citation on a different owner cannot authorize this resolved span.
    split = deepcopy(moss_only)
    split["owned"]["u2"] = deepcopy(valid["owned"]["u1"])
    split["owned"]["u2"]["disputed_span"] = {k: "" for k in split["owned"]["u2"]["disputed_span"]}
    assert cr._h2_gate(split, source) == (False, "abstained_no_independent_citation")
    wrong_time = deepcopy(source)
    wrong_time["acoustic"][0]["interval"] = [3, 4]
    assert cr._h2_gate(valid, wrong_time) == (False, "abstained_unbound_independent_reading")
    wrong_owner = deepcopy(source)
    wrong_owner["acoustic"][0]["target_id"] = "u2"
    assert cr._h2_gate(valid, wrong_owner) == (False, "abstained_unbound_independent_reading")
    wrong_text = deepcopy(source)
    wrong_text["acoustic"][0]["text"] = "别的文字"
    assert cr._h2_gate(valid, wrong_text) == (False, "abstained_unbound_independent_reading")

    # Empty uncertainty (SYN-PROT-03 class) and long uncertainty <=2000 (SYN-PROT-02 / P03 class) both validate.
    for unc in ("", "u" * 1500):
        part = deepcopy(valid)
        part["discrepancy_status"] = "no_discrepancy"
        part["owned"]["u1"]["disputed_span"]["uncertainty"] = unc
        parsed = cr._parse_partition(reply(part), ["u1"], ["native:u1", "moss:m1", "independent:i1"])
        assert parsed["owned"]["u1"]["disputed_span"]["uncertainty"] == unc

    # Non-diegetic bracketed tags (S09 cue-2 hazard) must be rejected by _parse_repair.
    base = {"ordered_passage": [{"key": "d01", "constituents": [
        {"utterance_id": "a", "source_text": "派出监阵"}]}]}
    msgs, _ = cr._repair_projection(base, ["a"])
    payload = json.loads(msgs[-1]["content"])
    for bad in ("Send out [unintelligible] —", "Send out [inaudible].", "Send out [unclear]", "Send out [?]"):
        with pytest.raises(ValueError, match="Non-diegetic tag"):
            cr._parse_repair(reply({"result": {"allocation": {"r01": bad}}}), payload)
    assert cr._parse_repair(reply({"result": {"allocation": {"r01": "Send them out right away."}}}), payload)[0] == [
        "Send them out right away."
    ]


def test_end_to_end_corroborated_displacement_breaks_circular_veto_and_replays(tmp_path):
    rows = [row(0, "再无伤亡之孙", "No more grandchildren shall fall as casualties.", start=1.0, end=2.5)]
    uid = rows[0]["id"]
    provider = DualAcousticProvider("再无山王之孙", "在路山王之孙")
    repaired_text = "There shall be no more grandson of the Mountain King."

    def propose(target, payload):
        if "supplementary_observations" in payload:
            pytest.fail("Independent acoustic evidence must not initiate ordinary supplement generation")
        return {
            "corrected_text": "No more grandchildren will suffer casualties.",
            "evidence_request": _acoustic_request(uid),
        }

    class CorroboratedModel(Model):
        def __init__(self):
            super().__init__(propose)
            self.stages = []
            self.systems = []

        def bind_native_attempt_journal(self, path):
            self.bound = path

        def complete(self, *, messages, **kwargs):
            self.systems.append(messages[0]["content"])
            p = json.loads(messages[-1]["content"])
            if "target_utterances" in p:
                return super().complete(messages=messages, **kwargs)
            # Base comparison circularly vetoes proposal against erroneous native ASR
            # and marks garbled primary as supported (exact S01/NS03 failure mode).
            self.calls.append(p)
            assert p["supplementary_observations"] == []
            return reply({"decisions": {b["key"]: {
                "owned_meaning": {
                    "original": {"status": "supported", "basis": "Matches literal native ASR 伤亡."},
                    "proposal": {"status": "deficient", "basis": "Does not preserve the primary phrasing."},
                },
                "findings": [{
                    "dimension": "meaning",
                    "criterion": "Preserve literal native casualties",
                    "source_basis": "Native text reads 伤亡.",
                    "materiality": "consequential",
                    "original": "supported",
                    "proposal": "deficient",
                }],
                "reason": "Base comparator circularly preserves native ASR.",
            } for b in owned_blocks(p)}})

        def complete_without_recovery(self, **kwargs):
            p = json.loads(kwargs["messages"][-1]["content"])
            self.calls.append(p)
            if "native_context" in p and "acoustic" in p:
                # Stage 1 must be strictly incumbent-blind (zero English fields).
                self.stages.append("partition")
                for forbidden in ("machine_translation", "proposed_translation", "incumbent", "primary", "proposal"):
                    assert forbidden not in json.dumps(p)
                return reply({
                    "discrepancy_status": "corroborated_resolution",
                    "owned": {
                        uid: {
                            "undisputed_propositions": ["Negative existential declaration: there shall be no more X's grandson."],
                            "disputed_span": {
                                "native_text": "伤亡",
                                "resolved_reading": "山王之孙",
                                "resolved_meaning": "grandson of the Mountain King rather than casualties",
                                "uncertainty": "Corroborated by independent:i1 and moss:m1.",
                            },
                            "best_source_reading": "再无山王之孙",
                            "evidence_used": ["native:" + uid, "moss:m1", "independent:i1"],
                        }
                    },
                })
            if "allocation_keys" in p:
                self.stages.append("generation")
                assert p["source_authority_partition"]["discrepancy_status"] == "corroborated_resolution"
                # Return the exact same repaired text that base comparison circularly vetoed!
                return reply({"result": {"allocation": {"r01": repaired_text}}})
            self.stages.append("assessment")
            assert p["source_authority_partition"]["discrepancy_status"] == "corroborated_resolution"
            assert p["assessment_pair"]["original"]["kind"] == "primary"
            assert p["assessment_pair"]["proposal"]["kind"] == "repair"
            return reply({"decisions": {"d01": {
                "owned_meaning": {
                    "original": {"status": "deficient", "basis": "Preserves superseded native ASR casualties."},
                    "proposal": {"status": "supported", "basis": "Realizes corroborated Mountain King grandson."},
                },
                "findings": [{
                    "dimension": "meaning",
                    "criterion": "Corroborated disputed title",
                    "source_basis": "independent:i1 and moss:m1 both read 山王之孙.",
                    "materiality": "consequential",
                    "original": "deficient",
                    "proposal": "supported",
                }],
                "reason": "Evidence-conditioned adjudication admits corroborated repair cleanly. " * 20,
            }}})

    model = CorroboratedModel()
    cp = tmp_path / "review.json"
    out, report = run(rows, model, cfg=_cfg(), evidence_provider=provider, checkpoint_path=cp)
    assert report["status"] == "completed", report["errors"]
    assert "independent second recognizer" in model.systems[0]
    assert model.stages == ["partition", "generation", "assessment"]
    assert out[0]["translated_text"] == repaired_text
    assert out[0]["translation_review_status"] == "corrected"
    rec = out[0]["translation_review_corrective_realization"]
    assert rec["status"] == "repair_admitted"
    assert rec["acoustic_partition"]["h2_admitted"] is True
    assert set(rec["attempt_refs"]) == {"partition", "generation", "repair"}
    assert len(out[0]["translation_comparative_review"]["reason"]) > 1000

    # Full replay, deferred validation, Studio snapshot, and zero-call resume all pass.
    doc = json.loads(cp.read_text())
    contract = {
        "schema_version": "nemotron-recording-contract/v1",
        "source": {"path": "clip.wav", "duration_s": 30.0},
        "source_language": "zh",
        "target_language": "en",
        "utterances": out,
        "translation": {"backend": "none"},
        "translation_review": report,
    }
    replayed = replay_comparisons(contract, doc)
    assert replayed["decision_count"] == 1
    assert replayed["decisions"][0]["replayed_choice"] == "proposal"
    subtitle_pipeline.validate_deferred_review(out, report, {})
    job_dir = tmp_path / "job"
    (job_dir / "output").mkdir(parents=True)
    (job_dir / "output" / "translated.contract.json").write_text(json.dumps(contract), encoding="utf-8")
    _, snap = studio_review.selected_snapshot(job_dir)
    assert snap["utterances"][0]["translated_text"] == repaired_text

    before = cp.read_bytes()
    again = CorroboratedModel()
    same, summary = run(rows, again, cfg=_cfg(), evidence_provider=provider, checkpoint_path=cp)
    assert same == out and not again.calls and summary["api_calls"] == 0 and cp.read_bytes() == before

    # Tampered partition request is rejected on replay.
    tampered = deepcopy(doc)
    wrapped = next(iter(tampered["records"].values()))
    slot = wrapped["record"]["corrective_realization"][uid]["attempts"]["partition"]
    req = wrapped["record"]["requests"].pop(slot["request_sha256"])
    body = json.loads(req["messages"][-1]["content"])
    body["acoustic"][0]["text"] = "篡改"
    req["messages"][-1]["content"] = json.dumps(body)
    new_ref = digest(req)
    wrapped["record"]["requests"][new_ref] = req
    slot["request_sha256"] = new_ref
    wrapped["sha256"] = digest(wrapped["record"])
    with pytest.raises(ValueError, match="Corrective request projection mismatch"):
        replay_comparisons(contract, tampered)


@pytest.mark.parametrize("status,unc", [
    ("no_discrepancy", ""),
    ("unresolved_conflict", "Single-recognizer noise conflicts with context. " * 25),
])
def test_end_to_end_h2_abstention_protects_p03_with_zero_stage2_or_stage3_calls(tmp_path, status, unc):
    rows = [row(0, "先保住乡亲性命，其余的事等雨停再议。",
                "Save the villagers' lives first; we'll discuss everything else once the rain stops.",
                start=1.0, end=3.5)]
    uid = rows[0]["id"]
    provider = DualAcousticProvider(
        "先保住乡亲性命，其余的事等雨停再议。",
        "先保住乡亲性命，其余的事等瘟疫停再议。",
    )

    def propose(target, payload):
        if "supplementary_observations" in payload:
            pytest.fail("Abstaining evidence must never reach the ordinary supplement")
        return {
            "corrected_text": "Save the villagers first; discuss the rest after the rain.",
            "evidence_request": _acoustic_request(uid),
        }

    class AbstainModel(Model):
        def __init__(self):
            super().__init__(propose)
            self.stages = []

        def bind_native_attempt_journal(self, path):
            self.bound = path

        def complete(self, *, messages, **kwargs):
            p = json.loads(messages[-1]["content"])
            if "target_utterances" in p:
                return super().complete(messages=messages, **kwargs)
            self.calls.append(p)
            assert p["supplementary_observations"] == []
            return reply({"decisions": {b["key"]: {
                "owned_meaning": {
                    "original": {"status": "supported", "basis": "Matches rain reading."},
                    "proposal": {"status": "deficient", "basis": "Introduces unsupported plague."},
                },
                "findings": [{
                    "dimension": "meaning",
                    "criterion": "No unsupported calamity",
                    "source_basis": "Native reads 雨停.",
                    "materiality": "consequential",
                    "original": "supported",
                    "proposal": "deficient",
                }],
                "reason": "Retain adequate primary.",
            } for b in owned_blocks(p)}})

        def complete_without_recovery(self, **kwargs):
            p = json.loads(kwargs["messages"][-1]["content"])
            self.calls.append(p)
            assert "native_context" in p and "acoustic" in p
            self.stages.append("partition")
            return reply({
                "discrepancy_status": status,
                "owned": {
                    uid: {
                        "undisputed_propositions": ["Save villagers first; defer other matters until hazard stops."],
                        "disputed_span": {
                            "native_text": "雨",
                            "resolved_reading": "",
                            "resolved_meaning": "",
                            "uncertainty": unc,
                        },
                        "best_source_reading": "先保住乡亲性命，其余的事等雨停再议。",
                        "evidence_used": ["native:" + uid, "moss:m1", "independent:i1"],
                    }
                },
            })

    model = AbstainModel()
    cp = tmp_path / "review.json"
    out, report = run(rows, model, cfg=_cfg(), evidence_provider=provider, checkpoint_path=cp)
    assert report["status"] == "completed", report["errors"]
    assert model.stages == ["partition"]  # Zero Stage 2 or Stage 3 calls!
    assert out[0]["translated_text"] == rows[0]["machine_translated_text"]
    assert out[0]["translation_review_status"] == "review_rejected_comparative_preserved_machine_translation"
    rec = out[0]["translation_review_corrective_realization"]
    assert rec["status"] == "acoustic_abstained"
    assert rec["continuity_fallback"] is False
    assert rec["acoustic_partition"]["h2_admitted"] is False
    assert rec["acoustic_partition"]["h2_reason"] == "abstained_" + status
    assert report["corrective_realization"]["calls_this_invocation"] == 1
    replay_comparisons({"utterances": out, "source_language": "zh", "translation_review": report},
                       json.loads(cp.read_text()))


def test_phase_c_qualification_contract_helpers():
    script = Path(__file__).resolve().parents[1] / ".handoff/issue-116/phase-c-qualification.py"
    spec = importlib.util.spec_from_file_location("phase_c_qual", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.CAPS["max_batches"] == 4
    assert mod.CAPS["max_text_calls"] == 120
    assert mod.CAPS["max_acoustic_crops"] == 6
    assert mod.CAPS["wall_limit_s"] == 1800
    fake_control = [{"id": "u1", "translated_text": "Old.", "translation_review_status": "unchanged"}]
    fake_cand = [{"id": "u1", "translated_text": "New.", "translation_review_status": "corrected",
                  "translation_review_evidence": {"kind": "acoustic", "status": "observed",
                                                  "independent_observations": [{"source": "x"}]},
                  "translation_review_corrective_realization": {
                      "status": "repair_admitted",
                      "acoustic_partition": {"discrepancy_status": "corroborated_resolution", "h2_admitted": True},
                  }}]
    summary = mod.diff_metrics(fake_control, fake_cand)
    assert summary["changed_vs_control_count"] == 1
    assert summary["dual_acoustic_observed_count"] == 1
    assert summary["h2_admitted_count"] == 1
    assert summary["repair_admitted_count"] == 1


def test_phase_d_metrics_distinguish_cpu_independent_from_legacy_acoustic():
    script = Path(__file__).resolve().parents[1] / ".handoff/issue-116/phase-d-qualification.py"
    spec = importlib.util.spec_from_file_location("phase_d_qual", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.BASE_HEAD == "14874d49ebad450ca80dc19fd525bdbf4194bfed"
    baseline = [{"id": "u1", "translated_text": "Old."}, {"id": "u2", "translated_text": "Same."}]
    candidate = [
        {"id": "u1", "translated_text": "New.",
         "translation_review_evidence": {"kind": "acoustic", "status": "observed", "independent_observations": [{"source": "x"}]}},
        {"id": "u2", "translated_text": "Same.",
         "translation_review_evidence": {"kind": "acoustic", "status": "observed", "observations": [{"source": "y"}]}},
    ]
    summary = mod.diff_metrics(baseline, candidate)
    assert summary["changed_vs_control_count"] == 1
    assert summary["independent_acoustic_observed_count"] == 1
    assert summary["single_acoustic_observed_count"] == 1

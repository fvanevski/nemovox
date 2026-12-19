"""CPU-only unit tests for Issue #116 final addendum (adjudication wrap-up)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

HANDOFF = Path(__file__).resolve().parents[1] / ".handoff/issue-116"
_spec = importlib.util.spec_from_file_location("wrapup", HANDOFF / "adjudication-wrapup.py")
w = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(w)


class TestIssue116Wrapup(unittest.TestCase):
    def test_synthetic_controls_shape_and_blinding(self):
        e2e, s3 = w.load_synthetic_controls()
        self.assertEqual(len(e2e), 10)
        self.assertEqual(len(s3), 6)
        strata_e2e = {c["stratum"] for c in e2e}
        self.assertEqual(strata_e2e, {
            "A_corroborated_displacement",
            "B_protected_noisy_variant",
            "C_conflicting_or_moss_only",
            "D_exact_agreement_noop",
        })
        # Connected 2-cue atomic unit present in Stratum A.
        self.assertTrue(any(len(c["ids"]) == 2 for c in e2e if c["stratum"] == "A_corroborated_displacement"))
        # Role-reversal symmetry pairs are exact swaps.
        by_s3 = {c["case"]: c for c in s3}
        self.assertEqual(by_s3["SYN-SYM-01A"]["original"], by_s3["SYN-SYM-01B"]["proposal"])
        self.assertEqual(by_s3["SYN-SYM-01A"]["proposal"], by_s3["SYN-SYM-01B"]["original"])
        self.assertEqual(by_s3["SYN-SYM-02A"]["original"], by_s3["SYN-SYM-02B"]["proposal"])
        self.assertEqual(by_s3["SYN-SYM-02A"]["proposal"], by_s3["SYN-SYM-02B"]["original"])
        # Stage 1 payload never leaks incumbent, primary, or expected ground truth.
        for case in e2e:
            payload, ids = w.evidence_payload(case)
            msg = json.loads(w.build_messages(w.SOURCE_PARTITION, payload)[1]["content"])
            for forbidden in ("incumbent", "baseline", "primary", "expected"):
                self.assertNotIn(forbidden, msg)
            for uid in case["ids"]:
                self.assertIn("native:" + uid, ids)

    def test_partition_validation_and_h2_gate(self):
        e2e, _ = w.load_synthetic_controls()
        case = e2e[0]  # SYN-DISP-01
        _, ids = w.evidence_payload(case)
        valid_corroborated = {
            "discrepancy_status": "corroborated_resolution",
            "owned": {
                "u1": {
                    "undisputed_propositions": ["He would rather die than break the object."],
                    "disputed_span": {
                        "native_text": "食盐",
                        "resolved_reading": "誓言",
                        "resolved_meaning": "oath/vow rather than salt",
                        "uncertainty": "Corroborated by independent and crop-local acoustic observations.",
                    },
                    "best_source_reading": "他宁死也不会违背那道誓言。",
                    "evidence_used": ["native:u1", "moss:m1", "independent:i1"],
                }
            },
        }
        self.assertEqual(w.validate_partition(valid_corroborated, case, ids), valid_corroborated)
        self.assertEqual(w.h2_gate(valid_corroborated), (True, "admitted_corroborated_resolution"))

        # MOSS-only citation under corroborated_resolution must be blocked deterministically by H2.
        moss_only = json.loads(json.dumps(valid_corroborated))
        moss_only["owned"]["u1"]["evidence_used"] = ["native:u1", "moss:m1"]
        w.validate_partition(moss_only, case, ids)
        self.assertEqual(w.h2_gate(moss_only), (False, "abstained_no_independent_citation"))

        # no_discrepancy and unresolved_conflict must abstain at H2.
        for status in ("no_discrepancy", "unresolved_conflict"):
            other = json.loads(json.dumps(valid_corroborated))
            other["discrepancy_status"] = status
            w.validate_partition(other, case, ids)
            self.assertEqual(w.h2_gate(other), (False, "abstained_" + status))

        # Missing native:<uid> citation or duplicate/foreign citation fails closed.
        for bad_cites in (["independent:i1"], ["native:u1", "native:u1"], ["native:u1", "foreign:1"]):
            bad = json.loads(json.dumps(valid_corroborated))
            bad["owned"]["u1"]["evidence_used"] = bad_cites
            with self.assertRaises(ValueError):
                w.validate_partition(bad, case, ids)

    def test_decoupled_reason_bound_preserves_production_reducer_and_veto(self):
        long_reason = "Diagnostic prose " * 80  # > 1000 chars, <= 4000 chars
        self.assertGreater(len(long_reason), 1000)
        repair_item = {
            "owned_meaning": {
                "original": {"status": "deficient", "basis": "Erroneous salt reading."},
                "proposal": {"status": "supported", "basis": "Corroborated oath reading."},
            },
            "findings": [{
                "dimension": "meaning",
                "criterion": "Disputed noun reading",
                "source_basis": "Independent acoustic corroboration supports 誓言 (oath).",
                "materiality": "consequential",
                "original": "deficient",
                "proposal": "supported",
            }],
            "reason": long_reason,
        }
        decision = w.reduce_evidence_conditioned_assessment(repair_item)
        self.assertEqual(decision["choice"], "proposal")
        self.assertTrue(decision["prod_reason_cap_exceeded"])
        self.assertEqual(decision["reason"], long_reason)

        # Consequential regression on undisputed proposition must still veto even with long reason.
        veto_item = json.loads(json.dumps(repair_item))
        veto_item["owned_meaning"]["proposal"] = {"status": "deficient", "basis": "Flipped negation."}
        veto_item["findings"].append({
            "dimension": "meaning",
            "criterion": "Undisputed negation polarity",
            "source_basis": "Source 绝不会 is undisputed negation.",
            "materiality": "consequential",
            "original": "supported",
            "proposal": "deficient",
        })
        vetoed = w.reduce_evidence_conditioned_assessment(veto_item)
        self.assertEqual(vetoed["choice"], "original")
        self.assertTrue(vetoed["prod_reason_cap_exceeded"])

        # Overlong criterion/source_basis still rejected by production validator (>1000 chars).
        bad_finding = json.loads(json.dumps(repair_item))
        bad_finding["findings"][0]["source_basis"] = "x" * 1001
        with self.assertRaises(ValueError):
            w.reduce_evidence_conditioned_assessment(bad_finding)

    def test_reconstruct_packet_and_extract_retained_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Build a minimal Slice 2 packet covering S01, S09, P03, NS01, NS03.
            def row_obj(uid, cid):
                return {
                    "case": cid,
                    "owner": f"{cid}:{uid}",
                    "ids": [uid],
                    "context": [{"id": uid, "source_text": "原文", "speaker": "S0", "interval": [1.0, 2.0]}],
                    "baseline": [{"id": uid, "english": "Old."}],
                    "primary": [{"id": uid, "english": "Old."}],
                    "protected": cid.startswith("P"),
                }

            artifacts = {
                "freeze.json": json.dumps({
                    "roles": {"translation_review": "fp"},
                    "review_identity": "rid",
                    "cases": [row_obj("u1", "S01"), row_obj("u2", "S09"), row_obj("u3", "P03")],
                }),
                "novel-survey.json": json.dumps([
                    {k: v for k, v in row_obj("n1", "NS01").items() if k not in ("case", "protected")},
                    {k: v for k, v in row_obj("n2", "NS02").items() if k not in ("case", "protected")},
                    {k: v for k, v in row_obj("n3", "NS03").items() if k not in ("case", "protected")},
                ]),
                "novel-plan.json": json.dumps({"labels": ["suspect", "suspect", "suspect"]}),
            }
            for cid in w.RETAINED_CASES:
                artifacts[cid + "/acoustic.json"] = json.dumps({
                    "moss": [{"id": "m1", "source_text": "新文", "source_start": 1.0, "source_end": 2.0}],
                    "independent": [{"id": "i1", "source_text": "新文", "source_start": 1.0, "source_end": 2.0}],
                })
            part_items = []
            art_meta = []
            for name, text in sorted(artifacts.items()):
                h = hashlib.sha256(text.encode("utf-8")).hexdigest()
                part_items.append({"artifact": name, "offset_chars": 0, "text": text})
                art_meta.append({
                    "artifact": name,
                    "original_sha256": h,
                    "projected_utf8_sha256": h,
                    "projection": "identity_text",
                })
            part_path = root / "evidence.part-001.json"
            w.a.write(part_path, part_items)
            idx_path = root / "artifact-index-001.json"
            w.a.write(idx_path, art_meta)
            manifest_path = root / "manifest.json"
            w.a.write(manifest_path, {
                "schema": "issue116-source-first-refinement/v1",
                "artifact_indexes": [{"name": idx_path.name, "sha256": w.a.sha(idx_path), "bytes": idx_path.stat().st_size}],
                "parts": [{"name": part_path.name, "sha256": w.a.sha(part_path), "bytes": part_path.stat().st_size}],
            })
            pkt = w.reconstruct_packet(root, w.a.sha(manifest_path))
            extracted, _ = w.extract_retained_cases(pkt)
            self.assertEqual([c["case"] for c in extracted], list(w.RETAINED_CASES))
            self.assertTrue(extracted[-1]["protected"])

    def test_case_runners_create_missing_parent_dirs(self):
        from nvidia_transcribe.ninfer_messages_client import wire_body, wire_bytes

        e2e, s3 = w.load_synthetic_controls()
        e2e_case = e2e[0]
        s3_case = s3[0]

        class _FakeClient:
            def __init__(self, payload_obj):
                self._payload_obj = payload_obj

            def complete(self, **req):
                wire, _ = wire_body(
                    req["messages"],
                    req["max_tokens"],
                    req["thinking_budget"],
                    req["reasoning_effort"],
                    req["response_format"],
                    req["temperature"],
                )
                return {
                    "choices": [{
                        "finish_reason": "stop",
                        "message": {"content": json.dumps(self._payload_obj)},
                    }],
                    "usage": {},
                    "_client_request_diagnostics": {
                        "completion_attempts": [{
                            "request_sha256": hashlib.sha256(wire_bytes(wire)).hexdigest(),
                            "response_sha256": "0" * 64,
                            "native_log_sha256": "0" * 64,
                        }]
                    },
                }

        import time

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            now = time.monotonic()
            e2e_dest = root / "synthetic_e2e" / e2e_case["case"]
            w.run_e2e_case(_FakeClient({}), e2e_dest, e2e_case, now, {"calls": 0})
            self.assertTrue((e2e_dest / "terminal.json").is_file())

            s3_dest = root / "synthetic_stage3" / s3_case["case"]
            w.run_stage3_control(_FakeClient({}), s3_dest, s3_case, now, {"calls": 0})
            self.assertTrue((s3_dest / "terminal.json").is_file())


if __name__ == "__main__":
    unittest.main()

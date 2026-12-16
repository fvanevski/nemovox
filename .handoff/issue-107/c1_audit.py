"""C1 retained-source reconstruction. Read-only; no model, media decode or service I/O."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

from nvidia_transcribe import source_recovery as policy
from nvidia_transcribe import source_recovery_runtime as runtime
from nvidia_transcribe import execution_provenance as provenance
from nvidia_transcribe import review_uncertainty
from nvidia_transcribe.source_assessment import assess_native_dialogue, _source_identity
from nvidia_transcribe.speech_activity import _normalize
from nvidia_transcribe.moss_recording import validate_moss_contract, _digest
from nvidia_transcribe.specialist_translation import validate_translated_rows

# Fixed exact source identities from accepted B4 preservation receipts.
FAMILIES = {
    "retained-family-03": (
        "40405e22a6ec5227f5ae0fe03bd53daa6319ce24dd6d542e16c0e77c3cd857c8",
        "00911781bb8cc15151582b2e02d2b3862dc4ec4a29b729e003446898ae3c79aa",
        "3839c83b0d87fe0103106c8ea6429aad14e53eb5bc4a228829b7525862cf1b57",
    ),
    "retained-family-29": (
        "ff34f364516c28637cbd5a26b33ab0e8a7d814925c8095bd390052101626bbcd",
        "c7b01fde23f002252396f7633ebe2c26b760f867a686de6d8406c7e6fc05b941",
        "ea129503da8f6363e1577ae5a7e15172a8ef207b99fa40bbe7e140367b5caf78",
    ),
}
B4_PRIVATE = "25cb0c3fa8e5ae552eead47b2271239f71a37bc005f63c277e66d7cd58895848"
CHECKPOINT = "d7fad9a8c1e0dacf9f0c969f9f4524914e1785aac21b7f2275bca9cba01c51aa"
MAX_JSON = 64 * 1024 * 1024


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Inputs:
    """Record exact consumed bytes, including rejected inputs, for preservation."""
    def __init__(self):
        self.files = {}
        self.changed_during_read = set()

    def bind(self, p, actual, expected):
        previous = self.files.setdefault(str(p), actual)
        if previous != actual:
            self.changed_during_read.add(str(p))
        require(expected is None or actual == expected, "input_hash_mismatch")
        require(previous == actual, "input_changed_during_audit")

    def observe(self, path, expected=None):
        p = Path(path).resolve(strict=True)
        actual = sha(p)
        self.bind(p, actual, expected)
        return actual

    def read(self, path, expected=None):
        p = Path(path).resolve(strict=True)
        require(p.stat().st_size <= MAX_JSON, "json_size_limit")
        with p.open("rb") as f:
            raw = f.read(MAX_JSON + 1)
        require(len(raw) <= MAX_JSON, "json_size_limit")
        actual = hashlib.sha256(raw).hexdigest()
        self.bind(p, actual, expected)
        return json.loads(raw)

    def preserved(self):
        changed = 0
        for path, expected in self.files.items():
            try:
                changed += sha(path) != expected
            except OSError:
                changed += 1
        return {"consumed_files": len(self.files), "changed_or_missing": changed,
                "changed_during_read": len(self.changed_during_read)}


def failure(exc):
    s = str(exc)
    return s if isinstance(exc, ValueError) and re.fullmatch("[a-z0-9_]{1,100}", s) else type(exc).__name__


def attempt(target, name, fn):
    try:
        value = fn()
        target[name] = {"status": "observed", **value}
    except FileNotFoundError:
        target[name] = {"status": "unavailable"}
    except (ValueError, KeyError, OSError, TypeError, AttributeError, IndexError, ZeroDivisionError) as exc:
        target[name] = {"status": "unqualified", "reason": failure(exc)}


def duration(spans):
    return sum(b - a for a, b in spans)


def counts(items):
    return dict(sorted(Counter(items).items()))


def worker_receipt(io, path, identity):
    doc = io.read(path)
    raw = doc["raw"]
    require(doc["key"]["identity"] == identity and raw["device"] == "cpu"
            and doc["digest"] == policy.digest(raw), "worker_receipt_mismatch")
    return doc["key"], raw["result"]


def activity_receipt(io, root, native):
    doc = io.read(root / "source-recovery/speech-activity.raw.json")
    header = native["native_dialogue"]
    key = doc["key"]
    require(key["media_sha256"] == native["source"]["content_sha256"]
            and key["stream"] == native["source"]["selected_audio_stream"]
            and key["audio_sha256"] == header["audio_sha256"]
            and key["decoded_duration_s"] == header["decoded_duration_s"],
            "activity_source_binding_mismatch")
    observed = _normalize(doc["raw"], duration=header["decoded_duration_s"],
                          audio_sha=header["audio_sha256"], identity=key["resource"])
    require(observed == doc["activity"], "activity_projection_mismatch")
    return observed


def recovery(io, root, native, selected, activity, report, detail):
    ledger = selected["source_interpretation"]
    acquisition = ledger["acquisition"]
    require(ledger["native_utterances"] == native["utterances"]
            and ledger["native_source_identity"] == _source_identity(native),
            "native_ledger_mismatch")
    binding_hash = acquisition["binding_sha256"]
    require(isinstance(binding_hash, str) and re.fullmatch("[a-f0-9]{64}", binding_hash),
            "recovery_binding_shape")
    run = root / "source-recovery" / binding_hash[:32]
    binding = io.read(run / "inputs.json")
    require(policy.digest(binding) == binding_hash and binding["policy"] == policy.POLICY
            and binding["source_identity"] == _source_identity(native)
            and binding["activity_identity"] == policy.digest(activity),
            "recovery_input_binding_mismatch")
    require(binding["code"] == {"runtime": sha(runtime.__file__), "policy": sha(policy.__file__)},
            "historical_policy_code_mismatch")
    resources = binding["resources"]
    key, raw_overlap = worker_receipt(io, run / "overlap.json", resources["source_overlap"])
    d = report["decoded_duration_s"]
    require(key["audio_sha256"] == native["native_dialogue"]["audio_sha256"]
            and raw_overlap["duration_s"] == d
            and all(0 <= s < e <= d + .000001 for s, e in raw_overlap["intervals"]),
            "overlap_source_mismatch")
    overlaps = policy.union([[max(0., s), min(d, e)] for s, e in raw_overlap["intervals"]], d)
    require(overlaps == acquisition["overlap_intervals"], "overlap_projection_mismatch")
    tracks = activity["event_intervals"]
    windows, deferred = policy.windows(native, report, overlaps, tracks["speech"])
    require(io.read(run / "windows.json") == {"windows": windows, "deferred": deferred}
            and acquisition["windows"] == windows and acquisition["deferred"] == deferred,
            "retained_nomination_replay_mismatch")
    result = {
        "binding_sha256": binding_hash,
        "windows": len(windows),
        "selected_reason_counts": counts(r["kind"] for w in windows for r in w["reasons"]),
        "deferred_reason_counts": counts(r["kind"] for r in deferred),
        "deferred_reasons": len(deferred),
        "scheduled_crop_s": sum(w["end_sample"] - w["start_sample"] for w in windows) / policy.RATE,
        "unique_crop_union_s": duration(policy.union([[w["start_sample"]/policy.RATE,
            w["end_sample"]/policy.RATE] for w in windows], d)),
        "window_budget": policy.MAX_WINDOWS, "seconds_budget": policy.MAX_SECONDS,
    }
    detail["windows"] = windows
    detail["deferred"] = deferred
    detail["activity_tracks"] = tracks
    detail["overlap_intervals"] = overlaps
    # Preserve the nomination result if later acquisition evidence is incomplete.
    detail["nomination_summary"] = result.copy()
    if windows:
        ikey, independent = worker_receipt(io, run / "independent.json", resources["source_challenger"])
        ids = [w["id"] for w in windows]
        require(ikey["item_ids"] == ids and set(independent) == set(ids)
                and ikey["inputs"]["language"] == native["source_language"]
                and set(ikey["pcm_sha256"]) == set(ids), "challenger_inventory_mismatch")
    else:
        ikey, independent = {"pcm_sha256": {}}, {}
    cases, trace = [], []
    detail["crop_trace"] = trace
    for w in windows:
        uid = w["id"]
        require(re.fullmatch("crop-[a-f0-9]{16}", uid), "invalid_crop_id")
        case_dir = run / uid
        body = io.read(case_dir / "observations.json")
        crop_sha = ikey["pcm_sha256"][uid]
        recognition = case_dir / "recognition"
        m = io.read(recognition / "manifest.json")
        observed = io.read(recognition / "recording.contract.json", m["recording_sha256"])
        generation = io.read(recognition / "native-dialogue.raw.json", m["generation_file_sha256"])
        validate_moss_contract(observed, source_language=native["source_language"], supplementary=True)
        nh = observed["native_dialogue"]
        expected_d = round((w["end_sample"] - w["start_sample"]) / policy.RATE, 6)
        require(m["key"]["media_sha256"] == crop_sha
                and observed["source"]["content_sha256"] == crop_sha
                and m["key"]["resource"] == resources["asr"]
                and observed["model_provenance"]["resource_identity"] == resources["asr"]
                and m["audio_sha256"] == nh["audio_sha256"]
                and m["decoded_duration_s"] == nh["decoded_duration_s"] == expected_d
                and nh["generation_sha256"] == _digest(generation),
                "moss_crop_receipt_mismatch")
        other = independent[uid]
        require(other["duration_s"] == expected_d and other["language"] == native["source_language"],
                "challenger_crop_binding_mismatch")
        mixed, invalid_m = runtime.project(observed["utterances"], w)
        alternate, invalid_a = runtime.project(other["segments"], w, independent=True)
        expected_body = {"window": w, "crop_sha256": crop_sha,
            "moss_generation_sha256": nh["generation_sha256"],
            "moss_disposition": nh["supplementary_observation"], "moss": mixed,
            "independent": alternate, "invalid_moss": invalid_m, "invalid_independent": invalid_a}
        require(body == expected_body, "crop_projection_mismatch")
        cases.append(body)
        span = [w["start_sample"]/policy.RATE, w["end_sample"]/policy.RATE]
        pairs = sum(policy.paired(row, alternate, span, native["source_language"]) is not None
                    for row in mixed)
        trace.append({"case_id": uid, "interval": span,
                      "moss_status": nh["supplementary_observation"]["status"],
                      "moss_projected": len(mixed), "challenger_projected": len(alternate),
                      "moss_rejected_projection": len(invalid_m), "challenger_rejected_projection": len(invalid_a),
                      "ordinary_unique_lexical_pairs": pairs,
                      "generation_file_sha256": m["generation_file_sha256"],
                      "observation_sha256": policy.digest(body)})
    require(policy.digest(cases) == acquisition["case_observations_sha256"],
            "case_observation_inventory_mismatch")
    rows, decisions = policy.reconcile(native, cases, tracks["speech"], overlaps)
    require(acquisition["moss_dispositions"] == [{"case_id": c["window"]["id"],
        "observation": c["moss_disposition"]} for c in cases], "moss_disposition_mismatch")
    voice_advice = []
    if resources.get("source_voice"):
        targets = policy.voice_targets(native, tracks["speech"], tracks["music"], tracks["singing"], overlaps)
        profiles = policy.voice_target_profiles(native, tracks["speech"], tracks["music"], tracks["singing"], overlaps)
        profiles = {r["id"]: profiles[r["id"]] for r in targets}
        if targets:
            vkey, vectors = worker_receipt(io, run / "voice.json", resources["source_voice"])
            require(vkey["item_ids"] == [r["id"] for r in targets]
                    and set(vectors) == set(profiles), "voice_inventory_mismatch")
            voice_advice = policy.voice_advice(targets, vectors, provisional_ids={
                uid for uid, p in profiles.items() if p["provisional_eligible"]})
        rows, voice_decisions = policy.apply_voice_advice(native, rows, voice_advice)
        decisions += voice_decisions
        require(io.read(run / "voice-advice.json") == {"target_ids": [r["id"] for r in targets],
                    "profiles": profiles, "advice": voice_advice, "decisions": voice_decisions}
                and acquisition["voice_profiles"] == profiles, "voice_projection_mismatch")
    require(acquisition["voice_advice"] == voice_advice
            and decisions == ledger["decisions"]
            and runtime.row_projection(rows) == runtime.row_projection(selected["utterances"]),
            "interpretation_replay_mismatch")
    require(io.read(run / "interpretation.json") == ledger, "retained_interpretation_mismatch")
    detail["admitted_rows"] = [{"id": r["id"], "lineage": r["source_lineage"]}
                               for r in rows if r.get("source_lineage")]
    result.update(crop_receipts_verified=len(cases), moss_dispositions=counts(c["moss_disposition"]["status"] for c in cases),
        moss_projected=sum(x["moss_projected"] for x in trace),
        challenger_projected=sum(x["challenger_projected"] for x in trace),
        ordinary_unique_lexical_pairs=sum(x["ordinary_unique_lexical_pairs"] for x in trace),
        voice_advice=len(voice_advice), admitted_decisions=len(decisions),
        decision_kinds=counts(x["kind"] for x in decisions), source_projection_replayed=True,
        per_crop_cost_status="not_inferred_from_count_or_duration")
    return result


def owner_trace(native, selected, report, detail, mapping):
    """Structural case association only, with complete supplied native owners."""
    ids = {r["id"]: r for r in native["utterances"]}
    chosen = {r["id"]: r for r in selected["utterances"]}
    cases = []
    windows = detail.get("windows")
    deferred = detail.get("deferred")
    for case in mapping:
        label = case["id"]
        require(label in ("F12", "F14", "omission-1", "omission-2",
                          "control-ordinary", "control-masked", "control-overlap", "control-timing"),
                "unregistered_case")
        owners = case.get("owner_ids", [])
        require(isinstance(owners, list) and len(owners) == len(set(owners))
                and set(owners) <= set(ids), "unknown_case_owner")
        span = case["interval"]
        require(policy.union([span], report["decoded_duration_s"]) == [span], "invalid_case_interval")
        # Every owner membership must be fixed from the original audit or
        # source-only selection, not inferred from a successful English repair.
        related = [w for w in (windows or []) if policy.overlap(span, [
            w["start_sample"]/policy.RATE, w["end_sample"]/policy.RATE]) > 0]
        reasons = [r for w in related for r in w["reasons"]
                   if policy.overlap(span, r["interval"]) > 0 or set(owners)&set(r["native_ids"])]
        outside = [r for r in (deferred or []) if policy.overlap(span, r["interval"]) > 0
                   or set(owners)&set(r["native_ids"])]
        activity = detail.get("activity_tracks")
        cases.append({"id": label, "interval": span, "owner_ids": owners,
            "native_geometry_overlap_s": policy.covered(span, report["observed_event_intervals"]),
            "detector_activity_overlap_s": ({k: policy.covered(span, policy.union(v, report["decoded_duration_s"]))
                for k, v in activity.items()} if activity is not None else None),
            "recovery_receipts_available": windows is not None,
            "intersecting_crop_ids": [w["id"] for w in related] if windows is not None else None,
            "selected_reason_kinds": counts(r["kind"] for r in reasons) if windows is not None else None,
            "deferred_reason_kinds": counts(r["kind"] for r in outside) if deferred is not None else None,
            "unchanged_native_source_owners": sum(uid in chosen and runtime.row_projection([ids[uid]])
                == runtime.row_projection([chosen[uid]]) for uid in owners),
            "independent_acoustic_truth": "unresolved"})
    detail["case_associations"] = cases
    return {"mapped_cases": len(cases), "cases": [{"id": c["id"], "owner_count": len(c["owner_ids"]),
        "crop_count": len(c["intersecting_crop_ids"]) if c["intersecting_crop_ids"] is not None else None,
        "selected_reason_kinds": c["selected_reason_kinds"], "deferred_reason_kinds": c["deferred_reason_kinds"],
        "independent_acoustic_truth": "unresolved"} for c in cases]}


def editorial_boundary(io, private_path, family, native, report, detail):
    doc = io.read(private_path, B4_PRIVATE)
    stream = 2 if family == "retained-family-03" else 4
    tracks = doc["families"][family]["tracks"]
    matches = [r["observation"] for r in tracks if r["stream"] == stream]
    require(len(matches) == 1, "b4_track_inventory_mismatch")
    obs = matches[0]
    require(obs["media_sha256"] == native["source"]["content_sha256"]
            and obs["selected_audio_ordinal"] == native["source"]["selected_audio_stream"]
            and obs["selected_subtitle_global_index"] == stream,
            "b4_media_binding_mismatch")
    cues = obs["cues"]
    require(len(cues) == (211 if stream == 2 else 322), "b4_packet_count_mismatch")
    spans = report["observed_event_intervals"]
    require(bool(spans), "no_timed_native_events")
    no_overlap = [c for c in cues if policy.covered([c["start_s"], c["end_s"]], spans) == 0]
    early = [c for c in cues if c["end_s"] <= spans[0][0]]
    # Container PTS and decoded audio clocks have not been calibrated.
    activity = detail.get("activity_tracks")
    early_geometry = []
    for c in early:
        span = [c["start_s"], c["end_s"]]
        early_geometry.append({"packet_sha256": c["packet_sha256"], "interval": span,
            "detector_overlap_s": ({k: policy.covered(span, policy.union(v, report["decoded_duration_s"]))
                for k, v in activity.items()} if activity is not None else None)})
    detail["editorial_opening_geometry"] = early_geometry
    return {"stream": stream, "cues": len(cues), "no_native_overlap": len(no_overlap),
            "before_first_native_event": len(early), "first_native_start_s": spans[0][0],
            "first_editorial_start_s": min(c["start_s"] for c in cues),
            "activity_available": activity is not None, "clock_calibration": "unmeasured",
            "omitted_speech_verified": False}


def downstream(io, root, selected, report, family, detail):
    require(selected["source_quality"] == report, "source_quality_selection_binding_mismatch")
    projected = review_uncertainty.bind_review_uncertainty(selected["utterances"], report)
    result = {"quality_schema": report.get("schema"),
        "retained_uncertainty_rows": sum(bool(r.get("review_source_uncertainty")) for r in selected["utterances"]),
        "current_adapter_uncertainty_rows": sum(bool(r.get("review_source_uncertainty")) for r in projected),
        "adapter_projection_is_not_model_exposure": True, "artifact_states": {}}
    for kind, name in (("source_quality", "source-quality.json"),
                       ("canonical_source", "canonical-source.contract.json"),
                       ("refined", "refined.contract.json"),
                       ("selected", "translated.contract.json"),
                       ("render_metadata", "subtitles.metadata.json")):
        p = root / name
        if not p.is_file():
            result["artifact_states"][kind] = "missing"
            continue
        doc = io.read(p)
        receipt = provenance.resolve(root, p, kind)
        state = receipt["state"]
        if kind == "source_quality" and doc != report:
            state = "content_mismatch"
        if kind in ("canonical_source", "refined"):
            runtime.validate_interpretation(doc)
            if runtime.row_projection(doc["utterances"]) != runtime.row_projection(selected["utterances"]):
                state = "source_projection_mismatch"
        result["artifact_states"][kind] = state
    meta = io.read(root / "subtitles.metadata.json")
    selected_sha = FAMILIES[family][2]
    def bound_to_selected(receipt):
        return receipt["state"] == "verified" and any(
            v.get("state") == "verified" and v.get("artifact_sha256") == selected_sha
            for v in receipt.get("inputs", []))
    result["render_metadata_bound_to_selected"] = bound_to_selected(
        provenance.resolve(root, root / "subtitles.metadata.json", "render_metadata"))
    result["delivery"] = {}
    for fmt, key in (("ass", "cue_lineage"), ("srt", "srt_cue_lineage")):
        value = meta.get("files", {}).get(fmt)
        if not value:
            result["delivery"][fmt] = {"status": "unavailable"}
            continue
        p = root / Path(value).name
        io.observe(p)
        receipt = provenance.resolve(root, p, fmt)
        lineage = meta.get(key, [])
        result["delivery"][fmt] = {"provenance_state": receipt["state"],
            "bound_to_exact_selected": bound_to_selected(receipt),
            "lineage_occurrences": len({x["occurrence_id"] for x in lineage}),
            "displayed_occurrences": len({x["occurrence_id"] for x in lineage if x["disposition"] == "displayed"}),
            "disposition_rows": counts(x["disposition"] for x in lineage),
            "artifact_sha256": io.files[str(p.resolve(strict=True))]}
        # Store only owner/disposition geometry, not English or literal source.
        detail[fmt + "_lineage"] = [{k: x.get(k) for k in (
            "occurrence_id", "unit_occurrence_ids", "display_event_id",
            "effective_event_interval", "display_interval", "disposition")} for x in lineage]
    if family == "retained-family-03":
        cp = io.read(root / "translation-review.checkpoint.json", CHECKPOINT)
        require(cp["schema"] == "native-review-progress/v6", "review_schema_mismatch")
        from nvidia_transcribe.review_projection import replay_comparisons
        replay_comparisons(selected, cp)
        result["retained_review_replay"] = "verified_selected_comparison_projection"
    return result


def run(spec, mapping, out):
    require(set(spec["families"]) <= set(FAMILIES), "unregistered_family")
    require(isinstance(mapping, list) and len(mapping) <= 8
            and len({c["id"] for c in mapping}) == len(mapping), "case_map_shape")
    io = Inputs()
    public = {"schema": "nemovox-c1-retained-audit/v1", "new_model_calls": 0, "families": {}}
    private = {"schema": "nemovox-c1-private-geometry/v1", "families": {}}
    for family, (media_sha, native_sha, selected_sha) in FAMILIES.items():
        entry = spec["families"].get(family)
        res = public["families"][family] = {}
        det = private["families"][family] = {}
        if entry is None:
            res["status"] = "unavailable"
            continue
        try:
            native = io.read(entry["native"], native_sha)
            selected = io.read(entry["selected"], selected_sha)
            root = Path(entry["output"]).resolve(strict=True)
            require(root / "translated.contract.json" == Path(entry["selected"]).resolve(strict=True),
                    "output_selected_binding_mismatch")
            require(native["source"]["content_sha256"] == selected["source"]["content_sha256"] == media_sha
                    and native["source"]["selected_audio_stream"] == selected["source"]["selected_audio_stream"]
                    and native["source_language"] == selected["source_language"] == "zh",
                    "recording_media_binding_mismatch")
            validate_moss_contract(native)
            runtime.validate_interpretation(selected)
            validate_translated_rows(selected["utterances"], selected.get("translation") or {})
            res.update(status="authenticated_contracts", native_sha256=native_sha, selected_sha256=selected_sha)
        except FileNotFoundError:
            res["status"] = "unavailable"
            continue
        except (ValueError, OSError, KeyError, TypeError) as exc:
            res.update(status="unqualified", reason=failure(exc))
            continue
        if entry.get("media"):
            attempt(res, "media", lambda: {"sha256": io.observe(entry["media"], media_sha)})
        else:
            res["media"] = {"status": "not_rehashed", "basis": "accepted_B4_media_identity"}
        report = assess_native_dialogue(native)
        res["native_geometry"] = {k: report[k] for k in (
            "decoded_duration_s", "event_count", "observed_event_union_s", "uncovered_duration_s",
            "speech_recall_verified", "speaker_identity_verified")}
        res["native_geometry"]["uncovered_intervals"] = len(report["uncovered_intervals"])
        res["native_geometry"]["untimed_events"] = len(report["untimed_event_ids"])
        activity = None
        try:
            activity = activity_receipt(io, root, native)
            report = assess_native_dialogue(native, activity)
            det["activity_tracks"] = activity["event_intervals"]
            res["activity"] = {"status": "authenticated_retained_projection",
                "detector_summary": {k:v for k,v in report["activity"].items() if k.endswith("_s")},
                "nominations": len(report["investigation_nominations"])}
        except FileNotFoundError:
            res["activity"] = {"status": "unavailable"}
        except (ValueError, OSError, KeyError, TypeError) as exc:
            res["activity"] = {"status": "unqualified", "reason": failure(exc)}
        if activity is not None and selected.get("source_interpretation") is not None:
            attempt(res, "recovery", lambda: recovery(io, root, native, selected, activity, report, det))
            if "nomination_summary" in det:
                res["nomination_summary"] = det["nomination_summary"]
            res["retained_crop_trace_count"] = len(det.get("crop_trace", []))
        else:
            res["recovery"] = {"status": "unavailable", "basis": "activity_or_interpretation_missing"}
        if family == "retained-family-03":
            attempt(res, "case_association", lambda: owner_trace(native, selected, report, det, mapping))
        if spec.get("b4_private"):
            attempt(res, "editorial_boundary", lambda: editorial_boundary(
                io, spec["b4_private"], family, native, report, det))
        else:
            res["editorial_boundary"] = {"status": "unavailable", "basis": "reuse_B4_public_geometry"}
        # A retained source-quality report includes additional recovery fields.
        # Reproduce its native geometry, then use exact selected report for
        # read-only downstream joins; never substitute a recomputed report.
        quality = selected.get("source_quality")
        if isinstance(quality, dict):
            res["retained_quality"] = {"schema": quality.get("schema"),
                "applied_corrections": quality.get("applied_corrections"),
                "native_geometry_matches": all(quality.get(k) == report.get(k) for k in (
                    "source_identity", "audio_sha256", "event_count", "observed_event_intervals",
                    "uncovered_intervals", "investigation_nominations"))}
            attempt(res, "downstream", lambda: downstream(io, root, selected, quality, family, det))
        else:
            res["downstream"] = {"status": "unavailable"}
    public["preservation"] = io.preserved()
    private["consumed_file_commitments"] = io.files
    for filename, value in (("trace.json", public), ("private-detail.json", private)):
        with (out / filename).open("x", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")


def self_test():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "input.json"
        p.write_text('{"a": 1}', encoding="utf-8")
        io = Inputs()
        assert io.read(p, sha(p)) == {"a": 1}
        assert io.preserved() == {"consumed_files": 1, "changed_or_missing": 0,
                                  "changed_during_read": 0}
        p.write_text("{}", encoding="utf-8")
        assert io.preserved()["changed_or_missing"] == 1
        try:
            io.read(p, "0"*64)
        except ValueError as exc:
            assert str(exc) == "input_hash_mismatch"
        else:
            raise AssertionError("accepted bad digest")
        assert io.preserved()["changed_during_read"] == 1
        p.write_text('{"a": 1}', encoding="utf-8")
        assert io.preserved()["changed_or_missing"] == 0
        assert io.preserved()["changed_during_read"] == 1
    assert policy.covered([1., 3.], [[0., 2.], [2.5, 4.]]) == 1.5
    result = {}
    attempt(result, "missing", lambda: Path("/dev/null/not-a-file").read_text())
    assert result["missing"]["status"] in ("unavailable", "unqualified")
    print("C1 diagnostic helper self-test passed")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path)
    p.add_argument("--case-map", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
        return
    require(args.inputs is not None and args.output is not None, "missing_inputs_or_output")
    spec = json.loads(args.inputs.read_text(encoding="utf-8"))
    mapping = json.loads(args.case_map.read_text(encoding="utf-8")) if args.case_map else []
    args.output.mkdir(mode=0o700, exist_ok=False)
    run(spec, mapping, args.output)


if __name__ == "__main__":
    main()

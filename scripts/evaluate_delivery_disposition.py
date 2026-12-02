"""Frozen, offline issue 54 A evaluation. No media decoding or model calls.

Only this diagnostic adapter uses temporary renderer row flags. No production
path or selected contract is changed. A successful execution is not promotion.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
from unittest.mock import patch

from nvidia_transcribe import connected_units, subtitles
from nvidia_transcribe.moss_recording import validate_moss_contract
from nvidia_transcribe.source_assessment import _source_identity
from nvidia_transcribe.source_recovery_runtime import validate_interpretation
from nvidia_transcribe.speech_activity import _normalize
from scripts.delivery_disposition import POLICIES, SKIP_FIELDS, decisions, ids

BASE = "9a0c7e4c1fcb5b663af7d89379eec65a2cde52bc"
SCHEMA = "nemovox-delivery-experiment/v1"
INPUTS = {"contract", "config", "recording", "activity", "observations", "confirmations"}
LABELS = {"dialogue", "song_only_ineligible", "mixed_or_uncertain", "other_or_unassessed"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")


def valid_digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def exact_source(expected):
    root = Path(__file__).resolve().parents[1]
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if actual != expected or not re.fullmatch("[0-9a-f]{40}", expected):
        raise ValueError("Unexpected candidate commit")
    for module, path in ((subtitles, root / "src/nvidia_transcribe/subtitles.py"),
                         (connected_units, root / "src/nvidia_transcribe/connected_units.py")):
        if Path(module.__file__).resolve() != path:
            raise ValueError("Wrong production import")
    return {"head": actual, "root": str(root), "renderer_sha256": sha(subtitles.__file__),
            "runner_sha256": sha(__file__), "policy_sha256": sha(Path(__file__).with_name("delivery_disposition.py"))}


def freeze(spec_path, output, expected):
    source = exact_source(expected)
    spec = read(spec_path)
    if set(spec) != {"cases"} or not isinstance(spec["cases"], list) or not spec["cases"]:
        raise ValueError("Expected nonempty cases list")
    cases = []
    seen = set()
    for case in spec["cases"]:
        if set(case) != {"case_id", "exposure", "selection_basis", "episode_stem", "files"}:
            raise ValueError("Unexpected case fields; no evaluation labels in generation spec")
        cid = case["case_id"]
        if not isinstance(cid, str) or not re.fullmatch("[A-Za-z0-9_-]{1,80}", cid) or cid in seen:
            raise ValueError("Invalid or duplicate case ID")
        seen.add(cid)
        if case["exposure"] not in {"development_exposed", "independent", "unknown"}:
            raise ValueError("Explicit exposure required")
        if not isinstance(case["selection_basis"], str) or not case["selection_basis"].strip():
            raise ValueError("Selection basis required")
        stem = case["episode_stem"]
        if not isinstance(stem, str) or not stem or Path(stem).name != stem or stem in {".", ".."}:
            raise ValueError("Unsafe output stem")
        files = case["files"]
        if not {"contract", "config"} <= set(files) <= INPUTS:
            raise ValueError("Unknown or missing input files")
        if ("activity" in files or "confirmations" in files) and "recording" not in files:
            raise ValueError("Activity/confirmation requires original recording contract")
        bound = {}
        for name, value in files.items():
            p = Path(value).expanduser()
            if not p.is_absolute():
                p = Path(spec_path).resolve().parent / p
            p = p.resolve(strict=True)
            if not p.is_file():
                raise ValueError("Input is not a regular file")
            bound[name] = {"path": str(p), "sha256": sha(p)}
        cases.append({**case, "files": bound})
    if Path(output).exists():
        raise FileExistsError(output)
    write(output, {"schema": SCHEMA, "source": source, "spec_sha256": sha(spec_path),
                   "policies": list(POLICIES), "cases": cases})
    return sha(output)


def bound_inputs(case):
    values = {}
    for key, item in case["files"].items():
        p = Path(item["path"])
        if sha(p) != item["sha256"]:
            raise ValueError("Frozen input bytes changed: " + key)
        values[key] = read(p)
    return values


def admit(contract, recording, raw):
    """Authenticate the activity against original source, not a translated label."""
    validate_interpretation(contract)
    if recording is None:
        if raw is not None:
            raise ValueError("No original recording for detector")
        return [], None, None
    validate_moss_contract(recording)
    native = recording["native_dialogue"]
    source = recording["source"]
    if (contract.get("native_dialogue") != native or contract.get("source") != source or
            contract.get("source_language") != recording.get("source_language") or
            not valid_digest(native.get("audio_sha256")) or
            not valid_digest(source.get("content_sha256"))):
        raise ValueError("Recording and selected contract identity mismatch")
    ledger = contract.get("source_interpretation")
    origin = _source_identity(recording)
    if ledger:
        if ledger.get("native_source_identity") != origin or ledger.get("native_utterances") != recording["utterances"]:
            raise ValueError("Selected source ledger does not bind recording")
    elif _source_identity(contract) != origin:
        raise ValueError("Selected source not identical to original observation")
    if raw is None:
        return recording["utterances"], None, native["decoded_duration_s"]
    key, activity = raw["key"], raw["activity"]
    duration = native["decoded_duration_s"]
    if (key["media_sha256"] != source["content_sha256"] or
            key["audio_sha256"] != native["audio_sha256"] or
            key["stream"] != source["selected_audio_stream"] or
            key["decoded_duration_s"] != duration or not key["resource"]):
        raise ValueError("Raw detector receipt not bound to original audio")
    normalized = _normalize(raw["raw"], duration=duration, audio_sha=native["audio_sha256"],
                            identity=key["resource"])
    if normalized != activity:
        raise ValueError("Raw/normalized detector observation mismatch")
    quality = contract.get("source_quality") or {}
    if quality.get("audio_sha256") not in (None, native["audio_sha256"]):
        raise ValueError("Source-quality audio identity mismatch")
    if quality.get("source_identity") not in (None, origin):
        raise ValueError("Source-quality origin mismatch")
    summary = quality.get("activity") or {}
    if summary.get("status") == "observed" and summary.get("resource_identity") != key["resource"]:
        raise ValueError("Detector resource disagrees with retained quality report")
    return recording["utterances"], normalized["event_intervals"], duration


def admit_confirmations(doc, recording, rows):
    """Structural admission only; observer qualification and independence are audited."""
    if doc is None:
        return {}
    if (recording is None or set(doc) != {"schema", "audio_sha256", "observations"} or
            doc["schema"] != "nemovox-source-modality-observation/v1" or
            doc["audio_sha256"] != recording["native_dialogue"]["audio_sha256"]):
        raise ValueError("Confirmation recording mismatch")
    if not isinstance(doc["observations"], list):
        raise ValueError("Expected observations list")
    by_id = {r["id"]: r for r in rows}
    found = {}
    for item in doc["observations"]:
        uid = item["occurrence_id"]
        if (uid in found or uid not in by_id or item["interval"] != connected_units.interval(by_id[uid])
                or item["interval"] is None or item["source_only"] is not True
                or item["modality"] not in LABELS or not valid_digest(item["artifact_sha256"])
                or not isinstance(item["method"], str) or not item["method"].strip()
                or not isinstance(item["observer"], str) or not item["observer"].strip()):
            raise ValueError("Unbound or incomplete independent modality observation")
        found[uid] = item
    return found


def physical_events(result, fmt, config):
    """Reconcile actual serialized events against one record per physical display ID."""
    key = "cue_lineage" if fmt == "ass" else "srt_cue_lineage"
    grouped = defaultdict(list)
    for row in result[key]:
        if row["disposition"] == "displayed":
            grouped[row["display_event_id"]].append(row)
    expected = []
    stats = []
    for eid, rows in grouped.items():
        row = rows[0]
        owners = row["display_occurrence_ids"]
        if (len(set(owners)) != len(owners) or
                Counter(r["occurrence_id"] for r in rows) != Counter(owners) or
                any(r["display_interval"] != row["display_interval"] or r["text"] != row["text"]
                    or r["display_occurrence_ids"] != owners or r["lane"] != row["lane"]
                    or r["ass_position"] != row["ass_position"] for r in rows)):
            raise ValueError("Inconsistent physical display lineage")
        s, e = row["display_interval"]
        if e <= s:
            raise ValueError("Nonpositive physical dwell")
        lines = subtitles.wrap_subtitle_lines(row["text"], config.max_chars, config.max_lines)
        wrapped = "\n".join(lines)
        if fmt == "srt":
            expected.append((subtitles._srt_timestamp(s), subtitles._srt_timestamp(e), wrapped))
        else:
            pos = row["ass_position"]
            tag = (r"{\an5\pos(" + f"{pos[0]},{pos[1]}" + ")}") if pos else ""
            style = "Main" if pos or row["lane"] == 0 else "Top" if row["lane"] == 1 else "TopAlt"
            expected.append((str(row["lane"]), subtitles._ass_timestamp(s),
                             subtitles._ass_timestamp(e), style, tag + subtitles._ass_escape(wrapped)))
        stats.append({"event_id": eid, "owners": owners, "start_s": s, "end_s": e,
                      "visible_characters": sum(len(line) for line in lines),
                      "line_lengths": [len(line) for line in lines],
                      "cps": sum(len(line) for line in lines) / (e - s),
                      "lane": row["lane"], "ass_bounds": row["ass_bounds"]})
    content = Path(result["outputs"][fmt]).read_text(encoding="utf-8")
    if fmt == "srt":
        actual = []
        for idx, block in enumerate(re.split(r"\n\s*\n", content.strip()) if content.strip() else [], 1):
            lines = block.splitlines()
            if lines[0] != str(idx):
                raise ValueError("Unexpected physical SRT index")
            start, end = lines[1].split(" --> ")
            actual.append((start, end, "\n".join(lines[2:])))
    else:
        actual = []
        for line in content.splitlines():
            if line.startswith("Dialogue: "):
                fields = line[10:].split(",", 9)
                if len(fields) != 10:
                    raise ValueError("Malformed ASS event")
                actual.append((fields[0], fields[1], fields[2], fields[3], fields[9]))
    if Counter(actual) != Counter(expected):
        raise ValueError("Physical event text/time/layer/position differs from lineage: " + fmt)
    return sorted(stats, key=lambda r: (r["start_s"], r["event_id"]))


def render_arm(contract, config, observations, excluded, out, stem):
    """Use the actual full renderer; temporary flags only at cue construction.

    Original full rows remain visible to selected-unit/source validation,
    scheduler and lineage. The copied cue-building rows preserve original
    order, so deletion cannot manufacture adjacency. No global/persisted
    contract mutation, no renderer replacement, no sidecar writes.
    """
    known = set(ids(contract["utterances"]))
    if not excluded <= known:
        raise ValueError("Unknown exclusion ID")
    saved = deepcopy(contract)
    original = subtitles.build_display_cues

    def scoped(rows, **kwargs):
        if list(rows) != contract["utterances"]:
            raise ValueError("Unexpected cue-construction input")
        projection = [{**r, "overlay_suppressed": True} if r["id"] in excluded else r
                      for r in rows]
        return original(projection, **kwargs)

    if excluded:
        with patch.object(subtitles, "build_display_cues", scoped):
            result = subtitles.render_subtitles(contract, output_dir=out, episode_stem=stem,
                                               config=config, presentation_observations=observations)
    else:
        result = subtitles.render_subtitles(contract, output_dir=out, episode_stem=stem,
                                           config=config, presentation_observations=observations)
    if contract != saved:
        raise ValueError("Selected contract mutated by rendering")
    physical = {}
    accounting = {}
    for fmt, key in (("ass", "cue_lineage"), ("srt", "srt_cue_lineage")):
        physical[fmt] = physical_events(result, fmt, config)
        states = defaultdict(list)
        for line in result[key]:
            uid = line["occurrence_id"]
            if uid not in known or uid in excluded or set(line["display_occurrence_ids"]) & excluded:
                raise ValueError("Excluded/unknown occurrence leaked into renderer lineage")
            states[uid].append(line["disposition"])
        accounting[fmt] = []
        for row in contract["utterances"]:
            uid = row["id"]
            status = states.get(uid)
            if not status:
                status = (["experiment_excluded"] if uid in excluded else
                          ["preexisting_renderer_skip"] if any(row.get(k) for k in SKIP_FIELDS) else
                          ["preexisting_empty_text"] if not subtitles._select_utterance_display_text(row) else
                          ["unexplained_missing"])
            accounting[fmt].append({"occurrence_id": uid, "dispositions": status})
    return {"result": result, "physical": physical, "accounting": accounting,
            "output_sha256": {f: sha(p) for f, p in result["outputs"].items()}}


def compare_arm(baseline, arm):
    summary = {}
    for fmt, key in (("ass", "cue_lineage"), ("srt", "srt_cue_lineage")):
        def shown(report):
            return {r["occurrence_id"] for r in report["accounting"][fmt] if "displayed" in r["dispositions"]}
        before, after = shown(baseline), shown(arm)
        excluded = {r["occurrence_id"] for r in arm["accounting"][fmt]
                    if "experiment_excluded" in r["dispositions"]}
        def text_inventory(report):
            inventory = defaultdict(list)
            for r in report["result"][key]:
                if r["disposition"] == "displayed":
                    inventory[r["occurrence_id"]].append((r["text"], r["display_occurrence_ids"],
                                                          r.get("display_text_segments")))
            return inventory
        old_text, new_text = text_inventory(baseline), text_inventory(arm)
        summary[fmt] = {"baseline_displayed": sorted(before), "candidate_displayed": sorted(after),
                        "excluded": sorted(excluded), "newly_displayed": sorted(after - before),
                        "unexpected_lost_display": sorted(before - after - excluded),
                        "retained_text_or_group_changed": sorted(uid for uid in before & after
                                                                if old_text[uid] != new_text[uid]),
                        "unexplained_missing": [r["occurrence_id"] for r in arm["accounting"][fmt]
                                                if "unexplained_missing" in r["dispositions"]]}
    return summary


def run(frozen, expected_digest, output, expected):
    if sha(frozen) != expected_digest:
        raise ValueError("Freeze digest mismatch")
    doc = read(frozen)
    source = exact_source(expected)
    if (doc["schema"] != SCHEMA or doc["source"] != source or doc["policies"] != list(POLICIES)):
        raise ValueError("Frozen execution identity mismatch")
    output = Path(output)
    output.mkdir()
    report = {"schema": SCHEMA, "source": source, "freeze_sha256": expected_digest, "cases": []}
    failed = False
    for case in doc["cases"]:
        case_out = output / case["case_id"]
        case_out.mkdir()
        entry = {"case_id": case["case_id"], "exposure": case["exposure"],
                 "contract_sha256": case["files"]["contract"]["sha256"], "arms": {}}
        report["cases"].append(entry)
        try:
            data = bound_inputs(case)
            contract = data["contract"]
            if (contract.get("translation_review") or {}).get("status") == "completed_with_errors":
                raise ValueError("Failed required review is not a successful selected-input fixture")
            rows = contract["utterances"]
            native, tracks, duration = admit(contract, data.get("recording"), data.get("activity"))
            confirmations = admit_confirmations(data.get("confirmations"), data.get("recording"), rows)
            ledger = decisions(rows, tracks=tracks, duration=duration,
                               native_rows=native, confirmations=confirmations)
            config = subtitles.SubtitleConfig(**data["config"])
            entry.update(detector_admitted=tracks is not None, confirmation_count=len(confirmations),
                         independent_confirmation_available=bool(confirmations),
                         decision_ledger=ledger)
            baseline = None
            for name in POLICIES:
                excluded = {r["occurrence_id"] for r in ledger if r["arms"][name]}
                t0 = time.perf_counter()
                try:
                    first = render_arm(contract, config, data.get("observations"), excluded,
                                       case_out / name / "first", case["episode_stem"])
                    repeat = render_arm(contract, config, data.get("observations"), excluded,
                                        case_out / name / "repeat", case["episode_stem"])
                    reproducible = (first["output_sha256"] == repeat["output_sha256"] and
                                    all(first["result"][k] == repeat["result"][k]
                                        for k in ("cue_lineage", "srt_cue_lineage")) and
                                    first["physical"] == repeat["physical"] and
                                    first["accounting"] == repeat["accounting"])
                    if name == "retain":
                        baseline = first
                    delta = compare_arm(baseline, first) if baseline is not None else None
                    structural = bool(delta and reproducible and all(
                        not (x["unexpected_lost_display"] or x["retained_text_or_group_changed"] or
                             x["unexplained_missing"]) for x in delta.values()))
                    entry["arms"][name] = {"status": "executed", "excluded": sorted(excluded),
                                           "first": first, "repeat": repeat,
                                           "reproducible": reproducible, "structural_pass": structural,
                                           "delta": delta, "wall_s": time.perf_counter() - t0}
                except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
                    failed = True
                    entry["arms"][name] = {"status": "error", "error": repr(exc),
                                           "wall_s": time.perf_counter() - t0}
            bound_inputs(case)  # reauthenticate all original bytes after rendering
            entry["status"] = "executed"
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            entry.update(status="error", error=repr(exc))
            failed = True
        write(case_out / "case-report.json", entry)
    if exact_source(expected) != source or sha(frozen) != expected_digest:
        raise ValueError("Execution identity or freeze changed")
    write(output / "report.json", report)
    return 1 if failed or any(
        a.get("structural_pass") is not True
        for c in report["cases"] for a in c["arms"].values()) else 0


def score(report_path, labels_path, output):
    """Post-hoc scoring only; never imported by policy or renderer."""
    report, labels = read(report_path), read(labels_path)
    if (report["schema"] != SCHEMA or labels["schema"] != "nemovox-delivery-evaluation/v1"
            or labels["freeze_sha256"] != report["freeze_sha256"]):
        raise ValueError("Evaluation labels not bound to frozen experiment")
    cases = {c["case_id"]: c for c in report["cases"]}
    lookup = {}
    for row in labels["labels"]:
        case = cases[row["case_id"]]
        key = (row["case_id"], row["occurrence_id"])
        if (key in lookup or row["contract_sha256"] != case["contract_sha256"] or
                row["occurrence_id"] not in {x["occurrence_id"] for x in case.get("decision_ledger", [])}
                or row["label"] not in LABELS or not row["basis"] or not row["assessor"]):
            raise ValueError("Unbound or duplicate outcome assessment")
        lookup[key] = row
    results = []
    for case in report["cases"]:
        cid = case["case_id"]
        def label(uid):
            return lookup.get((cid, uid), {}).get("label", "other_or_unassessed")
        for name, arm in case["arms"].items():
            if arm["status"] != "executed" or arm["delta"] is None:
                continue
            for fmt, d in arm["delta"].items():
                before, after, excluded = map(set, (d["baseline_displayed"], d["candidate_displayed"], d["excluded"]))
                songs = {uid for uid in before if label(uid) == "song_only_ineligible"}
                dialogue = {uid for uid in before if label(uid) == "dialogue"}
                mixed = {uid for uid in before if label(uid) == "mixed_or_uncertain"}
                only_dialogue = [e for e in arm["first"]["physical"][fmt]
                                 if all(label(uid) == "dialogue" for uid in e["owners"])]
                results.append({"case_id": cid, "exposure": case["exposure"], "policy": name, "format": fmt,
                                "baseline_supported_song_opportunities": sorted(songs),
                                "supported_song_excluded": sorted(songs & excluded - after),
                                "supported_song_retained": sorted(songs & after),
                                "known_dialogue_lost": sorted(dialogue - after),
                                "mixed_or_uncertain_lost": sorted(mixed - after),
                                "excluded_unassessed": sorted(uid for uid in excluded
                                                             if label(uid) == "other_or_unassessed"),
                                "excluded_dialogue_or_mixed": sorted(uid for uid in excluded
                                                                   if label(uid) in {"dialogue", "mixed_or_uncertain"}),
                                "newly_displayed": d["newly_displayed"],
                                "newly_displayed_known_song": sorted(uid for uid in after - before
                                                                    if label(uid) == "song_only_ineligible"),
                                "owner_label_counts": dict(Counter(label(x["occurrence_id"])
                                                                   for x in case["decision_ledger"])),
                                "pure_dialogue_events": len(only_dialogue),
                                "pure_dialogue_above_18_20_22_cps": [sum(e["cps"] > t for e in only_dialogue)
                                                                    for t in (18, 20, 22)],
                                "structural_pass": arm["structural_pass"]})
    write(output, {"schema": SCHEMA, "report_sha256": sha(report_path),
                   "labels_sha256": sha(labels_path), "results": results})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--spec", required=True, type=Path)
    f.add_argument("--output", required=True, type=Path)
    f.add_argument("--expected-commit", required=True)
    r = sub.add_parser("run")
    r.add_argument("--freeze", required=True, type=Path)
    r.add_argument("--freeze-sha256", required=True)
    r.add_argument("--output", required=True, type=Path)
    r.add_argument("--expected-commit", required=True)
    s = sub.add_parser("score")
    s.add_argument("--report", required=True, type=Path)
    s.add_argument("--labels", required=True, type=Path)
    s.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if args.command == "freeze":
        print(freeze(args.spec, args.output, args.expected_commit))
    elif args.command == "run":
        raise SystemExit(run(args.freeze, args.freeze_sha256, args.output, args.expected_commit))
    else:
        score(args.report, args.labels, args.output)


if __name__ == "__main__":
    main()

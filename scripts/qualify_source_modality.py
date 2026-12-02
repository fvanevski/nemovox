"""Issue 54 A2: private source-only listening, blinded outcome intake, matched scoring.

Diagnostic only. No automatic semantic authority, model calls, or production edits.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import random
import re
import tarfile
from tempfile import TemporaryDirectory
import time
import wave

from nvidia_transcribe import subtitles
from nvidia_transcribe.media import extract_wav_segment
from scripts import evaluate_delivery_disposition as a
from scripts.delivery_disposition import POLICIES, decisions

A_HEAD = "c984a74d01700dda302a1e67150a0b870803b6a5"
A_ARCHIVE = "e5dd5a6f873babae70a8f1259caeffcab965e6d1cdf8151a5ff377c64935f367"
A_MANIFEST = "8742273df621d17708e04c62d86586ff960a4fb5f544777b04437befdbd3816c"
A_FREEZE = "db69f67c7c7de1a8d141bad2595dbcdd528c1c08c43c1573dc97a3cecaafc389"
SCHEMA = "nemovox-modality-listening/v1"
MODES = {"speech", "song_only", "mixed", "no_vocal", "uncertain"}
LINKS = {"bound", "contradicted", "uncertain"}
DELIVERY = {"retain", "exclude_narratively_ineligible_song", "uncertain"}


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def verify_prior(root):
    root = Path(root)
    if sha(root / "MANIFEST.json") != A_MANIFEST or sha(root / "freeze.json") != A_FREEZE:
        raise ValueError("Predecessor manifest/freeze mismatch")
    m = a.read(root / "MANIFEST.json")
    expected = {"MANIFEST.json", "SHA256SUMS"}
    for item in m["members"]:
        name = item["path"]
        rel = PurePosixPath(name)
        if name in expected or rel.is_absolute() or ".." in rel.parts or str(rel) != name:
            raise ValueError("Unsafe predecessor manifest path")
        expected.add(name)
        p = root / name
        if p.is_symlink() or not p.is_file() or p.stat().st_size != item["size_bytes"] or sha(p) != item["sha256"]:
            raise ValueError("Predecessor payload mismatch: " + name)
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual != expected or any(p.is_symlink() for p in root.rglob("*")) or len(expected) != 317:
        raise ValueError("Unexpected predecessor member inventory")
    checks = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        h, name = line.split("  ", 1)
        if name in checks or name not in expected - {"SHA256SUMS"} or sha(root / name) != h:
            raise ValueError("Invalid predecessor checksum")
        checks[name] = h
    if set(checks) != expected - {"SHA256SUMS"}:
        raise ValueError("Incomplete predecessor checksums")
    report = a.read(root / "run/report.json")
    if report["source"]["head"] != A_HEAD or report["freeze_sha256"] != A_FREEZE:
        raise ValueError("Predecessor report mismatch")
    return report


def unpack(archive, out):
    if sha(archive) != A_ARCHIVE or Path(archive).stat().st_size != 62596968:
        raise ValueError("Wrong private predecessor archive")
    with tarfile.open(archive, "r:gz") as t:
        members = t.getmembers()
        names = set()
        for item in members:
            p = PurePosixPath(item.name)
            if (not item.isfile() or p.is_absolute() or ".." in p.parts or str(p) != item.name
                    or item.name in names):
                raise ValueError("Unsafe archive member")
            names.add(item.name)
        if len(names) != 317:
            raise ValueError("Unexpected predecessor member count")
        Path(out).mkdir(mode=0o700)
        t.extractall(out, filter="data")
    verify_prior(out)


def choose(case, registry, old_labels):
    """All actual exclusions, all prior positives, predeclared relevant controls."""
    by_id = {x["occurrence_id"]: x for x in case["decision_ledger"]}
    if case["case_id"] in {"control_es", "control_ja"}:
        return set(by_id)
    if case["case_id"] != "dotsr14":
        # Independently selected retained recording: all active exclusions
        # plus predeclared, position-spread speech/mixed/music controls.
        chosen = {uid for uid, row in by_id.items()
                  if any(row["arms"][p] for p in ("local", "region", "context"))}
        for predicate in (
            lambda x: x["activity"] and x["activity"]["speech_s"] > 1e-9 and x["activity"]["singing_s"] > 1e-9,
            lambda x: x["activity"] and x["activity"]["speech_s"] > 1e-9 and x["activity"]["music_s"] > 1e-9,
            lambda x: x["activity"] and x["activity"]["speech_s"] > 1e-9 and x["activity"]["music_s"] <= 1e-9,
            lambda x: x["activity"] and x["activity"]["singing_s"] > 1e-9 and not x["arms"]["local"],
        ):
            subset = sorted((x["occurrence_id"] for x in by_id.values() if predicate(x)))
            if subset:
                chosen.update((subset[0], subset[len(subset)//2], subset[-1]))
        timed = sorted(uid for uid, x in by_id.items() if x["interval"])
        if timed:
            chosen.update((timed[0], timed[len(timed)//2], timed[-1]))
        return chosen
    chosen = {uid for uid, row in by_id.items() if any(row["arms"][p] for p in ("local", "region", "context"))}
    chosen |= {r["occurrence_id"] for r in old_labels if r["case_id"] == "dotsr14" and r["label"] == "dialogue"}
    chosen |= {"event-00009", "event-00293"}
    strata = {"positive_stack", "preview_retention", "speech_over_music_known_detector_control",
              "speech_and_singing_detector_contradiction"}
    for row in registry:
        if row["case_id"] == "dotsr14" and strata.intersection(row["strata"]):
            chosen.add(row["occurrence_id"])
    # Two deterministic retained mixed/transition controls at separated positions.
    mixed = sorted(r["occurrence_id"] for r in registry if r["case_id"] == "dotsr14"
                   and "transition_or_mixed_detector" in r["strata"])
    if mixed:
        chosen.update((mixed[0], mixed[-1]))
    # A bounded contrast below nomination coverage, when present in frozen data.
    lower = [x for x in by_id.values() if x["activity"] and not x["structural_vetoes"]
             and x["activity"]["speech_s"] <= 1e-9 and 0 < x["activity"]["singing_fraction"] < .9]
    chosen.update(x["occurrence_id"] for x in sorted(lower, key=lambda x: (-x["activity"]["singing_fraction"], x["occurrence_id"]))[:3])
    if not chosen <= set(by_id):
        raise ValueError("Missing predeclared owner")
    return chosen


def clip(parent, out, span, pad):
    """Slice the authenticated full decoded PCM clock, not a seek approximation."""
    rate = parent.getframerate()
    if rate != 16000 or parent.getnchannels() != 1 or parent.getsampwidth() != 2:
        raise ValueError("Unexpected decoded PCM format")
    start = max(0, math.floor((span[0] - pad) * rate))
    end = min(parent.getnframes(), math.ceil((span[1] + pad) * rate))
    if end <= start or span[1] > parent.getnframes() / rate + 1e-6:
        raise ValueError("Occurrence outside decoded audio")
    parent.setpos(start)
    payload = parent.readframes(end - start)
    if len(payload) != 2 * (end - start):
        raise ValueError("Incomplete PCM window")
    with wave.open(str(out), "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        f.writeframes(payload)
    return {"name": out.name, "sha256": sha(out), "pcm_sha256": hashlib.sha256(payload).hexdigest(),
            "start_sample": start, "end_sample": end, "sample_rate": rate}


def load_case(prior, case):
    cid = case["case_id"]
    root = prior / "inputs" / cid
    paths = {"contract": root / "translated.contract.json", "recording": root / "recording.contract.json",
             "config": root / "subtitle-config.json", "observations": root / "presentation.observations.json"}
    raw = root / "speech-activity.raw.json"
    if raw.is_file():
        paths["activity"] = raw
    data = {k: a.read(p) for k, p in paths.items()}
    if sha(paths["contract"]) != case["contract_sha256"]:
        raise ValueError("Selected contract mismatch")
    a.admit(data["contract"], data["recording"], data.get("activity"))
    return data


def physical_arm(case, name, data, exclusion, out):
    old = case["arms"]["retain"]["first"]
    if not exclusion:
        return case["arms"]["retain"]
    cfg = subtitles.SubtitleConfig(**data["config"])
    stem = "a2"
    results = [a.render_arm(data["contract"], cfg, data.get("observations"), exclusion,
                            out / name / rep, stem) for rep in ("first", "repeat")]
    first, repeat = results
    delta = a.compare_arm(old, first)
    reproducible = (first["output_sha256"] == repeat["output_sha256"]
                    and first["physical"] == repeat["physical"]
                    and first["accounting"] == repeat["accounting"]
                    and all(first["result"][k] == repeat["result"][k] for k in ("cue_lineage", "srt_cue_lineage")))
    structural = reproducible and all(not (v["unexpected_lost_display"] or
                        v["retained_text_or_group_changed"] or v["unexplained_missing"]) for v in delta.values())
    return {"status": "executed", "excluded": sorted(exclusion), "first": first, "repeat": repeat,
            "delta": delta, "reproducible": reproducible, "structural_pass": structural}


def apply_activity(case, data, receipt_path, out):
    """Only newly detector-active independent controls need new physical arms."""
    raw = a.read(receipt_path)
    native, tracks, duration = a.admit(data["contract"], data["recording"], raw)
    ledger = decisions(data["contract"]["utterances"], tracks=tracks, duration=duration, native_rows=native)
    updated = {**case, "detector_admitted": True, "decision_ledger": ledger, "arms": dict(case["arms"])}
    for name in ("local", "region", "context"):
        excluded = {x["occurrence_id"] for x in ledger if x["arms"][name]}
        # Retain authenticated predecessor arm if no changed decision.
        if excluded:
            updated["arms"][name] = physical_arm(case, name, data, excluded, out)
    return updated


def prepare(prior, media_map, activity_map, out, expected, extra_spec=None):
    source = a.exact_source(expected)
    source.update(a2_runner_sha256=sha(__file__),
                  listening_template_sha256=sha(Path(__file__).with_name("modality_listening.html")))
    prior, out = Path(prior), Path(out)
    report = verify_prior(prior)
    media = a.read(media_map)
    activity = a.read(activity_map) if activity_map else {}
    cases = {x["case_id"]: x for x in report["cases"]}
    if set(activity) - {"control_es", "control_ja"}:
        raise ValueError("Only fixed predecessor controls accept new activity overrides")
    out.mkdir(mode=0o700)
    listening = out / "listen"
    listening.mkdir(mode=0o700)
    private = out / "private"
    private.mkdir(mode=0o700)
    extra_data = {}
    if extra_spec is not None:
        # A single optional, prospectively selected independent retained job;
        # use the existing full matched A harness rather than inventing a
        # separate renderer or adapting a case after results.
        spec = a.read(extra_spec)
        if len(spec.get("cases", [])) != 1:
            raise ValueError("At most one predeclared extra recording")
        item = spec["cases"][0]
        cid = item["case_id"]
        if (cid in cases or item["exposure"] != "independent"
                or not {"contract", "recording", "config", "activity"} <= set(item["files"])
                or "confirmations" in item["files"]):
            raise ValueError("Extra case requires a distinct retained selected recording and activity")
        ef = private / "extra-freeze.json"
        ef_sha = a.freeze(extra_spec, ef, expected)
        frozen = a.read(ef)["cases"][0]
        data = a.bound_inputs(frozen)
        existing_media = {a.read(prior / "inputs" / k / "recording.contract.json")["source"]["content_sha256"]
                          for k in cases}
        if data["recording"]["source"]["content_sha256"] in existing_media:
            raise ValueError("Extra recording is not distinct")
        a.admit(data["contract"], data["recording"], data["activity"])
        extra_run = private / "extra-run"
        extra_rc = a.run(ef, ef_sha, extra_run, expected)
        if not (extra_run / "report.json").is_file():
            raise ValueError("Extra case did not return a report")
        extra = a.read(extra_run / "report.json")["cases"][0]
        if extra.get("status") != "executed":
            raise ValueError("Extra case could not be admitted; preserve failure")
        cases[cid] = extra
        extra_data[cid] = data
        # Retain original bytes for independent Central inspection.
        for name, item in frozen["files"].items():
            (private / ("extra-" + name + ".json")).write_bytes(Path(item["path"]).read_bytes())
        a.write(private / "extra-execution.json", {"freeze_sha256": ef_sha, "exit_code": extra_rc})
    if set(media) - set(cases):
        raise ValueError("Media map contains unadmitted case")
    registry = a.read(prior / "case-registry.json")
    old_labels = a.read(prior / "assessment/labels.json")["labels"]
    rng = random.Random(int(A_FREEZE[:16], 16))
    blind_rows, key, failures, cases_for_score = [], {}, [], []
    bindings = {}
    started = time.perf_counter()
    for cid, original in cases.items():
        case = original
        data = extra_data[cid] if cid in extra_data else load_case(prior, case)
        recording = data["recording"]
        native = recording["native_dialogue"]
        src = recording["source"]
        if cid in activity:
            try:
                path = Path(activity[cid])
                case = apply_activity(case, data, path, private / "new-render" / cid)
                # Keep the exact independently acquired receipt, not merely its path.
                (private / (cid + "-activity.json")).write_bytes(path.read_bytes())
            except (ValueError, OSError, KeyError, RuntimeError) as exc:
                failures.append({"case_id": cid, "stage": "new_activity", "error": repr(exc)})
                case = original
        cases_for_score.append(case)
        selected = choose(case, registry, old_labels)
        rows = {r["id"]: r for r in data["contract"]["utterances"]}
        by_id = {r["occurrence_id"]: r for r in case["decision_ledger"]}
        bindings[cid] = {"selected": sorted(selected), "media_sha256": src["content_sha256"],
                         "audio_sha256": native["audio_sha256"], "stream": src["selected_audio_stream"],
                         "detector_admitted": case["detector_admitted"]}
        path = Path(media.get(cid, src["path"]))
        before_files = set(listening.iterdir())
        try:
            if sha(path) != src["content_sha256"]:
                raise ValueError("Media content mismatch")
            with TemporaryDirectory(dir=private) as td:
                decoded = Path(td) / "decoded.wav"
                duration = extract_wav_segment(path, start_s=0, duration_s=src["duration_s"],
                                               out_wav=decoded, audio_stream_index=src["selected_audio_stream"])
                if duration != native["decoded_duration_s"] or sha(decoded) != native["audio_sha256"]:
                    raise ValueError("Decoded audio does not match admitted recognition input")
                with wave.open(str(decoded), "rb") as parent:
                    for uid in sorted(selected):
                        row = rows[uid]
                        span = by_id[uid]["interval"]
                        if not span:
                            failures.append({"case_id": cid, "occurrence_id": uid, "stage": "untimed"})
                            continue
                        opaque = "q" + format(rng.getrandbits(96), "024x")
                        target = clip(parent, listening / (opaque + "-target.wav"), span, 0)
                        context = clip(parent, listening / (opaque + "-context.wav"), span, 1.5)
                        public_row = {"id": opaque, "target": target["name"], "context": context["name"],
                                      "language": recording["source_language"], "source_text": row["source_text"],
                                      "target_in_context_s": [(target["start_sample"]-context["start_sample"])/16000,
                                                              (target["end_sample"]-context["start_sample"])/16000]}
                        blind_rows.append(public_row)
                        key[opaque] = {"case_id": cid, "occurrence_id": uid,
                                       "contract_sha256": case["contract_sha256"], "interval": span,
                                       "target": target, "context": context}
            if sha(path) != src["content_sha256"]:
                raise ValueError("Media changed during preparation")
        except (OSError, ValueError, RuntimeError, wave.Error) as exc:
            failures.append({"case_id": cid, "stage": "source_audio", "error": repr(exc)})
            for opaque in [k for k, v in key.items() if v["case_id"] == cid]:
                for role in ("target", "context"):
                    (listening / key[opaque][role]["name"]).unlink(missing_ok=True)
                del key[opaque]
            blind_rows = [r for r in blind_rows if r["id"] in key]
            for orphan in set(listening.iterdir()) - before_files:
                orphan.unlink()
    rng.shuffle(blind_rows)
    pack_id = digest({"schema": SCHEMA, "key": key, "review_rows": blind_rows})
    template = Path(__file__).with_name("modality_listening.html").read_text()
    payload = json.dumps({"schema": SCHEMA, "pack_id": pack_id, "items": blind_rows}, ensure_ascii=False)
    payload = payload.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    if template.count("__PACK_JSON__") != 1:
        raise ValueError("Invalid listening template")
    (listening / "review.html").write_text(template.replace("__PACK_JSON__", payload), encoding="utf-8")
    generation_files = {p.relative_to(out).as_posix(): sha(p) for p in sorted(private.rglob("*")) if p.is_file()}
    a2_freeze = digest({"predecessor_freeze": A_FREEZE, "source": source, "bindings": bindings,
                        "generation_files": generation_files, "pack_id": pack_id,
                        "decision_inventory": [{"case_id": c["case_id"], "ledger": c["decision_ledger"]}
                                               for c in cases_for_score]})
    a.write(private / "report.json", {**report, "source": source, "predecessor_freeze_sha256": A_FREEZE,
                                    "freeze_sha256": a2_freeze, "cases": cases_for_score})
    plan = {"schema": SCHEMA, "source": source, "pack_id": pack_id, "bindings": bindings,
            "a2_freeze_sha256": a2_freeze, "generation_files": generation_files,
            "key": key, "failed": failures, "review_html_sha256": sha(listening / "review.html"),
            "report_sha256": sha(private / "report.json"), "elapsed_s": time.perf_counter() - started}
    a.write(private / "plan.json", plan)
    print(json.dumps({"pack_id": pack_id, "plan_sha256": sha(private / "plan.json"),
                      "listen": str(listening / "review.html"), "items": len(key),
                      "target_seconds": sum((v["target"]["end_sample"]-v["target"]["start_sample"])/16000 for v in key.values()),
                      "failures": failures}, indent=2))


def label_of(row):
    # A label is a conservative projection of explicitly observed modality,
    # ownership and editorial eligibility, not an inference from confidence.
    if row["mode"] in {"mixed", "uncertain"} or row["linkage"] != "bound":
        return "mixed_or_uncertain"
    if row["mode"] == "speech":
        return "dialogue"
    if row["mode"] == "song_only":
        if row["delivery"] == "exclude_narratively_ineligible_song":
            return "song_only_ineligible"
        # A narrated song, or unresolved narrative relevance, must not be
        # silently counted as a positive or missing preservation control.
        return "mixed_or_uncertain"
    return "other_or_unassessed"


def review_labels(review, plan):
    if (review["schema"] != SCHEMA or review["pack_id"] != plan["pack_id"]
            or review["direct_listening"] is not True or not review["observer"].strip()
            or not review["qualification"].strip() or not review["exposure"].strip()):
        raise ValueError("Review identity/qualification/attestation missing")
    found = set()
    labels = []
    for row in review["answers"]:
        opaque = row["id"]
        if opaque not in plan["key"] or opaque in found:
            raise ValueError("Unknown or duplicate blind case")
        found.add(opaque)
        if (row["mode"] not in MODES or row["linkage"] not in LINKS or row["delivery"] not in DELIVERY
                or not row["audio_note"].strip() or not row["eligibility_note"].strip()
                or row["audio_first"] is not True):
            raise ValueError("Incomplete direct observation")
        label = label_of(row)
        v = plan["key"][opaque]
        labels.append({"case_id": v["case_id"], "occurrence_id": v["occurrence_id"],
                       "contract_sha256": v["contract_sha256"], "label": label,
                       "basis": {"audio_note": row["audio_note"], "eligibility_note": row["eligibility_note"],
                                 "linkage": row["linkage"], "modality": row["mode"],
                                 "target_sha256": v["target"]["sha256"], "context_sha256": v["context"]["sha256"]},
                       "assessor": review["observer"]})
    return labels


def verified_plan(root, plan_sha):
    root = Path(root)
    plan_path = root / "private/plan.json"
    if sha(plan_path) != plan_sha:
        raise ValueError("Plan bytes changed")
    plan = a.read(plan_path)
    current = a.exact_source(plan["source"]["head"])
    current.update(a2_runner_sha256=sha(__file__),
                   listening_template_sha256=sha(Path(__file__).with_name("modality_listening.html")))
    if current != plan["source"]:
        raise ValueError("Scoring source identity differs from preparation")
    for name, expected in plan["generation_files"].items():
        if sha(root / name) != expected:
            raise ValueError("New generation evidence changed: " + name)
    report_path = root / "private/report.json"
    if sha(report_path) != plan["report_sha256"] or sha(root / "listen/review.html") != plan["review_html_sha256"]:
        raise ValueError("Sealed generation bytes changed")
    for v in plan["key"].values():
        for role in ("target", "context"):
            item = v[role]
            if sha(root / "listen" / item["name"]) != item["sha256"]:
                raise ValueError("Listening audio changed")
    return plan, report_path


def score(root, plan_sha, reviews, output):
    root = Path(root)
    plan, report_path = verified_plan(root, plan_sha)
    docs = [a.read(p) for p in reviews]
    by_observer = [review_labels(d, plan) for d in docs]
    if len({d["observer"].strip().casefold() for d in docs}) != len(docs):
        raise ValueError("Duplicate assessor identity")
    output = Path(output)
    output.mkdir(mode=0o700)
    # If multiple truly independent reviewers are available, conflicting
    # material dispositions remain unresolved; no majority-vote override.
    merged = {}
    for group in by_observer:
        for row in group:
            k = (row["case_id"], row["occurrence_id"])
            if k not in merged:
                merged[k] = {**row, "observations": [row]}
            else:
                prev = merged[k]
                prev["observations"].append(row)
                if prev["label"] != row["label"]:
                    prev["label"] = "mixed_or_uncertain"
    labels = {"schema": "nemovox-delivery-evaluation/v1", "freeze_sha256": plan["a2_freeze_sha256"],
              "labels": list(merged.values())}
    a.write(output / "labels.json", labels)
    a.score(report_path, output / "labels.json", output / "score.json")
    # Separate nomination diagnostic from confirmation efficacy. No evaluation
    # label is used as a policy input; this is post-hoc opportunity accounting.
    lookup = {(r["case_id"], r["occurrence_id"]): r["label"] for r in labels["labels"]}
    report = a.read(report_path)
    contrasts = []
    for case in report["cases"]:
        cid = case["case_id"]
        for row in case["decision_ledger"]:
            uid = row["occurrence_id"]
            label = lookup.get((cid, uid), "other_or_unassessed")
            if label == "song_only_ineligible" or row["arms"]["local"] != row["arms"]["region"]:
                contrasts.append({"case_id": cid, "occurrence_id": uid, "label": label,
                                  "arms": row["arms"], "activity": row["activity"],
                                  "structural_vetoes": row["structural_vetoes"],
                                  "risk_vetoes": row["risk_vetoes"]})
    a.write(output / "contrasts.json", contrasts)
    a.write(output / "review-receipt.json", {"plan_sha256": plan_sha, "pack_id": plan["pack_id"],
            "review_sha256": [sha(p) for p in reviews], "observer_metadata": [
                {k: v for k, v in d.items() if k != "answers"} for d in docs],
            "label_counts": dict(Counter(r["label"] for r in labels["labels"])),
            "unanswered_count": len(plan["key"]) - len(merged),
            "assisted_arms": "not independently exercised; contrasts are nomination diagnostics only"})


def assisted(prior, root, plan_sha, confirmation_path, evaluator_path, output):
    """Optional genuinely separate input observer and blinded outcome observer.

    This is a conditional assisted experiment, not an automatic eligibility
    mechanism. Distinct identifiers alone do not prove independence.
    """
    prior, root, output = Path(prior), Path(root), Path(output)
    verify_prior(prior)
    plan, report_path = verified_plan(root, plan_sha)
    input_doc = a.read(confirmation_path)
    outcome_doc = a.read(evaluator_path)
    if (input_doc["observer"].strip().casefold() == outcome_doc["observer"].strip().casefold()
            or sha(confirmation_path) == sha(evaluator_path)):
        raise ValueError("Confirmation and evaluation require distinct observers")
    input_labels = review_labels(input_doc, plan)
    # Validate outcome binding, but do not use outcomes in candidate decisions.
    evaluation = review_labels(outcome_doc, plan)
    input_digest = sha(confirmation_path)
    review_artifact = {"schema": SCHEMA, "pack_id": plan["pack_id"],
                       "confirmation_sha256": input_digest,
                       "observer": input_doc["observer"], "qualification": input_doc["qualification"]}
    output.mkdir(mode=0o700)
    a.write(output / "confirmation-binding.json", review_artifact)
    report = a.read(report_path)
    confirmed_cases = []
    for case in report["cases"]:
        cid = case["case_id"]
        if cid in {"dotsr14", "control_es", "control_ja"}:
            data = load_case(prior, case)
            raw = root / "private" / (cid + "-activity.json")
            if raw.is_file():
                data["activity"] = a.read(raw)
        else:
            data = {name: a.read(root / "private" / ("extra-" + name + ".json"))
                    for name in ("contract", "recording", "config", "activity", "observations")
                    if (root / "private" / ("extra-" + name + ".json")).is_file()}
        native, tracks, duration = a.admit(data["contract"], data["recording"], data.get("activity"))
        by_id = {r["id"]: r for r in data["contract"]["utterances"]}
        positives = []
        for item in input_labels:
            if item["case_id"] != cid or item["label"] != "song_only_ineligible":
                continue
            uid = item["occurrence_id"]
            row = by_id[uid]
            positives.append({"occurrence_id": uid,
                              "interval": [row["source_start"], row["source_end"]],
                              "modality": "song_only_ineligible", "source_only": True,
                              "method": "blinded direct listening and occurrence linkage",
                              "observer": input_doc["observer"], "artifact_sha256": input_digest})
        doc = {"schema": "nemovox-source-modality-observation/v1",
               "audio_sha256": data["recording"]["native_dialogue"]["audio_sha256"],
               "observations": positives}
        admitted = a.admit_confirmations(doc, data["recording"], data["contract"]["utterances"])
        a.write(output / (cid + "-confirmations.json"), doc)
        ledger = decisions(data["contract"]["utterances"], tracks=tracks, duration=duration,
                           native_rows=native, confirmations=admitted)
        updated = {**case, "decision_ledger": ledger, "arms": dict(case["arms"]),
                   "confirmation_count": len(positives)}
        for name in ("confirmed", "source_confirmed"):
            exclusion = {x["occurrence_id"] for x in ledger if x["arms"][name]}
            matches = [arm for arm in updated["arms"].values()
                       if arm.get("status") == "executed" and arm.get("structural_pass") is True
                       and set(arm["excluded"]) == exclusion]
            updated["arms"][name] = (matches[0] if matches else
                physical_arm(case, name, data, exclusion, output / "render" / cid))
        confirmed_cases.append(updated)
    # Seal actual assisted outputs and decision inventory before outcome score.
    assisted_freeze = digest({"a2_freeze": plan["a2_freeze_sha256"], "input": input_digest,
                              "ledgers": [c["decision_ledger"] for c in confirmed_cases],
                              "outputs": [{n: c["arms"][n]["first"]["output_sha256"]
                                           for n in ("confirmed", "source_confirmed")} for c in confirmed_cases]})
    a.write(output / "assisted-report.json", {**report, "freeze_sha256": assisted_freeze,
                                            "cases": confirmed_cases})
    a.write(output / "evaluator-labels.json", {"schema": "nemovox-delivery-evaluation/v1",
                "freeze_sha256": assisted_freeze, "labels": evaluation})
    a.score(output / "assisted-report.json", output / "evaluator-labels.json", output / "score.json")
    a.write(output / "assisted-receipt.json", {"freeze_sha256": assisted_freeze,
            "confirmation_sha256": input_digest, "evaluator_sha256": sha(evaluator_path),
            "confirmation_observer": input_doc["observer"], "outcome_observer": outcome_doc["observer"],
            "note": "Observer competence and actual independence require Central adjudication; not inferred from identifiers."})


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    u = sub.add_parser("unpack")
    u.add_argument("--archive", required=True, type=Path)
    u.add_argument("--output", required=True, type=Path)
    q = sub.add_parser("prepare")
    q.add_argument("--prior", required=True, type=Path)
    q.add_argument("--media-map", required=True, type=Path)
    q.add_argument("--activity-map", type=Path)
    q.add_argument("--extra-spec", type=Path)
    q.add_argument("--output", required=True, type=Path)
    q.add_argument("--expected-commit", required=True)
    s = sub.add_parser("score")
    s.add_argument("--packet", required=True, type=Path)
    s.add_argument("--plan-sha256", required=True)
    s.add_argument("--review", required=True, type=Path, action="append")
    s.add_argument("--output", required=True, type=Path)
    z = sub.add_parser("assisted")
    z.add_argument("--prior", required=True, type=Path)
    z.add_argument("--packet", required=True, type=Path)
    z.add_argument("--plan-sha256", required=True)
    z.add_argument("--confirmation", required=True, type=Path)
    z.add_argument("--evaluator", required=True, type=Path)
    z.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if args.command == "unpack":
        unpack(args.archive, args.output)
    elif args.command == "prepare":
        prepare(args.prior, args.media_map, args.activity_map, args.output, args.expected_commit, args.extra_spec)
    elif args.command == "score":
        score(args.packet, args.plan_sha256, args.review, args.output)
    else:
        assisted(args.prior, args.packet, args.plan_sha256, args.confirmation, args.evaluator, args.output)


if __name__ == "__main__":
    main()

"""Private source-recovery evaluation, never a production correction or oracle reader.

Trace occurrence survival and acquire bounded same-model crop hypotheses from the
exact decoded parent audio. Independent overlap/voice evidence is a separate
host observation; neither this trace nor a MOSS re-query establishes speech truth.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile
import wave

from nvidia_transcribe.media import compute_file_sha256, extract_wav_segment
from nvidia_transcribe.moss_recording import (
    _digest, parse_dialogue, process_moss_media, validate_moss_contract,
)
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.resource_lifecycle import ModelLifecycle

SCHEMA = "nemovox-source-recovery-evaluation/v1"
RATE = 16000
CLASSES = {
    "secondary_candidate", "short_speech_candidate", "timing_candidate",
    "speaker_candidate", "single_speaker_control", "music_singing_control",
    "echo_repetition_control", "silence_control", "reserved_comparison",
}
FIELDS = ("source_text", "speaker_id", "source_start", "source_end")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2),
                   encoding="utf-8")
    tmp.replace(path)


def verify(path, expected):
    actual = compute_file_sha256(Path(path))
    if actual != expected:
        raise ValueError("Input digest mismatch: " + Path(path).name)
    return actual


def uid(row):
    value = row.get("id") or row.get("utterance_id")
    if not isinstance(value, str) or not value:
        raise ValueError("Missing occurrence ID")
    if row.get("id") and row.get("utterance_id") and row["id"] != row["utterance_id"]:
        raise ValueError("Conflicting occurrence IDs")
    return value


def index(rows):
    result = {}
    for row in rows:
        key = uid(row)
        if key in result:
            raise ValueError("Duplicate occurrence ID: " + key)
        result[key] = row
    return result


def projection(row):
    return {key: row.get(key) for key in FIELDS}


def trace_recording(generation, recording, canonical, translated, metadata):
    validate_moss_contract(recording)
    native = recording["native_dialogue"]
    if _digest(generation) != native["generation_sha256"]:
        raise ValueError("Raw generation does not match recording identity")
    for stage in (canonical, translated):
        if (stage.get("native_dialogue") != native
                or stage.get("source", {}).get("content_sha256")
                != recording["source"]["content_sha256"]
                or stage.get("source", {}).get("selected_audio_stream")
                != recording["source"]["selected_audio_stream"]
                or stage.get("source_language") != recording["source_language"]):
            raise ValueError("Stage does not bind the native recording")
    raw = index(parse_dialogue(generation["text"], native["decoded_duration_s"]))
    records = index(recording["utterances"])
    source = index(canonical["utterances"])
    mt = index(translated["utterances"])
    lineage = {}
    for fmt, field in (("ass", "cue_lineage"), ("srt", "srt_cue_lineage")):
        emitted = fmt in metadata.get("files", {})
        rows = metadata.get(field, [])
        if not emitted and rows:
            raise ValueError("Lineage exists for non-emitted format")
        groups = {}
        for row in rows:
            key = row["occurrence_id"]
            if key not in mt:
                raise ValueError("Renderer lineage has unknown occurrence")
            disposition = row["disposition"]
            if disposition not in {"displayed", "overflow", "unrenderable"}:
                raise ValueError("Unknown renderer disposition")
            groups.setdefault(key, []).append({
                "display_event_id": row["display_event_id"],
                "disposition": disposition,
                "actual_event_interval": row.get("actual_event_interval"),
                "effective_event_interval": row.get("effective_event_interval"),
                "display_interval": row.get("display_interval"),
            })
        lineage[fmt] = (emitted, groups)

    result = []
    stages = (("native_recording", records), ("canonical", source), ("translated", mt))
    for key in dict.fromkeys([*raw, *records, *source, *mt]):
        prior = raw.get(key)
        first_absent = None if prior is not None else "raw_generation"
        changes = {}
        present = {"raw_generation": prior is not None}
        for name, rows in stages:
            current = rows.get(key)
            present[name] = current is not None
            if current is None and first_absent is None:
                first_absent = name
            if prior is not None and current is not None:
                changes[name] = [k for k in FIELDS if prior.get(k) != current.get(k)]
            prior = current
        anchor = raw.get(key) or records.get(key) or source.get(key) or mt[key]
        rendering = {}
        for fmt, (emitted, groups) in lineage.items():
            entries = groups.get(key, [])
            rendering[fmt] = {
                "status": ("not_requested" if not emitted else
                           "displayed" if any(x["disposition"] == "displayed" for x in entries)
                           else "not_displayed" if entries else "no_lineage"),
                "entries": entries,
            }
        result.append({
            "id": key, "present": present, "first_absent": first_absent,
            "native_interval": [anchor.get("source_start"), anchor.get("source_end")],
            "native_speaker": anchor.get("speaker_id"),
            "changed_fields_from_preceding_stage": changes,
            "primary_mt_present": bool((mt.get(key) or {}).get("machine_translated_text")),
            "selected_text_present": bool((mt.get(key) or {}).get("translated_text")),
            "rendering": rendering,
        })
    return {"schema": SCHEMA, "status": "occurrence_trace_only",
            "review_status": (translated.get("translation_review") or {}).get("status"),
            "render_status": metadata.get("render_status", "not_explicitly_reported"),
            "counts": {"raw": len(raw), "recording": len(records),
                       "canonical": len(source), "translated": len(mt)},
            "occurrences": result}


def admit_plan(plan, recording, recording_sha):
    if (set(plan) != {"schema", "media_sha256", "recording_sha256", "windows"}
            or plan["schema"] != SCHEMA
            or plan["recording_sha256"] != recording_sha
            or plan["media_sha256"] != recording["source"]["content_sha256"]):
        raise ValueError("Plan does not bind the recording")
    duration = recording["native_dialogue"]["decoded_duration_s"]
    windows = plan["windows"]
    if not isinstance(windows, list) or not 1 <= len(windows) <= 32:
        raise ValueError("Expected 1..32 bounded windows")
    seen = set()
    total_samples = 0
    count = 0
    result = []
    for item in windows:
        if (not isinstance(item, dict)
                or set(item) != {"id", "start_s", "end_s", "class", "partition", "moss"}
                or not isinstance(item["id"], str)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", item["id"])
                or item["id"] in seen or item["class"] not in CLASSES
                or item["partition"] not in {"development", "reserved_comparison"}
                or type(item["moss"]) is not bool):
            raise ValueError("Invalid window identity/class/partition")
        s, e = item["start_s"], item["end_s"]
        if (not all(type(x) in (float, int) and math.isfinite(x) for x in (s, e))
                or not 0 <= s < e <= duration or e-s > 60):
            raise ValueError("Invalid bounded window interval")
        lo, hi = round(s*RATE), round(e*RATE)
        if hi <= lo:
            raise ValueError("Empty sample window")
        if item["moss"]:
            total_samples += hi-lo
            count += 1
        seen.add(item["id"])
        result.append({**item, "start_sample": lo, "end_sample": hi})
    if count > 12 or total_samples > 360*RATE:
        raise ValueError("MOSS plan exceeds bounded acquisition budget")
    return result


def pcm_slice(parent, target, lo, hi):
    """Use exact parent samples, not a seek approximation or another stream."""
    with wave.open(str(parent), "rb") as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate(),
                source.getcomptype()) != (1, 2, RATE, "NONE"):
            raise ValueError("Parent must be mono PCM16 at 16 kHz")
        if not 0 <= lo < hi <= source.getnframes():
            raise ValueError("Crop outside parent sample clock")
        source.setpos(lo)
        data = source.readframes(hi-lo)
        if len(data) != (hi-lo)*2:
            raise ValueError("Truncated parent PCM")
    with wave.open(str(target), "wb") as crop:
        crop.setnchannels(1)
        crop.setsampwidth(2)
        crop.setframerate(RATE)
        crop.writeframes(data)


def project_crop(rows, start_sample, end_sample):
    offset = start_sample/RATE
    duration = (end_sample-start_sample)/RATE
    result = []
    for row in rows:
        s, e = row.get("source_start"), row.get("source_end")
        if s is None and e is None:
            absolute = [None, None]
        elif (type(s) in (int, float) and type(e) in (int, float)
              and 0 <= s < e <= duration + 0.000001):
            absolute = [offset+s, min(end_sample/RATE, offset+e)]
        else:
            raise ValueError("Crop event outside crop bounds")
        result.append({"crop_occurrence_id": uid(row), "source_text": row["source_text"],
                       "crop_speaker_id": row["speaker_id"], "crop_interval": [s, e],
                       "absolute_interval": absolute,
                       "speaker_scope": "crop_request",
                       "independently_confirmed": False})
    return result


def trace(args):
    paths = {k: getattr(args, k) for k in
             ("raw", "recording", "canonical", "translated", "metadata")}
    hashes = {k: compute_file_sha256(Path(v)) for k, v in paths.items()}
    report = trace_recording(*(read(paths[k]) for k in paths))
    for k, path in paths.items():
        verify(path, hashes[k])
    if Path(args.output).exists():
        raise FileExistsError("Use a fresh trace output")
    report["input_sha256"] = hashes
    write(args.output, report)
    print(json.dumps({"counts": report["counts"], "trace_sha256":
                      compute_file_sha256(Path(args.output))}))


def probe(args):
    root = Path(args.source_root).resolve()
    from nvidia_transcribe import moss_recording
    if not Path(moss_recording.__file__).resolve().is_relative_to(root/"src"):
        raise ValueError("Wrong recognition implementation imported")
    if not Path(__file__).resolve().is_relative_to(root/"scripts"):
        raise ValueError("Wrong evaluation driver imported")
    current = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if current != args.expected_commit:
        raise ValueError("Wrong evaluation source commit")
    subprocess.run(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--"], check=True)
    verify(args.plan, args.plan_sha256)
    plan = read(args.plan)
    verify(args.recording, plan["recording_sha256"])
    recording = read(args.recording)
    validate_moss_contract(recording, media_path=args.media)
    windows = admit_plan(plan, recording, plan["recording_sha256"])
    if args.case:
        selected = set(args.case)
        if not selected <= {w["id"] for w in windows if w["moss"]}:
            raise ValueError("Requested case is not an admitted MOSS window")
        windows = [w for w in windows if w["id"] in selected]
    native = recording["native_dialogue"]
    resource = load_model_resources(args.model_resources).resolve(
        "asr", resource_name=args.asr_resource)
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    marker = out/"evaluation-inputs.json"
    binding = {"schema": SCHEMA, "source_commit": current,
               "plan_sha256": args.plan_sha256, "recording_sha256": plan["recording_sha256"],
               "media_sha256": plan["media_sha256"], "audio_sha256": native["audio_sha256"],
               "asr_resource": resource.fingerprint()}
    if marker.exists():
        if read(marker) != binding:
            raise ValueError("Evaluation directory belongs to another input")
    else:
        if any(out.iterdir()):
            raise ValueError("Use an empty evaluation directory")
        write(marker, binding)
    manager = ModelLifecycle()
    # One temporary parent decode; never archive or retain the entire PCM.
    with tempfile.TemporaryDirectory(prefix="decoded-", dir=out) as temp:
        parent = Path(temp)/"recording.wav"
        from nvidia_transcribe.media import probe_media
        media = probe_media(args.media, audio_stream_index=recording["source"]["selected_audio_stream"])
        duration = extract_wav_segment(
            media.path, start_s=0, duration_s=media.duration_s, out_wav=parent,
            audio_stream_index=recording["source"]["selected_audio_stream"])
        if duration != native["decoded_duration_s"]:
            raise ValueError("Decoded parent duration mismatch")
        verify(parent, native["audio_sha256"])
        for item in windows:
            if not item["moss"]:
                continue
            case = out/item["id"]
            case.mkdir(exist_ok=True)
            crop = case/"crop.wav"
            expected = Path(temp)/"expected.wav"
            pcm_slice(parent, expected, item["start_sample"], item["end_sample"])
            sha = compute_file_sha256(expected)
            if crop.exists():
                verify(crop, sha)
            else:
                expected.replace(crop)
            result = process_moss_media(
                crop, output_dir=case/"recognition", resource=resource, lifecycle=manager,
                source_language=recording["source_language"], audio_stream_index=0, resume=True,
                supplementary=True)
            observed = result["contract"]
            # Authenticate the exact deterministic decoder output consumed by
            # MOSS, separately from the original wave-container header.
            check = Path(temp)/"worker-input.wav"
            crop_duration = (item["end_sample"]-item["start_sample"])/RATE
            decoded_duration = extract_wav_segment(crop, start_s=0, duration_s=crop_duration,
                                                   out_wav=check, audio_stream_index=0)
            if decoded_duration != round(crop_duration, 6):
                raise ValueError("Crop decoder changed sample duration")
            verify(check, observed["native_dialogue"]["audio_sha256"])
            with wave.open(str(crop), "rb") as a, wave.open(str(check), "rb") as b:
                if a.readframes(a.getnframes()) != b.readframes(b.getnframes()):
                    raise ValueError("Crop decoder changed PCM")
            verify(crop, sha)
            original_identity = recording["model_provenance"]["resource_identity"]
            identity = observed["model_provenance"]["resource_identity"]
            report = {"schema": SCHEMA, "status": "same_model_candidate_observation",
                      "window": item, "parent_audio_sha256": native["audio_sha256"],
                      "crop_sha256": sha, "worker_audio_sha256": observed["native_dialogue"]["audio_sha256"],
                      "model_identity_matches_parent": identity == original_identity,
                      "model_identity": identity, "resume": result["resume"],
                      "native_generation_sha256": observed["native_dialogue"]["generation_sha256"],
                      "moss_disposition":observed["native_dialogue"]["supplementary_observation"],
                      "observations": project_crop(observed["utterances"], item["start_sample"],
                                                   item["end_sample"])}
            write(case/"observations.json", report)
            print(json.dumps({"case": item["id"], "status": report["status"],
                              "resume": result["resume"], "events": len(report["observations"])}),
                  flush=True)
    verify(args.media, plan["media_sha256"])
    verify(args.recording, plan["recording_sha256"])
    verify(args.plan, args.plan_sha256)
    subprocess.run(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--"], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("trace")
    for field in ("raw", "recording", "canonical", "translated", "metadata", "output"):
        t.add_argument("--"+field, required=True)
    p = sub.add_parser("probe")
    for field in ("source-root", "expected-commit", "plan", "plan-sha256",
                  "recording", "media", "output-dir", "model-resources"):
        p.add_argument("--"+field, required=True)
    p.add_argument("--asr-resource")
    p.add_argument("--case", action="append", default=[],
                   help="Run only selected MOSS IDs from the unchanged frozen plan")
    args = parser.parse_args()
    (trace if args.command == "trace" else probe)(args)


if __name__ == "__main__":
    main()

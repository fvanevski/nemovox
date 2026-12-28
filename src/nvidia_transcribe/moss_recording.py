"""Recording-scoped native event acquisition; no synthetic lexical/CTC ledger."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
from tempfile import TemporaryDirectory
import time
import wave
from pathlib import Path
from typing import Any

from nvidia_transcribe import moss_generation_control as generation_control
from nvidia_transcribe.contract import normalize_language_code, build_recording_contract
from nvidia_transcribe.media import compute_file_sha256, extract_wav_segment, probe_media, validate_wav_file

ADAPTER = "moss_events"
SCHEMA = "nemovox-native-dialogue/v1"
# Native compact grammar, not a line-oriented parser. Numeric square brackets
# are reserved for times. Non-numeric annotation text is retained verbatim.
_NUMBER = r"[0-9]+(?:\.[0-9]+)?"
_START = re.compile(r"\s*\[(" + _NUMBER + r")\]\s*\[(S[0-9]+)\]")
_END = re.compile(r"\[(" + _NUMBER + r")\]")
# A lone timestamp after the last complete event, with no speaker and no text.
_TERMINAL = re.compile(r"\s*\[(" + _NUMBER + r")\]\s*")
# A bare bracketed word or phrase (not a timestamp or speaker label).
_TAG = re.compile(r"\s*\[(?!S[0-9]+\])([^\[\]0-9][^\[\]]{0,39})\]")
_WORKER = Path(__file__).with_name("_moss_worker.py")
_CONTROL = Path(__file__).with_name("moss_generation_control.py")


def _encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)


def _digest(value):
    return hashlib.sha256(_encode(value).encode("utf-8")).hexdigest()


def _atomic(path, value):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(value, encoding="utf-8")
    os.replace(tmp, path)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def is_moss_contract(contract):
    return isinstance(contract, dict) and (
        (contract.get("model_provenance") or {}).get("adapter") == ADAPTER
        or (contract.get("native_dialogue") or {}).get("schema") == SCHEMA)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


class GenerationRejected(ValueError):
    """A completed primary generation that cannot be admitted as a recording."""


class DialogueGrammarError(GenerationRejected):
    """The raw generation cannot be fully consumed as native event grammar."""


def parse_dialogue(raw: str, duration: float, *, nonlexical=None, terminal=None):
    """Require full consumption; primary requests reject empty lexical spans.

    Only an explicit supplementary caller supplies a nonlexical ledger. Empty
    structurally delimited spans are observations of model output, not speech.
    The one recoverable exception is a lone timestamp ending the generation
    (no speaker, no text, no interval): it is recorded in ``terminal`` and
    carries no event. Anything else unconsumed is still a grammar error.
    """
    if not isinstance(raw, str) or not _number(duration) or duration <= 0:
        raise ValueError("Invalid MOSS generation or audio duration")
    rows = []
    pos = 0
    ordinal = 0
    while raw[pos:].strip():
        start_match = _START.match(raw, pos)
        tail = _TERMINAL.fullmatch(raw, pos) if start_match is None else None
        if tail is not None and terminal is not None:
            terminal.append({"raw_timestamp": tail.group(1), "raw_character_span": [pos, len(raw)],
                             "status": "unpaired_terminal_timestamp_ignored"})
            break
        tag = _TAG.match(raw, pos) if start_match is None and nonlexical is not None else None
        if tag is not None:
            # A bare nonverbal tag ("[laughs]") is a nonlexical observation, not speech.
            nonlexical.append({"raw_character_span": [tag.start(1) - 1, tag.end()],
                               "tag": tag.group(1).strip(), "status": "nonverbal_tag"})
            pos = tag.end()
            continue
        if start_match is None:
            raise DialogueGrammarError(f"Malformed or unconsumed MOSS generation at character {pos}")
        end_match = _END.search(raw, start_match.end())
        if end_match is None:
            raise DialogueGrammarError(f"Incomplete MOSS event at character {pos}")
        txt = raw[start_match.end():end_match.start()].strip()
        if re.search(r"\[S[0-9]+\]", txt) or (not txt and nonlexical is None):
            raise DialogueGrammarError(f"Empty or malformed MOSS event at character {pos}")
        s, e = float(start_match.group(1)), float(end_match.group(1))
        label = start_match.group(2)
        reason = None
        # Native timestamps are quantized. Normalize only a small overrun
        # at the known physical end; preserve original interval in evidence.
        if not math.isfinite(s) or not math.isfinite(e) or not 0 <= s < e:
            reason = "non_positive_or_invalid_interval"
        elif s >= duration or e > duration + 0.1:
            reason = "outside_decoded_audio"
        elif e > duration:
            reason = "end_clamped_to_decoded_audio"
        valid = reason in (None, "end_clamped_to_decoded_audio")
        idx = ordinal
        ordinal += 1
        if not txt:
            nonlexical.append({"native_event_index":idx,
                "raw_character_span":[start_match.start(),end_match.end()],
                "raw_start":start_match.group(1),"raw_end":end_match.group(1),
                "speaker_id":label,"timing_error":reason,
                "status":"empty_lexical_observation"})
            pos = end_match.end()
            continue
        rows.append({
            "id": f"event-{idx:05d}", "source_text": txt,
            "speaker_id": label, "raw_speaker_tag": label, "local_speaker_id": label,
            "source_start": s if valid else None,
            "source_end": min(e, duration) if valid else None,
            "source_words": [], "source_characters": [],
            "unit_count": 0, "timed_unit_count": 0, "untimed_unit_count": 0,
            "alignment_status": "native_event" if valid else "unavailable",
            "timestamp_provenance": {
                "backend": ADAPTER, "timing_status": "observed_segment" if valid else "unavailable",
                "raw_start": start_match.group(1), "raw_end": end_match.group(1),
                "source_offset_s": 0, "native_event_index": idx,
                "raw_character_span": [start_match.start(), end_match.end()],
                "speaker_scope": "recording_request", "error": reason,
            },
            "chunk_indices": [0],
        })
        pos = end_match.end()
    return rows


def _token_budget(duration):
    # Length-scaled capacity rather than the short-clip 4096 cap. Hitting
    # the limit is an explicit failed acquisition, not accepted completeness.
    return min(65536, max(4096, math.ceil(duration * 30)))


def _admit_muted_spans(spans, duration=None):
    """Ordered, disjoint intervals silenced in the recognizer's input only."""
    spans = [list(x) for x in spans or ()]
    last = 0.0
    for span in spans:
        if len(span) != 2 or not all(_number(x) for x in span) or not last <= span[0] < span[1]:
            raise ValueError("Invalid muted recognition interval")
        last = span[1]
    if duration is not None and last > duration:
        raise ValueError("Muted recognition interval outside the recording")
    return spans


def _mute_wav(source, target, spans):
    """Copy PCM16 mono audio with the spans silenced; length is unchanged."""
    with wave.open(str(source), "rb") as wf:
        if (wf.getnchannels(), wf.getsampwidth()) != (1, 2):
            raise ValueError("Muting requires mono PCM16 audio")
        rate, frames = wf.getframerate(), bytearray(wf.readframes(wf.getnframes()))
    for s, e in spans:
        a, b = (min(len(frames), 2 * int(x * rate)) for x in (s, e))
        frames[a:b] = bytes(b - a)
    with wave.open(str(target), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(bytes(frames))


def build_native_recording(source, language, resource_identity, generation, duration, audio_sha,
                           *, supplementary=False, hotwords=(), muted_spans=()):
    generated = generation.get("generated_tokens")
    limit = generation.get("max_new_tokens")
    prompt = generation.get("prompt_len")
    input_limit = generation.get("max_input_tokens")
    if (type(generated) is not int or type(limit) is not int or not 0 <= generated <= limit
            or limit <= 0 or type(prompt) is not int or type(input_limit) is not int
            or not 0 < prompt < input_limit or not isinstance(generation.get("text"),str)
            or not _number(duration) or duration <= 0):
        raise ValueError("Invalid MOSS generation accounting or audio duration")
    control = generation.get("generation_control")
    runaway = control if (control or {}).get("status") == "stopped" else None
    if control is not None and (control.get("policy") != generation_control.POLICY
            or control.get("status") not in ("completed", "stopped")
            or runaway is not None and generation_control.runaway(generation["text"]) is None):
        raise ValueError("Invalid MOSS generation control receipt")
    # A confirmed runaway stop takes precedence over capacity: the periodic
    # check can stop on the final token.
    exhausted = generated == limit and runaway is None
    if exhausted and not supplementary:
        raise GenerationRejected("MOSS generation capacity reached")
    if runaway is not None and not supplementary:
        raise GenerationRejected(f"MOSS generation stopped as runaway ({runaway['reason']})")
    nonlexical = [] if supplementary else None
    terminal = []
    grammar_error = None
    if exhausted or runaway is not None:
        # A completed worker request at its token limit, or stopped as a
        # runaway, is a failed lexical observation, not a transport failure or
        # evidence of absent speech. Never salvage a prefix or claim grammar
        # completeness.
        rows = []
    else:
        try:
            rows = parse_dialogue(generation["text"], duration, nonlexical=nonlexical, terminal=terminal)
        except DialogueGrammarError as exc:
            if not supplementary:
                raise
            # No partial lexical salvage from a genuinely malformed generation.
            # The raw generation and error remain replayable as rejected evidence.
            rows = []
            grammar_error = str(exc)
    speakers = [{"speaker_id": label, "global_speaker_id": label, "local_speaker_ids": [label],
                 "identity_status": "anonymous_recording_request"}
                for label in dict.fromkeys(row["speaker_id"] for row in rows)]
    invalid = [r["id"] for r in rows if r["source_start"] is None]
    clipped = [r["id"] for r in rows if r["timestamp_provenance"]["error"] == "end_clamped_to_decoded_audio"]
    # The original acquisition order and raw spans remain in the evidence.
    # Render in temporal order without deleting overlapping or repeated speech.
    rows.sort(key=lambda r: (r["source_start"] is None,
                             r["source_start"] if r["source_start"] is not None else 0,
                             r["timestamp_provenance"]["native_event_index"]))
    warnings = []
    if invalid:
        warnings.append("Unlocalized MOSS events retained: " + ", ".join(invalid))
    if clipped:
        warnings.append("Native end quantization clamped: " + ", ".join(clipped))
    if terminal:
        warnings.append("Unpaired terminal MOSS timestamp ignored (no speaker, text or interval)")
    if exhausted:
        warnings.append("Supplementary generation exhausted; no lexical hypotheses admitted")
    elif runaway is not None:
        warnings.append("Supplementary generation stopped as a runaway; no lexical hypotheses admitted")
    elif not rows:
        warnings.append("No recognized dialogue; absence of speech is not independently confirmed")
    result = build_recording_contract(
        source=source, source_language=language, language_provenance="explicit",
        model_provenance={"adapter": ADAPTER, "resource_identity": resource_identity,
                          "request_mode": "speaker", "alignment_fallback": "off"},
        chunk_config={"geometry": "whole_recording", "decoded_duration_s": duration},
        chunk_records=[{"chunk_index": 0, "infer_start_s": 0, "infer_end_s": duration,
                        "audio_sha256": audio_sha, "raw_response_sha256": _digest(generation)}],
        speakers=speakers, utterances=rows, events=[], alignment_diagnostics=[],
        speaker_reconciliation={"status": "native_recording_scope", "identity_verified": False},
        boundary_reconciliation={"status": "not_applicable_single_request"},
        processing_warnings=warnings,
    )
    result["native_dialogue"] = {
        "schema": SCHEMA, "decoded_duration_s": duration, "audio_sha256": audio_sha,
        "generation_sha256": _digest(generation), "event_count": len(rows),
        "untimed_event_ids": invalid, "clamped_event_ids": clipped,
        "coverage_verified": False, "speaker_scope": "recording_request",
    }
    if terminal:
        result["native_dialogue"]["unpaired_terminal_timestamp"] = terminal[0]
    if hotwords:
        # A prompt hint is context for the recognizer, not an observation: the
        # admitted events remain the recognizer's own acoustic decisions.
        result["native_dialogue"]["recognition_hotwords"] = list(hotwords)
    if muted_spans:
        # audio_sha256 stays the recording's own; only the recognizer's input was silenced here.
        result["native_dialogue"]["muted_spans"] = _admit_muted_spans(muted_spans, duration)
    if supplementary:
        result["native_dialogue"]["supplementary_observation"] = {
            "schema":"nemovox-supplementary-moss/v1",
            "status":("rejected_capacity" if exhausted else "rejected_runaway" if runaway else
                      "rejected_grammar" if grammar_error else
                      "lexical_observations" if rows else "no_lexical_observations"),
            **({"capacity":{"generated_tokens":generated,"max_new_tokens":limit}}
               if exhausted else {}),
            **({"runaway":{**runaway,"generated_tokens":generated,"max_new_tokens":limit}}
               if runaway else {}),
            "nonlexical_spans":nonlexical,"grammar_error":grammar_error,
            "absence_of_speech_verified":False,
        }
    else:
        from nvidia_transcribe.source_assessment import assess_native_dialogue
        result["source_quality"] = assess_native_dialogue(result)
    return result


def validate_moss_contract(contract, *, media_path=None, source_language=None, supplementary=False):
    native = contract.get("native_dialogue") or {}
    observation = native.get("supplementary_observation")
    if (observation is not None) != supplementary:
        raise ValueError("Primary and supplementary MOSS contracts are not interchangeable")
    if native.get("schema") != SCHEMA or (contract.get("model_provenance") or {}).get("adapter") != ADAPTER:
        raise ValueError("Incomplete native MOSS recording identity")
    duration = native.get("decoded_duration_s")
    source = contract.get("source") or {}
    rows = contract.get("utterances")
    language = normalize_language_code(contract.get("source_language"))
    if (not _number(duration) or duration <= 0 or not isinstance(rows, list)
            or len(rows) != native.get("event_count") or not language
            or source_language is not None and normalize_language_code(source_language) != language):
        raise ValueError("Invalid native MOSS event contract or source language mismatch")
    if media_path is not None and compute_file_sha256(Path(media_path)) != source.get("content_sha256"):
        raise ValueError("MOSS recording media identity mismatch")
    ids = set()
    untimed = set()
    for r in rows:
        uid = r.get("id")
        s, e = r.get("source_start"), r.get("source_end")
        if (not isinstance(uid, str) or uid in ids or not isinstance(r.get("source_text"), str)
                or not r["source_text"].strip() or r.get("source_language") != language
                or not re.fullmatch(r"S[0-9]+", str(r.get("speaker_id", "")))
                or r.get("source_words") or r.get("source_characters") or r.get("source_unit_ids")
                or (r.get("timestamp_provenance") or {}).get("backend") != ADAPTER):
            raise ValueError("Invalid or duplicate native MOSS event")
        ids.add(uid)
        if s is None and e is None:
            untimed.add(uid)
        elif not (_number(s) and _number(e) and 0 <= s < e <= duration):
            raise ValueError("Invalid native event bounds")
    if untimed != set(native.get("untimed_event_ids", [])):
        raise ValueError("Native untimed event inventory mismatch")
    _admit_muted_spans(native.get("muted_spans"), duration)
    if supplementary:
        if (not isinstance(observation,dict)
                or observation.get("schema")!="nemovox-supplementary-moss/v1"
                or observation.get("absence_of_speech_verified") is not False
                or not isinstance(observation.get("nonlexical_spans"),list)
                or observation.get("status") not in {"lexical_observations",
                    "no_lexical_observations","rejected_grammar","rejected_capacity","rejected_runaway"}
                or bool(rows)!=(observation["status"]=="lexical_observations")
                or bool(observation.get("grammar_error"))!=(observation["status"]=="rejected_grammar")):
            raise ValueError("Invalid supplementary MOSS observation disposition")
        capacity=observation.get("capacity")
        if observation["status"]=="rejected_capacity":
            if (not isinstance(capacity,dict) or set(capacity)!={"generated_tokens","max_new_tokens"}
                    or type(capacity["generated_tokens"]) is not int
                    or type(capacity["max_new_tokens"]) is not int
                    or not 0<capacity["generated_tokens"]==capacity["max_new_tokens"]
                    or observation["nonlexical_spans"]):
                raise ValueError("Invalid supplementary capacity rejection")
        elif "capacity" in observation:
            raise ValueError("Unexpected supplementary capacity receipt")
        runaway=observation.get("runaway")
        if observation["status"]=="rejected_runaway":
            if (not isinstance(runaway,dict) or runaway.get("policy")!=generation_control.POLICY
                    or runaway.get("status")!="stopped" or not runaway.get("reason")
                    or type(runaway.get("generated_tokens")) is not int
                    or type(runaway.get("max_new_tokens")) is not int
                    or not 0<runaway["generated_tokens"]<=runaway["max_new_tokens"]
                    or observation["nonlexical_spans"]):
                raise ValueError("Invalid supplementary runaway rejection")
        elif "runaway" in observation:
            raise ValueError("Unexpected supplementary runaway receipt")
        indexes = [r["timestamp_provenance"]["native_event_index"] for r in rows]
        for span in observation["nonlexical_spans"]:
            if span.get("status")=="nonverbal_tag":
                where=span.get("raw_character_span")
                if (not isinstance(span.get("tag"),str) or not span["tag"].strip()
                        or not isinstance(where,list) or len(where)!=2
                        or not all(type(x) is int for x in where) or not 0<=where[0]<where[1]):
                    raise ValueError("Invalid nonlexical MOSS observation")
                continue
            if (span.get("status")!="empty_lexical_observation"
                    or type(span.get("native_event_index")) is not int
                    or span["native_event_index"]<0):
                raise ValueError("Invalid nonlexical MOSS observation")
            indexes.append(span["native_event_index"])
        if len(indexes)!=len(set(indexes)):
            raise ValueError("Duplicate supplementary event index")


def _resource_identity(resource):
    root = Path(resource.checkpoint_path).resolve(strict=True)
    python = Path(resource.worker_python)
    if not root.is_dir() or not python.is_file() or not (root / "config.json").is_file():
        raise ValueError("MOSS needs an installed local checkpoint and worker interpreter")
    assets = {}
    # The admitted HF snapshot is flat. Hash all visible top-level model
    # files, including custom code and actual weights, not cache metadata.
    for path in sorted(root.iterdir()):
        if not path.name.startswith(".") and path.is_file():
            assets[path.name] = compute_file_sha256(path)
    if not any(name.endswith(".safetensors") for name in assets):
        raise ValueError("MOSS local safetensors are unavailable")
    try:
        run = subprocess.run([str(python), str(_WORKER), "--identity"], check=True,
                             capture_output=True, text=True, timeout=60)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("MOSS worker identity probe failed") from exc
    return {"resource_fingerprint": resource.fingerprint(), "model": resource.model,
            "assets": assets, "runtime": json.loads(run.stdout),
            "worker_sha256": compute_file_sha256(_WORKER),
            "generation_control_sha256": compute_file_sha256(_CONTROL),
            "adapter_sha256": compute_file_sha256(Path(__file__))}


MAX_HOTWORDS = 20


def _admit_hotwords(hotwords):
    words = list(hotwords or ())
    if (len(words) > MAX_HOTWORDS or len(set(words)) != len(words)
            or not all(isinstance(w, str) and w.strip() == w and w and len(w) <= 16
                       and not re.search(r"[\s,，:：\[\]]", w) for w in words)):
        raise ValueError("Recognition hotwords must be at most 20 distinct short single tokens")
    return words


def process_moss_media(media_path, *, output_dir, resource, lifecycle,
                       source_language, audio_stream_index=0, resume=True, supplementary=False,
                       hotwords=(), muted_spans=()):
    """One native recording request, managed worker, content-bound same-job resume."""
    start = time.perf_counter()
    extract_decode_s = 0.0
    identity_s = 0.0
    lifecycle_admission_s = 0.0
    worker_wall_s = 0.0
    worker_start_s = 0.0
    model_load_s = 0.0
    inference_s = 0.0
    validation_s = 0.0
    write_s = 0.0

    hotwords = _admit_hotwords(hotwords)
    muted_spans = _admit_muted_spans(muted_spans)
    language = normalize_language_code(source_language)
    if not language:
        raise ValueError("Select the actual source language for MOSS recording recognition")
    if resource.adapter != ADAPTER or lifecycle is None:
        raise ValueError("MOSS requires an explicitly admitted local worker")
    t0 = time.perf_counter()
    media = probe_media(media_path, audio_stream_index=audio_stream_index)
    source = {**media.to_dict(), "content_sha256": compute_file_sha256(Path(media.path))}
    extract_decode_s += time.perf_counter() - t0
    t0 = time.perf_counter()
    identity = _resource_identity(resource)
    identity_s += time.perf_counter() - t0
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cp = out / "recording.contract.json"
    manifest = out / "manifest.json"
    raw_path = out / "native-dialogue.raw.json"
    transcript = out / "transcript.txt"
    key = {"schema": SCHEMA, "media_sha256": source["content_sha256"],
           "stream": audio_stream_index, "language": language, "resource": identity,
           "geometry": "whole_recording"}
    if supplementary:
        key["observation_policy"]="nemovox-supplementary-moss/v1"
    if hotwords:
        key["hotwords"] = hotwords
    if muted_spans:
        key["muted_spans"] = muted_spans
    reused = False
    if resume and any(p.exists() for p in (cp, manifest, raw_path)):
        t_val = time.perf_counter()
        if not all(p.is_file() for p in (cp, manifest, raw_path)):
            raise ValueError("Incomplete native recording checkpoint; use a fresh output directory or --fresh")
        m = _read(manifest)
        if (m.get("key") != key or m.get("recording_sha256") != compute_file_sha256(cp)
                or m.get("generation_file_sha256") != compute_file_sha256(raw_path)):
            raise ValueError("Native recording checkpoint identity mismatch; use --fresh")
        generation = _read(raw_path)
        contract = _read(cp)
        validate_moss_contract(contract, source_language=language,supplementary=supplementary)
        native = contract["native_dialogue"]
        expected = build_native_recording(source, language, identity, generation,
                                          m["decoded_duration_s"], m["audio_sha256"],
                                          supplementary=supplementary, hotwords=hotwords,
                                          muted_spans=muted_spans)
        if contract != expected or native["generation_sha256"] != _digest(generation):
            raise ValueError("Native recording checkpoint does not reproduce the admitted events")
        validation_s += time.perf_counter() - t_val
        reused = True
    else:
        # Invalidate the success marker before executing a fresh acquisition.
        manifest.unlink(missing_ok=True)
        cp.unlink(missing_ok=True)
        transcript.unlink(missing_ok=True)
        raw_path.unlink(missing_ok=True)
        wav = heard = out / "recording.wav"
        tmp = out / ".native-dialogue.worker.json"
        tmp.unlink(missing_ok=True)
        t_ext = time.perf_counter()
        duration = extract_wav_segment(media.path, start_s=0, duration_s=media.duration_s,
                                       out_wav=wav, audio_stream_index=audio_stream_index)
        actual_duration, _ = validate_wav_file(wav)
        if duration != actual_duration:
            raise ValueError("Extracted audio duration mismatch")
        if duration > 5400:
            raise ValueError("MOSS whole-recording candidate supports at most 90 minutes")
        audio_sha = heard_sha = compute_file_sha256(wav)
        try:
            if muted_spans:
                heard = out / "recording.muted.wav"
                _mute_wav(wav, heard, muted_spans)
                heard_sha = compute_file_sha256(heard)
            extract_decode_s += time.perf_counter() - t_ext
            t_lc_enter = time.perf_counter()
            guard = lifecycle.worker(resource_name=resource.name, min_free_vram_mb=8500)
            with guard:
                lifecycle_admission_s += time.perf_counter() - t_lc_enter
                t_worker = time.perf_counter()
                try:
                    subprocess.run([resource.worker_python, str(_WORKER),
                        "--checkpoint", str(Path(resource.checkpoint_path).resolve()),
                        "--audio", str(heard), "--output", str(tmp),
                        "--max-new-tokens", str(_token_budget(duration)),
                        "--hotwords", json.dumps(hotwords, ensure_ascii=False)], check=True, timeout=3600)
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                    raise RuntimeError("MOSS worker failed or timed out; no fallback selected") from exc
                worker_wall_s += time.perf_counter() - t_worker
                t_lc_exit = time.perf_counter()
            lifecycle_admission_s += time.perf_counter() - t_lc_exit
            t_val = time.perf_counter()
            if compute_file_sha256(heard) != heard_sha or compute_file_sha256(Path(media.path)) != source["content_sha256"]:
                raise ValueError("Recording input changed during inference")
            generation = _read(tmp)
            validation_s += time.perf_counter() - t_val
            t_wr = time.perf_counter()
            _atomic(raw_path, _encode(generation))  # preserve even a rejected generation
            write_s += time.perf_counter() - t_wr
            t_val = time.perf_counter()
            if generation.get("device") != "cuda:0" or generation.get("dtype") != "torch.bfloat16":
                raise ValueError("MOSS worker device/dtype receipt mismatch")
            t_id = time.perf_counter()
            post_identity = _resource_identity(resource)
            post_id_dt = time.perf_counter() - t_id
            identity_s += post_id_dt
            if post_identity != identity:
                raise ValueError("MOSS runtime or checkpoint changed during inference")
            if generation.get("max_new_tokens") != _token_budget(duration):
                raise ValueError("MOSS generation budget mismatch")
            if generation.get("hotwords", []) != hotwords:
                raise ValueError("MOSS hotword receipt mismatch")
            if (generation.get("generation_control") or {}).get("policy") != generation_control.POLICY:
                raise ValueError("MOSS generation control receipt missing")
            contract = build_native_recording(source, language, identity, generation, duration, audio_sha,
                                              supplementary=supplementary, hotwords=hotwords,
                                              muted_spans=muted_spans)
            validate_moss_contract(contract, source_language=language,supplementary=supplementary)
            validation_s += max(0.0, (time.perf_counter() - t_val) - post_id_dt)
            if isinstance(generation.get("load_s"), (int, float)) and not isinstance(generation.get("load_s"), bool):
                model_load_s = float(generation["load_s"])
            if isinstance(generation.get("inference_s"), (int, float)) and not isinstance(generation.get("inference_s"), bool):
                inference_s = float(generation["inference_s"])
            worker_start_s = max(0.0, worker_wall_s - model_load_s - inference_s)
            t_wr = time.perf_counter()
            _atomic(cp, _encode(contract))
            _atomic(manifest, _encode({"key": key, "recording_sha256": compute_file_sha256(cp),
                "generation_file_sha256": compute_file_sha256(raw_path),
                "decoded_duration_s": duration, "audio_sha256": audio_sha}))
            write_s += time.perf_counter() - t_wr
        finally:
            tmp.unlink(missing_ok=True)
            wav.unlink(missing_ok=True)
            heard.unlink(missing_ok=True)
    # Use the existing transcript presentation contract without CTC reconstruction.
    from nvidia_transcribe.contract import format_recording_transcript
    t_wr = time.perf_counter()
    _atomic(transcript, format_recording_transcript(contract))
    write_s += time.perf_counter() - t_wr
    total_wall_s = time.perf_counter() - start
    return {"contract": contract, "contract_path": str(cp), "transcript_path": str(transcript),
            "manifest_path": str(manifest), "native_generation_path": str(raw_path),
            "resume": "reused" if reused else "computed",
            "total_wall_time_s": round(total_wall_s, 4),
            "timings": {
                "extract_decode_s": round(extract_decode_s, 4),
                "identity_s": round(identity_s, 4),
                "lifecycle_admission_s": round(lifecycle_admission_s, 4),
                "worker_wall_s": round(worker_wall_s, 4),
                "worker_start_s": round(worker_start_s, 4),
                "model_load_s": round(model_load_s, 4),
                "inference_s": round(inference_s, 4),
                "validation_s": round(max(0.0, validation_s), 4),
                "write_s": round(write_s, 4),
                "model_loaded": not reused,
            }}


SUPPLEMENTARY_OBSERVATION_POLICY = "nemovox-supplementary-moss/v1"
SUPPLEMENTARY_ATTEMPT_LATCH = ".supplementary-attempt.pending.json"
SUPPLEMENTARY_ATTEMPT_SCHEMA = "nemovox-supplementary-attempt/v1"


def _validate_crop_pcm(crop_path: Path, expected_duration_s: float, expected_sha256: str) -> tuple[float, str]:
    actual_duration, actual_sha = validate_wav_file(crop_path, expected_sample_rate_hz=16000)
    with wave.open(str(crop_path), "rb") as wf:
        if (wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getcomptype()) != (1, 2, 16000, "NONE"):
            raise ValueError(f"MOSS crop PCM format mismatch: {crop_path}")
    if actual_duration != round(expected_duration_s, 6) or actual_sha != expected_sha256:
        raise ValueError("MOSS crop PCM duration or digest mismatch")
    if actual_duration > 5400:
        raise ValueError("MOSS supplementary crop exceeds 90 minutes")
    return actual_duration, actual_sha


def _publish_supplementary_item(
    *,
    uid: str,
    crop_path: Path,
    crop_sha: str,
    duration: float,
    source: dict,
    language: str,
    identity: dict,
    hotwords: list[str],
    key: dict,
    generation: dict,
    out: Path,
    attempt_latch: Path,
) -> tuple[dict, float, float]:
    """Verify raw batch item output and publish independent terminal receipts."""
    t_val = time.perf_counter()
    if compute_file_sha256(crop_path) != crop_sha:
        raise ValueError(f"MOSS crop input changed during inference for {uid}")
    if generation.get("id") != uid:
        raise ValueError(f"MOSS batch item id mismatch: expected {uid!r}, got {generation.get('id')!r}")
    if generation.get("audio_sha256") != crop_sha:
        raise ValueError(f"MOSS batch item PCM digest mismatch for {uid}")
    if generation.get("device") != "cuda:0" or generation.get("dtype") != "torch.bfloat16":
        raise ValueError(f"MOSS worker device/dtype receipt mismatch for {uid}")
    if generation.get("max_new_tokens") != _token_budget(duration):
        raise ValueError(f"MOSS generation budget mismatch for {uid}")
    if generation.get("hotwords", []) != hotwords:
        raise ValueError(f"MOSS hotword receipt mismatch for {uid}")
    if (generation.get("generation_control") or {}).get("policy") != generation_control.POLICY:
        raise ValueError(f"MOSS generation control receipt missing for {uid}")
    val_s = time.perf_counter() - t_val

    raw_path = out / "native-dialogue.raw.json"
    cp = out / "recording.contract.json"
    manifest = out / "manifest.json"
    transcript = out / "transcript.txt"

    t_wr = time.perf_counter()
    _atomic(raw_path, _encode(generation))
    wr_s = time.perf_counter() - t_wr

    t_val = time.perf_counter()
    contract = build_native_recording(
        source, language, identity, generation, duration, crop_sha,
        supplementary=True, hotwords=hotwords,
    )
    validate_moss_contract(contract, source_language=language, supplementary=True)
    val_s += time.perf_counter() - t_val

    from nvidia_transcribe.contract import format_recording_transcript

    t_wr = time.perf_counter()
    _atomic(cp, _encode(contract))
    _atomic(manifest, _encode({
        "key": key,
        "window_id": uid,
        "recording_sha256": compute_file_sha256(cp),
        "generation_file_sha256": compute_file_sha256(raw_path),
        "decoded_duration_s": duration,
        "audio_sha256": crop_sha,
    }))
    _atomic(transcript, format_recording_transcript(contract))
    # Clear the unknown-attempt latch ONLY after independent terminal receipts are published.
    attempt_latch.unlink(missing_ok=True)
    wr_s += time.perf_counter() - t_wr
    return contract, val_s, wr_s


def process_moss_supplementary_batch(
    items,
    *,
    resource,
    lifecycle,
    source_language,
    resume=True,
    hotwords=(),
    identity=None,
    work_dir=None,
):
    """Run supplementary MOSS crops under one owned worker lease and one model load.

    Each item must provide ``id``, ``crop_path``, ``output_dir``,
    ``expected_duration_s``, and ``crop_sha256``. Completed items are published
    independently with content-bound receipts; any interrupted or unverified
    item retains its fail-closed pending latch and is never replayed on resume.
    """
    t_total = time.perf_counter()
    hotwords = _admit_hotwords(hotwords)
    language = normalize_language_code(source_language)
    if not language:
        raise ValueError("Select the actual source language for MOSS recording recognition")
    if resource.adapter != ADAPTER or lifecycle is None:
        raise ValueError("MOSS requires an explicitly admitted local worker")

    item_list = list(items or ())
    seen_ids: set[str] = set()
    seen_dirs: set[Path] = set()
    for item in item_list:
        uid = item.get("id")
        if not isinstance(uid, str) or not uid or uid in seen_ids:
            raise ValueError(f"Duplicate or invalid supplementary MOSS item id: {uid!r}")
        out_dir = Path(item["output_dir"]).resolve()
        if out_dir in seen_dirs:
            raise ValueError(f"Duplicate supplementary MOSS output_dir: {out_dir}")
        seen_ids.add(uid)
        seen_dirs.add(out_dir)

    if not item_list:
        return {
            "items": {},
            "batch": {
                "model_loaded": False,
                "load_s": 0.0,
                "worker_wall_s": 0.0,
                "worker_start_s": 0.0,
                "lifecycle_admission_s": 0.0,
                "identity_s": 0.0,
                "peak_allocated_bytes": None,
                "peak_reserved_bytes": None,
                "pending_count": 0,
                "reused_count": 0,
                "unknown_attempt_count": 0,
                "total_wall_s": round(time.perf_counter() - t_total, 4),
            },
        }

    identity_s = 0.0
    if identity is None:
        t0 = time.perf_counter()
        identity = _resource_identity(resource)
        identity_s += time.perf_counter() - t0

    results: dict[str, dict] = {}
    pending: list[dict] = []
    reused_count = 0
    unknown_count = 0

    for item in item_list:
        t_item = time.perf_counter()
        uid = item["id"]
        crop_path = Path(item["crop_path"])
        crop_sha = item["crop_sha256"]
        expected_duration = float(item["expected_duration_s"])
        out = Path(item["output_dir"])
        out.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        duration, actual_sha = _validate_crop_pcm(crop_path, expected_duration, crop_sha)
        ext_s = time.perf_counter() - t0
        source = {"path": str(crop_path), "duration_s": duration, "content_sha256": actual_sha}
        key = {
            "schema": SCHEMA,
            "media_sha256": actual_sha,
            "stream": 0,
            "language": language,
            "resource": identity,
            "geometry": "whole_recording",
            "observation_policy": SUPPLEMENTARY_OBSERVATION_POLICY,
        }
        if hotwords:
            key["hotwords"] = hotwords

        cp = out / "recording.contract.json"
        manifest = out / "manifest.json"
        raw_path = out / "native-dialogue.raw.json"
        transcript = out / "transcript.txt"
        attempt_latch = out / SUPPLEMENTARY_ATTEMPT_LATCH

        if resume and attempt_latch.is_file():
            # Fail-closed unknown prior attempt: NEVER replay on resume.
            unknown_count += 1
            results[uid] = {
                "id": uid,
                "status": "unknown_attempt",
                "reason": "unresolved_prior_attempt",
                "contract": None,
                "timings": {
                    "extract_decode_s": round(ext_s, 4),
                    "identity_s": 0.0,
                    "lifecycle_admission_s": 0.0,
                    "worker_wall_s": 0.0,
                    "worker_start_s": 0.0,
                    "model_load_s": 0.0,
                    "inference_s": 0.0,
                    "validation_s": 0.0,
                    "write_s": 0.0,
                    "model_loaded": False,
                    "total_s": round(time.perf_counter() - t_item, 4),
                },
            }
            continue

        if resume and any(p.exists() for p in (cp, manifest, raw_path)):
            t_val = time.perf_counter()
            if not all(p.is_file() for p in (cp, manifest, raw_path)):
                raise ValueError(f"Incomplete native recording checkpoint for {uid}; use a fresh output directory or --fresh")
            m = _read(manifest)
            if (m.get("key") != key
                    or ("window_id" in m and m.get("window_id") != uid)
                    or m.get("decoded_duration_s") != duration
                    or m.get("audio_sha256") != actual_sha
                    or m.get("recording_sha256") != compute_file_sha256(cp)
                    or m.get("generation_file_sha256") != compute_file_sha256(raw_path)):
                raise ValueError(f"Native recording checkpoint identity mismatch for {uid}; use --fresh")
            generation = _read(raw_path)
            contract = _read(cp)
            validate_moss_contract(contract, source_language=language, supplementary=True)
            native = contract["native_dialogue"]
            # Reconstruct using the contract's stored source dict so path moves don't break compatible reuse.
            expected = build_native_recording(
                contract["source"], language, identity, generation,
                m["decoded_duration_s"], m["audio_sha256"],
                supplementary=True, hotwords=hotwords,
            )
            if contract != expected or native["generation_sha256"] != _digest(generation):
                raise ValueError(f"Native recording checkpoint does not reproduce the admitted events for {uid}")
            val_s = time.perf_counter() - t_val
            reused_count += 1
            results[uid] = {
                "id": uid,
                "status": "reused",
                "contract": contract,
                "contract_path": str(cp),
                "manifest_path": str(manifest),
                "native_generation_path": str(raw_path),
                "timings": {
                    "extract_decode_s": round(ext_s, 4),
                    "identity_s": 0.0,
                    "lifecycle_admission_s": 0.0,
                    "worker_wall_s": 0.0,
                    "worker_start_s": 0.0,
                    "model_load_s": 0.0,
                    "inference_s": 0.0,
                    "validation_s": round(val_s, 4),
                    "write_s": 0.0,
                    "model_loaded": False,
                    "total_s": round(time.perf_counter() - t_item, 4),
                },
            }
            continue

        pending.append({
            "id": uid,
            "crop_path": crop_path,
            "crop_sha": actual_sha,
            "duration": duration,
            "source": source,
            "key": key,
            "out": out,
            "cp": cp,
            "manifest": manifest,
            "raw_path": raw_path,
            "transcript": transcript,
            "attempt_latch": attempt_latch,
            "tmp_out": out / ".native-dialogue.worker.json",
            "ext_s": ext_s,
        })

    lifecycle_admission_s = 0.0
    worker_wall_s = 0.0
    worker_start_s = 0.0
    model_load_s = 0.0
    peak_allocated_bytes = None
    peak_reserved_bytes = None

    if pending:
        batch_spec = {
            "hotwords": hotwords,
            "items": [
                {
                    "id": p["id"],
                    "audio": str(p["crop_path"]),
                    "audio_sha256": p["crop_sha"],
                    "max_new_tokens": _token_budget(p["duration"]),
                    "output": str(p["tmp_out"]),
                }
                for p in pending
            ],
        }
        td_parent = Path(work_dir) if work_dir is not None else pending[0]["out"].parent
        td_parent.mkdir(parents=True, exist_ok=True)
        try:
            with TemporaryDirectory(prefix="moss-batch-", dir=td_parent) as td:
                batch_in = Path(td) / "batch-input.json"
                batch_out = Path(td) / "batch-output.json"
                _atomic(batch_in, _encode(batch_spec))
                worker_exc = None
                t_lc_enter = time.perf_counter()
                guard = lifecycle.worker(resource_name=resource.name, min_free_vram_mb=8500)
                with guard:
                    lifecycle_admission_s += time.perf_counter() - t_lc_enter
                    # Invalidate stale receipts and write fail-closed latches ONLY after
                    # lifecycle admission succeeds, right before launching the worker.
                    for p in pending:
                        p["manifest"].unlink(missing_ok=True)
                        p["cp"].unlink(missing_ok=True)
                        p["transcript"].unlink(missing_ok=True)
                        p["raw_path"].unlink(missing_ok=True)
                        p["tmp_out"].unlink(missing_ok=True)
                        _atomic(p["attempt_latch"], _encode({
                            "schema": SUPPLEMENTARY_ATTEMPT_SCHEMA,
                            "window_id": p["id"],
                            "crop_sha256": p["crop_sha"],
                            "status": "pending",
                        }))
                    t_worker = time.perf_counter()
                    try:
                        subprocess.run(
                            [
                                resource.worker_python,
                                str(_WORKER),
                                "--checkpoint", str(Path(resource.checkpoint_path).resolve()),
                                "--batch-input", str(batch_in),
                                "--batch-output", str(batch_out),
                            ],
                            check=True,
                            timeout=3600,
                        )
                    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                        worker_exc = exc
                    worker_wall_s += time.perf_counter() - t_worker
                    t_lc_exit = time.perf_counter()
                lifecycle_admission_s += time.perf_counter() - t_lc_exit

                t_id = time.perf_counter()
                post_identity = _resource_identity(resource)
                identity_s += time.perf_counter() - t_id
                if post_identity != identity:
                    raise ValueError("MOSS runtime or checkpoint changed during inference")

                if worker_exc is not None:
                    # Publish any items that independently completed and pass full
                    # ownership/hash/contract verification; leave all others latched.
                    for p in pending:
                        if not p["tmp_out"].is_file():
                            continue
                        try:
                            gen = _read(p["tmp_out"])
                            _publish_supplementary_item(
                                uid=p["id"], crop_path=p["crop_path"], crop_sha=p["crop_sha"],
                                duration=p["duration"], source=p["source"], language=language,
                                identity=identity, hotwords=hotwords, key=p["key"],
                                generation=gen, out=p["out"], attempt_latch=p["attempt_latch"],
                            )
                        except Exception:
                            # Keep latch intact on any unverified partial output.
                            pass
                    raise RuntimeError("MOSS batch worker failed or timed out; no fallback selected") from worker_exc

                batch_payload = _read(batch_out)
                if batch_payload.get("device") != "cuda:0" or batch_payload.get("dtype") != "torch.bfloat16":
                    raise ValueError("MOSS batch worker device/dtype receipt mismatch")
                raw_ids = batch_payload.get("item_ids")
                raw_results = batch_payload.get("results")
                expected_ids = [p["id"] for p in pending]
                if (not isinstance(raw_ids, list) or not isinstance(raw_results, dict)
                        or len(raw_ids) != len(set(raw_ids))
                        or set(raw_ids) != set(expected_ids)
                        or set(raw_results) != set(expected_ids)):
                    raise ValueError("MOSS batch worker response inventory mismatch")

                if isinstance(batch_payload.get("load_s"), (int, float)) and not isinstance(batch_payload.get("load_s"), bool):
                    model_load_s = float(batch_payload["load_s"])
                peak_allocated_bytes = batch_payload.get("peak_allocated_bytes")
                peak_reserved_bytes = batch_payload.get("peak_reserved_bytes")
                total_item_inf_s = 0.0
                for p in pending:
                    gen = raw_results[p["id"]]
                    raw_inf = gen.get("inference_s")
                    item_inf_s = float(raw_inf) if isinstance(raw_inf, (int, float)) and not isinstance(raw_inf, bool) else 0.0
                    total_item_inf_s += item_inf_s
                    contract, val_s, wr_s = _publish_supplementary_item(
                        uid=p["id"], crop_path=p["crop_path"], crop_sha=p["crop_sha"],
                        duration=p["duration"], source=p["source"], language=language,
                        identity=identity, hotwords=hotwords, key=p["key"],
                        generation=gen, out=p["out"], attempt_latch=p["attempt_latch"],
                    )
                    results[p["id"]] = {
                        "id": p["id"],
                        "status": "fresh",
                        "contract": contract,
                        "contract_path": str(p["cp"]),
                        "manifest_path": str(p["manifest"]),
                        "native_generation_path": str(p["raw_path"]),
                        "timings": {
                            "extract_decode_s": round(p["ext_s"], 4),
                            "identity_s": 0.0,
                            "lifecycle_admission_s": 0.0,
                            "worker_wall_s": 0.0,
                            "worker_start_s": 0.0,
                            "model_load_s": 0.0,
                            "inference_s": round(item_inf_s, 4),
                            "validation_s": round(val_s, 4),
                            "write_s": round(wr_s, 4),
                            "model_loaded": False,
                            "total_s": round(p["ext_s"] + item_inf_s + val_s + wr_s, 4),
                        },
                    }
                worker_start_s = max(0.0, worker_wall_s - model_load_s - total_item_inf_s)
        finally:
            for p in pending:
                p["tmp_out"].unlink(missing_ok=True)

    return {
        "items": results,
        "batch": {
            "model_loaded": bool(pending),
            "load_s": round(model_load_s, 4),
            "worker_wall_s": round(worker_wall_s, 4),
            "worker_start_s": round(worker_start_s, 4),
            "lifecycle_admission_s": round(lifecycle_admission_s, 4),
            "identity_s": round(identity_s, 4),
            "peak_allocated_bytes": peak_allocated_bytes,
            "peak_reserved_bytes": peak_reserved_bytes,
            "pending_count": len(pending),
            "reused_count": reused_count,
            "unknown_attempt_count": unknown_count,
            "total_wall_s": round(time.perf_counter() - t_total, 4),
        },
    }

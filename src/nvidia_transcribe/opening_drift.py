"""Recognize once more with a long opening muted when event times have drifted (#200).

A long opening of music or song before the first dialogue can make the recording
pass place later events seconds, sometimes minutes, too early. The first pass is
always the ordinary one. Only when it shows a sign of drift is the whole recording
recognized again, with the opening muted in the recognizer's input alone: detected
speech and spoken first-pass events there stay audible, and length, times and the
recorded audio identity do not change. The second pass is used only if its times do
not advance in whole seconds, its events fit the detected speech better and at
most one point of detected speech is lost, in the opening or after it. Both passes and the decision
are kept.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from nvidia_transcribe import moss_recording
from nvidia_transcribe.moss_recording import process_moss_media
from nvidia_transcribe.speech_activity import OBSERVATION_NAME, RecordingChanged, assess_recording_activity

SCHEMA = "nemovox-opening-drift/v1"
RECEIPT = "opening-drift.json"
FIRST_PASS = "first-pass"
MUTED_PASS = "opening-muted"
PENDING = "muted_pass_pending"
# The manifest is the success marker, so it is copied last.
_FILES = ("native-dialogue.raw.json", "recording.contract.json", "transcript.txt", "manifest.json")

# Retained decisions follow these values; change SCHEMA with them.
LONG_OPENING_S = 60.0
FIRST_DIALOGUE_WINDOW_S, FIRST_DIALOGUE_SPEECH_S = 20.0, 3.0
KEEP_MARGIN_S, MIN_MUTE_S = 1.0, 0.5
# Signs of drift: times that advance in whole seconds, or events beside the speech.
WHOLE_SECOND_SHARE, WHOLE_SECOND_MIN_EVENTS = 0.5, 20
ON_SPEECH_WINDOW_S, ON_SPEECH_MIN, ON_SPEECH_GOOD = 60.0, 0.75, 0.95
SPEECH_TOLERANCE_S, MAX_LOSS = 0.3, 0.01


def _union(spans):
    merged = []
    for s, e in sorted(spans):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def _overlap(s, e, spans):
    return sum(max(0.0, min(e, y) - max(s, x)) for x, y in spans)


def _spoken(spans, singing):
    """Spans that are not mostly sung."""
    return [(s, e) for s, e in spans if _overlap(s, e, singing) < 0.5 * (e - s)]


def _events(contract):
    return sorted((r["source_start"], r["source_end"]) for r in contract["utterances"]
                  if r["source_start"] is not None)


def first_dialogue(tracks):
    """Start of the first sustained detected speech that is not song; None if there is none."""
    talk = _spoken(sorted(tracks["speech"]), _union(tracks["singing"]))
    return next((s for s, _ in talk
                 if _overlap(s, s + FIRST_DIALOGUE_WINDOW_S, talk) >= FIRST_DIALOGUE_SPEECH_S), None)


def muted_spans(contract, tracks, start):
    """The opening without detected speech, spoken first-pass events and their margins."""
    end = start - KEEP_MARGIN_S
    heard = [*tracks["speech"], *_spoken(_events(contract), _union(tracks["singing"]))]
    keep = _union([(s - KEEP_MARGIN_S, e + KEEP_MARGIN_S) for s, e in heard if s < start] + [(end, start)])
    spans, cursor = [], 0.0
    for s, e in keep:
        s = min(s, end)
        if s - cursor >= MIN_MUTE_S:
            spans.append([round(cursor, 3), round(s, 3)])
        cursor = max(cursor, e)
    return spans


def measure(contract, tracks, start):
    """How the events fit the detected speech, before and from the first dialogue."""
    timed = [r for r in contract["utterances"] if r["source_start"] is not None]
    shares = []
    for field in ("source_start", "source_end"):
        times = [r[field] for r in timed]
        steps = [b - a for a, b in zip(times, times[1:])]
        shares.append(sum(abs(d - round(d)) < 0.011 for d in steps) / max(1, len(steps)))
    singing = _union(tracks["singing"])
    speech = _union([(s - SPEECH_TOLERANCE_S, e + SPEECH_TOLERANCE_S) for s, e in tracks["speech"]])
    begin = start - 3.0
    spoken = [(s, e) for s, e in _spoken(_events(contract), singing) if s >= begin]

    def on_speech(events):
        total = sum(e - s for s, e in events)
        return round(sum(_overlap(s, e, speech) for s, e in events) / total, 4) if total else None

    talk = _spoken(tracks["speech"], singing)

    def covered(speech_spans, events):
        events = _union([(s - SPEECH_TOLERANCE_S, e + SPEECH_TOLERANCE_S) for s, e in events])
        total = sum(e - s for s, e in speech_spans)
        return round(sum(_overlap(s, e, events) for s, e in speech_spans) / total, 4) if total else None

    return {"timed_events": len(timed), "whole_second_share": round(max(shares), 4),
            "on_speech_first": on_speech([x for x in spoken if x[0] < begin + ON_SPEECH_WINDOW_S]),
            "on_speech_all": on_speech(spoken),
            "opening_speech_covered": covered(  # lyrics that brush detected speech are not lines to keep
                [x for x in talk if x[0] < start], _spoken(_events(contract), singing)),
            "speech_covered": covered([x for x in talk if x[0] >= start], _events(contract))}


def signs(found):
    result = []
    if found["timed_events"] >= WHOLE_SECOND_MIN_EVENTS and found["whole_second_share"] >= WHOLE_SECOND_SHARE:
        result.append("whole_second_pacing")
    if found["on_speech_first"] is None:
        result.append("no_first_dialogue_events")
    elif found["on_speech_first"] < ON_SPEECH_MIN:
        result.append("first_dialogue_off_speech")
    return result


def better(first, muted):
    """Whether the muted pass replaces the first one."""
    if None in (muted["on_speech_first"], muted["on_speech_all"]):
        return False
    return ("whole_second_pacing" not in signs(muted)
            and (muted["on_speech_first"] >= ON_SPEECH_GOOD
                 or muted["on_speech_first"] > (first["on_speech_first"] or 0.0))
            and muted["on_speech_all"] >= (first["on_speech_all"] or 0.0) - MAX_LOSS
            and all(muted[k] >= first[k] - MAX_LOSS for k in ("opening_speech_covered", "speech_covered")
                    if first[k] is not None))


def _discard(out):
    for name in (FIRST_PASS, MUTED_PASS):
        if (out / name).is_dir():
            shutil.rmtree(out / name)


def _copy(source, target):
    target.mkdir(parents=True, exist_ok=True)
    (target / "manifest.json").unlink(missing_ok=True)
    for name in _FILES:
        moss_recording._atomic(target / name, (source / name).read_text(encoding="utf-8"))


def _with_cost(result, others, detector_s):
    """Report the wall time of every pass that ran, not only the admitted one."""
    timings = dict(result.get("timings") or {})
    for other in others:
        for name, value in (other.get("timings") or {}).items():
            timings[name] = (timings.get(name, False) or value if isinstance(value, bool)
                             else round(timings.get(name, 0.0) + value, 4))
    total = sum(r.get("total_wall_time_s") or 0.0 for r in (result, *others)) + detector_s
    return {**result, "timings": {**timings, "opening_check_s": round(detector_s, 4)},
            "total_wall_time_s": round(total, 4)}


def recognize_recording(media_path, *, output_dir, resource, lifecycle, source_language,
                        audio_stream_index=0, resume=True, activity_resource=None):
    """The recording pass, repeated with a muted opening when its times have drifted."""
    out = Path(output_dir)
    receipt_path = out / RECEIPT
    request = dict(resource=resource, lifecycle=lifecycle, source_language=source_language,
                   audio_stream_index=audio_stream_index)
    receipt = None
    if resume and receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt.get("schema") != SCHEMA:
            raise ValueError("Opening check receipt does not match this version; use --fresh")
    else:
        receipt_path.unlink(missing_ok=True)
        _discard(out)
    if receipt is not None and receipt["selected"] == MUTED_PASS:
        return _admit_muted(media_path, out, receipt, request)
    first = process_moss_media(media_path, output_dir=out, resume=resume, **request)
    contract = first["contract"]
    digest = moss_recording._digest(contract)
    if activity_resource is None:
        return {**first, "opening_check": {"status": "no_speech_detector"}}
    fingerprint = activity_resource.fingerprint()
    if (receipt is not None and receipt["status"] != PENDING
            and (receipt["first_pass_sha256"], receipt["detector"]) == (digest, fingerprint)):
        return {**first, "opening_check": _summary(receipt)}
    started = time.perf_counter()
    try:
        assess_recording_activity(contract, media_path=media_path, resource=activity_resource,
                                  output_dir=out, resume=resume)
        tracks = json.loads((out / OBSERVATION_NAME).read_text(encoding="utf-8"))["activity"]["event_intervals"]
    except RecordingChanged:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
        # The recording itself is complete; unless its media changed, say that its times were not checked.
        moss_recording.validate_moss_contract(contract, media_path=media_path)
        return {**first, "opening_check": {"status": "speech_detector_failed",
                                           "error": f"{type(exc).__name__}: {exc}"}}
    detector_s = time.perf_counter() - started
    start = first_dialogue(tracks)
    earlier = receipt or {}
    receipt = {"schema": SCHEMA, "first_pass_sha256": digest, "detector": fingerprint,
               "first_dialogue_s": start, "status": "short_opening", "selected": FIRST_PASS}
    muted = None
    if start is not None and start >= LONG_OPENING_S:
        found = measure(contract, tracks, start)
        receipt.update(status="no_drift", first=found, signs=signs(found))
        spans = muted_spans(contract, tracks, start) if receipt["signs"] else []
        if receipt["signs"] and not spans:
            receipt["status"] = "nothing_to_mute"
        elif spans:
            receipt.update(status=PENDING, muted_spans=spans)
            if earlier.get("muted_spans") != spans or (
                    earlier["status"] != PENDING and not (out / MUTED_PASS / "manifest.json").is_file()):
                _discard(out)  # another request's pass, or one already refused
            # Written first, so that an interrupted attempt resumes its own checkpoint.
            moss_recording._atomic(receipt_path, moss_recording._encode(receipt))
            try:
                muted = process_moss_media(media_path, output_dir=out / MUTED_PASS, resume=True,
                                           muted_spans=spans, **request)
            except moss_recording.GenerationRejected as exc:
                receipt.update(status="muted_pass_rejected", error=str(exc))
            else:
                again = measure(muted["contract"], tracks, start)
                adopt = better(found, again)
                receipt.update(status="muted_pass_used" if adopt else "muted_pass_not_better",
                               muted=again, selected=MUTED_PASS if adopt else FIRST_PASS)
    if receipt["selected"] == MUTED_PASS:
        _copy(out, out / FIRST_PASS)
    elif "muted_spans" not in receipt:
        _discard(out)
    moss_recording._atomic(receipt_path, moss_recording._encode(receipt))
    if receipt["selected"] == MUTED_PASS:
        return _with_cost(_admit_muted(media_path, out, receipt, request), [first, muted], detector_s)
    return _with_cost({**first, "opening_check": _summary(receipt)}, [muted] if muted else [], detector_s)


def _admit_muted(media_path, out, receipt, request):
    """Make the muted pass the recording; an interrupted copy is repeated."""
    manifest = out / "manifest.json"
    copied = (not manifest.is_file() or json.loads(manifest.read_text(encoding="utf-8"))["key"].get("muted_spans")
              != receipt["muted_spans"])
    if copied:
        if not all((out / MUTED_PASS / name).is_file() for name in _FILES):
            raise ValueError("The selected muted recognition pass is missing; use --fresh")
        _copy(out / MUTED_PASS, out)
    result = process_moss_media(media_path, output_dir=out, resume=True,
                                muted_spans=receipt["muted_spans"], **request)
    return {**result, "resume": "computed" if copied else result["resume"], "opening_check": _summary(receipt)}


def _summary(receipt):
    return {k: receipt[k] for k in ("status", "first_dialogue_s", "signs", "muted_spans") if k in receipt}

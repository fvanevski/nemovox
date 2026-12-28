"""Muting a long opening when event times drifted: rule, adoption, receipts and resume."""
import hashlib
import json
import wave
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from nvidia_transcribe import moss_recording as moss
from nvidia_transcribe import opening_drift as drift
from nvidia_transcribe import speech_activity

RATE, DURATION = 16000, 300.0
LINES = [(100.0 + 6.37 * i, 102.13 + 6.37 * i) for i in range(30)]
TRACKS = {"speech": [[40.0, 41.0], *[list(x) for x in LINES]], "singing": [[10.0, 35.0]], "music": [[0.0, 95.0]]}


def text(times):
    return "".join(f"[{s:.2f}][S01]台词{i}[{e:.2f}]" for i, (s, e) in enumerate(times))


def contract(times):
    return {"utterances": [{"source_start": s, "source_end": e} for s, e in times]}


def shifted(seconds):
    return [(s - seconds, e - seconds) for s, e in LINES]


WHOLE = [(float(94 + 6 * i), float(96 + 6 * i)) for i in range(30)]


def test_first_dialogue_needs_sustained_speech_that_is_not_song():
    assert drift.first_dialogue(TRACKS) == 100.0
    assert drift.first_dialogue({**TRACKS, "speech": [[12.0, 30.0], *TRACKS["speech"]]}) == 100.0
    assert drift.first_dialogue({"speech": [[5.0, 6.0]], "singing": [], "music": []}) is None


def test_muting_keeps_detected_speech_and_spoken_first_pass_events():
    # 50-52 s was recognized as speech although the detector heard only music there;
    # the sung event at 12-20 s is not kept.
    spans = drift.muted_spans(contract([(12.0, 20.0), (50.0, 52.0), *LINES]), TRACKS, 100.0)
    assert spans == [[0.0, 39.0], [42.0, 49.0], [53.0, 99.0]]
    assert drift.muted_spans(contract([(1.0, 98.5)]), {**TRACKS, "singing": []}, 100.0) == []


@pytest.mark.parametrize("times,expected", [
    (LINES, []),
    (shifted(5.0), ["first_dialogue_off_speech"]),
    (WHOLE, ["whole_second_pacing", "first_dialogue_off_speech"]),
    # Too few steps to tell pacing from chance.
    ([(100.0, 102.0), (106.0, 108.0)], []),
    # So early that nothing is left where the dialogue starts.
    (shifted(90.0)[:12] + LINES[14:], ["no_first_dialogue_events"]),
])
def test_signs_of_drift(times, expected):
    assert drift.signs(drift.measure(contract(times), TRACKS, 100.0)) == expected


def test_a_muted_pass_must_fit_better_without_losing_speech():
    first = drift.measure(contract(shifted(5.0)), TRACKS, 100.0)
    good = drift.measure(contract(LINES), TRACKS, 100.0)
    assert drift.better(first, good)
    # Well placed but stopping early, still paced in whole seconds, or empty.
    assert not drift.better(good, drift.measure(contract(LINES[:20]), TRACKS, 100.0))
    assert not drift.better(first, {**good, "whole_second_share": 0.9})
    assert not drift.better(first, drift.measure(contract([]), TRACKS, 100.0))
    assert not drift.better(first, first)


def test_a_muted_pass_must_keep_the_lines_spoken_in_the_opening():
    first = drift.measure(contract([(40.0, 41.0), *shifted(5.0)]), TRACKS, 100.0)
    assert first["opening_speech_covered"] == 1.0
    assert not drift.better(first, drift.measure(contract(LINES), TRACKS, 100.0))
    assert drift.better(first, drift.measure(contract([(40.0, 41.0), *LINES]), TRACKS, 100.0))
    # A lyric beside detected speech is not a line to keep.
    sung = {**TRACKS, "singing": [[30.0, 40.2], [40.8, 60.0]]}
    first = drift.measure(contract([(37.0, 45.0), *shifted(5.0)]), sung, 100.0)
    assert drift.better(first, drift.measure(contract(LINES), sung, 100.0))


@pytest.fixture
def recognizer(tmp_path, monkeypatch):
    media = tmp_path / "input.mkv"
    media.write_bytes(b"input")
    info = SimpleNamespace(path=str(media), duration_s=DURATION,
                           to_dict=lambda: {"path": str(media), "duration_s": DURATION, "selected_audio_stream": 0})
    monkeypatch.setattr(moss, "probe_media", lambda *a, **k: info)
    monkeypatch.setattr(moss, "_resource_identity", lambda r: {"model": "test"})

    def extract(*a, **kw):
        with wave.open(str(kw["out_wav"]), "wb") as wf:
            wf.setparams((1, 2, RATE, 0, "NONE", ""))
            wf.writeframes(b"\x01\x02" * int(DURATION * RATE))
        return DURATION
    monkeypatch.setattr(moss, "extract_wav_segment", extract)
    state = SimpleNamespace(media=media, out=tmp_path / "asr", replies=[], heard=[], detector=0, detector_error=None)

    @contextmanager
    def worker(**kwargs):
        yield

    def run(args, **kwargs):
        with wave.open(args[args.index("--audio") + 1], "rb") as wf:
            state.heard.append(wf.readframes(wf.getnframes()))
        Path(args[args.index("--output") + 1]).write_text(json.dumps({
            "text": state.replies.pop(0), "generated_tokens": 120, "max_new_tokens": moss._token_budget(DURATION),
            "prompt_len": 200, "max_input_tokens": 131072, "device": "cuda:0", "dtype": "torch.bfloat16",
            "hotwords": [], "generation_control": {"policy": moss.generation_control.POLICY, "status": "completed"}}))
    monkeypatch.setattr(moss.subprocess, "run", run)

    def assess(c, *, output_dir, **kw):
        state.detector += 1
        if state.detector_error:
            raise state.detector_error
        (Path(output_dir) / speech_activity.OBSERVATION_NAME).write_text(
            json.dumps({"activity": {"event_intervals": TRACKS}}))
        return {}, "computed_activity"
    monkeypatch.setattr(drift, "assess_recording_activity", assess)
    options = dict(output_dir=state.out, source_language="zh", lifecycle=SimpleNamespace(worker=worker),
                   resource=SimpleNamespace(adapter="moss_events", name="moss", checkpoint_path=str(tmp_path),
                                            worker_python="python"),
                   activity_resource=SimpleNamespace(fingerprint=lambda: "detector"))
    state.recognize = lambda **kw: drift.recognize_recording(media, **{**options, **kw})
    return state


def starts(result):
    return [r["source_start"] for r in result["contract"]["utterances"]]


def test_a_healthy_recording_is_recognized_once(recognizer):
    recognizer.replies = [text(LINES)]
    result = recognizer.recognize()
    assert result["opening_check"]["status"] == "no_drift" and len(recognizer.heard) == 1
    assert "muted_spans" not in result["contract"]["native_dialogue"]
    assert recognizer.recognize()["resume"] == "reused"
    assert len(recognizer.heard) == recognizer.detector == 1


def test_a_drifted_recording_is_replaced_and_both_passes_are_kept(recognizer):
    recognizer.replies = [text(shifted(5.0)), text(LINES)]
    result = recognizer.recognize()
    assert result["opening_check"]["status"] == "muted_pass_used" and result["resume"] == "computed"
    assert starts(result) == pytest.approx([round(s, 2) for s, _ in LINES])
    spans = result["contract"]["native_dialogue"]["muted_spans"]
    assert spans == result["opening_check"]["muted_spans"] == [[0.0, 39.0], [42.0, 94.0], [98.13, 99.0]]
    # Only the recognizer's input is silenced; its length and the recorded audio identity stay.
    first, muted = recognizer.heard
    assert len(first) == len(muted)
    assert not any(muted[:2 * 39 * RATE]) and muted[2 * 39 * RATE:2 * 42 * RATE] == first[2 * 39 * RATE:2 * 42 * RATE]
    assert muted[2 * 94 * RATE:2 * 98 * RATE] == first[2 * 94 * RATE:2 * 98 * RATE]
    assert muted[2 * 99 * RATE:] == first[2 * 99 * RATE:]
    kept = json.loads((recognizer.out / drift.FIRST_PASS / "recording.contract.json").read_text())
    assert kept["utterances"][0]["source_start"] == 95.0 and "muted_spans" not in kept["native_dialogue"]
    assert kept["native_dialogue"]["audio_sha256"] == result["contract"]["native_dialogue"]["audio_sha256"]
    assert not list(recognizer.out.rglob("*.wav"))
    again = recognizer.recognize()
    assert again["resume"] == "reused" and again["contract"] == result["contract"]
    assert len(recognizer.heard) == 2 and recognizer.detector == 1


def test_an_interrupted_replacement_is_finished_on_resume(recognizer):
    recognizer.replies = [text(shifted(5.0)), text(LINES)]
    result = recognizer.recognize()
    first = recognizer.out / drift.FIRST_PASS
    for name in ("recording.contract.json", "manifest.json"):
        (recognizer.out / name).write_bytes((first / name).read_bytes())
    again = recognizer.recognize()
    assert again["contract"] == result["contract"] and again["resume"] == "computed"
    assert len(recognizer.heard) == 2


@pytest.mark.parametrize("second,status", [(text(shifted(5.0)), "muted_pass_not_better"),
                                           ("not a dialogue", "muted_pass_rejected")])
def test_the_first_pass_stays_when_the_muted_one_is_no_better(recognizer, second, status):
    recognizer.replies = [text(shifted(5.0)), second]
    result = recognizer.recognize()
    assert result["opening_check"]["status"] == status and starts(result)[0] == 95.0
    assert recognizer.recognize()["opening_check"]["status"] == status
    assert len(recognizer.heard) == 2


def test_a_failed_muted_attempt_is_not_hidden(recognizer, monkeypatch):
    recognizer.replies = [text(shifted(5.0))]
    whole = moss.subprocess.run

    def run(args, **kwargs):
        if not recognizer.replies:
            raise moss.subprocess.CalledProcessError(1, "worker")
        return whole(args, **kwargs)
    monkeypatch.setattr(moss.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="no fallback"):
        recognizer.recognize()
    assert json.loads((recognizer.out / drift.RECEIPT).read_text())["status"] == drift.PENDING
    # The attempt left no answer, so resume asks again, for the muted pass alone.
    recognizer.replies = [text(LINES)]
    assert recognizer.recognize()["opening_check"]["status"] == "muted_pass_used"
    assert len(recognizer.heard) == 2


def interrupt_after_muted_pass(recognizer, monkeypatch):
    recognizer.replies = [text(shifted(5.0)), text(LINES)]
    with monkeypatch.context() as patch:
        patch.setattr(drift, "better", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
        with pytest.raises(KeyboardInterrupt):
            recognizer.recognize()


def test_a_finished_muted_pass_is_not_recognized_again_on_resume(recognizer, monkeypatch):
    interrupt_after_muted_pass(recognizer, monkeypatch)
    result = recognizer.recognize()
    assert result["opening_check"]["status"] == "muted_pass_used" and len(recognizer.heard) == 2


def test_an_incomplete_muted_checkpoint_is_not_replayed(recognizer, monkeypatch):
    interrupt_after_muted_pass(recognizer, monkeypatch)
    (recognizer.out / drift.MUTED_PASS / "manifest.json").unlink()
    with pytest.raises(ValueError, match="Incomplete native recording"):
        recognizer.recognize()
    assert len(recognizer.heard) == 2


def test_another_detector_reuses_or_replaces_an_interrupted_muted_pass(recognizer, monkeypatch):
    interrupt_after_muted_pass(recognizer, monkeypatch)
    other = SimpleNamespace(fingerprint=lambda: "other")
    recognizer.detector_error = RuntimeError("worker failed")
    recognizer.recognize(activity_resource=other)
    assert (recognizer.out / drift.MUTED_PASS / "manifest.json").is_file()
    # The same muting is the same request; different muting is a new one.
    recognizer.detector_error = None
    with monkeypatch.context() as patch:
        patch.setattr(drift, "better", lambda *a: False)
        assert recognizer.recognize(activity_resource=other)["opening_check"]["status"] == "muted_pass_not_better"
    assert len(recognizer.heard) == 2
    monkeypatch.setitem(TRACKS, "speech", [[20.0, 21.0], *TRACKS["speech"]])
    monkeypatch.setitem(TRACKS, "singing", [])
    recognizer.replies = [text(LINES)]
    assert recognizer.recognize()["opening_check"]["status"] == "muted_pass_used"
    assert len(recognizer.heard) == 3


def test_a_refused_muted_pass_does_not_block_another_detector(recognizer):
    recognizer.replies = [text(shifted(5.0)), "not a dialogue", text(LINES)]
    recognizer.recognize()
    other = SimpleNamespace(fingerprint=lambda: "other")
    assert recognizer.recognize(activity_resource=other)["opening_check"]["status"] == "muted_pass_used"


def test_an_admitted_recording_does_not_need_the_muted_folder(recognizer):
    recognizer.replies = [text(shifted(5.0)), text(LINES)]
    result = recognizer.recognize()
    drift.shutil.rmtree(recognizer.out / drift.MUTED_PASS)
    assert recognizer.recognize()["contract"] == result["contract"]
    (recognizer.out / "manifest.json").unlink()
    with pytest.raises(ValueError, match="use --fresh"):
        recognizer.recognize()


def test_a_first_pass_is_attributed_even_if_the_muted_one_fails(recognizer):
    from nvidia_transcribe import execution_provenance as provenance
    recognizer.replies = [text(shifted(5.0))]
    with pytest.raises(IndexError):  # the stand-in worker has no second answer
        provenance.recording_call(lambda media, **kw: recognizer.recognize(**kw), recognizer.media,
                                  output_dir=recognizer.out)
    found = provenance.inspect_output(recognizer.out)["artifacts"]
    assert found["recording"]["state"] == found["recording_manifest"]["state"] == "verified"


@pytest.mark.parametrize("error", [RuntimeError("worker failed"), FileNotFoundError("checkpoint"),
                                   ValueError("Detector interval outside recording"), KeyError("raw"),
                                   AttributeError("get")])
def test_without_a_working_detector_the_recording_stands_and_says_so(recognizer, error):
    recognizer.replies = [text(shifted(5.0))]
    assert recognizer.recognize(activity_resource=None)["opening_check"] == {"status": "no_speech_detector"}
    recognizer.detector_error = error
    result = recognizer.recognize()
    assert result["opening_check"]["status"] == "speech_detector_failed" and starts(result)[0] == 95.0
    # Checked once the detector works again.
    recognizer.detector_error = None
    recognizer.replies = [text(LINES)]
    assert recognizer.recognize()["opening_check"]["status"] == "muted_pass_used"


def test_changed_media_is_not_reported_as_a_detector_failure(recognizer):
    recognizer.replies = [text(LINES)]
    recognizer.detector_error = speech_activity.RecordingChanged("Audio changed during assessment")
    with pytest.raises(ValueError, match="Audio changed"):
        recognizer.recognize()
    recognizer.detector_error = ValueError("any other failure")
    recognizer.recognize()
    assess = drift.assess_recording_activity

    def swap(*args, **kwargs):
        recognizer.media.write_bytes(b"other")
        return assess(*args, **kwargs)
    drift.assess_recording_activity = swap  # restored by the fixture's monkeypatch
    with pytest.raises(ValueError, match="media identity"):
        recognizer.recognize()


def test_fresh_discards_the_earlier_decision(recognizer):
    recognizer.replies = [text(shifted(5.0)), text(LINES), text(LINES)]
    recognizer.recognize()
    result = recognizer.recognize(resume=False)
    assert result["opening_check"]["status"] == "no_drift"
    assert not (recognizer.out / drift.MUTED_PASS).exists() and not (recognizer.out / drift.FIRST_PASS).exists()


@pytest.mark.parametrize("spans", [[[5, 4]], [[0, 5], [4, 6]], [[-1, 2]], [[0, 400]], [[0]]])
def test_invalid_muted_intervals_are_refused(spans):
    with pytest.raises(ValueError, match="[Mm]uted recognition interval"):
        moss._admit_muted_spans(spans, DURATION)


def test_an_earlier_observation_of_the_same_recording_is_reused(tmp_path, monkeypatch):
    recording = {"source": {"content_sha256": "m", "selected_audio_stream": 0},
                 "native_dialogue": {"decoded_duration_s": 300.0, "audio_sha256": "a"}}
    monkeypatch.setattr(speech_activity, "validate_moss_contract", lambda *a, **k: None)
    monkeypatch.setattr(speech_activity, "_identity", lambda r: {"model": "detector"})
    monkeypatch.setattr(speech_activity, "assess_native_dialogue", lambda c, a: a["event_intervals"])
    monkeypatch.setattr(speech_activity, "probe_media", lambda *a, **k: pytest.fail("observed twice"))
    raw = {"device": "cpu", "duration_s": 300.0, "event_intervals": TRACKS}
    key = {"media_sha256": "m", "audio_sha256": "a", "stream": 0, "decoded_duration_s": 300.0,
           "resource": {"model": "detector"}}
    prior = tmp_path / "asr.json"
    activity = speech_activity._normalize(raw, duration=300.0, audio_sha="a", identity={"model": "detector"})
    prior.write_text(json.dumps({"key": key, "raw": raw, "activity": activity}))
    options = dict(media_path="x", resource=None, output_dir=tmp_path / "recovery", prior=prior)
    report, state = speech_activity.assess_recording_activity(recording, resume=False, **options)
    assert state == "reused_activity" and report == TRACKS
    copy = tmp_path / "recovery" / speech_activity.OBSERVATION_NAME
    assert hashlib.sha256(copy.read_bytes()).digest() == hashlib.sha256(prior.read_bytes()).digest()
    # An observation of other audio, or an unreadable one, is not used.
    prior.write_text(json.dumps({"key": {**key, "audio_sha256": "b"}, "raw": raw, "activity": activity}))
    for unusable in (prior.read_text(), "{"):
        prior.write_text(unusable)
        with pytest.raises(pytest.fail.Exception, match="observed twice"):
            speech_activity.assess_recording_activity(recording, resume=False, **options)

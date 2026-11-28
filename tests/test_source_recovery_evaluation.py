"""Synthetic tests of source-evaluation boundaries, not reference-string targets."""
import copy
import wave

import pytest

from nvidia_transcribe.moss_recording import build_native_recording
from scripts.evaluate_source_recovery import (
    SCHEMA, admit_plan, pcm_slice, project_crop, trace_recording,
)


def recording():
    g = {"text": "[1][S0]甲[4][2][S1]乙[3][6][S0]甲[8]",
         "generated_tokens": 100, "max_new_tokens": 4096,
         "prompt_len": 200, "max_input_tokens": 131072}
    c = build_native_recording(
        {"path": "test.wav", "content_sha256": "media", "selected_audio_stream": 0},
        "zh", {"model": "test"}, g, 10., "audio")
    return g, c


def test_trace_preserves_overlap_and_repeated_text_and_detects_later_loss():
    g, c = recording()
    canonical = copy.deepcopy(c)
    translated = copy.deepcopy(c)
    translated["utterances"][0]["machine_translated_text"] = "A"
    translated["utterances"][0]["translated_text"] = "A"
    translated["utterances"].pop(1)
    original = copy.deepcopy(c)
    meta = {"files": {"ass": "a.ass"}, "cue_lineage": [
        {"occurrence_id": "event-00000", "disposition": "displayed", "display_event_id": 1},
        {"occurrence_id": "event-00002", "disposition": "overflow", "display_event_id": 2},
    ]}
    result = trace_recording(g, c, canonical, translated, meta)
    a, b, d = result["occurrences"]
    assert a["native_interval"] == [1., 4.]
    assert b["native_interval"] == [2., 3.]
    assert b["first_absent"] == "translated"
    assert d["first_absent"] is None
    assert d["rendering"]["ass"]["status"] == "not_displayed"
    assert a["rendering"]["srt"]["status"] == "not_requested"
    assert c == original


def test_trace_rejects_wrong_generation_or_unknown_render_occurrence():
    g, c = recording()
    with pytest.raises(ValueError, match="Raw generation"):
        trace_recording({**g, "text": "different"}, c, c, c, {})
    with pytest.raises(ValueError, match="unknown occurrence"):
        trace_recording(g, c, c, c, {"files": {"ass": "a.ass"}, "cue_lineage": [
            {"occurrence_id": "missing"}]})


def test_plan_binds_identity_rejects_invalid_and_disallows_extra_oracle_fields():
    _, c = recording()
    window = {"id": "covered", "start_s": 1.1, "end_s": 3.2,
              "class": "secondary_candidate", "partition": "development", "moss": True}
    plan = {"schema": SCHEMA, "media_sha256": "media",
            "recording_sha256": "recording", "windows": [window]}
    result = admit_plan(plan, c, "recording")
    assert result[0]["start_sample"] == 17600
    assert result[0]["end_sample"] == 51200
    for change in ({"end_s": 11}, {"start_s": True}, {"reference": "oracle"}, {"id": "../bad"}):
        with pytest.raises(ValueError):
            admit_plan({**plan, "windows": [{**window, **change}]}, c, "recording")
    with pytest.raises(ValueError):
        admit_plan(plan, c, "different")


def test_exact_pcm_slice_and_request_local_speaker_projection(tmp_path):
    parent = tmp_path/"parent.wav"
    crop = tmp_path/"crop.wav"
    data = bytes(range(40))
    with wave.open(str(parent), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(data)
    pcm_slice(parent, crop, 3, 9)
    with wave.open(str(crop), "rb") as wav:
        assert wav.readframes(6) == data[6:18]
    rows = [{"id": "event-00000", "source_text": "甲", "speaker_id": "S0",
             "source_start": 1., "source_end": 2.},
            {"id": "event-00001", "source_text": "乙", "speaker_id": "S0",
             "source_start": None, "source_end": None}]
    result = project_crop(rows, 160000, 208000)
    assert result[0]["absolute_interval"] == [11., 12.]
    assert result[0]["speaker_scope"] == "crop_request"
    assert result[0]["independently_confirmed"] is False
    assert result[1]["absolute_interval"] == [None, None]
    with pytest.raises(ValueError):
        project_crop(rows, 160000, 176000)

"""A native event with no detected speech is withheld only under corroboration."""
import copy

import pytest

from nvidia_transcribe.moss_recording import build_native_recording
from nvidia_transcribe.source_assessment import ACTIVITY_SCHEMA, assess_native_dialogue
from nvidia_transcribe.source_recovery_runtime import (build_interpretation, validate_interpretation,
                                                       withhold_unsupported)


def recording(text, duration=30.0):
    generation = {"text": text, "generated_tokens": 120, "max_new_tokens": 4096, "prompt_len": 200,
                  "max_input_tokens": 131072, "device": "cuda:0", "dtype": "torch.bfloat16"}
    return build_native_recording({"path": "clip.wav"}, "zh", {"model": "local"}, generation, duration, "audio")


def activity(speech, music=(), singing=()):
    return {"schema": ACTIVITY_SCHEMA, "audio_sha256": "audio", "decoded_duration_s": 30.0,
            "resource_identity": {"model": "detector"},
            "event_intervals": {"speech": [list(x) for x in speech], "music": [list(x) for x in music],
                                "singing": [list(x) for x in singing]}}


# S01 speaks three times; S02 once, in the end-card music after the last speech.
TEXT = "[1][S01]你好[3][5][S01]走吧[7][10][S01]来了[12][27][S02]名字[28]"


def nominations(c, a):
    return {n["event_id"]: n for n in assess_native_dialogue(c, a)["unsupported_event_nominations"]}


def test_singleton_after_the_last_speech_inside_music_is_withheld():
    c = recording(TEXT)
    n = nominations(c, activity([[1, 3], [5, 7], [10, 12]], music=[[25, 30]]))
    assert list(n) == ["event-00003"]
    assert n["event-00003"]["disposition"] == "withheld"
    assert n["event-00003"]["singleton_speaker"] and n["event-00003"]["outside_speech_extent"]


def test_short_speech_the_detector_missed_under_music_is_only_nominated():
    # A recurring speaker's short line inside music, between detected speech.
    c = recording(TEXT)
    n = nominations(c, activity([[1, 3], [10, 12], [27, 28]], music=[[4, 8]]))
    assert n["event-00001"]["disposition"] == "unresolved"
    assert not n["event-00001"]["singleton_speaker"] and not n["event-00001"]["outside_speech_extent"]


@pytest.mark.parametrize("speech,music,singing", [
    ([[1, 3], [5, 7], [10, 12], [27.5, 27.6]], [[25, 30]], []),   # speech under music is speech
    ([[1, 3], [5, 7], [10, 12]], [[25, 30]], [[25, 30]]),           # lyrics are out of scope
    ([[1, 3], [5, 7], [10, 12]], [], []),                           # silence is not music
])
def test_detected_speech_singing_or_no_music_is_not_nominated(speech, music, singing):
    assert "event-00003" not in nominations(recording(TEXT), activity(speech, music, singing))


def test_a_singleton_inside_the_speech_extent_is_not_withheld():
    c = recording("[1][S01]你好[3][5][S02]名字[6][10][S01]来了[12][27][S01]走吧[28]")
    n = nominations(c, activity([[1, 3], [10, 12], [27, 28]], music=[[4, 8]]))
    assert n["event-00001"]["singleton_speaker"] and n["event-00001"]["disposition"] == "unresolved"


def test_withholding_keeps_the_native_observation_and_validates():
    native = recording(TEXT)
    report = assess_native_dialogue(native, activity([[1, 3], [5, 7], [10, 12]], music=[[25, 30]]))
    original = copy.deepcopy(native)
    out, report = withhold_unsupported(native, native, report)
    assert [r["id"] for r in out["utterances"]] == ["event-00000", "event-00001", "event-00002"]
    ledger = out["source_interpretation"]
    assert [r["id"] for r in ledger["native_utterances"]] == [r["id"] for r in original["utterances"]]
    assert ledger["decisions"] == [{"kind": "withheld", "native_id": "event-00003", "interpreted_ids": [],
                                    "policy": "unsupported-native-event/v1"}]
    assert ledger["effective_speaker_ids"] == ["S01"]
    assert report["applied_corrections"] == 1 and out["source_quality"] is report
    assert native == original
    validate_interpretation(out)


def test_nothing_to_withhold_leaves_the_contract_unchanged():
    native = recording(TEXT)
    report = assess_native_dialogue(native, activity([[1, 3], [10, 12], [27, 28]], music=[[4, 8]]))
    assert withhold_unsupported(native, native, report) == (native, report)


def test_a_withheld_decision_needs_a_withholding_nomination():
    native = recording(TEXT)
    report = assess_native_dialogue(native, activity([[1, 3], [5, 7], [10, 12]], music=[[25, 30]]))
    out, report = withhold_unsupported(native, native, report)
    forged = copy.deepcopy(out)
    forged["source_quality"]["unsupported_event_nominations"][0]["disposition"] = "unresolved"
    with pytest.raises(ValueError, match="lineage"):
        validate_interpretation(forged)
    # A withheld event cannot remain selected.
    forged = copy.deepcopy(out)
    forged["utterances"].append(copy.deepcopy(native["utterances"][3]))
    with pytest.raises(ValueError):
        validate_interpretation(forged)


def test_an_event_already_reinterpreted_is_left_to_that_decision():
    native = recording(TEXT)
    report = assess_native_dialogue(native, activity([[1, 3], [5, 7], [10, 12]], music=[[25, 30]]))
    rows = copy.deepcopy(native["utterances"])
    rows[3]["source_text"] = "名姓"
    rows[3]["alignment_status"] = "source_interpreted"
    rows[3]["source_lineage"] = {"policy": "source-recovery/v1", "kind": "source_track_reading",
                                 "native_occurrence_ids": ["event-00003"], "native_interval": [27, 28],
                                 "native_speaker_id": "S02"}
    decided = build_interpretation(native, rows, [{"kind": "source_track_reading", "native_id": "event-00003",
                                                   "interpreted_ids": ["event-00003"]}],
                                   acquisition={"status": "source_track_only"})
    out, _ = withhold_unsupported(native, decided, report)
    assert out is decided


def test_pipeline_delivers_without_the_withheld_event(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    from types import SimpleNamespace
    from nvidia_transcribe import subtitle_pipeline as pipeline
    from nvidia_transcribe.translation import TranslationConfig
    from nvidia_transcribe.translation_review import TranslationReviewConfig
    media = tmp_path / "episode.wav"
    media.write_bytes(b"media")
    contract = recording(TEXT)
    monkeypatch.setattr(pipeline, "recognize_recording",
                        lambda path, **kw: {"contract": contract, "contract_path": str(tmp_path / "r.json")})
    observed = activity([[1, 3], [5, 7], [10, 12]], music=[[25, 30]])
    monkeypatch.setattr(pipeline, "assess_recording_activity",
                        lambda c, **kw: (assess_native_dialogue(c, observed), "computed"))
    cfg = pipeline.SubtitlePipelineConfig(source_language="zh", translation=TranslationConfig(backend="none"),
        translation_review=TranslationReviewConfig(profile="off"), episode_stem="clip",
        source_quality="on", recognition_hints="off")
    meta = pipeline.generate_subtitles(media, output_dir=tmp_path / "out", config=cfg, lifecycle=object(),
        lifecycle_resources={"asr": SimpleNamespace(adapter="moss_events"), "speech_activity": object()})
    translated = json.loads(Path(meta["files"]["translated_contract"]).read_text())
    assert [r["id"] for r in translated["utterances"]] == ["event-00000", "event-00001", "event-00002"]
    assert translated["source_interpretation"]["decisions"][0]["kind"] == "withheld"
    assert len(translated["source_interpretation"]["native_utterances"]) == 4
    delivered = Path(meta["files"]["srt"]).read_text()
    assert "走吧" in delivered and "名字" not in delivered
    # The raw transcript keeps the native observation.
    assert "名字" in Path(meta["files"]["raw_source_transcript"]).read_text()

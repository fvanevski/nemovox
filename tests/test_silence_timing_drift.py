"""Silence-anchored ASR timing-drift nomination and corroborated re-anchoring (#177 X2)."""
from __future__ import annotations

from nvidia_transcribe import source_assessment as sa, source_recovery as sr, source_track as st
from nvidia_transcribe.moss_recording import build_native_recording
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.source_recovery_runtime import build_interpretation, validate_interpretation


def _recording(text: str, duration: float = 120.0):
    gen = {
        "text": text,
        "generated_tokens": 80,
        "max_new_tokens": 4096,
        "prompt_len": 100,
        "max_input_tokens": 131072,
        "device": "cuda:0",
        "dtype": "torch.bfloat16",
    }
    return build_native_recording({"path": "ep.wav"}, "zh", {"model": "local"}, gen, duration, "audio")


def _activity(speech, music=(), singing=(), duration: float = 120.0):
    return {
        "schema": sa.ACTIVITY_SCHEMA,
        "audio_sha256": "audio",
        "decoded_duration_s": duration,
        "resource_identity": {"model": "detector"},
        "event_intervals": {
            "speech": [list(x) for x in speech],
            "music": [list(x) for x in music],
            "singing": [list(x) for x in singing],
        },
    }


def test_silence_anchored_drift_nominated_scheduled_and_reanchored_with_acoustic_corroboration():
    # event-00000 sits in pure silence [10, 13], while the actual spoken line and
    # unmatched caption cue occur 6.8s later at [16.8, 19.6].
    native = _recording("[10][S01]原来你住的山谷叫青云谷[13][30][S02]没错[32]")
    act = _activity(speech=[[16.8, 19.6], [30.0, 32.0]])
    cues = [
        {"id": "c1", "start": 16.8, "end": 19.6, "text": "原来你住的山谷叫青云谷", "card": False},
        {"id": "c2", "start": 30.0, "end": 32.0, "text": "没错", "card": False},
    ]
    al = st.align(native["utterances"], cues, "zh")
    al.update(recording_sha256=digest(native), track={"origin": "burned_in_caption"})
    report = sa.assess_native_dialogue(native, act)
    track = sa.nominate_track_differences(native, al, language="zh", activity=act)
    report = {**report, "source_track": track}

    drifts = track.get("silence_timing_drifts") or []
    assert len(drifts) == 1
    assert drifts[0]["event_id"] == "event-00000"
    assert drifts[0]["cue_id"] == "c1"
    assert drifts[0]["offset_s"] == 6.8
    assert drifts[0]["policy"] == sa.SILENCE_DRIFT_POLICY

    selected, _ = sr.windows(native, report, overlaps=[], speech=act["event_intervals"]["speech"])
    drift_win = next(w for w in selected if any(r["kind"] == "silence_drift" for r in w["reasons"]))
    assert drift_win["start_sample"] <= round(16.8 * sr.RATE)
    assert drift_win["end_sample"] >= round(19.6 * sr.RATE)

    # Corroborated by both MOSS crop and independent Whisper on [16.8, 19.6].
    case = {
        "window": drift_win,
        "moss": [{"id": "m0", "source_start": 16.8, "source_end": 19.6, "source_text": "原来你住的山谷叫青云谷"}],
        "independent": [
            {
                "id": "p0",
                "source_start": 16.9,
                "source_end": 19.5,
                "source_text": "原来你住的山谷叫青云谷",
                "no_speech_prob": 0.05,
                "avg_logprob": -0.2,
            }
        ],
    }
    rows, decisions = sr.reconcile(native, [case], act["event_intervals"]["speech"], [])
    assert decisions == [{"kind": "retiming", "native_id": "event-00000", "interpreted_ids": ["event-00000"]}]
    assert rows[0]["source_start"] == 16.8 and rows[0]["source_end"] == 19.6
    assert rows[0]["source_lineage"]["kind"] == "corroborated_retiming"
    assert rows[0]["source_lineage"]["native_interval"] == [10.0, 13.0]
    assert rows[0]["source_lineage"]["evidence"]["silence_drift_cue_id"] == "c1"

    contract = build_interpretation(native, rows, decisions, acquisition={"status": "bounded"})
    validate_interpretation(contract)

    # Without independent Whisper corroboration, track alone never moves timestamps.
    case_no_ind = {**case, "independent": []}
    rows_uncorr, dec_uncorr = sr.reconcile(native, [case_no_ind], act["event_intervals"]["speech"], [])
    assert dec_uncorr == []
    assert rows_uncorr[0]["source_start"] == 10.0 and rows_uncorr[0]["source_end"] == 13.0


def test_silence_drift_guards_reject_active_audio_far_offset_short_text_and_ambiguity():
    # 1. Event with music overlap is not pure silence -> not nominated.
    native = _recording("[10][S01]原来你住的山谷叫青云谷[13]")
    cues = [{"id": "c1", "start": 16.8, "end": 19.6, "text": "原来你住的山谷叫青云谷", "card": False}]
    al = st.align(native["utterances"], cues, "zh")
    al.update(recording_sha256=digest(native), track={"origin": "burned_in_caption"})
    act_music = _activity(speech=[[16.8, 19.6]], music=[[10.0, 11.0]])
    blk = sa.nominate_track_differences(native, al, language="zh", activity=act_music)
    assert "silence_timing_drifts" not in blk

    # 2. Offset > 10s -> not nominated.
    cues_far = [{"id": "c1", "start": 25.0, "end": 28.0, "text": "原来你住的山谷叫青云谷", "card": False}]
    al_far = st.align(native["utterances"], cues_far, "zh")
    al_far.update(recording_sha256=digest(native), track={"origin": "burned_in_caption"})
    blk_far = sa.nominate_track_differences(native, al_far, language="zh", activity=_activity(speech=[[25.0, 28.0]]))
    assert "silence_timing_drifts" not in blk_far

    # 3. Ambiguous two matching cues within +/- 10s (1-to-many) -> not nominated (fail-closed).
    cues_amb = [
        {"id": "c1", "start": 14.0, "end": 16.0, "text": "原来你住的山谷叫青云谷", "card": False},
        {"id": "c2", "start": 17.0, "end": 19.0, "text": "原来你住的山谷叫青云谷", "card": False},
    ]
    al_amb = st.align(native["utterances"], cues_amb, "zh")
    al_amb.update(recording_sha256=digest(native), track={"origin": "burned_in_caption"})
    blk_amb = sa.nominate_track_differences(
        native, al_amb, language="zh", activity=_activity(speech=[[14.0, 16.0], [17.0, 19.0]])
    )
    assert "silence_timing_drifts" not in blk_amb

    # 4. Many-to-one ambiguity (2 silent events matching 1 cue) -> neither nominated.
    native_m2o = _recording("[10][S01]原来你住的山谷叫青云谷[12][14][S01]原来你住的山谷叫青云谷[16]")
    al_m2o = st.align(native_m2o["utterances"], cues, "zh")
    al_m2o.update(recording_sha256=digest(native_m2o), track={"origin": "burned_in_caption"})
    blk_m2o = sa.nominate_track_differences(
        native_m2o, al_m2o, language="zh", activity=_activity(speech=[[16.8, 19.6]])
    )
    assert "silence_timing_drifts" not in blk_m2o


def test_x3_review_advisories_and_unresolved_alternatives_preserve_retiming_and_silence_drift():
    # Silence-drift event whose cue text also differs by a homophone (青云宫 vs 青云谷).
    native = _recording("[10][S01]原来你住的山谷叫青云谷[13][30][S02]这里有魔刀石[33]")
    act = _activity(speech=[[16.8, 19.6], [30.0, 33.0]])
    cues = [
        {"id": "c1", "start": 16.8, "end": 19.6, "text": "原来你住的山谷叫青云宫", "card": False},
        {"id": "c2", "start": 30.0, "end": 33.0, "text": "这里有磨刀石", "card": False},
    ]
    al = st.align(native["utterances"], cues, "zh")
    al.update(recording_sha256=digest(native), track={"origin": "burned_in_caption"})
    report = sa.assess_native_dialogue(native, act)
    track = sa.nominate_track_differences(native, al, language="zh", activity=act)
    report = {**report, "source_track": track}

    selected, _ = sr.windows(native, report, overlaps=[], speech=act["event_intervals"]["speech"])
    drift_win = next(w for w in selected if any(r["kind"] == "silence_drift" for r in w["reasons"]))
    case = {
        "window": drift_win,
        "moss": [{"id": "m0", "source_start": 16.8, "source_end": 19.6, "source_text": "原来你住的山谷叫青云谷"}],
        "independent": [
            {
                "id": "p0",
                "source_start": 16.9,
                "source_end": 19.5,
                "source_text": "原来你住的山谷叫青云谷",
                "no_speech_prob": 0.05,
                "avg_logprob": -0.2,
            }
        ],
    }
    rows, decisions = sr.reconcile(native, [case], act["event_intervals"]["speech"], [])
    # Simulate event-00001 also being speaker-reassigned before source_track.admit.
    rows[1] = sr.interpreted(
        rows[1],
        new_id="event-00001",
        observation=rows[1],
        origin=native["utterances"][1],
        kind="provisional_speaker_reassignment",
        evidence={"reason": "voice_match"},
        speaker="S01",
    )
    decisions.append({"kind": "speaker_reassignment", "native_id": "event-00001", "interpreted_ids": ["event-00001"]})

    rows, track_decisions, dispositions = st.admit(
        rows, track, language="zh", independent=None, lineage_policy=sr.POLICY
    )
    assert dispositions[0]["reason"] == "event_reinterpreted_by_recovery"
    track_with_disp = {**track, "dispositions": dispositions}
    alts = st.unresolved_alternatives(native["utterances"], rows, track_with_disp, "zh")
    alt_ids = {eid for a in alts for eid in a["event_ids"]}
    assert "event-00000" in alt_ids and "event-00001" in alt_ids

    contract = build_interpretation(native, rows, [*decisions, *track_decisions], acquisition={"status": "bounded"})
    contract["source_quality"] = {**report, "source_track": track_with_disp}
    advisories = st.review_advisories(contract)
    # Both the silence-drift retimed event AND the speaker-reassigned event get canonical-bound advisories.
    assert "event-00000" in advisories and advisories["event-00000"]["track_text"] == "原来你住的山谷叫青云宫"
    assert st.bound_advisory(advisories["event-00000"], "event-00000", rows[0]["source_text"])
    assert "event-00001" in advisories and advisories["event-00001"]["track_text"] == "这里有磨刀石"
    assert st.bound_advisory(advisories["event-00001"], "event-00001", rows[1]["source_text"])


def test_x4_silence_drift_retiming_preserves_offline_rerender_parity(tmp_path):
    import json
    from dataclasses import replace
    from pathlib import Path
    from nvidia_transcribe import subtitle_pipeline as pipeline
    from nvidia_transcribe.translation import TranslationConfig
    from nvidia_transcribe.translation_review import TranslationReviewConfig

    native = _recording("[10][S01]原来你住的山谷叫青云谷[13][30][S02]没错[32]")
    act = _activity(speech=[[16.8, 19.6], [30.0, 32.0]])
    cues = [
        {"id": "c1", "start": 16.8, "end": 19.6, "text": "原来你住的山谷叫青云宫", "card": False},
        {"id": "c2", "start": 30.0, "end": 32.0, "text": "没错", "card": False},
    ]
    al = st.align(native["utterances"], cues, "zh")
    al.update(recording_sha256=digest(native), track={"origin": "burned_in_caption"})
    report = sa.assess_native_dialogue(native, act)
    track = sa.nominate_track_differences(native, al, language="zh", activity=act)
    report = {**report, "source_track": track}

    selected, _ = sr.windows(native, report, overlaps=[], speech=act["event_intervals"]["speech"])
    drift_win = next(w for w in selected if any(r["kind"] == "silence_drift" for r in w["reasons"]))
    case = {
        "window": drift_win,
        "moss": [{"id": "m0", "source_start": 16.8, "source_end": 19.6, "source_text": "原来你住的山谷叫青云谷"}],
        "independent": [
            {
                "id": "p0",
                "source_start": 16.9,
                "source_end": 19.5,
                "source_text": "原来你住的山谷叫青云谷",
                "no_speech_prob": 0.05,
                "avg_logprob": -0.2,
            }
        ],
    }
    rows, decisions = sr.reconcile(native, [case], act["event_intervals"]["speech"], [])
    rows, track_decisions, dispositions = st.admit(
        rows, track, language="zh", independent=None, lineage_policy=sr.POLICY
    )
    track_with_disp = {
        **track,
        "dispositions": dispositions,
        "unresolved_alternatives": st.unresolved_alternatives(native["utterances"], rows, {**track, "dispositions": dispositions}, "zh"),
    }
    contract = build_interpretation(native, rows, [*decisions, *track_decisions], acquisition={"status": "bounded"})
    contract["source_quality"] = {**report, "source_track": track_with_disp}
    for r in contract["utterances"]:
        r["translated_text"] = r["source_text"]
    contract["target_language"] = "en"
    contract["translation"] = {"backend": "none", "status": "skipped"}
    contract["translation_review"] = {"status": "disabled"}

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "translated.contract.json").write_text(json.dumps(contract, ensure_ascii=False), encoding="utf-8")
    cfg = pipeline.SubtitlePipelineConfig(
        source_language="zh",
        translation=TranslationConfig(backend="none"),
        translation_review=TranslationReviewConfig(profile="off"),
        episode_stem="ep",
        re_render_only=True,
        formats=("srt", "ass"),
    )
    m1 = pipeline.generate_subtitles(output_dir=out_dir, config=cfg)
    srt1, ass1 = Path(m1["files"]["srt"]).read_bytes(), Path(m1["files"]["ass"]).read_bytes()
    m2 = pipeline.generate_subtitles(output_dir=out_dir, config=replace(cfg, re_render_only=True))
    assert Path(m2["files"]["srt"]).read_bytes() == srt1
    assert Path(m2["files"]["ass"]).read_bytes() == ass1
    # Re-anchored timestamp (00:00:16,800) appears in SRT, not the silent 00:00:10,000 timestamp.
    assert "00:00:16,800" in srt1.decode("utf-8")
    assert "00:00:10,000" not in srt1.decode("utf-8")
    # Corroborated silence-drift cue is NOT reported as unrecovered.
    assert sr.unrecovered_captioned_lines(track_with_disp, rows) == []


def test_x3_reinterpreted_advisories_respect_adopted_name_and_omission_guards():
    native = _recording("[10][S01]阿育娅在这里[13]")
    act = _activity(speech=[[10.0, 13.0]])
    # Track changes adopted name 阿育娅 -> 阿育亚 and omits 在这里 (track_omission_not_taken).
    cues = [{"id": "c1", "start": 10.0, "end": 13.0, "text": "阿育亚", "card": False}]
    al = st.align(native["utterances"], cues, "zh")
    al.update(recording_sha256=digest(native), track={"origin": "burned_in_caption"})
    track = sa.nominate_track_differences(native, al, language="zh", activity=act)
    track["adopted_names"] = ["阿育娅"]
    reassigned = sr.interpreted(
        native["utterances"][0],
        new_id="event-00000",
        observation=native["utterances"][0],
        origin=native["utterances"][0],
        kind="provisional_speaker_reassignment",
        evidence={"reason": "voice_match"},
        speaker="S02",
    )
    rows, _, dispositions = st.admit([reassigned], track, language="zh", independent=None, lineage_policy=sr.POLICY)
    assert dispositions[0]["reason"] == "event_reinterpreted_by_recovery"
    contract = build_interpretation(
        native, rows, [{"kind": "speaker_reassignment", "native_id": "event-00000", "interpreted_ids": ["event-00000"]}],
        acquisition={"status": "bounded"},
    )
    contract["source_quality"] = {"source_track": {**track, "dispositions": dispositions}}
    assert st.review_advisories(contract) == {}

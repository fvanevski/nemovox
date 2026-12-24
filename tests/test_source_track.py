import math
import json
from pathlib import Path

import pytest

from nvidia_transcribe import recognition_hints as rh
from nvidia_transcribe import source_track as st


def ev(i, text, start, end):
    return {"id": f"event-{i:05d}", "source_text": text, "source_start": start, "source_end": end,
            "speaker_id": "S01"}


def cue(text, start, end, **kw):
    return {"start": start, "end": end, "text": text, **kw}


def by_id(record):
    return {r["event_id"]: r for r in record["events"]}


@pytest.mark.parametrize("native,track,expected", [
    ("我们走吧", "我们走吧", "identical"),
    ("你明天能来吗", "嗯你明天能来吗", "format_variant"),       # interjection
    ("你说得对", "你说的对", "format_variant"),               # de-particle
    ("再加上三分之一", "再加上三分之一", "identical"),
    ("看著我", "看着我", "format_variant"),                          # variant form
    ("我知道", "我我知道", "format_variant"),                 # stutter
    ("快走快走快走", "快走快走", "format_variant"),                    # repetition count
    ("这玩意儿是真的", "这玩意是真的", "format_variant"),              # erhua
    ("儿子来了", "女儿来了", "lexical_difference"),
    ("他的公式", "他的攻势", "same_reading_difference"),             # near-homophone
    ("怎么回家", "怎么开门", "lexical_difference"),
    ("这是谁", "", "no_track_text"),
])
def test_classes(native, track, expected):
    assert st.classify(native, track, "zh")[0] == expected


def test_numeral_formatting_is_not_a_difference():
    record = st.align([ev(0, "再加上1/3", 0, 3)], [cue("再加上三分之一", 0, 3)], "zh")
    assert record["events"][0]["class"] == "identical"


def test_cue_spanning_two_events_is_projected_onto_each():
    events = [ev(0, "真没想到", 0.0, 1.0), ev(1, "你今天来得这么早", 1.5, 3.0)]
    record = st.align(events, [cue("真没想到你今天来得这么早", 0.0, 3.0)], "zh")
    rows = by_id(record)
    assert rows["event-00000"]["track_text"] == "真没想到"
    assert rows["event-00001"]["track_text"] == "你今天来得这么早"
    assert {r["class"] for r in rows.values()} == {"identical"}
    assert rows["event-00000"]["cue_ids"] == rows["event-00001"]["cue_ids"] == ["cue-00000"]


def test_event_spanning_two_cues_joins_them():
    record = st.align([ev(0, "如果你能明天早点出发", 0, 4)],
                      [cue("如果你能", 0, 1.5), cue("明天早点出发", 1.6, 4)], "zh")
    row = record["events"][0]
    assert row["class"] == "identical" and row["cue_ids"] == ["cue-00000", "cue-00001"]


def test_merged_clauses_surface_as_a_lexical_difference():
    # The recognizer wrote one clause where the track has two antithetical ones.
    events = [ev(0, "这本书啊", 0, 1.5), ev(1, "动则不动", 2.0, 4.0), ev(2, "这玩意儿是真的", 4.5, 6)]
    cues = [cue("这本书啊", 0, 1.5), cue("冷则不动", 2.0, 3.0), cue("动则不冷", 3.0, 4.0),
            cue("这玩意是真的", 4.5, 6)]
    rows = by_id(st.align(events, cues, "zh"))
    assert rows["event-00001"]["class"] == "lexical_difference"
    assert len(rows["event-00001"]["track_text"]) == 8
    assert rows["event-00000"]["class"] == "identical"
    assert rows["event-00002"]["class"] == "format_variant"


def test_timing_offset_within_cluster_pad_still_aligns():
    record = st.align([ev(0, "天气真好啊", 10.0, 12.0)], [cue("天气真好", 12.2, 13.0)], "zh")
    assert record["events"][0]["class"] == "format_variant"


def test_missing_cue_and_unmatched_cue():
    events = [ev(0, "我先走了", 0, 2), ev(1, "怎么回事", 10, 11)]
    cues = [cue("我先走了", 0, 2), cue("快走", 20, 21)]
    record = st.align(events, cues, "zh")
    assert by_id(record)["event-00001"]["class"] == "no_track_text"
    assert [c["id"] for c in record["unmatched_cues"]] == ["cue-00001"]
    assert record["counts"]["no_track_text"] == 1 and record["counts"]["identical"] == 1


def test_bracketed_cards_are_excluded():
    events = [ev(0, "某人", 1280.8, 1281.3)]
    cues = [cue("(某人：冷则不动，动则不冷)", 1279.0, 1281.2), cue("(以上内容纯属虚构)", 10, 12, card=True)]
    record = st.align(events, cues, "zh")
    assert [x["cue_id"] for x in record["excluded_cues"]] == ["cue-00000", "cue-00001"]
    assert record["events"][0]["class"] == "no_track_text"


def test_japanese_kana_spelling_is_a_format_variant():
    record = st.align([ev(0, "ありがとう", 0, 1)], [cue("有難う", 0, 1)], "ja")
    assert record["events"][0]["class"] == "format_variant"


def test_read_track_flags_cards(monkeypatch):
    srt = ("1\n00:00:01,000 --> 00:00:02,000\n{\\an8}(以上内容纯属虚构 请勿模仿)\n\n"
           "2\n00:00:03,000 --> 00:00:04,000\n你好（笑）\n\n")
    monkeypatch.setattr(rh.subprocess, "check_output", lambda *a, **k: srt.encode())
    cues = rh.read_track("m.mkv", {"stream_index": 3})
    assert [(c["id"], c["card"], c["text"]) for c in cues] == [
        ("cue-00000", True, "(以上内容纯属虚构 请勿模仿)"), ("cue-00001", False, "你好")]


# --- recognition integration ---------------------------------------------------

from test_recognition_hints import FIRST, HINTED, TRACK, Passes, cue as track_cue  # noqa: E402


@pytest.fixture
def with_track(monkeypatch):
    monkeypatch.setattr(rh, "source_tracks", lambda media, lang: [{"stream_index": 3, "title": "s"}])
    monkeypatch.setattr(rh, "read_track", lambda media, track: [track_cue(i, t) for i, t in enumerate(TRACK)])


def test_record_binds_the_adopted_recording(tmp_path, with_track):
    contract, receipt, _ = rh.recognize("m.mkv", output_dir=tmp_path, policy="auto", language="zh",
                                        run_pass=Passes(HINTED), resume=True, root=tmp_path / "store")
    record = json.loads((tmp_path / st.NAME).read_text())
    assert record["schema"] == st.SCHEMA and record["recording_sha256"] == rh.digest(contract)
    assert record["track"]["stream_index"] == 3
    assert receipt["source_track_alignment"]["status"] == "recorded"
    assert receipt["source_track_alignment"]["sha256"] == st.digest(record)
    # The hinted pass writes the name as the track does; the pronoun homophone remains.
    assert record["counts"]["identical"] == 9 and record["counts"]["same_reading_difference"] == 3
    # Deterministic on resume.
    rh.recognize("m.mkv", output_dir=tmp_path, policy="auto", language="zh",
                 run_pass=Passes(HINTED), resume=True, root=tmp_path / "store")
    assert json.loads((tmp_path / st.NAME).read_text()) == record


def test_no_admitted_track_means_no_record(tmp_path, monkeypatch):
    monkeypatch.setattr(rh, "source_tracks", lambda media, lang: [])
    _, receipt, _ = rh.recognize("m.mkv", output_dir=tmp_path, policy="auto", language="zh",
                                 run_pass=Passes(), resume=True, root=tmp_path / "store")
    assert not (tmp_path / st.NAME).exists() and "source_track_alignment" not in receipt


def test_unreadable_track_on_alignment_is_recorded_not_fatal(tmp_path, with_track, monkeypatch):
    calls = []
    real = rh.read_track
    def flaky(media, track):
        calls.append(1)
        if len(calls) > 1:
            raise OSError("gone")
        return real(media, track)
    monkeypatch.setattr(rh, "read_track", flaky)
    contract, receipt, _ = rh.recognize("m.mkv", output_dir=tmp_path, policy="auto", language="zh",
                                        run_pass=Passes(HINTED), resume=True, root=tmp_path / "store")
    assert receipt["status"] == "hinted_spliced"
    assert receipt["source_track_alignment"] == {"status": "unreadable", "error": "OSError"}


# --- F2: material-difference nominations ----------------------------------------

from nvidia_transcribe import source_assessment as sa  # noqa: E402
from nvidia_transcribe.recording_context import digest  # noqa: E402


def native(rows, duration=60.0):
    return {"native_dialogue": {"audio_sha256": "a" * 64, "decoded_duration_s": duration},
            "utterances": rows}


def aligned(contract, cues):
    record = st.align(contract["utterances"], cues, "zh")
    record["recording_sha256"] = digest(contract)
    return record


ROWS = [ev(0, "他的公式", 0, 2), ev(1, "你说得对", 3, 5), ev(2, "怎么回家", 6, 8),
        ev(3, "我们占了这么大一便宜", 9, 11), ev(4, "某人", 20, 21), ev(5, "风吹花落", 30, 33)]
CUES = [cue("他的攻势", 0, 2), cue("你说的对", 3, 5), cue("怎么开门", 6, 8),
        cue("我们占了这么大一个便宜", 9, 11), cue("风吹叶落", 30, 33)]


def test_material_differences_are_nominated_unresolved():
    contract = native(ROWS)
    block = sa.nominate_track_differences(contract, aligned(contract, CUES), language="zh")
    assert [n["event_id"] for n in block["nominations"]] == ["event-00000", "event-00002", "event-00005"]
    first = block["nominations"][0]
    assert first["class"] == "same_reading_difference" and first["track_text"] == "他的攻势"
    assert first["status"] == "unresolved" and first["source_truth_accepted"] is False
    assert first["differing_characters"] == 2
    # One omitted measure word is editorial.
    assert block["excluded"] == {"function_word": 1, "lyric_marked": 0, "singing": 0}
    assert block["singing_exclusion"] == "unavailable"
    assert block["no_track_text_event_ids"] == ["event-00004"]


def singing_block(rows, cues, singing, duration=200.0):
    contract = native(rows, duration)
    activity = {"audio_sha256": "a" * 64, "event_intervals": {"speech": [], "music": [], "singing": singing}}
    return sa.nominate_track_differences(contract, aligned(contract, cues), language="zh", activity=activity)


LINE = [ev(0, "风吹花落", 100, 104)]
LINE_CUE = [cue("风吹叶落", 100, 104)]


def test_an_event_inside_a_song_is_excluded():
    # Phrases of one song, separated by breaths; the line itself falls on a breath.
    block = singing_block(LINE, LINE_CUE, [[80, 92], [94, 100.5], [103.4, 115]])
    assert block["nominations"] == [] and block["excluded"]["singing"] == 1
    assert block["singing_exclusion"] == "applied"
    assert block["sung_passages"] == [[80.0, 115.0]] and block["singing_excluded_event_ids"] == ["event-00000"]


def test_dialogue_over_a_short_singing_fragment_is_nominated():
    # A processed (echoing) voice: most of the line is classified as singing.
    block = singing_block(LINE, LINE_CUE, [[100.5, 103]])
    assert [n["event_id"] for n in block["nominations"]] == ["event-00000"]
    assert block["excluded"]["singing"] == 0 and block["sung_passages"] == []


def test_scattered_fragments_do_not_make_a_song():
    # 40 s of fragments, but every pause is longer than a breath between phrases.
    scattered = [[80 + 6 * i, 82.5 + 6 * i] for i in range(7)]
    assert singing_block(LINE, LINE_CUE, scattered)["sung_passages"] == []


@pytest.mark.parametrize("end, passages", [(109.9, []), (110.0, [[80.0, 110.0]])])
def test_a_sung_passage_has_a_minimum_length(end, passages):
    assert singing_block(LINE, LINE_CUE, [[80, end]])["sung_passages"] == passages


def test_a_line_mostly_outside_the_song_is_nominated():
    assert singing_block(LINE, LINE_CUE, [[60, 101.9]])["excluded"]["singing"] == 0
    assert singing_block(LINE, LINE_CUE, [[60, 102]])["excluded"]["singing"] == 1


def test_alignment_must_bind_the_recording():
    contract = native(ROWS)
    record = aligned(contract, CUES)
    with pytest.raises(ValueError, match="does not bind"):
        sa.nominate_track_differences(native(ROWS[:-1]), record, language="zh")


def test_pipeline_records_nominations_in_source_quality(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from dataclasses import replace
    from nvidia_transcribe import subtitle_pipeline as pipeline
    from nvidia_transcribe.translation import TranslationConfig
    from nvidia_transcribe.translation_review import TranslationReviewConfig
    from test_moss_recording import build
    from test_recognition_hints import ASR, TRACK
    media = tmp_path / "episode.wav"
    media.write_bytes(b"media")
    first = build("".join(f"[{i*2+1}][S01]{t}[{i*2+2}]" for i, t in enumerate(ASR)))
    hinted = build("".join(f"[{i*2+1}][S01]{t.replace('夕', '汐')}[{i*2+2}]" for i, t in enumerate(ASR)))
    track = list(TRACK)
    track[4] = "今天下雨了"  # a material lexical difference
    monkeypatch.setattr(rh, "source_tracks", lambda media, lang: [{"stream_index": 3, "title": "s"}])
    monkeypatch.setattr(rh, "read_track", lambda media, t: [
        *(cue(x, i*2+1, i*2+2) for i, x in enumerate(track)),
        cue("(张三)", 100, 102, card=True, card_lines=["张三"])])
    monkeypatch.setenv("NEMOVOX_SERIES_GLOSSARY_DIR", str(tmp_path / "store"))
    monkeypatch.setattr(pipeline, "process_moss_media",
                        lambda path, **kw: {"contract": hinted if kw.get("hotwords") else first, "resume": "reused"})
    cfg = pipeline.SubtitlePipelineConfig(source_language="zh", translation=TranslationConfig(backend="none"),
        translation_review=TranslationReviewConfig(profile="off"), episode_stem="clip", source_quality="auto")
    meta = pipeline.generate_subtitles(media, output_dir=tmp_path / "out", config=cfg,
        lifecycle=object(), lifecycle_resources={"asr": SimpleNamespace(adapter="moss_events")})
    block = json.loads((tmp_path / "out" / "source-quality.json").read_text())["source_track"]
    nominated = {n["event_id"]: n for n in block["nominations"]}
    assert "event-00004" in nominated and nominated["event-00004"]["class"] == "lexical_difference"
    assert meta["source_quality"]["source_track"]["alignment_sha256"] == block["alignment_sha256"]
    # The card is recorded as a sign, reported in metadata, and is not a dialogue event.
    signs = json.loads((tmp_path / "out" / st.SIGNS_NAME).read_text())
    assert [x["text"] for x in signs["signs"]] == ["张三"]
    assert meta["recognition_hints"]["source_track_signs"]["sha256"] == st.digest(signs)
    assert "张三" not in Path(meta["files"]["translated_contract"]).read_text()
    # The canonical source is unchanged: nominations are evidence only.
    rows = json.loads(Path(meta["files"]["translated_contract"]).read_text())["utterances"]
    assert rows[4]["source_text"] == ASR[4]
    # The export shows the unresolved track reading beside it; the raw transcript does not.
    assert [x["event_ids"] for x in block["unresolved_alternatives"]] == [["event-00004"]]
    refined, raw = (Path(meta["files"][k]) for k in ("refined_source_transcript", "raw_source_transcript"))
    [marked] = [line for line in refined.read_text().splitlines() if "⟦" in line]
    assert marked.startswith("[event-00004]") and f"S01: {ASR[4]} ⟦track: 今天下雨了" in marked
    assert "⟦" not in raw.read_text() and "⟦" not in Path(meta["files"]["translated_contract"]).read_text()
    before = refined.read_bytes()
    pipeline.generate_subtitles(media, output_dir=tmp_path / "out", config=cfg,
        lifecycle=object(), lifecycle_resources={"asr": SimpleNamespace(adapter="moss_events")})
    assert refined.read_bytes() == before
    off = pipeline.generate_subtitles(media, output_dir=tmp_path / "off",
        config=replace(cfg, recognition_hints="off"),
        lifecycle=object(), lifecycle_resources={"asr": SimpleNamespace(adapter="moss_events")})
    assert "source_track" not in json.loads((tmp_path / "off" / "source-quality.json").read_text())
    assert not (tmp_path / "off" / st.SIGNS_NAME).exists()
    assert "⟦" not in Path(off["files"]["refined_source_transcript"]).read_text()


# --- F3: admission ------------------------------------------------------------------

def nominations(rows, cues):
    contract = native(rows)
    return contract, sa.nominate_track_differences(contract, aligned(contract, cues), language="zh")


@pytest.mark.parametrize("native_raw,track,expected", [
    ("他的公式，对吧", "他的攻势对吧", "他的攻势，对吧"),          # punctuation kept
    ("再加上1/3的公式", "再加上三分之一的攻势", "再加上1/3的攻势"),   # numeral style kept
    ("动则不动", "冷则不动动则不冷", "冷则不动动则不冷"),            # merged clauses restored
    ("这不也就是你的公式吗", "哎呀这不就是你的攻势嘛", "这不也就是你的攻势吗"),  # format and function word kept
])
def test_patch_takes_only_material_differences(native_raw, track, expected):
    assert st.patched(native_raw, st._comparable(track, "zh"), "zh") == expected


def test_same_reading_is_admitted_without_acoustic_evidence():
    contract, block = nominations(ROWS, CUES)
    rows, decisions, dispositions = st.admit(contract["utterances"], block, language="zh",
                                             independent=None, lineage_policy="source-recovery/v1")
    status = {d["event_id"]: d for d in dispositions}
    assert {k: status["event-00000"][k] for k in ("status", "rule", "partial")} == {
        "status": "admitted", "rule": "same_reading_orthography", "partial": False}
    assert status["event-00002"]["reason"] == "no_independent_acoustic_observation"
    assert decisions == [{"kind": "source_track_reading", "native_id": "event-00000",
                          "interpreted_ids": ["event-00000"]}]
    row = rows[0]
    assert row["source_text"] == "他的攻势" and row["source_start"] == 0 and row["speaker_id"] == "S01"
    lineage = row["source_lineage"]
    assert lineage["kind"] == "source_track_reading" and lineage["evidence"]["native_text"] == "他的公式"
    assert lineage["timing_status"] == "unchanged_native_segment"
    # Untouched rows are the native rows.
    assert rows[1] is contract["utterances"][1]


@pytest.mark.parametrize("heard,admitted", [
    ("怎么开门呢", True),                 # independent recognizer reads the track's words
    ("怎么回家", False),                  # it reads the native words
    ("天气不错", False),                  # it reads neither
])
def test_lexical_difference_needs_independent_agreement(heard, admitted):
    contract, block = nominations(ROWS, CUES)
    independent = [{"source_text": heard, "source_start": 5.8, "source_end": 8.2}]
    rows, decisions, dispositions = st.admit(contract["utterances"], block, language="zh",
                                             independent=independent, lineage_policy="source-recovery/v1")
    d = {x["event_id"]: x for x in dispositions}["event-00002"]
    assert (d["status"] == "admitted") is admitted
    assert (rows[2]["source_text"] == "怎么开门") is admitted
    if not admitted:
        assert d["reason"] == "independent_observation_does_not_favor_track"


def test_recovery_reinterpreted_event_is_not_readmitted():
    contract, block = nominations(ROWS, CUES)
    rows = [dict(r) for r in contract["utterances"]]
    rows[0]["source_lineage"] = {"kind": "corroborated_retiming"}
    _, decisions, dispositions = st.admit(rows, block, language="zh", independent=None,
                                          lineage_policy="source-recovery/v1")
    assert dispositions[0]["reason"] == "event_reinterpreted_by_recovery" and not decisions


def test_lexical_nominations_get_recovery_windows_first():
    from nvidia_transcribe import source_recovery as policy
    contract, block = nominations(ROWS, CUES)
    recording = {**contract, "source_language": "zh"}
    report = {"investigation_nominations": [], "source_track": block}
    selected, deferred = policy.windows(recording, report, [], [])
    reasons = [r for w in selected for r in w["reasons"]]
    assert {(r["kind"], tuple(r["native_ids"])) for r in reasons} == {
        ("track", ("event-00002",)), ("track", ("event-00005",))}


def test_interpretation_ledger_accepts_track_readings(tmp_path, monkeypatch):
    from nvidia_transcribe import subtitle_pipeline as pipeline
    from nvidia_transcribe.translation import TranslationConfig
    from nvidia_transcribe.translation_review import TranslationReviewConfig
    from nvidia_transcribe.source_recovery_runtime import validate_interpretation
    from types import SimpleNamespace
    from test_moss_recording import build
    from test_recognition_hints import ASR, TRACK
    media = tmp_path / "episode.wav"
    media.write_bytes(b"media")
    first = build("".join(f"[{i*2+1}][S01]{t}[{i*2+2}]" for i, t in enumerate(ASR)))
    hinted = build("".join(f"[{i*2+1}][S01]{t.replace('夕', '汐')}[{i*2+2}]" for i, t in enumerate(ASR)))
    track = list(TRACK)
    track[4] = "今天下雨了"
    monkeypatch.setattr(rh, "source_tracks", lambda media, lang: [{"stream_index": 3, "title": "s"}])
    monkeypatch.setattr(rh, "read_track", lambda media, t: [cue(x, i*2+1, i*2+2) for i, x in enumerate(track)])
    monkeypatch.setenv("NEMOVOX_SERIES_GLOSSARY_DIR", str(tmp_path / "store"))
    monkeypatch.setattr(pipeline, "process_moss_media",
                        lambda path, **kw: {"contract": hinted if kw.get("hotwords") else first, "resume": "reused"})
    cfg = pipeline.SubtitlePipelineConfig(source_language="zh", translation=TranslationConfig(backend="none"),
        translation_review=TranslationReviewConfig(profile="off"), episode_stem="clip", source_quality="auto")
    meta = pipeline.generate_subtitles(media, output_dir=tmp_path / "out", config=cfg,
        lifecycle=object(), lifecycle_resources={"asr": SimpleNamespace(adapter="moss_events")})
    contract = json.loads(Path(meta["files"]["translated_contract"]).read_text())
    validate_interpretation(contract)
    rows = {r["id"]: r for r in contract["utterances"]}
    block = json.loads((tmp_path / "out" / "source-quality.json").read_text())["source_track"]
    status = {d["event_id"]: d["status"] for d in block["dispositions"]}
    # Pronoun homophones take the track's written form; the lexical one stays native.
    admitted = [uid for uid, s in status.items() if s == "admitted"]
    assert len(admitted) == 3 and status["event-00004"] == "unresolved"
    assert all("她" in rows[uid]["source_text"] for uid in admitted)
    assert rows["event-00004"]["source_text"] == ASR[4]
    native_rows = {r["id"]: r for r in contract["source_interpretation"]["native_utterances"]}
    assert all("他" in native_rows[uid]["source_text"] for uid in admitted)


@pytest.mark.parametrize("heard,admitted", [("冷则不动动则不冷", True), ("动则不动", False)])
def test_omitted_clause_needs_the_clause_to_be_heard(heard, admitted):
    rows = [ev(0, "动则不动", 0, 3)]
    contract, block = nominations(rows, [cue("冷则不动", 0, 1.5), cue("动则不冷", 1.5, 3)])
    out, _, dispositions = st.admit(contract["utterances"], block, language="zh",
        independent=[{"source_text": heard, "source_start": 0.1, "source_end": 2.9}],
        lineage_policy="source-recovery/v1")
    assert (dispositions[0]["status"] == "admitted") is admitted
    assert out[0]["source_text"] == ("冷则不动动则不冷" if admitted else "动则不动")


def test_recovery_branch_receives_the_alignment(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from nvidia_transcribe import subtitle_pipeline as pipeline
    from nvidia_transcribe import source_recovery_runtime as rt
    from nvidia_transcribe.translation import TranslationConfig
    from nvidia_transcribe.translation_review import TranslationReviewConfig
    from test_moss_recording import build
    from test_recognition_hints import ASR, TRACK
    media = tmp_path / "episode.wav"
    media.write_bytes(b"media")
    first = build("".join(f"[{i*2+1}][S01]{t}[{i*2+2}]" for i, t in enumerate(ASR)))
    monkeypatch.setattr(rh, "source_tracks", lambda media, lang: [{"stream_index": 3, "title": "s"}])
    monkeypatch.setattr(rh, "read_track", lambda media, t: [cue(x, i*2+1, i*2+2) for i, x in enumerate(TRACK)])
    monkeypatch.setenv("NEMOVOX_SERIES_GLOSSARY_DIR", str(tmp_path / "store"))
    monkeypatch.setattr(pipeline, "process_moss_media", lambda path, **kw: {"contract": first, "resume": "reused"})
    seen = {}
    def recover(contract, **kw):
        seen.update(kw)
        report = {**sa.assess_native_dialogue(contract), "source_track": {"status": "assessed", "nominations": []}}
        return contract, report, "computed_activity"
    monkeypatch.setattr(rt, "recover_source", recover)
    monkeypatch.setattr(rt, "configured", lambda resources: True)
    cfg = pipeline.SubtitlePipelineConfig(source_language="zh", translation=TranslationConfig(backend="none"),
        translation_review=TranslationReviewConfig(profile="off"), episode_stem="clip", source_quality="auto",
        recognition_hints="auto")
    pipeline.generate_subtitles(media, output_dir=tmp_path / "out", config=cfg, lifecycle=object(),
        lifecycle_resources={"asr": SimpleNamespace(adapter="moss_events")})
    assert seen["track_alignment"]["schema"] == st.SCHEMA
    assert json.loads((tmp_path / "out" / "source-quality.json").read_text())["source_track"]["nominations"] == []


# --- F4: review literal evidence ----------------------------------------------------

def _provider(contract, alignment):
    from nvidia_transcribe.review_evidence import ReviewEvidenceProvider
    return ReviewEvidenceProvider(media_path=None, contract=contract, lifecycle=None, review_resource=None,
        visual_resource=None, acoustic_resource=None, review_client=None, source_track=alignment)


def _caption(uid):
    from nvidia_transcribe.caption_context import CAPTION_FOCUS, CAPTION_QUESTION
    return {"kind": "visual", "reference_id": uid, "question": CAPTION_QUESTION, "focus": CAPTION_FOCUS}


def test_caption_reads_are_answered_from_the_aligned_track():
    rows = ROWS + [ev(9, "没有字幕的话", 40, 42)]
    contract = native(rows)
    alignment = aligned(contract, CUES)
    p = _provider(contract, alignment)
    receipt = p.collect("event-00002", _caption("event-00002"))
    assert receipt["status"] == "observed" and receipt["kind"] == "source_track"
    [literal] = receipt["visible_text"]
    assert literal["literal_text"] == "怎么开门" and literal["related_occurrence_ids"] == ["event-00002"]
    assert literal["cue_ids"] and literal["authority"] == "editorial_source_track_not_speech"
    assert literal["caption_id"].startswith("track-") and receipt["provider"] == p.identity
    assert p.telemetry["track_literal_answers"] == 1 and p.telemetry["visual_attempts"] == 0
    # Another occurrence may read this line's caption; it is still bound to this line.
    other = p.collect("event-00001", _caption("event-00002"))
    assert other["visible_text"][0]["related_occurrence_ids"] == ["event-00002"]
    # Without track text, or for a scene read, the ordinary path applies.
    assert p.collect("event-00009", _caption("event-00009"))["status"] == "media_unavailable"
    scene = {"kind": "visual", "reference_id": "event-00002", "question": "Who speaks?", "focus": "scene"}
    assert p.collect("event-00002", scene)["status"] == "media_unavailable"
    # A retained answer must match the current track.
    p.restore(receipt)
    with pytest.raises(ValueError, match="source-track literal"):
        p.restore({**receipt, "visible_text": [{**literal, "literal_text": "别的"}]})


def test_no_track_leaves_the_provider_unchanged():
    contract = native(ROWS)
    p = _provider(contract, None)
    assert "source_track_alignment_sha256" not in p.identity
    assert p.track_literal("event-00002", _caption("event-00002")) is None
    assert p.collect("event-00002", _caption("event-00002"))["status"] == "media_unavailable"


def test_review_cites_track_literal_without_a_physical_read(tmp_path):
    from test_recording_review import row, config, Model, run
    rows = [row(0, "怎么回家", "How do I get home?"), row(1, "别急", "Easy.")]
    contract = native([{**r} for r in rows])
    alignment = aligned(contract, [cue("怎么开门", 0, 1), cue("别急", 10, 11)])
    real = _provider(contract, alignment)

    class Provider:
        identity = real.identity
        rows = real.rows
        def __init__(self):
            self.physical = []
        def track_literal(self, uid, request):
            return real.track_literal(uid, request)
        def collect(self, uid, request):
            answered = real.track_literal(uid, request)
            if answered is None:
                self.physical.append(uid)
                return {"target_id": uid, "request": request, "provider": self.identity, "status": "media_unavailable"}
            return answered

    english = {"event-00000": "How do I get home?", "event-00001": "Easy."}

    def propose(t, p):
        uid = t["utterance_id"]
        if "supplementary_observations" in p:
            cap = p["admissible_caption_ids"][uid]
            return {"corrected_text": "How do I open the door?" if uid == "event-00000" else english[uid],
                    "caption_evidence_ids": cap}
        # Two caption reads under a one-read budget: track answers use no slot.
        return {"corrected_text": english[uid],
                "evidence_request": {**_caption(uid), "reason": "Unclear wording."}}
    provider, client = Provider(), Model(propose)
    out, report = run(rows, client, evidence_provider=provider, checkpoint_path=tmp_path / "r.json",
                      cfg=config(max_evidence_requests_per_batch=1))
    assert provider.physical == [], report
    assert not report["errors"], report["errors"]
    supplemented = [c for c in client.calls if "supplementary_observations" in c]
    assert supplemented and all(o["kind"] == "source_track" and o["status"] == "observed"
                                for c in supplemented for o in c["supplementary_observations"])
    assert {o["target_id"] for c in supplemented for o in c["supplementary_observations"]} == {
        "event-00000", "event-00001"}
    assert supplemented[0]["caption_literal_alternatives"]["event-00000"][0]["literal_text"] == "怎么开门"
    assert out[0]["translated_text"] == "How do I open the door?"


def test_unresolved_track_difference_is_shown_beside_the_native_source(tmp_path):
    from test_recording_review import row, Model, run
    rows = [row(0, "怎么回家", "How do I get home?"), row(1, "别急", "Easy.")]
    literal = {"track_text": "怎么开门", "cue_ids": ["cue-00000"], "status": "unresolved_source_track_difference",
               "authority": "editorial_source_track_not_speech"}
    systems = []

    class Capture(Model):
        def complete(self, *, messages, **kwargs):
            systems.append(messages[0]["content"])
            return super().complete(messages=messages, **kwargs)
    client = Capture(lambda t, p: {"corrected_text": "Line."})
    run(rows, client, checkpoint_path=tmp_path / "r.json", source_track_literals={"event-00000": literal})
    first = client.calls[0]["target_utterances"]
    assert first[0]["source_track_literal"] == literal and "source_track_literal" not in first[1]
    assert first[0]["source_text"] == "怎么回家"
    assert "source_track_literal is the recording's own" in systems[0]
    plain = Capture(lambda t, p: {"corrected_text": "Line."})
    systems.clear()
    run(rows, plain, checkpoint_path=tmp_path / "s.json")
    assert "source_track_literal" not in systems[0]


def test_pipeline_lists_only_unresolved_nominations():
    from nvidia_transcribe.subtitle_pipeline import _unresolved_track_literals
    contract, block = nominations(ROWS, CUES)
    _, _, dispositions = st.admit(contract["utterances"], block, language="zh", independent=None,
                                  lineage_policy="source-recovery/v1")
    literals = _unresolved_track_literals({**contract, "source_quality": {"source_track":
                                           {**block, "dispositions": dispositions}}})
    assert set(literals) == {"event-00002", "event-00005"}
    assert literals["event-00002"]["track_text"] == "怎么开门"
    assert _unresolved_track_literals(contract) == {}


def gap(s, e):
    return {"kind": "speech_activity_outside_native_events", "start_s": s, "end_s": e}


def windowed(rows, track, *, gaps=(), overlaps=(), duration=600.0):
    from nvidia_transcribe import source_recovery as policy
    report = {"investigation_nominations": list(gaps), **({"source_track": track} if track is not None else {})}
    selected, deferred = policy.windows(native(rows, duration), report, list(overlaps), [])
    return [(r["kind"], r["interval"]) for w in selected for r in w["reasons"]], deferred


def test_every_track_nomination_is_windowed():
    rows = [ev(i, f"第{i}句话", i * 10, i * 10 + 3) for i in range(60)]
    block = {"nominations": [{"event_id": r["id"], "class": "lexical_difference", "differing_characters": 2}
                             for r in rows[:50]]}
    kinds, deferred = windowed(rows, block, gaps=[gap(i * 10 + 4, i * 10 + 8) for i in range(60)])
    assert [k for k, _ in kinds] == ["track"] * 50 and not [r for r in deferred if r["kind"] == "track"]


GAPS = [gap(10, 12), gap(20, 22), gap(30, 32)]


def test_without_a_track_other_windows_are_unchanged():
    kinds, deferred = windowed([], None, gaps=GAPS, overlaps=[[40, 41]])
    assert sorted(kinds) == [("gap", [10, 12]), ("gap", [20, 22]), ("gap", [30, 32]), ("overlap", [40, 41])]
    assert deferred == []


def test_a_track_directs_gap_and_overlap_windows_to_the_lines_it_has():
    track = {"nominations": [], "missed_lines": [{"cue_id": "a", "interval": [20.5, 21.5], "text": "快逃"},
                                                 {"cue_id": "b", "interval": [40.2, 40.8], "text": "刀马"}]}
    kinds, deferred = windowed([], track, gaps=GAPS, overlaps=[[40, 41], [50, 51]])
    assert sorted(kinds) == [("gap", [20, 22]), ("overlap", [40, 41])]
    # What is not acquired says why; it is not evidence that nothing was said.
    assert sorted((r["interval"], r["skipped"]) for r in deferred) == [
        ([x, y], "no_source_track_support") for x, y in ((10, 12), (30, 32), (50, 51))]


def test_an_unsupported_nomination_shares_a_window_that_exists_anyway():
    rows = [ev(0, "怎么回家", 10, 13)]
    track = {"nominations": [{"event_id": "event-00000", "class": "lexical_difference", "differing_characters": 2}]}
    kinds, deferred = windowed(rows, track, gaps=[gap(13.1, 13.8)])
    assert kinds == [("track", [10, 13]), ("gap", [13.1, 13.8])] and deferred == []


def test_timing_windows_need_cues_that_disagree_with_the_event():
    sparse = [ev(0, "大侠", 10, 14), ev(1, "老大", 20, 24)]
    kinds, deferred = windowed(sparse, {"nominations": [], "timing_differences": ["event-00000"]})
    assert kinds == [("timing", [10, 14])] and [r["native_ids"] for r in deferred] == [["event-00001"]]


def track_block(rows, cues, singing=None):
    contract = native(rows, 200.0)
    activity = None if singing is None else {"audio_sha256": "a" * 64,
        "event_intervals": {"speech": [], "music": [], "singing": singing}}
    return sa.nominate_track_differences(contract, aligned(contract, cues), language="zh", activity=activity)


def test_missed_lines_are_worded_dialogue_cues_without_a_native_event():
    cues = [cue("走吧", 0, 2), cue("快逃", 10, 11), cue("啊", 20, 21), cue("♪长空♪", 30, 34),
            cue("(张三)", 40, 42, card=True, card_lines=["张三"])]
    block = track_block([ev(0, "走吧", 0, 2)], cues)
    assert block["missed_lines"] == [{"cue_id": block["missed_lines"][0]["cue_id"], "interval": [10.0, 11.0], "text": "快逃"}]


def test_an_unmarked_lyric_in_a_song_is_not_a_missed_line():
    cues = [cue("走吧", 0, 2), cue("快逃", 10, 11), cue("长空图远", 100, 104)]
    block = track_block([ev(0, "走吧", 0, 2)], cues, singing=[[90, 130]])
    assert [m["text"] for m in block["missed_lines"]] == ["快逃"]


@pytest.mark.parametrize("spans, listed", [
    ([(11.0, 14)], ["event-00000"]), ([(10.9, 14)], []),         # starts late
    ([(10, 10.5), (12.4, 14)], ["event-00000"]),                 # a pause between two cues of one event
    ([(9, 16)], []),                                             # a cue that stays up longer than the speech
])
def test_timing_differences_name_events_partly_outside_their_own_cues(spans, listed):
    texts = ["大侠快走"] if len(spans) == 1 else ["大侠", "快走"]
    block = track_block([ev(0, "大侠快走", 10, 14)], [cue(t, *x) for t, x in zip(texts, spans)])
    assert block["timing_differences"] == listed


def test_sung_events_are_not_timing_differences():
    late = [ev(0, "长空途远", 100, 104)]
    assert track_block(late, [cue("♪长空途远♪", 102, 104)])["timing_differences"] == []
    assert track_block(late, [cue("长空途远", 102, 104)], singing=[[90, 130]])["timing_differences"] == []
    assert track_block(late, [cue("长空途远", 102, 104)], singing=[])["timing_differences"] == ["event-00000"]


def test_track_windows_stop_at_the_length_scaled_ceiling():
    from nvidia_transcribe import source_recovery as policy
    rows = [ev(i, f"第{i}句话", i * 2, i * 2 + 1) for i in range(60)]
    contract = native(rows, duration=120.0)
    block = {"nominations": [{"event_id": r["id"], "class": "lexical_difference", "differing_characters": 2}
                             for r in rows]}
    both, deferred = policy.windows(contract, {"source_track": block}, [], [])
    duration = contract["native_dialogue"]["decoded_duration_s"]
    ceiling = math.ceil(duration / 60 * policy.TRACK_WINDOWS_PER_MINUTE)
    track = [w for w in both if any(r["kind"] == "track" for r in w["reasons"])]
    assert len(track) <= ceiling
    windowed = {i for w in track for r in w["reasons"] for i in r["native_ids"]}
    assert windowed | {i for r in deferred for i in r["native_ids"]} == {r["id"] for r in rows}


def test_each_difference_unit_is_decided_on_its_own():
    # One unit shares the native reading; the other is a different word that
    # the independent recognizer hears as native: only the first is taken.
    rows = [ev(0, "回去吧，拿上酬劳，回到祁儿身边", 0, 4)]
    contract, block = nominations(rows, [cue("回去吧带上酬劳回到妻儿身边", 0, 4)])
    out, _, dispositions = st.admit(contract["utterances"], block, language="zh",
        independent=[{"source_text": "回去吧拿上酬劳回到齐尔身边", "source_start": 0.1, "source_end": 3.9}],
        lineage_policy="source-recovery/v1")
    assert dispositions[0]["status"] == "admitted" and dispositions[0]["partial"] is True
    assert out[0]["source_text"] == "回去吧，拿上酬劳，回到妻儿身边"


@pytest.mark.parametrize("heard,admitted", [("我们等的人到了", True), ("我们党的人到了", False), ("我们的人到了", False)])
def test_a_short_unit_in_a_long_line_is_compared_locally(heard, admitted):
    native = "我们党的人到了"
    rows = [ev(0, native, 0, 3)]
    contract, block = nominations(rows, [cue("我们等的人到了", 0, 3)])
    out, _, d = st.admit(contract["utterances"], block, language="zh",
        independent=[{"source_text": heard, "source_start": 0.0, "source_end": 3.0}], lineage_policy="x")
    assert (d[0]["status"] == "admitted") is admitted


def test_track_text_held_by_a_neighbouring_event_is_not_inserted():
    rows = [ev(0, "我们要留下来，决一死战", 0, 2), ev(1, "对，我们的命是家族的", 2, 4)]
    contract, block = nominations(rows, [cue("我们要留下来决一死战", 0, 2), cue("我们的命是家族的的", 2, 4)])
    # A cue boundary that put the previous line's words on this event.
    block["nominations"] = [{**block["nominations"][-1], "event_id": "event-00001",
                             "track_text": "决一死战我们的命是家族的"}]
    # Even when the independent segment straddles both events.
    out, _, d = st.admit(contract["utterances"], block, language="zh",
        independent=[{"source_text": "决一死战我们的命是家族的", "source_start": 2.0, "source_end": 4.0}],
        lineage_policy="x")
    status = {x["event_id"]: x for x in d}
    assert status["event-00001"]["status"] == "unresolved"
    assert any(u["decision"] == "neighbour_text_not_taken" for u in status["event-00001"]["units"])
    assert out[1]["source_text"] == "对，我们的命是家族的"


def test_independent_segments_mostly_outside_the_event_are_not_its_observation():
    rows = [ev(0, "我们党的人到了", 4, 6)]
    contract, block = nominations(rows, [cue("我们等的人到了", 4, 6)])
    _, _, d = st.admit(contract["utterances"], block, language="zh",
        independent=[{"source_text": "我们等的人到了", "source_start": 0.0, "source_end": 4.5}], lineage_policy="x")
    assert d[0]["reason"] == "no_independent_acoustic_observation"


def test_lyric_marks_decide_singing_when_the_track_has_them():
    rows = [ev(0, "长空途远", 0, 4), ev(1, "言儿，还得慢慢地喂", 5, 9)]
    cues = [cue("♪长空图远♪", 0, 4), cue("俨儿还得慢慢的喂", 5, 9)]
    contract, _ = nominations(rows, cues)
    singing_everywhere = {"audio_sha256": contract["native_dialogue"]["audio_sha256"],
                          "event_intervals": {"speech": [], "music": [[0, 40]], "singing": [[0, 40]]}}
    alignment = st.align(contract["utterances"], cues, "zh")
    alignment["recording_sha256"] = digest(contract)
    block = sa.nominate_track_differences(contract, alignment, language="zh", activity=singing_everywhere)
    # The marked lyric is excluded; the unmarked line over music is dialogue.
    assert [n["event_id"] for n in block["nominations"]] == ["event-00001"]
    assert block["excluded"]["lyric_marked"] == 1 and block["singing_exclusion"] == "track_lyric_marks"
    # A track without lyric marks keeps the acoustic singing exclusion.
    plain = [cue("长空图远", 0, 4), cue("俨儿还得慢慢的喂", 5, 9)]
    alignment = st.align(contract["utterances"], plain, "zh")
    alignment["recording_sha256"] = digest(contract)
    block = sa.nominate_track_differences(contract, alignment, language="zh", activity=singing_everywhere)
    assert block["nominations"] == [] and block["excluded"]["singing"] == 2


def test_a_segment_padded_by_the_crop_lead_in_still_observes_a_short_event():
    rows = [ev(0, "我们党的人到了", 5, 6)]
    contract, block = nominations(rows, [cue("我们等的人到了", 5, 6)])
    # The segment starts in the one-second crop lead-in but covers the whole event.
    _, _, d = st.admit(contract["utterances"], block, language="zh",
        independent=[{"source_text": "我们等的人到了", "source_start": 4.0, "source_end": 6.0}], lineage_policy="x")
    assert d[0]["status"] == "admitted"


def test_an_adopted_name_keeps_its_spelling_against_a_track_variant():
    rows = [ev(0, "阿育娅，我的女儿", 0, 3)]
    contract, block = nominations(rows, [cue("阿育亚我的女儿", 0, 3)])
    block["adopted_names"] = ["阿育娅"]
    out, _, d = st.admit(contract["utterances"], block, language="zh", independent=None, lineage_policy="x")
    assert d[0]["status"] == "unresolved" and d[0]["reason"] == "adopted_name_kept"
    assert out[0]["source_text"] == "阿育娅，我的女儿"
    # Without the adopted name the same-reading variant is taken.
    block["adopted_names"] = []
    out, _, d = st.admit(contract["utterances"], block, language="zh", independent=None, lineage_policy="x")
    assert out[0]["source_text"] == "阿育亚，我的女儿"


def test_adopted_names_come_from_the_recognition_hotwords():
    contract, _ = nominations([ev(0, "阿育娅", 0, 1)], [cue("阿育亚", 0, 1)])
    contract["native_dialogue"]["recognition_hotwords"] = ["阿育娅"]
    alignment = st.align(contract["utterances"], [cue("阿育亚", 0, 1)], "zh")
    alignment["recording_sha256"] = digest(contract)
    assert sa.nominate_track_differences(contract, alignment, language="zh")["adopted_names"] == ["阿育娅"]


def test_resume_preflight_leaves_source_track_answers_to_restore():
    from nvidia_transcribe import review_evidence as rv
    p = rv.ReviewEvidenceProvider(media_path=None, contract={"utterances": []}, lifecycle=None,
                                  review_resource=None, visual_resource=None, acoustic_resource=None,
                                  review_client=None)
    answer = {"status": "observed", "provider": p.identity, "kind": "source_track",
              "request": {"kind": "visual", "reference_id": "event-00000"}}
    records = {"batch": {"entries": {"event-00000": {"supplementary_observation": answer}}}}
    p.validate_retained_progress(records)  # checked exactly by restore(), not as a visual read
    visual = {**answer, "kind": "visual"}
    with pytest.raises(ValueError, match="retained visual evidence"):
        p.validate_retained_progress({"batch": {"entries": {"event-00000": {"supplementary_observation": visual}}}})


# --- K2: unresolved alternatives in the source export -------------------------------

def alternatives(rows, cues, independent=None):
    contract, block = nominations(rows, cues)
    canonical, _, dispositions = st.admit(contract["utterances"], block, language="zh",
                                          independent=independent, lineage_policy="x")
    return canonical, st.unresolved_alternatives(rows, canonical, {**block, "dispositions": dispositions}, "zh")


def test_an_unresolved_difference_is_listed_beside_the_canonical_text():
    canonical, listed = alternatives([ev(0, "怎么，回家？", 0, 2), ev(1, "他的公式", 3, 5)],
                                     [cue("怎么开门", 0, 2), cue("他的攻势", 3, 5)])
    # The same-reading difference was admitted, so only the open one is listed,
    # and the alternative keeps the punctuation of the canonical line.
    assert listed == [{"event_ids": ["event-00000"], "canonical_text": "怎么，回家？", "track_alternative": "怎么，开门？",
                       "cue_ids": listed[0]["cue_ids"], "reason": "no_independent_acoustic_observation"}]
    assert listed[0]["cue_ids"] and canonical[0]["source_text"] == "怎么，回家？"


def test_a_partly_admitted_line_lists_what_is_still_open():
    canonical, [item] = alternatives([ev(0, "他的公式很快就到了这里", 0, 4)], [cue("他的攻势很快就到了那座山", 0, 4)])
    assert canonical[0]["source_text"] == "他的攻势很快就到了这里"
    assert item["canonical_text"] == canonical[0]["source_text"]
    assert item["track_alternative"] == "他的攻势很快就到了那座山"


def test_text_of_a_neighbouring_line_is_not_an_alternative():
    rows = [ev(0, "我们的命是家族的", 0, 2), ev(1, "对", 2.1, 3)]
    contract = native(rows)
    block = {"alignment_sha256": "x", "nominations": [{"event_id": "event-00001", "class": "lexical_difference",
             "native_text": "对", "track_text": "对我们的命是家族的", "cue_ids": ["c"], "differences": []}]}
    canonical, _, dispositions = st.admit(rows, block, language="zh", lineage_policy="x")
    assert dispositions[0]["units"][0]["decision"] == "neighbour_text_not_taken"
    assert st.unresolved_alternatives(rows, canonical, {**block, "dispositions": dispositions}, "zh") == []


def test_a_recovered_line_carries_the_whole_track_text():
    rows = [ev(0, "怎么回家", 0, 4)]
    contract, block = nominations(rows, [cue("怎么开门", 0, 4)])
    split = [{**ev(1, "怎么", 0, 2), "id": "recovered-a", "source_lineage": {"native_occurrence_ids": ["event-00000"]}},
             {**ev(2, "回家", 2, 4), "id": "recovered-b", "source_lineage": {"native_occurrence_ids": ["event-00000"]}}]
    _, _, dispositions = st.admit(split, block, language="zh", lineage_policy="x")
    [item] = st.unresolved_alternatives(rows, split, {**block, "dispositions": dispositions}, "zh")
    assert item["event_ids"] == ["recovered-a", "recovered-b"] and item["canonical_text"] == "怎么 回家"
    assert item["track_alternative"] == "怎么开门" and item["reason"] == "event_reinterpreted_by_recovery"


def test_a_withheld_event_lists_nothing():
    rows = [ev(0, "怎么回家", 0, 2)]
    contract, block = nominations(rows, [cue("怎么开门", 0, 2)])
    _, _, dispositions = st.admit(rows, block, language="zh", lineage_policy="x")
    assert st.unresolved_alternatives(rows, [], {**block, "dispositions": dispositions}, "zh") == []


def test_the_transcript_marks_the_alternative_after_the_line():
    from nvidia_transcribe.subtitle_pipeline import _format_canonical_transcript
    rows = [ev(0, "怎么回家", 0, 2), ev(1, "走吧", 3, 4)]
    quality = {"source_track": {"unresolved_alternatives": [
        {"event_ids": ["event-00000"], "track_alternative": "怎么开门"}]}}
    first, second = _format_canonical_transcript(rows, quality).splitlines()
    assert first.endswith("S01: 怎么回家 ⟦track: 怎么开门⟧") and second.endswith("S01: 走吧")
    assert "⟦" not in _format_canonical_transcript(rows, None)


def test_a_removed_word_leaves_no_stray_space():
    _, [item] = alternatives([ev(0, "爹 救命", 0, 2)], [cue("爹", 0, 2)])
    assert item["track_alternative"] == "爹" and item["reason"] == "track_omission_not_taken"


# --- roadmap #143 review ------------------------------------------------------

def test_a_dropped_line_right_after_a_recognized_one_is_a_missed_line():
    rows = [ev(0, "怎么回家", 0, 5)]
    cues = [cue("怎么回家", 0, 5.1), cue("快逃出去", 5.1, 8), cue("城门关了", 8, 11)]
    block = track_block(rows, cues)
    assert [m["text"] for m in block["missed_lines"]] == ["快逃出去", "城门关了"]
    assert ("gap", [5, 11]) in windowed(rows, block, gaps=[gap(5, 11)])[0]


def test_a_line_the_recording_wrote_or_spoke_over_is_not_missed():
    # Transcribed with other words, and a clause inside the event's own time.
    assert track_block([ev(0, "怎么回家", 0, 5)], [cue("怎样回去", 0, 5)])["missed_lines"] == []
    assert track_block([ev(0, "怎么回家", 0, 5)], [cue("怎么回家", 0, 3), cue("快逃", 3, 5)])["missed_lines"] == []

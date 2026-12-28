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
                                        **Passes(HINTED).both, resume=True, root=tmp_path / "store")
    record = json.loads((tmp_path / st.NAME).read_text())
    assert record["schema"] == st.SCHEMA and record["recording_sha256"] == rh.digest(contract)
    assert record["track"]["stream_index"] == 3
    assert receipt["source_track_alignment"]["status"] == "recorded"
    assert receipt["source_track_alignment"]["sha256"] == st.digest(record)
    # The hinted pass writes the name as the track does; the pronoun homophone remains.
    assert record["counts"]["identical"] == 9 and record["counts"]["same_reading_difference"] == 3
    # Deterministic on resume.
    rh.recognize("m.mkv", output_dir=tmp_path, policy="auto", language="zh",
                 **Passes(HINTED).both, resume=True, root=tmp_path / "store")
    assert json.loads((tmp_path / st.NAME).read_text()) == record


def test_no_admitted_track_means_no_record(tmp_path, monkeypatch):
    monkeypatch.setattr(rh, "source_tracks", lambda media, lang: [])
    _, receipt, _ = rh.recognize("m.mkv", output_dir=tmp_path, policy="auto", language="zh",
                                 **Passes().both, resume=True, root=tmp_path / "store")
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
                                        **Passes(HINTED).both, resume=True, root=tmp_path / "store")
    assert receipt["status"] == "hinted_spliced"
    assert receipt["source_track_alignment"] == {"status": "unreadable", "error": "OSError"}


def test_resume_rejects_track_hotwords_planned_without_the_clock_guard(tmp_path, with_track):
    rh.recognize("m.mkv", output_dir=tmp_path, policy="auto", language="zh",
                 **Passes(HINTED).both, resume=True, root=tmp_path / "store")
    path = tmp_path / rh.PLAN_NAME
    plan = json.loads(path.read_text())
    assert plan["tier"] == "source_track" and plan["hotwords"]
    del plan["source_track_clock_policy"]
    path.write_text(json.dumps(plan))

    def unexpected_pass(**kwargs):
        pytest.fail("A pre-guard hotword reached recognition")

    with pytest.raises(ValueError, match="Source-track clock policy changed"):
        rh.recognize("m.mkv", output_dir=tmp_path, policy="auto", language="zh",
                     run_pass=unexpected_pass, run_clips=unexpected_pass, resume=True, first=FIRST, first_dir=tmp_path / "asr")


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


_CLOCK_LINES = ["船长打开旧地图", "石桥下面藏着钥匙", "他带来了新的消息",
                "我们必须先过河", "把箱子放在门后", "村里的人正在等你"]


def clock_case(offsets):
    rows, cues = [], []
    for i, (text, offset) in enumerate(zip(_CLOCK_LINES, offsets, strict=True)):
        start = 10 + 2 * i
        rows.append(ev(i, text, start, start + 1.8))
        cues.append(cue("他带来了错误的消息" if i == 2 else text,
                        start + offset, start + offset + 1.8, id=f"c{i}"))
    return rows, cues


@pytest.mark.parametrize("offset", [4, -4])
def test_displaced_caption_block_withholds_crossed_text_and_keeps_both_clocks(offset):
    rows, cues = clock_case([offset] * len(_CLOCK_LINES))
    rows.append(ev(6, "请把桌上的杯子拿走", 40, 42))
    cues.append(cue("请把桌上的杯子拿走", 40, 42, id="safe"))
    contract = native(rows)
    alignment = aligned(contract, cues)

    held = alignment["events"][:6]
    assert all(r["class"] == "uncertain_correspondence" and not r["cue_ids"] and not r["track_text"] for r in held)
    assert alignment["events"][6]["cue_ids"] == ["safe"]
    block, = alignment["clock_disagreements"]
    assert block["status"] == "consistent_offset"
    assert block["editorial_offset_s"] == offset
    assert block["anchors"][0] == {
        "event_id": "event-00000", "cue_id": "c0", "native_interval_s": [10, 11.8],
        "cue_interval_s": [10 + offset, round(11.8 + offset, 1)],
    }
    assert alignment["unmatched_cues"] == []
    report = sa.nominate_track_differences(contract, alignment, language="zh")
    assert report["nominations"] == report["missed_lines"] == report["timing_differences"] == []
    assert report["clock_disagreements"] == [block]
    assert [r["source_start"] for r in rows] == [10, 12, 14, 16, 18, 20, 40]


def test_mixed_and_crossed_clock_anchors_withhold_ownership_without_an_offset():
    rows, cues = clock_case([6, 3, 4, 4, 5, 3])
    alignment = st.align(rows, cues, "zh")
    block, = alignment["clock_disagreements"]
    assert block["status"] == "ambiguous_offset"
    assert block["editorial_offset_s"] is None
    assert all(r["class"] == "uncertain_correspondence" for r in alignment["events"])
    assert alignment["unmatched_cues"] == []


def test_repeated_and_short_text_do_not_anchor_an_offset():
    rows = [ev(i, text, i * 2, i * 2 + 1.8)
            for i, text in enumerate(["马上打开这扇门"] * 3 + ["走", "跑", "看"])]
    cues = [cue(row["source_text"], row["source_start"] + 4, row["source_end"] + 4) for row in rows]
    assert not st.align(rows, cues, "zh").get("clock_disagreements")


def test_clock_guard_stays_local_across_discontinuity():
    rows, cues = clock_case([4, 4, 4, 0, 0, 0])
    for i in range(3, 6):
        for key in ("source_start", "source_end"):
            rows[i][key] += 40
        for key in ("start", "end"):
            cues[i][key] += 40
    alignment = st.align(rows, cues, "zh")
    block, = alignment["clock_disagreements"]
    assert block["status"] == "ambiguous_offset"  # the differing line leaves only two exact anchors
    assert [r["class"] for r in alignment["events"]] == ["uncertain_correspondence"] * 3 + ["identical"] * 3


def test_clock_anchors_span_moderate_text_variation_and_different_cue_lengths():
    rows = [ev(0, "她沿着山路走到古井旁边", 10, 13.0),
            ev(1, "他站在原地", 14, 16.0),
            ev(2, "忽然有人在楼上敲钟", 17, 18.6),
            ev(3, "一盏灯从窗边掉了下来", 20, 22.0),
            ev(4, "看见了三辆马车", 23, 24.6),
            ev(5, "年轻的守卫突然打开大门", 28, 30.0)]
    cues = [cue("她沿着山路走到古井边上", 17, 18.0),
            cue("他动也不动忽然有人在楼上敲钟", 19, 24.0),
            cue("一盏灯从窗边掉了下来", 26, 28.0),
            cue("外面出现了一队客人", 29, 30.6),
            cue("年轻的守卫突然打开大门", 34, 36.0)]
    # The first pair differs in one word, and its boundaries differ in length
    # by two seconds. The clock estimate uses the agreeing midpoint shifts.
    alignment = st.align(rows, cues, "zh")
    block, = alignment["clock_disagreements"]
    assert block["status"] == "consistent_offset"
    assert block["editorial_offset_s"] == 6
    assert [a["event_id"] for a in block["anchors"]] == ["event-00000", "event-00003", "event-00005"]
    assert all(r["class"] == "uncertain_correspondence" for r in alignment["events"])


def test_clock_disagreement_blocks_hotwords_from_wrong_neighbor_pairs():
    shifted = ["船长打开旧地图", "林汐小心", "林汐快跑", "林夕小心", "林夕快跑",
               "石桥下面藏着钥匙", "我们必须先过河"]
    steady = ["快点拿走", "门还开着", "留下来看", "天快黑了", "这样也好", "你去问他",
              "我还没有吃饭", "那我们慢慢走", "他刚刚醒过来", "这里没有客人"]
    rows = [ev(i, text, 10 + 2 * i, 11.4 + 2 * i) for i, text in enumerate(shifted)]
    cues = [cue(text, 14 + 2 * i, 15.4 + 2 * i) for i, text in enumerate(shifted)]
    rows.extend(ev(i + 7, text, 50 + 2 * i, 51.4 + 2 * i) for i, text in enumerate(steady))
    cues.extend(cue(text, 50 + 2 * i, 51.4 + 2 * i) for i, text in enumerate(steady))

    found = rh.track_hotwords(rows, cues, "zh")
    assert found["admitted"]
    assert found["hotwords"] == []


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
    from test_recognition_hints import ASR, TRACK, fake_clips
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
    monkeypatch.setattr(pipeline, "recognize_recording",
                        lambda path, **kw: {"contract": first, "resume": "reused"})
    monkeypatch.setattr(rh, "recognize_clips", fake_clips(hinted, []))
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


@pytest.mark.parametrize("heard,selected", [(None, "魔印"), ("魔印", "魔印"), ("魔音", "魔音")])
def test_tone_difference_requires_positive_independent_support(heard, selected):
    from nvidia_transcribe.audio_adjudication import classify_dispute

    contract, block = nominations([ev(0, "魔印", 0, 2)], [cue("魔音", 0, 2)])
    assert block["nominations"][0]["class"] == "lexical_difference"
    assert classify_dispute("魔印", "魔音", "zh") == "near_sound"
    independent = [ev(9, heard, 0, 2)] if heard else None
    rows, _, _ = st.admit(contract["utterances"], block, language="zh",
                         independent=independent, lineage_policy="x")
    assert rows[0]["source_text"] == selected


def test_padding_overlap_cannot_admit_a_caption_for_the_wrong_clock():
    from nvidia_transcribe.caption_context import CAPTION_FOCUS
    from nvidia_transcribe.review_evidence import ReviewEvidenceProvider

    contract = native([ev(0, "他的公式", 10, 12)])
    alignment = aligned(contract, [cue("他的攻势", 12.2, 13)])
    block = sa.nominate_track_differences(contract, alignment, language="zh")
    assert block["nominations"] == []
    assert block["uncertain_association_event_ids"] == ["event-00000"]
    rows, _, _ = st.admit(contract["utterances"], block, language="zh", lineage_policy="x")
    assert rows[0]["source_text"] == "他的公式"
    provider = ReviewEvidenceProvider(media_path=None, contract=contract, lifecycle=None,
                                      review_resource=None, visual_resource=None, acoustic_resource=None,
                                      review_client=None, source_track=alignment)
    assert provider.track_literal("event-00000", {"kind": "visual", "focus": CAPTION_FOCUS,
                                                 "reference_id": "event-00000"}) is None


def test_unchanged_projected_text_does_not_disqualify_an_owned_spelling_change():
    contract, block = nominations([ev(0, "他的公式", 10, 12)],
                                  [cue("他的", 9, 9.9), cue("攻势", 10, 12)])
    assert len(block["nominations"]) == 1
    rows, _, _ = st.admit(contract["utterances"], block, language="zh", lineage_policy="x")
    assert rows[0]["source_text"] == "他的攻势"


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
    from test_recognition_hints import ASR, TRACK, fake_clips
    media = tmp_path / "episode.wav"
    media.write_bytes(b"media")
    first = build("".join(f"[{i*2+1}][S01]{t}[{i*2+2}]" for i, t in enumerate(ASR)))
    hinted = build("".join(f"[{i*2+1}][S01]{t.replace('夕', '汐')}[{i*2+2}]" for i, t in enumerate(ASR)))
    track = list(TRACK)
    track[4] = "今天下雨了"
    monkeypatch.setattr(rh, "source_tracks", lambda media, lang: [{"stream_index": 3, "title": "s"}])
    monkeypatch.setattr(rh, "read_track", lambda media, t: [cue(x, i*2+1, i*2+2) for i, x in enumerate(track)])
    monkeypatch.setenv("NEMOVOX_SERIES_GLOSSARY_DIR", str(tmp_path / "store"))
    monkeypatch.setattr(pipeline, "recognize_recording",
                        lambda path, **kw: {"contract": first, "resume": "reused"})
    monkeypatch.setattr(rh, "recognize_clips", fake_clips(hinted, []))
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
    from test_recognition_hints import ASR, TRACK, fake_clips
    media = tmp_path / "episode.wav"
    media.write_bytes(b"media")
    first = build("".join(f"[{i*2+1}][S01]{t}[{i*2+2}]" for i, t in enumerate(ASR)))
    monkeypatch.setattr(rh, "source_tracks", lambda media, lang: [{"stream_index": 3, "title": "s"}])
    monkeypatch.setattr(rh, "read_track", lambda media, t: [cue(x, i*2+1, i*2+2) for i, x in enumerate(TRACK)])
    monkeypatch.setenv("NEMOVOX_SERIES_GLOSSARY_DIR", str(tmp_path / "store"))
    monkeypatch.setattr(pipeline, "recognize_recording", lambda path, **kw: {"contract": first, "resume": "reused"})
    monkeypatch.setattr(rh, "recognize_clips", fake_clips(first, []))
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
               "authority": "editorial_source_track_not_speech", "event_id": "event-00000",
               "canonical_source_sha256": st.digest("怎么回家"), "alignment_sha256": "a" * 64}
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
    with pytest.raises(ValueError, match="Unbound source-track review advisory"):
        run(rows, plain, checkpoint_path=tmp_path / "wrong-owner.json",
            source_track_literals={"event-00001": literal})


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


def test_review_handoff_keeps_partial_conflicts_and_ignores_reinterpreted_owners(tmp_path):
    from nvidia_transcribe.subtitle_pipeline import _unresolved_track_literals
    from test_recording_review import row, Model, run

    original = [ev(0, "他的公式很快就到了这里", 0, 4), ev(1, "我想回家", 6, 8)]
    track = [cue("他的攻势很快就到了那座山", 0, 4), cue("我想开门", 6, 8)]
    contract, block = nominations(original, track)
    block["track"] = {"origin": "burned_in_caption"}
    changed_owner = {**original[1], "source_lineage": {"kind": "corroborated_retiming"}}
    selected, _, dispositions = st.admit([original[0], changed_owner], block, language="zh", lineage_policy="x")
    canonical = {**contract, "source_language": "zh", "utterances": selected,
                 "source_quality": {"source_track": {**block, "dispositions": dispositions}}}
    literals = _unresolved_track_literals(canonical)
    assert set(literals) == {"event-00000"}
    literal = literals["event-00000"]
    assert literal["track_text"] == "他的攻势很快就到了那座山"
    assert literal["event_id"] == "event-00000" and literal["origin"] == "burned_in_caption"
    assert literal["alignment_sha256"] == block["alignment_sha256"]
    assert all(c["decision"] == "no_independent_acoustic_observation" for c in literal["conflicts"])
    client = Model(lambda t, p: {"corrected_text": t["machine_translation"]})
    reviewed, _ = run([row(0, selected[0]["source_text"], "His attack soon reached this place."),
                       row(1, selected[1]["source_text"], "I want to go home.")], client,
                      checkpoint_path=tmp_path / "r.json", source_track_literals=literals)
    assert reviewed[0]["source_track_literal"] == literal
    assert "source_track_literal" not in reviewed[1]
    assert reviewed[0]["source_text"] == "他的攻势很快就到了这里"


def test_conflicted_advisory_reaches_comparison_and_blocks_term_propagation(tmp_path):
    from nvidia_transcribe import series_glossary
    from test_recording_review import row, Model, run, structured_term

    rows = [row(0, "魔印出现了。", "A magic seal appeared."), row(1, "魔印消失了。", "The seal vanished.")]
    contract, block = nominations(rows, [cue("魔音出现了", 0, 1), cue("魔印消失了", 10, 11)])
    selected, _, dispositions = st.admit(rows, block, language="zh", lineage_policy="x")
    literals = st.review_advisories({**contract, "utterances": selected, "source_language": "zh",
                                    "source_quality": {"source_track": {**block, "dispositions": dispositions}}})
    term = structured_term("魔印", "Demon Seal", rows[1]["id"])
    model = Model(lambda target, _: {"corrected_text": "The Demon Seal appeared.", "discourse_terms": [term]})
    reviewed, report = run(rows, model, target_utterance_ids={rows[0]["id"]},
                           checkpoint_path=tmp_path / "r.json", source_track_literals=literals)
    [compared] = [part for call in model.calls if "ordered_passage" in call
                  for block in call["ordered_passage"] if "key" in block for part in block["constituents"]]
    assert compared["source_track_literal"] == literals[rows[0]["id"]]
    assert report["discourse_terms"] == []
    assert reviewed[0]["source_text"] == rows[0]["source_text"]
    # Even a retained or externally supplied glossary candidate may not turn
    # the unresolved occurrence into durable spelling or translation support.
    candidate = {**term, "status": "advisory_translation_interpretation", "accepted_target_id": rows[0]["id"]}
    candidate["interpretation"] = {**candidate["interpretation"], "confidence": "supported"}
    harvest_contract = {"utterances": reviewed, "translation_review": {"status": "completed",
                         "discourse_terms": [candidate]}}
    assert series_glossary.harvestable(harvest_contract) == []
    assert series_glossary.harvestable({**harvest_contract, "utterances": [
        {k: v for k, v in r.items() if k != "source_track_literal"} for r in reviewed]})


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
    assert sorted(kinds) == [("captioned_gap", [20.5, 21.5]), ("captioned_gap", [40.2, 40.8]),
                             ("gap", [20, 22]), ("overlap", [40, 41])]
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
    assert [g["reason"] for g in block["short_caption_gap_exclusions"]] == ["nonlexical_caption"]


@pytest.mark.parametrize(("end", "speech_end", "has_crop", "skipped"), [
    (11.0, 10.5, True, None),
    (11.0, 10.499, True, "insufficient_speech_activity"),
    (14.2, 13.33, False, "no_covering_acoustic_crop"),
])
def test_pending_caption_gap_preserves_the_ordinary_window_slate(end, speech_end, has_crop, skipped):
    from nvidia_transcribe import source_recovery as policy

    rows = [ev(0, "我们回家", 1, 2)]
    recording = native(rows, 60.0)
    candidate = {"id": "pending-cue", "start": 10.0, "end": end, "text": "山河听令"}
    report = {"source_track": track_block(rows, [cue("带上钥匙", 11.0, 11.7)] if has_crop else [])}
    ordinary, _ = policy.windows(recording, report, [], [[10.0, speech_end]])
    windows, deferred = policy.windows(
        recording, report, [], [[10.0, speech_end]], caption_candidates=[candidate],
    )
    assert [w["id"] for w in windows] == [w["id"] for w in ordinary]
    assert [r for w in windows for r in w["reasons"] if r["kind"] == "burned_caption_check"] == ([{
        "kind": "burned_caption_check", "interval": [10.0, end], "native_ids": [], "cue_id": "pending-cue",
    }] if skipped is None else [])
    assert [r.get("skipped") for r in deferred if r.get("cue_id") == "pending-cue"] == ([] if skipped is None else [skipped])


@pytest.mark.parametrize(("native_text", "end", "heard", "moss_available", "expected"), [
    ("扔掉长枪", 11.0, "守住北门", False, "track"),
    ("扔掉长枪", 11.0, "扔掉长枪", False, None),
    (None, 11.0, "守住北门", True, "captioned_gap"),
    (None, 14.2, "守住北门", True, "gap"),
    (None, 14.2, "守住北门", False, None),
])
def test_pending_caption_needs_a_cue_specific_lexical_observation(native_text, end, heard, moss_available, expected):
    from nvidia_transcribe import source_recovery as policy

    rows = [ev(0, native_text, 10.0, end)] if native_text else []
    recording = {**native(rows, 60.0), "source_language": "zh"}
    cue = {"id": "pending-cue", "start": 10.0, "end": end, "text": "守住北门"}
    speech = [[10.0, end]]
    ordinary = {"id": "ordinary-cue", "text": "带上钥匙",
                "start": end if end == 11.0 else 10.1, "end": end + .7}
    report = {"source_track": track_block(rows, [ordinary])}
    windows, deferred = policy.windows(recording, report, [], speech, caption_candidates=[cue])
    assert len(windows) == 1 and deferred == []
    case = {"window": windows[0], "moss": [{**ev(1, "守住北门", 10.0, end), "speaker_id": "crop-1"}]
            if moss_available else [],
            "independent": [{**ev(2, heard, 10.0, end), "no_speech_prob": .1, "avg_logprob": -.2}]}
    supported = policy.corroborated_caption_observations(
        recording, [cue], [case], speech=speech, overlaps=[], singing=[],
    )
    assert [item["kind"] for item in supported] == ([expected] if expected else [])


@pytest.mark.parametrize(("spans", "singing", "skipped"), [
    ([(10, 11)], [[8., 14.]], "song_boundary"),
    ([(10, 10.7), (10.3, 11)], [], "ambiguous_native_owner"),
])
def test_pending_caption_has_no_authority_over_singing_or_multiple_native_owners(spans, singing, skipped):
    from nvidia_transcribe import source_recovery as policy

    rows = [ev(i, "关门快走", lo, hi) for i, (lo, hi) in enumerate(spans)]
    cue = {"id": "possible-lyric", "start": 10.0, "end": 11.0, "text": "远山如梦"}
    report = {"source_track": track_block(rows, [])}
    planned, deferred = policy.windows(native(rows, 60), report, [], [[10., 11.]],
                                       caption_candidates=[cue], caption_singing=singing)
    assert planned == []
    assert [(r["cue_id"], r["skipped"]) for r in deferred] == [("possible-lyric", skipped)]


@pytest.mark.parametrize(("owner_end", "heard_span", "speech", "singing"), [
    (11., (11.02, 12.), [[10., 12.]], []),
    (12., (10., 10.8), [[10.8, 12.]], [[10., 10.8]]),
])
def test_late_caption_needs_only_owned_spoken_audio(owner_end, heard_span, speech, singing):
    from nvidia_transcribe import source_recovery as policy

    rows = [ev(0, "扔掉长枪", 10., owner_end)]
    recording = {**native(rows, 60.), "source_language": "zh"}
    candidate = {"id": "late", "start": 10., "end": 12., "text": "守住北门"}
    case = {"window": {"id": "covered", "start_sample": 9*policy.RATE, "end_sample": 13*policy.RATE,
                       "reasons": [{"kind": "burned_caption_check", "cue_id": "late", "native_ids": [rows[0]["id"]]}]},
            "independent": [{**ev(1, "守住北门", *heard_span), "no_speech_prob": .1, "avg_logprob": -.2}],
            "moss": []}
    assert policy.corroborated_caption_observations(
        recording, [candidate], [case], speech=speech, overlaps=[], singing=singing,
    ) == []


def test_late_gap_cannot_claim_an_occurrence_already_delivered_by_ordinary_recovery():
    from nvidia_transcribe import source_recovery as policy, source_recovery_runtime as runtime

    recording = {**native([], 60.), "source_language": "zh"}
    ordinary = {"id": "ordinary", "start": 9.9, "end": 10.5, "text": "守住北门"}
    pending = {"id": "pending", "start": 10.5, "end": 11.1, "text": "守住北门"}
    case = {"window": {"id": "ordinary-crop", "start_sample": 9*policy.RATE, "end_sample": 12*policy.RATE,
                       "reasons": [{"kind": "burned_caption_check", "cue_id": "pending", "native_ids": []}]},
            "crop_sha256": "1"*64,
            "moss": [{**ev(0, "守住北门", 10., 11.), "speaker_id": "crop-1"}],
            "independent": [{**ev(1, "守住北门", 10., 11.), "no_speech_prob": .1, "avg_logprob": -.2}]}
    tracks = {"speech": [[10., 11.]], "singing": []}
    assert runtime._promote_burned_captions(recording, [ordinary], [pending], [case],
                                            tracks=tracks, overlaps=[])[0] == [pending]
    recovered = {**ev(2, "守住北门", 10., 11.), "source_lineage": {"kind": "uncovered_speech"}}
    assert runtime._promote_burned_captions(recording, [ordinary], [pending], [case],
                                            tracks=tracks, overlaps=[], ordinary_rows=[recovered]) == ([], [])


def test_late_gap_keeps_an_ordinary_line_even_when_the_visual_cue_overlaps_it():
    from nvidia_transcribe import source_recovery as policy, source_recovery_runtime as runtime

    recording = {**native([], 60.), "source_language": "zh"}
    crop = {"id": "ordinary-crop", "start_sample": 9*policy.RATE, "end_sample": 13*policy.RATE}
    first = {**ev(0, "我们回家", 10., 11.), "speaker_id": "crop-1"}
    second = {**ev(1, "守住北门", 11.1, 12.), "speaker_id": "crop-1"}
    case = {"window": {**crop, "reasons": [{"kind": "gap", "interval": [9.9, 11.35], "native_ids": []}]},
            "moss": [first, second], "independent": [
                {**row, "id": "independent-" + row["id"], "no_speech_prob": .1, "avg_logprob": -.2}
                for row in (first, second)
            ]}
    speech = [[10., 12.]]
    ordinary, baseline_decisions = policy.reconcile(recording, [case], speech, [])
    assert [r["source_text"] for r in ordinary] == ["我们回家"]

    cue = {"cue_id": "late", "text": "守住北门", "interval": [10.45, 11.85]}
    observation = {"cue": {"id": "late"}, "window_id": crop["id"], "kind": "captioned_gap",
                   "gap_occurrence": [11.1, 12.], "moss_id": second["id"],
                   "independent_id": "independent-" + second["id"]}
    final, late_decisions, recovered_cues = runtime._append_late_caption_gaps(
        recording, ordinary, [observation], [case], track={"missed_lines": [cue], "alignment_sha256": "a"*64},
        speech=speech, overlaps=[], outcomes={},
    )
    assert final[:1] == ordinary
    assert [r["source_text"] for r in final] == ["我们回家", "守住北门"]
    assert len(baseline_decisions) == len(late_decisions) == 1
    assert recovered_cues == {"late"}


def test_late_gap_cannot_allocate_the_same_challenger_segment_twice():
    from nvidia_transcribe import source_recovery_runtime as runtime

    row = {**ev(0, "守住北门", 10., 11.), "source_lineage": {"evidence": {
        "case_id": "ordinary-crop", "independent_id": "segment-0", "independent_interval": [10., 12.],
    }}}
    late = {"cue": {"id": "pending", "text": "守住北门"}, "gap_occurrence": [11., 12.],
            "window_id": "ordinary-crop", "moss_id": "late-moss", "independent_id": "segment-0",
            "independent_interval": [10., 12.]}
    track = {"missed_lines": [{"cue_id": "pending", "interval": [11., 12.6], "text": "守住北门"}]}
    rows, decisions, recovered_cues = runtime._append_late_caption_gaps(
        {**native([], 60.), "source_language": "zh"}, [row], [late], [], track=track,
        speech=[[10., 12.]], overlaps=[], outcomes={},
    )
    assert rows == [row] and decisions == [] and recovered_cues == set()
    assert runtime._late_gap_conflicts({**late, "window_id": "overlapping-crop", "independent_id": "segment-1"}, row)
    assert runtime._late_gap_conflicts({
        "cue": {"id": "pending2", "text": "快逃"}, "kind": "captioned_gap",
        "gap_occurrence": [11.2, 12.], "window_id": "other-crop", "moss_id": "m2",
        "independent_id": "segment-2", "independent_interval": [10.8, 12.],
    }, row)


def test_review_advisories_preserved_for_ordinary_partially_admitted_event_after_late_promotion():
    from nvidia_transcribe import source_track as st

    ordinary_sha = "1" * 64
    projected_sha = "2" * 64
    row = {
        **ev(0, "青峰带着长剑", 10., 12.),
        "source_lineage": {
            "kind": st.READING_KIND,
            "native_occurrence_ids": ["event-00000"],
            "evidence": {
                "alignment_sha256": ordinary_sha,
                "cue_ids": ["c-ordinary"],
                "native_text": "清风带着长剑",
                "track_text": "青峰带着长刀",
            },
        },
    }
    nomination = {
        "event_id": "event-00000",
        "native_text": "清风带着长剑",
        "track_text": "青峰带着长刀",
        "cue_ids": ["c-ordinary"],
        "class": "lexical_difference",
        "differing_characters": 3,
    }
    disposition = {
        "event_id": "event-00000",
        "units": [
            {"native": "清风", "track": "青峰", "decision": "same_reading_orthography"},
            {"native": "长剑", "track": "长刀", "decision": "no_independent_acoustic_observation"},
        ],
    }
    contract = {
        **native([row], 60.),
        "source_language": "zh",
        "source_quality": {
            "source_track": {
                "alignment_sha256": projected_sha,
                "ordinary_alignment_sha256": ordinary_sha,
                "late_promoted_cue_ids": ["c-late"],
                "track": {"origin": "burned_in_caption"},
                "nominations": [nomination],
                "dispositions": [disposition],
            },
        },
    }
    advisories = st.review_advisories(contract)
    assert "event-00000" in advisories
    assert advisories["event-00000"]["track_text"] == "青峰带着长刀"

    # A stale digest on a late-promoted cue must still be rejected.
    late_row = {
        **row,
        "source_lineage": {
            **row["source_lineage"],
            "evidence": {**row["source_lineage"]["evidence"], "cue_ids": ["c-late"]},
        },
    }
    stale_contract = {**contract, "utterances": [late_row]}
    assert st.review_advisories(stale_contract) == {}


def test_early_corroborated_other_cues_cannot_admit_track_mine_hotwords_or_protect_songs(tmp_path):
    from nvidia_transcribe import recognition_hints as hints, source_assessment as assess, source_track as st
    from nvidia_transcribe.burned_caption_reader import READER_NAME, TEXT_POLICY
    from nvidia_transcribe.media import compute_file_sha256

    rows = [ev(i, f"第{i}句话", i * 3., i * 3. + 2.) for i in range(12)]
    media = tmp_path / "ep.mkv"
    media.write_bytes(b"fake-media")
    media_sha = compute_file_sha256(media)
    first_pass = {**native(rows, 60.), "source_language": "zh", "source": {"content_sha256": media_sha}}
    reader = {
        "text_policy": TEXT_POLICY,
        "media_sha256": media_sha,
        "status": "complete",
        "captions": [
            {"id": f"e{i}", "start_s": i * 3., "end_s": i * 3. + 2., "segment_kind": "dialogue_caption",
             "reading": {"kind": "other", "status": "admitted", "text": f"第{i}句话", "native_owner": rows[i]["id"]}}
            for i in range(12)
        ],
    }
    (tmp_path / READER_NAME).write_text(json.dumps(reader), encoding="utf-8")
    # 1. Early-corroborated 'other' cues alone cannot pass recording-level track admission or mine hotwords.
    planned = hints.plan(
        first_pass, media, language="zh", series_identity=None, episode=None,
        burned_caption_provider=lambda _: reader,
    )
    assert planned["tiers"]["source_track"]["status"] == "not_admitted"
    assert planned["hotwords"] == []

    # 2. Early-corroborated 'other' cues cannot grant song protection (dialogue_protected_event_ids).
    song_rows = [ev(0, "青峰破阵", 100., 102.)]
    song_contract = {**native(song_rows, 150.), "source_language": "zh"}
    alignment = {
        **st.align(song_rows, [{
            "id": "c-early", "start": 100., "end": 102., "text": "青峰破阵",
            "origin": "burned_in_caption", "native_owner": "event-00000",
        }], "zh"),
        "recording_sha256": st.digest(song_contract),
        "track": {"origin": "burned_in_caption", "supplemental_cue_ids": ["c-early"]},
    }
    activity = {
        "audio_sha256": song_contract["native_dialogue"]["audio_sha256"],
        "event_intervals": {
            "speech": [[100., 102.]],
            "music": [[90., 130.]],
            "singing": [[90., 130.]],
        },
    }
    block = assess.nominate_track_differences(
        song_contract, alignment, language="zh", activity=activity,
    )
    assert block.get("dialogue_protected_event_ids", []) == []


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
    rows = [ev(0, "回去吧，拿上酬劳，回到戚儿身边", 0, 4)]
    contract, block = nominations(rows, [cue("回去吧带上酬劳回到妻儿身边", 0, 4)])
    out, _, dispositions = st.admit(contract["utterances"], block, language="zh",
        independent=[{"source_text": "回去吧拿上酬劳回到漆儿身边", "source_start": 0.1, "source_end": 3.9}],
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
    # Dialogue spoken over the song (speech > 0) stays eligible for nomination even without lyric marks.
    speech_over_song = {"audio_sha256": contract["native_dialogue"]["audio_sha256"],
                        "event_intervals": {"speech": [[5, 9]], "music": [[0, 40]], "singing": [[0, 40]]}}
    block = sa.nominate_track_differences(contract, alignment, language="zh", activity=speech_over_song)
    assert [n["event_id"] for n in block["nominations"]] == ["event-00001"]
    assert block["excluded"]["singing"] == 1
    # Unmarked burned-in captions with speech == 0 inside a sustained song still stay excluded from nomination.
    alignment_burned = {**alignment, "track": {"origin": "burned_in_caption"}}
    block = sa.nominate_track_differences(contract, alignment_burned, language="zh", activity=singing_everywhere)
    assert block["nominations"] == [] and block["excluded"]["singing"] == 2
    assert block["dialogue_protected_event_ids"] == ["event-00000", "event-00001"]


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

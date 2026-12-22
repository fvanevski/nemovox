import json

import pytest

from nvidia_transcribe import recognition_hints as rh
from nvidia_transcribe import source_track as st


def ev(i, text, start, end):
    return {"id": f"event-{i:05d}", "source_text": text, "source_start": start, "source_end": end}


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
    assert record["unmatched_cue_ids"] == ["cue-00001"]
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
    assert record["schema"] == st.SCHEMA and record["recording_sha256"] == rh.digest(HINTED)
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
    assert contract is HINTED and receipt["source_track_alignment"] == {"status": "unreadable", "error": "OSError"}

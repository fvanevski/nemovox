"""Card cues of an admitted source track, recorded as on-screen signs (#144 J1)."""
import json

import pytest

from nvidia_transcribe import recognition_hints as rh
from nvidia_transcribe import source_track as st
from test_recognition_hints import HINTED, TRACK, Passes, cue as track_cue

LONG = "他自幼在山谷中长大，由九位老人抚养成人。\n后来离开故乡，踏上寻找父亲的漫长旅程。"


def srt(*cues):
    def stamp(s):
        return f"{int(s) // 3600:02d}:{int(s) // 60 % 60:02d}:{int(s) % 60:02d},{round(s % 1 * 1000):03d}"
    return "".join(f"{n}\n{stamp(a)} --> {stamp(b)}\n{text}\n\n" for n, (a, b, text) in enumerate(cues, 1))


def read(monkeypatch, *cues):
    monkeypatch.setattr(rh.subprocess, "check_output", lambda *a, **k: srt(*cues).encode())
    return rh.read_track("m.mkv", {"stream_index": 3})


def signs(cues, duration=1000.0):
    return st.signs(cues, "zh", duration_s=duration, alignment_sha256="a" * 64)


def classes(record):
    return [s["class"] for s in record["signs"]]


# --- cue parsing --------------------------------------------------------------------

def test_card_merged_with_dialogue_keeps_only_the_spoken_line_as_dialogue(monkeypatch):
    cues = read(monkeypatch, (1, 3, "(图书馆二层 东侧阅览室 开放时间九点至十七点)\n快请进来"))
    assert (cues[0]["text"], cues[0]["card"]) == ("快请进来", False)
    assert cues[0]["card_lines"] == ["图书馆二层 东侧阅览室 开放时间九点至十七点"]


def test_speech_between_two_cards_is_not_swallowed(monkeypatch):
    cues = read(monkeypatch, (1, 3, "(图书馆二层 东侧阅览室 开放时间九点至十七点)\n快请进来\n(图书馆三层 西侧阅览室 开放时间九点至十七点)"))
    assert (cues[0]["text"], cues[0]["card"]) == ("快请进来", False)
    assert len(cues[0]["card_lines"]) == 2


def test_card_keeps_its_line_structure_without_brackets(monkeypatch):
    cues = read(monkeypatch, (1, 3, "{\\an8}（第一行(注)\n第二行）"))
    assert cues[0]["card"] is True and cues[0]["card_lines"] == ["第一行(注)", "第二行"]
    assert cues[0]["text"] == "（第一行(注) 第二行）"


@pytest.mark.parametrize("text,dialogue", [
    ("你好（笑）", "你好"),
    ("(笑)你好(笑)", "你好"),
])
def test_short_annotations_beside_dialogue_are_not_cards(monkeypatch, text, dialogue):
    cues = read(monkeypatch, (1, 3, text))
    assert cues[0]["text"] == dialogue and cues[0]["card"] is False and "card_lines" not in cues[0]


# --- classification -----------------------------------------------------------------

def card(start, end, text):
    return {"start": start, "end": end, "text": f"({text})", "card": True, "card_lines": text.split("\n")}


def line(start, end, text="我们走吧"):
    return {"start": start, "end": end, "text": text, "card": False}


def test_episode_structure_yields_each_class():
    cues = [card(30, 33, "改编自某网站作家某某的长篇小说原著"), card(100, 104, "山谷记 二"), line(110, 112),
            card(120, 124, LONG), card(125, 129, "春日篇 第三集"), line(135, 137), card(500, 503, "山谷记 二"),
            line(505, 507), card(600, 602, "张三 李四次子"), line(603, 604), line(880, 882),
            card(890, 892, "张三"), card(892, 897, LONG), card(898, 900, "李四"), card(900, 905, LONG),
            card(906, 909, "扫码关注官方账号\n加入粉丝群")]
    assert classes(signs(cues)) == [
        "credit_disclaimer", "title", "credit_disclaimer", "title", "title", "name_caption",
        "name_caption", "profile", "name_caption", "profile", "name_caption"]


def test_short_opening_card_over_speech_is_a_caption_not_a_title():
    assert classes(signs([line(50, 53), card(51, 52, "张三")])) == ["name_caption"]


def test_short_card_after_a_closing_profile_is_a_caption():
    cues = [line(880, 882), card(890, 895, LONG), card(900, 902, "三年之后")]
    assert classes(signs(cues)) == ["profile", "name_caption"]


def test_long_card_in_the_body_is_a_caption():
    assert classes(signs([line(400, 402), card(500, 505, LONG)])) == ["name_caption"]


def test_sound_descriptions_of_an_annotated_track_are_not_signs():
    cues = [*({**line(n, n + 0.5), "annotated": True} for n in range(3)), card(400, 402, "敲门声"), card(500, 505, LONG)]
    record = signs(cues)
    assert [s["text"] for s in record["signs"]] == [LONG.replace("\n", " ")]
    assert record["excluded_cues"] == [{"cue_id": "cue-00003", "reason": "sound_or_speaker_annotation"}]


def test_a_stray_annotation_does_not_suppress_cards():
    assert classes(signs([{**line(1, 2), "annotated": True}, card(400, 402, "张三")])) == ["name_caption"]


def test_annotations_are_flagged_by_the_track_reader(monkeypatch):
    cues = read(monkeypatch, (1, 2, "你好（笑）"), (3, 4, "你好"))
    assert [bool(c.get("annotated")) for c in cues] == [True, False]


def test_marked_lyrics_are_excluded():
    record = signs([card(100, 104, "♪ 山谷之歌 ♪")])
    assert record["signs"] == [] and record["excluded_cues"][0]["reason"] == "lyric"


def test_entry_keeps_lineage_and_signals():
    cues = [line(598, 600.5), {**line(601, 603, "快请进来"), "card_lines": ["张三 李四次子"]}]
    record = signs(cues)
    entry = record["signs"][0]
    assert (entry["cue_id"], entry["start"], entry["end"]) == ("cue-00001", 601.0, 603.0)
    assert entry["text"] == "张三 李四次子" and entry["lines"] == ["张三 李四次子"]
    assert entry["shares_cue_with_dialogue"] is True
    assert entry["signals"] == {"position": 0.601, "characters": 6, "line_count": 1,
                                "occurrences": 1, "dialogue_gap_s": 0.0}
    assert record["alignment_sha256"] == "a" * 64 and record["counts"]["name_caption"] == 1


# --- recording ----------------------------------------------------------------------

def recognize(tmp_path, monkeypatch, cards=()):
    monkeypatch.setattr(rh, "source_tracks", lambda media, lang: [{"stream_index": 3, "title": "s"}])
    monkeypatch.setattr(rh, "read_track", lambda media, track: [
        *(track_cue(i, t) for i, t in enumerate(TRACK)), *cards])
    return rh.recognize("m.mkv", output_dir=tmp_path, policy="auto", language="zh",
                        run_pass=Passes(HINTED), resume=True, root=tmp_path / "store")


def test_record_binds_the_alignment_and_is_stable_on_resume(tmp_path, monkeypatch):
    cards = [{**card(900, 903, "張三"), "id": "cue-00099"}]
    _, receipt, _ = recognize(tmp_path, monkeypatch, cards)
    record = json.loads((tmp_path / st.SIGNS_NAME).read_text())
    assert record["alignment_sha256"] == receipt["source_track_alignment"]["sha256"]
    assert receipt["source_track_signs"] == {"status": "recorded", "path": st.SIGNS_NAME,
                                             "sha256": st.digest(record), "counts": record["counts"]}
    assert record["signs"][0]["cue_id"] == "cue-00099"
    assert record["signs"][0]["lines"] == ["张三"]  # written in the recording's script
    recognize(tmp_path, monkeypatch, cards)
    assert json.loads((tmp_path / st.SIGNS_NAME).read_text()) == record


def test_track_without_cards_records_nothing_and_clears_a_stale_record(tmp_path, monkeypatch):
    recognize(tmp_path, monkeypatch, [card(900, 903, "张三")])
    _, receipt, _ = recognize(tmp_path, monkeypatch)
    assert not (tmp_path / st.SIGNS_NAME).exists() and "source_track_signs" not in receipt


def test_cards_do_not_change_dialogue_alignment(tmp_path, monkeypatch):
    recognize(tmp_path / "a", monkeypatch)
    recognize(tmp_path / "b", monkeypatch, [card(900, 903, "张三")])
    plain, carded = (json.loads((tmp_path / d / st.NAME).read_text()) for d in "ab")
    assert plain["events"] == carded["events"]


def test_a_short_card_on_its_own_line_is_a_card_not_an_annotation(monkeypatch):
    # Place names, numbers in a chart: shown while someone speaks (E114, J4).
    cues = read(monkeypatch, *((n, n + 1, "(青石村)\n我们走吧") for n in (1, 3, 5)), (7, 9, "(林青石)"),
                *((n, n + 1, "我们走吧") for n in range(10, 97)))
    assert not any(c.get("annotated") for c in cues)
    assert [c["text"] for c in cues[:4]] == ["我们走吧"] * 3 + ["(林青石)"]
    record = signs(cues)
    assert [s["text"] for s in record["signs"]] == ["青石村"] * 3 + ["林青石"] and record["excluded_cues"] == []


def test_an_annotated_track_drops_own_line_annotations_too(monkeypatch):
    cues = read(monkeypatch, *((n, n + 1, "你好（笑）") for n in (1, 3, 5)), (7, 9, "(敲门声)\n谁啊"))
    record = signs(cues)
    assert record["signs"] == [] and record["excluded_cues"][0]["reason"] == "sound_or_speaker_annotation"


def test_speaker_labels_on_their_own_line_are_not_signs(monkeypatch):
    # Hearing-impaired tracks label speakers throughout.
    cues = read(monkeypatch, *((n, n + 1, "（晴人）\nすみません" if n % 10 == 0 else "すみません") for n in range(1, 60)),
                (70, 72, "（ドアの音）"))
    record = signs(cues)
    assert {c["text"] for c in cues[:-1]} == {"すみません"}
    assert record["signs"] == [] and len(record["excluded_cues"]) == 6


# --- roadmap #143 review ------------------------------------------------------

def test_a_card_drawn_in_layers_is_one_sign():
    record = signs([card(500, 503, "黑水城"), card(500, 503, "黑水城"), card(502.5, 505, "黑水城"),
                    card(700, 702, "黑水城"), card(500, 503, "林青石")])
    assert [(s["text"], s["start"], s["end"]) for s in record["signs"]] == [
        ("黑水城", 500.0, 505.0), ("林青石", 500.0, 503.0), ("黑水城", 700.0, 702.0)]
    assert record["signs"][0]["signals"]["occurrences"] == 2
    assert record["signs"][0]["merged_cue_ids"] == ["cue-00001", "cue-00002"]


def test_a_card_with_an_empty_line_is_read_whole(monkeypatch):
    cues = read(monkeypatch, (1, 3, "（本故事\n\n纯属虚构）"), (4, 5, "走吧\n\n快"), (6, 7, "好"))
    assert [(c["text"], c["card"]) for c in cues] == [("（本故事 纯属虚构）", True), ("走吧 快", False), ("好", False)]
    assert cues[0]["card_lines"] == ["本故事", "纯属虚构"]

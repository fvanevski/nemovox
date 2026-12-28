"""Recognition hotwords: same-sound detection, tier selection, hinted pass admission."""
import json
from dataclasses import replace
from pathlib import Path

import pytest

from nvidia_transcribe import moss_recording
from nvidia_transcribe import recognition_hints as rh

ID = {"series": "Synthetic Series", "key": "synthetic-series", "source_language": "zh",
      "method": "episode_filename"}


def utt(i, text, start=None):
    start = float(i * 3) if start is None else start
    return {"id": f"event-{i:05d}", "source_text": text, "source_start": start, "source_end": start + 2.5}


def cue(i, text, start=None):
    start = float(i * 3) if start is None else start
    return {"start": start, "end": start + 2.5, "text": text}


# A recurring name the recognizer writes with ordinary same-sound characters,
# an ordinary pronoun homophone, and otherwise agreeing dialogue.
ASR = ["林夕你回来了", "我们走吧", "林夕小心", "他已经走了", "今天天气很好", "他说得对",
       "林夕快跑", "明天见", "大家准备好", "他来了", "我知道", "林夕"]
TRACK = ["林汐你回来了", "我们走吧", "林汐小心", "她已经走了", "今天天气很好", "她说得对",
         "林汐快跑", "明天见", "大家准备好", "她来了", "我知道", "林汐"]


def test_same_sound_by_reading_not_characters():
    assert rh.same_sound("林夕", "林汐", "zh")
    assert not rh.same_sound("林夕", "林夕", "zh")
    assert not rh.same_sound("林夕", "刘汐", "zh")
    assert not rh.same_sound("林夕", "林汐儿", "zh")
    assert rh.same_sound("ハルト", "晴人", "ja")
    assert not rh.same_sound("ハルト", "加倉", "ja")
    assert not rh.same_sound("林夕", "林汐", "fr")


def test_track_hotwords_keep_recurring_names_and_drop_ordinary_homophones():
    found = rh.track_hotwords([utt(i, t) for i, t in enumerate(ASR)],
                              [cue(i, t) for i, t in enumerate(TRACK)], "zh")
    assert found["admitted"] and found["aligned_events"] == len(ASR)
    assert [h["text"] for h in found["hotwords"]] == ["林汐"]
    assert found["hotwords"][0]["substituted_events"] == 4
    assert found["hotwords"][0]["written_forms"] == {"夕": 4}


def test_one_off_substitution_is_not_a_hotword():
    asr = list(ASR)
    track = [t.replace("林汐", "林夕") for t in TRACK]
    track[0] = "林汐你回来了"
    found = rh.track_hotwords([utt(i, t) for i, t in enumerate(asr)],
                              [cue(i, t) for i, t in enumerate(track)], "zh")
    assert found["admitted"] and found["hotwords"] == []


def test_track_that_does_not_transcribe_the_speech_is_not_admitted():
    other = ["完全不同的句子内容", "另一段无关的话", "这是翻译过的台词", "并不对应原话"] * 3
    found = rh.track_hotwords([utt(i, t) for i, t in enumerate(ASR)],
                              [cue(i, t) for i, t in enumerate(other)], "zh")
    assert not found["admitted"] and found["hotwords"] == []
    few = rh.track_hotwords([utt(i, t) for i, t in enumerate(ASR[:5])],
                            [cue(i, t) for i, t in enumerate(TRACK[:5])], "zh")
    assert not few["admitted"]


def test_japanese_kana_written_name_against_kanji_track():
    asr = ["ハルトが来た", "おはよう", "ハルト待って", "行こう", "ありがとう", "ハルトは強い",
           "大丈夫", "そうだね", "また明日", "静かに", "ハルト", "分かった"]
    track = [t.replace("ハルト", "晴人") for t in asr]
    found = rh.track_hotwords([utt(i, t) for i, t in enumerate(asr)],
                              [cue(i, t) for i, t in enumerate(track)], "ja")
    assert found["admitted"]
    assert [h["text"] for h in found["hotwords"]] == ["晴人"]


def test_source_track_preference_and_language_filter(monkeypatch):
    streams = {"streams": [
        {"index": 2, "codec_name": "ass", "tags": {"language": "chi", "title": "Traditional Chinese"}},
        {"index": 3, "codec_name": "ass", "tags": {"language": "chi", "title": "Simplified Chinese"}},
        {"index": 4, "codec_name": "hdmv_pgs_subtitle", "tags": {"language": "chi"}},
        {"index": 5, "codec_name": "subrip", "tags": {"language": "eng"}}]}
    monkeypatch.setattr(rh.subprocess, "check_output", lambda *a, **k: json.dumps(streams))
    zh = rh.source_tracks("x.mkv", "zh")
    assert [t["stream_index"] for t in zh] == [3, 2]
    assert rh.source_tracks("x.mkv", "ja") == []
    streams["streams"] = [
        {"index": 2, "codec_name": "subrip", "tags": {"language": "jpn", "title": "Japanese [SDH]"}},
        {"index": 3, "codec_name": "subrip", "tags": {"language": "jpn", "title": "Japanese [Full]"}}]
    assert [t["stream_index"] for t in rh.source_tracks("x.mkv", "ja")] == [3, 2]


def test_series_names_exclude_own_episode_and_need_recurring_sound(tmp_path):
    rows = [utt(i, t) for i, t in enumerate(ASR)]
    hinted = [utt(i, t) for i, t in enumerate(TRACK)]
    rh.harvest(ID, {"id": "ep1", "name": "e1"}, hinted, [{"text": "林汐", "tier": "source_track"},
                                                        {"text": "未出现", "tier": "source_track"}], tmp_path)
    store = json.loads((tmp_path / "synthetic-series.zh.recognition.json").read_text())
    assert store["episodes"]["ep1"]["names"] == [{"text": "林汐", "tier": "source_track", "events": 4}]
    assert rh.series_hotwords(rows, ID, "ep1", "zh", tmp_path) == []
    got = rh.series_hotwords(rows, ID, "ep2", "zh", tmp_path)
    assert [h["text"] for h in got] == ["林汐"] and got[0]["observed_in_source_track"]
    assert rh.series_hotwords([utt(0, "林夕"), utt(1, "你好")], ID, "ep2", "zh", tmp_path) == []


def cut(contract, window):
    """The clip a recognizer would return for one window of a hinted recording."""
    lo, hi = (window[k] / rh.CLIP_RATE for k in ("start_sample", "end_sample"))
    return {**contract, "utterances": [
        {**u, "source_start": u["source_start"] - lo, "source_end": u["source_end"] - lo}
        for u in contract["utterances"]
        if u["source_start"] is not None and u["source_end"] > lo and u["source_start"] < hi]}


def whole(contract, seconds=60):
    """One clip spanning the recording."""
    return [{"id": "w", "start_sample": 0, "end_sample": seconds * rh.CLIP_RATE, "candidate_event_ids": [],
             "contract": contract, "unresolved": None, "resume": "reused"}]


class Passes:
    def __init__(self, hinted=None, fail=False):
        self.calls, self.hinted, self.fail = [], hinted, fail
        self.both = {"run_pass": self.first, "run_clips": self.clips}

    def first(self, *, output_dir):
        self.calls.append((output_dir.name, ()))
        return {"contract": FIRST}

    def clips(self, windows, *, first, output_dir, hotwords):
        self.calls.append((output_dir.name, hotwords))
        if self.fail:
            raise RuntimeError("MOSS batch worker failed or timed out; no fallback selected")
        return [{**w, "contract": cut(self.hinted, w), "unresolved": None, "resume": "reused"} for w in windows]


def native(texts):
    from test_moss_recording import generation
    raw = "".join(f"[{i * 3}][S01]{t}[{i * 3 + 2.5}]" for i, t in enumerate(texts))
    return moss_recording.build_native_recording(
        {"path": "/lib/Synthetic Series/Season 1/Synthetic Series - S01E02.mkv", "content_sha256": "ep2"},
        "zh", {"model": "local"}, generation(raw), 40.0, "audio")


FIRST = native(ASR)
# The hinted pass writes the name; it also drops a word elsewhere, which stays first-pass.
HINTED = native([t.replace("夕", "汐") for t in ASR[:-2]] + ["我", "林汐"])


@pytest.fixture
def with_track(monkeypatch):
    monkeypatch.setattr(rh, "source_tracks", lambda media, lang: [{"stream_index": 3, "title": "s"}])
    monkeypatch.setattr(rh, "read_track", lambda media, track: [cue(i, t) for i, t in enumerate(TRACK)])


def test_hinted_pass_adopted_and_series_harvested(tmp_path, with_track):
    passes = Passes(HINTED)
    contract, receipt, dirs = rh.recognize("m.mkv", output_dir=tmp_path, policy="auto", language="zh",
                                           **passes.both, resume=True, root=tmp_path / "store")
    assert receipt["status"] == "hinted_spliced" and receipt["tier"] == "source_track"
    # The name is taken from the hinted pass; its dropped word is not.
    texts = [r["source_text"] for r in contract["utterances"]]
    assert texts == [t.replace("夕", "汐") for t in ASR[:-2]] + ["我知道", "林汐"]
    assert [r["id"] for r in contract["utterances"]] == [r["id"] for r in FIRST["utterances"]]
    assert receipt["splice_counts"] == {"spliced": 4, "spliced_events": 4, "clips": 1,
                                        "candidate_events": 4, "unresolved_clips": 0}
    assert passes.calls == [("asr", ()), ("asr-hinted", ("林汐",))]
    assert [d.name for d in dirs] == ["asr", "recognition"]
    assert receipt["series_harvest"]["adopted"] == 1
    saved = json.loads((tmp_path / rh.PLAN_NAME).read_text())
    assert saved["status"] == "hinted_spliced"
    # Resume reuses the frozen plan.
    again = Passes(HINTED)
    contract, receipt2, _ = rh.recognize("m.mkv", output_dir=tmp_path, policy="auto", language="zh",
                                         **again.both, resume=True, root=tmp_path / "store")
    assert receipt2["hotwords"] == receipt["hotwords"] and texts == [r["source_text"] for r in contract["utterances"]]


def test_no_hotword_means_single_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(rh, "source_tracks", lambda media, lang: [])
    passes = Passes()
    contract, receipt, dirs = rh.recognize("m.mkv", output_dir=tmp_path, policy="auto", language="zh",
                                           **passes.both, resume=True, root=tmp_path / "store")
    assert contract is FIRST and receipt["status"] == "no_hint" and receipt["tier"] is None
    assert passes.calls == [("asr", ())] and [d.name for d in dirs] == ["asr"]


@pytest.mark.parametrize("policy,language", [("off", "zh"), ("auto", "fr"), ("auto", None)])
def test_disabled_or_unsupported_language_is_baseline(tmp_path, policy, language):
    passes = Passes()
    contract, receipt, _ = rh.recognize("m.mkv", output_dir=tmp_path, policy=policy, language=language,
                                        **passes.both, resume=True)
    assert contract is FIRST and receipt is None and passes.calls == [("asr", ())]
    assert not (tmp_path / rh.PLAN_NAME).exists()


def test_failed_hinted_pass_falls_back_and_completed_pass_is_adopted(tmp_path, with_track):
    contract, receipt, dirs = rh.recognize("m.mkv", output_dir=tmp_path / "a", policy="auto", language="zh",
                                           **Passes(fail=True).both, resume=True, root=tmp_path / "s")
    assert contract is FIRST and receipt["status"] == "fallback_first_pass" and "failed" in receipt["reason"]
    assert [d.name for d in dirs] == ["asr"]
    assert not (tmp_path / "s" / "synthetic-series.zh.recognition.json").exists()  # a fallback harvests nothing
    split = {**HINTED, "utterances": HINTED["utterances"] * 2}
    contract, receipt, _ = rh.recognize("m.mkv", output_dir=tmp_path / "b", policy="auto", language="zh",
                                        **Passes(split).both, resume=True, root=tmp_path / "s")
    # A re-segmented hinted pass keeps first-pass events; the hotword is still taken.
    assert receipt["status"] == "hinted_spliced" and len(contract["utterances"]) == len(ASR)
    assert contract["utterances"][0]["source_text"] == "林汐你回来了"


def test_receipt_bound_to_first_pass(tmp_path, with_track):
    rh.recognize("m.mkv", output_dir=tmp_path, policy="auto", language="zh",
                 **Passes(HINTED).both, resume=True, root=tmp_path / "s")
    receipt = json.loads((tmp_path / rh.PLAN_NAME).read_text())
    receipt["first_pass_sha256"] = "0" * 64
    (tmp_path / rh.PLAN_NAME).write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="does not match"):
        rh.recognize("m.mkv", output_dir=tmp_path, policy="auto", language="zh",
                     **Passes(HINTED).both, resume=True, root=tmp_path / "s")


def test_recognizer_hotword_admission():
    assert moss_recording._admit_hotwords(("林汐", "晴人")) == ["林汐", "晴人"]
    for bad in (("林汐", "林汐"), ("a b",), ("x,y",), ("",), tuple(f"词{i}" for i in range(21))):
        with pytest.raises(ValueError):
            moss_recording._admit_hotwords(bad)


def test_recurring_pronoun_homophone_is_not_bound_to_a_word():
    asr = ["他说好", "他说不", "他说走", "他来了", "他累了", "他笑了", "林夕你好", "林夕走",
           "我们走吧", "明天见", "大家好", "知道了"]
    track = [t.replace("他", "她").replace("林夕", "林汐") for t in asr]
    found = rh.track_hotwords([utt(i, t) for i, t in enumerate(asr)],
                              [cue(i, t) for i, t in enumerate(track)], "zh")
    assert [h["text"] for h in found["hotwords"]] == ["林汐"]


def fake_clips(hinted, calls):
    """Stands in for the GPU batch, writing each clip's recording as the real one does."""
    def run(media, windows, *, output_dir, hotwords, **kw):
        calls.append(hotwords)
        out = []
        for w in windows:
            contract = cut(hinted, w)
            path = Path(output_dir) / w["id"] / "recognition"
            path.mkdir(parents=True, exist_ok=True)
            (path / "recording.contract.json").write_text(json.dumps(contract, ensure_ascii=False))
            out.append({**w, "contract": contract, "unresolved": None, "resume": "reused"})
        return out
    return run


def test_pipeline_delivers_the_adopted_hinted_pass(tmp_path, monkeypatch, with_track):
    from types import SimpleNamespace
    from nvidia_transcribe import subtitle_pipeline as pipeline
    from nvidia_transcribe.translation import TranslationConfig
    from nvidia_transcribe.translation_review import TranslationReviewConfig
    from test_moss_recording import build
    media = tmp_path / "episode.wav"
    media.write_bytes(b"media")
    first = build("".join(f"[{i*3+1}][S01]{t}[{i*3+3}]" for i, t in enumerate(ASR)))
    hinted = build("".join(f"[{i*3+1}][S01]{t.replace('夕', '汐')}[{i*3+3}]" for i, t in enumerate(ASR)))
    monkeypatch.setattr(rh, "read_track", lambda media, track: [cue(i, t, i*3+1) for i, t in enumerate(TRACK)])
    monkeypatch.setenv("NEMOVOX_SERIES_GLOSSARY_DIR", str(tmp_path / "store"))
    calls = []
    def native(path, **kw):
        calls.append(())
        return {"contract": first, "resume": "reused"}
    monkeypatch.setattr(pipeline, "recognize_recording", native)
    monkeypatch.setattr(rh, "recognize_clips", fake_clips(hinted, calls))
    cfg = pipeline.SubtitlePipelineConfig(source_language="zh", translation=TranslationConfig(backend="none"),
        translation_review=TranslationReviewConfig(profile="off"), episode_stem="clip", source_quality="off")
    meta = pipeline.generate_subtitles(media, output_dir=tmp_path / "out", config=cfg,
        lifecycle=object(), lifecycle_resources={"asr": SimpleNamespace(adapter="moss_events")})
    assert calls == [(), ("林汐",)]
    assert meta["recognition_hints"]["status"] == "hinted_spliced"
    assert meta["recognition_hints"]["hotwords"] == ["林汐"]
    rows = json.loads(Path(meta["files"]["translated_contract"]).read_text())["utterances"]
    # The fixture's last events fall past the clip and are untimed: with no
    # time binding to a hinted event, they keep the first-pass reading.
    assert sum("林汐" in r["source_text"] for r in rows) == 3
    assert [r["source_text"] for r in rows if r["source_start"] is None] == ["我知道", "林夕"]
    off = pipeline.generate_subtitles(media, output_dir=tmp_path / "off", config=replace(cfg, recognition_hints="off"),
        lifecycle=object(), lifecycle_resources={"asr": SimpleNamespace(adapter="moss_events")})
    assert "recognition_hints" not in off and calls[-1] == ()


VOCATIVE = ["林夕", "林夕哥哥小心", "我们走吧", "林夕", "明天见", "林夕哥哥", "他来了", "好的"]


class Client:
    def __init__(self, entries, finish="stop"):
        self.entries, self.finish, self.calls, self.bound = entries, finish, [], None

    def bind_native_attempt_journal(self, checkpoint):
        self.bound = checkpoint

    def complete(self, **kw):
        self.calls.append(kw)
        content = json.dumps({"proposals": self.entries}, ensure_ascii=False)
        return {"choices": [{"finish_reason": self.finish, "message": {"content": content}}]}


def test_name_candidates_from_address_positions():
    got = rh.name_candidates([utt(i, t) for i, t in enumerate(VOCATIVE)], "zh")
    assert [c["text"] for c in got] == ["林夕"]
    assert got[0]["events"] == 4 and got[0]["reading"] == "lin xi"
    assert rh.name_candidates([utt(i, t) for i, t in enumerate(ASR)], "zh") == []


def test_proposals_admitted_only_with_identical_reading(tmp_path):
    rows = [utt(i, t) for i, t in enumerate(VOCATIVE)]
    client = Client([{"id": "c0", "decision": "replace", "characters": "林汐"}])
    words, info = rh.propose(rows, "zh", client, tmp_path / "p.json")
    assert [w["text"] for w in words] == ["林汐"] and words[0]["tier"] == "reasoning_proposal"
    assert client.bound == tmp_path / "p.json" and len(client.calls) == 1
    assert client.calls[0]["thinking_budget"] == 2048 and client.calls[0]["temperature"] == 0.0
    # Resume reuses the received response without a new request.
    again = Client([])
    assert rh.propose(rows, "zh", again, tmp_path / "p.json")[0] == words and again.calls == []
    wrong = Client([{"id": "c0", "decision": "replace", "characters": "李明"},
                    {"id": "zz", "decision": "replace", "characters": "林汐"}])
    words, info = rh.propose(rows, "zh", wrong, tmp_path / "q.json")
    assert words == [] and {r["reason"] for r in info["rejected"]} == {"not_same_reading", "unknown_or_duplicate_id"}
    words, info = rh.propose(rows, "zh", Client([], finish="length"), tmp_path / "r.json")
    assert words == [] and info["status"] == "rejected_response"


def test_pending_proposal_is_never_replayed(tmp_path):
    rows = [utt(i, t) for i, t in enumerate(VOCATIVE)]
    class Broken(Client):
        def complete(self, **kw):
            raise TimeoutError("unknown outcome")
    with pytest.raises(TimeoutError):
        rh.propose(rows, "zh", Broken([]), tmp_path / "p.json")
    client = Client([{"id": "c0", "decision": "replace", "characters": "林汐"}])
    # The optional tier abstains for this directory; the job is not blocked and nothing is re-sent.
    found, info = rh.propose(rows, "zh", client, tmp_path / "p.json")
    assert found == [] and info["status"] == "unresolved_prior_attempt" and client.calls == []


def test_reasoning_tier_only_when_track_and_series_yield_nothing(tmp_path, monkeypatch, with_track):
    from contextlib import contextmanager
    opened = []
    @contextmanager
    def factory():
        opened.append(1)
        yield Client([{"id": "c0", "decision": "replace", "characters": "林汐"}])
    _, receipt, _ = rh.recognize("m.mkv", output_dir=tmp_path / "a", policy="auto", language="zh",
                                 **Passes(HINTED).both, resume=True, root=tmp_path / "s", text_client=factory)
    assert receipt["tier"] == "source_track" and opened == []
    monkeypatch.setattr(rh, "source_tracks", lambda media, lang: [])
    first = native(VOCATIVE)
    class P(Passes):
        def first(self, *, output_dir):
            return {"contract": first}
    passes = P(native([t.replace("夕", "汐") for t in VOCATIVE]))
    _, receipt, _ = rh.recognize("m.mkv", output_dir=tmp_path / "b", policy="auto", language="zh",
                                 **passes.both, resume=True, root=tmp_path / "empty", text_client=factory)
    assert receipt["tier"] == "reasoning_proposal" and receipt["status"] == "hinted_spliced"
    assert opened == [1] and passes.calls[-1] == ("asr-hinted", ("林汐",))


def test_japanese_script_variants_are_not_hotwords():
    asr = ["おっさんが来た", "おはよう", "なあおっさん", "行こう", "ありがとう", "おっさんは強い",
           "大丈夫", "そうだね", "また明日", "静かに", "わかった", "ハルト待って"]
    track = [t.replace("おっさん", "オッサン").replace("わかった", "分かった") for t in asr]
    found = rh.track_hotwords([utt(i, t) for i, t in enumerate(asr)],
                              [cue(i, t) for i, t in enumerate(track)], "ja")
    assert found["admitted"] and found["agreement"] == 1.0 and found["hotwords"] == []


def test_caption_annotations_are_not_speech(monkeypatch):
    srt = "1\n00:00:01,000 --> 00:00:02,000\n（マリー）すみません\n\n2\n00:00:03,000 --> 00:00:04,500\n[笑] {\\i1}晴人{\\i0}\n"
    monkeypatch.setattr(rh.subprocess, "check_output", lambda *a, **k: srt.encode())
    assert [c["text"] for c in rh.read_track("x.mkv", {"stream_index": 2})] == ["すみません", "晴人"]


# A name whose surname character has several readings (dan/shan/chan); the
# first pass heard it as an unambiguous same-sound character (shan).
NAME_ASR = ["善小雨", "我们走吧", "善小雨小心", "他已经走了", "今天天气很好", "善小雨师姐",
            "明天见", "大家准备好", "善小雨", "我知道", "这是月章的力量", "月章太强了"]
NAME_TRACK = [t.replace("善小雨", "单小雨").replace("月章", "乐章") for t in NAME_ASR]


def test_name_reading_follows_the_heard_reading_not_the_default():
    rows = [utt(i, t) for i, t in enumerate(NAME_ASR)]
    found = rh.track_hotwords(rows, [cue(i, t) for i, t in enumerate(NAME_TRACK)], "zh")
    assert [h["text"] for h in found["hotwords"]] == ["单小雨", "乐章"]
    # Only the addressed name gets a romanization; the coined term is left to translation.
    assert rh.name_readings(rows, found["hotwords"], "zh") == [{"source": "单小雨", "target": "Shan Xiaoyu"}]
    # One reading per character: nothing to misread, no example.
    assert rh.name_readings([utt(i, t) for i, t in enumerate(ASR)], [{"text": "林汐"}], "zh") == []
    assert rh._romanize_ja("晴人") == "Haruto" and rh._romanize_ja("ハルト") is None


def test_recognized_readings_are_tagged_examples_below_operator_pairs():
    from nvidia_transcribe.refinement import GlossaryConfig
    from nvidia_transcribe.semantic_context import literal_examples
    from nvidia_transcribe.translation_review import _split_examples
    row = {"source_text": "单小雨师姐"}
    gl = GlossaryConfig(reading_examples=(("单小雨", "Shan Xiaoyu"),))
    [ex] = literal_examples(row, gl)
    assert (ex["target"], ex["origin"]) == ("Shan Xiaoyu", "recognized_reading")
    split = _split_examples([ex])
    assert split["operator_translation_examples"] == []
    assert split["recognized_name_romanizations"] == [{"id": ex["id"], "source": "单小雨", "target": "Shan Xiaoyu"}]
    operator = GlossaryConfig(translation_examples=(("单小雨", "Dan Xiaoyu"),), reading_examples=gl.reading_examples)
    assert [(e["target"], e.get("origin")) for e in literal_examples(row, operator)] == [("Dan Xiaoyu", None)]
    assert "recognized_name_romanizations" not in _split_examples(literal_examples(row, operator))
    # Without readings, glossary identity (and every checkpoint keyed by it) is unchanged.
    assert GlossaryConfig().digest() == GlossaryConfig(reading_examples=()).digest() != gl.digest()


def test_pipeline_passes_heard_readings_to_translation(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from nvidia_transcribe import subtitle_pipeline as pipeline
    from nvidia_transcribe.translation import TranslationConfig
    from nvidia_transcribe.translation_review import TranslationReviewConfig
    from test_moss_recording import build
    media = tmp_path / "episode.wav"
    media.write_bytes(b"media")
    first = build("".join(f"[{i*3+1}][S01]{t}[{i*3+3}]" for i, t in enumerate(NAME_ASR)))
    hinted = build("".join(f"[{i*3+1}][S01]{t}[{i*3+3}]" for i, t in enumerate(NAME_TRACK)))
    monkeypatch.setattr(rh, "source_tracks", lambda media, language: [{"stream_index": 2, "codec": "subrip"}])
    monkeypatch.setattr(rh, "read_track", lambda media, track: [cue(i, t, i*3+1) for i, t in enumerate(NAME_TRACK)])
    monkeypatch.setenv("NEMOVOX_SERIES_GLOSSARY_DIR", str(tmp_path / "store"))
    monkeypatch.setattr(pipeline, "recognize_recording",
                        lambda path, **kw: {"contract": first, "resume": "reused"})
    monkeypatch.setattr(rh, "recognize_clips", fake_clips(hinted, []))
    seen = []
    real = pipeline.translate_utterances
    monkeypatch.setattr(pipeline, "translate_utterances", lambda rows, **kw: (seen.append(kw["glossary"]), real(rows, **kw))[1])
    cfg = pipeline.SubtitlePipelineConfig(source_language="zh", translation=TranslationConfig(backend="none"),
        translation_review=TranslationReviewConfig(profile="off"), episode_stem="clip", source_quality="off")
    meta = pipeline.generate_subtitles(media, output_dir=tmp_path / "out", config=cfg,
        lifecycle=object(), lifecycle_resources={"asr": SimpleNamespace(adapter="moss_events")})
    assert meta["recognition_hints"]["name_readings"] == [{"source": "单小雨", "target": "Shan Xiaoyu"}]
    assert seen[-1].reading_examples == (("单小雨", "Shan Xiaoyu"),)


def test_failed_proposal_tier_falls_back_to_no_hint(tmp_path, monkeypatch):
    from contextlib import contextmanager
    monkeypatch.setattr(rh, "source_tracks", lambda media, language: [])
    @contextmanager
    def unavailable():
        raise RuntimeError("capacity admission failed")
        yield
    first = {"source": {"path": "/x/clip.mkv"}, "utterances": [utt(i, t) for i, t in enumerate(VOCATIVE)]}
    contract, receipt, dirs = rh.recognize("m.mkv", output_dir=tmp_path / "a", policy="auto", language="zh",
        **Passes(HINTED).both, resume=True, root=tmp_path / "s", text_client=unavailable,
        first=first, first_dir=tmp_path / "retained")
    assert contract is first and receipt["status"] == "no_hint" and dirs == [tmp_path / "retained"]
    assert receipt["tiers"]["reasoning_proposal"]["status"] == "failed"


def test_duplicate_proposals_make_one_hotword():
    cands = [{"id": "c0", "text": "林夕", "events": 3}, {"id": "c1", "text": "林西", "events": 3}]
    response = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"proposals": [
        {"id": "c0", "decision": "replace", "characters": "林汐"},
        {"id": "c1", "decision": "replace", "characters": "林汐"}]})}}]}
    admitted, _ = rh.admit_proposals(response, cands, "zh")
    assert [a["text"] for a in admitted] == ["林汐"]


def test_script_variants_are_not_substitutions():
    assert not rh.same_sound("龍王", "龙王", "zh") and not rh.same_sound("說話", "说话", "zh")
    assert rh.same_sound("林夕", "林汐", "zh")
    # A Traditional-only track agrees after script normalization and yields no hotword.
    asr = [t.replace("林夕", "龙王") for t in ASR]
    track = [t.replace("林夕", "龍王") for t in ASR]
    found = rh.track_hotwords([utt(i, t) for i, t in enumerate(asr)],
                              [cue(i, rh._simplified(t)) for i, t in enumerate(track)], "zh")
    assert found["hotwords"] == []


def test_name_candidates_see_every_suffix_occurrence():
    rows = [utt(i, "哥，林夕哥") for i in range(3)]
    # Before the fix the first suffix at index 0 ended the search and nothing was found.
    assert any("林夕" in c["text"] for c in rh.name_candidates(rows, "zh"))


def test_romanization_only_for_wholly_han_names():
    assert rh._romanize_zh("AB单雨", [utt(0, "AB善雨")]) is None
    assert rh._romanize_zh("单小雨", [utt(0, "善小雨")]) == "Shan Xiaoyu"


def test_retained_recording_with_media_gets_hints_like_studio(tmp_path, monkeypatch, with_track):
    from types import SimpleNamespace
    from nvidia_transcribe import subtitle_pipeline as pipeline
    from nvidia_transcribe.translation import TranslationConfig
    from nvidia_transcribe.translation_review import TranslationReviewConfig
    from test_moss_recording import build
    media = tmp_path / "episode.wav"
    media.write_bytes(b"media")
    first = build("".join(f"[{i*3+1}][S01]{t}[{i*3+3}]" for i, t in enumerate(ASR)))
    hinted = build("".join(f"[{i*3+1}][S01]{t.replace('夕', '汐')}[{i*3+3}]" for i, t in enumerate(ASR)))
    monkeypatch.setattr(rh, "read_track", lambda media, track: [cue(i, t, i*3+1) for i, t in enumerate(TRACK)])
    monkeypatch.setenv("NEMOVOX_SERIES_GLOSSARY_DIR", str(tmp_path / "store"))
    monkeypatch.setattr(pipeline, "validate_moss_contract", lambda *a, **k: None)
    calls = []
    monkeypatch.setattr(pipeline, "recognize_recording", lambda *a, **k: pytest.fail("the first pass is retained"))
    monkeypatch.setattr(rh, "recognize_clips", fake_clips(hinted, calls))
    asr = tmp_path / "job" / "asr"
    asr.mkdir(parents=True)
    (asr / "recording.contract.json").write_text(json.dumps(first, ensure_ascii=False))
    cfg = pipeline.SubtitlePipelineConfig(source_language="zh", translation=TranslationConfig(backend="none"),
        translation_review=TranslationReviewConfig(profile="off"), episode_stem="clip", source_quality="off")
    meta = pipeline.generate_subtitles(media, recording_contract_path=asr / "recording.contract.json",
        output_dir=tmp_path / "job" / "output", config=cfg,
        lifecycle=object(), lifecycle_resources={"asr": SimpleNamespace(adapter="moss_events")})
    # Only the hinted clips run; the retained recording is the first pass.
    assert calls == [("林汐",)]
    assert meta["recognition_hints"]["status"] == "hinted_spliced"
    rows = json.loads(Path(meta["files"]["translated_contract"]).read_text())["utterances"]
    # The fixture's last events fall past the clip and are untimed: with no
    # time binding to a hinted event, they keep the first-pass reading.
    assert sum("林汐" in r["source_text"] for r in rows) == 3
    assert [r["source_text"] for r in rows if r["source_start"] is None] == ["我知道", "林夕"]


def test_hint_proposals_require_the_review_binding():
    from types import SimpleNamespace
    from nvidia_transcribe import subtitle_pipeline as pipeline
    from nvidia_transcribe.translation_review import TranslationReviewConfig
    qwen = SimpleNamespace(adapter="ninfer_qwen4", fingerprint=lambda: "f1")
    other = SimpleNamespace(adapter="ninfer_qwen4", fingerprint=lambda: "f2")
    cfg = pipeline.SubtitlePipelineConfig(translation_review=TranslationReviewConfig())
    assert pipeline._review_binding_admitted(cfg, {"translation_review": qwen})
    assert not pipeline._review_binding_admitted(cfg, {"translation_review": qwen, "visual_inspection": other})
    assert not pipeline._review_binding_admitted(cfg, {"translation_review": SimpleNamespace(
        adapter="openai", fingerprint=lambda: "f1")})
    pinned = pipeline.SubtitlePipelineConfig(translation_review=TranslationReviewConfig(resource_fingerprint="f9"))
    assert not pipeline._review_binding_admitted(pinned, {"translation_review": qwen})


# --- splice -------------------------------------------------------------------------

def timed(events, duration=60.0):
    """A native recording from (start, end, text) events."""
    from test_moss_recording import generation
    raw = "".join(f"[{s}][S01]{t}[{e}]" for s, e, t in events)
    return moss_recording.build_native_recording({"path": "clip.wav", "content_sha256": "x"}, "zh",
                                                  {"model": "local"}, generation(raw), duration, "audio")


def test_splice_takes_hotword_readings_only():
    first = timed([(1, 3, "这是在讲林夕的书啊"), (4, 6, "走，走，走"), (7, 9, "明天下雨"),
                   (10, 14, "大家先吃饭，然后休息")])
    hinted = timed([(1, 3, "这是在讲《林汐》的书啊"), (4, 6, "走走走"), (7, 9, "明天夏雨"),
                    (10, 12, "大家先吃饭"), (12, 14, "然后休息"), (20, 21, "多出来的")])
    out = rh.splice(first, whole(hinted), [{"text": "林汐"}], "zh", cues=[])
    moss_recording.validate_moss_contract(out)
    assert [r["source_text"] for r in out["utterances"]] == [
        "这是在讲林汐的书啊", "走，走，走", "明天下雨", "大家先吃饭，然后休息"]
    row = out["utterances"][0]
    assert row["id"] == first["utterances"][0]["id"] and row["source_start"] == 1
    assert row["timestamp_provenance"] == first["utterances"][0]["timestamp_provenance"]
    assert row["recognition_splice"]["first_text"] == "这是在讲林夕的书啊"
    assert "recognition_splice" not in out["utterances"][1]
    ledger = out["native_dialogue"]["recognition_splice"]
    assert ledger["spliced"][0]["title_marks"] == "not_in_track"
    assert ledger["counts"]["spliced"] == 1 and len(out["utterances"]) == 4  # the extra event is not added
    assert out["native_dialogue"]["generation_sha256"] == first["native_dialogue"]["generation_sha256"]
    assert out["native_dialogue"]["recognition_hotwords"] == ["林汐"]


def test_splice_identity_does_not_depend_on_set_order():
    """Hotwords of equal length must not reorder between processes (a resume repeats GPU work)."""
    import os
    import subprocess
    import sys
    names = ["林汐", "大墟", "秦牧", "残老", "天魔"]
    code = ("import sys; sys.path[:0] = ['src', 'tests']\n"
            "import test_recognition_hints as t\n"
            "r = t.timed([(1, 3, '这是在讲林夕的书啊')])\n"
            f"print(ascii(t.rh.splice(r, t.whole(r), {names!r}, 'zh')['native_dialogue']['recognition_hotwords']))")
    seen = {subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": str(seed)},
                           capture_output=True, text=True, check=True).stdout.strip() for seed in (1, 2, 3)}
    assert seen == {ascii(names)}


def test_splice_keeps_title_marks_where_the_track_writes_them():
    first = timed([(1, 3, "这是在讲林夕的书啊")])
    hinted = timed([(1, 3, "这是在讲《林汐》的书啊"), (20, 21, "多出来的")])
    cues = [{"start": 1, "end": 3, "text": "这是在讲《林汐》的书啊"}, {"start": 19.5, "end": 21.5, "text": "多出来的"}]
    out = rh.splice(first, whole(hinted), ["林汐"], "zh", cues=cues)
    assert out["utterances"][0]["source_text"] == "这是在讲《林汐》的书啊"
    ledger = out["native_dialogue"]["recognition_splice"]
    assert ledger["spliced"][0]["title_marks"] == "track"
    assert len(out["utterances"]) == 1


def test_splice_does_not_double_title_marks_the_first_pass_already_wrote():
    first = timed([(1, 3, "这是在讲《林夕》的书啊")])
    hinted = timed([(1, 3, "这是在讲林汐的书啊")])
    cues = [{"start": 1, "end": 3, "text": "这是在讲《林汐》的书啊"}]
    out = rh.splice(first, whole(hinted), ["林汐"], "zh", cues=cues)
    assert out["utterances"][0]["source_text"] == "这是在讲《林汐》的书啊"
    assert out["native_dialogue"]["recognition_splice"]["spliced"][0]["title_marks"] == "first_pass"


def test_splice_needs_a_same_reading_and_time_overlap():
    first = timed([(1, 3, "林夕来了"), (5, 7, "李西来了")])
    # Different reading at the second event; a hotword at a time no first event covers.
    hinted = timed([(1, 3, "林汐来了"), (5, 7, "林汐来了")])
    out = rh.splice(first, whole(hinted), ["林汐"], "zh")
    assert [r["source_text"] for r in out["utterances"]] == ["林汐来了", "李西来了"]
    shifted = timed([(30, 32, "林汐来了"), (5, 7, "李西来了")])
    out = rh.splice(first, whole(shifted), ["林汐"], "zh")
    assert out["utterances"][0]["source_text"] == "林夕来了"


def test_splice_guards_time_and_event_boundaries():
    first = timed([(1, 3, "林夕来了")])
    # The same words at another time are another utterance.
    out = rh.splice(first, whole(timed([(30, 32, "林汐来了")])), ["林汐"], "zh")
    assert out["utterances"][0]["source_text"] == "林夕来了"
    # A name put together from two clip events was not heard as one.
    out = rh.splice(first, whole(timed([(1, 2, "林"), (2, 3, "汐来了")])), ["林汐"], "zh")
    assert out["utterances"][0]["source_text"] == "林夕来了"


def test_splice_japanese_reading():
    from test_moss_recording import generation
    def ja(events):
        raw = "".join(f"[{s}][S01]{t}[{e}]" for s, e, t in events)
        return moss_recording.build_native_recording({"path": "clip.wav", "content_sha256": "x"}, "ja",
                                                      {"model": "local"}, generation(raw), 30.0, "audio")
    first = ja([(1, 3, "あきらさん、こっちだ")])
    hinted = ja([(1, 3, "晃さん、こっちだ")])
    out = rh.splice(first, whole(hinted), ["晃"], "ja")
    assert out["utterances"][0]["source_text"] == "晃さん、こっちだ"


def test_a_name_request_that_was_never_sent_is_asked_after_the_fix(tmp_path):
    from nvidia_transcribe.ninfer_messages_client import RequestNotSent
    rows = [utt(i, t) for i, t in enumerate(VOCATIVE)]
    class Refused(Client):
        def complete(self, **kw):
            raise RequestNotSent("refused")
    with pytest.raises(RequestNotSent):
        rh.propose(rows, "zh", Refused([]), tmp_path / "p.json")
    client = Client([{"id": "c0", "decision": "replace", "characters": "林汐"}])
    assert [w["text"] for w in rh.propose(rows, "zh", client, tmp_path / "p.json")[0]] == ["林汐"]


# --- clips --------------------------------------------------------------------------

def test_candidates_are_every_event_a_hint_could_change():
    rows = [utt(0, "林夕来了"), utt(1, "林汐来了"), utt(2, "你好"), utt(3, "是林，夕吗"), utt(4, "林"), utt(5, "夕")]
    # Already correct, unrelated, and spellings split across events are not candidates.
    assert rh.candidate_events(rows, ["林汐"], "zh") == {0: ["林汐"], 3: ["林汐"]}
    ja = [utt(0, "あきらさん、こっちだ"), utt(1, "行こう")]
    assert rh.candidate_events(ja, ["晃"], "ja") == {0: ["晃"]}


def test_windows_are_padded_clamped_and_merged():
    rows = [utt(0, "林夕", 1.0), utt(1, "好", 5.0), utt(2, "林夕", 18.0), utt(3, "林夕", 50.0),
            {**utt(4, "林夕"), "source_start": None, "source_end": None}]
    windows = rh.clip_windows(rows, ["林汐"], "zh", 55.0)
    assert [(w["start_sample"] / 16000, w["end_sample"] / 16000) for w in windows] == [(0, 28.5), (42, 55)]
    assert [w["candidate_event_ids"] for w in windows] == [["event-00000", "event-00002"], ["event-00003"]]
    assert rh.clip_windows([utt(0, "你好")], ["林汐"], "zh", 55.0) == []


def test_clip_times_are_offset_and_an_unresolved_clip_changes_nothing():
    first = timed([(1, 3, "林夕来了"), (40, 42, "林夕走了")])
    windows = rh.clip_windows(first["utterances"], ["林汐"], "zh", 60.0)
    assert len(windows) == 2
    hinted = timed([(1, 3, "林汐来了"), (40, 42, "林汐走了")])
    clips = [{**w, "contract": cut(hinted, w), "unresolved": None, "resume": "reused"} for w in windows]
    # The second clip's own clock starts at 32 s.
    assert clips[1]["contract"]["utterances"][0]["source_start"] == 8
    out = rh.splice(first, clips, ["林汐"], "zh")
    moss_recording.validate_moss_contract(out)
    assert [r["source_text"] for r in out["utterances"]] == ["林汐来了", "林汐走了"]
    clips[1] = {**clips[1], "contract": None, "unresolved": "unresolved_prior_attempt"}
    out = rh.splice(first, clips, ["林汐"], "zh")
    assert [r["source_text"] for r in out["utterances"]] == ["林汐来了", "林夕走了"]
    ledger = out["native_dialogue"]["recognition_splice"]
    assert ledger["counts"]["unresolved_clips"] == 1
    assert ledger["clips"][1]["unresolved"] == "unresolved_prior_attempt"


def test_hotwords_without_candidates_recognize_nothing(tmp_path, monkeypatch):
    passes = Passes(HINTED)
    monkeypatch.setattr(rh, "plan", lambda *a, **k: {"schema": rh.SCHEMA, "first_pass_sha256": rh.digest(FIRST),
        "hotwords": [{"text": "残老"}], "tier": "series_names", "tiers": {}})
    contract, receipt, dirs = rh.recognize("m.mkv", output_dir=tmp_path, policy="auto", language="zh",
                                           **passes.both, resume=True, root=tmp_path / "store")
    assert passes.calls == [("asr", ())] and [d.name for d in dirs] == ["asr"]
    assert receipt["splice_counts"]["clips"] == 0 and receipt["clip_audio_s"] == 0
    assert [r["source_text"] for r in contract["utterances"]] == ASR
    # Evidence clips acquired later still carry the names.
    assert contract["native_dialogue"]["recognition_hotwords"] == ["残老"]


def test_clips_are_cut_from_the_same_media_and_sent_in_one_batch(tmp_path, monkeypatch):
    import wave
    media = tmp_path / "m.wav"
    with wave.open(str(media), "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(16000)
        f.writeframes(b"".join(i.to_bytes(2, "little") for i in range(30000)) * 8)
    seen = []
    def batch(items, **kw):
        seen.append((items, kw))
        return {"items": {i["id"]: {"contract": {"utterances": []}} for i in items}}
    monkeypatch.setattr(moss_recording, "process_moss_supplementary_batch", batch)
    windows = [{"id": "w1", "start_sample": 1000, "end_sample": 17000, "candidate_event_ids": ["a"]},
               {"id": "w2", "start_sample": 40000, "end_sample": 64000, "candidate_event_ids": ["b"]}]
    source = {"content_sha256": moss_recording.compute_file_sha256(media), "duration_s": 15.0}
    kw = dict(hotwords=("林汐",), output_dir=tmp_path / "hinted", resource="r", lifecycle="l", language="zh",
              audio_stream_index=0, resume=True)
    clips = rh.recognize_clips(media, windows, source=source, **kw)
    [(items, sent)] = seen
    assert [c["id"] for c in clips] == ["w1", "w2"] and sent["hotwords"] == ("林汐",) and sent["resume"] is True
    assert [i["expected_duration_s"] for i in items] == [1.0, 1.5]
    with wave.open(str(items[0]["crop_path"])) as f:
        assert int.from_bytes(f.readframes(1), "little") == 1000
    # A resume reuses the cut clips; new clips are never cut from changed media.
    media.write_bytes(b"changed")
    rh.recognize_clips(media, windows, source=source, **kw)
    assert len(seen) == 2
    with pytest.raises(ValueError, match="Media changed"):
        rh.recognize_clips(media, windows, source=source, **{**kw, "output_dir": tmp_path / "other"})
    assert len(seen) == 2


@pytest.fixture
def clip_job(tmp_path, monkeypatch):
    """Two clips through the real batch code, with a stand-in worker process."""
    import subprocess
    import wave
    from types import SimpleNamespace
    from nvidia_transcribe import execution_provenance as provenance
    from test_moss_recording import generation
    from test_moss_supplementary_batch import _FakeLifecycle, _make_asr_resource, _valid_item_payload
    media = tmp_path / "m.wav"
    with wave.open(str(media), "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(16000)
        f.writeframes(b"\1\0" * 16000 * 90)
    source = {"path": str(media), "content_sha256": moss_recording.compute_file_sha256(media),
              "duration_s": 90.0, "selected_audio_stream": 0}
    first = moss_recording.build_native_recording(source, "zh", {"model": "l"}, generation(
        "[1][S01]林夕来了[3][40][S01]林夕走了[42][80][S01]好的[82]"), 90.0, "audio")
    monkeypatch.setattr(rh, "plan", lambda *a, **k: {
        "schema": rh.SCHEMA, "first_pass_sha256": rh.digest(first), "tiers": {}, "tier": "series_names",
        "hotwords": [{"text": "林汐", "tier": "series_names"}]})
    resource, state, run = _make_asr_resource(tmp_path), {"crash": False, "launches": 0}, subprocess.run

    def worker(argv, **kw):
        if argv[0] != resource.worker_python:
            return run(argv, **kw)
        if "--identity" in argv:
            return SimpleNamespace(stdout=json.dumps({"python": "3"}), stderr="", returncode=0)
        state["launches"] += 1
        spec = json.loads(Path(argv[argv.index("--batch-input") + 1]).read_text())
        texts = ("[1.00][S01]林汐来了[3.00]", "[8.00][S01]林汐走了[10.00]")
        out = {i["id"]: _valid_item_payload(i, spec["hotwords"], t) for i, t in zip(spec["items"], texts)}
        if state["crash"]:
            done = spec["items"][0]
            Path(done["output"]).write_text(json.dumps(out[done["id"]]))
            raise subprocess.CalledProcessError(1, argv)
        Path(argv[argv.index("--batch-output") + 1]).write_text(json.dumps(
            {"device": "cuda:0", "dtype": "torch.bfloat16", "item_ids": list(out), "results": out, "load_s": 1.0}))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(moss_recording.subprocess, "run", worker)

    def go(resume=True, lifecycle=None):
        def clips(windows, *, first, output_dir, hotwords):
            return provenance.recording_clips_call(rh.recognize_clips, media, windows, source=first["source"],
                hotwords=hotwords, output_dir=output_dir, resource=resource, lifecycle=lifecycle or _FakeLifecycle(),
                language="zh", audio_stream_index=0, resume=resume)
        contract, receipt, dirs = rh.recognize(media, output_dir=tmp_path / "o", policy="auto", language="zh",
            run_pass=None, run_clips=clips, resume=resume, first=first, first_dir=tmp_path)
        states = [provenance.input_reference(d / "recording.contract.json", "recording")["state"] for d in dirs[1:]]
        return [u["source_text"] for u in contract["utterances"]], receipt, rh.digest(contract), states
    return go, state


def test_every_clip_that_can_change_source_has_execution_provenance(clip_job):
    go, state = clip_job
    text, receipt, first_digest, states = go()
    assert text == ["林汐来了", "林汐走了", "好的"] and states == ["verified", "verified"]
    assert go()[2:] == (first_digest, ["verified", "verified"]) and state["launches"] == 1


def test_a_crashed_clip_run_keeps_its_finished_clip_and_a_rerun_changes_nothing(clip_job):
    go, state = clip_job
    state["crash"] = True
    text, receipt, first_digest, states = go()
    assert text == ["林汐来了", "林夕走了", "好的"] and states == ["verified"]
    assert receipt["status"] == "hinted_spliced" and receipt["splice_counts"]["unresolved_clips"] == 1
    assert "MOSS batch worker failed" in receipt["clip_error"]
    state["crash"] = False
    assert go()[2] == first_digest and state["launches"] == 1


def test_a_fresh_run_that_never_starts_does_not_reuse_older_clips(clip_job):
    go, state = clip_job
    go()
    class Busy:
        def worker(self, **kwargs):
            raise RuntimeError("no capacity")
    text, receipt, _, states = go(resume=False, lifecycle=Busy())
    assert receipt["status"] == "fallback_first_pass" and text[0] == "林夕来了" and states == []


def test_an_interrupted_crop_is_cut_again(clip_job, monkeypatch):
    import wave
    go, state = clip_job
    write, calls = wave.Wave_write.writeframes, []
    def interrupted(self, data):
        calls.append(1)
        if len(calls) == 2:
            write(self, data[:1000])
            raise KeyboardInterrupt
        return write(self, data)
    with monkeypatch.context() as m:
        m.setattr(wave.Wave_write, "writeframes", interrupted)
        with pytest.raises(KeyboardInterrupt):
            go()
    assert len(calls) == 2 and state["launches"] == 0
    assert go()[0] == ["林汐来了", "林汐走了", "好的"]


def test_a_fresh_run_repairs_a_damaged_crop(clip_job, tmp_path):
    go, _ = clip_job
    good = go()[2]
    crops = {p: p.read_bytes() for p in (tmp_path / "o" / rh.CLIP_DIR).glob("*/crop.wav")}
    damaged = sorted(crops)[-1]
    damaged.write_bytes(crops[damaged][:1000])
    assert go(resume=False)[2] == good
    assert len(crops) == 2 and all(p.read_bytes() == data for p, data in crops.items())


def test_an_unresolved_clip_does_not_replace_the_episodes_recorded_names(clip_job, monkeypatch):
    go, state = clip_job
    monkeypatch.setattr(rh.series_glossary, "identify", lambda *a: ID)
    monkeypatch.setattr(rh.series_glossary, "episode_of", lambda source: {"id": "ep1", "name": "e1"})
    harvested = []
    monkeypatch.setattr(rh, "harvest", lambda *a: harvested.append(a) or {"status": "recorded"})
    assert go()[1]["series_harvest"] == {"status": "recorded"}
    state["crash"] = True
    assert go(resume=False)[1]["series_harvest"] == {"status": "skipped_unresolved_clips"}
    assert len(harvested) == 1

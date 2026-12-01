"""Synthetic selected-stream, clock, association and exclusion regressions."""
import hashlib
import json
import shutil
import subprocess

import pytest

from nvidia_transcribe import embedded_source as es


def _stream(index, kind, lang, codec, title="", **kw):
    return {"index": index, "codec_type": kind, "codec_name": codec,
            "tags": {"language": lang, "title": title}, "start_time": "2",
            "time_base": "1/1000", **kw}


def _metadata():
    return {"format": {"start_time": "1"},
            "streams": [_stream(0, "audio", "chi", "aac"),
                        _stream(1, "subtitle", "eng", "subrip", disposition={"default": 1}),
                        _stream(2, "subtitle", "chi", "ass", "Simplified"),
                        _stream(3, "subtitle", "chi", "ass", "Traditional")]}


def _row(uid, text, s, e):
    return {"id": uid, "source_text": text, "source_start": s, "source_end": e}


def _contract(path):
    return {"source": {"content_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                       "selected_audio_stream": 0},
            "source_language": "zh", "native_dialogue": {"decoded_duration_s": 10},
            "utterances": [_row("a", "我们今天去学校", 0, 2),
                           _row("b", "明天我们再见", 2, 4)]}


def _packet(i, start, end, text):
    raw = ("0,0,Default,,0,0,0,," + text).encode()
    lines = []
    for offset in range(0, len(raw), 16):
        part = raw[offset:offset + 16].hex()
        lines.append(f"{offset:08x}: " + " ".join(part[j:j+4] for j in range(0,len(part),4))
                     + "  ASCII")
    return {"stream_index": i, "pts": start, "duration": end-start,
            "size": str(len(raw)), "data": "\n" + "\n".join(lines) + "\n"}


def _fixture(tmp_path, monkeypatch, *, packets=None, metadata=None):
    p = tmp_path/"media.mkv"
    p.write_bytes(b"synthetic file identity")
    calls = []
    if packets is None:
        packets = [_packet(2, 2000, 3100, r"{\i1}我们今天{\i0}"),
                   _packet(2, 3100, 4400, "去学校"),
                   _packet(2, 4200, 6000, "明天我们再见"),
                   _packet(2, 2500, 3200, "今天我们回家"),
                   _packet(2, 8000, 8500, "额外歌词")]
    def probe(path, args, **kwargs):
        calls.append(args)
        if "-show_streams" in args:
            return metadata if metadata is not None else _metadata()
        if "-show_frames" in args:
            assert args[args.index("-select_streams")+1] == "0"
            return {"frames": [{"stream_index": 0, "best_effort_timestamp_time": "2"}]}
        assert args[args.index("-select_streams")+1] == "2"
        return {"packets": packets}
    monkeypatch.setattr(es, "_probe", probe)
    return p, _contract(p), calls


def test_metadata_excludes_destination_and_selects_one_script():
    meta = _metadata()
    status, audio, stream = es.select_streams(meta, 0, "zh", "en")
    assert status == "one_explicit_script_variant" and stream["index"] == 2
    assert audio["index"] == 0
    meta["streams"][2]["tags"]["title"] = "English"
    meta["streams"][3]["tags"]["language"] = "und"
    assert es.select_streams(meta, 0, "zh", "en")[2] is None


@pytest.mark.parametrize("kind", ["destination", "none", "bitmap", "unknown", "audio_mismatch", "ambiguous"])
def test_no_packet_reads_for_unavailable_track(tmp_path, monkeypatch, kind):
    meta = _metadata()
    if kind == "destination":
        meta["streams"] = meta["streams"][:2]
    elif kind == "none":
        meta["streams"] = meta["streams"][:1]
    elif kind == "bitmap":
        for s in meta["streams"][2:]:
            s["codec_name"] = "hdmv_pgs_subtitle"
    elif kind == "unknown":
        for s in meta["streams"][2:]:
            s["tags"]["language"] = "und"
    elif kind == "audio_mismatch":
        meta["streams"][0]["tags"]["language"] = "jpn"
    else:
        meta["streams"][2]["tags"]["title"] = ""
        meta["streams"][3]["tags"]["title"] = ""
    path, contract, calls = _fixture(tmp_path, monkeypatch, metadata=meta)
    receipt = es.collect(path, contract, "en")
    assert receipt["status"] != "observed"
    assert "cues" not in receipt
    assert len(calls) == 1


def test_recording_clock_many_to_many_original_and_bounded_context(tmp_path, monkeypatch):
    path, contract, calls = _fixture(tmp_path, monkeypatch)
    result = es.collect(path, contract, "en")
    assert result["status"] == "observed"
    assert result["clock"]["audio_origin_s"] == 2
    assert result["cues"][0]["original_text"] == r"{\i1}我们今天{\i0}"
    assert result["cues"][0]["interval_s"] == [0, 1.1]
    assert len(calls) == 3
    cross = next(c for c in result["cues"] if c["text"] == "去学校")
    assert {e["occurrence_id"] for e in result["associations"] if e["cue_id"] == cross["cue_id"]} == {"a", "b"}
    assert es.validate(result, contract["utterances"], "zh", "en") == result["observation_sha256"]
    before = es.digest(result)
    p = es.project(result, [{"utterance_id":"a"}])
    assert p["schema"] == es.PROJECTION
    assert p["observation_sha256"] == result["observation_sha256"]
    assert "额外歌词" not in json.dumps(p, ensure_ascii=False)
    assert "明天我们再见" not in json.dumps(p, ensure_ascii=False)
    assert all("a" in c["occurrence_ids"] for c in p["cues"])
    assert any(c["multiple_possible_owners"] and c["occurrence_ids"] == ["a", "b"]
               for c in p["cues"])
    assert any(c["overlapping_alternative_count"] for c in p["cues"])
    by_ref = {f"ep{c['packet_index']}": c for c in result["cues"]}
    assert all(c["text"] == by_ref[c["cue_ref"]]["text"] for c in p["cues"])
    assert len({c["cue_ref"] for c in p["cues"]}) == len(p["cues"])
    assert all(c["cue_id"] not in es.encode(p) for c in result["cues"])
    assert es.digest(result) == before
    assert es.project(result, [{"utterance_id":"no-association"}]) is None
    limited = es.project(result, [{"utterance_id":"a"}], max_bytes=350)
    assert limited["omitted_count"] > 0
    assert len(es.encode(limited).encode()) <= 350
    altered = [dict(r) for r in contract["utterances"]]
    altered[0]["source_end"] = .2
    with pytest.raises(ValueError, match="association"):
        es.validate(result, altered, "zh", "en")


@pytest.mark.parametrize("case", ["wrong_language", "wrong_dub", "unexpected_index", "bad_clock", "oversized"])
def test_abstention_has_no_partial_literals(tmp_path, monkeypatch, case):
    packets = [_packet(2, 2000, 4000, "我们今天去学校"),
               _packet(2, 4000, 6000, "明天我们再见")]
    if case == "wrong_language":
        packets = [_packet(2, 2000, 4000, "DESTINATION_SECRET")]
    elif case == "wrong_dub":
        packets = [_packet(2, 2000, 4000, "猫头鹰在森林"),
                   _packet(2, 4000, 6000, "飞船起航了")]
    elif case == "unexpected_index":
        packets[1]["stream_index"] = 1
    elif case == "bad_clock":
        packets[1]["duration"] = 0
    else:
        packets[1]["size"] = str(es.MAX_CUE_BYTES + 1)
    path, contract, _ = _fixture(tmp_path, monkeypatch, packets=packets)
    receipt = es.collect(path, contract, "en")
    assert receipt["status"] != "observed" and "cues" not in receipt
    assert "DESTINATION_SECRET" not in json.dumps(receipt)


def test_media_mutation_is_not_optional_absence(tmp_path, monkeypatch):
    path, contract, _ = _fixture(tmp_path, monkeypatch)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="media"):
        es.collect(path, contract, "en")


@pytest.mark.parametrize("offset", [0, 2])
def test_actual_ffmpeg_selected_source_packets(tmp_path, offset):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg/FFprobe unavailable")
    zh = tmp_path/"source.srt"
    en = tmp_path/"destination.srt"
    zh.write_text("1\n00:00:00,000 --> 00:00:02,000\n我们今天去学校\n\n"
                  "2\n00:00:02,000 --> 00:00:04,000\n明天我们再见\n", encoding="utf-8")
    en.write_text("1\n00:00:00,000 --> 00:00:04,000\nDESTINATION_SECRET\n", encoding="utf-8")
    media = tmp_path/"streams.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-copyts",
                    "-itsoffset", str(offset), "-f", "lavfi", "-i",
                    "sine=frequency=440:duration=4", "-i", str(en),
                    "-itsoffset", str(offset), "-i", str(zh),
                    "-f", "lavfi", "-i", "color=black:s=32x32:r=5:d=6",
                    "-map", "0:a", "-map", "1:s", "-map", "2:s", "-map", "3:v",
                    "-c:a", "pcm_s16le", "-c:s", "srt", "-c:v", "ffv1",
                    "-metadata:s:a:0", "language=chi", "-metadata:s:s:0", "language=eng",
                    "-metadata:s:s:1", "language=chi", "-disposition:s:0", "default",
                    "-avoid_negative_ts", "disabled", str(media)], check=True, timeout=30)
    contract = _contract(media)
    contract["native_dialogue"]["decoded_duration_s"] = 4
    result = es.collect(media, contract, "en")
    assert result["status"] == "observed", result
    assert [c["text"] for c in result["cues"]] == ["我们今天去学校", "明天我们再见"]
    assert "DESTINATION_SECRET" not in json.dumps(result)
    assert [c["interval_s"] for c in result["cues"]] == [[0, 2], [2, 4]]
    assert result["clock"]["audio_origin_s"] == offset
    # Independently compare the actual worker-style WAV extraction with a
    # zero-offset decode of the same generated signal, not another PTS formula.
    from nvidia_transcribe.media import extract_wav_segment
    import wave
    wav = tmp_path/"selected.wav"
    reference = tmp_path/"reference.wav"
    extract_wav_segment(media, start_s=0, duration_s=6, out_wav=wav)
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                    "sine=frequency=440:duration=4", "-ac", "1", "-ar", "16000",
                    "-c:a", "pcm_s16le", str(reference)], check=True, timeout=30)
    with wave.open(str(wav), "rb") as actual, wave.open(str(reference), "rb") as control:
        assert actual.getnframes() == control.getnframes() == 64000
        assert actual.readframes(64000) == control.readframes(64000)


def _generic_variant_pair():
    meta = _metadata()
    meta["streams"][2]["tags"]["title"] = ""
    for s in meta["streams"][2:]:
        s["tags"].update({"NUMBER_OF_FRAMES": "5", "DURATION": "00:00:08.000000000"})
    # The labelled variant's default flag is not selection authority.
    meta["streams"][3]["disposition"] = {"default": 1}
    return meta


def test_unqualified_source_track_with_labelled_variant_reads_one_track(tmp_path, monkeypatch):
    metadata = _generic_variant_pair()
    path, contract, calls = _fixture(tmp_path, monkeypatch, metadata=metadata)
    result = es.collect(path, contract, "en")
    assert result["status"] == "observed"
    assert result["stream"]["container_index"] == 2
    assert result["stream"]["variant"] is None
    assert result["stream"]["selection"] == "one_metadata_corroborated_script_variant"
    proof = result["stream"]["variant_selection_evidence"]
    assert proof["relationship_confirmed"] is False
    assert proof["declared_packet_count"] == 5
    assert [c["container_index"] for c in proof["candidates"]] == [2, 3]
    assert len([args for args in calls if "-show_packets" in args]) == 1
    assert es.validate(result, contract["utterances"], "zh", "en") == result["observation_sha256"]
    # Selection is independent of stream-list order and subtitle default.
    metadata["streams"][2:] = reversed(metadata["streams"][2:])
    assert es.select_streams(metadata, 0, "zh", "en")[2]["index"] == 2


@pytest.mark.parametrize("case", ["missing_count", "different_count", "different_duration",
                                  "invalid_stats", "non_generic_title", "different_codec",
                                  "both_generic", "two_traditional"])
def test_unqualified_variant_requires_corroborating_metadata(tmp_path, monkeypatch, case):
    meta = _generic_variant_pair()
    generic, labelled = meta["streams"][2:]
    if case == "missing_count":
        del generic["tags"]["NUMBER_OF_FRAMES"]
    elif case == "different_count":
        labelled["tags"]["NUMBER_OF_FRAMES"] = "6"
    elif case == "different_duration":
        labelled["tags"]["DURATION"] = "00:00:09.000000000"
    elif case == "invalid_stats":
        for s in (generic, labelled):
            s["tags"]["DURATION"] = "not-a-clock"
    elif case == "non_generic_title":
        generic["tags"]["title"] = "Alternate edition"
    elif case == "different_codec":
        generic["codec_name"] = "subrip"
    elif case == "both_generic":
        labelled["tags"]["title"] = ""
    else:
        generic["tags"]["title"] = "Traditional"
    path, contract, calls = _fixture(tmp_path, monkeypatch, metadata=meta)
    result = es.collect(path, contract, "en")
    assert result["status"] == "ambiguous_source_streams"
    assert "cues" not in result and len(calls) == 1


def test_conflicting_script_labels_are_not_generic():
    meta = _generic_variant_pair()
    meta["streams"][2]["tags"]["title"] = "Simplified Traditional"
    meta["streams"][3]["tags"]["title"] = "Traditional Simplified"
    assert es.select_streams(meta, 0, "zh", "en")[2] is None


def test_failed_correspondence_never_reads_alternate_variant(tmp_path, monkeypatch):
    packets = [_packet(2, 2000, 4000, "猫头鹰在森林"),
               _packet(2, 4000, 6000, "飞船起航了")]
    path, contract, calls = _fixture(tmp_path, monkeypatch, packets=packets,
                                    metadata=_generic_variant_pair())
    result = es.collect(path, contract, "en")
    assert result["status"] == "source_correspondence_unconfirmed"
    assert "cues" not in result
    assert len([args for args in calls if "-show_packets" in args]) == 1


def test_duplicate_short_reference_cannot_enter_review(tmp_path, monkeypatch):
    path, contract, _ = _fixture(tmp_path, monkeypatch)
    doc = es.collect(path, contract, "en")
    cue = doc["cues"][1]
    cue["packet_index"] = doc["cues"][0]["packet_index"]
    cue["cue_id"] = "embedded-" + es.digest({
        "media": doc["identity"]["media_sha256"], "stream": doc["stream"],
        "packet": {k: v for k, v in cue.items() if k not in ("cue_id", "native_lexical_anchor")},
    })
    doc["associations"] = es.associate(doc["cues"], contract["utterances"])
    doc = es._seal({k: v for k, v in doc.items() if k != "observation_sha256"})
    with pytest.raises(ValueError, match="Invalid embedded source cue"):
        es.validate(doc, contract["utterances"], "zh", "en")

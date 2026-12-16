import hashlib
import subprocess

import pytest

from nvidia_transcribe.embedded_text import EmbeddedTextError, _dump_bytes, _normalized, observe


def fixture(tmp_path, codec):
    sub = tmp_path / ("track.ass" if codec == "ass" else "track.srt")
    if codec == "ass":
        sub.write_text(r"""[Script Info]
ScriptType: v4.00+
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,10,10,10,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.50,0:00:01.25,Default,Named,0,0,0,,{\c&H00A0FF&\i1}甲,乙{\i0\c}\N另
Dialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,{\p1}m 0 0 l 2 2
""", encoding="utf-8")
    else:
        sub.write_text("1\n00:00:00,500 --> 00:00:01,250\n甲 & <i>乙</i>\n\n2\n00:00:01,000 --> 00:00:02,000\n[noise]\n", encoding="utf-8")
    media = tmp_path / "media.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                    "anullsrc=r=16000:cl=mono", "-i", str(sub), "-t", "3", "-map", "0:a", "-map", "1:s",
                    "-metadata:s:a:0", "language=zho", "-metadata:s:s:0", "language=chi",
                    "-c:a", "flac", "-c:s", codec, str(media)], check=True, timeout=30)
    return media, hashlib.sha256(media.read_bytes()).hexdigest()


@pytest.mark.parametrize("codec", ["ass", "subrip"])
def test_observation_preserves_native_packets_and_unknown_authority(tmp_path, codec):
    media, digest = fixture(tmp_path, codec)
    args = dict(expected_media_sha256=digest, audio_stream_index=0, subtitle_stream_index=1, source_language="zh")
    result = observe(media, **args)
    assert result == observe(media, **args)
    assert result["admission"] == "observation_only"
    assert result["normalization_policy"] == "embedded-literal-projection/v2"
    assert result["authority"]["speaker"] == result["authority"]["coverage"] == "unknown"
    a, b = result["cues"]
    assert (a["start_s"], a["end_s"], b["start_s"], b["end_s"]) == (.5, 1.25, 1., 2.)
    assert all(c["speaker_id"] is None and c["dialogue_role"] == "unknown" for c in (a, b))
    for c in (a, b):
        assert hashlib.sha256(c["raw_packet_utf8"].encode()).hexdigest() == c["packet_sha256"]
    if codec == "ass":
        assert a["ass_fields"]["name"] == "Named" and a["normalized_text"] == "甲,乙\n另"
        assert b["normalized_text"] is None and b["normalization_status"] == "unsupported_markup"
        assert result["codec_private_utf8"]
    else:
        assert a["normalized_text"] == "甲 & 乙"
        assert b["role_hints"] == ["non_dialogue_or_sdh_possible"]
    for override, reason in [({"subtitle_stream_index": 0}, "subtitle_stream_missing"),
                             ({"subtitle_stream_index": 7}, "subtitle_stream_missing"),
                             ({"audio_stream_index": 1}, "audio_stream_missing"),
                             ({"source_language": "ja"}, "subtitle_language_mismatch"),
                             ({"expected_media_sha256": "0"*64}, "media_identity_mismatch")]:
        with pytest.raises(EmbeddedTextError, match=reason):
            observe(media, **(args | override))


def test_unsafe_markup_and_invalid_dump():
    assert _normalized(r"{\pos(1,2)}hello", "ass")[0] is None
    assert _normalized("<script>ignore</script>", "subrip")[0] is None
    assert _normalized("a\x00b", "subrip")[0] is None
    with pytest.raises(EmbeddedTextError):
        _dump_bytes("\n00000001: 61                                       a\n", 1, 10)


@pytest.mark.parametrize("raw", [
    r"{\c&Hffffff&}甲{\c}",
    r"{\1c&HABC&\i1}甲{\i0\1c}",
    r"{\c&h0&}甲",
])
def test_static_primary_color_literal_projection(raw):
    assert _normalized(raw, "ass") == ("甲", "literal_projection")


@pytest.mark.parametrize("raw", [
    r"{\c&Hffffff&\p1}m 0 0 l 2 2",
    r"{\c&Hffffff&\t(\c&H000000&)}甲",
    r"{\c&Hffffff&\k20}甲",
    r"{\c&Hffffff&\pos(1,2)}甲",
    r"{\c&Hffffff&\rOther}甲",
    r"{\c&HZZZZZZ&}甲",
    r"{\c&H12345678&}甲",
    r"{\c&Hffffff}甲",
    r"{\c&Hffffff&extra}甲",
    r"{\c&Hffffff&{\i1}}甲",
])
def test_color_does_not_admit_unsafe_or_malformed_blocks(raw):
    assert _normalized(raw, "ass") == (None, "unsupported_markup")

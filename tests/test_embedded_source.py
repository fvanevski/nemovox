"""Actual FFmpeg fixtures plus deterministic source/ownership authority tests."""
import copy
from pathlib import Path
import subprocess

import pytest

from nvidia_transcribe import embedded_source as route
from nvidia_transcribe.embedded_text import EmbeddedTextError


def make_media(tmp_path, *, cues=None, flags="0"):
    sub = tmp_path / "source.srt"
    sub.write_text(cues or "1\n00:00:00,500 --> 00:00:01,000\n甲\n\n2\n00:00:01,000 --> 00:00:02,000\n乙\n",
                   encoding="utf-8")
    path = tmp_path / "source.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi",
                    "-i", "anullsrc=r=16000:cl=mono", "-i", str(sub), "-t", "3",
                    "-map", "0:a", "-map", "1:s", "-c:a", "flac", "-c:s", "subrip",
                    "-metadata:s:a:0", "language=zho", "-metadata:s:s:0", "language=chi",
                    "-disposition:s:0", flags, str(path)], check=True, timeout=30)
    return path


def acquire(path, kind):
    return route.acquire(path, route=kind, stream=1, audio=0, language="zh")


def test_editorial_source_receipt_and_no_speech_authority(tmp_path):
    media = make_media(tmp_path)
    receipt, source = acquire(media, "subtitle")
    doc = route.build_editorial(receipt, source)
    assert doc["source_kind"] == "embedded_editorial_text"
    assert doc["model_provenance"]["asr_acquired"] is False
    assert doc["speakers"] == [] and "native_dialogue" not in doc
    assert [r["source_text"] for r in doc["utterances"]] == ["甲", "乙"]
    assert [r["source_start"] for r in doc["utterances"]] == [.5, 1.]
    assert all(r["speaker_id"] is None for r in doc["utterances"])
    assert route.inspect_tracks(media)[0]["index"] == 1
    for key, value in [("source_text", "invented"), ("speaker_id", "S0"),
                       ("source_start", .6), ("refined_text", "invented")]:
        bad = copy.deepcopy(doc)
        bad["utterances"][0][key] = value
        with pytest.raises(EmbeddedTextError):
            route.validate_contract(bad)
    bad = copy.deepcopy(doc)
    del bad["embedded_source"]
    with pytest.raises(EmbeddedTextError):
        route.validate_contract(bad)
    bad = copy.deepcopy(doc)
    bad["embedded_source"]["record"]["observation"]["cues"][0]["normalized_text"] = "fake"
    bad["embedded_source"]["sha256"] = route.digest(bad["embedded_source"]["record"])
    with pytest.raises(EmbeddedTextError, match="packet_projection"):
        route.validate_contract(bad)


@pytest.mark.parametrize("kind", ["subtitle", "supplement"])
def test_output_identity_no_route_switch(tmp_path, kind):
    receipt, _ = acquire(make_media(tmp_path), kind)
    output = tmp_path / "out"
    route.reserve_output(output, receipt)
    route.reserve_output(output, receipt)
    with pytest.raises(EmbeddedTextError):
        route.reserve_output(output, None)
    changed = copy.deepcopy(receipt)
    changed["sha256"] = "0"*64
    with pytest.raises(EmbeddedTextError):
        route.reserve_output(output, changed)
    another = tmp_path / "audio"
    another.mkdir()
    (another / "translation.checkpoint.json").write_text("{}")
    with pytest.raises(EmbeddedTextError, match="new_output"):
        route.reserve_output(another, receipt)


def test_reject_roles_and_partial_editorial_projection(tmp_path):
    with pytest.raises(EmbeddedTextError, match="track_role"):
        acquire(make_media(tmp_path, flags="forced"), "subtitle")
    other = tmp_path / "other"
    other.mkdir()
    path = make_media(other, cues="1\n00:00:00,500 --> 00:00:01,000\n[noise]\n")
    with pytest.raises(EmbeddedTextError, match="unadmitted_cues"):
        acquire(path, "subtitle")


def test_many_to_many_complete_owner_only(tmp_path):
    receipt, _ = acquire(make_media(tmp_path), "supplement")
    rows = [{"id": "a", "source_start": .5, "source_end": .75},
            {"id": "b", "source_start": .75, "source_end": 1.},
            {"id": "c", "source_start": 1., "source_end": 2.}]
    records = route.groups(receipt, rows, [[0, 1], [2]])
    assert [r["owner_ids"] for r in records] == [["a", "b"], ["c"]]
    assert route.for_owners(records, ["a", "c"]) == records[1:]
    assert route.groups(receipt, rows, [[0], [1], [2]]) == records[1:]
    assert route.groups(receipt, [{**rows[0], "source_start": None}, *rows[1:]], [[0, 1], [2]]) == []
    assert route.groups(receipt, [{**rows[0], "source_end": .8}, *rows[1:]], [[0, 1], [2]]) == records[1:]


def test_settings_fail_closed():
    for route_name, stream, kwargs in [
        ("audio", 1, {}), ("subtitle", None, {}), ("subtitle", 1, {"retained": True}),
        ("subtitle", 1, {"quality": "on"}), ("supplement", 1, {"review": "off"}),
        ("subtitle", 1, {"advanced": True}), ("subtitle", 1, {"rerender": True}),
    ]:
        with pytest.raises(EmbeddedTextError):
            route.validate_settings(route_name, stream, "zh", media=Path("media.mkv"), **kwargs)

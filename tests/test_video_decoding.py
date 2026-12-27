"""Frame decoding: GPU first, identical CPU fallback, and no partial result kept."""
from __future__ import annotations

import base64
import json
import subprocess
import threading
from pathlib import Path

import pytest

from nvidia_transcribe import burned_caption_reader, media, picture_cards, presentation, visual_addressee

JPEG = b"\xff\xd8\xff\xe0"


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    path = tmp_path_factory.mktemp("video") / "clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=9",
                    "-pix_fmt", "yuv420p", str(path)], check=True, timeout=60)
    return path


def broken_gpu(monkeypatch, module, partial):
    """A GPU decode that writes some output and then fails."""
    seen = []
    run = subprocess.run
    def fake(cmd, **kwargs):
        if "-hwaccel" in cmd:
            seen.append("gpu")
            partial(cmd)
            return subprocess.CompletedProcess(cmd, 1, b"", b"failed")
        seen.append("cpu")
        return run(cmd, **kwargs)
    monkeypatch.setattr(module.subprocess, "run", fake)
    return seen


def test_a_failed_gpu_decode_leaves_no_frames_behind(tmp_path, monkeypatch, video):
    expected = [p.read_bytes() for _, p in picture_cards._sample_frames(video, tmp_path / "plain")]
    assert len(expected) in (4, 5)
    def partial(cmd):
        for n in range(1, 9):
            Path(cmd[-1] % n).write_bytes(b"half a decode")
    seen = broken_gpu(monkeypatch, picture_cards, partial)
    frames = picture_cards._sample_frames(video, tmp_path / "frames")
    assert seen == ["gpu", "cpu"]
    assert [p.read_bytes() for _, p in frames] == expected
    # Retained frames are reused without decoding again.
    assert picture_cards._sample_frames(video, tmp_path / "frames") == frames
    assert seen == ["gpu", "cpu"]


def test_an_interrupted_decode_is_not_taken_for_the_whole_recording(tmp_path, monkeypatch, video):
    run = subprocess.run
    def interrupted(cmd, **kwargs):
        Path(cmd[-1] % 1).write_bytes(b"first frame only")
        raise KeyboardInterrupt
    monkeypatch.setattr(picture_cards.subprocess, "run", interrupted)
    with pytest.raises(KeyboardInterrupt):
        picture_cards._sample_frames(video, tmp_path / "frames")
    monkeypatch.setattr(picture_cards.subprocess, "run", run)
    assert len(picture_cards._sample_frames(video, tmp_path / "frames")) in (4, 5)


def test_unreadable_media_fails_on_both_decoders(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(subprocess.CalledProcessError):
        picture_cards._sample_frames(bad, tmp_path / "frames")


def test_caption_extraction_restarts_on_the_cpu(tmp_path, monkeypatch, video):
    box = [0.0, 0.7, 1.0, 0.95]
    def extract(name):
        out = burned_caption_reader.extract_band_segments(video, box, output_dir=tmp_path / name)
        return {k: v for k, v in out.items() if k != "wall_s"}
    monkeypatch.setattr(burned_caption_reader, "DECODERS", ((),))
    expected = extract("cpu")
    # A decoder that stops early must not deliver a shortened recording.
    monkeypatch.setattr(burned_caption_reader, "DECODERS", (("-t", "2", "-bad-option"), ()))
    assert extract("fallback") == expected
    # A failure on the CPU too is a failure.
    def truncated(*args, **kwargs):
        raise ValueError("Truncated decoded video frame")
    monkeypatch.setattr(burned_caption_reader, "_extract_band_runs", truncated)
    with pytest.raises(ValueError, match="Truncated"):
        extract("none")


def test_stills_keep_their_order_and_report_a_missing_frame(tmp_path, video):
    times = [6.0, 1.0, 500.0, 3.0]
    moments = [(t, tmp_path / f"{n}.jpg") for n, t in enumerate(times)]
    moments[2][1].write_bytes(b"left by an earlier run")
    got = media.still_jpegs(video, moments)
    assert got[2] is None and all(got[n] for n in (0, 1, 3)) and len(set(got)) == 4
    assert got[3] == media.still_jpegs(video, [(3.0, tmp_path / "again.jpg")])[0]


def test_each_line_is_judged_on_its_own_frames_read_before_the_model(tmp_path):
    rows = [{"id": f"e{n}", "speaker_id": "S1", "source_start": float(n), "source_end": n + .9,
             "source_text": "先生，请进。", "translated_text": f"Please come in, sir {n}."} for n in range(6)]
    log = []
    def extract(path, start, end, out, uid):
        log.append(("frames", uid))
        return [JPEG + uid.encode()]
    class Client:
        def complete(self, *, messages, **kwargs):
            log.append(("model", messages[1]["content"][0]["source"]["data"]))
            return {"choices": [{"message": {"content": json.dumps({
                "visible_people_gender": "single_male", "is_single_addressee_visually_grounded": True,
                "addressee_gender": "male"})}}]}
    run = lambda: visual_addressee.observe_visual_addressees(
        rows, media_path=tmp_path / "x.mkv", client=Client(), checkpoint_path=tmp_path / "c.json", frame_extractor=extract)
    admitted, summary = run()
    assert [k for k, _ in log] == ["frames"] * 6 + ["model"] * 6
    assert [base64.b64decode(v)[len(JPEG):].decode() for k, v in log if k == "model"] == [r["id"] for r in rows]
    assert set(admitted) == {r["id"] for r in rows} and summary["checked"] == 6
    log.clear()
    rows[2]["source_end"] += .05
    _, summary = run()
    # Only the line that changed is read and asked again.
    assert [k for k, _ in log] == ["frames", "model"] and summary["reused"] == 5


def test_a_cancelled_layout_measurement_stops_decoding(monkeypatch, video):
    source = {"fingerprint_sha256": media._bounded_file_fingerprint(video), "duration_s": 9.0}
    stop = threading.Event()
    stop.set()
    decoded = []
    run = subprocess.run
    monkeypatch.setattr(presentation.subprocess, "run", lambda cmd, **k: (cmd[0] == "ffmpeg" and decoded.append(cmd)) or run(cmd, **k))
    doc = presentation.observe_media(video, source, intervals=[(1., 2.), (4., 5.)], cancelled=stop.is_set)
    assert decoded == [] and doc["samples"] == []

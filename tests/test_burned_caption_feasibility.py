import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from scripts import evaluate_burned_captions as study
from nvidia_transcribe.ninfer_messages_client import wire_body


def frame(y=None, pattern=0, glyphs=8):
    image = np.full((180, 320), 24, dtype=np.uint8)
    image[12:26, 285:310] = 230
    if y is not None:
        for index in range(glyphs):
            x = 89 + (8-glyphs)*17//2 + index * 17
            image[y:y+16, x:x+2] = 235
            image[y:y+16, x+10:x+12] = 235
            row = y + 2 + (pattern * 5 + index) % 12
            image[row:row+2, x:x+12] = 235
            if pattern & 1:
                image[y+1:y+15, x+4:x+8] = 235
            else:
                image[y+1:y+4, x:x+12] = 235
    return image


@pytest.mark.parametrize("y", [55, 150])
def test_detector_discovers_band_and_splits_equal_width_changes(y):
    samples = [frame(), frame(y), frame(y), frame(y, 1), frame(y, 1),
               frame(), frame(y), frame(y), frame()]
    band, segments = study.detect(iter(samples), duration=1.8)
    assert band[0] <= y < band[1]
    assert [(r["first_sample"], r["end_sample"]) for r, _ in segments] == [
        (1, 3), (3, 5), (6, 8)
    ]
    assert segments[0][0]["pixel_group"] == segments[2][0]["pixel_group"]
    assert segments[0][0]["pixel_group"] != segments[1][0]["pixel_group"]


def test_static_corner_mark_does_not_discover_a_band():
    assert study.detect((frame() for _ in range(12)), duration=2.4) == (None, [])


def test_short_caption_uses_recurring_band_before_its_first_wide_anchor():
    samples = [frame(150, glyphs=2), frame(150, glyphs=2), frame(),
               frame(150), frame(150), frame(), frame(150, 1), frame(150, 1),
               frame(), frame(150), frame(150), frame(), frame(85, glyphs=2),
               frame(85, glyphs=2)]
    _, segments = study.detect(iter(samples), duration=2.8)
    assert [(row["first_sample"], row["end_sample"]) for row, _ in segments] == [
        (0, 2), (3, 5), (6, 8), (9, 11)
    ]


def test_short_shapes_alone_cannot_establish_a_recurring_band():
    samples = [frame(150, glyphs=2), frame(150, glyphs=2), frame(),
               frame(150, 1, glyphs=2), frame(150, 1, glyphs=2), frame(),
               frame(150, glyphs=2), frame(150, glyphs=2)]
    assert study.detect(iter(samples), duration=1.6) == (None, [])


def test_readings_are_bound_to_one_row_and_checked_against_pixels():
    rows = [{"id": "r1", "glyph_range": [2, 4], "pixel_group": "same"},
            {"id": "r2", "glyph_range": [2, 4], "pixel_group": "same"},
            {"id": "r3", "glyph_range": [2, 4], "pixel_group": "other"}]
    result = study.admit_readings(rows, [
        {"id": "r1", "text": "一二", "kind": "dialogue", "language": "zh"},
        {"id": "r2", "text": "二三", "kind": "dialogue", "language": "zh"},
        {"id": "r3", "text": "一二三四五", "kind": "dialogue", "language": "zh"},
        {"id": "not-in-sheet", "text": "一二", "kind": "dialogue", "language": "zh"},
    ], "zh")
    assert result == {"r1": {"text": "一二", "status": "repeat_conflict"},
                      "r2": {"text": "二三", "status": "repeat_conflict"},
                      "r3": {"text": "一二三四五", "status": "glyph_count_conflict"}}


def test_score_counts_merged_variant_and_a_missed_caption():
    reference = [{"start_s": 0, "end_s": 1, "text": "甲乙", "kind": "dialogue"},
                 {"start_s": 1, "end_s": 2, "text": "丙丁", "kind": "dialogue"},
                 {"start_s": 3, "end_s": 4, "text": "戊己", "kind": "dialogue"}]
    rows = [{"id": "r1", "start_s": 0, "end_s": 2}]
    score = study.score(reference, rows, {"r1": {"status": "admitted", "text": "甲乙丙丁"}})
    assert score["found"] == 1
    assert score["reference_count"] == 3
    assert score["coverage_edit_errors"] == 6
    assert score["merged"] == 1


@pytest.mark.parametrize(("start", "pattern", "literal", "status", "joined"), [
    (2, 0, "甲乙", "admitted", True),
    (3, 0, "甲乙", "admitted", False),
    (2, 1, "甲乙", "admitted", False),
    (2, 0, "甲丙", "admitted", False),
    (2, 0, "甲乙", "not_source_dialogue", False),
])
def test_consolidate_requires_touching_admitted_literals_and_corroborating_pixels(
        tmp_path, start, pattern, literal, status, joined):
    rows = []
    for i, (first, shape) in enumerate(((0, 0), (start, pattern)), 1):
        image = frame(60, shape)
        _, png = cv2.imencode(".png", image[56:80, 85:224])
        data = png.tobytes()
        name = f"r{i}"
        (tmp_path / f"{name}.png").write_bytes(data)
        rows.append({"id": name, "first_sample": first, "end_sample": first+2,
                     "start_s": first/5, "end_s": (first+2)/5, "box": [89, 60, 220, 76],
                     "crop_sha256": study.digest(data)})
    admissions = {"r1": {"status": "admitted", "text": "甲乙"},
                  "r2": {"status": status, "text": literal}}
    consolidated = study.consolidate_rows(rows, admissions, tmp_path)
    if joined:
        assert [(r["id"], r["start_s"], r["end_s"], r["merged_row_ids"]) for r in consolidated] == [
            ("r1", 0, .8, ["r1", "r2"])]
    else:
        assert consolidated == rows
    assert rows[0]["end_s"] == .4


def test_terminal_reading_must_be_complete_and_bind_to_requested_ids():
    rows = [{"id": "r1"}, {"id": "r2"}]
    content = {"rows": [{"id": "r1", "text": "甲乙", "kind": "dialogue", "language": "zh"},
                        {"id": "r1", "text": "丙丁", "kind": "dialogue", "language": "zh"},
                        {"id": "r2", "text": "戊己", "kind": "dialogue", "language": "zh"}]}
    choice = {"finish_reason": "stop", "message": {"content": json.dumps(content)}}
    assert study.decode_readings({"choices": [choice]}, rows) == [content["rows"][2]]
    choice["finish_reason"] = "length"
    assert study.decode_readings({"choices": [choice]}, rows) == []


def test_extract_cli_keeps_media_relative_samples_and_bound_crops(tmp_path):
    source = tmp_path / "fixture.mkv"
    frames = [frame(), frame(150), frame(150), frame(150, 1), frame(150, 1),
              frame(), frame(150), frame(150), frame()]
    subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pixel_format", "gray",
                    "-video_size", "320x180", "-framerate", "5", "-i", "-",
                    "-c:v", "ffv1", str(source)], input=b"".join(f.tobytes() for f in frames),
                   check=True, timeout=15)
    output = tmp_path / "extract"
    subprocess.run([sys.executable, "-m", "scripts.evaluate_burned_captions",
                    "extract", str(source), str(output)], cwd=Path(study.__file__).parents[1],
                   check=True, timeout=15)
    result = json.loads((output / "extraction.json").read_text())
    assert result["media_sha256"] == study.digest(source.read_bytes())
    assert [(row["start_s"], row["end_s"]) for row in result["rows"]] == [
        (.2, .6), (.6, 1), (1.2, 1.6)
    ]
    sheet = study.make_sheet(result["rows"], output)
    assert cv2.imdecode(np.frombuffer(sheet, dtype=np.uint8), cv2.IMREAD_GRAYSCALE).shape == (288, 960)
    request = study.sheet_request(result["rows"], sheet, "zh")
    body, images = wire_body(request["messages"], request["max_tokens"], request["thinking_budget"],
                             None, request["response_format"], request["temperature"])
    assert body["thinking"] == {"type": "disabled"}
    assert len(images) == 1
    (output / "r00001.png").write_bytes(b"replaced")
    with pytest.raises(ValueError, match="Crop content differs"):
        study.make_sheet(result["rows"], output)


def test_report_keeps_recall_targets_advisory_and_incomplete_arms_ineligible(tmp_path):
    def write(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value))
        return path

    case = write("case.json", {})
    extraction = write("extraction.json", {})
    reference = [
        {"start_s": i, "end_s": i+.8, "text": "字", "kind": "dialogue"}
        for i in range(16)
    ]
    rows = [{**item, "id": str(i), "first_sample": 5*i, "end_sample": 5*i+4}
            for i, item in enumerate(reference)]
    extracted = {"code_sha256": "fixture", "wall_s": 1, "duration_s": 20, "rows": rows}
    binding = {"case_sha256": study.digest(case.read_bytes()),
               "extraction_sha256": study.digest(extraction.read_bytes()),
               "code_sha256": "fixture"}
    record = {"execution_identity": None, "logical_requests": 2,
              "verified_physical_requests": 2, "usage": {}, "total_wall_s": 4,
              "reading_wall_s": 3, "admission": {
                  str(i): {"text": "字", "status": "admitted"} for i in range(15)
              }}
    complete = write("complete.json", {**record, "outcome": "completed",
                     "binding": {**binding, "pack_size": 8}})
    incomplete = write("incomplete.json", {**record, "outcome": "wall_budget_exhausted",
                       "binding": {**binding, "pack_size": 16}})
    args = SimpleNamespace(case=case, extraction=extraction, arms=[complete, incomplete],
                           output=tmp_path / "report.json")
    study.report(args, {"reference_path": write("reference.json", reference),
                        "cohort": "engineering"}, extracted)
    arms = json.loads(args.output.read_text())["arms"]
    assert arms["8"]["metrics"]["admitted_matches"] == 15
    assert arms["8"]["recall_targets"] == {"detection": True, "admitted": False}
    assert arms["8"]["meets_required_checks"] is True
    assert arms["16"]["meets_required_checks"] is False

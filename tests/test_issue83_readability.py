"""Issue #83: deterministic meaning-preserving composition and physical delivery."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

from nvidia_transcribe import delivery_validation, presentation, subtitles
from scripts.evaluate_display_schedule import composition_metrics, events, main, metrics


def test_weak_phrase_boundary_preference():
    text = "She gave the package to him."
    lines = subtitles.wrap_subtitle_lines(text, max_chars=20)
    assert lines == ["She gave the package", "to him."]
    assert " ".join(lines) == text


def test_weak_break_remains_available_when_unavoidable():
    text = "The extraordinarilylongword"
    lines = subtitles.wrap_subtitle_lines(text, max_chars=10)
    assert " ".join(lines) == text


def test_pressure_balanced_dwell_only_when_it_improves_warning_peak():
    cfg = subtitles.SubtitleConfig()
    chunks = ["x" * 70, "y" * 10]
    span = 4.4
    old = [1.2 + (span-2.4)*w/80 for w in (70, 10)]
    assert 70/old[0] > cfg.target_cps+4
    new = subtitles._allocate_passage_dwell(chunks, span, cfg)
    assert new == pytest.approx([3.2, 1.2])
    assert sum(new) == pytest.approx(span)
    assert max(len(ch)/d for ch, d in zip(chunks, new)) <= cfg.target_cps+4
    span = 6.
    old = [1.2 + (span-2.4)*w/80 for w in (70, 10)]
    assert subtitles._allocate_passage_dwell(chunks, span, cfg) == old


@pytest.mark.parametrize("span", [.08, 1.2, 2.4, 3.5, 4.4, 7., 13., 15.])
def test_dwell_conservation_and_explicit_infeasibility(span):
    cfg = subtitles.SubtitleConfig()
    chunks = ["x"*70, "y"*10]
    actual = subtitles._allocate_passage_dwell(chunks, span, cfg)
    assert all(d > 0 for d in actual)
    assert sum(actual) == pytest.approx(span)
    if span <= 13.:
        assert min(actual) >= min(1.2, span/2)-1e-9
        assert max(actual) <= 6.5+1e-9


def test_physical_delivery_conserves_selected_meaning_and_concurrency(tmp_path):
    rows = [
        {"id":"a", "speaker_id":"A", "source_start":1., "source_end":5.4,
         "translated_text":"If the guard does not arrive, we must protect the child and wait for the signal. Do not leave."},
        {"id":"b", "speaker_id":"B", "source_start":2., "source_end":2.6,
         "translated_text":"Two guards!"},
        {"id":"c", "speaker_id":"C", "source_start":5.4, "source_end":6.,
         "translated_text":"She gave the package to him."},
        {"id":"d", "speaker_id":"C", "source_start":7., "source_end":8.,
         "translated_text":"We do not know who opened the door."},
    ]
    contract = {"source":{"duration_s":9.}, "utterances":rows}
    original = deepcopy(contract)
    cfg = subtitles.SubtitleConfig(ass_layout="standard")
    result = subtitles.render_subtitles(contract, output_dir=tmp_path, episode_stem="pressure", config=cfg)
    assert contract == original
    files = {fmt:Path(path).read_bytes() for fmt,path in result["outputs"].items()}
    inventory = delivery_validation.render_inventory(
        contract, {"files":result["outputs"], "subtitles":result["stats"],
                   "cue_lineage":result["cue_lineage"], "srt_cue_lineage":result["srt_cue_lineage"]}, files)
    for fmt, report in inventory["formats"].items():
        assert report["state"] == "physical_events_reconciled"
        assert report["dispositions"].get("overflow",0) == 0
        assert report["dispositions"].get("unrenderable",0) == 0
        shown = report["lineage"]
        assert {r["occurrence_id"] for r in shown} == {"a","b","c","d"}
        assert all(r["actual_event_interval"] == next([row["source_start"],row["source_end"]]
                   for row in rows if row["id"] == r["occurrence_id"]) for r in shown)
        path = Path(result["outputs"][fmt])
        diagnostic = composition_metrics(path, fmt, shown, contract, cfg)
        assert diagnostic["overlap_pairs"]["concurrent_source"]["pairs"] >= 1
        assert diagnostic["overlap_pairs"]["same_owner"]["pairs"] == 0
        assert set(diagnostic["owners"]) == {"a","b","c","d"}
        actual = metrics(events(path, fmt), fmt, cfg.target_cps)
        assert actual["invalid_duration"] == 0 and actual["chronological"]
        assert actual["cps_distribution"]["p95"] is not None


def test_impossible_reading_pressure_remains_reported():
    text = "This conditional obligation cannot be abandoned."
    cfg = subtitles.SubtitleConfig()
    rows = [{"id":"a","speaker_id":"A","source_start":1.,"source_end":1.1,"translated_text":text},
            {"id":"b","speaker_id":"B","source_start":1.2,"source_end":1.4,"translated_text":"Wait."}]
    shown, overflow, unavailable = subtitles.assign_subtitle_lanes(
        subtitles.build_display_cues(rows, config=cfg), allow_sequential_stacking=False)
    assert not overflow and not unavailable
    assert shown[0].text == text
    assert shown[0].end == shown[1].start
    assert any(c.startswith("high_reading_speed:") for c in shown[0].conflicts)


def test_display_evaluator_reconciles_positioned_ass(tmp_path, monkeypatch):
    contract = tmp_path / "contract.json"
    contract.write_text(json.dumps({
        "source": {"duration_s": 3.0},
        "utterances": [{
            "id": "speaker-line", "speaker_id": "A", "source_start": 0.5,
            "source_end": 2.0, "translated_text": "Wait here.",
        }],
    }))
    config = tmp_path / "config.json"
    config.write_text('{"ass_layout": "auto"}')
    output = tmp_path / "evaluation"
    repo = Path(__file__).resolve().parents[1]
    # Supply fixed pixel bounds so this regression also runs without libass.
    monkeypatch.setattr(presentation, "measure_blocks", lambda cues, cfg: (
        {cue.display_order: (-40, -20, 40, 20) for cue in cues}, 1,
    ))
    monkeypatch.setattr(sys, "argv", [
        "evaluate_display_schedule", "--repo", str(repo), "--contract", str(contract),
        "--config", str(config), "--output", str(output),
    ])

    main()

    result = json.loads((output / "metrics.json").read_bytes())
    assert result["physical_reconciliation"] == {
        "srt": "physical_events_reconciled", "ass": "physical_events_reconciled",
    }
    lineage = json.loads((output / "private-lineage.json").read_bytes())
    assert lineage["ass"][0]["ass_position"] is not None

"""Burned-in target-language subtitles never reach model-facing review payloads."""
import json

from test_recording_review import row, Model, run, visual_fixture, FixtureVision, config

from nvidia_transcribe.caption_context import CAPTION_QUESTION, withhold_target_text


def test_projection_drops_only_target_language_text():
    obs = {"visible_text": [{"language": "zh", "literal_text": "甲"}, {"language": "en-US", "literal_text": "A"},
                            {"language": "ja", "literal_text": "看板"}]}
    out = withhold_target_text(obs, "en")
    assert [v["literal_text"] for v in out["visible_text"]] == ["甲", "看板"]
    assert "withheld" not in json.dumps(out)  # no count or marker reaches the model
    assert len(obs["visible_text"]) == 3  # private receipt untouched
    assert withhold_target_text({"visible_text": [{"language": "zh", "literal_text": "甲"}]}, "en") == \
        {"visible_text": [{"language": "zh", "literal_text": "甲"}]}


def test_burned_in_english_is_withheld_from_proposal_and_comparison(tmp_path, monkeypatch):
    rows = [row(0, "我终于冲破宿命的棋局。", "I finally broke the chess game of fate.", start=1, end=3)]
    vision = FixtureVision({"observations": [], "visible_text": [
        {"frame_ids": ["frame-1"], "literal_text": "当我终于冲破宿命的棋局", "text_kind": "dialogue_caption",
         "language": "zh", "uncertainty": ""},
        {"frame_ids": ["frame-1"], "literal_text": "Now that I've finally escaped fate's game",
         "text_kind": "dialogue_caption", "language": "en", "uncertainty": ""}]})
    def propose(t, p):
        if "supplementary_observations" in p:
            return {"corrected_text": "Now I've broken free of fate's game."}
        return {"corrected_text": "Draft.", "evidence_request": {"kind": "visual", "reference_id": t["utterance_id"],
                "question": CAPTION_QUESTION, "focus": "caption", "reason": "Check caption."}}
    model = Model(propose)
    cp = tmp_path / "cp.json"
    out, report = run(rows, model, evidence_provider=visual_fixture(tmp_path, monkeypatch, rows, vision), checkpoint_path=cp)
    assert report["status"] == "completed"
    model_facing = [c for c in model.calls if "supplementary_observations" in c]
    assert len(model_facing) == 2  # evidence proposal and comparison
    for payload in model_facing:
        text = json.dumps(payload, ensure_ascii=False)
        assert "escaped fate" not in text and "当我终于冲破宿命的棋局" in text
        assert "withheld" not in text
    # The private receipt keeps every reading.
    assert {v["language"] for v in out[0]["translation_review_evidence"]["visible_text"]} == {"zh", "en"}
    again, resumed = run(rows, Model(lambda *_: __import__("pytest").fail("unexpected model call")),
                         evidence_provider=visual_fixture(tmp_path, monkeypatch, rows, FixtureVision(error=AssertionError("reacquired"))),
                         checkpoint_path=cp)
    assert again == out and resumed["api_calls"] == 0


def test_mixed_and_mislabelled_readings_keep_only_source_lines_and_quotes_are_redacted():
    obs = {"observations": [{"description": "Two-line block: 'Now that I've finally escaped fate's game' above Chinese.",
                             "interpretation": "", "uncertainty": "the second clause, fate's game, is small"}],
           "visible_text": [
               {"language": "en+zh", "literal_text": "And now,\n再到今天", "text_kind": "dialogue_caption"},
               {"language": "en", "literal_text": "Sutra of\n轮回", "text_kind": "dialogue_caption"},
               {"language": "en, zh", "literal_text": "Now that I've finally escaped fate's game\n当我终于冲破宿命的棋局",
                "text_kind": "dialogue_caption"},
               {"language": "zh", "literal_text": "通天", "text_kind": "other_text"}]}
    out = withhold_target_text(obs, "en")
    assert [(v["language"], v["literal_text"]) for v in out["visible_text"]] == [
        ("zh", "再到今天"), ("unknown", "轮回"), ("zh", "当我终于冲破宿命的棋局"), ("zh", "通天")]
    text = json.dumps(out, ensure_ascii=False)
    for english in ("And now", "Sutra of", "escaped fate", "fate's game"):
        assert english.lower() not in text.lower()
    assert "withheld" not in text and "English" not in text
    assert obs["visible_text"][0]["literal_text"] == "And now,\n再到今天"  # receipt untouched


def test_no_model_request_carries_burned_in_english_across_batches(tmp_path, monkeypatch):
    rows = [row(i, f"第{i}句。", f"Line {i}.", start=1 + 3*i, end=2 + 3*i) for i in range(2)]
    vision = FixtureVision({"observations": [{"category": "participants", "frame_ids": ["frame-1"],
            "description": "Caption block reads 'Now that I've finally escaped fate's game'.",
            "interpretation": "", "uncertainty": ""}],
        "visible_text": [{"frame_ids": ["frame-1"], "literal_text": "Now that I've finally escaped fate's game\n当我终于冲破宿命的棋局",
                          "text_kind": "dialogue_caption", "language": "en+zh", "uncertainty": ""}]})
    def propose(t, p):
        if "supplementary_observations" in p:
            return {"corrected_text": "Revised."}
        return {"corrected_text": "Draft.", "evidence_request": {"kind": "visual", "reference_id": t["utterance_id"],
                "question": "What is visible?", "focus": "scene", "reason": "Check scene."}}
    model = Model(propose)
    out, report = run(rows, model, cfg=config(batch_size=1),
                      evidence_provider=visual_fixture(tmp_path, monkeypatch, rows, vision))
    assert report["status"] == "completed" and len(model.calls) >= 5
    for payload in model.calls:
        assert "escaped fate" not in json.dumps(payload, ensure_ascii=False)
    assert any(p.get("advisory_scene_observations") for p in model.calls)  # second batch sees the scene ledger
    assert "escaped fate" in json.dumps(out[0]["translation_review_evidence"], ensure_ascii=False)


def test_sentences_describing_target_language_writing_are_removed():
    obs = {"observations": [{"description": "Two figures stand on a cliff. An upper line in English sits above a "
                             "Chinese line. Lightning flashes behind them.", "interpretation": "",
                             "uncertainty": "Upper line in Latin script is small."}], "visible_text": []}
    out = withhold_target_text(obs, "en")
    assert out["observations"][0]["description"] == "Two figures stand on a cliff. Lightning flashes behind them."
    assert out["observations"][0]["uncertainty"] == ""
    untouched = {"observations": [{"description": "Two figures stand on a cliff.", "interpretation": "",
                                   "uncertainty": ""}], "visible_text": []}
    assert withhold_target_text(untouched, "en") is untouched

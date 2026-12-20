"""Burned-in target-language subtitles never reach model-facing review payloads."""
import json

from test_recording_review import row, Model, run, visual_fixture, FixtureVision

from nvidia_transcribe.caption_context import CAPTION_QUESTION, withhold_target_text


def test_projection_drops_only_target_language_text():
    obs = {"visible_text": [{"language": "zh", "literal_text": "甲"}, {"language": "en-US", "literal_text": "A"},
                            {"language": "ja", "literal_text": "看板"}]}
    out = withhold_target_text(obs, "en")
    assert [v["literal_text"] for v in out["visible_text"]] == ["甲", "看板"]
    assert out["withheld_target_language_text"] == 1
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
        assert all(ob.get("withheld_target_language_text") == 1 for ob in payload["supplementary_observations"]
                   if ob.get("status") == "observed")
    # The private receipt keeps every reading.
    assert {v["language"] for v in out[0]["translation_review_evidence"]["visible_text"]} == {"zh", "en"}
    again, resumed = run(rows, Model(lambda *_: __import__("pytest").fail("unexpected model call")),
                         evidence_provider=visual_fixture(tmp_path, monkeypatch, rows, FixtureVision(error=AssertionError("reacquired"))),
                         checkpoint_path=cp)
    assert again == out and resumed["api_calls"] == 0

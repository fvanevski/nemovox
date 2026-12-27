from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from nvidia_transcribe import picture_cards, sign_delivery
from nvidia_transcribe.ninfer_messages_client import RequestNotSent
from nvidia_transcribe.subtitles import SubtitleConfig


def test_to_sign_record_filters_credits_uncertain_merges_shots_and_dedups_source_track() -> None:
    raw = [
        # Vertical name with title seal seen across two shots -> merged into 1 sign
        {
            "start": 100.0, "end": 102.0, "frames": [100.5, 101.5],
            "is_story_card": True, "agrees_across_frames": True,
            "text": "高阳将军\n顾剑棠", "card_class": "character_name",
            "lettering_style": "vertical", "region": "left",
        },
        {
            "start": 102.5, "end": 104.5, "frames": [103.0, 104.0],
            "is_story_card": True, "agrees_across_frames": True,
            "text": "高阳将军\n顾剑棠", "card_class": "character_name",
            "lettering_style": "vertical", "region": "left",
        },
        # Opening staff credits beside story cards -> filtered out, never delivered
        {
            "start": 136.0, "end": 138.0, "frames": [136.5, 137.5],
            "is_story_card": True, "agrees_across_frames": True,
            "text": "分镜导演组\n刘晨 张激华", "card_class": "in_world_sign",
            "lettering_style": "brush_lettering", "region": "left",
        },
        # Uncertain reading (frames disagree) -> recorded in uncertain_cards, NOT delivered
        {
            "start": 200.0, "end": 202.0, "frames": [200.5, 201.5],
            "is_story_card": True, "agrees_across_frames": False,
            "text": "模糊字迹", "card_class": "place",
            "lettering_style": "brush_lettering", "region": "right",
        },
        # Time jump card during dialogue -> confirmed & delivered with class=time_jump
        {
            "start": 736.0, "end": 738.5, "frames": [736.6, 737.9],
            "is_story_card": True, "agrees_across_frames": True,
            "text": "三年后", "card_class": "time_jump",
            "lettering_style": "brush_lettering", "region": "center",
        },
        # Card already supplied by admitted source track -> deduplicated, not added twice
        {
            "start": 490.0, "end": 492.0, "frames": [490.5, 491.5],
            "is_story_card": True, "agrees_across_frames": True,
            "text": "乐四", "card_class": "character_name",
            "lettering_style": "vertical", "region": "center",
        },
    ]
    existing = [{"cue_id": "cue-00134", "start": 490.02, "end": 492.14, "text": "乐四"}]

    rec = picture_cards.to_sign_record(raw, existing_signs=existing)
    assert len(rec["signs"]) == 2
    assert rec["deduplicated_against_source_track"] == 1
    assert len(rec["uncertain_cards"]) == 1
    assert len(rec["filtered_cards"]) == 1

    # Merged vertical card spans 100.0..104.5 with all 4 frames and top alignment
    s0 = rec["signs"][0]
    assert s0["start"] == 100.0
    assert s0["end"] == 104.5
    assert len(s0["frames"]) == 4
    assert s0["origin"] == "picture_card"
    assert s0["lettering_style"] == "vertical"
    assert s0["position"] == {"alignment": 8}

    # Time jump card preserved with class='time_jump'
    s1 = rec["signs"][1]
    assert s1["class"] == "time_jump"
    assert s1["text"] == "三年后"

    # Name terms extracted for dialogue spelling support
    names = picture_cards.card_name_terms(rec)
    assert "高阳将军" in names
    assert "顾剑棠" in names

    # V3: supplementary visual-card admission disposition is explicitly recorded and deferred.
    disp = rec["supplementary_card_disposition"]
    assert disp["policy"] == picture_cards.SUPPLEMENTARY_CARD_POLICY
    assert disp["evaluated_class"] == "silent_commentary_and_art_direction"
    assert disp["disposition"] == "deferred"
    assert disp["automatic_admission"] is False
    assert "title" in disp["protected_classes"]
    assert "lyric_graphics" in disp["excluded_confounders"]


def test_supplementary_card_feasibility_measures_confounders_and_defers() -> None:
    captions = [
        {"id": "c1", "segment_kind": "dialogue_caption", "start_s": 10.0, "end_s": 12.0, "classification_reasons": []},
        {"id": "c2", "segment_kind": "other", "start_s": 60.0, "end_s": 63.0, "classification_reasons": ["unclassified_non_dialogue"]},
        {"id": "c3", "segment_kind": "other", "start_s": 200.0, "end_s": 200.4, "classification_reasons": ["script_mismatch"]},
    ]
    summary = picture_cards.evaluate_supplementary_card_feasibility(
        captions,
        sung_passages=[[50.0, 120.0]],
        picture_cards_record={"signs": [{"cue_id": "pcard-0001"}], "uncertain_cards": [{}, {}], "filtered_cards": []},
    )
    assert summary["disposition"] == "deferred"
    assert summary["automatic_admission"] is False
    assert summary["measurements"] == {
        "reader_other_count": 2,
        "reader_other_in_sung_passages": 1,
        "reader_other_short_noise": 1,
        "reader_other_script_mismatch": 1,
        "confirmed_story_cards": 1,
        "uncertain_story_cards": 2,
        "filtered_story_cards": 0,
    }
    # Handles sung_passages=None (activity unavailable) and does not alias global lists.
    summary_none = picture_cards.evaluate_supplementary_card_feasibility(captions, sung_passages=None)
    assert summary_none["measurements"]["reader_other_in_sung_passages"] == 0
    summary_none["protected_classes"].append("mutated")
    assert "mutated" not in picture_cards.SUPPLEMENTARY_CARD_DISPOSITION["protected_classes"]


def test_sign_delivery_prioritizes_time_jump_and_place_when_space_is_short(monkeypatch) -> None:
    # Two simultaneous signs competing for the exact same tight vertical space:
    # name_caption listed first, time_jump listed second -> time_jump must win!
    cfg = SubtitleConfig(play_res=(1280, 720))
    signs = [
        {"cue_id": "pcard-0001", "start": 10.0, "end": 12.0, "class": "name_caption", "english": "General Gu"},
        {"cue_id": "pcard-0002", "start": 10.0, "end": 12.0, "class": "time_jump", "english": "Three Years Later"},
    ]

    # Fake libass measurement: each sign is 100px tall, and only 120px of free vertical space exists
    monkeypatch.setattr(
        "nvidia_transcribe.presentation.measure_blocks",
        lambda cues, c: ({cue.display_order: (0, 0, 200, 100) for cue in cues}, "stub"),
    )
    monkeypatch.setattr(
        "nvidia_transcribe.presentation._regions",
        lambda cfg, obs, s, e, floor=None: ([(10, 130)], None),
    )
    withheld: list[dict] = []
    placed = sign_delivery._place_ass(signs, cfg, None, [], 20.0, withheld)
    placed_ids = [r["cue_id"] for r in placed]
    assert placed_ids == ["pcard-0002"]
    assert any(w["cue_id"] == "pcard-0001" and w["reason"] == "no_free_region" for w in withheld)


@pytest.mark.parametrize("refused_call", [1, 2])
def test_a_request_that_was_never_sent_stops_the_scan(tmp_path, monkeypatch, refused_call):
    calls = []
    class Client:
        def complete(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == refused_call:
                raise RequestNotSent("refused")
            hits = [{"cell": 1, "card_class": "time_jump", "text": "三年后"}]
            return {"choices": [{"message": {"content": json.dumps({"hits": hits})}}]}
    media = tmp_path / "ep.mkv"
    media.write_bytes(b"x")
    jpg = cv2.imencode(".jpg", np.zeros((90, 160, 3), np.uint8))[1].tobytes()
    monkeypatch.setattr(picture_cards, "_has_video_stream", lambda m: True)
    monkeypatch.setattr(picture_cards, "_sample_frames", lambda *a, **k: [(0.0, media)])
    monkeypatch.setattr(picture_cards, "_contact_sheet", lambda batch: jpg)
    monkeypatch.setattr(picture_cards.subprocess, "run", lambda cmd, **k: Path(cmd[-1]).write_bytes(jpg))
    with pytest.raises(RequestNotSent):
        picture_cards.scan_picture_cards(media, client=Client(), output_dir=tmp_path)
    assert len(calls) == refused_call


def test_each_card_is_checked_on_its_own_frames(tmp_path, monkeypatch):
    """Five candidates, one of them with an unreadable frame, then a resume."""
    import base64
    jpeg = b"\xff\xd8\xff\xe0"
    frames = [(float(t), tmp_path / "x.jpg") for t in range(0, 90, 2)]
    media = tmp_path / "ep.mkv"
    media.write_bytes(b"x")
    monkeypatch.setattr(picture_cards, "_has_video_stream", lambda m: True)
    monkeypatch.setattr(picture_cards, "_sample_frames", lambda *a, **k: frames)
    monkeypatch.setattr(picture_cards, "_contact_sheet", lambda batch: jpeg + str(batch[0][0]).encode())
    read = []
    def stills(path, moments):
        read.append([t for t, _ in moments])
        return [None if len(read) == 1 and t == moments[2][0] else jpeg + f"{t:.2f}".encode() for t, _ in moments]
    monkeypatch.setattr(picture_cards, "still_jpegs", stills)
    asked = []
    class Client:
        def complete(self, *, messages, **kwargs):
            images = [base64.b64decode(b["source"]["data"])[4:].decode()
                      for b in messages[1]["content"] if b["type"] == "image"]
            if len(images) == 1:
                body = {"hits": [{"cell": 5, "card_class": "time_jump", "text": f"card {images[0]}"}]}
            else:
                asked.append([float(x) for x in images])
                body = {"is_story_card": True, "agrees_across_frames": True, "card_class": "time_jump",
                        "text": f"card {images[0]}"}
            return {"choices": [{"message": {"content": json.dumps(body)}}]}
    run = lambda: picture_cards.scan_picture_cards(media, client=Client(), output_dir=tmp_path / "o")
    run()
    assert len(read[0]) == 10 and len(asked) == 4
    done = json.loads((tmp_path / "o" / picture_cards.CHECKPOINT_NAME).read_text())["verifications"]
    # The unreadable candidate is skipped; no other candidate shifts onto its frames.
    assert sorted(done) == ["0", "2", "3", "4"]
    assert all(done[k]["card"]["frames"] == read[0][2 * int(k):2 * int(k) + 2] for k in done)
    assert asked == [done[k]["card"]["frames"] for k in sorted(done)]
    asked.clear()
    run()
    assert read[1] == read[0][2:4] and asked == [read[1]]

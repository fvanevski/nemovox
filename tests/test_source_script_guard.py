from __future__ import annotations

import json
from pathlib import Path

import pytest

from nvidia_transcribe import corrective_realization, sign_translation, term_consistency
from nvidia_transcribe.source_script import has_source_script, least_harmful, source_script_count
from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances


def test_source_script_helpers_cover_sound_words_names_and_least_harmful() -> None:
    assert has_source_script("Charge! 咔咔!")
    assert has_source_script("General 徐骁 arrived.")
    assert has_source_script("カタカナ test")
    assert not has_source_script("General Xu Xiao arrived.")
    assert source_script_count("咔咔 charge 徐骁") == 4

    # Never strips characters silently; picks fewer source-script chars
    choice, text = least_harmful("General 徐骁 says 咔咔", "General 徐骁 charges forward")
    assert choice == "proposal"
    assert text == "General 徐骁 charges forward"
    assert "徐骁" in text

    # Tie preserves original
    choice2, text2 = least_harmful("Hey 徐骁", "Hi 徐骁")
    assert choice2 == "original"
    assert text2 == "Hey 徐骁"


def test_term_consistency_rejects_source_script_in_preferred_and_revisions() -> None:
    window = {
        "lines": [
            {"id": "u1", "source": "徐骁来了", "english": "Xu Xiao is here.", "editable": True},
            {"id": "u2", "source": "徐骁走了", "english": "General Xu left.", "editable": True},
        ]
    }
    # Preferred rendering in source script -> rejected at group level
    edits, disp = term_consistency.admit(window, [{
        "source_term": "徐骁",
        "preferred": "徐骁",
        "sense": "name",
        "revisions": [{"id": "u2", "english": "徐骁 left."}],
    }])
    assert edits == []
    assert disp[0]["status"] == "source_script_left"

    # Revision containing source-script sound word or name -> rejected at line level
    edits2, disp2 = term_consistency.admit(window, [{
        "source_term": "徐骁",
        "preferred": "Xu Xiao",
        "sense": "name",
        "revisions": [{"id": "u2", "english": "Xu Xiao 咔咔 left."}],
    }])
    assert edits2 == []
    assert disp2[0]["rejected"] == [{"id": "u2", "reason": "source_script_left"}]


def test_sign_translation_uses_shared_check_and_flags_unresolved_mt_draft(tmp_path: Path) -> None:
    record = {
        "schema": "nemovox-source-track-signs/v1",
        "signs": [{
            "cue_id": "c1",
            "start": 1.0,
            "end": 3.0,
            "class": "name_caption",
            "text": "徐骁",
            "lines": ["徐骁"],
            "position": "bottom",
            "signals": {"characters": 2},
        }],
    }
    # MT draft still contains untranslated Han name; review is off (client=None)
    translations = {
        "sign-c1-0": {"adapter": "stub", "mt_receipt_sha256": "0" * 64, "text": "General 徐骁"},
    }
    from nvidia_transcribe.refinement import GlossaryConfig
    out = sign_translation.finish(
        record,
        translations,
        contract={"utterances": []},
        glossary=GlossaryConfig(),
        client=None,
        checkpoint=tmp_path / "sign.ckpt.json",
        resume=False,
    )
    entry = out["signs"][0]
    assert entry["english"] == "General 徐骁"  # not silently stripped
    assert entry["source_script_unresolved"] is True


def test_corrective_realization_parse_repair_rejects_bare_source_script() -> None:
    payload = {
        "allocation_keys": {"r01": "u1"},
        "ordered_passage": [{
            "key": "o1",
            "constituents": [{"utterance_id": "u1", "source_text": "徐骁来了", "machine_translation": "General 徐骁 is here."}],
        }],
    }
    native, writing = corrective_realization._support_inventory(payload)
    payload["owned_source_binding"] = native
    payload["writing_references"] = writing
    resp = {
        "choices": [{
            "finish_reason": "stop",
            "message": {"content": json.dumps({"result": {"allocation": {"r01": "General 徐骁 is here."}}})},
        }]
    }
    with pytest.raises(ValueError, match="Source-script"):
        corrective_realization._parse_repair(resp, payload)


class _TwoStepReviewClient:
    """Stub client for non-native (cached/simple) review_translated_utterances path."""

    def __init__(self, proposal_items: list[dict], comp_items: list[dict]) -> None:
        self._responses = [
            {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"reviews": proposal_items})}}]},
            {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"decisions": comp_items})}}]},
        ]
        self.calls = 0

    def complete(self, **kwargs):
        self.calls += 1
        return self._responses.pop(0)


def _row(uid: str, zh: str, mt: str, *, start: float = 1.0, spk: str = "S01") -> dict:
    return {
        "id": uid,
        "speaker_id": spk,
        "source_start": start,
        "source_end": start + 2.0,
        "source_text": zh,
        "translated_text": mt,
        "machine_translated_text": mt,
    }


def test_review_guard_rejects_source_script_proposal_falls_back_to_clean_and_reports_both(tmp_path: Path) -> None:
    # u1: clean MT, dirty proposal (sound word) -> preserve clean MT
    # u2: dirty MT (name in script), clean proposal, comparator picked original -> fall back to clean proposal
    # u3: both dirty (MT has 4 Han chars, proposal has 2 Han chars) -> deliver least harmful & report line
    # u4: clean MT & clean unchanged -> untouched
    rows = [
        _row("u1", "咔咔冲啊", "Charge forward!", start=10.0, spk="S01"),
        _row("u2", "徐骁来了", "General 徐骁 arrived.", start=20.0, spk="S02"),
        _row("u3", "徐骁咔咔冲", "General 徐骁 says 咔咔", start=30.0, spk="S03"),
        _row("u4", "你好", "Hello.", start=40.0, spk="S04"),
    ]
    proposals = [
        {"utterance_id": "u1", "corrected_text": "Charge 咔咔 forward!", "reason": "sound"},
        {"utterance_id": "u2", "corrected_text": "General Xu Xiao arrived.", "reason": "romanize name"},
        {"utterance_id": "u3", "corrected_text": "General 徐骁 charges!", "reason": "partial"},
        {"utterance_id": "u4", "corrected_text": "Hello.", "reason": "ok"},
    ]
    comps = [
        {"utterance_id": "u1", "choice": "proposal", "reason": "sound kept"},
        {"utterance_id": "u2", "choice": "original", "reason": "kept original"},
        {"utterance_id": "u3", "choice": "original", "reason": "kept original"},
    ]
    cfg = TranslationReviewConfig(profile="balanced", resource_fingerprint="text-one", context_mode="english")
    client = _TwoStepReviewClient(proposals, comps)
    ckpt = tmp_path / "review.ckpt.json"

    out, summary = review_translated_utterances(
        rows, source_language="zh", config=cfg, text_client=client, checkpoint_path=ckpt, resume=False
    )

    by_id = {r["id"]: r for r in out}
    # u1: clean MT preserved, dirty proposal rejected
    assert by_id["u1"]["translated_text"] == "Charge forward!"
    assert by_id["u1"]["translation_review_status"] == "review_rejected_source_script_preserved_machine_translation"
    # u2: dirty MT overridden by clean proposal fallback
    assert by_id["u2"]["translated_text"] == "General Xu Xiao arrived."
    assert by_id["u2"]["translation_review_status"] == "corrected"
    assert by_id["u2"]["translation_review_source_script_fallback"] == "proposal"
    # u3: both dirty -> least harmful proposal delivered (2 Han chars vs 4), NOT stripped, explicitly reported
    assert by_id["u3"]["translated_text"] == "General 徐骁 charges!"
    assert by_id["u3"]["translation_review_source_script_unresolved"] is True
    assert by_id["u3"]["translation_review_source_script_count"] == 2
    # u4: clean unchanged
    assert by_id["u4"]["translated_text"] == "Hello."
    assert "translation_review_source_script_unresolved" not in by_id["u4"]
    assert summary["source_script_rejections"] == 1
    assert summary["source_script_unresolved_ids"] == ["u3"]


def test_finished_clean_review_replays_identically_with_zero_extra_calls(tmp_path: Path) -> None:
    rows = [_row("u1", "你好", "Hello.", start=10.0, spk="S01"), _row("u2", "再见", "Goodbye.", start=20.0, spk="S02")]
    proposals = [
        {"utterance_id": "u1", "corrected_text": "Hello.", "reason": "ok"},
        {"utterance_id": "u2", "corrected_text": "Farewell.", "reason": "tone"},
    ]
    comps = [{"utterance_id": "u2", "choice": "proposal", "reason": "better"}]
    cfg = TranslationReviewConfig(profile="balanced", resource_fingerprint="text-one", context_mode="english")
    ckpt = tmp_path / "clean.ckpt.json"

    client1 = _TwoStepReviewClient(proposals, comps)
    out1, sum1 = review_translated_utterances(
        rows, source_language="zh", config=cfg, text_client=client1, checkpoint_path=ckpt, resume=False
    )
    assert "source_script_rejections" not in sum1
    assert "source_script_unresolved_ids" not in sum1

    # Replay from finished checkpoint makes 0 model calls and matches identically
    client2 = _TwoStepReviewClient([], [])
    out2, sum2 = review_translated_utterances(
        rows, source_language="zh", config=cfg, text_client=client2, checkpoint_path=ckpt, resume=True
    )
    assert client2.calls == 0
    assert [r["translated_text"] for r in out2] == [r["translated_text"] for r in out1]
    assert "source_script_rejections" not in sum2
    assert "source_script_unresolved_ids" not in sum2

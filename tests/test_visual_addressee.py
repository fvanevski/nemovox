from __future__ import annotations

import json
from pathlib import Path

import pytest

from nvidia_transcribe.ninfer_messages_client import VerifiedNativeError
from nvidia_transcribe.reasoning_uses import BUILT_IN, ReasoningUses
from nvidia_transcribe.resource_lifecycle import ResourceLifecycleError
from nvidia_transcribe.visual_addressee import (
    observe_visual_addressees,
    select_addressee_candidates,
)


def _utt(uid: str, zh: str, en: str = "", start: float = 10.0, end: float = 12.0, spk: str = "S01") -> dict:
    return {
        "id": uid,
        "speaker_id": spk,
        "source_start": start,
        "source_end": end,
        "source_text": zh,
        "translated_text": en,
    }


def test_select_addressee_candidates_triggers_and_excludes_plurals() -> None:
    utts = [
        _utt("u1", "今天天气真好", "The weather is nice today."),
        _utt("u2", "客人，有急信", "Sir, an urgent message."),
        _utt("u3", "我将拿脑袋跟诸位大人保证", "I guarantee to all of you lords."),
        _utt("u4", "多亏各位出手相救", "Thanks to everyone for saving me."),
        _utt("u5", "尤其是这位", "Especially this person."),
        _utt("u6", "你们快走吧", "You all leave now."),
        _utt("u7", "回大人", "Reporting, my lord."),
        _utt("u8", "大人", "Sir.", start=5.0, end=5.0),  # invalid zero-duration timing
    ]
    cands = select_addressee_candidates(utts, max_checks=12)
    ids = [c["utterance_id"] for c in cands]
    assert ids == ["u2", "u5", "u7"]
    assert cands[0]["trigger"] == "en_and_zh"
    assert cands[1]["trigger"] == "zh_honorific"
    assert cands[2]["trigger"] == "en_and_zh"


def test_select_addressee_candidates_respects_max_checks_and_priority() -> None:
    utts = [
        _utt("u1", "大师", "Master."),
        _utt("u2", "陛下", "Your Majesty."),
        _utt("u3", "客人，有急信", "Sir, an urgent message."),
        _utt("u4", "这位请进", "Please come in."),
    ]
    cands = select_addressee_candidates(utts, max_checks=2)
    ids = [c["utterance_id"] for c in cands]
    # u3 has en_and_zh + zh_high (priority 0); u1/u4 tie at priority 1, u1 comes earlier
    assert len(ids) == 2
    assert "u3" in ids


class _StubClient:
    def __init__(self, responses: list[dict | Exception], *, uses: ReasoningUses = BUILT_IN) -> None:
        self._responses = list(responses)
        self.reasoning_uses = uses
        self.execution_fingerprint = "stub-qwen4-fp"
        self.calls: list[dict] = []

    def for_use(self, name):
        assert name == "visual_addressee"
        return self

    def complete(self, **kwargs):
        self.calls.append(kwargs)
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return {
            "choices": [{"message": {"content": json.dumps(nxt)}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        }


def test_observe_visual_addressees_gate_abstention_checkpoint_and_masking(tmp_path: Path) -> None:
    utts = [
        _utt("u0", "前面一句", "Previous line.", start=1.0, end=2.0, spk="S02"),
        _utt("u1", "客人，有急信", "Sir, an urgent message.", start=10.0, end=12.0, spk="S01"),
        _utt("u2", "这位请留步", "Please wait.", start=20.0, end=22.0, spk="S01"),
        _utt("u3", "回大人", "Yes, sir.", start=30.0, end=32.0, spk="S03"),
    ]
    fake_media = tmp_path / "ep.mkv"
    fake_media.write_bytes(b"fake")
    ckpt = tmp_path / "visual-addressee.checkpoint.json"

    client = _StubClient([
        # u1: grounded female -> admitted
        {"visible_people_gender": "single_female", "is_single_addressee_visually_grounded": True, "addressee_gender": "female"},
        # u2: NOT grounded even though gender filled -> MUST abstain
        {"visible_people_gender": "multiple_mixed", "is_single_addressee_visually_grounded": False, "addressee_gender": "male"},
        # u3: transient error -> MUST fail soft without raising
        RuntimeError("transient error"),
    ])

    def fake_extract(media, s, e, out_dir, uid):
        return [b"\xff\xd8\xff\xe0fakejpeg"]

    admitted, summary = observe_visual_addressees(
        utts,
        media_path=fake_media,
        client=client,
        checkpoint_path=ckpt,
        resume=True,
        frame_extractor=fake_extract,
    )

    assert set(admitted) == {"u1"}
    assert admitted["u1"]["addressee_gender"] == "female"
    assert summary["candidates"] == 3
    assert summary["checked"] == 2
    assert summary["admitted"] == 1
    assert summary["abstained"] == 1
    assert summary["failed"] == 1
    assert summary["status"] == "completed_with_errors"

    # Verify target line is masked in prompt and the request has the built-in settings
    first_call = client.calls[0]
    assert first_call["thinking_budget"] == 8192 and first_call["reasoning_effort"] == "high"
    assert first_call["max_tokens"] == 12288
    user_text = first_call["messages"][1]["content"][-1]["text"]
    assert "客人，有急信" not in user_text
    assert "[TARGET LINE" in user_text
    assert "前面一句" in user_text

    # Resume reuses u1 and u2 from checkpoint and only retries u3
    client2 = _StubClient([
        {"visible_people_gender": "single_male", "is_single_addressee_visually_grounded": True, "addressee_gender": "male"},
    ])
    admitted2, summary2 = observe_visual_addressees(
        utts,
        media_path=fake_media,
        client=client2,
        checkpoint_path=ckpt,
        resume=True,
        frame_extractor=fake_extract,
    )
    assert set(admitted2) == {"u1", "u3"}
    assert admitted2["u3"]["addressee_gender"] == "male"
    assert summary2["reused"] == 2
    assert summary2["checked"] == 1
    assert summary2["failed"] == 0
    assert summary2["status"] == "completed"


def test_observe_visual_addressees_configured_without_thinking(tmp_path: Path) -> None:
    utts = [_utt("u1", "客人，有急信", "Sir, an urgent message.")]
    fake_media = tmp_path / "ep.mkv"
    fake_media.write_bytes(b"fake")
    client = _StubClient([
        {"visible_people_gender": "single_female", "is_single_addressee_visually_grounded": True, "addressee_gender": "female"},
    ], uses=ReasoningUses.from_mapping({"visual_addressee": {"effort": "none", "max_tokens": 256}}, {}))

    admitted, summary = observe_visual_addressees(
        utts,
        media_path=fake_media,
        client=client,
        frame_extractor=lambda *a: [b"\xff\xd8\xff\xe0fake"],
    )
    assert admitted["u1"]["addressee_gender"] == "female"
    assert client.calls[0]["thinking_budget"] == 0
    assert client.calls[0]["max_tokens"] == 256
    assert summary["status"] == "completed"


@pytest.mark.parametrize("error,calls", [
    (ResourceLifecycleError("service_start_failed"), 1),       # the model cannot serve: not started per line
    (VerifiedNativeError({"error_code": "settled"}), 2),       # one settled failure: the next line is still asked
])
def test_an_unavailable_model_is_not_started_again_per_line(tmp_path: Path, error, calls) -> None:
    media = tmp_path / "ep.mkv"
    media.write_bytes(b"fake")
    client = _StubClient([error, error])
    _, summary = observe_visual_addressees(
        [_utt("u1", "客人，有急信", "Sir, an urgent message."), _utt("u2", "客人，请进", "Sir, come in.", 40., 42.)],
        media_path=media, client=client, frame_extractor=lambda *a: [b"\xff\xd8\xff\xe0fake"])
    assert len(client.calls) == calls and summary["status"] == "completed_with_errors"

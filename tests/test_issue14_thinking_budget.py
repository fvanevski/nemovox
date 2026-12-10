"""Retired generic transport cannot bypass native thinking controls."""
import pytest

from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances


def test_retired_wire_protocol_fails_before_inference():
    with pytest.raises(ValueError, match="Only native Messages"):
        review_translated_utterances([{"id": "u", "translated_text": "Hello"}], source_language="fr",
            config=TranslationReviewConfig(profile="balanced", wire_protocol="openai_chat"),
            text_client=object())


def test_active_native_requires_explicit_client():
    with pytest.raises(ValueError, match="managed client and schema"):
        review_translated_utterances([{"id": "u", "translated_text": "Hello"}], source_language="fr",
            config=TranslationReviewConfig(profile="balanced"))


def test_disabled_review_never_requires_a_model_client():
    out, report = review_translated_utterances([{"id": "u", "translated_text": "Hello"}], source_language="fr",
        config=TranslationReviewConfig(profile="off"))
    assert report["status"] == "disabled"
    assert out[0]["translated_text"] == "Hello"

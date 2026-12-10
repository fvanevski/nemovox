"""Selected translation directions and source-preserving bypass."""
import pytest

from nvidia_transcribe.subtitle_pipeline import SubtitlePipelineConfig, generate_subtitles
from nvidia_transcribe.translation import TranslationConfig, translate_utterances


@pytest.mark.parametrize("language, expected", [("fr", "fr-en"), ("zh", "zh-en"), ("ja", "ja-en")])
def test_selected_language_direction(language, expected):
    from nvidia_transcribe.specialist_translation import direction
    assert direction(language, "en") == expected


@pytest.mark.parametrize("language", ["unknown-lang", "ko"])
def test_unsupported_selected_direction(language):
    from nvidia_transcribe.specialist_translation import direction
    with pytest.raises(ValueError, match="admitted only"):
        direction(language, "en")


def test_source_bypass_preserves_distinct_speakers_and_native_timing():
    rows = [{"id": "u1", "source_text": "Oui", "speaker_id": "A", "source_start": 1, "source_end": 2},
            {"id": "u2", "source_text": "Oui", "speaker_id": "B", "source_start": 1, "source_end": 2}]
    out, summary = translate_utterances(rows, source_language="fr", config=TranslationConfig(backend="none"))
    assert summary["backend"] == "none"
    assert [x["translated_text"] for x in out] == ["Oui", "Oui"]
    for original, selected in zip(rows, out):
        assert all(selected[k] == v for k, v in original.items())
        assert selected["grouped_utterance_ids"] == [original["id"]]
        assert "translated_text" not in original


def test_retired_pipeline_backend_rejected_before_output(tmp_path):
    with pytest.raises(ValueError, match="Unsupported translation backend"):
        generate_subtitles(None, output_dir=tmp_path / "new",
            config=SubtitlePipelineConfig(translation=TranslationConfig(backend="openai_chat")))
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("retired", ["swiftu", "riva", "openai_chat"])
def test_retired_translation_backend_is_rejected_before_inference(retired):
    with pytest.raises(ValueError, match="Unsupported translator backend"):
        translate_utterances(
            [{"id": "u", "source_text": "Bonjour"}],
            source_language="fr", config=TranslationConfig(backend=retired),
        )


def test_public_pipeline_default_matches_specialist_cli():
    cfg = SubtitlePipelineConfig()
    assert cfg.translation.backend == "specialist"
    assert cfg.translation_review.profile == "balanced"
    assert not cfg.translation_review.semantic_processing.active
    assert SubtitlePipelineConfig(translation=TranslationConfig(backend="none")).translation_review.profile == "off"

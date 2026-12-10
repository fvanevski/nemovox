"""CPU integration of the canonical application resource and CLI boundary."""
import json

import pytest

from nvidia_transcribe import cli


@pytest.mark.parametrize("flags", [
    ["--translator", "openai_chat"], ["--translator", "swiftu"],
    ["--refinement", "balanced"], ["--refinement", "off"],
    ["--fresh-refinement"], ["--text-url", "http://localhost:9201/v1"],
    ["--text-model", "other"], ["--refinement-resource", "other"],
    ["--translation-resource", "other"], ["--translation-review-resource", "other"],
    ["--visual-inspection-resource", "other"], ["--swiftu-url", "http://localhost:9201/v1"],
    ["--swiftu-model", "old"], ["--condense-high-cps"], ["--condense-threshold", "12"],
    ["--condensation-resource", "other"],
])
def test_retired_cli_selectors_rejected(flags, tmp_path):
    with pytest.raises(SystemExit) as error:
        cli.build_parser().parse_args(["generate-subtitles", "--output-dir", str(tmp_path), *flags])
    assert error.value.code == 2


def test_cli_bypass_resolves_no_retired_roles_and_preserves_flags(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.delenv("NEMOVOX_MODEL_RESOURCES", raising=False)
    def fake_generate(*args, **kwargs):
        captured.update(kwargs)
        return {"ok": True}
    monkeypatch.setattr(cli, "generate_subtitles", fake_generate)
    assert cli.main(["generate-subtitles", "--translator", "none", "--recording-contract", "unused",
                     "--output-dir", str(tmp_path), "--audio-stream", "2", "--source-language", "fr"]) == 0
    config = captured["config"]
    assert config.audio_stream_index == 2 and config.source_language == "fr"
    assert config.translation.backend == "none" and config.translation_review.profile == "off"
    bindings = captured["lifecycle_resources"]
    assert {"source_refinement", "text_translation"}.isdisjoint(bindings)
    assert bindings["translation_review"] == bindings["visual_inspection"]


def test_cli_invalid_bindings_fail_before_pipeline(tmp_path, monkeypatch, capsys):
    config = tmp_path / "invalid.json"
    config.write_text(json.dumps({"version": 1, "roles": {"source_refinement": "moss_local"}}))
    monkeypatch.setattr(cli, "generate_subtitles", lambda *a, **kw:
                        pytest.fail("Inference must not run for invalid resource config"))
    assert cli.main(["generate-subtitles", "--recording-contract", "not-used",
                     "--output-dir", str(tmp_path / "out"), "--model-resources", str(config)]) == 2
    assert "CONFIG_ERROR" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()

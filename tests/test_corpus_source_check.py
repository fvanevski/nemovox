from scripts.corpus_source_check import source_diagnostic, inspect


def test_language_script_is_not_acoustic_authority():
    assert source_diagnostic("Latin only","ja")["script_status"]=="suspect_wrong_script"
    assert source_diagnostic("これは日本語です","ja")["script_status"]=="compatible_script"
    assert source_diagnostic("中文","zh")["script_status"]=="compatible_script"
    assert source_diagnostic("中文","zh")["spoken_language_verified"] is False
    assert source_diagnostic("Bonjour","fr")["source_fidelity_verified"] is False


def test_protected_holdout_is_not_opened():
    result=inspect({"alias":"sealed","split":"reserved","language":"ja"},"not called","not called")
    assert result["status"]=="sealed_no_content_access"

"""Unit tests for #155 O1 offline audio adjudication feasibility tool."""
from __future__ import annotations

from scripts.evaluate_audio_adjudication import (
    adjudicate_hypothesis,
    classify_error_type,
    combined_verdict,
    crop_windows,
    parse_moss_raw_text,
    summarize_results,
)


def test_classify_error_types_separates_same_sound_names():
    assert classify_error_type("", "来嘞", "zh") == "missing"
    assert classify_error_type("老黄再撑一会儿", "老黄再撑一会儿", "zh") == "control_correct"
    assert classify_error_type("徐霄将军", "徐骁将军", "zh", is_name_error=True) == "same_sound_name"
    assert classify_error_type("徐霄将军", "徐骁将军", "zh", is_name_error=False) == "same_sound"
    assert classify_error_type("老婆再撑一会儿", "老黄再撑一会儿", "zh") == "near_sound"
    assert classify_error_type("免生", "免礼", "zh") == "different_words"


def test_crop_windows_geometry():
    w = crop_windows(10.0, 12.0, duration_s=100.0, prev_start_s=7.5, next_end_s=14.0)
    assert w["tight"] == [10.0, 12.0]
    assert w["padded"] == [9.5, 12.5]
    assert w["neighbors"] == [7.5, 14.0]

    # Neighbor window clamps to +-5s around target
    w_clamped = crop_windows(10.0, 12.0, duration_s=100.0, prev_start_s=1.0, next_end_s=30.0)
    assert w_clamped["neighbors"] == [5.0, 17.0]


def test_adjudicate_hypothesis_disputed_missing_and_control():
    # Disputed: supports caption
    v1 = adjudicate_hypothesis("老黄再撑一会儿", asr_text="老婆再撑一会儿", caption_text="老黄再撑一会儿",
                               case_type="near_sound", crop_shape="padded")
    assert v1["verdict"] == "supports_caption"

    # Disputed on neighbor crop: extra surrounding dialogue does not prevent matching target
    v2 = adjudicate_hypothesis("前面一句老黄再撑一会儿后面还有一句", asr_text="老婆再撑一会儿", caption_text="老黄再撑一会儿",
                               case_type="near_sound", crop_shape="neighbors")
    assert v2["verdict"] == "supports_caption"

    # Control correct: agreeing hypothesis is not overturned; disagreeing hypothesis is overturned
    c_ok = adjudicate_hypothesis("马上就有酒有肉了", asr_text="马上就有酒有肉了", caption_text="马上就有酒有肉了",
                                 case_type="control_correct", crop_shape="padded")
    assert c_ok["verdict"] == "supports_original" and not c_ok["overturned"]
    c_bad = adjudicate_hypothesis("完全不同的句子", asr_text="马上就有酒有肉了", caption_text="马上就有酒有肉了",
                                  case_type="control_correct", crop_shape="padded")
    assert c_bad["overturned"] is True

    # Missing utterance recovered
    m_ok = adjudicate_hypothesis("来嘞", asr_text="", caption_text="来嘞", case_type="missing", crop_shape="padded")
    assert m_ok["verdict"] == "supports_caption"


def test_parse_moss_raw_text_and_combined_verdict():
    raw = "[0.11][S01]老黄，再撑一会儿。[2.65]\n[2.80][S02]是嘞少爷。[3.90]"
    assert parse_moss_raw_text(raw) == "老黄，再撑一会儿。\n是嘞少爷。"

    w = {"verdict": "supports_caption", "overturned": False}
    m = {"verdict": "supports_caption", "overturned": False}
    assert combined_verdict(w, m, case_type="near_sound")["verdict"] == "supports_caption"
    m_dis = {"verdict": "supports_original", "overturned": False}
    assert combined_verdict(w, m_dis, case_type="near_sound")["verdict"] == "neither"


def test_summarize_results_aggregates_by_cohort_and_error_type():
    cases = [
        {"id": "a1", "cohort": "audit", "error_type": "near_sound", "language": "zh",
         "asr_text": "老婆再撑一会儿", "caption_text": "老黄再撑一会儿"},
    ]
    w_out = {f"a1__{s}": {"segments": [{"text": "老黄再撑一会儿"}]} for s in ("tight", "padded", "neighbors")}
    m_out = {f"a1__{s}": {"raw_text": "[S0] [00:00.00-00:02.00] 老黄再撑一会儿"} for s in ("tight", "padded", "neighbors")}
    rep = summarize_results(cases, w_out, m_out)
    assert rep["summary"]["audit"]["near_sound"]["padded"]["whisper"]["supports_caption"] == 1
    assert rep["summary"]["audit"]["near_sound"]["padded"]["both_agree"]["supports_caption"] == 1

"""Adversarial structural controls for the frozen delivery experiment."""
from copy import deepcopy

import pytest

from nvidia_transcribe.subtitles import SubtitleConfig
from scripts.delivery_disposition import decisions, ids
from scripts.evaluate_delivery_disposition import (
    admit, admit_confirmations, compare_arm, physical_events, render_arm, score, write, read,
)
from nvidia_transcribe.speech_activity import _normalize


def row(uid, s, e, **kw):
    return {"id": uid, "source_text": "Native " + uid, "translated_text": "Selected " + uid,
            "source_start": s, "source_end": e, "speaker_id": "S0", **kw}


def track(speech=(), singing=(), music=()):
    return {"speech": list(speech), "singing": list(singing), "music": list(music)}


def choose(rows, tracks, **kw):
    return {x["occurrence_id"]: x for x in decisions(rows, tracks=tracks, duration=20,
                                                      native_rows=deepcopy(rows), **kw)}


def test_singing_and_speech_are_distinct_and_union_overlap():
    rows = [row("song", 2, 4), row("mixed", 5, 7), row("music", 10, 12)]
    out = choose(rows, track(speech=[(5, 5.1)], singing=[(1, 3), (2, 4.5), (4.5, 8)],
                             music=[(0, 20)]))
    assert out["song"]["activity"]["singing_fraction"] == 1
    assert out["song"]["arms"] == dict(retain=False, local=True, region=True,
                                       context=True, confirmed=False, source_confirmed=False)
    assert not any(out["mixed"]["arms"].values())
    assert not any(out["music"]["arms"].values())


def test_boundary_context_and_independently_confirmed_alternatives():
    rows = [row("edge", 2, 4), row("overlap", 7, 9),
            row("other", 8, 10), row("uncertain", 13, 15, speaker_uncertainty=True)]
    out = choose(rows, track(speech=[(1.8, 1.9)], singing=[(1, 5), (6, 11), (12, 16)]),
                 confirmations={"edge": {"modality": "song_only_ineligible"}})
    assert out["edge"]["arms"]["local"] and not out["edge"]["arms"]["region"]
    assert out["edge"]["arms"]["confirmed"]
    assert out["overlap"]["arms"]["region"] and not out["overlap"]["arms"]["context"]
    assert out["uncertain"]["arms"]["region"] and not out["uncertain"]["arms"]["context"]


def test_no_missing_detector_or_disputed_origin_exclusion():
    rows = [row("a", 2, 4), row("b", 6, 8, source_lineage={"policy": "other"})]
    assert not any(any(x["arms"].values()) for x in choose(rows, None).values())
    assert not any(choose(rows, track(singing=[(0, 20)]))["b"]["arms"].values())
    with pytest.raises(ValueError):
        choose(rows, track(singing=[(0, 21)]))
    with pytest.raises(ValueError):
        ids([rows[0], rows[0]])
    with pytest.raises(ValueError):
        ids([row("alias", 2, 4, utterance_id="wrong")])


def test_connected_ownership_protection_in_all_arms():
    unit = {"constituents": [{"id": "a"}, {"id": "b"}]}
    rows = [row("a", 2, 4, translation_unit=unit), row("b", 5, 7, translation_unit=unit),
            row("c", 10, 12, grouped_utterance_ids=["c", "d"]), row("d", 13, 15)]
    out = choose(rows, track(singing=[(0, 20)]))
    assert all("connected_or_grouped_owner" in item["structural_vetoes"] for item in out.values())
    assert not any(any(item["arms"].values()) for item in out.values())


def test_real_renderer_exclusion_is_not_contract_mutation(tmp_path):
    contract = {"source": {"duration_s": 20}, "utterances": [
        row("song", 2, 4), row("speech", 5, 8), row("untimed", None, None)]}
    snapshot = deepcopy(contract)
    config = SubtitleConfig(ass_layout="standard")
    baseline = render_arm(contract, config, None, set(), tmp_path / "baseline", "test")
    excluded = render_arm(contract, config, None, {"song"}, tmp_path / "candidate", "test")
    repeat = render_arm(contract, config, None, {"song"}, tmp_path / "repeat", "test")
    assert snapshot == contract
    assert excluded["output_sha256"] == repeat["output_sha256"]
    for fmt, delta in compare_arm(baseline, excluded).items():
        assert delta["excluded"] == ["song"]
        assert delta["candidate_displayed"] == ["speech"]
        assert delta["unexpected_lost_display"] == []
        assert delta["retained_text_or_group_changed"] == []
        assert delta["unexplained_missing"] == []
        assert excluded["physical"][fmt][0]["owners"] == ["speech"]
        assert any(x["occurrence_id"] == "untimed" and "unrenderable" in x["dispositions"]
                   for x in excluded["accounting"][fmt])


def test_all_excluded_is_intentional_empty_not_failed_timing(tmp_path):
    contract = {"source": {"duration_s": 10}, "utterances": [row("a", 2, 4)]}
    result = render_arm(contract, SubtitleConfig(ass_layout="standard"), None, {"a"},
                        tmp_path, "test")
    assert not result["result"]["no_renderable_dialogue"]
    for fmt in ("srt", "ass"):
        assert result["physical"][fmt] == []
        assert result["accounting"][fmt] == [{"occurrence_id": "a", "dispositions": ["experiment_excluded"]}]


def test_scoring_does_not_credit_unknown_exclusion(tmp_path):
    contract = {"source": {"duration_s": 20}, "utterances": [
        row("song", 2, 4), row("speech", 5, 8)]}
    cfg = SubtitleConfig(ass_layout="standard")
    before = render_arm(contract, cfg, None, set(), tmp_path / "base", "test")
    after = render_arm(contract, cfg, None, {"song", "speech"}, tmp_path / "arm", "test")
    d = compare_arm(before, after)
    report = {"schema": "nemovox-delivery-experiment/v1", "freeze_sha256": "f"*64,
              "cases": [{"case_id": "case", "exposure": "development_exposed", "contract_sha256": "a"*64,
                         "decision_ledger": [{"occurrence_id": "song"}, {"occurrence_id": "speech"}],
                         "arms": {"local": {"status": "executed", "first": after, "delta": d,
                                            "structural_pass": True}}}]}
    labels = {"schema": "nemovox-delivery-evaluation/v1", "freeze_sha256": "f"*64,
              "labels": [{"case_id": "case", "occurrence_id": "speech", "contract_sha256": "a"*64,
                          "label": "dialogue", "basis": "synthetic", "assessor": "test"}]}
    write(tmp_path / "report.json", report)
    write(tmp_path / "labels.json", labels)
    score(tmp_path / "report.json", tmp_path / "labels.json", tmp_path / "score.json")
    for r in read(tmp_path / "score.json")["results"]:
        assert r["supported_song_excluded"] == []
        assert r["excluded_unassessed"] == ["song"]
        assert r["known_dialogue_lost"] == ["speech"]


def test_independent_positive_evidence_can_test_detector_nomination_recall():
    rows = [row("missed", 2, 4), row("contradicted", 6, 8)]
    confirmations = {uid: {"modality": "song_only_ineligible"} for uid in ("missed", "contradicted")}
    out = choose(rows, track(speech=[(6, 7)]), confirmations=confirmations)
    assert not out["missed"]["arms"]["confirmed"]
    assert out["missed"]["arms"]["source_confirmed"]
    assert not out["contradicted"]["arms"]["source_confirmed"]
    absent = choose(rows, None, confirmations={"missed": confirmations["missed"]})
    assert absent["missed"]["arms"]["source_confirmed"]
    assert not absent["contradicted"]["arms"]["source_confirmed"]


def native_fixture():
    original = row("native", 2, 4, source_language="ja",
                   timestamp_provenance={"backend": "moss_events", "timing_status": "observed_segment"})
    original.pop("translated_text")
    recording = {
        "source": {"content_sha256": "a"*64, "selected_audio_stream": 0, "duration_s": 20},
        "native_dialogue": {"schema": "nemovox-native-dialogue/v1", "decoded_duration_s": 20,
                            "audio_sha256": "b"*64, "event_count": 1, "untimed_event_ids": []},
        "source_language": "ja", "model_provenance": {"adapter": "moss_events"},
        "utterances": [original],
    }
    selected = deepcopy(recording)
    selected["utterances"][0]["translated_text"] = "A selected sentence."
    key = {"media_sha256": "a"*64, "audio_sha256": "b"*64, "stream": 0,
           "decoded_duration_s": 20, "resource": {"model": "synthetic-test"}}
    raw = {"device": "cpu", "duration_s": 20,
           "event_intervals": track(singing=[(1, 5)])}
    activity = _normalize(raw, duration=20, audio_sha="b"*64, identity=key["resource"])
    return recording, selected, {"key": key, "raw": raw, "activity": activity}


def test_raw_activity_must_bind_actual_selected_native_source_and_normalized_observation():
    recording, selected, detector = native_fixture()
    rows, tracks, duration = admit(selected, recording, detector)
    assert rows == recording["utterances"] and duration == 20
    assert tracks == detector["activity"]["event_intervals"]
    wrong = deepcopy(detector)
    wrong["key"]["stream"] = 1
    with pytest.raises(ValueError, match="original audio"):
        admit(selected, recording, wrong)
    wrong = deepcopy(detector)
    wrong["activity"]["event_intervals"]["speech"] = [[2, 4]]
    with pytest.raises(ValueError, match="normalized"):
        admit(selected, recording, wrong)
    changed = deepcopy(selected)
    changed["utterances"][0]["source_start"] = 2.1
    with pytest.raises(ValueError, match="not identical"):
        admit(changed, recording, detector)


def test_confirmation_requires_exact_owner_audio_interval_and_source_only_observation():
    recording, selected, _ = native_fixture()
    observation = {"schema": "nemovox-source-modality-observation/v1", "audio_sha256": "b"*64,
                   "observations": [{"occurrence_id": "native", "interval": [2, 4],
                                     "modality": "song_only_ineligible", "source_only": True,
                                     "method": "synthetic test", "observer": "test",
                                     "artifact_sha256": "c"*64}]}
    assert "native" in admit_confirmations(observation, recording, selected["utterances"])
    wrong = deepcopy(observation)
    wrong["observations"][0]["interval"] = [2, 4.1]
    with pytest.raises(ValueError, match="Unbound"):
        admit_confirmations(wrong, recording, selected["utterances"])
    wrong = deepcopy(observation)
    wrong["observations"][0]["source_only"] = False
    with pytest.raises(ValueError, match="Unbound"):
        admit_confirmations(wrong, recording, selected["utterances"])


def test_physical_receipt_detects_changed_ass_text_and_style(tmp_path):
    contract = {"source": {"duration_s": 10}, "utterances": [row("a", 2, 4)]}
    cfg = SubtitleConfig(ass_layout="standard")
    report = render_arm(contract, cfg, None, set(), tmp_path, "test")
    from pathlib import Path
    path = Path(report["result"]["outputs"]["ass"])
    text = path.read_text()
    path.write_text(text.replace("Selected a", "Unowned text"))
    with pytest.raises(ValueError, match="Physical event"):
        physical_events(report["result"], "ass", cfg)
    path.write_text(text.replace(",Main,S0,", ",Top,S0,"))
    with pytest.raises(ValueError, match="Physical event"):
        physical_events(report["result"], "ass", cfg)

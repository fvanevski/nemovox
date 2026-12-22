"""Runaway generation is stopped and recorded distinctly; bare tags are nonlexical."""
import copy

import pytest

from nvidia_transcribe import moss_generation_control as control
from nvidia_transcribe import moss_recording as moss
from test_moss_recording import generation


def empty_loop(n):
    return "".join(f"[{i / 100 + 1:.2f}][S0{i % 2 + 1}][{i / 100 + 1.12:.2f}]" for i in range(n))


def same_interval_loop(n):
    return "".join(f"[1.12][S0{i % 2 + 1}]嗯。[1.44]" for i in range(n))


def test_degenerate_repetition_is_found_at_the_declared_run():
    found = control.runaway(empty_loop(40))
    assert found["reason"] == "repeated_empty_spans" and found["run"] == control.EMPTY_SPAN_RUN
    found = control.runaway(same_interval_loop(20))
    assert found["reason"] == "repeated_identical_interval" and found["run"] == control.SAME_INTERVAL_RUN


@pytest.mark.parametrize("text", [
    empty_loop(24),                                        # longest natural empty run in the corpus
    "[1][S01]嗯。[2][1][S02]嗯。[2][3][S01]走吧[4]",         # two spans may share an interval
    "".join(f"[{i}][S01]第{i}句[{i}.5]" for i in range(200)),  # long legitimate dialogue
    empty_loop(31) + "[9][S01]你好[10]" + empty_loop(31),  # interrupted runs
])
def test_natural_generations_are_not_runaways(text):
    assert control.runaway(text) is None


def stopped(text, tokens=520):
    g = generation(text, tokens)
    g["generation_control"] = {"policy": control.POLICY, "status": "stopped",
                               **control.runaway(text), "stopped_at_tokens": tokens}
    return g


def test_a_stopped_supplementary_generation_is_a_distinct_rejection():
    c = moss.build_native_recording({"path": "c.wav"}, "zh", {"model": "m"}, stopped(empty_loop(32)),
                                    5.0, "audio", supplementary=True)
    receipt = c["native_dialogue"]["supplementary_observation"]
    assert receipt["status"] == "rejected_runaway" and c["utterances"] == []
    assert receipt["runaway"]["reason"] == "repeated_empty_spans"
    assert receipt["runaway"]["generated_tokens"] == 520 and receipt["grammar_error"] is None
    moss.validate_moss_contract(c, source_language="zh", supplementary=True)
    forged = copy.deepcopy(c)
    forged["native_dialogue"]["supplementary_observation"]["runaway"]["status"] = "completed"
    with pytest.raises(ValueError, match="runaway rejection"):
        moss.validate_moss_contract(forged, source_language="zh", supplementary=True)


def test_a_stop_on_the_final_token_is_still_a_runaway_rejection():
    g = stopped(empty_loop(32))
    g["generated_tokens"] = g["generation_control"]["stopped_at_tokens"] = g["max_new_tokens"]
    c = moss.build_native_recording({"path": "c.wav"}, "zh", {"model": "m"}, g, 5.0, "audio", supplementary=True)
    receipt = c["native_dialogue"]["supplementary_observation"]
    assert receipt["status"] == "rejected_runaway" and "capacity" not in receipt
    moss.validate_moss_contract(c, source_language="zh", supplementary=True)


def test_a_stopped_primary_generation_fails_explicitly():
    with pytest.raises(ValueError, match="runaway"):
        moss.build_native_recording({"path": "c.wav"}, "zh", {"model": "m"}, stopped(same_interval_loop(8)),
                                    5.0, "audio")


def test_a_stop_receipt_must_match_the_generation():
    forged = stopped(empty_loop(32))
    forged["text"] = "[1][S01]你好[2]"
    with pytest.raises(ValueError, match="control receipt"):
        moss.build_native_recording({"path": "c.wav"}, "zh", {"model": "m"}, forged, 5.0, "audio",
                                    supplementary=True)
    other = generation("[1][S01]你好[2]")
    other["generation_control"] = {"policy": "other", "status": "completed"}
    with pytest.raises(ValueError, match="control receipt"):
        moss.build_native_recording({"path": "c.wav"}, "zh", {"model": "m"}, other, 5.0, "audio")


@pytest.mark.parametrize("text,status,rows,tags", [
    ("[clear throat]", "no_lexical_observations", 0, ["clear throat"]),
    ("[laughs][1][S01]你好[2]", "lexical_observations", 1, ["laughs"]),
    ("[1][S01]你好[2] [sighs]", "lexical_observations", 1, ["sighs"]),
    ("[S01]你好", "rejected_grammar", 0, []),             # a speaker label is not a tag
    ("[clear throat", "rejected_grammar", 0, []),
])
def test_bare_nonverbal_tags_are_nonlexical_observations(text, status, rows, tags):
    c = moss.build_native_recording({"path": "c.wav"}, "zh", {"model": "m"}, generation(text), 5.0, "audio",
                                    supplementary=True)
    receipt = c["native_dialogue"]["supplementary_observation"]
    assert receipt["status"] == status and len(c["utterances"]) == rows
    assert [n["tag"] for n in receipt["nonlexical_spans"] if n["status"] == "nonverbal_tag"] == tags
    moss.validate_moss_contract(c, source_language="zh", supplementary=True)


def test_a_malformed_tag_span_is_rejected_by_validation():
    c = moss.build_native_recording({"path": "c.wav"}, "zh", {"model": "m"}, generation("[shout][1][S01]你好[2]"),
                                    5.0, "audio", supplementary=True)
    for damage in ({"tag": " "}, {"raw_character_span": [3]}, {"status": "other"}):
        forged = copy.deepcopy(c)
        forged["native_dialogue"]["supplementary_observation"]["nonlexical_spans"][0].update(damage)
        with pytest.raises(ValueError, match="nonlexical"):
            moss.validate_moss_contract(forged, source_language="zh", supplementary=True)


def test_a_primary_recording_still_rejects_a_bare_tag():
    with pytest.raises(moss.DialogueGrammarError):
        moss.build_native_recording({"path": "c.wav"}, "zh", {"model": "m"}, generation("[laughs]"), 5.0, "audio")


def test_resource_identity_covers_the_control_module():
    assert moss._CONTROL.is_file() and moss._CONTROL.parent == moss._WORKER.parent

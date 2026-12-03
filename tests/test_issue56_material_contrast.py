"""Qualification helper regressions; no live service or media."""
from copy import deepcopy
import json

import pytest

from nvidia_transcribe import review_execution as execution
from scripts.qualify_issue56_material_contrast import control_request, physical_lineage
from scripts.evaluate_issue56_contrast import CONTRAST


def comparison():
    _, schema = execution.keyed_schema(["u1"])
    data = {"ordered_passage": [{"key": "d01", "atomic": False, "constituents": [
        {"utterance_id": "u1", "source_text": "source", "machine_translation": "primary",
         "proposed_translation": "proposal"}]}]}
    return {"stage": "comparison", "schema": schema,
            "messages": [{"role": "system", "content": "unchanged" + CONTRAST},
                         {"role": "user", "content": json.dumps(data)}]}


def test_exact_control_request():
    req = comparison()
    before = deepcopy(req)
    direct, aliases, owners = control_request(req)
    assert req == before and direct["messages"][0]["content"] == "unchanged"
    assert direct["messages"][1] == req["messages"][1] and direct["schema"] == req["schema"]
    assert aliases == {"d01": "u1"} and owners == {"u1": ["u1"]}
    assert direct["budget"] == 1024


@pytest.mark.parametrize("bad", ["missing", "duplicate", "nonterminal", "proposal", "schema"])
def test_control_admission_rejects_mismatch(bad):
    req = comparison()
    if bad == "missing":
        req["messages"][0]["content"] = "unchanged"
    elif bad == "duplicate":
        req["messages"][0]["content"] += CONTRAST
    elif bad == "nonterminal":
        req["messages"][0]["content"] += " additional content"
    elif bad == "proposal":
        req["stage"] = "proposal"
    else:
        req["schema"]["properties"]["decisions"]["required"] = []
    with pytest.raises(ValueError):
        control_request(req)


def test_physical_lineage_rejects_tampered_text(tmp_path):
    srt = tmp_path / "case.en.srt"
    ass = tmp_path / "case.en.ass"
    srt.write_text("1\n00:00:01,000 --> 00:00:02,000\nHello.\n")
    ass.write_text("Dialogue: 0,0:00:01.00,0:00:02.00,Main,S01,0,0,0,,Hello.\n")
    row = {"occurrence_id": "u1", "display_event_id": 0, "display_interval": [1., 2.],
           "disposition": "displayed", "text": "Hello.", "lane": 0, "ass_position": None}
    meta = {"files": {"srt": str(srt), "ass": str(ass)},
            "cue_lineage": [row], "srt_cue_lineage": [{**row, "lane": None}]}
    contract = {"utterances": [{"id": "u1"}]}
    result = physical_lineage(tmp_path, contract, meta)
    assert result["srt"]["events"] == result["ass"]["events"] == 1
    srt.write_text("1\n00:00:01,000 --> 00:00:02,000\nAltered.\n")
    with pytest.raises(ValueError, match="physical text/time/order mismatch"):
        physical_lineage(tmp_path, contract, meta)

"""CPU-only isolation, frozen ownership and prospective score regressions."""
from copy import deepcopy
import json

from scripts import issue60_phase0_calibration as p
from scripts import issue60_policy_screen as s


def test_native_comparator_prompt_ablations_and_order():
    v24=p.load_v24()
    for spec in p.AUTHORED:
        case=p.authored_case(v24,spec)
        for k in s.COMPARATOR:
            changed,exercised=s.comparator_case(case,k)
            assert changed["units"]==case["units"] and changed["schema"]==case["schema"]
            assert changed["aliases"]==case["aliases"]
            if k in ("A1","A2","A3"):
                assert exercised and changed["messages"][0]!=case["messages"][0]
                assert changed["messages"][-1]==case["messages"][-1]
            if k=="B4":
                assert json.loads(changed["messages"][-1]["content"])==json.loads(case["messages"][-1]["content"])
                assert changed["messages"][-1]["content"]!=case["messages"][-1]["content"]
            if k=="B2":
                assert not exercised and changed==case
            assert s.COMPARATOR[k]==("low",1024) or k=="K0"


def test_context_subtraction_preserves_explicit_distant_reference():
    rows=[[str(i),"S",i,i+1,"source","english"] for i in range(30)]
    payload={"recording_context":{"columns":["id","speaker","start","end","source","provisional_english"],
             "dialogue":rows,"coverage":"complete","included_occurrences":30,"total_occurrences":30},
             "ordered_passage":[{"key":"d01","atomic":False,"constituents":[{"utterance_id":"15"}]}],
             "advisory_discourse_terms":[{"reference_ids":["1"]}]}
    old=deepcopy(payload)
    assert s.trim_context(payload)>0
    assert "1" in [r[0] for r in payload["recording_context"]["dialogue"]]
    assert "29" not in [r[0] for r in payload["recording_context"]["dialogue"]]
    assert payload["ordered_passage"]==old["ordered_passage"]
    assert payload["advisory_discourse_terms"]==old["advisory_discourse_terms"]
    assert payload["recording_context"]["total_occurrences"]==30


def test_proposal_masking_only_and_independent_controls():
    ctx={"columns":["id","provisional_english"],"dialogue":[["a","A"],["b","B"]]}
    case={"messages":[{"role":"system","content":s.PA4_FROM},{"role":"user","content":json.dumps({
          "target_utterances":[{"utterance_id":"b"}],"recording_context":ctx})}],"schema":{}}
    mask=s.proposal_case(case,"PB1")
    assert json.loads(mask["messages"][-1]["content"])["recording_context"]["dialogue"]==[["a","A"],["b",None]]
    assert mask["messages"][0]==case["messages"][0]
    assert s.proposal_case(case,"PA4")["messages"][-1]==case["messages"][-1]
    assert s.proposal_case(case,"PC-cap")==case
    assert s.PROPOSER["PC-cap"]==("xhigh",4096)
    assert s.PROPOSER["PC-effort"]==("low",2048)


def test_order_probe_cannot_be_selected_as_finalist():
    scores={k:{"eligible":False,"changed_requests":9,"native_complete":True,
               "positive_repairs":6,"raw_material_choices":[],"clean_degradations":[],"elapsed_s":1}
            for k in s.COMPARATOR}
    scores["B4"]["eligible"]=True
    assert s.finalist(scores) is None
    scores["A1"]["eligible"]=True
    assert s.finalist(scores)=="A1"


def test_effective_dflash_not_config_only(tmp_path):
    import pytest
    path=tmp_path/"native.jsonl"
    event={"event":"server_start","engine":{"speculative_backend":"dflash2",
          "speculative_length_policy":"adaptive","speculative_draft_window":7,
          "proposal_head":"full","device":0,"vision":True,"max_concurrency":1,
          "max_context":262144}}
    path.write_text(json.dumps(event)+"\n")
    assert s.effective_dflash(path,262144)["engine"]["speculative_backend"]=="dflash2"
    event["engine"]["speculative_backend"]="mtp"
    path.write_text(json.dumps(event)+"\n")
    with pytest.raises(p.InvariantError,match="effective_dflash2_startup"):
        s.effective_dflash(path,262144)


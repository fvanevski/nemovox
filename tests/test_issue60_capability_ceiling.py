"""Capability-ceiling isolation and admission regressions; CPU only."""
from copy import deepcopy
import json
from scripts import issue60_capability_ceiling as c
from scripts import issue60_phase0_calibration as p


def test_profiles_have_real_answer_headroom_and_old_default_preserved():
    case={"messages":[{"role":"system","content":"x"},{"role":"user","content":"{}"}],"schema":{}}
    for stage in ("proposal","frozen","integrated"):
        low,cap=c.profile(stage,"L")
        high,high_cap=c.profile(stage,"H")
        assert cap==high_cap==147456
        assert high==("xhigh",131072)
        assert cap-high[1]==16384
        assert low[1]==(2048 if stage=="proposal" else 1024)
        escalated,esc_cap=c.profile(stage,"H",True)
        assert escalated==("xhigh",196608) and esc_cap==212992
        assert p.wire_body(case,"K1",controls=high,cap=cap)["max_tokens"]==cap
    assert p.wire_body(case,"K1")["max_tokens"]==8192


def test_expansion_adds_only_actual_adjacent_source():
    data={"recording_context":{"columns":c.COLS,"coverage":"complete",
          "dialogue":[["x","S1",0.,1.,"source","primary"]],
          "included_occurrences":1,"total_occurrences":1},"target_utterances":[{"id":"x"}]}
    case={"language":"fr","kind":"proposal","messages":[{"role":"system","content":"same"},
          {"role":"user","content":json.dumps(data)}],"schema":{"type":"object"}}
    assert c.expand(case,{})==(case,False)
    ext={"fr":{"before":[["a",None,-2.,-1.,"before",None]],
               "after":[["b",None,2.,3.,"after",None]],"clip_duration_s":1.}}
    out,exercised=c.expand(case,ext)
    assert exercised and out["messages"][0]==case["messages"][0]
    assert c.payload(out)["target_utterances"]==data["target_utterances"]
    assert c.payload(out)["recording_context"]["dialogue"][1]==data["recording_context"]["dialogue"][0]
    assert out["schema"]==case["schema"]


def test_escalation_is_capacity_not_semantic_selection():
    assert not c.needs_escalation({"valid":False})
    native={"status":"VERIFIED","forced_close":False,"native_finish":"stop_token"}
    assert not c.needs_escalation({"valid":False,"native":native})
    assert c.needs_escalation({"valid":True,"native":{**native,"forced_close":True}})
    assert c.needs_escalation({"valid":False,"native":{**native,"native_finish":"output_limit"}})
    assert not c.needs_escalation({"native":{**native,"status":"UNVERIFIED","forced_close":True}})


def test_generated_bank_exact_owner_and_no_grade_in_messages():
    v24=p.load_v24()
    authored=p.authored_case(v24,p.AUTHORED[0])
    unit=authored["units"][0]
    row=unit["row"]
    target=v24._entry(row,0)
    uid=unit["owner"]
    data={key:[] for key in ("advisory_discourse_terms","advisory_scene_observations",
           "context_before","context_after","operator_translation_examples","glossary_characters","glossary_terms")}
    data.update(recording_context=c.payload(authored)["recording_context"],caption_context=None,
                series_notes="",target_utterances=[target])
    case={"id":"fixture","kind":"proposal","language":"fr","targets":[target],
          "units":[{"id":"opaque","owner":uid,"row":row,"primary_grade":"M"}],
          "messages":[{"role":"system","content":"proposal"},{"role":"user","content":json.dumps(data)}]}
    proposal=unit["proposal"]
    bank={"valid":True,"decisions":[{"id":"opaque","entry":{"utterance_id":uid,
          "corrected_text":proposal,"changed":True,"reason":"fixture","discourse_terms":[]},
          "proposal_sha256":p.sha_text(proposal)}]}
    comp,units=c.make_integrated(case,bank,authored["messages"][0]["content"],{uid:target},v24)
    aliases,ordered,members=c.review_execution.comparison_ownership(c.payload(comp),comp["schema"])
    assert list(aliases.values())==[uid] and members[uid]==[uid]
    assert ordered[0]["proposed_translation"]==proposal
    assert "primary_grade" not in comp["messages"][-1]["content"]
    assert comp["messages"][0]==authored["messages"][0]
    same=deepcopy(bank)
    primary=row["machine_translated_text"]
    same["decisions"][0]["entry"].update(corrected_text=primary,changed=False)
    same["decisions"][0]["proposal_sha256"]=p.sha_text(primary)
    assert c.make_integrated(case,same,comp["messages"][0]["content"],{uid:target},v24)[0] is None


def test_fallback_profile_retains_common_cap_and_no_hidden_low_cap():
    low,cap=c.profile("proposal","L",high_budget=65536)
    high,high_cap=c.profile("proposal","H",high_budget=65536)
    assert low==("low",2048) and high==("xhigh",65536)
    assert cap==high_cap==81920
    assert c.profile("proposal","H",True,high_budget=65536)==(("xhigh",196608),212992)


def test_context_bound_includes_full_wire_not_only_source_rows():
    case={"messages":[{"role":"system","content":"instruction"},
          {"role":"user","content":"日本語"}],"schema":{"type":"object","properties":{"a":{"type":"string"}}}}
    controls,cap=c.profile("frozen","H")
    body=p.wire_body(case,"capability",controls=controls,cap=cap)
    assert c.capacity_bound(case,controls,cap,8192)==len(
        json.dumps(body,ensure_ascii=False,separators=(",",":")).encode("utf-8"))+8192

def test_restore_primary_preserves_retained_neighbor_evidence():
    original={"utterance_id":"a","source_text":"source","accepted_source_context":{"original":True}}
    final={"utterance_id":"a","source_text":"source","machine_translation":"primary",
           "accepted_source_context":{"later":True}}
    restored=c.restore_primary([original],{"a":final})
    assert restored==[{**original,"machine_translation":"primary"}]
    assert "machine_translation" not in original

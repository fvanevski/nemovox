"""CPU-only admission and producer contract tests for #114."""
from importlib.util import spec_from_file_location,module_from_spec
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import json

import pytest

ROOT=Path(__file__).resolve().parents[1]
SPEC=spec_from_file_location("issue114_qualification",ROOT/".handoff/issue-114/qualification.py")
Q=module_from_spec(SPEC); SPEC.loader.exec_module(Q)


def test_frozen_synthetic_complete_population_and_key_separation():
    controls=Q.read(Q.HERE/"qualification-controls.json")
    keys=Q.read(Q.HERE/"qualification-keys.json")
    pool,contexts=Q.synthetic_inputs(controls)
    assert len(Q.connected_units.groups(pool["rows"]))==16
    assert len(contexts)==8
    assert sum(len(g)>1 for g in Q.connected_units.groups(pool["rows"]))==1
    assert len(pool["literals"])==2
    assert all("key" not in item for item in controls["pools"]+controls["contexts"])
    assert keys["pools"]==[x["id"] for x in controls["pools"]]
    assert keys["contexts"]==[x["id"] for x in controls["contexts"]]
    assert Q.is_sha(keys["sha256"]) and not any("key" in x for x in controls["pools"])
    assert all(c["grade_target"] in c["targets"] for c in contexts)
    assert all("key" not in json.dumps(c["fixed"]) for c in [pool,*contexts])
    assert contexts[2]["rows"][1]["source_text"]==contexts[3]["rows"][1]["source_text"]


def test_context_fixture_observation_is_bound_and_distant_is_not_admitted():
    _,contexts=Q.synthetic_inputs(Q.read(Q.HERE/"qualification-controls.json"))
    for c in contexts[2:]:
        provider=Q.FixtureProvider(c)
        receipt=provider.collect("anchor",{"kind":"visual","reference_id":"anchor",
                     "question":"What visible writing is present?","focus":"text"})
        assert receipt["status"]=="observed"
        cap,=receipt["visible_text"]
        assert cap["related_occurrence_ids"]==["anchor"] and not cap["independently_confirmed"]
        rows=[Q._entry(r,i) for i,r in enumerate(c["rows"])]
        frozen=Q.review_literal_context.freeze([receipt],rows,["target"],Q.digest(provider.identity))
        assert bool(frozen["observations"])==(c["label"]!="same-batch-distant")
        assert not Q.review_literal_context.freeze([receipt],rows,["target"],"f"*64)["observations"]


def test_natural_sampling_is_fixed_complete_owner_geometry():
    rows=[Q.authored_row(str(i),"甲。","Text.",i,1+10*i,2+10*i,str(i)) for i in range(30)]
    chosen=Q.spread_groups(rows)
    assert len(chosen)==12 and chosen[0]=="0" and chosen[-1]=="29"
    for row in rows:
        row["translated_text"]="Changed selected English"
    assert Q.spread_groups(rows)==chosen
    with pytest.raises(ValueError):
        Q.spread_groups(rows[:11])


def test_budget_and_dispatch_failure_are_fail_closed(tmp_path,monkeypatch):
    ledger=Q.Ledger(); tmp_path.chmod(0o700)
    calls=[]
    class Client:
        def complete_without_recovery(self,**kwargs):
            calls.append(kwargs)
            raise OSError("unknown dispatch")
    client=Q.SingleAttempt(Client(),tmp_path,ledger,"synthetic")
    wire={"messages":[{"role":"user","content":"Test."}],"max_tokens":3072,
          "temperature":0.0,"thinking_budget":1024,"reasoning_effort":"high",
          "response_format":{"type":"json_schema","schema":{"type":"object","properties":{},
                             "additionalProperties":False}}}
    with pytest.raises(OSError):
        client.complete(**wire)
    assert ledger.stopped and ledger.unknown==1 and ledger.reserved["synthetic"]==1
    assert (tmp_path/"native-001"/"intent.json").is_file()
    with pytest.raises(ValueError):
        client.complete(**wire)
    assert len(calls)==1


def test_packet_covers_private_payloads_and_cannot_repack(tmp_path):
    root=tmp_path/"root"; root.mkdir(mode=0o700)
    for name in ("private","public"):
        (root/name).mkdir(mode=0o700)
    Q.write_new(root/"private"/"plan.json",{"synthetic":True})
    Q.pack(SimpleNamespace(root=root))
    packet=Q.read(root/"public"/"private-packet.json")
    assert packet["members"]==2 and packet["sha256"]==Q.sha_file(root/"central-114-review.tar.gz")
    with pytest.raises(ValueError):
        Q.pack(SimpleNamespace(root=root))


def test_text_visual_and_cached_receipts_join_without_double_charge():
    from types import SimpleNamespace
    def receipt(session,n):
        from scripts.native_cost_receipt import cost_receipt
        fields=("session_id","client_request_id","response_id","http_request_id",
          "request_sha256","response_sha256","native_log_sha256","native_start_sha256",
          "native_request_id","engine_request_id","max_tokens","thinking_budget_sent",
          "reasoning_effort_sent","stop_reason","prompt_tokens","uncached_prompt_tokens",
          "cached_prompt_tokens","output_tokens","computed_prefill_tokens","model_thinking_tokens",
          "thinking_control_tokens","reported_thinking_tokens","wall_s")
        r={k:n for k in fields}
        r["session_id"]=session
        return cost_receipt(r)
    a,b,c=receipt("fresh",1),receipt("fresh",2),receipt("old",1)
    def obs(r):
        return {"kind":"visual","model_receipt":{"completion_attempts":[r]}}
    bounded=SimpleNamespace(receipts=[a,b],visual_receipts=[b])
    report={"native_attempts":[a],"supplementary_evidence":[obs(b),obs(b),obs(c)]}
    assert Q.accounting_join(report,bounded,[obs(c)])=={
        "text_native":1,"visual_native":1,"historical_visual_reused":1,"repeated_visual_references":1}
    with pytest.raises(ValueError,match="Unbound retained"):
        Q.accounting_join(report,bounded,[])
    with pytest.raises(ValueError,match="Unjoined actual"):
        Q.accounting_join({"native_attempts":[a],"supplementary_evidence":[]},bounded,[])


def test_conditional_absent_natural_cohort_has_no_substitute(tmp_path):
    tmp_path.chmod(0o700)
    inventory=tmp_path/"inventory.json"
    Q.write_new(inventory,{"schema":"nemovox-114-natural-inventory/v1","jobs":[],
                           "unavailability_reason":"Fixture: no unexposed retained families"})
    assert Q.natural_inputs(inventory)==[]

"""Scoped tests for shared transport and frozen B/D response semantics."""
import json
from copy import deepcopy

import pytest

from nvidia_transcribe import basalt_messages_client as native
from nvidia_transcribe.review_execution import comparison_ownership
from scripts import structured_comparison_diagnostic as diagnostic
from scripts import comparison_order_diagnostic as transport
from scripts import novel_comparison as novel
from test_novel_comparison import fixture_arms
from test_comparator_ownership_experiment import reply
from review_fakes import assessment


def response_for(arms,arm):
    selected=arms[arm]
    aliases,_,_=comparison_ownership(json.loads(selected["messages"][-1]["content"]),arms["B"]["schema"])
    values={key:assessment("proposal","Exact fixture reason") for key in aliases}
    if arm=="D":
        for item in values.values():
            for f in item["findings"]:
                f.update(criterion_type="readability" if f["dimension"]=="readability" else "predicate",
                         materiality="immaterial",original_basis="Old basis",proposal_basis="New basis")
    raw=b"fixture-native-response"
    response=reply(json.dumps({"decisions":values}))
    task={"arm":arm,"input":selected,"wire_sha256":native.sha(transport.wire_bytes(selected))}
    response["_client_request_diagnostics"]={"protocol":"basalt_anthropic_messages","completion_attempts":[{
        "request_sha256":task["wire_sha256"],"response_sha256":native.sha(raw),
        "max_tokens":8192,"thinking_budget_sent":1024,"reasoning_effort_sent":"xhigh",
        "response_format_sent":True}]}
    return response,task,raw


def test_structured_transport_preserves_extended_evidence_and_strict_selection():
    arms=fixture_arms()
    r,t,raw=response_for(arms,"B")
    b=transport.evaluate_response(r,t,raw)
    r,t,raw=response_for(arms,"D")
    d=diagnostic.evaluate_d(r,t,raw,base_schema=arms["B"]["schema"])
    assert b["state"]==d["state"]=="complete"
    assert b["decoded"]==d["decoded"] and b["members"]==d["members"]
    assert set(d["extended_findings"])==set(d["decoded"])
    assert all(f["materiality"]=="immaterial" for v in d["extended_findings"].values() for f in v["findings"])
    with pytest.raises(ValueError,match="identity or controls"):
        diagnostic.evaluate_d(r,t,b"tampered",base_schema=arms["B"]["schema"])


def test_invalid_d_terminal_is_retained_without_partial_decisions():
    arms=fixture_arms()
    r,t,raw=response_for(arms,"D")
    r["choices"][0]["finish_reason"]="length"
    d=diagnostic.evaluate_d(r,t,raw,base_schema=arms["B"]["schema"])
    assert d["state"]=="invalid_terminal" and d["decoded"]==d["extended_findings"]=={}
    r,t,raw=response_for(arms,"D")
    data=json.loads(r["choices"][0]["message"]["content"])
    next(iter(data["decisions"].values()))["findings"][0]["materiality"]="invalid"
    r["choices"][0]["message"]["content"]=json.dumps(data)
    assert diagnostic.evaluate_d(r,t,raw,base_schema=arms["B"]["schema"])["state"]=="invalid_terminal"


def test_exact_schedule_ignores_reference_data():
    arms=fixture_arms()
    wire={k:native.sha(transport.wire_bytes(v)) for k,v in arms.items()}
    records=[{"language":lang,"owners":n,"arms":arms,"wire":wire,"request_sha256":lang,
              "labels":{"secret":"must not enter input"}} for lang,n in (("ja",12),("zh",11))]
    tasks=diagnostic.build_schedule(records)
    assert [(x["language"],x["arm"]) for x in tasks]==[("ja","B"),("ja","D"),("zh","D"),("zh","B")]
    assert all(x["input"]==arms[x["arm"]] for x in tasks)
    assert "must not enter input" not in json.dumps(tasks)
    with pytest.raises(ValueError,match="cohort"):
        diagnostic.build_schedule(records[::-1])


def test_terminal_identity_mismatch_stops(tmp_path):
    att={"request_sha256":"req","response_sha256":"resp","client_request_id":"id",
         "response_id":"response","native_session":"session","max_tokens":8192,"stop_reason":"end_turn"}
    terminal={"schema":"basalt-native-terminal/v1","receipt":att,
              "intent":{k:att[k] for k in ("request_sha256","client_request_id","native_session","max_tokens")}}
    (tmp_path/".diagnostic.json.basalt-terminal").write_text(json.dumps(terminal))
    dest=tmp_path/"attempt-01";dest.mkdir()
    diagnostic.preserve_terminal(tmp_path,dest,att)
    assert json.loads((dest/"native-terminal.json").read_text())==terminal
    with pytest.raises(ValueError,match="terminal mismatch"):
        diagnostic.preserve_terminal(tmp_path,dest,{**att,"response_id":"changed"})


def test_execute_one_accepts_explicit_evaluator_without_changing_wire(tmp_path,monkeypatch):
    arms=fixture_arms()
    r,t,raw=response_for(arms,"D")
    seen=[]
    def read(http,method,path,**kwargs):
        seen.append(kwargs["content"])
        return 200,raw
    monkeypatch.setattr(native,"read_response",read)
    class Fake:
        def complete(self,**kw):
            assert "retry_max_tokens" not in kw
            native.read_response(None,"POST","/v1/messages",content=transport.wire_bytes(t["input"]))
            return r
    from functools import partial
    result=transport.execute_one(Fake(),t,tmp_path/"attempt",
                                 evaluator=partial(diagnostic.evaluate_d,base_schema=arms["B"]["schema"]))
    assert seen==[transport.wire_bytes(t["input"])] and result["state"]=="complete"
    assert (tmp_path/"attempt"/"response.http.json").read_bytes()==raw
    assert json.loads((tmp_path/"attempt"/"decision-receipt.json").read_text())["extended_findings"]==result["extended_findings"]


def test_private_label_bytes_are_admitted_before_generation(tmp_path,monkeypatch):
    from scripts.semantic_evidence import private_bundle
    from hashlib import sha256
    # This test exercises exact-file admission on a six-member bundle.
    bundle=tmp_path/"six"
    private_bundle(bundle,{f"fixture-{i}.json":{"i":i} for i in range(6)}, {})
    identities={p.name:sha256(p.read_bytes()).hexdigest() for p in bundle.iterdir()}
    label=tmp_path/"labels.json"
    label.write_text('{"reference":"never a generation input"}')
    label.chmod(0o600)
    spec={"files":identities,"labels":sha256(label.read_bytes()).hexdigest()}
    docs, labels=diagnostic.verified_documents(bundle,label,spec)
    assert len(docs)==7 and labels["reference"]=="never a generation input"
    label.write_text('{"reference":"changed"}')
    with pytest.raises(ValueError,match="Frozen input digest mismatch"):
        diagnostic.verified_documents(bundle,label,spec)

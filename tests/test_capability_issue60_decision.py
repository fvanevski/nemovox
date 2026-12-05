"""Regression witnesses for the narrow decision-completion profile."""
from copy import deepcopy
import pytest
from scripts.capability_issue60_decision import cap_config, cap_projection, contract, select_cap
from scripts.capability_c11 import mt_config
from scripts.capability_specialist_worker import translation_engine_kwargs, translation_payload

def data():
    source={"requests":[]};rows={}
    for n in range(124):
        rid=str(n); req={"task":"direct","direction":"zh-en" if n<29 else "fr-en","owners":[{"id":rid,"source":"text"}]}
        source["requests"].append({"id":rid,"request":req})
        finish="length" if n<4 else "stop"
        rows[rid]={"state":"invalid_receipt" if n<4 else "succeeded",
            "receipt":{"response":{"row":{"finish_reason":finish,"output_tokens":128 if n<4 else 3,
                        "prompt_ids_sha256":"p","native_request":{**req,"max_tokens":128},"text":"x"}}}}
    return source,rows

def test_cap_profile_changes_only_output_budget():
    c=contract();old=mt_config("plamo");new=cap_config(c)
    assert new["settings"]=={**old["settings"],"max_tokens":256}
    assert old["settings"]["max_tokens"]==128
    p={"arm":"plamo-nvfp4","profile":new["id"],"settings":new["settings"],
       "publisher_code_approved":True,"model_path":"/model"}
    assert "max_tokens" not in translation_engine_kwargs(p)
    p["settings"]={**p["settings"],"temperature":0.5}
    with pytest.raises(ValueError):translation_engine_kwargs(p)

def test_frozen_selection_exact_failures_and_controls():
    s,r=data();c=contract()
    items=select_cap(s,r,c)
    assert [i["id"] for i in items[:4]]==["0","1","2","3"]
    assert len(items)==8 and len({i["id"] for i in items})==8
    assert items==select_cap(s,r,c)
    assert all(i["request"]["direction"]=="zh-en" for i in items)
    r["0"]["receipt"]["response"]["row"]["finish_reason"]="stop"
    with pytest.raises(ValueError):select_cap(s,r,c)

def cap_projection_fixture():
    source,baseline=data()
    c=contract()
    items=select_cap(source,baseline,c)
    plan={"requests":items,"adapter":cap_config(c)}
    new={i["id"]:deepcopy(baseline[i["id"]]) for i in items}
    for item in items:
        receipt=new[item["id"]]["receipt"]
        native=receipt["response"]["row"]
        native["native_request"]["max_tokens"]=256
        native["finish_reason"]="stop"
        if item["kind"]=="length_failure":
            native["output_tokens"]=150
        receipt["observed"]={"submitted_settings":deepcopy(plan["adapter"]["settings"])}
        receipt["metrics"]={"output_tokens":native["output_tokens"]}
        receipt["result"]={"owners":[o["id"] for o in item["request"]["owners"]],"text":native["text"]}
        new[item["id"]]["state"]="succeeded"
    return plan,baseline,new

def test_cap_projection_accepts_matched_complete_receipts():
    plan,baseline,new=cap_projection_fixture()
    result=cap_projection(plan,baseline,new)
    assert result["groups"]=={
        "length_failure":{"planned":4,"succeeded":4,"same_native_prompt":4,"finish_stop":4,"valid_output":4},
        "control":{"planned":4,"succeeded":4,"same_native_prompt":4,"finish_stop":4,"valid_output":4,"unchanged_text":4},
    }
    assert result["semantic_assessment"]=="NOT_ASSESSED"
    assert result["qualification"] is False
    assert baseline["0"]["receipt"]["response"]["row"]["native_request"]["max_tokens"]==128
    assert baseline["0"]["receipt"]["response"]["row"]["finish_reason"]=="length"

@pytest.mark.parametrize("change,error",[
    ("prompt_ids","cap_prompt_drift"),
    ("native_request","cap_prompt_drift"),
    ("native_budget","cap_prompt_drift"),
    ("submitted_settings","cap_settings_receipt"),
    ("output_bound","cap_output_bound"),
])
def test_cap_projection_rejects_prompt_drift(change,error):
    plan,baseline,new=cap_projection_fixture()
    receipt=new["0"]["receipt"]
    native=receipt["response"]["row"]
    if change=="prompt_ids":
        native["prompt_ids_sha256"]="different"
    elif change=="native_request":
        native["native_request"]["direction"]="ja-en"
    elif change=="native_budget":
        native["native_request"]["max_tokens"]=128
    elif change=="submitted_settings":
        receipt["observed"]["submitted_settings"]["temperature"]=0.5
    elif change=="output_bound":
        native["output_tokens"]=257
    with pytest.raises(ValueError,match=error):
        cap_projection(plan,baseline,new)

def test_cap_projection_keeps_length_failure_and_control_change_visible():
    plan,baseline,new=cap_projection_fixture()
    row=new["0"]
    row["state"]="invalid_receipt"
    row["receipt"]["response"]["row"]["finish_reason"]="length"
    row["receipt"]["response"]["row"]["output_tokens"]=256
    row["receipt"]["metrics"]["output_tokens"]=256
    row["receipt"]["result"]={}
    control=next(i for i in plan["requests"] if i["kind"]=="control")
    receipt=new[control["id"]]["receipt"]
    receipt["response"]["row"]["text"]="different"
    receipt["result"]["text"]="different"
    result=cap_projection(plan,baseline,new)
    assert result["groups"]["length_failure"]["invalid_receipt"]==1
    assert result["groups"]["length_failure"]["finish_length"]==1
    assert result["groups"]["length_failure"]["valid_output"]==3
    assert result["groups"]["control"]["changed_text"]==1
    assert result["groups"]["control"]["unchanged_text"]==3

def test_context_budget_is_actual_output_cap(monkeypatch):
    import scripts.capability_specialist_worker as worker
    monkeypatch.setattr(worker,"plamo_request",lambda req,arm:{"prompt":"x","stop":[]})
    class Tokenizer:
        def encode(self,*args,**kw):return [1]*1800
    native,_,_=translation_payload({},"plamo-nvfp4",Tokenizer(),128)
    assert native["max_tokens"]==128
    class ShortTokenizer:
        def encode(self,*args,**kw):return [1]*10
    native,ids,stop=translation_payload({},"plamo-nvfp4",ShortTokenizer(),256)
    assert native["max_tokens"]==256 and ids==[1]*10 and stop==[]
    with pytest.raises(ValueError):translation_payload({},"plamo-nvfp4",Tokenizer(),256)

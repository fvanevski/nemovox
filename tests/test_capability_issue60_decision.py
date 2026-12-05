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

def test_cap_projection_rejects_prompt_drift():
    s,r=data();c=contract();items=select_cap(s,r,c)
    plan={"requests":items,"adapter":cap_config(c)}
    new={i["id"]:deepcopy(r[i["id"]]) for i in items}
    for r in new.values():
        r["receipt"]["response"]["row"]["native_request"]["max_tokens"]=256
    new["0"]["receipt"]["response"]["row"]["prompt_ids_sha256"]="different"
    with pytest.raises(ValueError,match="cap_prompt_drift"):cap_projection(plan,r,new)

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

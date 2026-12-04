import json
from copy import deepcopy
import pytest
from scripts.capability_c8_runtime import choice_result,basalt_payload,basalt_receipt,c8_contract
from scripts.capability_c8_evidence import authored,probe_rows,choose_natural,qe_requests,reason_plan,receipt_row
from scripts.capability_c8 import release_check
from scripts.capability_eval import digest
from scripts.capability_c7 import MODELS

def test_authored_matches_and_full_reversal():
    rows=authored()
    assert len(rows)==36
    for a,b in zip(rows[::2],rows[1::2],strict=True):
        assert a["specimen"]==b["specimen"]
        assert a["request"]["owners"]==b["request"]["owners"]
        assert a["request"]["options"]["A"]==b["request"]["options"]["B"]
        assert a["mapping"]["A"]==b["mapping"]["B"]
    assert len({r["id"] for r in rows})==36

def test_probe_repeats_and_mixed_length():
    a,b,c,d=probe_rows()
    assert a["request"]==c["request"] and a["expected"]==c["expected"]=="A"
    assert b["expected"]==d["expected"]=="B"
    assert len(b["request"]["owners"][0]["source"])>100*len(a["request"]["owners"][0]["source"])

def test_strict_answer_and_native_payload():
    req=probe_rows()[0]["request"];cfg=c8_contract()["basalt"];body=basalt_payload(req,cfg)
    assert body["reasoning_budget_tokens"]==1024 and body["max_tokens"]==1536 and body["temperature"]==0
    assert choice_result(req,'{"choice":"A"}')["choice"]=="A"
    assert choice_result(req,'<think>private</think>{"choice":"A"}')["choice"]=="A"
    for content in ('text {"choice":"A"}','{"choice":"A","choice":"B"}','{"choice":"C"}',
                    '{"choice":[]}','<think>{"choice":"A"}','{"choice":"A","other":1}'):
        assert choice_result(req,content)=={}
    native={"model":"chat","choices":[{"finish_reason":"stop","message":{"content":'{"choice":"A"}',"reasoning_content":"private"}}],
            "usage":{"prompt_tokens":10,"completion_tokens":4}}
    assert basalt_receipt(req,body,native,1)["result"]["choice"]=="A"
    assert basalt_receipt(req,body,{**native,"model":"wrong"},1)["result"]=={}
    native["choices"][0]["finish_reason"]="length"
    assert basalt_receipt(req,body,native,1)["result"]=={}

def test_private_selection_is_candidate_only():
    rows={m:{} for m in MODELS[1:]};cohort={"records":[]}
    for lang in ("fr","ja","zh"):
        for n in range(40):
            rid=lang+str(n);cohort["records"].append({"id":rid,"direction":lang+"-en","source":"source"+rid,"reference":"NEVER_IN_REQUEST"})
            for j,m in enumerate(MODELS[1:]):
                rows[m][rid]={"state":"succeeded","receipt":{"result":{"text":("hello "+rid if j==0 else "other "+rid)}}}
    a,cov=choose_natural(cohort,rows)
    assert len(a)==36 and all(x["high_disagreement"]==8 and x["other_disagreement"]==4 for x in cov.values())
    assert "NEVER_IN_REQUEST" not in json.dumps(a)
    changed=deepcopy(cohort)
    for r in changed["records"]:r["reference"]="different"
    assert choose_natural(changed,rows)==(a,cov)
    assert len(qe_requests({"requests":a}))==72
    assert all("reference" not in x["request"] for x in qe_requests({"requests":a}))
    assert choose_natural({"records":list(reversed(cohort["records"]))},rows)==(a,cov)

def test_release_binds_code_and_policy():
    c=c8_contract();code="a"*40
    r={"schema":"nemovox-issue59-c8-release/v1","code_sha":code,"contract_sha256":digest(c),
       "authored_requests_sha256":digest(authored()),"probe_requests_sha256":digest(probe_rows())}
    release_check(r,digest(r),code,c)
    with pytest.raises(ValueError,match="c8_release_binding"):release_check(r,"b"*64,code,c)


def test_health_and_partial_dispositions(tmp_path):
    from scripts.capability_c8_runtime import health_ready
    from scripts.capability_c8_evidence import reason_state
    from scripts.capability_eval import write_private
    assert health_ready("OK") and health_ready({"status":"ok","loading":False})
    assert not health_ready({"status":"loading"}) and not health_ready({"status":"ok","model_loading":True})
    assert not health_ready({}) and not health_ready({"status":"ok","ready":False})
    item={**probe_rows()[0],"kind":"natural"}
    assert reason_state(tmp_path,item,{},None)=="not_attempted"
    assert reason_state(tmp_path,item,{},{"probe_gate_passed":False})=="skipped_probe_gate"
    write_private(tmp_path/(item["id"]+".attempt"),{"request_sha256":digest(item["request"])})
    assert reason_state(tmp_path,item,{},None)=="attempted_no_receipt"


def test_exact_listener_ownership_and_loopback():
    from scripts.capability_c8_runtime import verify_listeners
    row='LISTEN 0 128 127.0.0.1:8001 0.0.0.0:* users:(("server",pid=123,fd=4))'
    verify_listeners([row],8001,lambda pid:pid==123)
    for rows,owned in [([],lambda p:True),([row.replace("127.0.0.1:","0.0.0.0:")],lambda p:True),
                       ([row],lambda p:False),([row.split(" users:")[0]],lambda p:True)]:
        with pytest.raises(ValueError):
            verify_listeners(rows,8001,owned)

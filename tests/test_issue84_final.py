import json
from copy import deepcopy

import pytest

from scripts import issue84_grounding as g, issue84_media as media, qualify_issue84_final as driver


def response(value, *, stop="end_turn", complete=True, terminated=True, raw=None, native_id="r1"):
    attempt = {"stop_reason": stop, "constraint_complete": complete, "constraint_terminated": terminated,
               "native_finish_reason": "output_limit" if stop=="max_tokens" else "stop_token",
               "session_id": "s1", "native_request_id": native_id, "uncached_prompt_tokens": 10,
               "output_tokens": 12, "wall_s": 0.1}
    return {"choices":[{"finish_reason":"length" if stop=="max_tokens" else "stop",
                        "message":{"content":json.dumps(value) if raw is None else raw}}],
            "_client_request_diagnostics":{"native_stop_reason":stop,"completion_attempts":[attempt]}}


def allocation(owners):
    return {"allocations": {uid:{"english":"Test English.","speaker":{"status":"unknown","referent":""},
                                 "addressee":{"status":"unknown","referent":""}} for uid in owners}}


def test_frozen_geometry_and_counterfactual():
    p = driver.control_plan()
    assert len(p["cases"]) == 12 and len(p["jobs"]) == 42 and p["physical_count"] == 25
    assert all(g.digest(j["request"]) == j["request_sha256"] for j in p["jobs"])
    a,b = p["cases"][8:10]
    assert a["rows"] == b["rows"] and a["target_scopes"] == b["target_scopes"]
    assert g.grounding_job(a,"local")["request"] == g.grounding_job(b,"local")["request"]
    assert g.project(a,"scoped")["u1"]["included"][0]["id"] == "h1"
    assert g.project(b,"scoped")["u1"]["included"][0]["id"] == "h2"
    for c in p["cases"]:
        original = deepcopy(c)
        for arm in g.ARMS:
            job = g.grounding_job(c,arm)
            payload = json.loads(job["request"]["messages"][1]["content"])
            assert payload["source_rows"] == c["rows"] and payload["target_ids"] == c["targets"]
            assert set(payload) == {"language","source_rows","target_ids","target_scopes","advisory_observations"}
        assert c == original


@pytest.mark.parametrize("case_id", ["P01","P02","P03","P04","M01","M02"])
def test_cross_scene_positive_vs_strict(case_id):
    c = next(c for c in g.cohort() if c["id"]==case_id)
    assert len(g.project(c,"scoped")["u1"]["included"]) == 1
    assert g.project(c,"same_scene")["u1"]["included"] == []
    assert g.grounding_job(c,"scoped")["request_sha256"] != g.grounding_job(c,"same_scene")["request_sha256"]


@pytest.mark.parametrize("case_id", ["A01","A02","A03","A04","N01","N02"])
def test_adverse_and_unknown_withheld_not_speech(case_id):
    c = next(c for c in g.cohort() if c["id"]==case_id)
    assert not any(x["included"] for x in g.project(c,"scoped").values())
    assert g.grounding_job(c,"scoped")["targets"] == c["targets"]
    assert all(x["included"] for uid,x in g.project(c,"unscoped").items() if uid=="u1")


def test_scope_and_owner_validation():
    c = g.cohort()[0]
    c["hints"][0]["targets"] = ["missing"]
    with pytest.raises(ValueError):
        g.project(c,"scoped")
    c = g.cohort()[0]
    c["target_scopes"]["u1"]["status"] = "unknown"
    with pytest.raises(ValueError):
        g.project(c,"scoped")


def test_dual_terminal_assessment():
    j = g.grounding_job(g.cohort()[-1],"scoped")
    value = allocation(j["targets"])
    ok = g.decode(j,response(value))
    assert ok["terminal_valid"] and ok["semantic_available"]
    raw = json.dumps(value) + " "*3000
    shadow = g.decode(j,response(value,stop="max_tokens",terminated=False,raw=raw))
    assert not shadow["terminal_valid"] and shadow["semantic_available"] and shadow["trailing_chars"]==3000
    assert shadow["payload"]==value and shadow["payload_status"]=="diagnostic_only_output_limit"
    for r in (response(value,stop="max_tokens",complete=False,terminated=False,raw=raw),
              response(value,stop="max_tokens",terminated=False,raw=json.dumps(value)[:-1]),
              response(value,stop="max_tokens",terminated=False,raw=json.dumps(value)+"{}"),
              response(value,terminated=False),
              response(value,raw='{"allocations":{},"allocations":{}}')):
        assert not g.decode(j,r)["semantic_available"]
    bad = deepcopy(value); bad["allocations"].pop(j["targets"][0])
    assert not g.decode(j,response(bad))["semantic_available"]
    bad = deepcopy(value); bad["allocations"][j["targets"][0]]["speaker"]["referent"]="name"
    assert not g.decode(j,response(bad))["semantic_available"]
    bad["allocations"][j["targets"][0]]["speaker"]["status"]="plausible"
    assert g.decode(j,response(bad))["terminal_valid"]


def test_exact_request_reuse_and_zero_call_replay(tmp_path):
    p = driver.control_plan()
    calls = []
    def send(req):
        calls.append(g.digest(req))
        owners = req["response_format"]["schema"]["properties"]["allocations"]["required"]
        return response(allocation(owners),native_id=str(len(calls)))
    def receipt(r):
        return r["_client_request_diagnostics"]["completion_attempts"][0]
    root = tmp_path/"run"
    attempts = []
    a = driver.run_phase(p,root,attempts,dispatch=send,receipt_reader=receipt)
    before = {str(f): media.sha(f) for f in root.rglob("*") if f.is_file()}
    replay_attempts = []
    b = driver.run_phase(p,root,replay_attempts,receipt_reader=receipt)
    assert a==b and attempts==replay_attempts and len(calls)==len(set(calls))==25
    assert sum(x["reused"] for x in a)==17
    assert before=={str(f):media.sha(f) for f in root.rglob("*") if f.is_file()}
    report = driver.matched_cost(a)
    assert report["unscoped"]["equal"]==4 and report["unscoped"]["groups"]["formal"]["pairs"]==8
    assert report["unscoped"]["groups"]["formal"]["screen_pass"]
    (root/"receipts/extra.intent.json").write_text("{}")
    with pytest.raises(ValueError):
        driver.run_phase(p,root,[],receipt_reader=receipt)


def test_duplicate_native_identity_rejected(tmp_path):
    p=driver.control_plan()
    def send(req):
        owners=req["response_format"]["schema"]["properties"]["allocations"]["required"]
        return response(allocation(owners))
    with pytest.raises(ValueError,match="duplicate physical"):
        driver.run_phase(p,tmp_path/"run",[],dispatch=send,
            receipt_reader=lambda r:r["_client_request_diagnostics"]["completion_attempts"][0])


def test_matched_cost_denominators():
    p=driver.control_plan(); j=next(j for j in p["jobs"] if j["case"]=="M01" and j["arm"]=="scoped")
    other=next(x for x in p["jobs"] if x["case"]=="M01" and x["arm"]=="unscoped")
    native={"uncached_prompt_tokens":10,"output_tokens":20,"wall_s":1.0}
    a={**j,"native":native,"terminal_valid":False,"semantic_available":True}
    b={**other,"native":native,"terminal_valid":True,"semantic_available":True}
    r=driver.matched_cost([a,b])["unscoped"]["groups"]
    assert r["formal"]["pairs"]==0 and not r["formal"]["screen_pass"]
    assert r["semantic"]["pairs"]==1 and r["settled"]["pairs"]==1


def test_bridge_observed_binding_not_construction_truth(monkeypatch):
    clip={"language":"fr"}
    rows=[{"id":f"event-{i}","source_text":"actual source", "primary":"actual English", "speaker":"S0",
           "start":float(i*6),"end":float(i*6+2)} for i in range(3)]
    monkeypatch.setattr(media,"admitted_prepared",lambda *_:[(clip,rows)])
    def observed(i,domain,link,literal,valid=True):
        return {"case":"B-fr","arm":f"frame-{i}","terminal_valid":valid,"payload":{
            "domain":domain,"link":link,"literal":literal,"modality":"label" if literal else "none","readability":"clear"}}
    inputs=[observed(0,"X1","K9","actual observed literal"),observed(1,"X2","K9","competing literal"),observed(2,"X1","K9","")]
    cases,gaps=media.bridge_cases(None,None,inputs)
    c=cases[0]
    assert c["rows"]==rows and c["targets"]==["event-2"] and not gaps
    assert [h["literal"] for h in g.project(c,"scoped")["event-2"]["included"]]==["actual observed literal"]
    assert len(g.project(c,"unscoped")["event-2"]["included"])==2
    inputs[0]["terminal_valid"]=False
    cases,gaps=media.bridge_cases(None,None,inputs)
    assert not g.project(cases[0],"scoped")["event-2"]["included"] and gaps
    rows[1]["end"]=12.5
    cases,gaps=media.bridge_cases(None,None,inputs)
    assert cases==[] and gaps[0]["status"]=="BLOCKED_CROSS_WINDOW_OR_NO_TARGET"


def test_voice_admission_no_language_fallback():
    voices="Pty Language Age/Gender VoiceName File\n 5 fr-fr M French fr\n 5 zh M Mandarin zh"
    assert media.voice_for(voices,"fr")=="fr-fr"
    assert media.voice_for(voices,"zh")=="zh"
    assert media.voice_for(voices,"ja") is None


def test_budget_bounds():
    assert driver.within([],0,driver.CONTROL_LIMITS,before=True)
    assert not driver.within([],1200,driver.CONTROL_LIMITS,before=True)
    assert driver.within([],1200,driver.CONTROL_LIMITS)
    assert not driver.within([],1201,driver.CONTROL_LIMITS)


def test_exact_raw_rows_no_unrelated_log():
    start=b'{"event":"request_start"}\n'; done=b'{"event":"request_done"}\n'
    receipt={"native_start_sha256":driver.sha_bytes(start),"native_log_sha256":driver.sha_bytes(done)}
    assert driver.selected_raw_rows(b'{"event":"startup_config"}\n'+start+done,receipt)==[start,done]
    with pytest.raises(ValueError):
        driver.selected_raw_rows(start+start+done,receipt)
    with pytest.raises(ValueError):
        driver.selected_raw_rows(start+done.rstrip(),receipt)


def test_seal_exact_regular_members_and_no_fonts(tmp_path):
    from scripts import issue84_packet as packet
    root=tmp_path/"private"; root.mkdir(); (root/"media/fr").mkdir(parents=True)
    (root/"media/fr/font-local").symlink_to(tmp_path/"font")
    (root/"media/fr/frame-0.png").write_bytes(b"synthetic")
    (root/"state.json").write_text("{}")
    record=packet.verified_seal(root,tmp_path/"packet.tar.gz","a"*40,"b"*40)
    assert record["payloads"]==2 and record["members"]==3
    (root/"media/fr/forbidden").symlink_to(tmp_path/"secret")
    with pytest.raises(ValueError,match="symlink"):
        packet.inventory(root)

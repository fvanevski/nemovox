"""Stage isolation, exact candidate/owner allocation and bounded veto tests."""
from copy import deepcopy
import json
import pytest
from scripts import staged_narrative_review as s
from nvidia_transcribe.recording_context import digest


def response(x):
    return {"choices":[{"finish_reason":"stop","message":{"content":json.dumps(x)}}]}


def rows():
    return [{"id":str(i),"source_text":text,"speaker_id":"S"+str(i%2),
             "source_start":10*i,"source_end":10*i+1,"machine_translated_text":"PRIMARY "+str(i),
             "translated_text":"OLD_SELECTED", "reference":"PRIVATE_REF",
             "timestamp_provenance":{"backend":"moss_events","native_event_index":i}}
            for i,text in enumerate(["Il a promis de revenir.","Elle attend.","Il est parti.",
                       "Elle a gardé la lettre.","Il revient.","Tiens ta promesse.","Elle sourit.","La porte ferme."])]


def view():
    return s.project(rows(),"fr","a"*64)


def arcs():
    return {"arcs":[{"first_owner":"0","last_owner":"3","synopsis":"A promise was made.",
                      "claims":[{"claim":"A promise to return","citations":[{"id":"0","quote":"promis de revenir"}]}],
                      "uncertainty":""},
                     {"first_owner":"4","last_owner":"7","synopsis":"A return and reminder.",
                      "claims":[{"claim":"The earlier promise is relevant","citations":[{"id":"0","quote":"promis de revenir"},
                               {"id":"5","quote":"promesse"}]}],"uncertainty":""}]}


def test_arc_partition_and_source_only():
    v=view()
    assert "PRIMARY" not in json.dumps(s.source_view(v))
    assert "PRIVATE_REF" not in json.dumps(s.source_view(v))
    assert "OLD_SELECTED" not in json.dumps(v)
    cat=s.parse_catalog(v,response(arcs()))
    assert s.arc_for(cat,"4")["arc_id"]==s.arc_for(cat,"7")["arc_id"]
    assert s.arc_for(cat,"0")["arc_id"]!=s.arc_for(cat,"4")["arc_id"]
    assert cat["arcs"][1]["member_ids"]==["4","5","6","7"]
    assert s.catalog_metrics(v,cat)["arcs"][1]["remote_citations"]==1
    assert s.catalog_metrics(v,cat)["covered_owners"]==8


@pytest.mark.parametrize("kind",["overlap","gap","foreign","changed","uncited","short"])
def test_invalid_catalog(kind):
    data=arcs()
    if kind=="overlap": data["arcs"][1]["first_owner"]="3"
    if kind=="gap": data["arcs"][1]["first_owner"]="5"
    if kind=="foreign": data["arcs"][0]["claims"][0]["citations"][0]["id"]="foreign"
    if kind=="changed": data["arcs"][0]["claims"][0]["citations"][0]["quote"]="never promised"
    if kind=="uncited": data["arcs"][0]["claims"][0]["citations"]=[]
    if kind=="short": data["arcs"][1]["last_owner"]="6"
    if kind in ("foreign","changed","uncited"):
        cat=s.parse_catalog(view(),response(data))
        assert s.arc_for(cat,"0") is None
        assert cat["arcs"][0]["available"] is False and cat["arcs"][0]["claims"]==[]
        assert s.arc_for(cat,"4") is not None
    else:
        with pytest.raises(ValueError):
            s.parse_catalog(view(),response(data))


def pools():
    return s.candidates(view(),["5","6"],response({"5":[{"allocation":["Keep your promise."],"interpretation":"reminder"},
                 {"allocation":["Keep your promise."],"interpretation":"duplicate"},
                 {"allocation":["Stay here."],"interpretation":"other"}],"6":[]}))


def test_frozen_candidates_single_arc_and_no_generation():
    v=view()
    p=pools()
    assert list(p["5"])==["original","c1","c2"] and list(p["6"])==["original"]
    cat=s.parse_catalog(v,response(arcs()))
    a=s.selector_payload(v,p)
    b=s.selector_payload(v,p,cat)
    assert b.pop("arc")==s.arc_for(cat,"5") and b==a
    assert "arc" not in a
    with pytest.raises(ValueError,match="Mixed"):
        s.selector_payload(v,{"0":{"original":["one"]},**p},cat)
    bad={"5":[{"allocation":["one","two"],"interpretation":"wrong allocation"}]}
    with pytest.raises(ValueError):
        s.candidates(v,["5"],response(bad))


def rank():
    return s.rankings(pools(),response({"5":{"ranking":["c1","original"],"vetoes":[
      {"candidate":"c2","kind":"clear_source_contradiction","basis":"not a promise"}],"reason":"reminder",
      "narrative_use":"not_supplied","claim_ids":[]},
      "6":{"ranking":["original"],"vetoes":[],"reason":"no candidate",
           "narrative_use":"not_supplied","claim_ids":[]}}))


def test_selection_and_smoothing_never_generate():
    v=view();p=pools();r=rank()
    provisional=s.track(v,p,{o:x["choice"] for o,x in r.items()})
    assert provisional["5"]=="Keep your promise."
    assert provisional["6"]=="PRIMARY 6"
    before=deepcopy(provisional)
    group={"5":p["5"]}
    good={"5":{"rejected_prefix":["c1"],"mismatch":"incompatible_exchange",
               "neighbor_id":"4","basis":"concrete contradiction with prior exchange","unresolved":False}}
    d=s.smooth_choices(v,group,r,provisional,response(good))
    assert d["5"]["choice"]=="original" and provisional==before
    for bad in ({"rejected_prefix":["c2"]},{"neighbor_id":"absent"},{"rejected_prefix":["c1","original"]}):
        x=deepcopy(good);x["5"].update(bad)
        with pytest.raises(ValueError):
            s.smooth_choices(v,group,r,provisional,response(x))
    with pytest.raises(ValueError):
        s.track(v,p,{"5":"invented"})
    with pytest.raises(ValueError):
        s.rankings(p,response({"5":{"ranking":["c1"],"vetoes":[],"reason":"missing candidates",
                                    "narrative_use":"not_supplied","claim_ids":[]},
                               "6":{"ranking":["original"],"vetoes":[],"reason":"fine",
                                    "narrative_use":"not_supplied","claim_ids":[]}}))


def test_all_vetoed_explicit_original_fallback():
    p={"5":{"original":["primary"],"c1":["alternate"]}}
    result=s.rankings(p,response({"5":{"ranking":[],"vetoes":[
      {"candidate":c,"kind":"clear_source_contradiction","basis":"unresolved"} for c in p["5"]],
      "reason":"Neither is adequate","narrative_use":"not_supplied","claim_ids":[]}}))
    assert result["5"]["choice"]=="original" and result["5"]["all_vetoed"]


def test_research_code_has_no_production_consumers():
    import ast
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]/"src"
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node,(ast.Import,ast.ImportFrom)):
                names=[a.name for a in node.names]+[getattr(node,"module","") or ""]
                assert not any("staged_narrative_review" in n or "qualify_staged_narrative" in n for n in names)


def test_narrative_use_is_bound():
    p={"5":pools()["5"]}
    item={"ranking":["c1","original","c2"],"vetoes":[],"reason":"A reminder",
          "narrative_use":"used","claim_ids":["p1"]}
    arc=s.arc_for(s.parse_catalog(view(),response(arcs())),"5")
    assert s.rankings(p,response({"5":item}),arc)["5"]["choice"]=="c1"
    with pytest.raises(ValueError,match="Invented"):
        s.rankings(p,response({"5":item}))
    with pytest.raises(ValueError,match="Unbound"):
        s.rankings(p,response({"5":{**item,"claim_ids":["p99"]}}),arc)


def test_retained_binding_requires_every_exact_primary():
    from scripts.qualify_staged_narrative import retained_binding
    v=view()
    wire={"records":[{"messages":[{"role":"user","content":json.dumps({
        "recording_context":{"columns":["id","source","provisional_english"],
                             "dialogue":[[r["id"],r["source"],r["primary"]] for r in v["rows"]]}})}]}]}
    assert retained_binding(v,wire)["matched"]==8
    with pytest.raises(ValueError,match="incomplete"):
        retained_binding(v,{"records":[]})
    with pytest.raises(ValueError,match="conflicting"):
        retained_binding(v,{"records":[wire,{"id":"0","source_text":v["rows"][0]["source"],
                                            "machine_translated_text":"old selected"}]})


def test_complete_staged_path_with_frozen_pools(tmp_path):
    from scripts.qualify_staged_narrative import execute
    v=view()
    calls=[]
    def fake(stage,prompt,payload,schema,budget=1024):
        calls.append((stage,deepcopy(payload),schema))
        if stage=="catalog":
            assert "PRIMARY" not in json.dumps(payload)
            return response(arcs())
        if stage.startswith("generate"):
            return response({"5":[{"allocation":["Keep your promise."],"interpretation":"reminder"},
                                  {"allocation":["Remember the promise."],"interpretation":"alternative"}],
                             "6":[]})
        if stage.startswith(("B-","C-")):
            use="used" if "arc" in payload else "not_supplied"
            order=["c1","c2","original"] if use=="used" else ["original","c1","c2"]
            return response({"5":{"ranking":order,"vetoes":[],"reason":"fixture",
                                  "narrative_use":use,"claim_ids":["p1"] if use=="used" else []}})
        assert stage=="smooth-0"
        assert next(r for r in payload["local"] if r["id"]=="5")["english"]=="Keep your promise."
        return response({"5":{"rejected_prefix":["c1"],"mismatch":"duplicate_meaning",
                              "neighbor_id":"4","basis":"Controlled continuity defect","unresolved":False}})
    tmp_path.chmod(0o700)
    result=execute(fake,v,rows(),[["5","6"]],tmp_path)
    assert result["choices"]=={"B":{"5":"original","6":"original"},
                               "C":{"5":"c1","6":"original"},
                               "D":{"5":"c2","6":"original"}}
    assert result["tracks"]["D"]["5"]=="Remember the promise."
    assert result["tracks"]["D"]["0"]=="PRIMARY 0"
    assert [x[0] for x in calls]==["catalog","generate-0","B-0-0","C-0-0","smooth-0"]
    assert calls[2][2]==calls[3][2]
    p=deepcopy(calls[3][1]);p.pop("arc")
    assert p==calls[2][1]


def test_control_antecedent_is_remote():
    from scripts.qualify_staged_narrative import control_fixture
    _,v,arc,p=control_fixture()
    assert "u00" not in {r["id"] for r in s.selector_payload(v,p)["local"]}
    assert arc["claims"][0]["citations"][0]["id"]=="u00"


def test_old_audit_bound_to_known_originals():
    from scripts.staged_narrative_evidence import OLD, recover
    assert set(OLD)=={"fr-full","fr-bounded-1024"}
    with pytest.raises((OSError,ValueError)):
        recover("/nonexistent/73-evidence","fr-full")


def test_smoothing_retains_unresolvable_candidate_explicitly():
    v=view();p={"5":pools()["5"]}
    r={"5":{"ranking":["c1"],"choice":"c1"}}
    provisional=s.track(v,p,{"5":"c1"})
    verdict={"5":{"rejected_prefix":[],"mismatch":"referent_discontinuity",
                  "neighbor_id":"4","basis":"No admissible alternative resolves it","unresolved":True}}
    assert s.smooth_choices(v,p,r,provisional,response(verdict))["5"]["choice"]=="c1"
    verdict["5"]["unresolved"]=False
    with pytest.raises(ValueError):
        s.smooth_choices(v,p,r,provisional,response(verdict))


def test_connected_allocation_is_one_owner():
    from nvidia_transcribe import connected_units as cu
    data=rows()
    data[0]["source_text"]="Si tu viens"
    data[1]["source_text"]="nous partirons."
    data[1]["speaker_id"]=data[0]["speaker_id"]
    data[1]["source_start"]=1.1
    data[1]["source_end"]=2.0
    joint=cu.request_record(data[:2],[])
    joint.update(joint_mt="If you come, we will leave.",joint_input_tokens=12)
    for row in data[:2]:
        row["translation_unit_candidate"]=deepcopy(joint)
    v=s.project(data,"fr","a"*64)
    assert s.ownermap(v)["0"]==["0","1"] and "1" not in s.ownermap(v)
    with pytest.raises(ValueError):
        s.candidates(v,["0"],response({"0":[{"allocation":["incomplete"],"interpretation":"bad"}]}))
    pool=s.candidates(v,["0"],response({"0":[{"allocation":["If you come,","we'll leave."],"interpretation":"conditional"}]}))
    track=s.track(v,pool,{"0":"c1"})
    assert (track["0"],track["1"],track["2"])==("If you come,","we'll leave.","PRIMARY 2")


def test_retained_geometry_conflict_fails_closed():
    from scripts.qualify_staged_narrative import retained_binding
    v=view()
    records=[{"id":r["id"],"source_text":r["source"],"machine_translated_text":r["primary"],
              "speaker_id":r["speaker"],"source_start":r["start"],"source_end":r["end"]} for r in v["rows"]]
    assert retained_binding(v,records)["geometry_matched"]==8
    records[0]["source_end"]+=1
    with pytest.raises(ValueError,match="speaker/timing"):
        retained_binding(v,records)


def test_blinded_assessment_binds_exact_pool_and_reports_tradeoffs():
    from scripts.qualify_staged_narrative import blind_package
    from scripts.staged_narrative_evidence import assess,DIMENSIONS
    v=view()
    p={"5":pools()["5"]}
    plan={"view":v}
    choices={"B":{"5":"original"},"C":{"5":"c1"},"D":{"5":"c1"}}
    tracks={a:s.track(v,p,c) for a,c in choices.items()}
    tracks["A"]=tracks["B"]
    seal={"plan_sha256":digest(plan),"result":{"pools":p,"choices":choices,"tracks":tracks}}
    sh=digest(seal)
    questions,mapping=blind_package(v,seal["result"],sh)
    ratings={"questions_sha256":digest(questions),"assessor_kind":"independent_human",
             "blinded_to_arm_reasons_arcs":True,"source_and_english_competence":True,
             "assessor_id":"synthetic-test-assessor",
             "tracks":{k:{"5":{**{d:"adequate" for d in DIMENSIONS},
                 "overall":"material_defect" if a in ("A","B") else "adequate"}}
                 for k,a in mapping["tracks"].items()},
             "candidates":{k:"adequate" if x["candidate"]=="c1" else "material_defect"
                 for k,x in mapping["candidates"].items()}}
    output=assess(seal,sh,plan,questions,mapping,ratings)
    assert output["comparisons"]["B_to_C"]["material_gain"]==1
    assert output["candidate_opportunity"]["candidate_better_than_primary"]==1
    assert output["candidate_opportunity"]["C_best_available"]==1
    wrong=deepcopy(mapping)
    wrong["tracks"].pop(next(iter(wrong["tracks"])))
    with pytest.raises(ValueError,match="Blinded mapping"):
        assess(seal,sh,plan,questions,wrong,ratings)


@pytest.mark.parametrize("n",[599,600,601,632])
def test_selector_length_contract_at_boundary(n):
    p={"5":pools()["5"]}
    schema=s.selector_schema(p)["properties"]["5"]["properties"]
    assert schema["reason"]==s.text_schema()
    assert schema["vetoes"]["items"]["properties"]["basis"]==s.text_schema()
    for field in ("reason","basis"):
        item={"ranking":["c1","original"],"vetoes":[{"candidate":"c2",
              "kind":"clear_source_contradiction","basis":"clear defect"}],
              "reason":"plausible","narrative_use":"not_supplied","claim_ids":[]}
        if field=="reason":
            item["reason"]="é"*n
        else:
            item["vetoes"][0]["basis"]="é"*n
        if n<=600:
            assert s.rankings(p,response({"5":item}))["5"]["choice"]=="c1"
        else:
            with pytest.raises(ValueError,match="length or content"):
                s.rankings(p,response({"5":item}))


def test_all_generated_text_bounds_match_wire_and_prompt():
    arc=s.ARC_SCHEMA["properties"]["arcs"]["items"]["properties"]
    claim=arc["claims"]["items"]["properties"]
    assert arc["synopsis"]==s.text_schema(s.MAX_SYNOPSIS)
    assert arc["uncertainty"]==s.text_schema(allow_empty=True)
    assert claim["claim"]==s.text_schema()
    assert claim["citations"]["items"]["properties"]["quote"]==s.text_schema(s.MAX_QUOTE)
    v=view()
    schema=s.candidate_schema(v,["5"])["properties"]["5"]["items"]["properties"]
    assert schema["interpretation"]==s.text_schema()
    assert schema["allocation"]==s.arr(s.text_schema(),1,1)
    for prompt in (s.GENERATOR,s.ARC_PROMPT,s.SELECTOR,s.SMOOTHER):
        assert str(s.MAX_TEXT) in prompt
    assert str(s.MAX_SYNOPSIS) in s.ARC_PROMPT and str(s.MAX_QUOTE) in s.ARC_PROMPT
    for bad in (""," ","x"*601):
        with pytest.raises(ValueError,match="candidate allocation"):
            s.candidates(v,["5"],response({"5":[{"allocation":[bad],"interpretation":"ok"}]}))
        with pytest.raises(ValueError,match="candidate allocation"):
            s.candidates(v,["5"],response({"5":[{"allocation":["ok"],"interpretation":bad}]}))
    assert s.candidates(v,["5"],response({"5":[{"allocation":["x"*600],"interpretation":"é"*600}]}))["5"]["c1"]==["x"*600]
    for field,limit in (("synopsis",s.MAX_SYNOPSIS),("uncertainty",s.MAX_TEXT)):
        data=arcs();data["arcs"][0][field]="x"*(limit+1)
        assert s.arc_for(s.parse_catalog(v,response(data)),"0") is None
    data=arcs();data["arcs"][0]["claims"][0]["claim"]="x"*601
    assert s.arc_for(s.parse_catalog(v,response(data)),"0") is None
    data=arcs();data["arcs"][0]["claims"][0]["citations"][0]["quote"]="x"*401
    assert s.arc_for(s.parse_catalog(v,response(data)),"0") is None


@pytest.mark.parametrize("n",[600,601,632])
def test_continuity_basis_bound_matches_schema(n):
    v=view();p={"5":pools()["5"]}
    r={"5":{"ranking":["c1","original"],"choice":"c1"}}
    provisional=s.track(v,p,{"5":"c1"})
    assert s.smoothing_schema(p,r)["properties"]["5"]["properties"]["basis"]==s.text_schema()
    verdict={"5":{"rejected_prefix":["c1"],"mismatch":"duplicate_meaning","neighbor_id":"4",
                  "basis":"é"*n,"unresolved":False}}
    if n<=600:
        assert s.smooth_choices(v,p,r,provisional,response(verdict))["5"]["choice"]=="original"
    else:
        with pytest.raises(ValueError,match="continuity basis"):
            s.smooth_choices(v,p,r,provisional,response(verdict))


def test_wire_preserves_bounded_schema_and_exact_owner_cardinality():
    from nvidia_transcribe.ninfer_messages_client import wire_body
    v={"owners":[{"id":"a","members":["a","b"]}]}
    schema=s.candidate_schema(v,["a"])
    assert schema["properties"]["a"]["items"]["properties"]["allocation"]==s.arr(s.text_schema(),2,2)
    body,images=wire_body(s.message(s.GENERATOR,{"fixture":True}),8192,2048,"xhigh",
                          {"type":"json_schema","schema":schema},0.)
    assert not images
    assert body["output_config"]["format"]["schema"]==schema


def test_remaining_smoothing_control_is_one_fixed_request():
    from scripts.qualify_staged_narrative import control_fixture,run_smoothing_control
    _,v,_,_=control_fixture()
    calls=[]
    def fake(stage,prompt,payload,schema,budget=1024):
        calls.append(stage)
        assert stage=="control-smooth"
        assert prompt==s.SMOOTHER
        assert payload["decisions"][0]["ranked_candidates"]==[
            {"candidate":"c1","allocation":["I already have the letter."]},
            {"candidate":"original","allocation":["Then put it away."]}]
        assert schema["properties"]["u14"]["properties"]["basis"]==s.text_schema()
        return response({"u14":{"rejected_prefix":["c1"],"mismatch":"duplicate_meaning",
                    "neighbor_id":"u13","basis":"Duplicated preceding line","unresolved":False}})
    assert run_smoothing_control(fake,v)["u14"]["choice"]=="original"
    assert calls==["control-smooth"]


def test_prior_control_archive_cannot_be_substituted(tmp_path):
    from scripts.qualify_staged_narrative import prior_control_projection
    archive=tmp_path/"unrelated.tar.gz"
    archive.write_bytes(b"not the admitted archive")
    with pytest.raises(ValueError,match="identity mismatch"):
        prior_control_projection(archive)


def test_model_output_rejection_is_distinct_from_source_or_adapter_failure():
    p={"5":pools()["5"]}
    item={"ranking":["c1","original","c2"],"vetoes":[],"reason":"x"*632,
          "narrative_use":"not_supplied","claim_ids":[]}
    with pytest.raises(s.ModelResponseError,match="ranking reason"):
        s.rankings(p,response({"5":item}))
    bad=arcs()
    bad["arcs"][0]["first_owner"]=[]
    with pytest.raises(s.ModelResponseError,match="membership"):
        s.parse_catalog(view(),response(bad))
    broken=arcs()
    broken["arcs"][0]["claims"][0]["citations"][0]["id"]=[]
    assert s.arc_for(s.parse_catalog(view(),response(broken)),"0") is None
    with pytest.raises(s.ModelResponseError,match="stage JSON"):
        s.decode({"choices":[{"finish_reason":"stop","message":{"content":"not json"}}]})
    with pytest.raises(ValueError,match="native response envelope") as err:
        s.decode({"choices":[]})
    assert not isinstance(err.value,s.ModelResponseError)
    with pytest.raises(ValueError,match="Invented selected") as err:
        s.track(view(),p,{"5":"nonexistent"})
    assert not isinstance(err.value,s.ModelResponseError)


def test_model_rejection_receipt_requires_actual_terminal_and_no_pending(tmp_path):
    from types import SimpleNamespace
    from scripts.qualify_staged_narrative import record_model_rejection
    from scripts import reference_qc as qc
    from nvidia_transcribe.ninfer_native_contract import NInferAttemptJournal
    tmp_path.chmod(0o700)
    checkpoint=tmp_path/"stages.checkpoint.json"
    journal=NInferAttemptJournal(checkpoint)
    native={"session_id":"session","client_request_id":"client",
            "request_sha256":"a"*64,"max_tokens":8192,"stop_reason":"end_turn",
            "response_id":"response","http_request_id":"http",
            "response_sha256":"b"*64,"native_log_sha256":"c"*64}
    terminal={"schema":"ninfer-native-terminal/v1",
              "intent":{"schema":"ninfer-native-intent/v1",**{k:native[k] for k in
                         ("session_id","client_request_id","request_sha256","max_tokens")}},
              "receipt":native}
    qc.write_new(journal.terminal,terminal)
    call=SimpleNamespace(receipts=[{"stage":"B-0-0","native":native}])
    journal.pending.write_text("unresolved")
    with pytest.raises(ValueError,match="unresolved_native_attempt"):
        record_model_rejection(tmp_path,call,s.ModelResponseError("Invalid stage JSON"),
                               scope="natural_recording",checkpoint=checkpoint)
    assert not (tmp_path/"model-output-rejection.json").exists()
    journal.pending.unlink()
    wrong=deepcopy(native);wrong["response_id"]="different"
    with pytest.raises(ValueError,match="terminal mismatch"):
        record_model_rejection(tmp_path,SimpleNamespace(receipts=[{"stage":"B-0-0","native":wrong}]),
                               s.ModelResponseError("Invalid stage JSON"),scope="natural_recording",
                               checkpoint=checkpoint)
    assert record_model_rejection(tmp_path,call,s.ModelResponseError("Invalid stage JSON"),
                                  scope="natural_recording",checkpoint=checkpoint)==3
    result=qc.read(tmp_path/"model-output-rejection.json")
    assert result["status"]=="MODEL_OUTPUT_CONTRACT_REJECTED"
    assert result["native_stages"]==call.receipts
    assert not (tmp_path/"seal.json").exists()


def test_retained_control_receipt_wire_and_raw_file_binding(tmp_path):
    from scripts.qualify_staged_narrative import retained_control_call,_sha
    from scripts.qualify_narrative_context import cost_receipt
    from scripts import reference_qc as qc
    from nvidia_transcribe.ninfer_messages_client import wire_body,wire_bytes
    tmp_path.chmod(0o700)
    payload={"fixture":"historical input"}
    request={"messages":s.message("old prompt",payload),"max_tokens":8192,"temperature":0.,
             "response_format":{"type":"json_schema","schema":s.obj({"result":s.STR})},
             "reasoning_effort":"xhigh","thinking_budget":1024,"strict_reasoning_effort":True,
             "stop_on_whitespace_loop":True}
    body,_=wire_body(request["messages"],8192,1024,"xhigh",request["response_format"],0.)
    native={k:1 for k in ("native_request_id","engine_request_id","prompt_tokens",
                         "uncached_prompt_tokens","output_tokens","computed_prefill_tokens","wall_s")}
    native.update(session_id="session",client_request_id="client",response_id="response",
                  http_request_id="http",request_sha256=_sha(wire_bytes(body)),
                  response_sha256="b"*64,native_log_sha256="c"*64,native_start_sha256="d"*64,
                  max_tokens=8192,thinking_budget_sent=1024,reasoning_effort_sent="xhigh",
                  stop_reason="end_turn",cached_prompt_tokens=0,model_thinking_tokens=0,
                  thinking_control_tokens=0,reported_thinking_tokens=0)
    reply=response({"result":"historic"})
    reply["_client_request_diagnostics"]={"completion_attempts":[native]}
    native=cost_receipt(native)
    ip=tmp_path/"000-control-local.intent.json"
    rp=tmp_path/"000-control-local.response.json"
    cp=tmp_path/"000-control-local.receipt.json"
    qc.write_new(ip,request);qc.write_new(rp,reply)
    qc.write_new(cp,{"stage":"control-local","intent_sha256":digest(request),
                     "response_sha256":digest(reply),"wall_s":1.25,"native":native})
    entry={"call_index":0,"stage":"control-local","intent_sha256":qc.sha_file(ip),
           "response_file_sha256":qc.sha_file(rp),"client_wall_s":1.25,"native_receipt":native}
    actual,proof=retained_control_call(tmp_path,entry,payload)
    assert actual==reply and proof["intent_binding_kind"]=="raw_file"
    with pytest.raises(ValueError,match="payload or controls"):
        retained_control_call(tmp_path,entry,{"fixture":"different"})
    with rp.open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError,match="raw intent/response"):
        retained_control_call(tmp_path,entry,payload)


def test_retained_control_canonical_response_and_status_representation(tmp_path):
    from scripts.qualify_staged_narrative import retained_control_call,_sha
    from scripts.qualify_narrative_context import cost_receipt
    from scripts import reference_qc as qc
    from nvidia_transcribe.ninfer_messages_client import wire_body,wire_bytes
    tmp_path.chmod(0o700)
    payload={"fixture":"historical input"}
    request={"messages":s.message("old prompt",payload),"max_tokens":8192,"temperature":0.,
             "response_format":{"type":"json_schema","schema":s.obj({"result":s.STR})},
             "reasoning_effort":"xhigh","thinking_budget":1024,"strict_reasoning_effort":True,
             "stop_on_whitespace_loop":True}
    body,_=wire_body(request["messages"],8192,1024,"xhigh",request["response_format"],0.)
    native={k:1 for k in ("native_request_id","engine_request_id","prompt_tokens",
                         "uncached_prompt_tokens","output_tokens","computed_prefill_tokens","wall_s")}
    native.update(session_id="session",client_request_id="client",response_id="response",
                  http_request_id="http",request_sha256=_sha(wire_bytes(body)),
                  response_sha256="b"*64,native_log_sha256="c"*64,native_start_sha256="d"*64,
                  max_tokens=8192,thinking_budget_sent=1024,reasoning_effort_sent="xhigh",
                  stop_reason="end_turn",cached_prompt_tokens=0,model_thinking_tokens=0,
                  thinking_control_tokens=0,reported_thinking_tokens=0)
    reply=response({"result":"historic"})
    reply["_client_request_diagnostics"]={"completion_attempts":[native]}
    native=cost_receipt(native)
    ip=tmp_path/"000-control-local.intent.json"
    rp=tmp_path/"000-control-local.response.json"
    cp=tmp_path/"000-control-local.receipt.json"
    qc.write_new(ip,request);qc.write_new(rp,reply)
    qc.write_new(cp,{"stage":"control-local","intent_sha256":digest(request),
                     "response_sha256":digest(reply),"wall_s":1.25,"native":native})
    entry={"call_index":0,"stage":"control-local","intent_sha256":digest(request),
           "response_file_sha256":digest(reply),"client_wall_s":1.25,"native_receipt":native}
    actual,proof=retained_control_call(tmp_path,entry,payload)
    assert actual==reply and proof["intent_binding_kind"]=="canonical_object"
    assert proof["response_binding_kind"]=="canonical_object"
    bad_entry={**entry,"response_file_sha256":"0"*64}
    with pytest.raises(ValueError,match="raw intent/response"):
        retained_control_call(tmp_path,bad_entry,payload)

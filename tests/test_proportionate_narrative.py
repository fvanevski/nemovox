"""Prospective requirement coverage; keep historical tests intact."""
import json
from copy import deepcopy
import pytest
from scripts import narrative_situation as n, staged_narrative_review as s
from scripts import proportionate_narrative as p
def fixture(count=18):
    rows=[{"id":f"u{i}","source_text":f"Dialogue numéro {i}.",
           "machine_translated_text":f"Primary {i}.","translated_text":f"Primary {i}.",
           "speaker_id":f"S{i%2}","source_start":float(i*3),"source_end":float(i*3+2),
           "timestamp_provenance":{"backend":"moss_events","native_event_index":i},
           "reference":"PRIVATE_REFERENCE"} for i in range(count)]
    v=s.project(rows,"fr","a"*64)
    return rows,v


def unit(end,text="A defensible narrative interpretation.",refs=None):
    return {"end_owner":end,"narrative":text,"supporting_occurrences":refs or [1]}


def reply(data,finish="stop"):
    return {"choices":[{"finish_reason":finish,"message":{"content":json.dumps(data)}}]}


def test_terminal_length_only_complete_unique_json():
    assert p.terminal_json(reply({"x":1},"length"))==({"x":1},"length")
    for raw in ('{"x":','{"x":1,"x":2}','{"x":NaN}'):
        r=reply({})
        r["choices"][0]["message"]["content"]=raw
        with pytest.raises(s.ModelResponseError):
            p.terminal_json(r)


def test_nonexhaustive_preference_and_independent_owner():
    pools={"u0":{"original":["a"],"c1":["b"],"c2":["c"]},"u1":{"original":["x"],"c1":["y"]}}
    out=p.select_result(pools,reply({"u0":{"preferred":"c1","fallbacks":["c1","original"],
                                         "vetoes":[]},"u1":{"preferred":"unknown"}}),
                        {"u0":None,"u1":None})
    assert out["decisions"]["u0"]["ranking"]==["c1","original"]
    assert out["decisions"]["u0"]["unassessed"]==["c2"]
    assert out["decisions"]["u0"]["status"]=="NORMALIZED"
    assert set(out["rejected"])=={"u1"}


def test_veto_conflict_never_promotes_or_invents_choice():
    pool={"original":["a"],"c1":["b"],"c2":["c"]}
    item={"preferred":"c1","fallbacks":["original","c2"],"vetoes":[
        {"candidate":"c1","kind":"clear_source_contradiction","basis":"source contradiction"}]}
    out=p.admit_owner(pool,item,None)
    assert out["choice"] is None and out["ranking"]==[] and out["quarantined"]==["c1"]
    item["preferred"]="original"
    item["fallbacks"]=["c1"]
    assert p.admit_owner(pool,item,None)["ranking"]==["original"]
    item["vetoes"][0]["candidate"]="unknown"
    with pytest.raises(s.ModelResponseError):
        p.admit_owner(pool,item,None)


def test_unbound_narrative_veto_quarantined_not_promoted():
    pool={"original":["a"],"c1":["b"]}
    item={"preferred":"c1","fallbacks":["original"],"vetoes":[
        {"candidate":"c1","kind":"clear_narrative_contradiction","basis":"unsupported",
         "evidence_ids":["r999"]}]}
    out=p.admit_owner(pool,item,{"support":[{"evidence_id":"r1"}]})
    assert out["choice"] is None and out["vetoes"]==[]
    assert out["quarantined"]==["c1"]


def test_legacy_missing_partition_and_blank_reason_recovered_only_prospectively():
    pool={"original":["a"],"c1":["b"]}
    item={"ranking":["c1"],"vetoes":[],"reason":"","evidence_ids":[],"narrative_use":"not_supplied"}
    assert p.partition_diagnosis(pool,item)["missing"]==["original"]
    assert p.admit_owner(pool,item,None,legacy=True)["choice"]=="c1"
    with pytest.raises(s.ModelResponseError):
        n.selection_results({"u0":pool},reply({"u0":item}),{"u0":None})


def test_explicit_catalog_intervals_preserve_unattributed_and_reject_overlap():
    _,v=fixture()
    def rec(a,b,refs):
        return {"first_owner":a,"last_owner":b,"narrative":"Plausible situation.",
                "supporting_occurrences":refs}
    result=p.catalog_result(v,reply({"units":[rec("o1","o3",["r1","r999"]),
        rec("o4","o8",[]),rec("o7","o9",["r7"]),rec("o10","o18",[])]}))
    assert not result["complete"]
    assert [u["first_owner"] for u in result["units"]]==[1,10]
    assert p.context(result,"u0")["support"][0]["evidence_id"]=="r1"
    assert p.context(result,"u9")["support"]==[]
    assert p.context(result,"u5") is None
    assert len(result["rejected"])==2
    assert all(x[0].startswith("r") for x in p.alias_ledger(v)["dialogue"])


def test_matched_selector_ignores_only_narrative():
    _,v=fixture()
    cat=n.global_catalog(v,reply({"units":[unit(18)]}))
    pools={"u0":{"original":["a"],"c1":["b"]}}
    a,sa,_=p.selector_request(v,pools)
    b,sb,_=p.selector_request(v,pools,cat)
    assert sa==sb and a!=b
    b["decisions"][0]["narrative"]=None
    assert a==b


def test_smoothing_cannot_choose_unassessed_or_vetoed():
    _,v=fixture()
    pool={"u0":{"original":["a"],"c1":["b"],"c2":["c"]}}
    ranks={"u0":{"ranking":["c1","original"]}}
    provisional=s.track(v,pool,{"u0":"c1"})
    bad=reply({"u0":{"choice":"c2","unresolved":False}})
    assert p.smooth_result(v,pool,ranks,provisional,bad)["rejected"]
    good=reply({"u0":{"choice":"original","unresolved":False,"mismatch":"duplicate_meaning",
                        "neighbor_id":"u1","basis":"Repeated meaning."}})
    assert p.smooth_result(v,pool,ranks,provisional,good)["decisions"]["u0"]["choice"]=="original"


def test_unknown_non_narrative_evidence_not_transferred():
    pool={"original":["a"],"c1":["b"]}
    item={"preferred":"c1","fallbacks":[],"vetoes":[
        {"candidate":"original","kind":"clear_source_contradiction","basis":"contradiction",
         "evidence_ids":["PRIVATE_UNBOUND_TEXT"]}]}
    result=p.admit_owner(pool,item,None)
    assert result["choice"]=="c1"
    assert result["vetoes"][0]["evidence_ids"]==[]


def test_invalid_prose_interval_still_blocks_conflicting_membership():
    _,v=fixture()
    result=p.catalog_result(v,reply({"units":[
        {"first_owner":"o1","last_owner":"o4","narrative":"Valid.","supporting_occurrences":[]},
        {"first_owner":"o3","last_owner":"o7","narrative":"","supporting_occurrences":[]}]}))
    assert not result["units"] and not result["complete"]


def test_revision_targets_and_bounded_runner():
    from scripts import qualify_proportionate_narrative as run
    rows,v=fixture()
    before=n.global_catalog(v,reply({"units":[unit(6),unit(12),unit(18)]}))
    after=n.global_catalog(v,reply({"units":[unit(6,"Revised first."),unit(12),unit(18,"Revised last.")]}))
    windows=[["u6","u7","u8","u9","u10","u11"]]
    assert run.revision_targets(v,windows,{"N2":before,"N3":after})==["u0","u12"]
    assert run.HISTORICAL_CALLS+sum(run.LIMITS.values())==94
    pools={o:{"original":[o],"c1":["correction"]} for o in windows[0]}
    baseline={r["id"]:r["primary"] for r in v["rows"]}
    # The fixture has one three-pair window; independent targeted requests.
    calls=[]
    def fake(stage,prompt,payload,schema,budget=1024):
        calls.append(stage)
        if "generate-" in stage:
            return reply({o:[{"allocation":["better"],"interpretation":"valid"}]
                          for o in schema["properties"]})
        if "-smooth-" in stage:
            return reply({o:{"choice":"c1","mismatch":"none","neighbor_id":"","basis":"","unresolved":False}
                          for o in schema["properties"]})
        return reply({o:{"preferred":"c1","fallbacks":[],"vetoes":[]} for o in schema["properties"]})
    # Structural synthetic pools use singleton exact ownership, not new source evidence.
    prior={"pools":pools,"catalogs":{"N2":before,"N3":after}}
    result=run.execute(fake,"rec_04",v,rows,windows,baseline,prior)
    assert set(result["tracks"])=={"A","B","C2","D2"}
    assert len(calls)==13
    assert all(entry["actual_context_changed"] for entry in
               run.projection(result,{"baseline_receipts":[{"uncached_prompt_tokens":1,"output_tokens":1,"wall_s":1}]},
               [],[], "test",{}, {})["revision_exposed"].values())

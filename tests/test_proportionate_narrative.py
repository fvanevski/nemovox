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

"""Deterministic context exposure contracts; no native inference."""
from copy import deepcopy
from pathlib import Path
import json

import pytest

from scripts import qualify_context_exposure as x

ROOT=Path(__file__).resolve().parents[1]


def suites():
    short,sk,_=x.m.read_suite(ROOT)
    long,lk,_=x.read_long(ROOT)
    return short,sk,long,lk


def reply(value):
    return {"choices":[{"finish_reason":"stop","message":{"content":json.dumps(value)}}]}


def catalog(case):
    count=len(case["view"]["owners"])
    target=next(i for i,u in enumerate(case["view"]["owners"],1) if u["id"]==case["owner"])
    records=[{"first_owner":"o1","last_owner":"o"+str(target-1),
              "narrative":"Earlier episode.","supporting_occurrences":["r1"]},
             {"first_owner":"o"+str(target),"last_owner":"o"+str(target),
              "narrative":"Applicable episode.","supporting_occurrences":["r"+str(target)]},
             {"first_owner":"o"+str(target+1),"last_owner":"o"+str(count),
              "narrative":"Later episode.","supporting_occurrences":["r"+str(len(case["view"]["rows"]))]}]
    return x.p.catalog_result(case["view"],reply({"units":records}))


def test_long_suite_pair_invariance_and_distinct_answer_modes():
    _,_,cases,keys=suites()
    assert len(cases)==12 and len(x.m.families(keys))==4
    assert all(len(c["view"]["rows"])==51 for c in cases.values())
    assert keys["l01a"]["resolved"]==["c2"]
    assert keys["l02a"]["resolved"]==["c1"]
    assert x.long_grade(keys["l01a"],{"choice":"original"})=="neutral_usable"
    assert x.long_grade(keys["l01a"],{"choice":"c2"})=="acceptable"
    assert x.long_grade(keys["l01a"],{"choice":"none"})=="abstained"
    assert x.long_grade(keys["lc04"],{"choice":"none"})=="acceptable"
    assert x.long_grade(keys["lc04"],{"choice":None})=="unavailable"


def test_full_raw_has_all_51_source_occurrences_and_no_primaries():
    _,_,cases,_=suites()
    case=cases["l02b"]
    ctx=x.raw_context(case,range(1,52))
    assert [r["id"] for r in ctx["support"]]==[r["id"] for r in case["view"]["rows"]]
    assert all(set(a)=={"evidence_id","id","source"} for a in ctx["support"])
    assert [a["source"] for a in ctx["support"]]==[r["source"] for r in case["view"]["rows"]]


def test_representation_ablation_preserves_exact_text_and_anchors():
    short,_,_,_=suites()
    c=short["p06a"];cat=catalog(c)
    v=x.ablations(c,cat)
    assert v["C"]==x.m.full_context(cat,c["owner"])
    assert v["P"]["narrative"]==v["C"]["narrative"] and v["P"]["support"]==[]
    assert v["A"]["support"]==v["C"]["support"] and v["A"]["narrative"]==v["F"]["narrative"]
    assert len(v["A"]["support"])==3 and len(v["F"]["support"])==15
    assert x.ablations(c,None)["F"]==v["F"]
    assert x.ablations(c,None)["C"] is None


def test_lookup_binds_only_existing_units_no_gold_and_preserves_order():
    short,_,_,_=suites()
    c=short["p06a"];cat=catalog(c)
    payload,schema,valid=x.lookup_request(c,cat)
    assert valid==["a1","a3"]
    assert set(payload)=={"local","decisions","applicable","other_units"}
    assert all(set(i)=={"id","first_owner","last_owner","description"} for i in payload["other_units"])
    ids=x.lookup_result(reply({"units":["a3","a3"]}),valid)
    assert ids==["a3"]
    with pytest.raises(x.s.ModelResponseError,match="relevance"):
        x.lookup_result(reply({"units":["a99"]}),valid)
    selected=x.targeted(c,cat,ids)
    assert "Later episode." in selected["narrative"] and "Earlier episode." not in selected["narrative"]
    assert {a["id"] for a in selected["support"]}=={"e08","e15"}
    assert x.targeted(c,cat,[])==x.m.catalog_context(cat,c["owner"])


def test_metrics_resolution_separate_from_usable_neutral_and_missing():
    _,_,cases,keys=suites()
    before={i:{"choice":k["neutral"][0] if k["neutral"] else k["resolved"][0]} for i,k in keys.items()}
    after={i:{"choice":k["resolved"][0]} for i,k in keys.items()}
    result=x.metrics(keys,{"B":before,"F":after},"F","B",True)
    assert result["pair_success"]==4 and result["pair_repairs"]==4 and result["pilot_pass"]
    assert result["usable_regressions"]==0
    after["l01a"]={"choice":None}
    result=x.metrics(keys,{"B":before,"F":after},"F","B",True)
    assert result["pairs"]["lexical_avocat"]["after"] is None
    assert result["matched"]==11 and not result["pilot_pass"]
    after["lc01"]={"choice":"c2"}
    result=x.metrics(keys,{"B":before,"F":after},"F","B",True)
    assert result["new_critical"]==result["control_regressions"]==1


def test_historical_archive_rejects_nonmatching_artifact(tmp_path):
    short,_,_,_=suites()
    path=tmp_path/"wrong.tar.gz"
    path.write_bytes(b"not the accepted evidence")
    with pytest.raises(ValueError,match="identity"):
        x.historical(path,short,{})


def native(stage):
    return {"stage":stage,"native":{"uncached_prompt_tokens":100,"output_tokens":20,"wall_s":0.2}}


class Mock:
    def __init__(self):
        self.receipts=[]
    def __call__(self,stage,prompt,payload,schema,budget=1024,*,cap=None):
        self.receipts.append(native(stage))
        if stage.startswith("lookup-"):
            return reply({"units":[payload["other_units"][-1]["id"]]})
        if stage.startswith("catalog-"):
            # A valid complete single-unit catalog avoids needless lookup.
            return reply({"units":[{"first_owner":"o1","last_owner":"o"+str(len(payload["owners"])),
                         "narrative":"One broad situation.","supporting_occurrences":["r1"]}]})
        owner=payload["decisions"][0]["owner"]
        return reply({owner:{"preferred":"original","fallbacks":[],"vetoes":[]}})


def mock_prior(short):
    prior={"outcomes":{a:{i:{"choice":"original"} for i in short} for a in ("B","O","R","X","N1")},
           "catalogs":{i:{"N1":catalog(c)} for i,c in short.items()},"requests":{},"ledger":{}}
    prior["outcomes"]["N1_full"]={}
    receipts={"N1-"+i:native("N1-"+i) for i in short}
    for i in ("p06a","p06b","p07a","p07b","p08a","p08b"):
        name="select-N1_full-"+i;case=short[i]
        ctx=x.m.full_context(prior["catalogs"][i]["N1"],case["owner"])
        payload,schema,*_=x.m.selector(case,ctx)
        req=x.q.request(name,x.m.SELECT,payload,schema,1024,cap=x.m.SELECT_CAP)
        prior["requests"][name]=req;prior["ledger"][name]={"origin":name}
        prior["outcomes"]["N1_full"][i]={"choice":"c1"}
        receipts[name]=native(name)
    return prior,receipts


def test_actual_schedule_reuses_exact_historical_and_pair_local():
    short,sk,long,lk=suites(); prior,receipts=mock_prior(short)
    result=x.execute(Mock(),short,sk,long,lk,prior,receipts)
    assert result["short_physical"]<=x.SHORT_CAP and result["long_physical"]<=x.LONG_CAP
    for i in prior["outcomes"]["N1_full"]:
        assert result["ledger"]["select-short-C-"+i]["mode"]=="HISTORICAL_EXACT_REUSE"
        assert result["outcomes"]["short"]["C"][i]["choice"]=="c1"
        assert result["cost_by_case"]["select-short-C-"+i]["tokens"]==240
    assert result["ledger"]["select-long-B-l01b"]["mode"]=="EXACT_REQUEST_REUSE"
    assert len(result["outcomes"]["long"]["F"])==12
    assert len(result["outcomes"]["short"]["T"])==24
    assert result["cost_by_case"]["select-short-T-p01a"]["tokens"]==360
    assert result["exposure_geometry"]["select-long-F-l01a"]["source_anchor_count"]==51
    assert result["exposure_geometry"]["select-short-P-p06a"]["source_anchor_count"]==0


def test_cost_stop_preserves_historic_reuse_and_independent_missingness(monkeypatch):
    short,sk,long,lk=suites(); prior,receipts=mock_prior(short)
    monkeypatch.setattr(x,"WALL_STOP",0.1)
    result=x.execute(Mock(),short,sk,long,lk,prior,receipts)
    assert result["cost_stop"] and result["cost"]["physical"]==1
    assert result["outcomes"]["short"]["C"]["p06a"]["choice"]=="c1"
    assert result["outcomes"]["long"]["F"]["l01a"]["choice"] is None
    assert not result["metrics"]["long"]["F_vs_B"]["pilot_pass"]

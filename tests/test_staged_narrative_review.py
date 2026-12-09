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
      {"candidate":"c2","kind":"clear_source_contradiction","basis":"not a promise"}],"reason":"reminder"},
      "6":{"ranking":["original"],"vetoes":[],"reason":"no candidate"}}))


def test_selection_and_smoothing_never_generate():
    v=view();p=pools();r=rank()
    provisional=s.track(v,p,{o:x["choice"] for o,x in r.items()})
    assert provisional["5"]=="Keep your promise."
    assert provisional["6"]=="PRIMARY 6"
    before=deepcopy(provisional)
    group={"5":p["5"]}
    good={"5":{"rejected_prefix":["c1"],"mismatch":"incompatible_exchange",
               "neighbor_id":"4","basis":"concrete contradiction with prior exchange"}}
    d=s.smooth_choices(v,group,r,provisional,response(good))
    assert d["5"]["choice"]=="original" and provisional==before
    for bad in ({"rejected_prefix":["c2"]},{"neighbor_id":"absent"},{"rejected_prefix":["c1","original"]}):
        x=deepcopy(good);x["5"].update(bad)
        with pytest.raises(ValueError):
            s.smooth_choices(v,group,r,provisional,response(x))
    with pytest.raises(ValueError):
        s.track(v,p,{"5":"invented"})
    with pytest.raises(ValueError):
        s.rankings(p,response({"5":{"ranking":["c1"],"vetoes":[],"reason":"missing candidates"},
                               "6":{"ranking":["original"],"vetoes":[],"reason":"fine"}}))


def test_all_vetoed_explicit_original_fallback():
    p={"5":{"original":["primary"],"c1":["alternate"]}}
    result=s.rankings(p,response({"5":{"ranking":[],"vetoes":[
      {"candidate":c,"kind":"clear_source_contradiction","basis":"unresolved"} for c in p["5"]],
      "reason":"Neither is adequate"}}))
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

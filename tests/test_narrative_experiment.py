"""A-D interventions never change alternatives or keyed ownership."""
from copy import deepcopy
import json
from nvidia_transcribe import narrative_context as nc
from nvidia_transcribe.recording_context import digest
from scripts.qualify_narrative_context import variant_messages


def test_matched_arms_and_negative_control():
    rows=[{"id":str(i),"source_text":str(i)+" mot "*30,"source_start":i,"source_end":i+1}
          for i in range(30)]
    view=nc.source_input(rows,"fr","a"*64)
    response={"choices":[{"finish_reason":"stop","message":{"content":json.dumps({"arcs":[
        {"meaning":"first event","function":"setup","citations":[{"id":"0","quote":"0 mot"}]},
        {"meaning":"other event","function":"callback","citations":[{"id":"1","quote":"1 mot"}]}]})}}]}
    catalog=nc.parse(view,response)
    payload={"ordered_passage":[{"key":"a","atomic":False,"constituents":[{"utterance_id":"0",
              "source_text":rows[0]["source_text"],"machine_translation":"first","proposed_translation":"second"}]}]}
    base=[{"role":"system","content":"Strict"},{"role":"user","content":json.dumps(payload)}]
    arms=variant_messages(base,catalog,digest(catalog),view)
    assert arms["A"] is base and arms["B"] and arms["D"]
    for name in ("B","C","D"):
        if arms[name] is None:
            continue
        p=json.loads(arms[name][-1]["content"])
        p.pop("narrative_context")
        assert p==payload
    b=json.loads(arms["B"][-1]["content"])["narrative_context"]
    d=json.loads(arms["D"][-1]["content"])["narrative_context"]
    assert b["arcs"]==d["arcs"] and b["owned_arcs"]!=d["owned_arcs"]
    assert arms["B"][0]==arms["D"][0]

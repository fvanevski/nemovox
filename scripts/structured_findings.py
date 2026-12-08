"""Research-only structured finding v2: a single authoritative category.

The former D wire representation asked independently for dimension and kind.
The category now determines the dimension. No historical D result is repaired
or admitted by this module. No production caller or runtime option.
"""
from copy import deepcopy
import json

from nvidia_transcribe.review_execution import keyed_schema,keyed_decisions,_unique,MAX_FINDING_TEXT,FINDINGS_BINDING

KINDS=("participant_role","predicate","polarity_scope","condition_modality",
       "quantity_time","speech_act","entity_terminology","idiom_pragmatics",
       "discourse_continuity","readability","other")
MATERIALITY=("material","immaterial","uncertain")
EXTRA=("criterion_type","materiality","original_basis","proposal_basis")
GUIDANCE=(" Use criterion_type as the single category: readability ONLY for actual "
          "subtitle readability defects; other categories assess meaning. "
          "State one specific proposition or concrete readability criterion, "
          "source_basis and separate original_basis/proposal_basis for the exact renderings. "
          "Assess both against the same criterion; shared deficiencies are not new losses, "
          "legitimate variants are not defects, and uncertainty is not proof. "
          "Materiality is diagnostic and does not change strict selection. "
          "Return no dimension field, no choice, no third translation.")


def schema_v2(base):
    schema=deepcopy(base)
    for value in schema["properties"]["decisions"]["properties"].values():
        item=value["properties"]["findings"]["items"]
        if "criterion_type" in item["properties"]:
            continue
        del item["properties"]["dimension"]
        item["required"].remove("dimension")
        item["properties"].update(criterion_type={"type":"string","enum":list(KINDS)},
            materiality={"type":"string","enum":list(MATERIALITY)},
            original_basis={"type":"string"},proposal_basis={"type":"string"})
        item["required"].extend(EXTRA)
    return schema


def decode_v2(reply,aliases,schema):
    _,base=keyed_schema([aliases[k] for k in schema["properties"]["decisions"]["required"]])
    if schema!=schema_v2(base):
        raise ValueError("structured_v2_schema_mismatch")
    choices=reply.get("choices")
    if not isinstance(choices,list) or len(choices)!=1 or choices[0].get("finish_reason")!="stop":
        raise ValueError("structured_v2_incomplete")
    parsed=json.loads(choices[0]["message"]["content"],object_pairs_hook=_unique)
    if not isinstance(parsed,dict) or set(parsed)!={"decisions"}:
        raise ValueError("structured_v2_envelope")
    values=parsed["decisions"]
    if not isinstance(values,dict) or set(values)!=set(aliases):
        raise ValueError("structured_v2_keys")
    projection=deepcopy(parsed)
    extended={}
    for key,item in values.items():
        if not isinstance(item,dict) or set(item)!={"findings","reason"} or not isinstance(item["findings"],list):
            raise ValueError("structured_v2_decision")
        for index,f in enumerate(item["findings"]):
            if (not isinstance(f,dict) or set(f)!={"criterion","source_basis","original","proposal",*EXTRA}
                    or f["criterion_type"] not in KINDS or f["materiality"] not in MATERIALITY
                    or any(not isinstance(f[k],str) or not f[k].strip() or len(f[k])>MAX_FINDING_TEXT
                           for k in ("original_basis","proposal_basis"))):
                raise ValueError("structured_v2_finding")
            projected=projection["decisions"][key]["findings"][index]
            projected["dimension"]="readability" if f["criterion_type"]=="readability" else "meaning"
            for field in EXTRA:
                del projected[field]
        extended[aliases[key]]=deepcopy(item)
    normalized=deepcopy(reply)
    normalized["choices"][0]["message"]["content"]=json.dumps(projection,ensure_ascii=False)
    return keyed_decisions(normalized,aliases),extended


def representation_v2(messages,base):
    """Research arm only: change the schema and its authoritative instruction."""
    out=deepcopy(messages)
    system=[m for m in out if m["role"]=="system"]
    if len(system)!=1 or system[0]["content"].count(FINDINGS_BINDING)!=1:
        raise ValueError("structured_v2_requires_canonical_binding")
    corrected=FINDINGS_BINDING.replace("dimension (meaning or readability), ","criterion_type (single category), ")
    if corrected==FINDINGS_BINDING:
        raise ValueError("structured_v2_binding_changed")
    system[0]["content"]=system[0]["content"].replace(FINDINGS_BINDING,corrected+GUIDANCE)
    return out,schema_v2(base)

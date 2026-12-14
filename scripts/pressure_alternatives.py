"""Research-only C2R extension of the ordinary native wire.

Ordinary review receives a deterministic projection of an extended physical
response; neither its checkpoint nor projected request is the actual native
wire. The caller retains both, with exact commitments, for independent replay.
No extra call, production selector or source-authority change.
"""
from copy import deepcopy
import json

from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_execution import comparison_ownership, evaluate_findings

STATUSES=("supported","deficient","uncertain")
PROPOSAL_NOTE=(
    " Keep corrected_text as your best ordinary natural subtitle, without imposing the physical "
    "budget on it. For the exact IDs in compact_budgets, additionally provide compact_alternatives "
    "as an object keyed by those IDs. Each value is a distinct concise rendering preserving all "
    "material propositions and uncertainty; use the empty string to abstain when no defensible "
    "compact alternative exists. Budget is a preference, never a hard cap or permission to omit "
    "meaning. Ordinary reason, terms and evidence_request concern corrected_text only.")
COMPARISON_NOTE=(
    " Preserve the ordinary decisions unchanged in shape: original means machine_translation, "
    "proposal means proposed_translation. In compact_assessments, separately assess the exact "
    "primary, ordinary and compact strings in each compact_targets record against the SAME "
    "source-supported material meaning. Coverage supported means positive complete material "
    "adequacy, deficient means material loss or invention, uncertain means unresolved. "
    "Include distinct consequential meaning criteria and specific source basis in findings; "
    "minor surface form, implicit sequence that the utterance conveys, and natural linguistic "
    "adaptation are not material defects merely because they differ from source syntax. "
    "Assess all three exact alternatives with shared criteria; do not favor brevity as evidence "
    "of meaning. Do not invent a fourth rendering or select a winner. The application measures "
    "physical utility separately.")


def unique(pairs):
    out={}
    for k,v in pairs:
        if k in out:
            raise ValueError("duplicate response member")
        out[k]=v
    return out


def envelope(reply):
    choice=reply["choices"][0]
    if choice["finish_reason"]!="stop":
        raise ValueError("incomplete extended response")
    doc=json.loads(choice["message"]["content"],object_pairs_hook=unique)
    if not isinstance(doc,dict):
        raise ValueError("invalid response envelope")
    return doc


def encoded(value):
    return json.dumps(value,ensure_ascii=False,separators=(",",":"),allow_nan=False)


def scalar_schema():
    return {"type":"string","enum":list(STATUSES)}


def exact_object(fields):
    return {"type":"object","properties":fields,"required":list(fields),"additionalProperties":False}


def assessment_schema():
    finding=exact_object({"criterion":{"type":"string"},"source_basis":{"type":"string"},
                          **{k:scalar_schema() for k in ("primary","ordinary","compact")}})
    return exact_object({"coverage":exact_object({k:scalar_schema() for k in
                         ("primary","ordinary","compact")}),
                         "findings":{"type":"array","items":finding,"minItems":1,"maxItems":12},
                         "basis":{"type":"string"}})


def extend(ordinary, budgets, candidates):
    """Derive one actual request from the exact ordinary request.
    
    Optional compact generation is only in the initial array proposal.
    Optional assessment is only in a canonical owned singleton comparison
    whose actual proposed string matches the generated ordinary string.
    No additional comparison is manufactured for unchanged proposals.
    """
    wire=deepcopy(ordinary)
    schema=wire["response_format"]["schema"]
    payload=json.loads(wire["messages"][-1]["content"])
    props=schema["properties"]
    if set(props)=={"reviews"} and props["reviews"].get("type")=="array":
        targets=payload.get("target_utterances",[])
        selected={row["utterance_id"]:budgets[row["utterance_id"]]
                  for row in targets if row["utterance_id"] in budgets}
        if not selected:
            return wire,None,{}
        key="compact_alternatives"
        fields={uid:{"type":"string"} for uid in selected}
        payload["compact_budgets"]=selected
        wire["messages"][0]["content"]+=PROPOSAL_NOTE
    elif set(props)=={"decisions"}:
        comparison_ownership(payload,schema)
        selected={}
        for block in payload["ordered_passage"]:
            if block.get("context_only") or block["atomic"]:
                continue
            row=block["constituents"][0];uid=row["utterance_id"]
            candidate=candidates.get(uid)
            if candidate and row["proposed_translation"].strip()==candidate["ordinary"]:
                selected[uid]={"key":block["key"],"primary":row["machine_translation"],
                    "ordinary":candidate["ordinary"],"compact":candidate["compact"],
                    "source_text":row["source_text"]}
        if not selected:
            return wire,None,{}
        key="compact_assessments"
        fields={uid:assessment_schema() for uid in selected}
        payload["compact_targets"]=selected
        wire["messages"][0]["content"]+=COMPARISON_NOTE
    else:
        return wire,None,{}
    schema["properties"][key]=exact_object(fields)
    schema["required"].append(key)
    wire["messages"][-1]["content"]=encoded(payload)
    return wire,key,selected


def project(reply,key):
    """Only remove the explicitly declared extension; never repair ordinary data."""
    if key is None:
        return reply,{},False
    try:
        doc=envelope(reply)
    except (ValueError,TypeError,IndexError,KeyError):
        return reply,{},False
    main="reviews" if key=="compact_alternatives" else "decisions"
    if main not in doc or set(doc)-{main,key}:
        return reply,{},False
    extra=doc.pop(key,{})
    projected=deepcopy(reply)
    projected["choices"][0]["message"]["content"]=encoded(doc)
    return projected,extra if isinstance(extra,dict) else {},True


def valid_assessment(value):
    if not isinstance(value,dict) or set(value)!={"coverage","findings","basis"}:
        return False
    coverage=value["coverage"]; findings=value["findings"]
    if (not isinstance(coverage,dict) or set(coverage)!={"primary","ordinary","compact"}
            or any(v not in STATUSES for v in coverage.values())
            or not isinstance(value["basis"],str) or not 0<len(value["basis"].strip())<=1000
            or not isinstance(findings,list) or not 1<=len(findings)<=12):
        return False
    # Reuse ordinary finding shape/length/uniqueness checks on two shared
    # projections. All side findings are consequential meaning, not a vote.
    try:
        for variant in ("ordinary","compact"):
            rows=[]
            for f in findings:
                if not isinstance(f,dict) or set(f)!={"criterion","source_basis","primary","ordinary","compact"}:
                    return False
                rows.append({"dimension":"meaning","materiality":"consequential",
                    "criterion":f["criterion"],"source_basis":f["source_basis"],
                    "original":f["primary"],"proposal":f[variant]})
            evaluate_findings({"findings":rows,"reason":value["basis"]})
    except (ValueError,TypeError,KeyError):
        return False
    return True


def positively_supported(value,variant):
    return (valid_assessment(value) and value["coverage"][variant]=="supported"
            and all(f[variant]=="supported" for f in value["findings"]))


def compatible_shared_findings(value,ordinary_findings):
    if not valid_assessment(value):
        return False
    normalize=lambda text:" ".join(text.casefold().split())
    side={normalize(f["criterion"]):f for f in value["findings"]}
    for f in ordinary_findings:
        if f["dimension"]!="meaning" or f.get("materiality","consequential")=="minor":
            continue
        other=side.get(normalize(f["criterion"]))
        if other and (other["primary"]!=f["original"] or other["ordinary"]!=f["proposal"]):
            return False
    return True


class AlternativeClient:
    """Delegate native lifecycle/accounting, retain separately bound projections."""
    def __init__(self,client,budgets,record):
        self.client=client;self.budgets=deepcopy(budgets);self.record=record
        self.candidates={};self.assessments={};self.projections={}
    def __getattr__(self,name):
        return getattr(self.client,name)
    def complete(self,**kwargs):
        wire,key,selected=extend(kwargs,self.budgets,self.candidates)
        raw=self.client.complete(**wire)
        result,extra,projected=project(raw,key)
        if key is None:
            return result
        call=self.client.calls
        # Capture exact ordinary request and projected response, including the
        # unchanged scalar actual-native receipt. Raw wire remains authoritative.
        choices=lambda r:[{"finish_reason":c["finish_reason"],"message":{
            "role":c["message"]["role"],"content":c["message"]["content"]}} for c in r["choices"]]
        proof={"ordinary_kwargs":deepcopy(kwargs),"actual_request_sha256":digest(wire),
               "actual_response_sha256":digest(choices(raw)),"projected_choices":choices(result),
               "projected_response_sha256":digest(choices(result)),"extension":key,
               "targets":selected,"projection_applied":projected}
        self.projections[call]=proof
        self.record(call,proof)
        if not projected:
            return result
        if key=="compact_alternatives":
            rows=envelope(result)["reviews"]
            if not isinstance(rows,list):
                return result
            for uid in selected:
                # Duplicate/unbound ordinary owner cannot support a side alternative.
                matches=[r for r in rows if isinstance(r,dict) and r.get("utterance_id")==uid]
                compact=extra.get(uid)
                if (len(matches)==1 and isinstance(matches[0].get("corrected_text"),str)
                        and isinstance(compact,str) and 0<len(compact.strip())<=1000):
                    ordinary=matches[0]["corrected_text"].strip()
                    compact=compact.strip()
                    if ordinary and compact!=ordinary:
                        self.candidates[uid]={"ordinary":ordinary,"compact":compact,
                            "proposal_call":call,"proposal_wire_sha256":proof["actual_request_sha256"],
                            "proposal_response_sha256":proof["actual_response_sha256"]}
        else:
            for uid,target in selected.items():
                value=extra.get(uid)
                if valid_assessment(value):
                    self.assessments[uid]={"value":value,"target":target,"comparison_call":call,
                        "comparison_wire_sha256":proof["actual_request_sha256"],
                        "comparison_response_sha256":proof["actual_response_sha256"]}
        return result


def replay_projection(ordinary,actual,terminal,proof,budgets,candidates):
    wire,key,selected=extend(ordinary,budgets,candidates)
    if (wire!=actual or key!=proof["extension"] or selected!=proof["targets"]
            or digest(wire)!=proof["actual_request_sha256"]
            or digest(terminal["choices"])!=proof["actual_response_sha256"]):
        raise ValueError("extended physical request/response mismatch")
    projected,extra,ok=project({"choices":terminal["choices"]},key)
    if (projected["choices"]!=proof["projected_choices"] or ok!=proof["projection_applied"]
            or digest(projected["choices"])!=proof["projected_response_sha256"]):
        raise ValueError("ordinary projection mismatch")
    return projected,extra

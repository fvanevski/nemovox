"""Current-version native review progress, keyed decision transport and scene context.

The immutable batch input selects a progress record; its actual advisory
snapshot is stored and hashed, never recomputed when continuing that record.
Each successful stage is durably committed before the next stage starts.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import httpx

from nvidia_transcribe.recording_context import digest, term_applies


SCHEMA = "native-review-progress/v3"


def retryable_review_transport(exc):
    """Shared policy for text review and supplementary acquisition transport."""
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return status in (408, 429) or 500 <= status <= 599
    return isinstance(exc, httpx.TransportError)


class ReviewProgress:
    def __init__(self, path, resume):
        self.path = Path(path) if path else None
        self.records = {}
        if resume and self.path and self.path.is_file():
            document = json.loads(self.path.read_text(encoding="utf-8"))
            # Clean-forward: do not silently promote old batch-cache records.
            if document.get("schema") == SCHEMA:
                records = document.get("records")
                if not isinstance(records,dict):
                    raise ValueError("Invalid native review progress envelope")
                for key, wrapped in records.items():
                    if (not isinstance(wrapped,dict) or set(wrapped)!={"record","sha256"}
                            or digest(wrapped["record"])!=wrapped["sha256"]):
                        raise ValueError("Native review progress digest mismatch")
                    self.records[key]=wrapped["record"]

    def admit(self, base, terms, scenes, caption_context=None):
        key=digest(base)
        record=self.records.get(key)
        if record is None:
            snapshot={"discourse_terms":deepcopy(terms),"scene_observations":deepcopy(scenes),
                      "caption_context":deepcopy(caption_context)}
            record={"base_sha256":key,"snapshot":snapshot,
                    "context_sha256":digest({"base":base,"snapshot":snapshot}),
                    "entries":None,"requests":{},"split":False}
            self.records[key]=record
        elif (record.get("base_sha256")!=key
                or record.get("context_sha256")!=digest({"base":base,"snapshot":record["snapshot"]})):
            raise ValueError("Native review snapshot identity mismatch")
        return record

    def save(self):
        if not self.path:
            return
        self.path.parent.mkdir(parents=True,exist_ok=True)
        document={"schema":SCHEMA,"records":{k:{"record":v,"sha256":digest(v)}
                                               for k,v in self.records.items()}}
        tmp=self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(document,ensure_ascii=False,separators=(",",":")),encoding="utf-8")
        tmp.replace(self.path)

    def entries(self, record, entries):
        record["entries"]=deepcopy(entries)
        self.save()

    def request(self, record, stage, messages, schema, response):
        # Store the exact inference context, including local aliases, not
        # just the latest mutable advisory ledger. A response digest is an
        # integrity receipt, not an independent semantic judgment.
        body={"stage":stage,"messages":messages,"schema":schema,
              "response":response.get("choices",[]),
              "diagnostics":response.get("_client_request_diagnostics",{}),
              "transport_error":response.get("transport_error")}
        key=digest(body)
        record["requests"][key]=deepcopy(body)
        return key


def scene_projection(ledger, targets, limit=8):
    """Nearby observed scene facts are advisory, not proof of scene continuity."""
    selected=[]
    for obs in ledger:
        interval=obs.get("requested_seek_interval")
        if not isinstance(interval,list) or len(interval)!=2:
            continue
        if any(t["utterance_id"] in obs.get("related_occurrence_ids",[]) or
               (isinstance(t.get("start"),(int,float)) and isinstance(t.get("end"),(int,float))
                and t["start"]<=interval[1]+8 and t["end"]>=interval[0]-8) for t in targets):
            if obs not in selected:
                selected.append(obs)
    return selected[-limit:]


def observed_scenes(receipt):
    if receipt.get("status")=="observed" and receipt.get("kind")=="visual":
        return [x for x in receipt.get("observations",[]) if x.get("observation_id")]
    return []


def visual_digest(receipt):
    body = {k:receipt.get(k) for k in ("frames","observations","visible_text","focus")}
    # Older receipts are admitted only after stream-equivalence validation.
    if "visual_stream" in receipt:
        body["visual_stream"] = receipt["visual_stream"]
    if "caption_absent_frame_ids" in receipt:
        body["caption_absent_frame_ids"]=receipt["caption_absent_frame_ids"]
    return digest(body)


def _unique(pairs):
    result={}
    for key,value in pairs:
        if key in result:
            raise ValueError("duplicate_json_key:"+key)
        result[key]=value
    return result


def keyed_schema(ids):
    aliases={f"d{i+1:02d}":uid for i,uid in enumerate(ids)}
    assessment={"type":"string","enum":["preserved","material_defect","uncertain"]}
    value={"type":"object","properties":{"choice":{"type":"string","enum":["original","proposal"]},
                                         "original_assessment":assessment,
                                         "proposal_assessment":assessment,
                                         "source_anchor":{"type":"string"},
                                         "reason":{"type":"string"}},
           "required":["choice","original_assessment","proposal_assessment","source_anchor","reason"],
           "additionalProperties":False}
    schema={"type":"object","properties":{"decisions":{"type":"object",
                "properties":{k:value for k in aliases},"required":list(aliases),
                "additionalProperties":False}},"required":["decisions"],"additionalProperties":False}
    return aliases,schema


def keyed_decisions(reply, aliases, payload):
    """Admit assessments only for their owned source; derive asymmetric choices.

    A literal anchor binds the claim to an actual source/evidence string, not
    its truth. The assessments and reason remain model interpretations.
    """
    rows={r["utterance_id"]:r for r in payload["complete_target_passage"]}
    owned={d["key"]:d["target_ids"] for d in payload["comparisons"]}
    if set(owned)!=set(aliases):
        raise ValueError("invalid_comparison_ownership")
    captions=payload.get("caption_alternatives",[])
    choice=(reply.get("choices") or [{}])[0]
    if choice.get("finish_reason")!="stop":
        raise ValueError("incomplete_keyed_comparison")
    parsed=json.loads(choice["message"]["content"],object_pairs_hook=_unique)
    if not isinstance(parsed,dict) or set(parsed)!={"decisions"}:
        raise ValueError("invalid_keyed_comparison_envelope")
    values=parsed["decisions"]
    if not isinstance(values,dict) or set(values)!=set(aliases):
        raise ValueError("invalid_keyed_comparison_ids")
    result={}
    for alias,item in values.items():
        if (not isinstance(item,dict)
                or set(item)!={"choice","original_assessment","proposal_assessment","source_anchor","reason"}
                or item["choice"] not in ("original","proposal")
                or any(item[k] not in ("preserved","material_defect","uncertain")
                       for k in ("original_assessment","proposal_assessment"))
                or not isinstance(item["source_anchor"],str)
                or not isinstance(item["reason"],str) or not item["reason"].strip()):
            raise ValueError("invalid_keyed_comparison_value")
        uid=aliases[alias]
        anchor=item["source_anchor"]
        source_strings=[rows[member]["source_text"] for member in owned[alias]]
        source_strings.extend(cap["literal_text"] for record in captions
                              if record["id"] in owned[alias] for cap in record["alternatives"])
        contrast=(item["original_assessment"],item["proposal_assessment"])
        decisive=contrast in (("preserved","material_defect"),("material_defect","preserved"))
        if (decisive or anchor) and (not anchor.strip() or not any(anchor in s for s in source_strings)):
            raise ValueError("unbound_comparison_source_anchor")
        preference=item["choice"]
        selected=("original" if contrast==("preserved","material_defect") else
                  "proposal" if contrast==("material_defect","preserved") else preference)
        result[uid]={"utterance_id":uid,**item,"model_preference":preference,"choice":selected}
    return result


def comparison_messages(messages, ids, *, recovery=False):
    """Keep detailed source observations once; short aliases own each decision."""
    alternate=[dict(x) for x in messages]
    data=json.loads(alternate[-1]["content"])
    aliases,schema=keyed_schema(ids)
    by_id={v:k for k,v in aliases.items()}
    # Exact detailed rows once, including connected alternatives and source
    # uncertainty. Other rows are read-only; no redundant joined strings.
    decisions=[]
    owned=set()
    for item in data["comparisons"]:
        uid=item["utterance_id"]
        if uid in by_id:
            decisions.append({"key":by_id[uid],"target_ids":[uid],"atomic":False})
            owned.add(uid)
    for passage in data["passage_checks"]:
        uid=passage["utterance_id"]
        if uid in by_id:
            decisions.append({"key":by_id[uid],"target_ids":passage["target_ids"],"atomic":True})
            owned.update(passage["target_ids"])
    if {x["key"] for x in decisions}!=set(aliases):
        raise ValueError("Missing comparison ownership")
    data["comparisons"]=decisions
    del data["passage_checks"]
    data["caption_interpretations"]=[x for x in data["caption_interpretations"] if x["id"] in owned]
    if "candidate_discourse_terms" in data:
        # Other decisions' relevant hypotheses remain context, never verdict
        # owners or accepted ledger entries, including during recovery.
        targets=[row for row in data["complete_target_passage"]
                 if row["utterance_id"] in owned]
        terms=[]
        for record in data["candidate_discourse_terms"]:
            if record["id"] in owned:
                terms.append(record)
            else:
                relevant=[term for term in record["terms"]
                          if any(term_applies(term,t) for t in targets)]
                if relevant:
                    terms.append({**record,"terms":relevant,"context_only":True})
        data["candidate_discourse_terms"]=terms
    cited={v for x in data["caption_interpretations"] for v in x["caption_ids"]}
    if "caption_alternatives" in data:
        data["caption_alternatives"]=[x for x in data["caption_alternatives"] if x["id"] in owned]
        cited.update(cap["caption_id"] for x in data["caption_alternatives"]
                     for cap in x["alternatives"])
    data["supplementary_observations"]=[x for x in data["supplementary_observations"]
        if x.get("target_id") in owned or any(v["caption_id"] in cited for v in x.get("visible_text",[]))]
    # Strip transport/usage metadata, retain exact observation content and
    # identities. Full receipts remain in progress and output.
    data["supplementary_observations"]=[{k:v for k,v in x.items() if k not in
        ("model_receipt","provider")} for x in data["supplementary_observations"]]
    alternate[-1]["content"]=json.dumps(data,ensure_ascii=False,separators=(",",":"))
    alternate[0]["content"]=alternate[0]["content"].replace(
        "Return one decision per supplied row AND passage ID.","").replace(
        "For each passage_checks ID","For each atomic comparison key").replace(
        "Inspect source_occurrences separately","Inspect constituent complete_target_passage rows separately").replace(
        "Return only supplied verdict IDs.","").replace(
        "For an atomic_connected_allocation passage","For a comparison with atomic=true")
    alternate[0]["content"]+=(
        " RESPONSE CONTRACT: comparisons contains the only requested short keys. "
        "Use complete_target_passage rows in target_ids order to read exact source, primary and proposal; "
        "atomic=true means evaluate the entire allocation as one decision. Other rows are read-only. "
        "Return decisions as an OBJECT with exactly the supplied short keys, not an array, no utterance_id "
        "fields or canonical passage hashes. Each value contains choice and a concise specific reason. "
        "Avoid repeated whitespace and long reasoning in the final answer."
        + (" This is a bounded recovery subset; judge only its keys." if recovery else ""))
    return constrain_comparison(alternate),aliases,schema


def constrain_comparison(messages):
    """Apply the same comparison contract to ordinary and frozen keyed inputs."""
    alternate=[dict(m) for m in messages]
    old="Each value contains choice and a concise specific reason."
    if alternate[0]["content"].count(old)!=1:
        raise ValueError("Expected original keyed response contract")
    alternate[0]["content"]=alternate[0]["content"].replace(old,
        "Each value contains original_assessment, proposal_assessment, source_anchor, choice and reason. "
        "Assess each actual candidate independently before choosing: preserved means no demonstrated "
        "material meaning defect; material_defect means a consequential omission, contradiction, "
        "unsupported addition or changed relation supported by actual source evidence; uncertain means "
        "the available evidence cannot establish that assessment. For both candidates check every "
        "owned clause, especially explicit prohibitions, conditions and their consequences, agency, "
        "vocatives versus destinations, meaningful quantities and term components. A stylistic or "
        "uncertain pronoun preference cannot compensate for a lost explicit proposition. For an "
        "atomic allocation assess the complete ordered unit, not an isolated fragment. A clear "
        "preserved versus material_defect contrast determines selection regardless of choice. "
        "For that contrast quote a short exact contiguous source-language anchor from an owned "
        "source_text or its associated caption_alternatives literal_text. For other comparisons "
        "use an exact owned anchor or an empty string. Do not quote unrelated context, invent "
        "evidence or equate a caption with admitted spoken wording. In reason state the actual "
        "meaning difference in the two strings; if both are imperfect or uncertain choose the "
        "better supported one, keeping original on ties or inconclusive evidence. "
        "Choice is your preference, not permission to ignore an established material defect. "
        "Keep the final answer compact; no additional translations or verdicts.")
    return alternate

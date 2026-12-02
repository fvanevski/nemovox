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
from nvidia_transcribe.semantic_context import text_digest
from nvidia_transcribe import allocation_review as allocations


SCHEMA = "native-review-progress/v5"

# Bind wire labels to literal alternatives, not free-text reason semantics.
CHOICE_BINDING = (
    'Use exactly "original" to select the machine_translation (primary), or "proposal" '
    'to select the proposed_translation. For atomic=true the choice applies to all constituents. '
)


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


def keyed_schema(ids, *, allocation_choices=None):
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError("Duplicate or empty comparison identities")
    aliases={f"d{i+1:02d}":uid for i,uid in enumerate(ids)}
    value={"type":"object","properties":{"choice":{"type":"string","enum":["original","proposal"]},
                                         "reason":{"type":"string"}},
           "required":["choice","reason"],"additionalProperties":False}
    allocation_choices=allocation_choices or {}
    if not set(allocation_choices)<=set(aliases):
        raise ValueError("Unknown allocation keys")
    values={k:deepcopy(value) for k in aliases}
    for k,choices in allocation_choices.items():
        if not choices or list(choices)!=[c for c in allocations.CODES if c in choices] or choices[0]!="00":
            raise ValueError("Invalid explicit allocation vocabulary")
        values[k]["properties"]["choice"]["enum"]=list(choices)
    schema={"type":"object","properties":{"decisions":{"type":"object",
                "properties":values,"required":list(aliases),
                "additionalProperties":False}},"required":["decisions"],"additionalProperties":False}
    return aliases,schema


def preflight_schema(schema):
    """Check the supported closed-object/array/enum response schema subset.

    This is a local contract check, not a claim of general JSON Schema or
    provider compatibility. Reject duplicate required names before inference.
    """
    if not isinstance(schema,dict):
        raise ValueError("Invalid response schema node")
    if "properties" in schema:
        props=schema["properties"]
        required=schema.get("required")
        if (schema.get("type")!="object" or not isinstance(props,dict)
                or not isinstance(required,list) or len(required)!=len(set(required))
                or set(required)!=set(props) or schema.get("additionalProperties") is not False):
            raise ValueError("Response schema required/properties identity or uniqueness mismatch")
        for value in props.values():
            preflight_schema(value)
    if "items" in schema:
        preflight_schema(schema["items"])
    if "enum" in schema:
        if not isinstance(schema["enum"],list) or not schema["enum"] or len(schema["enum"])!=len(set(schema["enum"])):
            raise ValueError("Invalid response schema enum")


def keyed_decisions(reply, aliases, schema=None):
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
        if (not isinstance(item,dict) or set(item)!={"choice","reason"}
                or item["choice"] not in (schema["properties"]["decisions"]["properties"][alias]["properties"]["choice"]["enum"]
                                           if schema else ("original","proposal"))
                or not isinstance(item["reason"],str) or not item["reason"].strip()):
            raise ValueError("invalid_keyed_comparison_value")
        uid=aliases[alias]
        result[uid]={"utterance_id":uid,**item}
    return result


def comparison_ownership(payload, schema):
    """Validate the actual ordered wire allocation, including read-only rows.

    Return canonical aliases, complete ordered rows and owned member lists.
    Semantic reason correctness is not machine-verifiable here.
    """
    aliases = {}
    members_by_owner = {}
    rows = []
    seen = set()
    if (not isinstance(payload.get("ordered_passage"), list)
            or "comparisons" in payload or "complete_target_passage" in payload
            or "passage_checks" in payload):
        raise ValueError("Invalid current comparison passage")
    for block in payload["ordered_passage"]:
        if not isinstance(block, dict):
            raise ValueError("Invalid comparison block")
        if block.get("context_only") is True:
            if set(block) != {"context_only", "row"}:
                raise ValueError("Invalid context-only comparison block")
            constituents = [block["row"]]
        else:
            if (set(block) not in ({"key", "atomic", "constituents"},
                                   {"key", "atomic", "constituents", "alternatives", "proposal_choice"})
                    or type(block["atomic"]) is not bool
                    or not isinstance(block["constituents"], list)
                    or not block["constituents"]
                    or (len(block["constituents"]) > 1) != block["atomic"]
                    or not isinstance(block["key"], str)
                    or block["key"] in aliases):
                raise ValueError("Invalid comparison ownership block")
            constituents = allocations.expand_block(block)
        members = []
        for row in constituents:
            if (not isinstance(row, dict)
                    or not isinstance(row.get("utterance_id"), str)
                    or not row["utterance_id"] or row["utterance_id"] in seen
                    or any(not isinstance(row.get(field), str) for field in
                           ("source_text", "machine_translation", "proposed_translation"))):
                raise ValueError("Invalid or duplicate comparison row")
            seen.add(row["utterance_id"])
            members.append(row["utterance_id"])
            rows.append(row)
        if block.get("context_only") is not True:
            owner = ("passage:" + text_digest(json.dumps(members))
                     if block["atomic"] else members[0])
            if owner in members_by_owner:
                raise ValueError("Duplicate comparison owner")
            aliases[block["key"]] = owner
            members_by_owner[owner] = members
    keys = schema["properties"]["decisions"]["required"]
    if len(keys) != len(set(keys)) or set(keys) != set(aliases):
        raise ValueError("Comparison schema/ownership mismatch")
    allocation_choices={b["key"]:list(b["alternatives"]) for b in payload["ordered_passage"] if "alternatives" in b}
    expected_aliases, expected_schema = keyed_schema([aliases[key] for key in keys],allocation_choices=allocation_choices)
    if aliases != expected_aliases or schema != expected_schema:
        raise ValueError("Invalid comparison schema or alias identity")
    return aliases, rows, members_by_owner


def comparison_messages(messages, ids, *, recovery=False):
    """Bind each decision directly to ordered exact alternatives and context."""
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
    if len(decisions) != len(aliases) or {x["key"] for x in decisions} != set(aliases):
        raise ValueError("Missing or duplicate comparison ownership")
    del data["comparisons"]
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
    rows = data.pop("complete_target_passage")
    row_ids = [row["utterance_id"] for row in rows]
    if len(row_ids) != len(set(row_ids)):
        raise ValueError("Duplicate comparison passage rows")
    by_id_row = {row["utterance_id"]: row for row in rows}
    owners = {}
    for decision in decisions:
        members = decision["target_ids"]
        if (not isinstance(members, list) or not members
                or len(members) != len(set(members))
                or not set(members) <= set(row_ids)
                or set(members).intersection(owners)
                or (len(members) > 1) != decision["atomic"]):
            raise ValueError("Invalid or overlapping comparison ownership")
        for member in members:
            owners[member] = decision
    ordered = []
    for row in rows:
        uid = row["utterance_id"]
        decision = owners.get(uid)
        if decision is None:
            ordered.append({"context_only": True, "row": row})
        elif uid == decision["target_ids"][0]:
            ordered.append({"key": decision["key"], "atomic": decision["atomic"],
                            "constituents": [by_id_row[m] for m in decision["target_ids"]]})
    data["ordered_passage"] = ordered
    actual_aliases, reconstructed, _ = comparison_ownership(data, schema)
    if reconstructed != rows or actual_aliases != aliases:
        raise ValueError("Comparison passage order/content or owner changed")
    alternate[-1]["content"]=json.dumps(data,ensure_ascii=False,separators=(",",":"))
    alternate[0]["content"]=alternate[0]["content"].replace(
        "Return one decision per supplied row AND passage ID.","").replace(
        "For each passage_checks ID","For each atomic comparison key").replace(
        "Inspect source_occurrences separately","Inspect constituent rows separately").replace(
        "Inspect constituent complete_target_passage rows separately","Inspect constituent rows separately").replace(
        "Return only supplied verdict IDs.","").replace(
        "For an atomic_connected_allocation passage","For a comparison with atomic=true")
    alternate[0]["content"]+=(
        " RESPONSE CONTRACT: decision records in ordered_passage contain the only requested short keys. "
        "Read ordered_passage in order. Each decision record contains its exact constituent source, "
        "primary and proposal rows; atomic=true means evaluate the entire allocation as one decision. "
        "Records marked context_only are read-only. "
        "Return decisions as an OBJECT with exactly the supplied short keys, not an array, no utterance_id "
        "fields or canonical passage hashes. Each value contains choice and a concise specific reason. "
        + CHOICE_BINDING
        + "Avoid repeated whitespace and long reasoning in the final answer."
        + (" This is a bounded recovery subset; judge only its keys." if recovery else ""))
    alternate,schema=project_owned_messages(alternate,aliases)
    return alternate,aliases,schema


def project_owned_messages(messages, aliases):
    """Actual lossless wire projection also used by exact fixed-input study."""
    schema=keyed_schema(list(aliases.values()))[1]
    data=json.loads(messages[-1]["content"])
    expected=comparison_ownership(data,schema)
    if expected[0]!=aliases:
        raise ValueError("Projection alias mismatch")
    alternate=deepcopy(messages)
    projected=deepcopy(data)
    projected["ordered_passage"]=[allocations.project_block(b) for b in data["ordered_passage"]]
    allocation_choices={b["key"]:list(b["alternatives"]) for b in projected["ordered_passage"] if "alternatives" in b}
    if allocation_choices:
        alternate[-1]["content"]=json.dumps(projected,ensure_ascii=False,separators=(",",":"))
        _,schema=keyed_schema(list(aliases.values()),allocation_choices=allocation_choices)
        if alternate[0]["content"].count(CHOICE_BINDING)!=1:
            raise ValueError("Missing binary choice contract")
        alternate[0]["content"]=alternate[0]["content"].replace(CHOICE_BINDING,
            "For binary keys use original for primary or proposal for proposed text. ")
        alternate[0]["content"]=alternate[0]["content"].replace(
            "Choose proposal only when materially better supported or clearer without meaning loss or new material error.",
            "Choose changed text only when materially better supported or clearer without meaning loss or new material error.").replace(
            "If both are imperfect choose the more faithful one when supported; if tied or inconclusive keep original.",
            "If alternatives are imperfect choose the more faithful complete allocation when supported; if tied or inconclusive keep the primary allocation for that key.")
        alternate[0]["content"]=alternate[0]["content"].replace(
            "Each decision record contains its exact constituent source, primary and proposal rows;",
            "Each decision record contains exact source and primary/proposal rows or explicit allocations;")
        alternate[0]["content"]+=allocations.GUIDANCE
    preflight_schema(schema)
    if comparison_ownership(projected,schema)!=expected:
        raise ValueError("Explicit comparison changed ownership")
    return alternate,schema

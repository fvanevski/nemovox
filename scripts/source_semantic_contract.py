"""Diagnostic source-semantic adjudication contracts, not production authority.

A source record is a fallible model interpretation. Literal citation checking
authenticates its inputs, not its linguistic correctness. The diagnostic
never writes selected production rows, source/MT, or display ownership.
"""
from __future__ import annotations

from copy import deepcopy
import json

from nvidia_transcribe.recording_context import digest, encode
from nvidia_transcribe import review_execution as ex

POLICY = "source-semantic-diagnostic/v1"
DIMENSIONS = ("role", "predicate", "polarity_scope", "modality", "quantity",
              "referent", "lexical", "relationship", "other")
LABELS = ("gain", "preserved", "loss", "uncertain")


def obj(props):
    return {"type": "object", "properties": deepcopy(props),
            "required": list(props), "additionalProperties": False}


def enum(values):
    return {"type": "string", "enum": list(values)}


def array(items, maximum, minimum=0):
    return {"type": "array", "items": deepcopy(items),
            "minItems": minimum, "maxItems": maximum}


TEXT = {"type": "string"}
CITATION = obj({"id": TEXT, "quote": TEXT})
CLAIM = obj({"dimension": enum(DIMENSIONS), "reading": TEXT,
             "status": enum(("explicit", "inferred", "unresolved")),
             "citations": array(CITATION, 4, 1)})
LINK = obj({"anchor_id": TEXT, "target_id": TEXT, "anchor_quote": TEXT,
            "target_quote": TEXT, "relation": enum(("referent", "lexical", "discourse")),
            "applicability": TEXT})
RECORD = obj({"claims": array(CLAIM, 5, 1), "prior_links": array(LINK, 2)})


def preflight(schema):
    """Validate the deliberately small, closed schema subset used here."""
    kind = schema["type"]
    if kind == "object":
        props = schema["properties"]
        required = schema["required"]
        if (len(required) != len(set(required)) or set(required) != set(props)
                or schema["additionalProperties"] is not False):
            raise ValueError("Invalid required field identity")
        for sub in props.values():
            preflight(sub)
    elif kind == "array":
        if not 0 <= schema["minItems"] <= schema["maxItems"]:
            raise ValueError("Invalid array bounds")
        preflight(schema["items"])
    elif kind == "string":
        if "enum" in schema and (not schema["enum"] or len(schema["enum"]) != len(set(schema["enum"]))):
            raise ValueError("Invalid enum")
    else:
        raise ValueError("Unsupported diagnostic schema type")


def validate_value(value, schema):
    kind = schema["type"]
    if kind == "object":
        if not isinstance(value, dict) or set(value) != set(schema["required"]):
            raise ValueError("Unexpected response fields")
        for k, sub in schema["properties"].items():
            validate_value(value[k], sub)
    elif kind == "array":
        if not isinstance(value, list) or not schema["minItems"] <= len(value) <= schema["maxItems"]:
            raise ValueError("Unexpected response array")
        for item in value:
            validate_value(item, schema["items"])
    elif kind == "string":
        if not isinstance(value, str) or not value.strip() or len(value) > 1600:
            raise ValueError("Empty or excessive diagnostic text")
        if "enum" in schema and value not in schema["enum"]:
            raise ValueError("Unexpected categorical value")


def read_reply(response, schema):
    choices = response["choices"]
    if len(choices) != 1 or choices[0]["finish_reason"] != "stop":
        raise ValueError("Incomplete diagnostic generation")
    value = json.loads(choices[0]["message"]["content"], object_pairs_hook=ex._unique)
    validate_value(value, schema)
    return value


def make_case(label, request, *, anchors=(), synthetic=False, exposure="development_exposed",
              historical=None):
    p = json.loads(request["messages"][-1]["content"])
    aliases, rows, members = ex.comparison_ownership(p, request["schema"])
    ctx = p["recording_context"]
    columns = ctx["columns"]
    if "source" not in columns or "provisional_english" not in columns:
        raise ValueError("Bilingual recording context required")
    dialogue = {r[columns.index("id")]: dict(zip(columns, r, strict=True)) for r in ctx["dialogue"]}
    if len(dialogue) != len(ctx["dialogue"]):
        raise ValueError("Duplicate source dialogue ID")
    for row in rows:
        uid = row["utterance_id"]
        if uid not in dialogue or row["source_text"] != dialogue[uid]["source"]:
            raise ValueError("Target differs from admitted source dialogue")
        if row["machine_translation"] != dialogue[uid]["provisional_english"]:
            raise ValueError("Target differs from primary recording English")
    owners = {}
    for block in p["ordered_passage"]:
        if "key" not in block:
            continue
        key = block["key"]
        r = block["constituents"]
        a = [{"id": x["utterance_id"], "english": x["machine_translation"]} for x in r]
        b = [{"id": x["utterance_id"], "english": x["proposed_translation"]} for x in r]
        hypotheses = [x.get("connected_hypothesis") or {} for x in r]
        review_only = any(h.get("kind") == "review_passage/v1" for h in hypotheses)
        if review_only:
            h = hypotheses[0]
            if (len(r) != 2 or any(v != h for v in hypotheses)
                    or set(h) != {"schema", "kind", "constituents", "candidate_id"}
                    or h["schema"] != "connected-translation/v1"
                    or h["candidate_id"] != "passage-" + digest(
                        {k: v for k, v in h.items() if k != "candidate_id"})):
                raise ValueError("Invalid review-only candidate identity")
            indices = []
            if len(h["constituents"]) != 2:
                raise ValueError("Invalid review-only candidate membership")
            for row, obs in zip(r, h["constituents"], strict=True):
                uid = row["utterance_id"]
                d = dialogue[uid]
                if (obs["id"] != uid or obs["source_text"] != d["source"]
                        or obs["speaker_id"] != d["speaker"]
                        or obs["interval"] != [d["start"], d["end"]]
                        or type(obs["native_event_index"]) is not int):
                    raise ValueError("Review-only candidate source observation differs")
                indices.append(obs["native_event_index"])
            if indices[1] != indices[0] + 1:
                raise ValueError("Nonconsecutive review-only candidate")
        four = len(r) == 2 and (synthetic or review_only)
        options = ({"".join(bits): [deepcopy(b[i] if bit == "1" else a[i])
                                   for i, bit in enumerate(bits)]
                    for bits in ("00", "01", "10", "11")} if four else
                   {"original": a, "proposal": b})
        owners[key] = {"owner_id": aliases[key], "target_ids": members[aliases[key]],
                       "primary": "00" if four else "original", "options": options}
    owned = {uid for o in owners.values() for uid in o["target_ids"]}
    prior = {}
    order = list(dialogue)
    for a in anchors:
        uid = a["id"]
        if (uid in owned or uid not in dialogue or uid in prior
                or order.index(uid) >= min(order.index(v) for v in owned)
                or a["source"] != dialogue[uid]["source"]
                or a["primary"] != dialogue[uid]["provisional_english"]
                or a["selected"] == a["primary"] or not a.get("receipt")):
            raise ValueError("Invalid prior anchor membership or receipt")
        if not synthetic and a["receipt"].get("basis") != "actual_prior_comparative_selection":
            raise ValueError("Natural anchor lacks actual selection provenance")
        prior[uid] = deepcopy(a)
    return {"label": label, "request": deepcopy(request), "owners": owners,
            "prior": prior, "synthetic": synthetic, "exposure": exposure,
            "historical": deepcopy(historical)}


def source_payload(case, *, primary_visible=False):
    """Whitelist source observations; do not redact an English-bearing payload in place."""
    p = json.loads(case["request"]["messages"][-1]["content"])
    ctx = p["recording_context"]
    columns = ["id", "speaker", "start", "end", "source"]
    if primary_visible:
        columns.append("provisional_english")
    indices = [ctx["columns"].index(k) for k in columns]
    return {"source_language": p["source_language"],
            "source_dialogue": {"columns": columns, "coverage": ctx["coverage"],
                                "dialogue": [[r[i] for i in indices] for r in ctx["dialogue"]]},
            "owners": {k: o["target_ids"] for k, o in case["owners"].items()},
            "eligible_prior_ids": list(case["prior"])}


SOURCE_GUIDANCE = (
    "Interpret the actual source dialogue for the requested owners. Speaker and "
    "timing are observations, not proof of grammatical agent or turn identity. "
    "Identify consequential predicate, roles, polarity, modality, quantity, "
    "referent, lexical meaning or cross-occurrence scope, only where relevant. "
    "Represent unresolved alternatives explicitly; do not force a reading. "
    "Cite exact source substrings with occurrence IDs, including an owned "
    "target for each claim. Do not compose a subtitle or evaluate English "
    "alternatives. For eligible earlier selected occurrence IDs, nominate a "
    "link only if an identifiable semantic relation could help resolve a current "
    "target; cite exact anchor and target source substrings and explain the "
    "applicability. Do not infer equivalence from repetition alone. "
    "Return compact records for exactly the supplied keys."
)


def source_request(case, *, primary_visible=False):
    payload = source_payload(case, primary_visible=primary_visible)
    schema = obj({"records": obj({k: RECORD for k in case["owners"]})})
    return {"messages": [{"role": "system", "content": SOURCE_GUIDANCE +
                         (" Provisional primary English is available as a fallible hypothesis."
                          if primary_visible else " No primary or proposed English is supplied.")},
                         {"role": "user", "content": encode(payload)}], "schema": schema}


def verify_records(case, records):
    """Check literal evidence ownership, not semantic accuracy."""
    payload = source_payload(case)
    source = {r[0]: r[4] for r in payload["source_dialogue"]["dialogue"]}
    if set(records) != set(case["owners"]):
        raise ValueError("Source record owner mismatch")
    validate_value({"records": records}, source_request(case)["schema"])
    for key, record in records.items():
        targets = set(case["owners"][key]["target_ids"])
        for claim in record["claims"]:
            citations = claim["citations"]
            if not any(c["id"] in targets for c in citations):
                raise ValueError("Claim lacks owned source citation")
            for citation in citations:
                if citation["quote"] not in source.get(citation["id"], ""):
                    raise ValueError("Source citation not observed")
        for link in record["prior_links"]:
            if (link["anchor_id"] not in case["prior"] or link["target_id"] not in targets
                    or link["anchor_quote"] not in source[link["anchor_id"]]
                    or link["target_quote"] not in source[link["target_id"]]):
                raise ValueError("Invalid prior applicability citation")
    return records


def reveal_prior(case, records):
    verify_records(case, records)
    result = {}
    for key, record in records.items():
        links = []
        for link in record["prior_links"]:
            a = case["prior"][link["anchor_id"]]
            links.append({"link": deepcopy(link), "prior_source": a["source"],
                          "prior_primary": a["primary"], "prior_selected": a["selected"],
                          "receipt_sha256": digest(a["receipt"]),
                          "authority": "fallible_prior_selection_not_independent_source"})
        if links:
            result[key] = links
    return result


COMPARE_GUIDANCE = (
    "Select one of the exact complete allocations for each decision key, using "
    "the actual source and full recording context. The diagnostic_options arrays "
    "are exhaustive permitted English allocations for that key; the supplied "
    "primary label preserves all primary strings. Never generate a new string "
    "or combine options after judgment. Context-only rows have no decision. "
    "Preserve participant roles, scope, modality, quantity, polarity, referents "
    "and meaningful separate turns. Prefer supported material improvement "
    "without a new material loss; keep the primary when tied or unresolved. "
    "An optional source_semantic_record is a fallible earlier interpretation, "
    "not new source evidence. Check its literal citations and reject it when "
    "inconsistent with the source. Optional linked_prior_selections are fallible "
    "earlier decisions, not corroboration or permission for string replacement. "
    "Return only the requested keys and concise specific reasons."
)


def compare_request(case, *, assessed=False, records=None, linked=False,
                    samecall=False, reverse=False, binary_only=False):
    if samecall and (records is not None or not assessed):
        raise ValueError("Invalid same-call control")
    if linked and records is None:
        raise ValueError("Prior selection reveal requires a source record")
    p = json.loads(case["request"]["messages"][-1]["content"])
    if "selected_english_context" in p["recording_context"]:
        raise ValueError("Unexpected historical progressive context")
    p["diagnostic_options"] = {}
    # Preserve original evidence and read-only rows. Owned English is
    # represented only in exact option arrays, not interleaved duplicates.
    for block in p["ordered_passage"]:
        if "key" in block:
            block["constituents"] = [{k: v for k, v in row.items()
                if k not in ("machine_translation", "proposed_translation")}
                for row in block["constituents"]]
    values = {}
    for key, owner in case["owners"].items():
        options = owner["options"]
        if binary_only and len(options) == 4:
            options = {k: options[k] for k in ("00", "11")}
        opts = list(options.items())
        if reverse:
            opts.reverse()
        p["diagnostic_options"][key] = {"primary": owner["primary"], "allocations": [
            {"choice": label, "members": deepcopy(rows)} for label, rows in opts]}
        fields = {"choice": enum(options), "reason": TEXT}
        if assessed:
            # Assess each member and the relationship for the SELECTED option
            # versus primary; do not give dependency labels downstream authority.
            fields = {"members": obj({uid: obj({"label": enum(LABELS), "reason": TEXT})
                                      for uid in owner["target_ids"]}),
                      "relationship": obj({"label": enum(LABELS), "reason": TEXT}), **fields}
        if samecall:
            fields = {"source_reading": RECORD, **fields}
        values[key] = obj(fields)
    prompt = COMPARE_GUIDANCE
    if assessed:
        prompt += (" For the chosen allocation versus the primary, separately assess each member "
                   "and their relationship: gain, preserved, loss or material uncertainty "
                   "(uncertain). Record a source-specific reason. If choosing primary, "
                   "its relative labels are preserved. Do not hide a loss in an overall gain.")
    if samecall:
        p["source_analysis_contract"] = {"eligible_prior_ids": list(case["prior"])}
        prompt += (" For source_reading, identify consequential source meaning, mark explicit, "
                   "inferred or unresolved claims, cite exact source substrings with IDs including "
                   "an owned target for each claim, and nominate only genuinely applicable prior "
                   "links with exact source citations and reasons. The alternatives are visible "
                   "in this same call; this is not an independently obtained interpretation.")
    if records is not None:
        verify_records(case, records)
        p["source_semantic_record"] = deepcopy(records)
    if linked:
        p["linked_prior_selections"] = reveal_prior(case, records)
        if not p["linked_prior_selections"]:
            raise ValueError("No applicable prior selection nominated")
    schema = obj({"decisions": obj(values)})
    return {"messages": [{"role": "system", "content": prompt},
                         {"role": "user", "content": encode(p)}], "schema": schema}


def verify_comparison_request(case, request):
    """Reconstruct the exact submitted diagnostic request, not just its keys."""
    p = json.loads(request["messages"][-1]["content"])
    values = request["schema"]["properties"]["decisions"]["properties"]
    if set(values) != set(case["owners"]):
        raise ValueError("Diagnostic request owner mismatch")
    first = next(iter(values.values()))["properties"]
    assessed = "members" in first
    samecall = "source_reading" in first
    records = p.get("source_semantic_record")
    linked = "linked_prior_selections" in p
    # Reconstruct one of the explicitly supported deterministic projections.
    for reverse in (False, True):
        for binary in (False, True):
            if request == compare_request(case, assessed=assessed, records=records,
                    linked=linked, samecall=samecall, reverse=reverse, binary_only=binary):
                return
    raise ValueError("Diagnostic exact option/evidence projection mismatch")


def map_decisions(case, request, response):
    verify_comparison_request(case, request)
    decisions = read_reply(response, request["schema"])["decisions"]
    result = {}
    for key, decision in decisions.items():
        owner = case["owners"][key]
        choice = decision["choice"]
        effective = choice
        veto = None
        if "members" in decision and choice != owner["primary"]:
            labels = [v["label"] for v in decision["members"].values()] + [decision["relationship"]["label"]]
            if "loss" in labels or "uncertain" in labels or "gain" not in labels:
                effective = owner["primary"]
                veto = "reported_loss_uncertainty_or_no_gain"
        result[key] = {"raw": deepcopy(decision), "effective_choice": effective, "veto": veto,
                       "owner_id": owner["owner_id"], "reported_allocation": owner["options"][choice],
                       "selected_allocation": owner["options"][effective],
                       "production_delivery": False}
    if any("source_reading" in d for d in decisions.values()):
        verify_records(case, {k: d["source_reading"] for k, d in decisions.items()})
    return result


def validate_case(case):
    rebuilt = make_case(case["label"], case["request"], anchors=case["prior"].values(),
                        synthetic=case["synthetic"], exposure=case["exposure"],
                        historical=case["historical"])
    if rebuilt != case:
        raise ValueError("Frozen diagnostic options or provenance changed")
    for req in (source_request(case), source_request(case, primary_visible=True),
                compare_request(case), compare_request(case, assessed=True),
                compare_request(case, assessed=True, samecall=True)):
        preflight(req["schema"])
    return case

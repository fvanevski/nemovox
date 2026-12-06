"""Native source-only interpretation with exact owned-row receipts.

These are fallible semantic advisories, never acoustic observations or
selection authority. An admitted response is reusable only for its exact
source/request/control binding. No experiment runner is a runtime dependency.
"""
from __future__ import annotations

from copy import deepcopy
import json

from nvidia_transcribe import connected_units
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.semantic_processing import unique_object

SCHEMA = "nemovox-source-interpretation/v1"
_MAX_TEXT = 2000
_MAX_CITATIONS = 12

INTERPRET = (
    "Interpret only the supplied native dialogue, not an English subtitle. "
    "Read the chronology and complete connected source passage. For each owned key "
    "identify the supported core propositions and speech act, including agency, "
    "polarity, idioms, referents and discourse. Give a plausible reading h1. "
    "If a second reading is permitted, give h2 only when genuinely materially distinct "
    "and supported; otherwise use an empty string. Separate consequential uncertainty "
    "from incidental uncertainty; an unresolved detail does not erase supported core meaning. "
    "Cite actual source_id and a verbatim nonempty source quote for the owned row "
    "and any relevant context. Context-only rows are not additional owners. "
    "The ASR text may be fallible. Never invent words, timing, identity or observations. "
    "Return meanings, not polished translations. Return exactly the requested keys."
)
ADJUDICATE = (
    "Adjudicate the hypotheses independently against the supplied native source and chronology. "
    "They are fallible interpretations, not observations. Choose h1 or h2 only if its "
    "material claims are supported; choose unresolved if neither is adequately supported "
    "or a consequential distinction remains unresolved. Do not force abstention merely "
    "because an incidental detail is uncertain. State the supported core even if unresolved. "
    "Cite verbatim source quotes and source IDs, including the owned row. "
    "Never invent source observations or generate subtitle alternatives. Return exactly the requested keys."
)
ADVISORY_NOTE = (
    " Source_interpretation_advisory contains fallible source-only semantic readings, not "
    "new observations, corrected source or permission to edit. Reconstruct meaning from the "
    "actual source and evidence; disregard misbound, unsupported or incomplete readings. "
    "Preserve supported core meaning despite incidental uncertainty. Retain the existing "
    "exact response/ownership and candidate selection contract."
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _schema(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def _string():
    return {"type": "string"}


def stage_schema(keys, stage):
    cite = _schema({"source_id": _string(), "quote": _string()})
    support = {"type": "array", "items": cite, "minItems": 1, "maxItems": _MAX_CITATIONS}
    if stage == "interpretation":
        item = _schema({name: _string() for name in
                        ("core", "h1", "h2", "material_uncertainty", "incidental_uncertainty")}
                       | {"support": support})
    elif stage == "adjudication":
        item = _schema({"choice": {"type": "string", "enum": ["h1", "h2", "unresolved"]},
                        "core": _string(), "reason": _string(), "support": support})
    else:
        raise ValueError("Unknown interpretation stage")
    return _schema({stage: _schema({key: item for key in keys})})


def source_projection(context):
    """Remove every provisional-English column from a bilingual recording table."""
    _require(isinstance(context, dict) and context.get("representation") == "bilingual",
             "Source projection requires bilingual context")
    columns = context["columns"]
    _require(columns == ["id", "speaker", "start", "end", "source", "provisional_english"],
             "Unexpected recording context geometry")
    _require(all(isinstance(row, list) and len(row) == len(columns) for row in context["dialogue"]),
             "Unexpected recording row geometry")
    return {**context, "representation": "source", "columns": columns[:-1],
            "dialogue": [row[:-1] for row in context["dialogue"]]}


def source_view(rows, start, end, context, *, before, after, source_language, hypotheses):
    """Positive allowlist of current native rows; no English, glossary or answer keys."""
    projected = source_projection(context)
    all_ids = [connected_units.uid(row) for row in rows]
    _require(len(all_ids) == len(set(all_ids)) and 0 <= start < end <= len(rows),
             "Invalid source owner geometry")
    by_id = {uid: i for i, uid in enumerate(all_ids)}
    context_ids = [r[0] for r in projected["dialogue"]]
    _require(len(context_ids) == len(set(context_ids)) and set(context_ids) <= set(all_ids),
             "Invalid recording context source IDs")
    local = set(range(max(0, start - before), min(len(rows), end + after)))
    included = sorted(local | {by_id[uid] for uid in context_ids})
    source_rows = []
    for i in included:
        row = rows[i]
        _require(connected_units.native(row), "Interpretation requires native occurrence")
        obs = connected_units.observation(row)
        _require(isinstance(obs["source_text"], str), "Invalid source text")
        anchor = {**obs, "source_unit_ids": deepcopy(row.get("source_unit_ids", []))}
        source_rows.append({**anchor, "source_anchor_sha256": digest(anchor)})
    return {"schema": SCHEMA, "source_language": source_language,
            "coverage": "complete" if len(included) == len(rows) else "bounded",
            "total_occurrences": len(rows), "source_rows": source_rows,
            "owned_keys": {f"i{i + 1:02d}": all_ids[j] for i, j in enumerate(range(start, end))},
            "max_hypotheses": hypotheses}


def stage_messages(view, stage, hypotheses=None):
    payload = deepcopy(view)
    if stage == "adjudication":
        _require(isinstance(hypotheses, dict) and set(hypotheses) == set(view["owned_keys"]),
                 "Missing owned hypotheses")
        payload["hypotheses"] = deepcopy(hypotheses)
    else:
        _require(stage == "interpretation" and hypotheses is None, "Invalid interpretation stage")
    return [{"role": "system", "content": ADJUDICATE if stage == "adjudication" else INTERPRET},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))}]


def _parse(response, view, stage, hypotheses=None):
    choices = response.get("choices")
    _require(isinstance(choices, list) and len(choices) == 1
             and choices[0].get("finish_reason") == "stop", "Incomplete interpretation response")
    raw = choices[0]["message"]["content"]
    _require(isinstance(raw, str), "Invalid interpretation content")
    parsed = json.loads(raw, object_pairs_hook=unique_object)
    keys = view["owned_keys"]
    _require(isinstance(parsed, dict) and set(parsed) == {stage}
             and isinstance(parsed[stage], dict) and set(parsed[stage]) == set(keys),
             "Interpretation owner coverage mismatch")
    rows = {row["id"]: row for row in view["source_rows"]}
    fields = ({"core", "h1", "h2", "material_uncertainty", "incidental_uncertainty", "support"}
              if stage == "interpretation" else {"choice", "core", "reason", "support"})
    for key, item in parsed[stage].items():
        _require(isinstance(item, dict) and set(item) == fields, "Invalid interpretation fields")
        for name in fields - {"support"}:
            _require(isinstance(item[name], str) and len(item[name]) <= _MAX_TEXT,
                     "Invalid interpretation text")
        support = item["support"]
        _require(isinstance(support, list) and 1 <= len(support) <= _MAX_CITATIONS,
                 "Invalid interpretation citations")
        seen = set()
        for cite in support:
            _require(isinstance(cite, dict) and set(cite) == {"source_id", "quote"}
                     and isinstance(cite["source_id"], str) and cite["source_id"] in rows
                     and isinstance(cite["quote"], str) and bool(cite["quote"].strip())
                     and len(cite["quote"]) <= _MAX_TEXT
                     and cite["quote"] in rows[cite["source_id"]]["source_text"],
                     "Invalid source citation")
            pair = (cite["source_id"], cite["quote"])
            _require(pair not in seen, "Duplicate source citation")
            seen.add(pair)
        _require(keys[key] in {uid for uid, _ in seen}, "Owned source citation missing")
        if stage == "interpretation":
            _require(bool(item["h1"].strip()), "Missing first reading")
            _require(not item["h2"].strip() or
                     (view["max_hypotheses"] == 2 and item["h1"].strip() != item["h2"].strip()),
                     "Invalid competing reading")
            _require(bool(item["core"].strip() or item["material_uncertainty"].strip()),
                     "Missing core meaning or explicit material uncertainty")
        else:
            _require(item["choice"] in ("h1", "h2", "unresolved") and bool(item["reason"].strip()),
                     "Invalid adjudication")
            if item["choice"] != "unresolved":
                _require(bool(hypotheses[key][item["choice"]].strip()), "Selected absent hypothesis")
    return parsed[stage]


def _execute(client, progress, state, view, stage, controls, hypotheses=None):
    messages = stage_messages(view, stage, hypotheses)
    schema = stage_schema(view["owned_keys"], stage)
    kwargs = {"max_tokens": controls.max_tokens, "temperature": 0.0,
              "response_format": {"type": "json_schema", "schema": schema},
              **controls.wire(), "stop_on_whitespace_loop": True}
    binding = digest({"messages": messages, "schema": schema, "controls": kwargs})
    stages = state.setdefault("interpretation_stages", {})
    prior = stages.get(stage)
    if prior is not None:
        _require(prior.get("binding") == binding, "Stale interpretation stage binding")
        _require(prior.get("status") == "received", "Unresolved interpretation attempt; fresh run required")
        ref = prior.get("request_sha256")
        record = state["requests"].get(ref)
        _require(isinstance(record, dict) and digest(record) == ref
                 and record.get("stage") == stage and record.get("messages") == messages
                 and record.get("schema") == schema and record.get("transport_error") is None,
                 "Interpretation receipt mismatch")
        result = _parse({"choices": record["response"]}, view, stage, hypotheses)
        return result, ref, []
    # Once a downstream request exists, missing interpretation provenance
    # cannot be repaired by retrospectively generating a new advisory.
    _require(state.get("entries") is None and not state.get("proposal_request_sha256"),
             "Missing retained interpretation stage for existing proposal")
    # Durably distinguish a crash/unknown outcome from an unattempted stage.
    stages[stage] = {"binding": binding, "status": "pending"}
    progress.save()
    try:
        response = client.complete(messages=messages, **kwargs)
    except Exception as exc:
        ref = progress.request(state, stage, messages, schema,
                               {"transport_error": {"type": type(exc).__name__}})
        stages[stage] = {"binding": binding, "status": "failed", "request_sha256": ref}
        progress.save()
        raise
    ref = progress.request(state, stage, messages, schema, response)
    stages[stage] = {"binding": binding, "status": "received", "request_sha256": ref}
    progress.save()
    result = _parse(response, view, stage, hypotheses)
    return result, ref, [(stage, response)]


def interpret_batch(client, progress, state, view, config):
    hypotheses, href, executed = _execute(client, progress, state, view, "interpretation",
                                           config.interpretation_controls())
    decisions = None
    aref = None
    if config.adjudication == "source_supported":
        decisions, aref, extra = _execute(client, progress, state, view, "adjudication",
                                         config.adjudication_controls(), hypotheses)
        executed.extend(extra)
    rows = {row["id"]: row for row in view["source_rows"]}
    result = {}
    for key, owner in view["owned_keys"].items():
        hypothesis = hypotheses[key]
        decision = decisions[key] if decisions is not None else None
        result[owner] = {
            "schema": SCHEMA, "source_id": owner,
            "source_anchor_sha256": rows[owner]["source_anchor_sha256"],
            "source_view_sha256": digest(view),
            "source_truth_accepted": False,
            "core": decision["core"] if decision and decision["core"].strip() else hypothesis["core"],
            "hypotheses": {name: hypothesis[name] for name in ("h1", "h2") if hypothesis[name].strip()},
            "disposition": decision["choice"] if decision else "unselected",
            "material_uncertainty": hypothesis["material_uncertainty"],
            "incidental_uncertainty": hypothesis["incidental_uncertainty"],
            "support": decision["support"] if decision else hypothesis["support"],
            "adjudication_reason": decision["reason"] if decision else None,
            "hypothesis_request_sha256": href, "adjudication_request_sha256": aref,
        }
    return result, executed


def condition_messages(messages, advisories, owners):
    _require(len(owners) == len(set(owners)) and set(owners) <= set(advisories),
             "Interpretation advisory owner mismatch")
    result = deepcopy(messages)
    payload = json.loads(result[-1]["content"])
    _require("source_interpretation_advisory" not in payload, "Duplicate interpretation advisory")
    payload["source_interpretation_advisory"] = {uid: advisories[uid] for uid in owners}
    result[-1]["content"] = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    result[0]["content"] += ADVISORY_NOTE
    return result


def validate_advisory_payload(payload, advisories, owners, *, enabled):
    """Reconstruct the exact owner-conditioned input, including absence.

    The ledger digest alone cannot prove that a downstream request consumed
    the admitted advisory or the correct subset of it.
    """
    if not enabled:
        _require("source_interpretation_advisory" not in payload,
                 "Unexpected retained interpretation advisory")
        return
    _require(len(owners) == len(set(owners)) and set(owners) <= set(advisories),
             "Retained interpretation owner mismatch")
    expected = {uid: advisories[uid] for uid in owners}
    _require(payload.get("source_interpretation_advisory") == expected,
             "Retained interpretation advisory mismatch")


def restrict_advisory(payload, owners):
    if "source_interpretation_advisory" in payload:
        values = payload["source_interpretation_advisory"]
        _require(isinstance(values, dict) and set(owners) <= set(values),
                 "Interpretation advisory missing required owner")
        payload["source_interpretation_advisory"] = {uid: values[uid] for uid in values if uid in owners}


def preserve_group(rows, indices, advisories, policy):
    """After mandatory guards have admitted a complete group, optionally keep MT."""
    if policy != "preserve_primary_on_unresolved":
        return 0
    owners = [connected_units.uid(rows[i]) for i in indices]
    _require(set(owners) <= set(advisories), "Incomplete interpretation policy ownership")
    if not any(advisories[uid]["disposition"] == "unresolved" for uid in owners):
        return 0
    count = 0
    for i in indices:
        row = rows[i]
        guarded = row["translated_text"]
        original = row["machine_translated_text"]
        row["translation_review_interpretation_policy"] = {
            "policy": policy, "target_ids": owners, "guarded_sha256": digest(guarded),
            "final_sha256": digest(original), "disposition": "unresolved_preserve_primary",
        }
        if row.get("translation_review_status") == "corrected":
            row["translated_text"] = original
            row["translation_review_status"] = "review_rejected_interpretation_policy_preserved_machine_translation"
            count += 1
    return count

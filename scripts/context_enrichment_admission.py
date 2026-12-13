"""Qualification-only P1 context coverage; no production caller or model routing."""
from copy import deepcopy
import json

from nvidia_transcribe.recording_context import RecordingContext, digest, encode
from nvidia_transcribe.review_execution import comparison_ownership, preferred_schema
from nvidia_transcribe.ninfer_messages_client import wire_body, wire_bytes
from nvidia_transcribe.semantic_processing import unique_object

POLICY = "issue86-source-coverage/v1"
COLUMNS = ["id", "speaker", "start", "end", "source", "provisional_english"]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def body_for(kwargs):
    body, images = wire_body(kwargs["messages"], kwargs["max_tokens"],
        kwargs["thinking_budget"], kwargs["reasoning_effort"],
        kwargs["response_format"], kwargs["temperature"])
    require(not images, "text_only")
    return body


def fits_wire(kwargs, context_limit):
    body = body_for(kwargs)
    cap = body["max_tokens"]
    return (type(context_limit) is int and cap + 8 < context_limit
            and len(wire_bytes(body)) + 8192 + cap <= context_limit)


def enrich(kwargs, rows, nominations, *, max_bytes, context_limit,
           enabled=True, route="ordinary_native_bilingual"):
    """Return actual comparison kwargs and reasoned coverage receipt.

    nominations are already validated source-cited relationships, not
    independently confirmed identity or semantic findings. Only replace the
    recording table; protect every distinct source/primary/timing row and
    every actual owned/read-only detailed block. Never dispatch a call.
    """
    receipt = {"policy": POLICY, "original_sha256": digest(kwargs)}
    def bypass(reason):
        return deepcopy(kwargs), {**receipt, "status": reason,
                                 "effective_sha256": digest(kwargs)}
    if not enabled:
        return bypass("disabled")
    if route != "ordinary_native_bilingual":
        return bypass("incompatible_route")
    schema = kwargs["response_format"]["schema"]
    if preferred_schema(schema):
        return bypass("incompatible_selector")
    messages = kwargs["messages"]
    require(len(messages) == 2 and [m["role"] for m in messages] == ["system", "user"],
            "unexpected_message_shape")
    payload = json.loads(messages[-1]["content"], object_pairs_hook=unique_object)
    if any(k in payload for k in ("practical_context", "narrative_context",
                                  "source_interpretation", "physical_display_budget")):
        return bypass("incompatible_projection")
    _, passage, owners = comparison_ownership(payload, schema)
    context = RecordingContext(rows, "bilingual", max_bytes)
    table = payload.get("recording_context")
    if not isinstance(table, dict) or table.get("representation") != "bilingual":
        return bypass("incompatible_context")
    require(set(table) == {"representation", "coverage", "total_occurrences",
                           "included_occurrences", "columns", "dialogue"}
            and table["columns"] == COLUMNS, "context_table_shape")
    records = {r["id"]: [r[k] for k in ("id", "speaker")] + r["interval"]
               + [r["source"], r["english"]] for r in context.rows}
    order = {uid: i for i, uid in enumerate(records)}
    require(len(records) == len(rows), "duplicate_source")
    original = table["dialogue"]
    require(isinstance(original, list) and all(isinstance(r, list) and len(r) == 6
            and isinstance(r[0], str) and r[0] in records and r == records[r[0]]
            for r in original), "stale_table_row")
    original_ids = [r[0] for r in original]
    require(len(set(original_ids)) == len(original_ids)
            and original_ids == sorted(original_ids, key=order.get)
            and table["total_occurrences"] == len(rows)
            and table["included_occurrences"] == len(original_ids)
            and table["coverage"] == ("complete" if len(original_ids) == len(rows) else "bounded"),
            "context_table_geometry")
    detailed = set()
    for row in payload["context_before"] + passage + payload["context_after"]:
        uid = row["utterance_id"]
        require(uid in records and all(k in row for k in
            ("speaker", "start", "end", "source_text", "machine_translation"))
            and records[uid] == [uid, row["speaker"], row["start"], row["end"],
                                 row["source_text"], row["machine_translation"]],
            "stale_detailed_row")
        detailed.add(uid)
    exposed = detailed | set(original_ids)
    receipt.update(original_table_sha256=digest(table),
                   original_table_ids=original_ids, detailed_ids=sorted(detailed, key=order.get),
                   original_exposed_ids=sorted(exposed, key=order.get))
    if not isinstance(nominations, dict) or not set(nominations) <= set(owners):
        return bypass("invalid_nomination_owner")
    if any(not isinstance(ids, (list, tuple, set)) or any(
            not isinstance(uid, str) or uid not in records or not records[uid][4].strip()
            for uid in ids) for ids in nominations.values()):
        return bypass("invalid_nomination_reference")
    omitted = {owner: sorted(set(ids)-exposed, key=order.get)
               for owner, ids in nominations.items() if set(ids)-exposed}
    receipt["nominated_omitted"] = omitted
    if not omitted:
        return bypass("complete_or_no_omitted_reference")
    require(len(encode(table).encode()) <= max_bytes and fits_wire(kwargs, context_limit),
            "control_capacity_unproved")
    duplicate = [uid for uid in reversed(original_ids) if uid in detailed]
    added = set()
    removed = set()
    effective = deepcopy(kwargs)

    def candidate(ids):
        new_table = {**table, "dialogue": [records[uid] for uid in sorted(ids, key=order.get)],
                     "included_occurrences": len(ids),
                     "coverage": "complete" if len(ids) == len(rows) else "bounded"}
        new = deepcopy(kwargs)
        new["messages"][-1]["content"] = encode({**payload, "recording_context": new_table})
        return new, new_table

    for uid in sorted(set().union(*map(set, omitted.values())), key=order.get):
        trial_removed = set(removed)
        while True:
            ids = (set(original_ids) - trial_removed) | added | {uid}
            trial, new_table = candidate(ids)
            if len(encode(new_table).encode()) <= max_bytes and fits_wire(trial, context_limit):
                effective, removed = trial, trial_removed
                added.add(uid)
                break
            spare = next((v for v in duplicate if v not in trial_removed), None)
            if spare is None:
                break
            trial_removed.add(spare)
    if not added:
        return bypass("no_fit")
    new_payload = json.loads(effective["messages"][-1]["content"], object_pairs_hook=unique_object)
    actual_table = new_payload.pop("recording_context")
    expected_payload = deepcopy(payload)
    expected_payload.pop("recording_context")
    restored = deepcopy(effective)
    restored["messages"][-1]["content"] = kwargs["messages"][-1]["content"]
    require(new_payload == expected_payload and restored == kwargs,
            "noncontext_request_mutation")
    actual_ids = {r[0] for r in actual_table["dialogue"]}
    require((actual_ids | detailed) == exposed | added and removed <= detailed
            and added.isdisjoint(exposed), "coverage_loss")
    _, _, actual_owners = comparison_ownership(
        json.loads(effective["messages"][-1]["content"]), schema)
    require(actual_owners == owners, "owner_mutation")
    nominated = [owner for owner, ids in omitted.items() if added.intersection(ids)]
    return effective, {**receipt, "status": "admitted",
        "effective_sha256": digest(effective), "effective_table_sha256": digest(actual_table),
        "added_ids": sorted(added, key=order.get), "removed_duplicate_ids": sorted(removed, key=order.get),
        "effective_exposed_ids": sorted(actual_ids | detailed, key=order.get),
        "nominated_owners": nominated, "protected_owners": [o for o in owners if o not in nominated],
        "control_wire_bytes": len(wire_bytes(body_for(kwargs))),
        "treatment_wire_bytes": len(wire_bytes(body_for(effective))),
        "max_bytes": max_bytes, "context_limit": context_limit}

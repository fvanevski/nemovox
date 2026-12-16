"""Issue #105 A1: inspect frozen review requests; never invoke a model.

Private output. This diagnostic is not a production admission policy.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import unicodedata

from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_execution import SCHEMA, comparison_ownership, visual_digest


def frozen(path, expected):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("frozen input mismatch")
    return json.loads(data)


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def hits(value, span, path=()):
    if isinstance(value, str):
        exact = span in value
        normalized = normalize(span) in normalize(value)
        if exact or normalized:
            yield {"path": list(path), "match": "exact" if exact else "NFC_whitespace",
                   "value_sha256": digest(value)}
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from hits(item, span, (*path, i))
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from hits(item, span, (*path, key))


def verify_records(checkpoint):
    if checkpoint.get("schema") != SCHEMA:
        raise ValueError("unexpected review schema")
    for key, wrapped in checkpoint["records"].items():
        record = wrapped["record"]
        if digest(record) != wrapped["sha256"] or record["base_sha256"] != key:
            raise ValueError("batch digest mismatch")
        for ref, request in record["requests"].items():
            if digest(request) != ref:
                raise ValueError("request digest mismatch")
        yield key, record


def inspect(contract, checkpoint, selection):
    records = list(verify_records(checkpoint))
    rows = contract["utterances"]
    by_id = {str(row["id"]): row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("duplicate occurrence id")
    media = contract["source"]["content_sha256"]
    origin = selection["origin_owner"]
    caption_id = selection["caption_id"]
    owners = selection["owners"]
    if not isinstance(owners, list) or not owners or len(set(owners)) != len(owners):
        raise ValueError("invalid owners")
    if origin not in by_id or any(uid not in by_id for uid in owners):
        raise ValueError("unbound owner")
    observations = {}
    for batch, record in records:
        entry = (record.get("entries") or {}).get(origin, {})
        obs = entry.get("supplementary_observation") or {}
        if obs.get("kind") != "visual" or obs.get("status") != "observed":
            continue
        if obs.get("provider", {}).get("media_sha256") != media or visual_digest(obs) != obs.get("observation_sha256"):
            raise ValueError("unbound visual receipt")
        for visible in obs.get("visible_text", []):
            if visible["caption_id"] != caption_id:
                continue
            body = {k: v for k, v in visible.items() if k != "caption_id"}
            if caption_id != "visible-" + digest({"media": media, "record": body}):
                raise ValueError("visible text identity mismatch")
            observations.setdefault(digest(obs), {"receipt": obs, "visible": visible, "batches": []})["batches"].append(batch)
    if len(observations) != 1:
        raise ValueError("missing or ambiguous visual origin")
    origin_record = next(iter(observations.values()))
    literal = origin_record["visible"]["literal_text"]
    start, end = selection["start"], selection["end"]
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(literal):
        raise ValueError("invalid literal span offsets")
    span = literal[start:end]
    if not normalize(span):
        raise ValueError("blank span")
    result = {"media_sha256": media, "selection": selection,
              "origin": origin_record, "span": span, "span_sha256": digest(span), "owners": {}}
    for uid in owners:
        row = by_id[uid]
        final_refs = {stage: row.get("translation_review_" + stage + "_request_sha256")
                      for stage in ("proposal", "supplement", "comparison")}
        attempts = []
        for batch, record in records:
            entry = (record.get("entries") or {}).get(uid)
            for ref, request in record["requests"].items():
                messages = request["messages"]
                payload = json.loads(messages[-1]["content"])
                targets = {t["utterance_id"] for t in payload.get("target_utterances", [])}
                if request["stage"] in ("comparison", "comparison_recovery") and "ordered_passage" in payload:
                    _, _, membership = comparison_ownership(payload, request["schema"])
                    targets.update(v for group in membership.values() for v in group)
                is_final = [stage for stage, value in final_refs.items() if value == ref]
                if uid not in targets and not is_final:
                    continue
                matches = list(hits(payload, span, ("user_payload",)))
                matches += list(hits([m["content"] for m in messages[:-1]], span, ("prior_messages",)))
                # Keep complete payload only in original checkpoint. Field paths
                # locate exact exposure; semantic paraphrase needs separate inspection.
                attempts.append({"batch": batch, "request_sha256": ref, "stage": request["stage"],
                    "final_ref_roles": is_final, "request_owns_occurrence": uid in targets,
                    "batch_has_entry": entry is not None,
                    "target_ids": sorted(targets), "matches": matches,
                    "payload_sha256": digest(payload), "schema_sha256": digest(request["schema"]),
                    "response_sha256": digest(request["response"]),
                    "transport_error_present": bool(request.get("transport_error"))})
        missing = [stage for stage, ref in final_refs.items() if ref and
                   not any(ref == attempt["request_sha256"] for attempt in attempts)]
        result["owners"][uid] = {"final_refs": final_refs, "missing_final_refs": missing,
                                 "attempts": attempts}
    return result


def self_test():
    assert list(hits({"a": ["e\u0301  x"]}, "\u00e9 x"))[0]["match"] == "NFC_whitespace"
    assert list(hits({"a": ["prefix text suffix"]}, "text"))[0]["path"] == ["a", 0]
    assert not list(hits({"a": "unrelated"}, "text"))
    record = {"base_sha256": "b", "requests": {}}
    doc = {"schema": SCHEMA, "records": {"b": {"record": record, "sha256": digest(record)}}}
    assert list(verify_records(doc)) == [("b", record)]
    record["requests"]["wrong"] = {}
    doc["records"]["b"]["sha256"] = digest(record)
    try:
        list(verify_records(doc))
    except ValueError:
        pass
    else:
        raise AssertionError("tampered request accepted")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    for name in ("contract", "contract-sha256", "checkpoint", "checkpoint-sha256", "selection",
                 "selection-sha256", "output"):
        p.add_argument("--" + name)
    args = p.parse_args()
    if args.self_test:
        self_test()
        return
    if not all(getattr(args, name) for name in ("contract", "contract_sha256", "checkpoint",
               "checkpoint_sha256", "selection", "selection_sha256", "output")):
        p.error("all frozen input and output arguments required")
    report = inspect(frozen(args.contract, args.contract_sha256),
                     frozen(args.checkpoint, args.checkpoint_sha256),
                     frozen(args.selection, args.selection_sha256))
    report["input_sha256"] = {"contract": args.contract_sha256,
                             "checkpoint": args.checkpoint_sha256, "selection": args.selection_sha256}
    fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()

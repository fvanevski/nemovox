"""Offline #68 wire geometry; no network, model acquisition, or tokenization proxy."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from nvidia_transcribe.ninfer_messages_client import wire_body, wire_bytes
from nvidia_transcribe.ninfer_request_log import parse, project
from nvidia_transcribe.recording_context import digest

COUNTERS = ("prompt_tokens", "cached_prompt_tokens", "computed_prefill_tokens",
            "output_tokens", "model_thinking_tokens", "thinking_control_tokens", "wall_s")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def lcp(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def geometry(raw):
    body = parse(raw)
    fields = {"system": wire_bytes(body.get("system", "")),
              "messages": wire_bytes(body["messages"]),
              "schema": wire_bytes(body["output_config"]["format"]["schema"])}
    return fields


def checkpoint_rows(document):
    if document["schema"] != "native-review-progress/v6":
        raise ValueError("unsupported_checkpoint_schema")
    for key, wrapped in document["records"].items():
        record = wrapped["record"]
        if digest(record) != wrapped["sha256"] or record["base_sha256"] != key:
            raise ValueError("checkpoint_record_digest")
        for ref, request in record["requests"].items():
            if digest(request) != ref:
                raise ValueError("checkpoint_request_digest")
            attempts = request["diagnostics"].get("completion_attempts", [])
            if not attempts:
                yield {"stage": request["stage"], "logical_ref": ref,
                       "state": "no_physical_receipt"}, None
            for receipt in attempts:
                row = dict(receipt)
                row.update(stage=request["stage"], logical_ref=ref)
                try:
                    body, _ = wire_body(request["messages"], receipt["max_tokens"],
                        receipt["thinking_budget_sent"], receipt["reasoning_effort_sent"],
                        {"type": "json_schema", "schema": request["schema"]}, 0.0)
                    raw = wire_bytes(body)
                except (KeyError, TypeError, ValueError):
                    raw = None
                if raw is None or sha(raw) != receipt.get("request_sha256"):
                    row["state"] = "wire_reconstruction_unverified"
                    yield row, None
                else:
                    row["state"] = "digest_matched_reconstruction"
                    yield row, raw


def engineering_rows(root):
    summary = parse((root / "engineering-summary.json").read_bytes())
    physical = {p["sequence"]: p for p in summary["physical"]}
    logical = {p["sequence"]: p for p in summary["logical"]}
    if (len(physical) != len(summary["physical"]) or
            len(logical) != len(summary["logical"]) or set(logical) - set(physical)):
        raise ValueError("capture_sequence_identity")
    for seq, p in sorted(physical.items()):
        receipt = logical.get(seq, {}).get("receipt", {})
        row = {**receipt, "stage": p["stage"], "capture_sequence": seq}
        dest = root / f"physical-{seq:02d}"
        try:
            raw = (dest / "request.http.json").read_bytes()
            response = (dest / "response.http.json").read_bytes()
            intent = parse((dest / "intent.json").read_bytes())
            terminal = parse((dest / "terminal.json").read_bytes())["receipt"]
            valid = (p["request_sha256"] == sha(raw) == receipt["request_sha256"]
                     == intent["request_sha256"] == terminal["request_sha256"]
                     and p["response_sha256"] == sha(response) == receipt["response_sha256"]
                     == terminal["response_sha256"]
                     and all(terminal[k] == receipt[k] for k in
                             ("session_id", "client_request_id", "response_id", "native_log_sha256"))
                     and parse(response)["id"] == receipt["response_id"])
        except (OSError, KeyError, TypeError, ValueError):
            valid = False
        row["state"] = "captured_wire_bound" if valid else "capture_unverified"
        yield row, raw if valid else None


def log_index(path):
    if path is None:
        return {}
    rows = {}
    with path.open("rb") as f:
        for raw in f:
            if not raw.endswith(b"\n"):
                raise ValueError("native_log_partial_row")
            obj = parse(raw)
            if obj.get("event") in ("request_start", "request_done"):
                key = sha(raw)
                if key in rows:
                    raise ValueError("native_log_duplicate_row")
                rows[key] = obj
    return rows


def corroborate(row, log):
    if not log:
        return "native_log_unavailable"
    try:
        start = log[row["native_start_sha256"]]
        done = log[row["native_log_sha256"]]
        if any(x.get("artifact_type") != "ninfer_serve_request_log" or
               x.get("schema_version") != 33 for x in (start, done)):
            return "native_log_mismatch"
        p = project(start, done, row["response_id"])
        if (done["server_instance_id"] != row["server_instance_id"] or
                done["request"]["request_id"] != row["native_request_id"] or
                done["request"]["engine_request_id"] != row["engine_request_id"]):
            return "native_log_mismatch"
        keys = {"prompt_tokens": "prompt_tokens", "cached_prompt_tokens": "prefix_cache_hit_tokens",
                "computed_prefill_tokens": "computed_prefill_tokens", "output_tokens": "completion_tokens",
                "model_thinking_tokens": "model_thinking_tokens",
                "thinking_control_tokens": "thinking_control_tokens"}
        return ("native_log_correlated" if all(row[k] == p[v] for k, v in keys.items())
                else "native_log_mismatch")
    except (KeyError, TypeError, ValueError):
        return "native_log_unverified"


def compare(rows, log=None):
    public_rows, pairs, previous, seen = [], [], {}, set()
    for r, raw in rows:
        identity = (r.get("session_id"), r.get("server_instance_id"), r.get("native_request_id"))
        if all(v is not None for v in identity):
            if identity in seen:
                raise ValueError("duplicate_physical_identity")
            seen.add(identity)
        row = {k: r.get(k) for k in (*COUNTERS, "stage", "state", "logical_ref",
               "capture_sequence", "request_sha256", "response_sha256", "native_log_sha256",
               "native_start_sha256", "native_request_id", "engine_request_id", "session_id",
               "server_instance_id", "stop_reason", "max_tokens", "thinking_budget_sent",
               "reasoning_effort_sent")}
        row["native_log_state"] = corroborate(r, log or {})
        row["wire_bytes"] = len(raw) if raw is not None else None
        fields = geometry(raw) if raw is not None else None
        row["field_bytes"] = {k: len(v) for k, v in fields.items()} if fields else None
        row["field_sha256"] = {k: sha(v) for k, v in fields.items()} if fields else None
        row["image_blocks"] = (sum(isinstance(m["content"], list) and
            sum(b["type"] == "image" for b in m["content"]) or 0
            for m in parse(raw)["messages"]) if raw is not None else None)
        row["engine_token_prefix"] = None
        public_rows.append(row)
        if all(v is not None for v in identity) and type(identity[2]) is int:
            previous.setdefault(identity[:2], []).append((identity[2], row, raw, fields))
    for group in previous.values():
        group.sort(key=lambda x: x[0])
        for a, b in zip(group, group[1:]):
            # Never bridge a missing physical attempt or a session boundary.
            if b[0] != a[0] + 1:
                continue
            pairs.append({"first": a[1]["request_sha256"], "second": b[1]["request_sha256"],
                          "first_native_id": a[0], "second_native_id": b[0],
                          "wire_lcp_bytes": lcp(a[2], b[2]) if a[2] is not None and b[2] is not None else None,
                          "field_lcp_bytes": {k: lcp(a[3][k], b[3][k]) for k in a[3]}
                              if a[3] is not None and b[3] is not None else None,
                          "engine_token_lcp": None,
                          "second_native_cached_tokens": b[1]["cached_prompt_tokens"]})
    return {"schema": "nemovox-prefix-geometry/v1", "rows": public_rows, "adjacent_pairs": pairs,
            "limitations": ["HTTP bytes are not engine input tokens",
                            "unknown token prefix, slot residency and effective checkpoint eligibility",
                            "checkpoint reconstruction admitted only by exact receipt digest",
                            "missing physical attempts and cross-session pairs are not inferred"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=Path)
    group.add_argument("--engineering-dir", type=Path)
    p.add_argument("--native-log", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    os.umask(0o077)
    if args.checkpoint:
        raw = args.checkpoint.read_bytes()
        rows = checkpoint_rows(parse(raw))
        input_sha = sha(raw)
    else:
        input_sha = sha((args.engineering_dir / "engineering-summary.json").read_bytes())
        rows = engineering_rows(args.engineering_dir)
    report = compare(rows, log_index(args.native_log))
    report["input_sha256"] = input_sha
    report["native_log_supplied"] = args.native_log is not None
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()

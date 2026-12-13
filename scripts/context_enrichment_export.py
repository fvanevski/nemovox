"""Screened private P1 evidence packet. Raw checkpoints and token traces stay local."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tarfile

from scripts.reference_qc import read, require, sha_file, write_new
from scripts.qualify_context_enrichment import visible
from nvidia_transcribe.recording_context import digest

ROW_FIELDS = ("id", "utterance_id", "source_text", "source_start", "source_end", "speaker_id",
              "global_speaker_id", "timestamp_provenance", "source_unit_ids", "source_lineage",
              "machine_translated_text", "translated_text", "translation_review_status",
              "translation_reviewed_text", "translation_review_comparison_request_sha256",
              "translation_review_proposal_request_sha256", "translation_unit", "merged_into",
              "fragment_suppressed", "overlay_suppressed", "suppressed_duplicate_of")
PROHIBITED = {"reasoning_content", "generated_token_ids", "input_token_ids", "output_token_ids",
              "token_ids", "authorization", "api_key", "session_key", "access_token", "password",
              "private_config_text", "headers"}
REQUEST_FIELDS = ("request_id", "engine_request_id", "http_request_id", "response_id", "model",
                  "protocol", "requested_output_tokens", "requested_reasoning_effort",
                  "thinking_budget", "enable_thinking")
RESULT_FIELDS = ("completion_tokens", "computed_prefill_tokens", "finish_reason",
                 "model_thinking_tokens", "prefix_cache_hit_tokens", "prompt_tokens",
                 "thinking_budget", "thinking_control_tokens")


def pick(doc, fields):
    return {k: doc[k] for k in fields if k in doc}


def safe(value):
    if isinstance(value, dict):
        # api_key=None is merely a dataclass field, never a credential.
        require(not any(k.casefold() in PROHIBITED and v is not None
                        for k, v in value.items()), "prohibited_evidence_key")
        for v in value.values():
            safe(v)
    elif isinstance(value, list):
        for v in value:
            safe(v)
    elif isinstance(value, str):
        require(not re.search(r"(?i)authorization\s*:\s*bearer\s+\S+|-----BEGIN [A-Z ]*PRIVATE KEY-----", value),
                "credential_like_evidence_text")


def projected_checkpoint(path):
    doc = read(path)
    records = {}
    for key, wrapped in doc["records"].items():
        record = wrapped["record"]
        requests = {}
        for ref, req in record["requests"].items():
            require(digest(req) == ref, "checkpoint_request_hash")
            requests[ref] = {**pick(req, ("stage", "messages", "schema", "transport_error")),
                             "visible_response": visible({"choices": req["response"]}) if req["response"] else None,
                             "original_request_sha256": ref}
        records[key] = {"record_sha256": wrapped["sha256"], "context_sha256": record["context_sha256"],
                        "proposal_request_sha256": record.get("proposal_request_sha256"),
                        "requests": requests}
    return {"original_file_sha256": sha_file(path), "schema": doc["schema"], "records": records,
            "projection_only": True, "withheld": "raw hidden reasoning and unneeded checkpoint fields"}


def log_projection(path):
    value = read(path)
    return {**pick(value, ("schema_version", "event", "server_instance_id", "timestamp_unix_ms",
                           "artifact_type", "timings_seconds")),
            "request": pick(value["request"], REQUEST_FIELDS),
            "result": pick(value.get("result", {}), RESULT_FIELDS),
            "original_file_sha256": sha_file(path), "bytes": path.stat().st_size,
            "projection_only": True, "raw_generated_token_sequences_withheld": True}


def collect(scratch, output):
    scratch = Path(scratch).resolve(strict=True)
    root = Path(output)
    root.mkdir(mode=0o700, exist_ok=False)
    manifest = []

    def put(rel, value, criterion, source):
        safe(value)
        dest = root/rel
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_new(dest, value)
        manifest.append({"path": rel, "bytes": dest.stat().st_size, "sha256": sha_file(dest),
                         "criterion": criterion, "source": source,
                         "privacy": "private_screened_projection_or_visible_request"})

    def copy(rel, path, criterion):
        require(path.is_file() and not path.is_symlink(), "unsafe_evidence_member")
        dest = root/rel
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        data = path.read_bytes()
        safe(data.decode("utf-8"))
        with dest.open("xb") as f:
            f.write(data)
        manifest.append({"path": rel, "bytes": len(data), "sha256": sha_file(dest),
                         "criterion": criterion, "source": "original_serialized_subtitle",
                         "privacy": "private_subtitle_text"})

    for name in ("host-admission.json", "host-stop.json"):
        if (scratch/name).is_file():
            put(name, read(scratch/name), "host_identity_and_exit", "host_attested")
    inv = scratch/"inventory.json"
    if inv.is_file():
        doc = read(inv)
        put("inventory.json", {**pick(doc, ("schema", "scope", "shortlist_sha256",
                 "attestation_sha256", "rejected", "lineage_authority")),
            "original_file_sha256": sha_file(inv), "inputs": [
            {k: v for k, v in item.items() if k.endswith("_sha256") or k in
             ("job_id", "language", "lineage", "exposure", "known_scored_ids", "context_max_bytes", "evidence_budget")}
             for item in doc["inputs"]]}, "input_freeze", "path_free_inventory")
    att = scratch/"attestations.json"
    if att.is_file():
        doc = read(att)
        # Host records path-free provenance bases in this document.
        put("attestations.json", doc, "original_family_and_exposure", "host_attested")
    pre = scratch/"preflight"
    if (pre/"plan.json").is_file():
        plan = read(pre/"plan.json")
        for rejection in plan["rejections"]:
            rejection.pop("detail", None)
        put("plan.json", {**plan, "original_file_sha256": sha_file(pre/"plan.json")},
            "deterministic_admission_and_freeze", "screened_plan")
        if (pre/"runtime-observation.json").is_file():
            put("preflight-runtime.json", read(pre/"runtime-observation.json"),
                "runtime_freeze", "observed_runtime")
        for i, case in enumerate(plan["selected"]):
            directory = pre/case["preflight_directory"]
            for arm in ("ordinary", "enriched"):
                path = directory/(arm+".json")
                require(sha_file(path) == case["preflight_checkpoint_sha256"][arm],
                        "preflight_checkpoint_changed")
                put("preflight/pair-%02d/%s.json" % (i+1, arm), projected_checkpoint(path),
                    "actual_same_response_canonical_preflight", "checkpoint_projection")
    native = scratch/"native"
    if native.is_dir():
        for name in ("runtime-observation.json", "all-inputs-admitted.json", "result.json",
                     "blind.json", "unblind.json", "stop.json"):
            if (native/name).is_file():
                put("native/"+name, read(native/name), "campaign_outcome", "producer_receipt")
        for directory in sorted(native.glob("pair-*")):
            require(directory.is_dir() and not directory.is_symlink(), "invalid_pair_directory")
            prefix = "native/"+directory.name+"/"
            for name in ("admission.json", "proposal-visible.json", "pair.json"):
                if (directory/name).is_file():
                    put(prefix+name, read(directory/name), "matched_pair", "producer_receipt")
            for arm in ("ordinary", "enriched"):
                base = directory/arm
                if not base.is_dir():
                    continue
                rel = prefix+arm+"/"
                for name in ("request.json", "response-visible.json", "intent.json", "terminal.json",
                             "failure.json", "lifecycle.json", "cost.json", ".checkpoint.json.ninfer-terminal",
                             ".checkpoint.json.ninfer-inflight"):
                    if (base/name).is_file():
                        put(rel+name, read(base/name), "native_execution_or_failure", "producer_receipt")
                for path in sorted(base.glob("??-*.jsonl")):
                    put(rel+path.name+".projection.json", log_projection(path),
                        "native_start_done_join", "raw_hash_bound_log_projection")
                if (base/"checkpoint.json").is_file():
                    put(rel+"checkpoint-projection.json", projected_checkpoint(base/"checkpoint.json"),
                        "actual_checkpoint_comparison", "checkpoint_projection")
                if (base/"selected.json").is_file():
                    path = base/"selected.json"
                    doc = read(path)
                    put(rel+"selected-projection.json", {"original_file_sha256": sha_file(path),
                        "source_language": doc["source_language"], "source_identity": (doc.get("source") or {}).get("content_sha256"),
                        "utterances": [pick(r, ROW_FIELDS) for r in doc["utterances"]],
                        "row_sha256": [digest(r) for r in doc["utterances"]], "projection_only": True},
                        "source_selected_and_physical_owner_binding", "selected_contract_projection")
                if (base/"report.json").is_file():
                    path = base/"report.json"
                    doc = read(path)
                    put(rel+"report-projection.json", {**pick(doc, ("status", "profile", "style", "resource_fingerprint",
                        "native_semantic_policy", "reviewed", "changed", "comparative_calls", "api_calls",
                        "semantic_processing", "review_policy", "effective_proposal", "effective_comparison",
                        "review_execution", "comparison_recoveries", "proposal_recoveries", "deferred_comparison_ids")),
                        "original_file_sha256": sha_file(path), "error_count": len(doc["errors"]),
                        "projection_only": True}, "canonical_consumer", "report_projection")
                if (base/"delivery.json").is_file():
                    path = base/"delivery.json"
                    doc = read(path)
                    put(rel+"delivery.json", {"inventory": doc["inventory"], "original_file_sha256": sha_file(path),
                        "render_stats": doc["render"]["stats"]}, "actual_physical_delivery", "render_projection")
                    for fmt in ("srt", "ass"):
                        physical = Path(doc["render"]["outputs"][fmt])
                        require(physical.resolve().parent == base.resolve(), "external_render_path")
                        copy(rel+"qualification."+fmt, physical, "actual_physical_delivery")
    write_new(root/"MANIFEST.json", {"members": manifest,
              "limitations": "raw checkpoints, native token IDs/thought, media, registry, TOML and host paths withheld; original hashes retained; path-free host attestations are not independent lineage proof"})


def pack(root, archive):
    root, archive = Path(root).resolve(), Path(archive)
    manifest = read(root/"MANIFEST.json")["members"]
    expected = {x["path"]: (x["bytes"], x["sha256"]) for x in manifest}
    require(len(expected) == len(manifest), "duplicate_manifest_entry")
    expected["MANIFEST.json"] = ((root/"MANIFEST.json").stat().st_size, sha_file(root/"MANIFEST.json"))
    require({str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()} == set(expected)
            and all(not p.is_symlink() for p in root.rglob("*")), "share_inventory_mismatch")
    require(not archive.resolve().is_relative_to(root), "archive_inside_input")
    with tarfile.open(archive, "x:gz") as tf:
        for name, (size, sha) in sorted(expected.items()):
            path = root/name
            require(path.stat().st_size == size and sha_file(path) == sha, "share_member_drift")
            tf.add(path, arcname=name, recursive=False)
    with tarfile.open(archive, "r:gz") as tf:
        actual = {}
        for member in tf.getmembers():
            require(member.isfile() and member.name in expected and member.name not in actual,
                    "unsafe_or_extraneous_archive_member")
            raw = tf.extractfile(member).read()
            actual[member.name] = (len(raw), hashlib.sha256(raw).hexdigest())
        require(actual == expected, "archive_member_identity_mismatch")
    print(json.dumps({"archive": str(archive), "bytes": archive.stat().st_size,
                      "sha256": sha_file(archive), "manifest_payloads": len(manifest)}))


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--scratch", required=True)
    c.add_argument("--output", required=True)
    c = sub.add_parser("pack")
    c.add_argument("--root", required=True)
    c.add_argument("--archive", required=True)
    args = p.parse_args()
    if args.command == "collect":
        collect(args.scratch, args.output)
    else:
        pack(args.root, args.archive)


if __name__ == "__main__":
    main()

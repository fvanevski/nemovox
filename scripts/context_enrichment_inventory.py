"""Bounded metadata-only inventory for P1; no inference or scoring."""
import argparse
import os
from pathlib import Path
import re

from scripts.qualify_context_enrichment import SCHEMA, MAX_JOBS, MAX_JSON
from scripts.reference_qc import read, require, sha_file, write_new, is_sha
from nvidia_transcribe.translation_review import TranslationReviewConfig

JOB_ID = re.compile(r"^[a-f0-9]{32}$")
MAX_METADATA = 128


def shortlist(root, output):
    root = Path(root).resolve(strict=True)
    ids = sorted(p.name for p in root.iterdir()
                 if JOB_ID.fullmatch(p.name) and p.is_dir() and not p.is_symlink())
    entries = []
    for uid in ids[:MAX_METADATA]:
        path = root/uid
        meta = path/"job.json"
        try:
            require(meta.is_file() and not meta.is_symlink() and meta.stat().st_size <= MAX_JSON,
                    "invalid_job_record")
            stamp = sha_file(meta)
            job = read(meta)
            require(sha_file(meta) == stamp and job["id"] == uid, "job_changed")
            opt = job["request"]["options"]
            require(job["state"] == "complete" and not job.get("rerender")
                    and job["request"]["source"]["kind"] in ("path", "upload", "url")
                    and opt["translator"] == "specialist" and opt["translation_review"] != "off"
                    and opt["target_language"] == "en" and opt["review_context"] == "bilingual"
                    and not opt.get("glossary"), "metadata_ineligible")
            media = Path(job["source_path"])
            files = {"contract": path/"output/translated.contract.json",
                     "checkpoint": path/"output/translation.checkpoint.json",
                     "review": path/"output/translation-review.checkpoint.json"}
            require(media.is_file() and all(p.is_file() and not p.is_symlink()
                    and p.stat().st_size <= MAX_JSON for p in files.values()), "missing_retained_files")
            entries.append({"job_id": uid, "job_record": str(meta), "job_record_sha256": stamp,
                            "media": str(media), **{k: str(v) for k, v in files.items()},
                            "context_max_bytes": (opt.get("semantic_processing") or {}).get("context_max_bytes")
                                or TranslationReviewConfig().context_max_bytes,
                            "evidence_budget": opt.get("review_evidence_per_batch", 3)})
        except (ValueError, KeyError, TypeError, OSError):
            continue
        if len(entries) == MAX_JOBS:
            break
    write_new(output, {"schema": SCHEMA, "scope": "fixed ascending job IDs; metadata only",
                       "root": str(root), "metadata_population": len(ids), "metadata_cap": MAX_METADATA,
                       "shortlist": entries})


def seal(shortlist_path, shortlist_sha, attestation_path, output):
    require(sha_file(shortlist_path) == shortlist_sha, "shortlist_changed")
    doc = read(shortlist_path)
    att = read(attestation_path)
    att_sha = sha_file(attestation_path)
    require(doc["schema"] == SCHEMA and att["schema"] == SCHEMA and att["shortlist_sha256"] == shortlist_sha,
            "attestation_binding")
    by_job = {x["job_id"]: x for x in att["jobs"]}
    require(len(by_job) == len(att["jobs"]) and set(by_job) == {x["job_id"] for x in doc["shortlist"]},
            "attest_every_shortlisted_job_once")
    inputs, rejected, seen = [], [], set()
    for entry in doc["shortlist"]:
        fact = by_job[entry["job_id"]]
        require(sha_file(entry["job_record"]) == entry["job_record_sha256"], "job_record_drift")
        require(fact["lineage"] in ("original_recording", "unknown_or_derived")
                and isinstance(fact["lineage_basis"], str) and fact["lineage_basis"].strip(),
                "lineage_attestation_required")
        if fact["lineage"] != "original_recording":
            rejected.append({"job_id": entry["job_id"], "reason": "lineage_unproved"})
            continue
        require(fact["exposure"] in ("development_only", "independent")
                and isinstance(fact["exposure_basis"], str) and fact["exposure_basis"].strip()
                and isinstance(fact["known_scored_ids"], list), "exposure_attestation_required")
        hashes = {k+"_sha256": sha_file(entry[k]) for k in ("contract", "checkpoint", "review")}
        contract = read(entry["contract"])
        media = (contract.get("source") or {}).get("content_sha256")
        if not is_sha(media) or contract.get("source_language") not in ("fr", "ja", "zh"):
            rejected.append({"job_id": entry["job_id"], "reason": "source_identity_or_language"})
            continue
        if hashes["contract_sha256"] in seen:
            rejected.append({"job_id": entry["job_id"], "reason": "duplicate_contract"})
            continue
        seen.add(hashes["contract_sha256"])
        inputs.append({**entry, **hashes, "language": contract["source_language"],
                       "media_sha256": media, "parent_media_sha256": media,
                       "lineage": fact["lineage"], "exposure": fact["exposure"],
                       "known_scored_ids": fact["known_scored_ids"],
                       "lineage_evidence": str(Path(attestation_path).resolve()),
                       "lineage_evidence_sha256": att_sha,
                       "exposure_evidence": str(Path(attestation_path).resolve()),
                       "exposure_evidence_sha256": att_sha})
    require(sha_file(attestation_path) == att_sha and sha_file(shortlist_path) == shortlist_sha,
            "inventory_inputs_changed")
    write_new(output, {"schema": SCHEMA, "scope": doc["scope"], "shortlist_sha256": shortlist_sha,
                       "attestation_sha256": att_sha, "inputs": inputs, "rejected": rejected,
                       "lineage_authority": "host_attested_original_family; actual media validated during prepare"})


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    x = sub.add_parser("shortlist")
    x.add_argument("--jobs", required=True)
    x.add_argument("--output", required=True)
    x = sub.add_parser("seal")
    for k in ("shortlist", "shortlist-sha256", "attestations", "output"):
        x.add_argument("--"+k, required=True)
    args = p.parse_args()
    if args.command == "shortlist":
        shortlist(args.jobs, args.output)
    else:
        seal(args.shortlist, args.shortlist_sha256, args.attestations, args.output)


if __name__ == "__main__":
    main()

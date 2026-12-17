"""D1: fixed, retained comparison pairs only. Never run a model or renderer."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import tarfile
import tempfile

from nvidia_transcribe import connected_units, execution_provenance, review_execution
from nvidia_transcribe.delivery_validation import render_inventory
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_projection import replay_comparisons
from scripts.evaluate_semantic_review import admit_baseline_contract

SELECTED = "3839c83b0d87fe0103106c8ea6429aad14e53eb5bc4a228829b7525862cf1b57"
CHECKPOINT = "d7fad9a8c1e0dacf9f0c969f9f4524914e1785aac21b7f2275bca9cba01c51aa"
MEDIA = "40405e22a6ec5227f5ae0fe03bd53daa6319ce24dd6d542e16c0e77c3cd857c8"
ARCHIVES = {
    "primary": (846304, "7985e2b17ee57a5e7bee7771dd99bed236f18d1cede783da80c014e27d250abc",
                "e1b89f02b72374d732762887e153a55b539192e54ad2aa1798a24dcef32010da", 39),
    "98": (2302309, "c88b4d605d4cd600a02c719f0b773e0697ef3d27147e86503c217fd4a2f09626",
           "97db0717dc53e4dfd7d1c03e70534107f50d5b522ced05ab19f18b1b437ca903", 154),
    "101-retained": (180033, "76870a2504463f06f52eed695a75152a88f463d4b434b0dcd5b74f131fa5662e",
                     "68d8edd59c1ab4acac61e83ff4e78ed9c7882d8057470ece2892609715c32e96", 34),
    "101-integrated": (706375, "18b4c27f65db15d9d24a72762f03082235c213535751989d293fc130a991288e",
                       "afd1ca3352d483a28e5852514f7bb6bb7ef7bbfb1a1562dd8e585f7fb4534562", 150),
}
PLAN101 = "dd411556169dfbe4b79ec95e8098ccb0d0c7bd52ce77a5963761c2c13c7caa10"
KEYS = ("F08", "F10", "F17")
OLD_CASES = ("retained-01", "retained-02", "novel-01-D", "novel-02/A")
MAX_BYTES = 64 * 1024 * 1024
MAX_ARCHIVE_TOTAL = 128 * 1024 * 1024


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_file(path, expected=None, consumed=None):
    path = Path(path).resolve(strict=True)
    require(path.stat().st_size <= MAX_BYTES, "file_size_limit")
    with path.open("rb") as f:
        raw = f.read(MAX_BYTES + 1)
    require(len(raw) <= MAX_BYTES, "file_size_limit")
    h = sha(raw)
    require(expected is None or h == expected, "input_hash_mismatch")
    if consumed is not None:
        require(consumed.setdefault(str(path), h) == h, "input_changed_during_read")
    return raw


def safe_archive(path, label, consumed):
    size, expected, manifest_sha, count = ARCHIVES[label]
    raw = read_file(path, expected, consumed)
    require(len(raw) == size, "archive_size_mismatch")
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        members = tar.getmembers()
        names = [m.name for m in members]
        require(len(names) == count == len(set(names))
                and sum(m.size for m in members) <= MAX_ARCHIVE_TOTAL
                and all(m.isfile() and not PurePosixPath(m.name).is_absolute()
                        and ".." not in PurePosixPath(m.name).parts
                        and "\\" not in m.name for m in members), "unsafe_archive_inventory")
        values = {m.name: tar.extractfile(m).read() for m in members}
    manifest_basename = "MANIFEST.json" if label == "101-integrated" else "manifest.json"
    manifest_names = [n for n in names if PurePosixPath(n).name == manifest_basename
                      and sha(values[n]) == manifest_sha]
    require(len(manifest_names) == 1, "archive_manifest_identity")
    # The authenticated whole archive binds every byte; the original manifest
    # schema is not silently guessed. #98 has a known exact payload map.
    if label == "98":
        m = json.loads(values[manifest_names[0]])["items"]
        require(set(m) == set(values) - {manifest_names[0]} and all(
            v == {"sha256": sha(values[k]), "size": len(values[k])}
            for k, v in m.items()), "archive_payload_mismatch")
    return values, {"status": "authenticated_archive_bytes",
                    "archive_sha256": expected, "bytes": size, "members": count,
                    "manifest_sha256": manifest_sha,
                    "payload_recheck": "complete" if label == "98" else "original_manifest_identity_only"}


def source_row(row):
    return {"id": row["id"], "text": row["source_text"],
            "start": row.get("source_start"), "end": row.get("source_end"),
            "speaker": row.get("speaker_id") or row.get("global_speaker_id")}


def prior_rows(rows, index, members, n=2):
    """At most two preceding complete units, with exact chronological owners."""
    start = min(index[m] for m in members)
    groups = connected_units.groups(rows)
    complete = [g for g in groups if all(index[connected_units.uid(rows[i])] < start for i in g)]
    return [rows[i] for g in complete[-n:] for i in g]


def finding_strata(decision):
    """Exposure strata from observed labels, never independent semantic grades."""
    fs = [f for f in decision["findings"] if f.get("materiality", "consequential") != "minor"]
    return {
        "repair_nominated": any(f["original"] != "supported" and f["proposal"] == "supported" for f in fs),
        "harm_nominated": any(f["original"] == "supported" and f["proposal"] != "supported" for f in fs),
        "both_defective_nominated": any(f["original"] == f["proposal"] == "deficient" for f in fs),
        "ambiguous_nominated": any("uncertain" in (f["original"], f["proposal"]) for f in fs),
        "equivalent_nominated": bool(fs) and all(f["original"] == f["proposal"] == "supported" for f in fs),
        "connected": decision["atomic"],
        "physical_authority": decision.get("selection_authority") == "measured_physical",
        "physical_withdrawn": any(r["selection_status"] ==
            "review_rejected_physical_delivery_preserved_machine_translation" for r in decision["allocation"]),
    }


def collect_primary(spec, mapping, consumed, public, source, pairs, verdicts):
    p = spec["primary"]
    contract = json.loads(read_file(p["contract"], SELECTED, consumed))
    cp = json.loads(read_file(p["checkpoint"], CHECKPOINT, consumed))
    require(contract["source"]["content_sha256"] == MEDIA
            and contract["source_language"] == "zh", "primary_source_mismatch")
    admit_baseline_contract(contract)
    connected_units.validate_selected_units(contract["utterances"])
    replay = replay_comparisons(contract, cp)
    rows = contract["utterances"]
    index = {connected_units.uid(r): i for i, r in enumerate(rows)}
    require(len(index) == len(rows), "duplicate_occurrences")
    by_member = {}
    for d in replay["decisions"]:
        for r in d["allocation"]:
            require(r["id"] not in by_member, "ambiguous_final_owner")
            by_member[r["id"]] = d
    decisions = sorted(replay["decisions"], key=lambda d: min(index[r["id"]] for r in d["allocation"]))
    require(set(mapping) == set(KEYS), "case_map_inventory")
    selected = {}
    unmapped = {}
    for label in KEYS:
        requested = mapping[label]
        require(isinstance(requested, list) and len(requested) == len(set(requested))
                and set(requested) <= set(index), "invalid_finding_mapping")
        unmapped[label] = [uid for uid in requested if uid not in by_member]
        for uid in requested:
            if uid in by_member:
                d = by_member[uid]
                selected.setdefault(d["owner"], {"decision": d, "labels": []})["labels"].append(label)
    # Exactly one earliest unused owner per observed stratum, no resampling.
    # Named witness owners first, then nonoverlapping controls.
    missing = []
    for stratum in ("repair_nominated", "harm_nominated", "both_defective_nominated",
                    "ambiguous_nominated", "equivalent_nominated", "connected",
                    "physical_authority", "physical_withdrawn"):
        matches = [d for d in decisions if finding_strata(d)[stratum]]
        unused = [d for d in matches if d["owner"] not in selected]
        if unused:
            d = unused[0]
            selected[d["owner"]] = {"decision": d, "labels": ["control-" + stratum]}
        elif matches:
            selected[matches[0]["owner"]]["labels"].append("control-" + stratum)
        else:
            missing.append(stratum)
    summary = {"all_final_comparison_owners": len(decisions), "all_occurrences": len(rows),
               "without_final_comparison_reference": len(replay["rows_without_final_comparison_reference"]),
               "selected_owners": len(selected), "uncompared_named_occurrence_counts":
                   {k: len(v) for k, v in unmapped.items()},
               "missing_named_mappings": [k for k, v in mapping.items() if not v],
               "missing_control_strata": missing,
               "available_stratum_counts": dict(Counter(k for d in decisions
                     for k, v in finding_strata(d).items() if v)),
               "selection_replay": "canonical", "semantic_truth_assessed": False}
    # Read-only actual retained physical files and metadata; failure remains
    # distinct from comparison replay. Do not generate new subtitles.
    render = None
    if all(p.get(k) for k in ("metadata", "srt", "ass")):
        try:
            meta = json.loads(read_file(p["metadata"], consumed=consumed))
            files = {k: read_file(p[k], {"srt": "4f90da636312c8d3b71ccdcbfa4d6a70d0b43fb9d39122ec9a5d9e1ea3be7133",
                       "ass": "da5052083f0d3c137683bef4bbfde831b09b86100f6fff7eced40e2db88283ad"}[k], consumed)
                     for k in ("srt", "ass")}
            render = render_inventory(contract, meta, files, contract_sha256=SELECTED)
            root = Path(p["contract"]).resolve(strict=True).parent
            summary["render"] = {fmt: {k: v for k, v in render["formats"][fmt].items() if k != "lineage"}
                                 for fmt in ("srt", "ass")}
            receipts = {kind: execution_provenance.resolve(root, Path(p[name]), kind)
                        for kind, name in (("render_metadata", "metadata"), ("srt", "srt"), ("ass", "ass"))}
            summary["render_provenance"] = {k: {"state": v["state"],
                "bound_to_exact_selected": v["state"] == "verified" and any(
                    ref.get("state") == "verified" and ref.get("artifact_sha256") == SELECTED
                    for ref in v.get("inputs", []))} for k, v in receipts.items()}
        except (ValueError, KeyError, OSError, TypeError) as exc:
            summary["render"] = {"status": "unqualified", "error_type": type(exc).__name__}
            render = None
    else:
        summary["render"] = {"status": "unavailable"}
    for item in selected.values():
        d = item["decision"]
        members = [r["id"] for r in d["allocation"]]
        cid = digest({"checkpoint": CHECKPOINT, "owner": d["owner"], "request": d["request_sha256"]})
        r = cp["records"][d["batch_key"]]["record"]
        q = r["requests"][d["request_sha256"]]
        payload = json.loads(q["messages"][-1]["content"])
        aliases, passage, groups = review_execution.comparison_ownership(payload, q["schema"])
        require(groups[d["owner"]] == members, "complete_owner_mismatch")
        alias, = [a for a, o in aliases.items() if o == d["owner"]]
        block, = [b for b in payload["ordered_passage"] if b.get("key") == alias]
        previous = prior_rows(rows, index, members)
        following = rows[max(index[m] for m in members)+1:][:2]
        # Scope actual available evidence without transporting arbitrary images,
        # raw native requests, provider payloads, system prompts or reasoning.
        obs = [o for o in payload.get("supplementary_observations", [])
               if o.get("target_id") in members]
        source.append({"case_id": cid, "language": "zh", "exposure": "development",
                       "source_scope": "recognized_source_not_independent_acoustic_truth",
                       "owned_written_observations": [{"target_id": o.get("target_id"),
                           "status": o.get("status"), "observation_sha256": o.get("observation_sha256"),
                           "visible_text": [{k: v[k] for k in ("caption_id", "literal_text", "text_kind", "text", "kind", "role", "seek_s", "start_s", "end_s") if k in v}
                                            for v in o.get("visible_text", [])]}
                           for o in obs if o.get("visible_text")],
                       "written_observation_scope": "model_observations_not_independent_source_truth",
                       "source": [source_row(rows[index[m]]) for m in members],
                       "preceding_source": [source_row(x) for x in previous],
                       "following_source": [source_row(x) for x in following]})
        swap = int(cid[-1], 16) % 2
        order = ("proposal", "primary") if swap else ("primary", "proposal")
        pairs.append({"case_id": cid, "A": [x[order[0]] for x in d["allocation"]],
                      "B": [x[order[1]] for x in d["allocation"]],
                      "preceding_delivered_english": [x["translated_text"] for x in previous],
                      "preceding_context_basis": "final_selected_contract_not_historical_wire"})
        effective = [x for x in passage if x["utterance_id"] in members]
        verdict = {"case_id": cid, "labels": sorted(set(item["labels"])),
                   "owner": d["owner"], "members": members, "batch_key": d["batch_key"],
                   "request_sha256": d["request_sha256"], "response_sha256": d["response_sha256"],
                   "system_sha256": digest(q["messages"][0]["content"]), "schema_sha256": digest(q["schema"]),
                   "request_payload_sha256": digest(payload), "actual_payload_keys": sorted(payload),
                   "actual_context_before_sha256": digest(payload.get("context_before")),
                   "actual_context_before_projection": [{k: x.get(k) for k in
                       ("utterance_id", "speaker", "start", "end", "source_text", "machine_translation")}
                       for x in (payload.get("context_before") or [])[-2:]],
                   "actual_preceding_passage_projection": [{k: x.get(k) for k in
                       ("utterance_id", "speaker", "start", "end", "source_text", "machine_translation", "proposed_translation")}
                       for x in passage[:next(i for i, x in enumerate(passage) if x["utterance_id"] == members[0])][-2:]],
                   "actual_recording_context_sha256": digest(payload.get("recording_context")),
                   "actual_owner_source_context": [{k: x.get(k) for k in
                       ("utterance_id", "source_quality_status", "accepted_source_context",
                        "unresolved_source_evidence")} for x in effective],
                   "owned_observation_statuses": [{k: o.get(k) for k in
                       ("target_id", "kind", "status", "observation_sha256")} for o in obs],
                   "caption_interpretation_refs": [{k: x.get(k) for k in ("id", "caption_ids")}
                       for x in payload.get("caption_interpretations", []) if x.get("id") in members],
                   "A_role": order[0], "B_role": order[1], "findings": d["findings"],
                   "choice": d["replayed_choice"], "selected": [x["selected"] for x in d["allocation"]],
                   "final_statuses": [x["selection_status"] for x in d["allocation"]],
                   "rejection_reasons": [x["rejection_reason"] for x in d["allocation"]],
                   "physical_assessment": d.get("physical_assessment"),
                   "allocation_adequacy": d.get("allocation_adequacy"),
                   "selection_authority": d.get("selection_authority"),
                   "physical_contrast_sha256": digest(block.get("physical_contrast")),
                   "strata": finding_strata(d)}
        if render is not None:
            verdict["delivery"] = {fmt: [{k: x.get(k) for k in
                ("occurrence_id", "display_occurrence_ids", "unit_occurrence_ids", "display_interval",
                 "display_event_id", "disposition", "text")} for x in render["formats"][fmt]["lineage"]
                if x["occurrence_id"] in members] for fmt in ("srt", "ass")}
        verdicts.append(verdict)
    # A missing final comparison is a different boundary, not a manufactured pair.
    # Preserve explicit no-final-pair witnesses without fabricating alternatives.
    for label, ids in unmapped.items():
        for uid in ids:
            row = rows[index[uid]]
            cid = digest({"checkpoint": CHECKPOINT, "unpaired": uid})
            if any(v["case_id"] == cid for v in verdicts):
                continue
            source.append({"case_id": cid, "language": "zh", "exposure": "development",
                           "source_scope": "recognized_source_not_independent_acoustic_truth",
                           "source": [source_row(row)], "comparison_pair_available": False})
            verdicts.append({"case_id": cid, "labels": [k for k, v in unmapped.items() if uid in v],
                             "members": [uid], "comparison_pair_available": False,
                             "primary": row.get("machine_translated_text"),
                             "retained_proposal": row.get("translation_reviewed_text"),
                             "selected": row.get("translated_text"),
                             "final_status": row.get("translation_review_status"),
                             "proposal_ref": row.get("translation_review_proposal_request_sha256"),
                             "supplement_ref": row.get("translation_review_supplement_request_sha256"),
                             "rejection_reason": row.get("translation_review_rejection_reason")})
    public["primary"] = summary
    public["primary"]["named_case_joins"] = {k: {
        "mapped_occurrences": len(mapping[k]), "without_final_pair": len(unmapped[k]),
        "complete_owner_count": len({by_member[u]["owner"] for u in mapping[k] if u in by_member})}
        for k in KEYS}
    public["primary"]["frozen_cases_sha256"] = digest([v["case_id"] for v in verdicts])
    public["primary"]["no_independent_keys_claimed"] = True


def historical_98(data):
    """Use authenticated prior historical validation, not current-policy replay."""
    out = []
    for name in OLD_CASES:
        prefix = "campaign/" + name + "/"
        cp = json.loads(data[prefix + "review.json"])
        wrapped, = cp["records"].values()
        r = wrapped["record"]
        require(digest(r) == wrapped["sha256"], "historical_record_hash")
        rows = json.loads(data[prefix + "selected.json"])
        by_id = {row["id"]: row for row in rows}
        uid, = r["entries"]
        entry = r["entries"][uid]
        ref = entry["comparison_request_sha256"]
        q = r["requests"][ref]
        require(digest(q) == ref and not q.get("transport_error"), "historical_request_hash")
        payload = json.loads(q["messages"][-1]["content"])
        block, = [b for b in payload["ordered_passage"] if b.get("key")
                  and any(x["utterance_id"] == uid for x in b["constituents"])]
        members = [x["utterance_id"] for x in block["constituents"]]
        require(members == [uid], "historical_owner_mismatch")
        x, = block["constituents"]
        require(x["source_text"] == by_id[uid]["source_text"]
                and x["machine_translation"] == by_id[uid]["machine_translated_text"]
                and x["proposed_translation"] == entry["corrected_text"], "historical_pair_mismatch")
        d = entry["comparative_review"]
        out.append({"case": name, "owner": uid, "source": x["source_text"],
                    "primary": x["machine_translation"], "proposal": x["proposed_translation"],
                    "selected": by_id[uid]["translated_text"],
                    "initial_admitted_english": (entry.get("initial_proposal") or {}).get("corrected_text"),
                    "request_sha256": ref, "record_sha256": wrapped["sha256"],
                    "response_sha256": digest(q["response"]), "findings": d["findings"],
                    "choice": d["choice"], "historical_policy": True,
                    "rejected_historical_alternative": "excluded" if name == "novel-02/A" else None})
    return out


def historical_101(data):
    # Select the exact previously frozen plan by bytes, not filename guess.
    plans = [json.loads(v) for k,v in data.items()
             if PurePosixPath(k).name == "plan.json" and sha(v) == PLAN101]
    require(len(plans) == 1, "retained_plan_unavailable")
    plan = plans[0]
    require([c["case"] for c in plan["cases"]] == list(OLD_CASES), "retained_plan_inventory")
    results = []
    for name, raw in sorted(data.items()):
        if not name.endswith(".intent.json"):
            continue
        intent = json.loads(raw)
        if intent.get("case") not in OLD_CASES or "arm" not in intent:
            continue
        path = name.removesuffix(".intent.json") + ".decision.json"
        if path not in data:
            continue
        result = json.loads(data[path])
        decision = result.get("decision", {})
        results.append({"case": intent["case"], "arm": intent["arm"],
                        "intent_member_sha256": sha(raw), "decision_member_sha256": sha(data[path]),
                        "status": result["status"], "selected_alternative_id": decision.get("selected_alternative_id"),
                        "allocation": decision.get("allocation")})
    return {"plan_sha256": PLAN101, "cases": results,
            "scope": "previously_authenticated_historical_projection_not_current_replay"}


def save(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def run(spec, mapping, out):
    consumed = {}
    public = {"schema": "nemovox-d1-fixed-pair-evidence/v1", "new_inference": 0, "archives": {}}
    source, pairs, verdicts, history = [], [], [], {}
    for label, path in spec.get("archives", {}).items():
        require(label in ARCHIVES, "unknown_archive")
        try:
            data, status = safe_archive(path, label, consumed)
            public["archives"][label] = status
            try:
                if label == "98":
                    history[label] = historical_98(data)
                    status["projection"] = "observed"
                    status["projected_case_count"] = len(history[label])
                elif label == "101-retained":
                    history[label] = historical_101(data)
                    status["projection"] = "observed"
                    status["projected_case_count"] = len(history[label]["cases"])
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                status["projection"] = "unqualified"
                status["projection_error_type"] = type(exc).__name__
            # Integrated archive is only identity re-admission here. Its prior
            # exact frozen-key adjudication remains historical control evidence.
        except (ValueError, KeyError, OSError, TypeError, tarfile.TarError) as exc:
            public["archives"][label] = {"status": "unqualified", "error_type": type(exc).__name__}
    for label in ARCHIVES:
        public["archives"].setdefault(label, {"status": "unavailable"})
    try:
        collect_primary(spec, mapping, consumed, public, source, pairs, verdicts)
    except (ValueError, KeyError, OSError, TypeError, IndexError) as exc:
        public["primary"] = {"status": "unqualified", "error_type": type(exc).__name__,
                             "partial_source_records": len(source), "partial_pair_records": len(pairs),
                             "partial_verdict_records": len(verdicts)}
    changed = 0
    for path, expected in consumed.items():
        try:
            changed += sha(Path(path).read_bytes()) != expected
        except OSError:
            changed += 1
    public["preservation"] = {"consumed_files": len(consumed), "changed_or_missing": changed}
    public["private_projections"] = {}
    for name, payload in (("source-first.json", source), ("fixed-pairs.json", pairs),
                          ("verdicts.json", verdicts), ("historical-controls.json", history)):
        save(out / name, payload)
        raw = (out / name).read_bytes()
        public["private_projections"][name] = {"bytes": len(raw), "sha256": sha(raw)}
    save(out / "public.json", public)
    require(changed == 0, "consumed_input_changed")


def self_test():
    d = {"findings": [{"original": "deficient", "proposal": "supported", "materiality": "consequential"},
                      {"original": "supported", "proposal": "deficient", "materiality": "minor"}],
         "atomic": False, "allocation": [{"selection_status": "unchanged"}]}
    assert finding_strata(d)["repair_nominated"] and not finding_strata(d)["harm_nominated"]
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "x"
        p.write_bytes(b"abc")
        assert read_file(p, sha(b"abc")) == b"abc"
        try:
            read_file(p, "0"*64)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted wrong digest")
    print("D1 fixed-pair helper self-test passed")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path)
    p.add_argument("--map", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
        return
    require(args.inputs and args.map and args.output, "missing_arguments")
    args.output.mkdir(mode=0o700, exist_ok=False)
    run(json.loads(args.inputs.read_bytes()), json.loads(args.map.read_bytes()), args.output)


if __name__ == "__main__":
    main()

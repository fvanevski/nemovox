"""Offline private evidence projection for the existing semantic evaluation driver.

No model requests, source mutation, production policy changes or linguistic
ground-truth claims. The native contract and retained receipts are authoritative;
these projections are diagnostic, not replacement contracts.
"""
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

from nvidia_transcribe import connected_units, specialist_translation as mt
from nvidia_transcribe import subtitles, delivery_validation, review_projection
from nvidia_transcribe.delivery_validation import physical_events, display_tokens, render_inventory
from nvidia_transcribe.review_execution import comparison_ownership, evaluate_findings
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_literal_context import iter_comparison_groups
from nvidia_transcribe.subtitle_pipeline import validate_deferred_review

SCHEMA = "nemovox-private-foundation/v1"
CASE_SCHEMA = "nemovox-private-assessment-cases/v1"
LABEL_SCHEMA = "nemovox-private-assessment-labels/v1"
BOUNDARIES = ("source", "primary_mt", "proposal", "comparison_elicitation",
              "comparison_discrimination", "selection", "delivery", "none", "unresolved")
GRADES = ("adequate", "material_defect", "critical_defect", "uncertain", "unavailable")


def admit_source(root, expected):
    """Authenticate the exporter/validator execution source, not historical origin."""
    root = Path(root).resolve(strict=True)
    if not re.fullmatch(r"[0-9a-f]{40}", expected):
        raise ValueError("Exact execution commit required")
    actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if actual != expected:
        raise ValueError("Wrong foundation execution source")
    subprocess.run(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--"], check=True)
    from scripts import evaluate_semantic_review
    from nvidia_transcribe import review_execution, subtitle_pipeline
    modules = (sys.modules[__name__], evaluate_semantic_review, mt, connected_units,
               subtitles, review_execution, subtitle_pipeline, delivery_validation, review_projection)
    for module in modules:
        expected_path = root / ("scripts" if module.__name__.startswith("scripts.") else "src/nvidia_transcribe")
        if not Path(module.__file__).resolve().is_relative_to(expected_path):
            raise ValueError("Wrong foundation validator import")
    return {"commit": actual, "python_version": sys.version,
            "scope": "actual_exporter_execution_not_original_run"}


def frozen(path, expected):
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("Explicit SHA-256 required")
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Frozen input digest mismatch")
    return data


def optional_input(args, name):
    path = getattr(args, name)
    expected = getattr(args, name + "_sha256")
    if bool(path) != bool(expected):
        raise ValueError("Path and digest must be supplied together: " + name)
    return frozen(path, expected) if path else None


def choice_screen(decision):
    """Diagnostic counterfactual on the same findings, not a new verdict.

    Current findings have no materiality field. Treat ALL meaning differences
    as potentially material for this screen. Do not authorize delivery or
    bypass a downstream veto. A readability regression nominates a repair.
    """
    item = {k: decision[k] for k in ("findings", "reason")}
    # This diagnostic consumes canonical replay; a typed measured decision
    # cannot be reconstructed from raw findings alone.
    typed="allocation_adequacy" in decision
    baseline = decision["replayed_choice"] if typed else evaluate_findings(item)["choice"]
    if baseline not in ("original","proposal") or baseline != decision["replayed_choice"]:
        raise ValueError("Stored baseline choice mismatch")
    findings = item["findings"]
    gain = [f for f in findings if f["original"] != f["proposal"] and f["proposal"] == "supported"]
    loss = [f for f in findings if f["original"] != f["proposal"] and f["proposal"] != "supported"]
    meaning_gain = any(f["dimension"] == "meaning" for f in gain)
    meaning_loss = any(f["dimension"] == "meaning" for f in loss)
    readability_loss = any(f["dimension"] == "readability" for f in loss)
    choice = ("repair_candidate" if readability_loss else "proposal") if meaning_gain and not meaning_loss else baseline
    return {"strict_dominance": baseline, "meaning_priority_screen": choice,
            "materiality_assumption": "all_meaning_changes_potentially_material",
            **({"baseline_authority":"canonical_typed_replay"} if typed else {}),
            "meaning_gain": meaning_gain, "meaning_regression_or_uncertainty": meaning_loss,
            "readability_regression_or_uncertainty": readability_loss,
            "production_admission": False}


def mt_inventory(contract, checkpoint):
    """Validate current MT receipts, including optional failures in the cache.

    Only cache entries with current signature, exact owner/source binding and
    batch membership in the retained contract are attributed to this run.
    Historical stale entries are excluded rather than counted as failures.
    """
    rows, summary = contract["utterances"], contract["translation"]
    if summary.get("backend") != "specialist":
        raise ValueError("Expected selected specialist MT")
    if summary.get("status") == "bypassed_same_language":
        return {"state": "not_applicable_same_language", "owners": []}
    mt.validate_translated_rows(rows, summary)
    retained = summary["retained_batch_receipts"]
    expected = {}
    for row in rows:
        uid = connected_units.uid(row)
        expected[uid] = ("required", mt.source_binding(row), row["mt_receipt"])
        candidate = row.get("translation_unit_candidate")
        if candidate:
            cid = candidate["candidate_id"]
            expected[cid] = ("connected", candidate["mt_receipt"]["binding"], candidate["mt_receipt"])
    # Failed optional candidates do not appear in rows; bind against the
    # exact current source nomination and the retained batch row digest.
    groups = {tuple(connected_units.uid(r) for r in g): g for g in connected_units.nominate(rows)}
    owners = {}
    excluded = 0
    if checkpoint is not None:
        if (checkpoint.get("schema") != mt.SCHEMA
                or checkpoint.get("signature") != summary["configuration_sha256"]
                or not isinstance(checkpoint.get("items"), dict)):
            raise ValueError("MT checkpoint schema/signature mismatch")
        for key, entry in checkpoint["items"].items():
            req = entry["request"]
            uid, = [r["id"] for r in req["owners"]]
            if key != mt.digest({"signature": checkpoint["signature"], "request": req, "binding": entry["binding"]}):
                raise ValueError("MT checkpoint key mismatch")
            attempts = entry["attempts"]
            if not attempts or not all(v["runtime"]["batch_sha256"] in retained for v in attempts):
                excluded += 1
                continue
            if uid in expected:
                kind, binding, original = expected[uid]
                if entry != original:
                    raise ValueError("MT checkpoint/contract receipt mismatch")
            else:
                binding = entry["binding"]
                if binding.get("schema") != connected_units.SCHEMA:
                    excluded += 1
                    continue
                members = tuple(r["id"] for r in binding["constituents"])
                group = groups.get(members)
                if group is None:
                    raise ValueError("Unbound retained connected hypothesis")
                correct = connected_units.request_record(group, binding["context_examples"])
                if (binding != correct or uid != correct["candidate_id"]
                        or req != mt.make_request(uid, correct["joint_input"], summary["lang_pair"], correct["context_examples"])):
                    raise ValueError("Connected checkpoint ownership mismatch")
                kind = "connected"
            if uid in owners:
                raise ValueError("Duplicate retained MT owner")
            selected = mt.validate_entry({"id": uid, "request": req, "binding": binding}, entry)
            for attempt in attempts:
                rt = attempt["runtime"]
                batch = retained[rt["batch_sha256"]]
                if (checkpoint["batches"].get(rt["batch_sha256"]) != batch
                        or mt.batch_receipt(attempt["adapter"], batch) != rt
                        or batch["row_sha256_by_id"].get(uid) != mt.digest(attempt["native"])):
                    raise ValueError("MT retained checkpoint batch binding mismatch")
            if uid not in expected and selected is not None:
                raise ValueError("Successful connected MT receipt absent from contract")
            owners[uid] = {"id": uid, "kind": kind, "receipt": entry,
                           "terminal_state": attempts[-1]["native"]["state"]}
        if not set(expected) <= set(owners):
            raise ValueError("Missing current MT checkpoint owners")
        missing_optional = summary["connected_candidates_unavailable"]
        observed_optional = sum(r["kind"] == "connected" and r["terminal_state"] != "succeeded" for r in owners.values())
        if missing_optional != observed_optional:
            raise ValueError("Connected failure accounting mismatch")
    else:
        for uid, (kind, _, entry) in expected.items():
            owners[uid] = {"id": uid, "kind": kind, "receipt": entry,
                           "terminal_state": entry["attempts"][-1]["native"]["state"]}
    counts = Counter((r["kind"], a["adapter"], a["native"]["state"])
                     for r in owners.values() for a in r["receipt"]["attempts"])
    return {"state": "validated_with_checkpoint" if checkpoint is not None else "validated_contract_only",
            "owners": list(owners.values()), "retained_batch_receipts": retained,
            "attempt_counts": [{"kind": k, "adapter": a, "state": s, "count": n}
                               for (k, a, s), n in sorted(counts.items())],
            "excluded_checkpoint_entries": excluded if checkpoint is not None else None,
            "unavailable_connected_reported": summary["connected_candidates_unavailable"],
            "unavailable_connected_receipts_observed": checkpoint is not None}


def occurrence_projection(contract, comparison):
    compared = {r["id"] for d in comparison["decisions"] for r in d["allocation"]}
    result = []
    for row in contract["utterances"]:
        uid = connected_units.uid(row)
        status = row.get("translation_review_status")
        fields = ("source_text", "source_start", "source_end", "speaker_id", "global_speaker_id",
                  "machine_translated_text", "translation_reviewed_text", "translated_text",
                  "translation_review_status", "translation_review_proposal_request_sha256",
                  "translation_review_supplement_request_sha256", "translation_review_comparison_request_sha256",
                  "translation_review_evidence", "translation_review_evidence_assessment",
                  "translation_review_rejection_reason", "translation_review_budget_limited",
                  "translation_unit", "mt_receipt_sha256")
        observed = {k: row[k] for k in fields if k in row}
        if uid in compared:
            state = "compared"
        elif isinstance(status, str) and status.startswith("review_deferred"):
            state = "deferred"
        elif isinstance(status, str) and status.startswith(("review_error", "review_invalid")):
            state = "failed"
        elif status in ("unchanged", "skipped_same_language"):
            state = "no_comparison_required"
        else:
            state = "not_established"
        result.append({"id": uid, "comparison_state": state, "observed": observed,
                       "absent_fields": [k for k in fields if k not in row]})
    return result


def source_opportunity_projection(contract, checkpoint, render, presentation=None):
    """Join already validated final evidence, ownership and actual exposure.

    This projection runs after the foundation's native, comparison and render
    validators. Time overlap is an investigative association only; it cannot
    establish missing speech, lexical correctness or evidence use.
    """
    from nvidia_transcribe import source_recovery, review_uncertainty
    from nvidia_transcribe.caption_context import CAPTION_FOCUS

    rows = contract["utterances"]
    by_id = {connected_units.uid(row): row for row in rows}
    interpretation = contract.get("source_interpretation") or {}
    native = {connected_units.uid(row): row for row in
              interpretation.get("native_utterances", rows)}
    acquisition = interpretation.get("acquisition") or {}
    windows = acquisition.get("windows", [])
    deferred = acquisition.get("deferred", [])
    review = contract.get("translation_review") or {}
    captions_by_occurrence = {}
    for receipt in review.get("supplementary_evidence", []):
        if receipt.get("status") != "observed" or receipt.get("kind") != "visual":
            continue
        for caption in receipt.get("visible_text", []):
            for uid in caption.get("related_occurrence_ids", []):
                captions_by_occurrence.setdefault(uid, []).append({
                    "caption_id": caption["caption_id"], "acquisition_target_id": receipt["target_id"],
                    "receipt_sha256": digest(receipt), "text_kind": caption["text_kind"],
                    "source_language_match": caption["source_language_match"]})
    records = {}
    for key, wrapped in checkpoint["records"].items():
        record = wrapped["record"]
        for uid, item in (record.get("entries") or {}).items():
            row = by_id.get(uid)
            if (row is None or not record.get("proposal_request_sha256") or
                    row.get("translation_review_proposal_request_sha256") !=
                    record.get("proposal_request_sha256") or
                    row.get("translation_review_batch_sha256") not in
                    (None, record["context_sha256"])):
                continue
            if uid in records:
                raise ValueError("Ambiguous final source-evidence batch")
            records[uid] = (key, record, item)

    def caption_ids(items):
        return sorted({x.get("literal_observation", x)["caption_id"] for x in items
                       if "caption_id" in x.get("literal_observation", x)})

    def exposure(record, refs, uid):
        result = []
        for stage, ref in refs:
            if not ref:
                continue
            request = record["requests"].get(ref)
            if not request:
                raise ValueError("Final source-evidence request unavailable")
            payload = json.loads(request["messages"][-1]["content"])
            local = [x for ids, observations in iter_comparison_groups(payload.get("batch_literal_contexts"))
                     if uid in ids for x in observations]
            result.append({
                "stage": stage, "request_sha256": ref,
                "prior_caption_ids": caption_ids(payload.get("prior_literal_observations", [])),
                "batch_caption_ids": caption_ids(local),
                "direct_caption_ids": sorted(payload.get("admissible_caption_ids", {}).get(uid, [])
                    if isinstance(payload.get("admissible_caption_ids"), dict) else
                    [x["caption_id"] for group in payload.get("caption_alternatives", [])
                     if group["id"] == uid for x in group["alternatives"]]),
            })
        return result

    opportunities = []
    for uid, row in by_id.items():
        interval = connected_units.interval(row)
        visual = row.get("translation_review_evidence") or {}
        nomination = row.get("translation_review_evidence_assessment")
        status = visual.get("status") or (
            "not_nominated" if nomination and nomination.get("kind") == "none" else "unavailable")
        reference = by_id.get(nomination.get("reference_id")) if nomination else None
        reference_interval = connected_units.interval(reference) if reference else None
        gap = (max(0., interval[0]-reference_interval[1], reference_interval[0]-interval[1])
               if interval and reference_interval else None)
        key, record, item = records.get(uid, (None, {}, {}))
        used = row.get("translation_review_caption_interpretation") or {}
        direct = [cap for cap in visual.get("visible_text", [])
                  if uid in cap.get("related_occurrence_ids", [])]
        physical = {fmt: [{"display_event_id": item["display_event_id"],
                          "interval": item["display_interval"], "disposition": item["disposition"]}
                         for item in inventory.get("lineage", []) if item["occurrence_id"] == uid]
                    for fmt, inventory in render.get("formats", {}).items()}
        opportunities.append({
            "id": uid, "native": connected_units.observation(native[uid]) if uid in native else None,
            "effective": connected_units.observation(row), "source_lineage": row.get("source_lineage"),
            "owner": row.get("translation_unit", {}).get("unit_id"), "batch_key": key,
            "uncertainty": review_uncertainty.current_uncertainty(row),
            "overlapping_recovery_window_ids": [w["id"] for w in windows if source_recovery.overlap(
                interval, [w["start_sample"]/source_recovery.RATE, w["end_sample"]/source_recovery.RATE])],
            "overlapping_deferred_reasons": [d for d in deferred
                                             if source_recovery.overlap(interval, d["interval"])],
            "nomination": nomination, "reference_interval": reference_interval,
            "reference_gap_s": gap, "acquisition_status": status,
            "caption_focus": bool(nomination and nomination.get("focus") == CAPTION_FOCUS),
            "visual_receipt_sha256": digest(visual) if visual else None,
            "requested_frames": visual.get("frames", []),
            "directly_associated_caption_ids": caption_ids(direct),
            "observed_caption_associations": captions_by_occurrence.get(uid, []),
            "local_candidate_samples": [s for s in (presentation or {}).get("samples", [])
                if interval and interval[0] <= s["time_s"] <= interval[1] and s["caption_candidates"]],
            "exposures": exposure(record, [
                ("initial", row.get("translation_review_proposal_request_sha256")),
                ("supplement", row.get("translation_review_supplement_request_sha256")),
                ("comparison", row.get("translation_review_comparison_request_sha256"))], uid)
                if key is not None else [],
            "proposal_cited_caption_ids": item.get("caption_evidence_ids", []),
            "caption_interpretation_status": used.get("status"),
            "selection_status": row.get("translation_review_status"), "delivery": physical,
        })
    return {"schema": "nemovox-source-evidence-opportunities/v1",
            "presentation_status": presentation.get("status") if presentation else "unavailable",
            "recovery_acquisition": acquisition, "occurrences": opportunities,
            "activity_nominations": (contract.get("source_quality") or {}).get("investigation_nominations", []),
            "gap_advisories": review.get("advisory_gap_candidates"),
            "nomination_counts": dict(Counter((x["nomination"] or {}).get("kind", "unavailable")
                                              for x in opportunities)),
            "acquisition_counts": dict(Counter(x["acquisition_status"] for x in opportunities)),
            "semantic_truth_assessed": False}


def make_cases(contract, comparison):
    """Separate alternatives/source from model findings and selection.

    Stable blinded A/B ordering is for assessor convenience, not a proof that
    the assessor was independent or previously unexposed.
    """
    cases, mapping = [], {}
    for decision in comparison["decisions"]:
        allocation = decision["allocation"]
        case_id = digest({"request": decision["request_sha256"], "owner": decision["owner"]})
        swap = int(case_id[-1], 16) % 2
        order = ("proposal", "primary") if swap else ("primary", "proposal")
        cases.append({"case_id": case_id, "language": contract["source_language"],
                      "source": [{"id": r["id"], "text": r["source_text"],
                                  "speaker_id": r["speaker_id"], "start": r["source_start"], "end": r["source_end"]}
                                 for r in allocation],
                      "A": [r[order[0]] for r in allocation], "B": [r[order[1]] for r in allocation]})
        chosen = [r["selected"] for r in allocation]
        primary = [r["primary"] for r in allocation]
        proposal = [r["proposal"].strip() for r in allocation]
        actual = "primary" if chosen == primary else "proposal" if chosen == proposal else "unresolved"
        if case_id in mapping:
            raise ValueError("Duplicate assessment decision identity")
        mapping[case_id] = {"A": order[0], "B": order[1], "owner": decision["owner"],
                            "request_sha256": decision["request_sha256"],
                            "actual_selection": actual, "policy": choice_screen(decision)}
    return {"schema": CASE_SCHEMA, "cases": cases}, mapping


def assess(cases, mapping, labels, cases_sha256):
    """Validate independent labels separately; no inference and no automatic causation."""
    if (cases.get("schema") != CASE_SCHEMA or labels.get("schema") != LABEL_SCHEMA
            or labels.get("cases_sha256") != cases_sha256):
        raise ValueError("Assessment case binding mismatch")
    ids = [r["case_id"] for r in cases["cases"]]
    if len(ids) != len(set(ids)) or set(ids) != set(mapping):
        raise ValueError("Case mapping mismatch")
    seen = set()
    counts = Counter()
    policy_counts = Counter()
    results = []
    severity = {"adequate": 0, "material_defect": 1, "critical_defect": 2}
    for label in labels["labels"]:
        cid = label["case_id"]
        if cid not in mapping or cid in seen:
            raise ValueError("Unknown or duplicate assessment case")
        seen.add(cid)
        if (label["A"] not in GRADES or label["B"] not in GRADES
                or label["source_assessment"] not in ("supported", "uncertain", "unavailable")
                or label["first_demonstrated_boundary"] not in BOUNDARIES
                or label["exposure"] not in ("development", "independent", "unknown")
                or not isinstance(label["rationale"], str) or not label["rationale"].strip()
                or not isinstance(label["competing_explanations"], list)
                or any(not isinstance(x, str) for x in label["competing_explanations"])):
            raise ValueError("Invalid independent assessment label")
        choices = mapping[cid]
        grades = {choices[k]: label[k] for k in ("A", "B")}
        counts[(label["exposure"], label["first_demonstrated_boundary"])] += 1
        def grade_effect(choice):
            if (label["source_assessment"] != "supported"
                    or any(g not in severity for g in grades.values())):
                return "unassessed"
            if choice == "repair_candidate":
                return "repair_unassessed"
            if choice == "unresolved":
                return "unresolved_selection"
            selected_grade = grades["primary" if choice in ("original", "primary") else "proposal"]
            delta = severity[grades["primary"]] - severity[selected_grade]
            return "improvement" if delta > 0 else "regression" if delta < 0 else "neutral"
        effects = {k: grade_effect(v) for k, v in {
            "strict_dominance": choices["policy"]["strict_dominance"],
            "meaning_priority_screen": choices["policy"]["meaning_priority_screen"],
            "actual_selection": choices["actual_selection"]}.items()}
        for policy, outcome in effects.items():
            policy_counts[(label["exposure"], policy, outcome)] += 1
        results.append({"case_id": cid, "grades": grades, "policy": choices["policy"],
                        "actual_selection": choices["actual_selection"], "effects": effects, "label": label})
    return {"schema": "nemovox-private-assessment-summary/v1", "labeled": len(seen),
            "unlabeled_case_ids": sorted(set(ids) - seen), "results": results,
            "boundary_counts": [{"exposure": e, "boundary": b, "count": n}
                                for (e, b), n in sorted(counts.items())],
            "policy_effect_counts": [{"exposure": x, "policy": p, "effect": f, "count": n}
                                     for (x, p, f), n in sorted(policy_counts.items())],
            "scope": "assessor_reported_not_independently_authenticated_truth"}


def private_bundle(output, documents, originals):
    """Write only explicit files to a new private directory, with exact manifest.

    No media, model assets or directory recursion. No overwrite, no Git tree
    destinations. A failed write leaves no successful manifest.
    """
    output = Path(output).absolute()
    parent = output.parent.resolve(strict=True)
    if any((p / ".git").exists() for p in (parent, *parent.parents)):
        raise ValueError("Evidence output must be outside a Git checkout")
    output = parent / output.name
    output.mkdir(mode=0o700)
    payloads = {name: json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")
                for name, doc in documents.items()}
    if set(payloads) & set(originals) or "manifest.json" in {*payloads, *originals}:
        raise ValueError("Conflicting evidence member name")
    payloads.update(originals)
    inventory = []
    for name, data in sorted(payloads.items()):
        if Path(name).name != name:
            raise ValueError("Invalid evidence member name")
        with os.fdopen(os.open(output / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
            stream.write(data)
        inventory.append({"path": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    manifest = {"schema": SCHEMA, "privacy": "private", "files": inventory}
    with os.fdopen(os.open(output / "manifest.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
    verify_bundle(output)
    return manifest


def verify_bundle(output):
    """Validate actual private bytes, membership and permissions, not original truth."""
    output = Path(output)
    if output.is_symlink() or not output.is_dir() or output.stat().st_mode & 0o077:
        raise ValueError("Evidence directory is not private")
    path = output / "manifest.json"
    if path.is_symlink() or not path.is_file() or path.stat().st_mode & 0o077:
        raise ValueError("Evidence manifest is not private")
    manifest = json.loads(path.read_bytes())
    if manifest.get("schema") != SCHEMA or manifest.get("privacy") != "private":
        raise ValueError("Unknown private evidence manifest")
    names = set()
    for item in manifest["files"]:
        name = item["path"]
        if (not isinstance(name, str) or Path(name).name != name or name in ("", ".", "..", "manifest.json")
                or name in names):
            raise ValueError("Invalid evidence member name")
        names.add(name)
        member = output / name
        if member.is_symlink() or not member.is_file() or member.stat().st_mode & 0o077:
            raise ValueError("Evidence member is not private")
        data = frozen(member, item["sha256"])
        if len(data) != item["size"]:
            raise ValueError("Evidence size mismatch")
    if {p.name for p in output.iterdir()} != names | {"manifest.json"}:
        raise ValueError("Evidence inventory mismatch")
    return {"verified_members": len(names), "scope": "bundle_bytes_only"}


def export_foundation(args):
    from scripts.evaluate_semantic_review import admit_baseline_contract, replay_comparisons
    execution = admit_source(args.source_root, args.expected_commit)
    inputs = {name: optional_input(args, name) for name in
              ("contract", "checkpoint", "mt_checkpoint", "metadata", "srt", "ass", "presentation")}
    if inputs["contract"] is None or inputs["checkpoint"] is None:
        raise ValueError("Translated contract and native checkpoint required")
    contract = json.loads(inputs["contract"])
    checkpoint = json.loads(inputs["checkpoint"])
    if (contract.get("validation_overlay") or {}).get("status") == "applied":
        raise ValueError("Use pre-overlay native contract for decision attribution")
    admit_baseline_contract(contract)
    review = contract["translation_review"]
    if review["review_policy"]["wire_protocol"] != "ninfer_messages":
        raise ValueError("Expected selected native review contract")
    connected_units.validate_selected_units(contract["utterances"],
        require_complete=review.get("translation_unit_schema") == connected_units.SCHEMA)
    validate_deferred_review(contract["utterances"], review, contract["translation"])
    comparison = replay_comparisons(contract, checkpoint)
    mt_report = mt_inventory(contract, json.loads(inputs["mt_checkpoint"]) if inputs["mt_checkpoint"] is not None else None)
    render = render_inventory(contract, json.loads(inputs["metadata"]) if inputs["metadata"] is not None else None,
                              {k: inputs[k] for k in ("srt", "ass") if inputs[k] is not None},
                              contract_sha256=hashlib.sha256(inputs["contract"]).hexdigest())
    presentation = None
    if inputs["presentation"] is not None:
        from nvidia_transcribe.presentation import admit_observations
        metadata = json.loads(inputs["metadata"]) if inputs["metadata"] is not None else None
        if (metadata is not None and (metadata.get("presentation") or {}).get("observations_sha256")
                != hashlib.sha256(inputs["presentation"]).hexdigest()):
            raise ValueError("Presentation bytes do not bind to render metadata")
        presentation = admit_observations(json.loads(inputs["presentation"]), contract["source"])
    opportunities = source_opportunity_projection(contract, checkpoint, render, presentation)
    cases, mapping = make_cases(contract, comparison)
    occurrences = occurrence_projection(contract, comparison)
    report = {"schema": SCHEMA, "execution": execution, "source_language": contract["source_language"],
              "source": contract["source"], "review_status": review["status"],
              "review_policy": review["review_policy"], "comparison": comparison,
              "occurrences": occurrences, "mt": mt_report, "render": render,
              "source_evidence_opportunities": opportunities,
              "case_mapping": mapping,
              "input_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in inputs.items() if v is not None},
              "absent_inputs": [k for k, v in inputs.items() if v is None],
              "semantic_truth_assessed": False}
    # Originals include exact request/schema/response and receipts even when
    # no final decision exists. No filenames or paths from input are reused.
    names = {"contract": "original-contract.json", "checkpoint": "original-review-checkpoint.json",
             "mt_checkpoint": "original-mt-checkpoint.json", "metadata": "original-render-metadata.json",
             "srt": "original.srt", "ass": "original.ass",
             "presentation": "original-presentation.json"}
    private_bundle(args.output, {"decision-evidence.json": report, "assessment-cases.json": cases},
                   {names[k]: v for k, v in inputs.items() if v is not None})
    return 0


def assess_public(args):
    execution = admit_source(args.source_root, args.expected_commit)
    case_bytes = frozen(args.cases, args.cases_sha256)
    evidence = json.loads(frozen(args.evidence, args.evidence_sha256))
    labels = json.loads(frozen(args.labels, args.labels_sha256))
    cases = json.loads(case_bytes)
    # Recompute frozen alternatives/mapping from the original decision projection.
    regenerated, mapping = make_cases({"source_language": evidence["source_language"]}, evidence["comparison"])
    if regenerated != cases or mapping != evidence["case_mapping"]:
        raise ValueError("Assessment projection does not match decision evidence")
    report = assess(cases, mapping, labels, args.cases_sha256)
    report["execution"] = execution
    report["input_sha256"] = {"cases": args.cases_sha256, "evidence": args.evidence_sha256, "labels": args.labels_sha256}
    private_bundle(args.output, {"assessment-summary.json": report}, {})
    return 0

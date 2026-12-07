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
from nvidia_transcribe import subtitles
from nvidia_transcribe.review_execution import comparison_ownership, evaluate_findings
from nvidia_transcribe.recording_context import digest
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
               subtitles, review_execution, subtitle_pipeline)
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
    baseline = evaluate_findings(item)["choice"]
    if baseline != decision["replayed_choice"]:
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


def physical_events(data, fmt):
    """Parse generated SRT/ASS physical records without guessing speaker or text."""
    content = data.decode("utf-8")
    if fmt == "srt":
        events = []
        for index, block in enumerate(re.split(r"\n\s*\n", content.strip()), 1):
            if not block:
                continue
            lines = block.splitlines()
            if len(lines) < 3 or lines[0] != str(index):
                raise ValueError("Malformed physical SRT")
            start, end = lines[1].split(" --> ")
            events.append((start, end, None, None, None, None, " ".join(" ".join(lines[2:]).split())))
        return events
    events = []
    for line in content.splitlines():
        if not line.startswith("Dialogue: "):
            continue
        layer, start, end, style, speaker, _, _, _, _, text = line[10:].split(",", 9)
        position = re.match(r"^\{\\an5\\pos\((\d+),(\d+)\)\}", text)
        if position:
            text = text[position.end():]
        # Invert only the renderer's escape vocabulary; preserve literal backslashes.
        text = re.sub(r"\\(\\|N|\{|\})", lambda m: " " if m[1] == "N" else m[1], text)
        events.append((start, end, int(layer), style, speaker,
                       [int(position[1]), int(position[2])] if position else None, " ".join(text.split())))
    return events


def display_tokens(row):
    # Match only the renderer's actual whitespace and quote normalization.
    return subtitles._select_utterance_display_text(row).translate(
        str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})).split()


def render_inventory(contract, metadata, files, *, contract_sha256=None):
    """Reconcile each emitted physical event with the metadata's owner lineage.

    Ordinary metadata does not hash the original contract or physical files.
    The supplied frozen hashes bind this evidence packet; they do not prove
    historical contemporaneity by themselves. No claim of pixel-level replay.
    """
    if metadata is None:
        if files:
            raise ValueError("Physical files require render metadata")
        return {"state": "unavailable_no_metadata"}
    if metadata.get("render_status") == "failed_no_renderable_dialogue":
        state = "failed_no_renderable_dialogue"
    elif metadata.get("render_status") == "rendered_with_review_errors":
        state = "salvage_review_failed"
    else:
        state = "ordinary_render"
    rows = {connected_units.uid(r): r for r in contract["utterances"]}
    if len(rows) != len(contract["utterances"]):
        raise ValueError("Duplicate render occurrence")
    if state == "salvage_review_failed":
        receipt = metadata["salvage_render_receipt"]
        if (receipt["schema"] != "nemovox-failed-review-render/v1"
                or receipt["translated_contract_sha256"] != contract_sha256
                or (contract.get("translation_review") or {}).get("status") != "completed_with_errors"):
            raise ValueError("Invalid salvage render contract binding")
        for fmt, data in files.items():
            if receipt["outputs"][fmt]["sha256"] != hashlib.sha256(data).hexdigest():
                raise ValueError("Salvage physical output digest mismatch")
    result = {}
    if metadata["subtitles"]["total_input_utterances"] != len(rows):
        raise ValueError("Render occurrence count mismatch")
    expected_formats = {fmt for fmt in ("srt", "ass") if fmt in metadata["files"]}
    if set(files) - expected_formats:
        raise ValueError("Unexpected physical subtitle format")
    for fmt, field in (("srt", "srt_cue_lineage"), ("ass", "cue_lineage")):
        if fmt not in expected_formats:
            result[fmt] = {"state": "not_requested"}
            continue
        lineage = metadata[field]
        groups = {}
        for item in lineage:
            uid = item["occurrence_id"]
            if uid not in rows or uid not in item["display_occurrence_ids"]:
                raise ValueError("Unbound render occurrence")
            row = rows[uid]
            if item["effective_event_interval"] != connected_units.interval(row):
                raise ValueError("Render occurrence interval mismatch")
            source_lineage = row.get("source_lineage") or {}
            if source_lineage.get("policy") == "source-recovery/v1":
                if (item.get("source_interpretation") != source_lineage
                        or item["actual_event_interval"] != source_lineage.get("native_interval")):
                    raise ValueError("Render source interpretation mismatch")
            elif item["actual_event_interval"] != connected_units.interval(row):
                raise ValueError("Render native interval mismatch")
            unit = rows[uid].get("translation_unit")
            if unit and (item["translation_unit_id"] != unit["unit_id"]
                         or item["unit_occurrence_ids"] != [r["id"] for r in unit["constituents"]]):
                raise ValueError("Render unit lineage mismatch")
            groups.setdefault(item["display_event_id"], []).append(item)
        expected = []
        dispositions = Counter()
        tokens_by_owner = {uid: [] for uid in rows}
        for event_id, members in sorted(groups.items()):
            if type(event_id) is not int or event_id < 0:
                raise ValueError("Invalid physical event identity")
            first = members[0]
            ids = first["display_occurrence_ids"]
            if len(ids) != len(set(ids)) or set(ids) != {r["occurrence_id"] for r in members} or len(ids) != len(members):
                raise ValueError("Incomplete physical event ownership")
            shared = ("display_occurrence_ids", "disposition", "display_interval", "lane", "text", "ass_position",
                      "display_text_segments", "display_anchor_occurrence_id")
            if any(any(r.get(k) != first.get(k) for k in shared) for r in members):
                raise ValueError("Conflicting physical event lineage")
            text = first["text"].split()
            segments = first.get("display_text_segments")
            if segments:
                if [s["occurrence_id"] for s in segments] != ids:
                    raise ValueError("Redistributed token owner mismatch")
                combined = []
                for segment in segments:
                    uid = segment["occurrence_id"]
                    lo, hi = segment["token_start"], segment["token_end"]
                    original = display_tokens(rows[uid])
                    if (type(lo) is not int or type(hi) is not int or not 0 <= lo < hi <= len(original)
                            or lo != len(tokens_by_owner[uid]) or segment["text"].split() != original[lo:hi]):
                        raise ValueError("Redistributed token range mismatch")
                    tokens_by_owner[uid].extend(original[lo:hi])
                    combined.extend(original[lo:hi])
                if combined != text:
                    raise ValueError("Redistributed display text mismatch")
            elif len(ids) == 1:
                tokens_by_owner[ids[0]].extend(text)
            else:
                # Co-display is allowed only for a complete proven joint unit.
                unit = rows[ids[0]].get("translation_unit")
                if (not unit or unit.get("selection") != "jointly_adjudicated"
                        or any(rows[uid].get("translation_unit") != unit for uid in ids)):
                    raise ValueError("Unbound grouped display allocation")
                combined = []
                for uid in ids:
                    tokens = display_tokens(rows[uid])
                    tokens_by_owner[uid].extend(tokens)
                    combined.extend(tokens)
                if combined != text:
                    raise ValueError("Grouped display text mismatch")
            disposition = first["disposition"]
            if disposition not in ("displayed", "overflow", "unrenderable"):
                raise ValueError("Unknown render disposition")
            dispositions[disposition] += 1
            if disposition != "displayed":
                if first["display_interval"] is not None:
                    raise ValueError("Nonemitted event carries display interval")
                continue
            start, end = first["display_interval"]
            if not all(type(x) in (int, float) and math.isfinite(x) for x in (start, end)) or not 0 <= start < end:
                raise ValueError("Invalid physical display interval")
            stamp = subtitles._srt_timestamp if fmt == "srt" else subtitles._ass_timestamp
            lane = first["lane"]
            style = None if fmt == "srt" else ("Main" if first["ass_position"] is not None or lane == 0 else "Top" if lane == 1 else "TopAlt")
            speakers = {str(rows[uid].get("speaker_id") or rows[uid].get("global_speaker_id") or "SPK_UNK") for uid in ids}
            if len(speakers) != 1:
                raise ValueError("Conflicting physical speaker allocation")
            speaker = next(iter(speakers)) if fmt == "ass" else None
            expected.append((start, event_id, (stamp(start), stamp(end), lane, style, speaker,
                                               first["ass_position"], " ".join(first["text"].split()))))
        for uid, row in rows.items():
            suppressed = any(row.get(k) for k in ("merged_into", "fragment_suppressed", "overlay_suppressed",
                                                  "suppressed_duplicate_of"))
            expected_tokens = [] if suppressed else display_tokens(row)
            if tokens_by_owner[uid] != expected_tokens:
                raise ValueError("Render selected-text conservation mismatch")
        expected.sort(key=lambda x: (x[0], x[1]))
        if len(expected) != metadata["subtitles"][fmt + "_displayed_cues"]:
            raise ValueError("Physical event count mismatch")
        observed = physical_events(files[fmt], fmt) if fmt in files else None
        if observed is not None and observed != [e[2] for e in expected]:
            raise ValueError("Physical subtitle text/timing/style mismatch")
        result[fmt] = {"state": "physical_events_reconciled" if observed is not None else "metadata_only",
                       "event_count": len(expected), "dispositions": dict(dispositions),
                       "lineage": lineage, "sha256": hashlib.sha256(files[fmt]).hexdigest() if fmt in files else None}
    return {"state": state, "formats": result,
            "scope": "event_owner_text_timing_style_reconciliation_not_pixel_or_historical_origin_proof"}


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
              ("contract", "checkpoint", "mt_checkpoint", "metadata", "srt", "ass")}
    if inputs["contract"] is None or inputs["checkpoint"] is None:
        raise ValueError("Translated contract and native checkpoint required")
    contract = json.loads(inputs["contract"])
    checkpoint = json.loads(inputs["checkpoint"])
    if (contract.get("validation_overlay") or {}).get("status") == "applied":
        raise ValueError("Use pre-overlay native contract for decision attribution")
    admit_baseline_contract(contract)
    review = contract["translation_review"]
    if review["review_policy"]["wire_protocol"] != "basalt_messages":
        raise ValueError("Expected selected native review contract")
    connected_units.validate_selected_units(contract["utterances"],
        require_complete=review.get("translation_unit_schema") == connected_units.SCHEMA)
    validate_deferred_review(contract["utterances"], review, contract["translation"])
    comparison = replay_comparisons(contract, checkpoint)
    mt_report = mt_inventory(contract, json.loads(inputs["mt_checkpoint"]) if inputs["mt_checkpoint"] is not None else None)
    render = render_inventory(contract, json.loads(inputs["metadata"]) if inputs["metadata"] is not None else None,
                              {k: inputs[k] for k in ("srt", "ass") if inputs[k] is not None},
                              contract_sha256=hashlib.sha256(inputs["contract"]).hexdigest())
    cases, mapping = make_cases(contract, comparison)
    occurrences = occurrence_projection(contract, comparison)
    report = {"schema": SCHEMA, "execution": execution, "source_language": contract["source_language"],
              "source": contract["source"], "review_status": review["status"],
              "review_policy": review["review_policy"], "comparison": comparison,
              "occurrences": occurrences, "mt": mt_report, "render": render,
              "case_mapping": mapping,
              "input_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in inputs.items() if v is not None},
              "absent_inputs": [k for k, v in inputs.items() if v is None],
              "semantic_truth_assessed": False}
    # Originals include exact request/schema/response and receipts even when
    # no final decision exists. No filenames or paths from input are reused.
    names = {"contract": "original-contract.json", "checkpoint": "original-review-checkpoint.json",
             "mt_checkpoint": "original-mt-checkpoint.json", "metadata": "original-render-metadata.json",
             "srt": "original.srt", "ass": "original.ass"}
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


def comparison_order_arms(request):
    """Prepare one order-only contrast from an exact already-keyed request.

    This is a diagnostic treatment, not a production serializer or a rewrite
    of a retained verdict. Keep schema, system instructions, rows, observations
    and all other user payload values fixed. Only reassign the short keys to
    the chronological owner blocks. JSON object order is observed separately
    from canonical digest identity (which deliberately sorts keys).
    """
    from copy import deepcopy
    from nvidia_transcribe.review_execution import keyed_decisions, _unique
    if request["stage"] not in ("comparison", "comparison_recovery") or request.get("transport_error"):
        raise ValueError("Expected terminal native comparison request")
    messages = request["messages"]
    schema = request["schema"]
    payload = json.loads(messages[-1]["content"], object_pairs_hook=_unique)
    aliases, rows, members = comparison_ownership(payload, schema)
    decision_schema = schema["properties"]["decisions"]
    schema_keys = list(decision_schema["properties"])
    required_keys = decision_schema["required"]
    passage_keys = [block["key"] for block in payload["ordered_passage"] if "key" in block]
    historical = keyed_decisions({"choices": request["response"]}, aliases)
    response_keys = list(json.loads(request["response"][0]["message"]["content"],
                                    object_pairs_hook=_unique)["decisions"])
    order = {"schema_property_keys": schema_keys, "schema_required_keys": required_keys,
             "passage_keys": passage_keys, "response_keys": response_keys,
             "schema_owners": [aliases[k] for k in schema_keys],
             "required_owners": [aliases[k] for k in required_keys],
             "passage_owners": [aliases[k] for k in passage_keys],
             "response_owners": [aliases[k] for k in response_keys],
             "members": members,
             "schema_property_required_agree": schema_keys == required_keys,
             "schema_passage_agree": schema_keys == passage_keys}
    control = {"messages": deepcopy(messages), "schema": deepcopy(schema)}
    # A different property/required ordering is another possible intervention;
    # report it but do not silently include it in this order-only contrast.
    if schema_keys != required_keys:
        return order, control, None, historical
    if passage_keys == schema_keys:
        # An already aligned request is an unchanged negative geometry control,
        # not a second reserialized stochastic treatment.
        return order, control, deepcopy(control), historical
    # Production emits compact Unicode JSON. A differently serialized old
    # payload would introduce whitespace/escaping changes as a confound.
    if messages[-1]["content"] != json.dumps(payload, ensure_ascii=False, separators=(",", ":")):
        order["noncanonical_payload_serialization"] = True
        return order, control, None, historical
    candidate = deepcopy(control)
    modified = deepcopy(payload)
    blocks = [block for block in modified["ordered_passage"] if "key" in block]
    for key, block in zip(schema_keys, blocks):
        block["key"] = key
    candidate["messages"][-1]["content"] = json.dumps(
        modified, ensure_ascii=False, separators=(",", ":"))
    new_aliases, new_rows, new_members = comparison_ownership(modified, candidate["schema"])
    expected_aliases = {key: aliases[old] for key, old in zip(schema_keys, passage_keys)}
    if new_aliases != expected_aliases or new_rows != rows or new_members != members:
        raise ValueError("Order-only treatment changed ownership or allocation")
    # Verify semantic payload equality after undoing ONLY the alias intervention.
    restored = deepcopy(modified)
    for old, block in zip(passage_keys, (b for b in restored["ordered_passage"] if "key" in b)):
        block["key"] = old
    if restored != payload:
        raise ValueError("Order-only treatment changed fixed input")
    order["candidate_aliases"] = new_aliases
    return order, control, candidate, historical


def prepare_comparison_order(contract, checkpoint, request_sha256s):
    """Bind retained requests to final allocations using the existing replay.

    Only requests with every wire owner authenticated by final-contract replay
    are eligible for a matched order contrast. Partial/unbound requests are
    explicit limitations, not silently inferred complete controls.
    """
    from scripts.evaluate_semantic_review import replay_comparisons
    if not request_sha256s or len(set(request_sha256s)) != len(request_sha256s):
        raise ValueError("Supply distinct explicit comparison request identities")
    if contract["translation_review"]["review_policy"]["wire_protocol"] != "basalt_messages":
        raise ValueError("Expected selected native comparison contract")
    comparison = replay_comparisons(contract, checkpoint)
    audit, arms, selected = [], [], []
    for ref in request_sha256s:
        bound = [d for d in comparison["decisions"] if d["request_sha256"] == ref]
        matches = [(key, wrapped["record"]["requests"][ref])
                   for key, wrapped in checkpoint["records"].items()
                   if ref in wrapped["record"]["requests"]]
        if len(matches) != 1:
            raise ValueError("Expected exactly one authenticated request identity")
        batch, request = matches[0]
        if not bound or any(d["batch_key"] != batch for d in bound):
            raise ValueError("Request lacks final-contract decision binding")
        order, control, candidate, historical = comparison_order_arms(request)
        mapped = {d["owner"]: d for d in bound}
        if len(mapped) != len(bound):
            raise ValueError("Duplicate bound comparison owner")
        for owner, d in mapped.items():
            if (owner not in historical or
                    historical[owner] != {"utterance_id": owner, "choice": d["replayed_choice"],
                                          "findings": d["findings"], "reason": d["reason"]}):
                raise ValueError("Historical decoder/replay mismatch")
        missing = [owner for owner in order["passage_owners"] if owner not in mapped]
        state = ("incomplete_final_binding" if missing else
                 "noncanonical_payload_serialization" if order.get("noncanonical_payload_serialization") else
                 "schema_order_disagreement" if candidate is None else
                 "aligned_control" if control == candidate else "matched_order_contrast")
        audit.append({"request_sha256": ref, "batch_key": batch, "state": state,
                      "order": order, "missing_final_owners": missing,
                      "original_response_keys": order["response_keys"],
                      "historical_decisions": bound,
                      "request_diagnostics": request["diagnostics"]})
        selected.extend(bound)
        if state in ("matched_order_contrast", "aligned_control"):
            arms.append({"request_sha256": ref, "state": state,
                         "control": control, "candidate": candidate})
    cases, mapping = make_cases(contract, {"decisions": selected})
    return {"schema": "nemovox-private-comparison-order-audit/v1", "requests": audit,
            "case_mapping": mapping, "semantic_truth_assessed": False,
            "scope": "retained_request_projection_not_raw_http_or_model_intention"}, {
                "schema": "nemovox-private-comparison-order-inputs/v1", "requests": arms,
                "execution_authorized": False, "production_admission": False}, cases


def prepare_comparison_order_public(args):
    from scripts.evaluate_semantic_review import admit_baseline_contract
    from nvidia_transcribe.review_execution import _unique
    execution = admit_source(args.source_root, args.expected_commit)
    originals = {name: frozen(getattr(args, name), getattr(args, name + "_sha256"))
                 for name in ("contract", "checkpoint")}
    contract, checkpoint = (json.loads(originals[name], object_pairs_hook=_unique)
                            for name in ("contract", "checkpoint"))
    if (contract.get("validation_overlay") or {}).get("status") == "applied":
        raise ValueError("Use pre-overlay native contract")
    admit_baseline_contract(contract)
    review = contract["translation_review"]
    connected_units.validate_selected_units(contract["utterances"],
        require_complete=review.get("translation_unit_schema") == connected_units.SCHEMA)
    validate_deferred_review(contract["utterances"], review, contract["translation"])
    audit, arms, cases = prepare_comparison_order(contract, checkpoint, args.request_sha256)
    audit["execution"] = execution
    audit["input_sha256"] = {name: hashlib.sha256(data).hexdigest()
                             for name, data in originals.items()}
    private_bundle(args.output, {"order-audit.json": audit, "matched-inputs.json": arms,
                                "assessment-cases.json": cases},
                   {"original-contract.json": originals["contract"],
                    "original-review-checkpoint.json": originals["checkpoint"]})
    return 0

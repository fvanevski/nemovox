"""Bounded read-only projection; no provider or raw checkpoint exposure."""
from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path

from nvidia_transcribe import connected_units
from nvidia_transcribe.review_execution import SCHEMA
from nvidia_transcribe.review_projection import replay_comparisons
from nvidia_transcribe.semantic_processing import unique_object
from nvidia_transcribe.sign_translation import NAME as SIGNS_NAME

MAX_CONTRACT = 32 * 1024 ** 2
MAX_CHECKPOINT = 128 * 1024 ** 2
MAX_PAGE = 1024 ** 2


class EvidenceTooLarge(ValueError):
    pass


def owned_path(root: Path, relative: str) -> Path:
    rel = Path(relative)
    if rel.is_absolute() or not rel.parts or ".." in rel.parts or root.is_symlink():
        raise ValueError("Unsafe job artifact path")
    path = root
    for part in rel.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError("Unsafe job artifact link")
    return path


def read_owned(root, relative, limit=MAX_CONTRACT):
    path = owned_path(root, relative)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as fp:
        before = os.fstat(fp.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise ValueError("Unsafe job artifact type")
        if before.st_size > limit:
            raise EvidenceTooLarge("Job evidence exceeds read limit")
        raw = fp.read(limit + 1)
        after = os.fstat(fp.fileno())
        if len(raw) > limit:
            raise EvidenceTooLarge("Job evidence exceeds read limit")
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                after.st_size, after.st_mtime_ns, after.st_ctime_ns) or len(raw) != after.st_size:
            raise ValueError("Job artifact changed during read")
        return raw


def parse_document(raw):
    value = json.loads(raw, object_pairs_hook=unique_object)
    if not isinstance(value, dict):
        raise ValueError("Expected job evidence object")
    return value


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def selected_snapshot(root):
    if owned_path(root, "output/translation.incomplete.json").exists():
        raise ValueError("Incomplete selected translation")
    raw = read_owned(root, "output/translated.contract.json")
    contract = parse_document(raw)
    rows = contract.get("utterances")
    if not isinstance(rows, list) or not rows or len(rows) > 50000:
        raise ValueError("Invalid selected occurrence set")
    if any(not isinstance(row, dict) or not isinstance(row.get("source_text"), str)
           or not isinstance(row.get("translated_text"), str) for row in rows):
        raise ValueError("Selected English must be explicit")
    ids = [connected_units.uid(row) for row in rows]
    if not all(ids) or len(set(ids)) != len(ids) or contract.get("target_language") != "en":
        raise ValueError("Invalid selected English identity")
    from nvidia_transcribe.source_recovery_runtime import validate_interpretation
    from nvidia_transcribe.specialist_translation import validate_translated_rows
    from nvidia_transcribe.subtitle_pipeline import validate_deferred_review
    validate_interpretation(contract)
    translation = contract.get("translation") or {}
    review = contract.get("translation_review") or {}
    overlay = (contract.get("validation_overlay") or {}).get("status") == "applied"
    validate_translated_rows(rows, translation, allow_viewing_overlay=overlay)
    validate_deferred_review(rows, review, translation, allow_viewing_overlay=overlay)
    connected_units.validate_selected_units(rows, require_complete=(
        review.get("translation_unit_schema") == connected_units.SCHEMA))
    validate_physical_selection(contract)
    return raw, contract


def validate_physical_selection(contract):
    """Check the selected-row receipt without rerendering or reading a checkpoint."""
    from nvidia_transcribe.physical_authority import validate_contract_reconciliation
    return validate_contract_reconciliation(contract)


def validate_physical_delivery(root, raw, contract):
    """Admission is based on selected English and actual current physical bytes."""
    from nvidia_transcribe.delivery_validation import render_inventory
    from nvidia_transcribe.render_receipt import rendered_artifact_paths
    metadata = parse_document(read_owned(root, "output/subtitles.metadata.json"))
    expected = {fmt for fmt in ("srt", "ass") if fmt in metadata["files"]}
    if not expected:
        raise ValueError("No current physical subtitle formats")
    output = owned_path(root, "output")
    paths = rendered_artifact_paths(output, metadata)
    if not expected <= paths.keys():
        raise ValueError("Missing current physical subtitle output")
    files = {fmt: read_owned(root, str(paths[fmt].relative_to(root))) for fmt in expected}
    result = render_inventory(contract, metadata, files, contract_sha256=sha(raw))
    if result["state"] != "ordinary_render" or any(
            result["formats"][fmt]["state"] != "physical_events_reconciled" for fmt in expected):
        raise ValueError("Selected delivery is not an ordinary reconciled render")
    retained = validate_physical_selection(contract)
    if retained is not None:
        from nvidia_transcribe.recording_context import digest
        from nvidia_transcribe.physical_authority import render_context_identity, geometry_identity
        from nvidia_transcribe.subtitles import SubtitleConfig
        record = contract["translation_review"]["physical_reconciliation"]
        check = metadata.get("physical_reconciliation_check")
        if (contract.get("validation_overlay") or {}).get("status") == "applied":
            # The historical selection was validated above. The inventory
            # reconciles the effective operator display; never compare its
            # geometry to the original measured selection or renew its claim.
            if check != {"status": "not_requalified_viewing_overlay", "receipt_sha256": None}:
                raise ValueError("Invalid viewing-overlay physical delivery projection")
        elif not retained:
            if check != {"status": "no_retained_preference", "receipt_sha256": None}:
                raise ValueError("Invalid withdrawn physical delivery projection")
        else:
            try:
                obs_raw = read_owned(root, "output/presentation.observations.json")
            except FileNotFoundError:
                obs_raw = None
            observations = parse_document(obs_raw) if obs_raw is not None else None
            if observations is not None:
                from nvidia_transcribe.presentation import admit_observations
                admit_observations(observations, contract.get("source") or {})
            same_context = (expected == {"ass", "srt"} and
                render_context_identity(contract, SubtitleConfig(**metadata["render_config"]), observations)
                == record["render_context_sha256"])
            geometry = None
            if same_context:
                from nvidia_transcribe.pressure_delivery import physical_snapshot
                geometry = geometry_identity(physical_snapshot(contract, metadata, files))
            # Delivery verified the hold-free selection geometry against the
            # receipt and bound the emitted geometry, which carries reading
            # holds (equal to the selection geometry when none apply).
            verified = (isinstance(check, dict) and check.get("status") == "verified"
                        and set(check) <= {"status", "receipt_sha256", "geometry_sha256", "delivered_geometry_sha256"}
                        and check.get("receipt_sha256") == digest(record)
                        and check.get("geometry_sha256") == record["final_geometry_sha256"])
            if geometry is not None and verified:
                if geometry != check.get("delivered_geometry_sha256", record["final_geometry_sha256"]):
                    raise ValueError("Retained physical delivery differs from reconciled geometry")
                if geometry != record["final_geometry_sha256"]:
                    # Relief changed the emitted geometry. Do not trust the
                    # metadata digest alone: re-derive both renders from the
                    # contract-bound inputs. The relief-free render must equal
                    # the receipt and the relieved render the stored files.
                    from nvidia_transcribe.subtitles import rendered_geometry
                    config = SubtitleConfig(**{k: tuple(v) if isinstance(v, list) else v
                                               for k, v in metadata["render_config"].items()})
                    kw = {"config": config, "presentation_observations": observations,
                          "target_language": contract.get("target_language") or "en"}
                    if (rendered_geometry(contract, delivery_relief=False, **kw) != record["final_geometry_sha256"]
                            or rendered_geometry(contract, **kw) != geometry):
                        raise ValueError("Retained physical delivery differs from reconciled geometry")
            else:
                # Only explicitly bound offline rendering may preserve the
                # selected English without requalifying its physical geometry:
                # a different render context, or the same inputs rendered by
                # changed layout code (the renderer sets that status only after
                # its hold-free geometry differs from the receipt).
                status = ("not_requalified_changed_renderer" if same_context
                          else "not_requalified_different_render_context")
                offline = metadata.get("offline_render_receipt") or {}
                if (check != {"status": status, "receipt_sha256": None}
                        or offline.get("schema") != "nemovox-offline-render/v1"
                        or offline.get("input_contract_sha256") != sha(raw)
                        or offline.get("output_contract_sha256") != sha(raw)
                        or offline.get("observations_sha256") != (sha(obs_raw) if obs_raw is not None else None)
                        or set(offline.get("outputs", {})) != expected
                        or any(offline["outputs"][fmt] != {
                            "name": paths[fmt].name, "sha256": sha(files[fmt])} for fmt in expected)):
                    if same_context:
                        raise ValueError("Retained physical delivery differs from reconciled geometry")
                    raise ValueError("Physical delivery context changed without bound offline render")
    return result


def signs_digest(root):
    """Digest of the job's translated on-screen signs, or None without any."""
    try:
        return sha(read_owned(root, "output/" + SIGNS_NAME))
    except FileNotFoundError:
        return None


def verify_offline_delivery(root, binding, formats):
    """Authenticate the actual emitted receipt before the queue marks complete."""
    raw, contract = selected_snapshot(root)
    contract_sha = sha(raw)
    if contract_sha != binding["contract_sha256"]:
        raise ValueError("Offline renderer changed selected English")
    # The receipt must bind the current observation bytes, not merely agree
    # with another stored digest. Missing, changed, or unexpected observations
    # must never become the input to a successful descendant rerender.
    relative = "output/presentation.observations.json"
    try:
        observations = read_owned(root, relative)
    except FileNotFoundError:
        observations = None
    actual_observations_sha = sha(observations) if observations is not None else None
    if actual_observations_sha != binding["observations_sha256"]:
        raise ValueError("Offline presentation snapshot changed")
    if observations is not None:
        from nvidia_transcribe.presentation import admit_observations
        admit_observations(parse_document(observations), contract.get("source") or {})
    metadata = parse_document(read_owned(root, "output/subtitles.metadata.json"))
    receipt = metadata["offline_render_receipt"]
    outputs = receipt["outputs"]
    if (receipt["schema"] != "nemovox-offline-render/v1"
            or receipt["input_contract_sha256"] != contract_sha
            or receipt["output_contract_sha256"] != contract_sha
            or receipt["observations_sha256"] != binding["observations_sha256"]
            or not signs_digest(root) == receipt.get("signs_sha256") == binding.get("signs_sha256")
            or set(outputs) != set(formats)):
        raise ValueError("Offline render receipt identity mismatch")
    for fmt, entry in outputs.items():
        name = entry["name"]
        if (Path(name).name != name or Path(name).suffix != "." + fmt
                or Path(metadata["files"][fmt]).name != name
                or sha(read_owned(root, "output/" + name)) != entry["sha256"]):
            raise ValueError("Offline physical output receipt mismatch")
    validate_physical_delivery(root, raw, contract)
    return receipt


def review_page(contract, checkpoint, *, offset, limit):
    if checkpoint.get("schema") != SCHEMA:
        return {"state": "incompatible", "items": [], "total": None, "next_offset": None}
    review = contract.get("translation_review") or {}
    if ((review.get("review_policy") or {}).get("wire_protocol") != "ninfer_messages"
            or (contract.get("validation_overlay") or {}).get("status") == "applied"):
        return {"state": "incompatible", "items": [], "total": None, "next_offset": None}
    from nvidia_transcribe.moss_recording import validate_moss_contract
    ledger = contract.get("source_interpretation")
    native = {**contract, "utterances": ledger["native_utterances"]} if ledger is not None else contract
    validate_moss_contract(native)
    replay = replay_comparisons(contract, checkpoint)
    owners = {}
    for d in replay["decisions"]:
        item = {k: d[k] for k in ("owner", "atomic", "request_sha256", "response_sha256",
                                 "replayed_choice", "findings", "reason", "allocation")}
        for key in ("context_exposure", "initial_comparison_request_sha256",
                    "allocation_adequacy","selection_authority","physical_assessment",
                    "corrective_realization","assessment_pair","meaning_dispositions"):
            if key in d:
                item[key] = d[key]
        item["comparison_state"] = "compared"
        for row in item["allocation"]:
            if row["id"] in owners:
                raise ValueError("Overlapping final comparison ownership")
            owners[row["id"]] = item
    items = []
    emitted = set()
    for row in contract["utterances"]:
        uid = connected_units.uid(row)
        if uid in owners:
            item = owners[uid]
            identity = (item["request_sha256"], item["owner"])
            if identity not in emitted:
                items.append(item)
                emitted.add(identity)
            continue
        status = row.get("translation_review_status")
        state = ("deferred" if isinstance(status, str) and status.startswith("review_deferred")
                 else "failed" if isinstance(status, str) and status.startswith(("review_error", "review_invalid"))
                 else "no_comparison_required" if status in ("unchanged", "skipped_same_language")
                 else "not_established")
        # An absent final comparator reference is not an absent proposal.
        # Expose only the explicit retained scalar fields; these observations
        # are not authenticated comparator alternatives or verdicts.
        proposal = row.get("translation_reviewed_text")
        rejection = row.get("translation_review_rejection_reason")
        if any(value is not None and not isinstance(value, str)
               for value in (proposal, rejection)):
            raise ValueError("Invalid retained review projection")
        items.append({"owner": uid, "atomic": False, "comparison_state": state, "findings": [],
                      "allocation": [{"id": uid, "source_text": row["source_text"],
                                      "speaker_id": row.get("speaker_id") or row.get("global_speaker_id"),
                                      "source_start": row.get("source_start"), "source_end": row.get("source_end"),
                                      "primary": row.get("machine_translated_text"), "proposal": proposal,
                                      "selected": row["translated_text"], "selection_status": status,
                                      "rejection_reason": rejection}]})
    # Report-only diagnostics are already validated by replay_comparisons.
    # Return them on the first page and count their bytes against the same cap.
    gaps = review.get("advisory_gap_candidates") if offset == 0 else None
    gap_projection = {"advisory_gap_candidates": gaps} if gaps is not None else {}
    page = []
    used = len(json.dumps(gap_projection, ensure_ascii=False, allow_nan=False).encode("utf-8"))
    if used + 4096 > MAX_PAGE:
        raise EvidenceTooLarge("Caption advisory exceeds page limit")
    for item in items[offset:offset + limit]:
        size = len(json.dumps(item, ensure_ascii=False, allow_nan=False).encode("utf-8"))
        if used + size + 4096 > MAX_PAGE:
            if not page:
                raise EvidenceTooLarge("One atomic allocation exceeds page limit")
            break
        page.append(item)
        used += size + 1
    end = offset + len(page)
    return {"state": "validated", "items": page, "total": len(items),
            "next_offset": end if end < len(items) else None,
            "decision_count": replay["decision_count"],
            **gap_projection,
            "scope": "recorded_model_decisions_not_independent_source_truth"}

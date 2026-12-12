"""Canonical read-only native comparator replay shared by Studio and evaluation."""
from collections import defaultdict
import json

from nvidia_transcribe import connected_units, narrative_context, continuity_smoothing, preferred_selection, practical_context
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_execution import SCHEMA as REVIEW_SCHEMA, comparison_ownership, keyed_decisions, preferred_schema


def replay_comparisons(contract, checkpoint):
    """Reconstruct final-contract-bound native comparator decisions without inference.

    This is comparator/selection attribution, not an independent linguistic
    assessment or a physical cue/MT batch validator. Historical unbound
    attempts are not treated as final decisions. Use request_audit for those.
    """
    if checkpoint.get("schema") != REVIEW_SCHEMA:
        raise ValueError("Expected current native review progress")
    rows = contract["utterances"]
    by_id = {connected_units.uid(row): row for row in rows}
    if len(by_id) != len(rows) or any(not uid for uid in by_id):
        raise ValueError("Invalid contract occurrence identity")
    report = contract.get("translation_review") or {}
    semantic=report.get("semantic_processing") or {}
    mode=semantic.get("narrative_context","off")
    active_catalog=mode!="off"
    catalog, catalog_receipt = (narrative_context.validate_retained(
        checkpoint, rows, contract.get("source_language"), (contract.get("source") or {}).get("content_sha256"),
        mode=mode,reconcile=semantic.get("narrative_reconcile",False))
        if active_catalog else (None, None))
    if active_catalog and (catalog is None or (report.get("narrative_catalog") or {}).get("receipt_sha256") != catalog_receipt):
        raise ValueError("Missing or mismatched final narrative catalog")
    if semantic.get("continuity_smoothing",False):
        continuity_smoothing.validate_retained(checkpoint,rows,report.get("continuity_smoothing") or {})
    elif any("translation_review_smoothing" in r for r in rows):
        raise ValueError("Unexpected smoothing allocation")
    if semantic.get("primary_pressure_conditioning"):
        from nvidia_transcribe.pressure_conditioning import validate
        validate(rows,report.get("physical_display_budgets"))
    if semantic.get("evidence_projection","off")!="off":
        from nvidia_transcribe.evidence_projection import gap_advisories
        receipts=report.get("supplementary_evidence",[])
        if any(by_id.get(o.get("target_id"),{}).get("translation_review_evidence")!=o for o in receipts):
            raise ValueError("Gap evidence is not bound to final row")
        if report.get("advisory_gap_candidates")!=gap_advisories(rows,receipts):
            raise ValueError("Final advisory gap projection mismatch")
    records = checkpoint["records"]
    if not isinstance(records, dict):
        raise ValueError("Invalid review progress records")
    bound = defaultdict(list)
    for batch_key, wrapped in records.items():
        record = wrapped["record"]
        if digest(record) != wrapped["sha256"] or record["base_sha256"] != batch_key:
            raise ValueError("Review progress digest mismatch")
        for ref, request in record["requests"].items():
            if digest(request) != ref:
                raise ValueError("Review request digest mismatch")
        for uid, item in (record["entries"] or {}).items():
            if semantic.get("evidence_projection","off")!="off" and item.get("supplement_request_sha256") and uid in by_id and by_id[uid].get("translation_review_supplement_request_sha256")==item["supplement_request_sha256"]:
                from nvidia_transcribe import evidence_projection
                initial=json.loads(record["requests"][record["proposal_request_sha256"]]["messages"][-1]["content"])
                for source_row in evidence_projection.context_rows(initial):
                    actual=by_id.get(source_row["utterance_id"])
                    if (actual is None or actual["source_text"]!=source_row["source_text"]
                            or actual.get("source_start")!=source_row["start"] or actual.get("source_end")!=source_row["end"]
                            or (actual.get("speaker_id") or actual.get("global_speaker_id"))!=source_row["speaker"]):
                        raise ValueError("Compact reference source binding mismatch")
                payload=json.loads(record["requests"][item["supplement_request_sha256"]]["messages"][-1]["content"])
                targets=[t for t in initial["target_utterances"] if t["utterance_id"]==uid]
                if len(targets)!=1:
                    raise ValueError("Compact target binding mismatch")
                target={**targets[0],"machine_translation":by_id[uid]["machine_translated_text"]}
                if len(payload["target_utterances"])==1:
                    evidence_projection.validate(semantic["evidence_projection"],target,item,initial,payload)
                elif "compact_evidence" in payload or "withheld_primary_ids" in payload:
                    raise ValueError("Compact evidence on atomic allocation")
            if semantic.get("primary_pressure_conditioning") and uid in by_id and by_id[uid].get("translation_review_proposal_request_sha256")==record.get("proposal_request_sha256") and record.get("proposal_request_sha256"):
                initial=json.loads(record["requests"][record["proposal_request_sha256"]]["messages"][-1]["content"])
                budgets=report["physical_display_budgets"]
                expected={r["utterance_id"]:budgets[r["utterance_id"]] for r in initial["target_utterances"] if r["utterance_id"] in budgets}
                if initial.get("physical_display_budget")!=(expected or None):
                    raise ValueError("Final physical budget projection mismatch")
                if item.get("supplement_request_sha256"):
                    supplemental=json.loads(record["requests"][item["supplement_request_sha256"]]["messages"][-1]["content"])
                    expected={r["utterance_id"]:budgets[r["utterance_id"]] for r in supplemental["target_utterances"] if r["utterance_id"] in budgets}
                    if supplemental.get("physical_display_budget")!=(expected or None):
                        raise ValueError("Final supplementary physical budget mismatch")
            ref = item.get("comparison_request_sha256")
            if ref and uid in by_id and by_id[uid].get("translation_review_comparison_request_sha256") == ref:
                bound[uid].append((batch_key, record, ref))
    owners = {}
    checked_practical = set()
    not_compared = []
    for uid, row in by_id.items():
        ref = row.get("translation_review_comparison_request_sha256")
        status = row.get("translation_review_status")
        if not ref:
            if status == "corrected":
                raise ValueError("Corrected native row lacks comparison request")
            not_compared.append({"id": uid, "status": status,
                                 "comparison_state": "no_final_contract_reference"})
            continue
        matches = bound[uid]
        if len(matches) != 1:
            raise ValueError("Missing or ambiguous final comparison binding")
        batch_key, record, ref = matches[0]
        if semantic.get("comparison_context")=="practical" and batch_key not in checked_practical:
            projection=practical_context.replay_plan(rows,record,report)
            if projection is None:
                raise ValueError("Missing practical comparison projection")
            practical_context.validate_record(record,projection,
                require_completed=report.get("status")=="completed")
            checked_practical.add(batch_key)
        request = record["requests"].get(ref)
        if (not isinstance(request, dict)
                or request["stage"] not in ("comparison", "comparison_recovery")
                or request.get("transport_error")):
            raise ValueError("Invalid referenced comparison request")
        payload = json.loads(request["messages"][-1]["content"])
        if preferred_schema(request["schema"]) != semantic.get("staged_selection",False):
            raise ValueError("Final comparison policy mismatch")
        aliases, passage_rows, members_by_owner = comparison_ownership(payload, request["schema"])
        active = record.get("narrative_catalog_sha256")
        if active != catalog_receipt:
            raise ValueError("Comparison narrative receipt mismatch")
        narrative_context.validate_projection(request["messages"], catalog if active else None, active)
        decisions = keyed_decisions({"choices": request["response"]}, aliases,
                                    schema=request["schema"],payload=payload)
        owner, = [owner for owner, members in members_by_owner.items() if uid in members]
        members = members_by_owner[owner]
        decision = decisions[owner]
        key = (batch_key, ref, owner)
        if key in owners:
            continue
        allocation = []
        for stored in passage_rows:
            mid = stored["utterance_id"]
            actual = by_id.get(mid)
            if (actual is None or stored["source_text"] != actual["source_text"]
                    or stored["machine_translation"] != actual["machine_translated_text"]):
                raise ValueError("Comparison source/primary binding mismatch")
            # Match the production _entry projection, including read-only
            # context rows and explicit unavailable (null) source metadata.
            # Absent wire fields cannot authenticate an observed null.
            source_binding = {"speaker": actual.get("speaker_id") or actual.get("global_speaker_id"),
                              "start": actual.get("source_start"), "end": actual.get("source_end")}
            if any(field not in stored or stored[field] != value
                   for field, value in source_binding.items()):
                raise ValueError("Comparison speaker/timing binding mismatch")
            if mid not in members:
                continue
            item = record["entries"].get(mid)
            if not isinstance(item, dict) or stored["proposed_translation"] != item.get("corrected_text"):
                raise ValueError("Comparison proposal binding mismatch")
            original = actual["machine_translated_text"]
            proposal = item["corrected_text"]
            changed = proposal.strip() != original.strip()
            if type(item.get("changed")) is not bool or item["changed"] != changed:
                raise ValueError("Comparison change binding mismatch")
            expected = ({**decision, "utterance_id": mid, "atomic_verdict_id": owner}
                        if len(members) > 1 else decision)
            if changed:
                if (item.get("comparison_request_sha256") != ref
                        or actual.get("translation_review_comparison_request_sha256") != ref
                        or len(bound[mid]) != 1
                        or bound[mid][0][0] != batch_key
                        or item.get("comparative_review") != expected):
                    raise ValueError("Comparison verdict/atomic membership mismatch")
            if "translation_comparative_review" in actual and actual["translation_comparative_review"] != expected:
                raise ValueError("Final contract comparator receipt mismatch")
            if ("translation_reviewed_text" in actual
                    and actual["translation_reviewed_text"] != proposal.strip()):
                raise ValueError("Final contract proposal mismatch")
            final_status = actual["translation_review_status"]
            selected = actual["translated_text"]
            if final_status == "corrected":
                if not changed or decision["choice"] != "proposal" or selected != proposal.strip():
                    raise ValueError("Final corrected translation mismatch")
            elif final_status == "unchanged" or final_status.startswith("review_"):
                if selected != original:
                    raise ValueError("Final preserved translation mismatch")
            else:
                raise ValueError("Unknown final comparison disposition")
            if changed and decision.get("selection_policy") == preferred_selection.POLICY:
                if decision.get("selection_status") == "unresolved_preserved_primary":
                    if final_status != preferred_selection.UNRESOLVED_STATUS:
                        raise ValueError("Missing explicit unresolved preference disposition")
                elif decision["choice"] == "proposal" and final_status != "corrected":
                    reasons = {reason for guard in preferred_selection.POST_GUARDS
                               if (reason := preferred_selection.unresolved_guard_reason(
                                   decision, guard)) is not None}
                    if reasons and (final_status != preferred_selection.UNRESOLVED_STATUS
                                    or actual.get("translation_review_rejection_reason") not in reasons):
                        raise ValueError("Unadmitted primary fallback lacks unresolved disposition")
            if len(members) > 1 and changed:
                passage = item.get("passage_review")
                if (not isinstance(passage, dict) or passage.get("target_ids") != members
                        or passage.get("verdict") != decision):
                    raise ValueError("Atomic passage receipt mismatch")
            allocation.append({"id": mid, "source_text": actual["source_text"],
                "speaker_id": source_binding["speaker"],
                "source_start": source_binding["start"], "source_end": source_binding["end"],
                "source_fields_present": [field for field in ("speaker_id", "global_speaker_id",
                    "source_start", "source_end") if field in actual],
                "primary": original, "proposal": proposal, "selected": selected,
                "selection_status": final_status,
                "rejection_reason": actual.get("translation_review_rejection_reason")})
        if [row["id"] for row in allocation] != members:
            raise ValueError("Incomplete ordered comparison allocation")
        changed_rows = [row for row in allocation if row["primary"].strip() != row["proposal"].strip()]
        if any(row["selection_status"] == "corrected" for row in changed_rows) and not all(
                row["selection_status"] == "corrected" for row in changed_rows):
            raise ValueError("Partially selected atomic comparison")
        owners[key] = {"batch_key": batch_key, "request_sha256": ref,
            "response_sha256": digest(request["response"]), "owner": owner, "atomic": len(members) > 1,
            "replayed_choice": decision["choice"], "findings": decision["findings"],
            "reason": decision["reason"], "allocation": allocation,
            **({"preference":{k:v for k,v in decision.items() if k not in ("utterance_id","findings","reason")}}
               if decision.get("selection_policy")=="preferred" else {}),
            **({"context_exposure":payload["practical_context"],
                "initial_comparison_request_sha256":(record.get("practical_escalation") or {}).get("initial_refs",{}).get(owner)}
               if semantic.get("comparison_context")=="practical" else {}),
            "native_diagnostics": request.get("diagnostics", {})}
    return {"schema": "nemovox-private-comparison-replay/v1",
            "decision_count": len(owners), "decisions": list(owners.values()),
            "rows_without_final_comparison_reference": not_compared,
            "scope": "final-contract-bound_comparator_replay_not_linguistic_or_render_validation"}

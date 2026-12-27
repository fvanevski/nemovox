"""Canonical read-only native comparator replay shared by Studio and evaluation."""
from collections import defaultdict
import json

from nvidia_transcribe import connected_units, narrative_context, continuity_smoothing, term_consistency, preferred_selection, practical_context, review_literal_context, corrective_realization
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_execution import SCHEMA as REVIEW_SCHEMA, comparison_ownership, evidence_decision_groups, keyed_decisions, preferred_schema, explicit_findings_schema, validate_physical_binding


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
    reconciliation=report.get("physical_reconciliation")
    if report.get("native_semantic_policy") in ("mt_postedit_native_material_narrative_review_v7","mt_postedit_native_material_narrative_review_v8",
                        "mt_postedit_native_material_narrative_review_v9",
                        "mt_postedit_native_material_narrative_review_v10",
                        "mt_postedit_native_material_narrative_review_v11",
                        "mt_postedit_native_material_narrative_review_v12"):
        from nvidia_transcribe.physical_authority import validate_final_record, WITHDRAWN
        physical_rows=[r for r in rows if (r.get("translation_comparative_review") or {}).get("selection_authority")=="measured_physical"
                       and r.get("translation_review_status") in ("corrected",WITHDRAWN)]
        if bool(physical_rows)!=(reconciliation is not None):
            raise ValueError("Missing or unexpected final physical reconciliation")
        if reconciliation is not None:
            if checkpoint.get("physical_reconciliation")!={"record":reconciliation,"sha256":digest(reconciliation)}:
                raise ValueError("Final physical reconciliation checkpoint mismatch")
            validate_final_record(rows,reconciliation,report.get("physical_context_sha256"))
    semantic=report.get("semantic_processing") or {}
    mode=semantic.get("narrative_context","off")
    active_catalog=mode!="off"
    catalog, catalog_receipt = (narrative_context.validate_retained(
        checkpoint, rows, contract.get("source_language"), (contract.get("source") or {}).get("content_sha256"),
        mode=mode,reconcile=semantic.get("narrative_reconcile",False))
        if active_catalog else (None, None))
    if active_catalog and (catalog is None or (report.get("narrative_catalog") or {}).get("receipt_sha256") != catalog_receipt):
        raise ValueError("Missing or mismatched final narrative catalog")
    # The term consistency layer was applied last before reconciliation; the
    # comparator bindings below are checked against the track beneath it.
    rows = term_consistency.peel(checkpoint, rows, report.get("term_consistency") or {})
    by_id = {connected_units.uid(row): row for row in rows}
    if semantic.get("continuity_smoothing",False):
        continuity_smoothing.validate_retained(checkpoint,rows,report.get("continuity_smoothing") or {})
    elif any("translation_review_smoothing" in r for r in rows):
        raise ValueError("Unexpected smoothing allocation")
    budgets = report.get("physical_display_budgets", {})
    from nvidia_transcribe import adaptive_semantics as adaptive
    automatic = report.get("adaptive_semantics") or {}
    auto = automatic.get("mode") == "auto"
    if auto and (automatic.get("policy") != adaptive.POLICY
                 or not isinstance(automatic.get("batches"),dict)):
        raise ValueError("Invalid automatic semantic report")
    trial=report.get("pressure_qualification")
    if trial is not None and (trial!="ordinary-pressure/v1" or semantic.get("primary_pressure_conditioning")
                              or semantic.get("staged_selection") or not budgets):
        raise ValueError("Invalid pressure qualification identity")
    if semantic.get("primary_pressure_conditioning") or trial or (auto and budgets):
        from nvidia_transcribe.pressure_conditioning import validate, qualification_eligible
        validate(rows,report.get("physical_display_budgets"))
        if auto and any(not qualification_eligible(by_id[uid],budget) for uid,budget in budgets.items()):
            raise ValueError("Invalid retained automatic pressure opportunity")
    elif "physical_display_budgets" in report:
        raise ValueError("Unexpected disabled physical display budgets")
    from nvidia_transcribe.caption_gap_advisory import validate_report
    from nvidia_transcribe.review_evidence import validate_caption_target, validate_caption_pack
    for uid, row in by_id.items():
        receipt = row.get("translation_review_evidence")
        if isinstance(receipt, dict):
            if receipt.get("caption_target") is not None and receipt.get("target_id") != uid:
                raise ValueError("Final caption target ownership mismatch")
            validate_caption_target(receipt, by_id)
            if receipt.get("caption_pack") is not None and receipt.get("target_id") != uid:
                raise ValueError("Final caption pack ownership mismatch")
            if receipt.get("status") == "observed":
                validate_caption_pack(receipt, by_id)
    gap_receipts = {obs["target_id"]: obs for obs in validate_report(rows, report)}
    gap_bound = set()
    records = checkpoint["records"]
    if not isinstance(records, dict):
        raise ValueError("Invalid review progress records")
    effective_records=corrective_realization.replay_records(rows,report,records)
    bound = defaultdict(list)
    checked_automatic = set()
    checked_literals = set()
    for batch_key, wrapped in records.items():
        record = wrapped["record"]
        if digest(record) != wrapped["sha256"] or record["base_sha256"] != batch_key:
            raise ValueError("Review progress digest mismatch")
        for ref, request in record["requests"].items():
            if digest(request) != ref:
                raise ValueError("Review request digest mismatch")
        for uid, item in (record["entries"] or {}).items():
            actual = by_id.get(uid)
            proposal_ref = record.get("proposal_request_sha256")
            final_proposal = (actual is not None and proposal_ref
                and actual.get("translation_review_proposal_request_sha256") == proposal_ref
                and (actual.get("translation_review_batch_sha256") is None
                     or actual["translation_review_batch_sha256"] == record.get("context_sha256")))
            if final_proposal and uid in gap_receipts:
                if (proposal_ref in record["requests"]
                        and item.get("supplementary_observation") == gap_receipts[uid]
                        and item.get("supplement_request_sha256") == actual.get("translation_review_supplement_request_sha256")):
                    gap_bound.add(uid)
            if final_proposal:
                literal=record["snapshot"].get("literal_context")
                bound_literal=actual.get("translation_review_literal_context_sha256")
                if literal is not None or bound_literal is not None:
                    if literal is None or bound_literal!=digest(literal):
                        raise ValueError("Final visible literal context binding mismatch")
                    if batch_key not in checked_literals:
                        from nvidia_transcribe.translation_review import _entry
                        source_rows=[_entry(r,i) for i,r in enumerate(rows)]
                        target_ids=literal["target_ids"]
                        source_order={r["utterance_id"]:i for i,r in enumerate(source_rows)}
                        first=min(source_order[mid] for mid in target_ids)
                        seeds=report.get("retained_literal_receipts",[])
                        if not isinstance(seeds,list) or digest(seeds)!=literal.get("seed_sha256"):
                            raise ValueError("Retained literal inventory binding mismatch")
                        prior=[r["translation_review_evidence"] for r in rows[:first]
                               if "translation_review_evidence" in r]
                        for mid, entry in record["entries"].items():
                            if "supplementary_observation" in entry and (
                                by_id[mid].get("translation_review_evidence")!=entry["supplementary_observation"]):
                                raise ValueError("Final supplementary literal evidence lacks matching checkpoint receipt")
                        review_literal_context.validate_batch(record,prior,source_rows,
                            [source_rows[source_order[mid]] for mid in target_ids],retained=seeds)
                        checked_literals.add(batch_key)
                if batch_key not in checked_automatic:
                    from nvidia_transcribe.adaptive_semantics import validate_record as validate_adaptive
                    validate_adaptive(rows,contract,report,record,batch_key)
                    checked_automatic.add(batch_key)
                initial=json.loads(record["requests"][proposal_ref]["messages"][-1]["content"])
                expected={r["utterance_id"]:budgets[r["utterance_id"]] for r in initial["target_utterances"] if r["utterance_id"] in budgets}
                if initial.get("physical_display_budget")!=(expected or None):
                    raise ValueError("Final physical budget projection mismatch")
                if item.get("supplement_request_sha256"):
                    supplemental=json.loads(record["requests"][item["supplement_request_sha256"]]["messages"][-1]["content"])
                    decided=next((g for g in evidence_decision_groups(supplemental) if uid in g),None)
                    if decided is None or any((record["entries"].get(mid) or {}).get("supplement_request_sha256")
                                              !=item["supplement_request_sha256"] for mid in decided):
                        raise ValueError("Final supplementary allocation ownership mismatch")
                    expected={r["utterance_id"]:budgets[r["utterance_id"]] for r in supplemental["target_utterances"] if r["utterance_id"] in budgets}
                    if supplemental.get("physical_display_budget")!=(expected or None):
                        raise ValueError("Final supplementary physical budget mismatch")
            effective=effective_records.get(batch_key,record["entries"])[uid]
            ref = effective.get("comparison_request_sha256")
            # A resume under other settings can keep an earlier batch with identical answers.
            if (ref and actual is not None and actual.get("translation_review_comparison_request_sha256") == ref
                    and actual.get("translation_review_batch_sha256") in (None, record.get("context_sha256"))):
                bound[uid].append((batch_key, record, ref))
    if gap_bound != set(gap_receipts):
        raise ValueError("Final advisory gap evidence lacks matching checkpoint receipt")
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
        auto_context = bool((record.get("adaptive_semantics") or {}).get("source_context"))
        if (semantic.get("comparison_context")=="practical" or auto_context) and batch_key not in checked_practical:
            projection=practical_context.replay_plan(rows,record,report,adaptive=auto_context)
            if projection is None or (auto_context and digest(projection)!=record["adaptive_semantics"]["source_context"]):
                raise ValueError("Missing practical comparison projection")
            practical_context.validate_record(record,projection,
                require_completed=report.get("status")=="completed")
            checked_practical.add(batch_key)
        request = record["requests"].get(ref)
        if (not isinstance(request, dict)
                or request["stage"] not in ("comparison", "comparison_recovery", "corrective_assessment")
                or request.get("transport_error")):
            raise ValueError("Invalid referenced comparison request")
        if request["stage"]=="corrective_assessment" and batch_key not in effective_records:
            raise ValueError("Unbound final corrective assessment")
        payload = json.loads(request["messages"][-1]["content"])
        if ("practical_context" in payload) != (semantic.get("comparison_context")=="practical" or auto_context):
            raise ValueError("Unexpected or missing practical context exposure")
        if (preferred_schema(request["schema"]) != semantic.get("staged_selection",False)
                or (report.get("native_semantic_policy") in ("mt_postedit_native_material_narrative_review_v6",
                        "mt_postedit_native_material_narrative_review_v7",
                        "mt_postedit_native_material_narrative_review_v8",
                        "mt_postedit_native_material_narrative_review_v9",
                        "mt_postedit_native_material_narrative_review_v10",
                        "mt_postedit_native_material_narrative_review_v11",
                        "mt_postedit_native_material_narrative_review_v12")
                    and not semantic.get("staged_selection",False)
                    and not explicit_findings_schema(request["schema"]))):
            raise ValueError("Final comparison policy mismatch")
        aliases, passage_rows, members_by_owner = comparison_ownership(payload, request["schema"])
        validate_physical_binding(payload,report.get("physical_context_sha256"),schema=request["schema"],
            require_typed=report.get("native_semantic_policy") in ("mt_postedit_native_material_narrative_review_v7","mt_postedit_native_material_narrative_review_v8",
                        "mt_postedit_native_material_narrative_review_v9",
                        "mt_postedit_native_material_narrative_review_v10",
                        "mt_postedit_native_material_narrative_review_v11",
                        "mt_postedit_native_material_narrative_review_v12"))
        expected_pressure=sorted(set(budgets).intersection(mid for members in members_by_owner.values() for mid in members))
        if payload.get("pressure_equivalence_targets") != (expected_pressure or None if trial else None):
            raise ValueError("Comparison pressure qualification binding mismatch")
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
            item = effective_records.get(batch_key,record["entries"]).get(mid)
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
            **({"allocation_adequacy":decision["allocation_adequacy"],
                "selection_authority":decision["selection_authority"],
                "physical_assessment":decision["physical_assessment"]}
               if "allocation_adequacy" in decision else {}),
            **({k:decision[k] for k in ("assessment_pair","meaning_dispositions","decision_consistency") if k in decision}),
            **({"corrective_realization":corrective_receipt} if (corrective_receipt:=
                effective_records.get(batch_key,record["entries"])[members[0]].get("corrective_realization")) else {}),
            **({"preference":{k:v for k,v in decision.items() if k not in ("utterance_id","findings","reason")}}
               if decision.get("selection_policy")=="preferred" else {}),
            **({"context_exposure":payload["practical_context"],
                "initial_comparison_request_sha256":(record.get("practical_escalation") or {}).get("initial_refs",{}).get(owner)}
               if semantic.get("comparison_context")=="practical" or auto_context else {}),
            "native_diagnostics": request.get("diagnostics", {})}
    return {"schema": "nemovox-private-comparison-replay/v1",
            "decision_count": len(owners), "decisions": list(owners.values()),
            "rows_without_final_comparison_reference": not_compared,
            "scope": "final-contract-bound_comparator_replay_not_linguistic_or_render_validation"}

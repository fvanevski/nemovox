"""Stage-local opportunity admission for ordinary native English review.

No selector replacement, source authority, global planner or extra model.
Automatic invocation is a bounded candidate policy, not a quality claim.
"""
from dataclasses import replace
from nvidia_transcribe import connected_units
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_uncertainty import current_uncertainty
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig

POLICY = "adaptive-semantic-admission/v1"
MAX_INTERPRETATION_OWNERS = 12
CONTEXT_GUARD = (
    " For contextual adequacy, distinguish what the source establishes from what an English viewer "
    "can recover at this cue. Earlier provisional English is not guaranteed final selected English. "
    "Do not rely on a later cue or untranslated source alone to supply a necessary identity, condition, "
    "role or restriction. Allow natural condensation of genuinely redundant or nonessential detail. "
    "Do not use brevity, matching names or an advisory interpretation as proof of adequacy. "
    "When comparing a recurring term, establish the same sense/referent before treating variation "
    "as a continuity defect. Preserve supported material meaning, uncertainty and complete allocations."
)


def ordinary(config, rows):
    """Advanced semantic policies take precedence; report-only override is independent."""
    return (config.profile != "off" and config.target_language == "en"
            and config.context_mode == "bilingual" and config.wire_protocol == "ninfer_messages"
            and replace(config.semantic_processing, advisory_gap_nomination=None, corrective_realization_limit=None)
                == SemanticProcessingConfig()
            and bool(rows) and all(connected_units.native(row) for row in rows))


def corrective_allowance(config, *, automatic, checkpoint):
    """Resolve a bounded allowance; actual owner nomination happens after comparison.

    The common ordinary route needs no feature switch. The advanced explicit
    cap remains useful for controlled comparisons and resource troubleshooting.
    A missing durable checkpoint cannot authorize additional automatic work.
    """
    from nvidia_transcribe.corrective_realization import MAX_OWNERS
    requested = config.semantic_processing.corrective_realization_limit
    if requested is not None:
        return requested, "explicit_limit" if requested else "disabled"
    if automatic and checkpoint is not None:
        return MAX_OWNERS, "automatic"
    return 0, "inapplicable"


def pressure_allowed(config, subtitles, formats):
    from nvidia_transcribe.adaptive_admission import requested
    return (config.profile in ("balanced", "expressive")
            and config.style != "literal" and requested(subtitles.schedule_aware_dwell)
            and {"ass", "srt"} <= set(formats))


def pressure_budgets(contract, rows, subtitles, presentation):
    from nvidia_transcribe import pressure_conditioning as pc
    # The research stratum permits removal of display padding, never native speech.
    # Preserve actual renderer lineage/ownership and exclude uncertain/source-bound owners.
    proposed = pc.preview(contract, rows, subtitles, presentation, permit_next_clamp=True)
    by_id = {connected_units.uid(row): row for row in rows}
    result = {uid: budget for uid, budget in proposed.items()
              if pc.qualification_eligible(by_id[uid], budget)}
    return pc.validate(rows, result)


def interpretation_nomination(rows, recording, start, end, before, after):
    """Require a bound relational/entity question and a distinct visible literal anchor.

    Literal recurrence is only an opportunity signal, not evidence of co-reference.
    Do not nominate acoustic-only or missing-speech hypotheses for text interpretation.
    """
    if end - start > MAX_INTERPRETATION_OWNERS:
        return None
    global_context = recording.for_targets(start, end)
    visible = {x[0] for x in global_context["dialogue"]}
    visible.update(r["id"] for r in recording.rows[max(0, start-before):end+after])
    for row in rows[start:end]:
        uncertainty = current_uncertainty(row)
        if not uncertainty or uncertainty.get("source_quality_status", "").startswith("unresolved_wording"):
            continue
        for nomination in uncertainty.get("nominations", []):
            if nomination.get("kind") not in ("entity_variant", "relationship"):
                continue
            for citation in nomination.get("citations", []):
                literal = citation.get("quote", "").strip()
                if len(literal) < 2:
                    continue
                refs = [other["id"] for other in recording.rows
                        if other["id"] != connected_units.uid(row)
                        and other["id"] in visible and literal in other["source"]]
                if refs:
                    return {"owner": connected_units.uid(row),
                            "nomination_sha256": digest(nomination),
                            "source_anchor_sha256": digest(citation),
                            "context_reference_ids": refs[:8]}
    return None


def first_interpretation(rows, recording, ranges, config, checkpoint):
    """One initial packed batch per job; subdivisions never expand this budget."""
    if checkpoint is None or config.profile not in ("balanced", "expressive"):
        return None
    for start, end in ranges:
        nomination = interpretation_nomination(rows, recording, start, end,
            config.context_utterances_before, config.context_utterances_after)
        if nomination:
            return start, end, nomination
    return None


def interpretation_config(semantic):
    return replace(semantic, interpretation="source", hypotheses=2,
                   adjudication="source_supported",
                   realization_use_interpretation=True, comparison_use_interpretation=True)


def source_references(rows, recording, start, end, terms):
    """Bound raw-source opportunities, not a claim of identity or semantic need."""
    targets = rows[start:end]
    wanted = set()
    for row in targets:
        uncertainty = current_uncertainty(row)
        if uncertainty and not uncertainty.get("source_quality_status","").startswith("unresolved_wording"):
            for n in uncertainty.get("nominations",[]):
                if n.get("kind") not in ("entity_variant","relationship"):
                    continue
                for cite in n.get("citations",[]):
                    literal = cite.get("quote","").strip()
                    if len(literal) >= 2:
                        wanted.update(r["id"] for r in recording.rows
                                      if r["id"] != connected_units.uid(row) and literal in r["source"])
    # Only source-cited, previously admitted advisory terms; neither English
    # agreement nor a shared title establishes co-reference.
    by_id = {r["id"]:r for r in recording.rows}
    for term in terms:
        literal = term.get("source","")
        if (len(literal.strip()) >= 2 and term.get("interpretation",{}).get("confidence")=="supported"
                and any(literal in row.get("source_text","") for row in targets)):
            wanted.update(uid for uid in term.get("reference_ids",[])
                          if uid in by_id and literal in by_id[uid]["source"])
    return sorted(wanted)[:32]


def continuity_opportunities(rows, terms):
    """Nominate potential drift only from actual prior cited interpretations."""
    from nvidia_transcribe.recording_context import term_applies
    import re
    result = []
    for row in rows:
        uid = connected_units.uid(row)
        for term in terms:
            literal, english = term.get("source",""), term.get("english","")
            if (term.get("interpretation",{}).get("confidence")!="supported"
                    or len(literal.strip())<2 or not english.strip()
                    or not term.get("reference_ids")
                    or uid in term.get("accepted_target_ids",[])
                    or literal not in row.get("source_text","")
                    or not term_applies(term,{"utterance_id":uid,"source_text":row["source_text"]})):
                continue
            primary = row.get("machine_translated_text","")
            if not re.search(r"(?<!\w)"+re.escape(english.casefold())+r"(?!\w)", primary.casefold()):
                result.append({"owner":uid,"prior_term_sha256":digest(term)})
                break
    return result[:12]


def plan_for_batch(practical, nomination, budgets, continuity):
    # Actual admitted discourse is cheap context. A nomination is not a veto
    # and does not authorize a new translation or unconditional rollback.
    plan = {}
    if practical:
        plan["source_context"] = digest(practical)
    if nomination:
        plan["interpretation"] = nomination
    if budgets:
        plan["pressure_budget_sha256"] = digest(budgets)
    if continuity:
        plan["continuity"] = continuity
    if plan:
        plan["policy"] = POLICY
    return plan


def bind_plan(state, plan):
    """Bind new behavior only to affected batch identity; no-op is unchanged."""
    previous = state.get("adaptive_semantics")
    if not plan:
        if previous is not None:
            raise ValueError("Unexpected adaptive semantic plan")
        return
    if previous is None:
        if state["requests"] or state["entries"] is not None:
            raise ValueError("Missing retained adaptive semantic plan")
        state["adaptive_semantics"] = plan
    elif previous != plan:
        raise ValueError("Retained adaptive semantic plan mismatch")


def validate_record(rows, contract, report, record, batch_key):
    """Replay automatic scope and advisory consumption without inference."""
    import json
    from copy import deepcopy
    from nvidia_transcribe import practical_context
    from nvidia_transcribe.recording_context import RecordingContext
    from nvidia_transcribe.source_interpretation import (
        source_view, interpret_batch, validate_advisory_payload, RejectedInterpretationResponse)
    actual = record.get("adaptive_semantics")
    summary = report.get("adaptive_semantics") or {}
    expected = summary.get("batches",{}).get(batch_key) if summary.get("mode")=="auto" else None
    if actual != expected:
        raise ValueError("Final automatic semantic plan mismatch")
    if not actual:
        return
    if actual.get("policy") != POLICY or summary.get("policy") != POLICY:
        raise ValueError("Unknown automatic semantic policy")
    initial = record["requests"][record["proposal_request_sha256"]]
    payload = json.loads(initial["messages"][-1]["content"])
    ids = [r["utterance_id"] for r in payload["target_utterances"]]
    ctx = RecordingContext(rows,"bilingual",summary["context_max_bytes"])
    positions = {r["id"]:i for i,r in enumerate(ctx.rows)}
    start = positions[ids[0]]
    end = start+len(ids)
    if [r["id"] for r in ctx.rows[start:end]]!=ids:
        raise ValueError("Automatic semantic owner order mismatch")
    settings = report["review_policy"]
    before, after = settings["context_before"], settings["context_after"]
    global_context = ctx.for_targets(start,end)
    terms = record["snapshot"]["discourse_terms"]
    references = source_references(rows,ctx,start,end,terms)
    projection = practical_context.adaptive_plan(ctx,start,end,before,after,global_context,references=references)
    nomination = (interpretation_nomination(rows,ctx,start,end,before,after)
                  if "interpretation" in actual else None)
    budgets = {uid:report["physical_display_budgets"][uid] for uid in ids
               if uid in report.get("physical_display_budgets",{})}
    continuity = continuity_opportunities(rows[start:end],terms)
    if actual != plan_for_batch(projection,nomination,budgets,continuity):
        raise ValueError("Automatic semantic opportunity mismatch")
    advisories = {}
    if nomination:
        if not record.get("interpretation_stages"):
            raise ValueError("Missing automatic interpretation stages")
        view = source_view(rows,start,end,global_context,before=before,after=after,
                           source_language=contract.get("source_language"),hypotheses=2)
        class NoInference:
            def complete(self, **kwargs):
                raise ValueError("Automatic advisory replay cannot acquire inference")
        try:
            advisories, executed = interpret_batch(NoInference(),None,deepcopy(record),view,
                interpretation_config(SemanticProcessingConfig()),conditional_adjudication=True)
            if executed:
                raise ValueError("Unexpected automatic advisory execution")
        except RejectedInterpretationResponse:
            advisories = {}
    for req in record["requests"].values():
        stage = req["stage"]
        if stage not in ("proposal","proposal_recovery","evidence_proposal","evidence_proposal_recovery",
                          "comparison","comparison_recovery"):
            continue
        doc = json.loads(req["messages"][-1]["content"])
        if stage in ("proposal","comparison","comparison_recovery") and CONTEXT_GUARD not in req["messages"][0]["content"]:
            raise ValueError("Missing automatic contextual guidance")
        if stage.startswith("comparison"):
            from nvidia_transcribe.review_execution import comparison_ownership
            _,_,members = comparison_ownership(doc,req["schema"])
            owned = [uid for group in members.values() for uid in group]
        else:
            owned = [r["utterance_id"] for r in doc["target_utterances"]]
        validate_advisory_payload(doc,advisories,owned,enabled=bool(advisories))
    for uid in ids:
        row = rows[positions[uid]]
        if row.get("translation_review_proposal_request_sha256")==record["proposal_request_sha256"]:
            if row.get("translation_review_interpretation")!=advisories.get(uid):
                raise ValueError("Automatic selected advisory mismatch")

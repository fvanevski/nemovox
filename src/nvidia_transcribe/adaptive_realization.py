"""Bounded stage-local source-aware realization candidate.

The qualification caller supplies the exact post-guard ordinary incumbent and
the authenticated proposal checkpoint. This module never changes canonical
source, specialist MT, ordinary receipts or production selected output.
A later activation decision must use the same admitted stage, not a new judge.
"""
from __future__ import annotations

from copy import deepcopy
import json
import re

from nvidia_transcribe import connected_units, source_interpretation
from nvidia_transcribe.recording_context import RecordingContext, digest, source_first_projection
from nvidia_transcribe.review_authority import COMPARISON
from nvidia_transcribe.review_execution import FINDINGS_BINDING, keyed_schema, keyed_decisions
from nvidia_transcribe.semantic_processing import StageInference

SCHEMA = "nemovox-adaptive-realization/v1"
CLASSES = ("roles", "lexical", "identity", "scope")
NOMINATION_GUIDANCE = (
    " Start each reason with exactly one machine-readable prefix "
    "[source-opportunity:none], [source-opportunity:roles], "
    "[source-opportunity:lexical], [source-opportunity:identity], or "
    "[source-opportunity:scope], followed by a space and your normal source-grounded reason. "
    "Nominate a consequential semantic distinction still difficult to realize correctly "
    "from this source and available dialogue: roles for actor/object/referent relations; "
    "lexical for ambiguous senses or corrupted idiom; identity for uncertain names/terms; "
    "scope for polarity, quantity, conditions or connected-clause meaning. Nominate only "
    "where another focused source reading could materially improve this exact English "
    "rendering or preserve supported meaning while avoiding unsupported certainty. "
    "Use none for routine corrections, already adequately expressed meaning, mere stylistic "
    "variation, or distinctions requiring unavailable observations rather than contextual "
    "reasoning. The prefix is advisory, not permission to rewrite source or acquire evidence."
)
_NOMINATION = re.compile(r"^\[source-opportunity:(none|roles|lexical|identity|scope)\] +\S")
POLICY = {"max_owners_per_batch": 1, "max_owners_per_recording": 6,
          "max_supplementary_physical_per_recording": 18,
          "max_supplementary_work_tokens": 300000,
          "max_supplementary_native_wall_s": 180}
PROPOSAL = StageInference("xhigh", 2048, 8192)
COMPARISON_CONTROLS = StageInference("xhigh", 1024, 8192)
INTERPRETATION = StageInference("xhigh", 2048, 8192)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def opportunity(reason):
    """A missing/malformed advisory prefix is a bypass, not a parse failure."""
    if not isinstance(reason, str):
        return None
    match = _NOMINATION.match(reason)
    return match[1] if match and match[1] != "none" else None


def owner_ids(rows, indices):
    return [connected_units.uid(rows[i]) for i in indices]


def _ordinary_complete(row):
    status = row.get("translation_review_status", "")
    return (isinstance(row.get("translated_text"), str) and row["translated_text"].strip()
            and isinstance(row.get("translation_reviewed_text"), str)
            and row.get("translation_review_proposal_request_sha256")
            and (status in ("corrected", "unchanged")
                 or status.startswith("review_rejected_")))


def nominations(rows, selected_ids, *, enabled=True):
    """One frozen chronological nomination per actual ordinary batch, not labels.

    The row reason belongs to the actual positively admitted ordinary proposal.
    A connected owner is indivisible, even if only one member nominates.
    No positive semantic assertion follows from a nomination.
    """
    if not enabled:
        return []
    require(all(connected_units.native(row) for row in rows), "Native source required")
    groups = connected_units.groups(rows)
    result = []
    used_batches = set()
    for group in groups:
        ids = owner_ids(rows, group)
        if not set(ids) <= selected_ids:
            require(not (set(ids) & selected_ids), "Partial owned allocation")
            continue
        chunk = [rows[i] for i in group]
        if not all(_ordinary_complete(r) for r in chunk):
            continue
        # This qualification is text-only. Do not drop already acquired evidence,
        # explicit incompatible policies or a bound caption/source correction.
        if any(r.get(k) for r in chunk for k in (
                "translation_review_evidence", "translation_review_caption_interpretation",
                "source_caption_evidence", "source_semantic_resolution",
                "translation_review_budget_limited", "translation_review_interpretation",
                "translation_review_smoothing", "condensation_applied")):
            continue
        categories = [opportunity(r.get("translation_review_reason")) for r in chunk]
        categories = [c for c in categories if c is not None]
        if not categories:
            continue
        keys = {r.get("translation_review_batch_sha256") for r in chunk}
        refs = {r["translation_review_proposal_request_sha256"] for r in chunk}
        require(len(keys) == len(refs) == 1 and None not in keys,
                "Ordinary allocation receipt mismatch")
        batch = next(iter(keys))
        if batch in used_batches:
            continue
        result.append({"ids": ids, "indices": group, "class": categories[0],
                       "batch_sha256": batch, "proposal_sha256": next(iter(refs)),
                       "source_sha256": digest([connected_units.observation(r) for r in chunk]),
                       "primary_sha256": digest([{"text":r["machine_translated_text"],
                           "receipt":r.get("mt_receipt_sha256"),
                           "connected_candidate":r.get("translation_unit_candidate")} for r in chunk]),
                       "incumbent_sha256": digest([r["translated_text"] for r in chunk])})
        used_batches.add(batch)
        if len(result) >= POLICY["max_owners_per_recording"]:
            break
    return result


def bind_owner(rows, nomination):
    ids = nomination["ids"]
    group = nomination["indices"]
    require(group in connected_units.groups(rows) and owner_ids(rows, group) == ids,
            "Adaptive owner binding mismatch")
    chunk = [rows[i] for i in group]
    require(nomination["source_sha256"] == digest([connected_units.observation(r) for r in chunk])
            and nomination["primary_sha256"] == digest([{"text":r["machine_translated_text"],
                "receipt":r.get("mt_receipt_sha256"),"connected_candidate":r.get("translation_unit_candidate")}
                for r in chunk])
            and nomination["incumbent_sha256"] == digest([r["translated_text"] for r in chunk]),
            "Adaptive source/incumbent changed")
    require(nomination in nominations(rows, set(connected_units.uid(r) for r in rows)),
            "Unqualified nomination")
    return chunk


def proposal_request(rows, nomination, checkpoint):
    """Project the exact ordinary native proposal, preserving source/MT lineage."""
    chunk = bind_owner(rows, nomination)
    targets = set(nomination["ids"])
    matches = []
    for wrapped in checkpoint["records"].values():
        rec = wrapped["record"]
        require(digest(rec) == wrapped["sha256"], "Ordinary record digest mismatch")
        if rec["context_sha256"] != nomination["batch_sha256"]:
            continue
        require(rec["proposal_request_sha256"] == nomination["proposal_sha256"],
                "Ordinary final proposal binding")
        require(set(targets) <= set(rec["entries"] or {}), "Missing ordinary entries")
        for row in chunk:
            item = rec["entries"][connected_units.uid(row)]
            require(item["reason"] == row["translation_review_reason"]
                    and item["corrected_text"].strip() == row["translation_reviewed_text"],
                    "Ordinary proposal/nomination mismatch")
        for ref, req in rec["requests"].items():
            require(digest(req) == ref, "Ordinary request digest mismatch")
            if req["stage"] == "proposal":
                payload = json.loads(req["messages"][-1]["content"])
                if targets <= {x["utterance_id"] for x in payload["target_utterances"]}:
                    matches.append((ref, req))
    require(len(matches) == 1, "Expected one original ordinary proposal")
    ref, req = matches[0]
    messages = deepcopy(req["messages"])
    require(messages[0]["content"].endswith(NOMINATION_GUIDANCE),
            "Ordinary nomination guidance missing")
    messages[0]["content"] = messages[0]["content"][:-len(NOMINATION_GUIDANCE)]
    messages[0]["content"] += (
        " Focus only on the supplied complete owned allocation. Reconstruct supported "
        "meaning without relying on its withheld target primary English. The opportunity "
        "class is an advisory signal, not source evidence. Resolve only distinctions "
        "supported by actual dialogue; otherwise preserve the supported core and natural "
        "uncertainty. Do not invent a more specific interpretation. Return the ordinary "
        "proposal shape for precisely these targets."
    )
    payload = json.loads(messages[-1]["content"])
    require(not any(payload.get(k) for k in ("source_interpretation_advisory",
                    "physical_display_budget", "advisory_scene_observations", "caption_context")),
            "Unsupported ordinary projection/evidence dependency")
    ordinary_targets = payload["target_utterances"]
    chosen = [x for x in ordinary_targets if x["utterance_id"] in targets]
    require([x["utterance_id"] for x in chosen] == nomination["ids"],
            "Projection changes owner order")
    for row, wire in zip(chunk, chosen, strict=True):
        require(wire["source_text"] == row["source_text"], "Source projection mismatch")
    local = payload["context_before"] + ordinary_targets + payload["context_after"]
    first = next(i for i, x in enumerate(local) if x["utterance_id"] == nomination["ids"][0])
    last = first + len(chosen)
    payload["context_before"] = local[max(0, first-5):first]
    payload["context_after"] = local[last:last+4]
    payload["target_utterances"] = chosen
    payload["recording_context"] = source_first_projection(payload["recording_context"], targets)
    payload["source_opportunity_class"] = nomination["class"]
    # No incumbent or answer key supplied to generation. The normal mask-targets
    # projection retains actual neighboring context and connected MT alternatives.
    messages[-1]["content"] = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    schema = deepcopy(req["schema"])
    reviews = schema["properties"]["reviews"]
    reviews["items"]["properties"]["utterance_id"]["enum"] = nomination["ids"]
    reviews["minItems"] = reviews["maxItems"] = len(chosen)
    return messages, schema, ref


def interpretation_request(rows, nomination, language):
    group = nomination["indices"]
    ctx = RecordingContext(rows, "bilingual", 160000).for_targets(group[0], group[-1]+1)
    view = source_interpretation.source_view(
        rows, group[0], group[-1]+1, ctx, before=5, after=4,
        source_language=language, hypotheses=2)
    return view, source_interpretation.stage_messages(view, "interpretation"), \
        source_interpretation.stage_schema(view["owned_keys"], "interpretation")


def compact_advisory(response, view):
    # Reuse the strict native interpretation validator. This invocation owns
    # exactly ONE whole connected allocation; failure never blocks other owners.
    values = source_interpretation._parse(response, view, "interpretation")
    return {uid: {k: values[key][k] for k in ("core", "h1", "h2",
             "material_uncertainty", "incidental_uncertainty")}
            for key, uid in view["owned_keys"].items()}


def _call(client, messages, schema, controls):
    return client.complete(messages=messages, max_tokens=controls.max_tokens,
        temperature=0.0, response_format={"type": "json_schema", "schema": schema},
        **controls.wire(include_retry=False), stop_on_whitespace_loop=True)


def semantic_response(response):
    """Exact application-facing content only, never raw model thought."""
    return {"choices":[{"finish_reason":c.get("finish_reason"),
             "message":{"content":(c.get("message") or {}).get("content")}}
             for c in response.get("choices",[])]}


def replay_attempt(rows, nomination, checkpoint, language, arm, records, expected):
    """Reconstruct the optional stage from actual ordered terminal content.

    No client, endpoint or live dispatch route is available to this replay.
    Only exact previously captured request semantics may consume a response.
    """
    class Replay:
        pos=0
        def complete(self,**kw):
            require(self.pos<len(records),"Missing retained optional terminal")
            record=records[self.pos];self.pos+=1
            require(record["request_sha256"]==digest(kw),"Optional request identity mismatch")
            require(record["response_sha256"]==digest(record["response"]),
                    "Optional response identity mismatch")
            return deepcopy(record["response"])
    client=Replay()
    result=attempt(rows,nomination,checkpoint,language,arm,client)
    require(client.pos==len(records) and result==expected,"Optional replay mismatch")
    return result


def terminal_content(response):
    # Native transport/physical accounting is admitted by the owned client
    # and bounded caller before this semantic check. A normal stop is not
    # application admission; truncated/invalid outputs are safe abstentions.
    choices = response.get("choices")
    return (isinstance(choices, list) and len(choices) == 1
            and choices[0].get("finish_reason") == "stop")


def incumbent_comparison(rows, nomination, candidate, language):
    from nvidia_transcribe.translation_review import _NATIVE_SEMANTIC_POLICY
    chunk = bind_owner(rows, nomination)
    ids = nomination["ids"]
    require(list(candidate) == ids, "Incomplete adaptive candidate")
    key = "adaptive:" + digest(ids)
    aliases, schema = keyed_schema([key])
    alias = next(iter(aliases))
    ctx = RecordingContext(rows, "bilingual", 160000).for_targets(
        nomination["indices"][0], nomination["indices"][-1]+1)
    allocation = [{"utterance_id": uid, "source_text": row["source_text"],
                   "speaker": row.get("speaker_id"), "start": row.get("source_start"),
                   "end": row.get("source_end"),
                   "incumbent_translation": row["translated_text"],
                   "proposed_translation": candidate[uid]}
                  for row, uid in zip(chunk, ids, strict=True)]
    guidance = FINDINGS_BINDING.replace("original for machine_translation",
                                         "original for incumbent_translation")
    require(guidance != FINDINGS_BINDING, "Incumbent binding not replaced")
    payload = {"source_language": language, "recording_context": ctx,
               "ordered_passage": [{"key": alias, "atomic": len(ids) > 1,
                                    "constituents": allocation}]}
    system = ("Adjudicate exact incumbent and supplemental proposal allocations from the complete "
              "source dialogue and surrounding context. The incumbent is the actual guarded ordinary "
              "selection, not necessarily specialist machine translation. Only the incumbent and "
              "the proposed allocation are eligible. Original specialist English in recording_context "
              "is read-only fallible context, not a third candidate. " + _NATIVE_SEMANTIC_POLICY
              + COMPARISON + guidance)
    return [{"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False,
                                                   separators=(",", ":"))}], aliases, schema


def guard_candidate(chunk, ids, candidate):
    from nvidia_transcribe.translation_review import _bad_joined_direction
    require(list(candidate) == ids and all(isinstance(x, str) and x.strip()
                                           for x in candidate.values()), "Candidate owner geometry")
    values = list(candidate.values())
    incumbent = [r["translated_text"] for r in chunk]
    if values == incumbent:
        return "same_incumbent"
    if _bad_joined_direction(" ".join(values)) and not _bad_joined_direction(" ".join(incumbent)):
        return "direction_guard"
    ordinary_proposal = [r["translation_reviewed_text"] for r in chunk]
    primary = [r["machine_translated_text"] for r in chunk]
    # Never re-admit an exact allocation that lost the ordinary material
    # comparison/guards. Other candidates undergo the same findings reducer.
    if values == ordinary_proposal and ordinary_proposal != incumbent:
        return "ordinary_rejected_allocation"
    if values == primary and primary != incumbent:
        return "ordinary_rejected_allocation"
    return None


def attempt(rows, nomination, checkpoint, language, arm, client):
    """One owner, same ordinary incumbent, no extra calls on invalid advisory.

    Returned object is an experimental allocation/receipt, not a mutation of
    production review status, source, MT, discourse ledger or ordinary proof.
    No transport exception is caught here: unknown execution stays fail-closed.
    """
    from nvidia_transcribe.translation_review import _native_proposals
    require(arm in ("B", "C"), "Unknown realization arm")
    chunk = bind_owner(rows, nomination)
    ids = nomination["ids"]
    incumbent = {uid: row["translated_text"] for uid, row in zip(ids, chunk, strict=True)}
    result = {"schema": SCHEMA, "arm": arm, "nomination": deepcopy(nomination),
              "incumbent": incumbent, "candidate": None, "selected": deepcopy(incumbent),
              "status": "preserved_incumbent", "source_truth_accepted": False,
              "stages": []}
    messages, schema, ordinary_ref = proposal_request(rows, nomination, checkpoint)
    result["ordinary_initial_request_sha256"] = ordinary_ref
    if arm == "C":
        view, im, ischema = interpretation_request(rows, nomination, language)
        response = _call(client, im, ischema, INTERPRETATION)
        result["stages"].append({"stage": "interpretation", "request_sha256": digest([im, ischema]),
                                 "response_sha256": digest(semantic_response(response))})
        try:
            advisory = compact_advisory(response, view)
        except (ValueError, TypeError, KeyError, IndexError):
            result["reason"] = "invalid_optional_advisory_withheld"
            return result
        payload = json.loads(messages[-1]["content"])
        payload["source_interpretation_advisory"] = advisory
        messages[-1]["content"] = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        messages[0]["content"] += source_interpretation.ADVISORY_NOTE
        result["advisory"] = advisory
        result["source_view_sha256"] = digest(view)
    response = _call(client, messages, schema, PROPOSAL)
    result["stages"].append({"stage": "realization", "request_sha256": digest([messages, schema]),
                             "response_sha256": digest(semantic_response(response))})
    if not terminal_content(response):
        result["reason"] = "incomplete_optional_proposal"
        return result
    try:
        entries = _native_proposals(response,
                    [{"utterance_id": uid, "machine_translation": row["machine_translated_text"]}
                     for uid, row in zip(ids, chunk, strict=True)],
                    require_advisory=True, allow_evidence=False)
        candidate = {uid: entries[uid]["corrected_text"].strip() for uid in ids}
    except (ValueError, TypeError, KeyError, IndexError):
        result["reason"] = "invalid_optional_proposal"
        return result
    result["candidate"] = candidate
    blocked = guard_candidate(chunk, ids, candidate)
    if blocked:
        result["reason"] = blocked
        return result
    cm, aliases, cschema = incumbent_comparison(rows, nomination, candidate, language)
    response = _call(client, cm, cschema, COMPARISON_CONTROLS)
    result["stages"].append({"stage": "incumbent_comparison", "request_sha256": digest([cm, cschema]),
                             "response_sha256": digest(semantic_response(response))})
    try:
        decision, = keyed_decisions(response, aliases, schema=cschema).values()
    except (ValueError, TypeError, KeyError, IndexError):
        result["reason"] = "invalid_optional_comparison"
        return result
    result["decision"] = decision
    if decision["choice"] == "proposal":
        result["selected"] = candidate
        result["status"] = "selected_candidate"
    else:
        result["reason"] = "ordinary_findings_preserve_incumbent"
    return result

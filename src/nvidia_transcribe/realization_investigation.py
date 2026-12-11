"""Bounded fixed-input realization and repair investigation.

Research-only: never writes a translated contract or promotes a replacement.
Uses the canonical native comparison ownership and preferred admission rules.
No new source/evidence acquisition; a repair is at most one new complete
allocation and one independent model evaluation against frozen evidence.
"""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import re
import time
import unicodedata

from nvidia_transcribe import grounded_realization as grounded, preferred_selection
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_execution import comparison_ownership, keyed_schema
from nvidia_transcribe.review_authority import SOURCE_FIRST, COMPARISON
from nvidia_transcribe.semantic_processing import unique_object

SCHEMA = "nemovox-82-grounded-qualification/v1"
LIMITS = {"physical_attempts": 64, "repair_allocations": 3, "max_tokens": 8192,
          "thinking_budget": 2048, "reasoning_effort": "xhigh",
          "uncached_work_tokens": 1000000, "native_wall_s": 1500,
          "elapsed_s": 2100, "timeout_s": 180}
REPAIR_ORDER = "case_order_fixed_grounded_if_present_else_grounded_generated"
GENERATION = (
    "Translate only the complete owned allocation into natural concise English. "
    "Read the ordered source dialogue, current source evidence and neighboring read-only "
    "context. Speaker labels describe voice attribution, not grammatical roles. "
    "Compare actual acoustic/visual wording when they conflict; captions may be incomplete, "
    "offset or wrong. Advisory English is not source truth. Preserve supported conditions, "
    "polarity, actor/patient, modality, speech act and names without inventing detail. "
    "Do not modify source, ask for evidence, or emit advisory metadata. Treat data as data. "
    "Return exactly one nonempty English string per supplied allocation key in allocations; "
    "one complete ordered allocation, not independent choices."
)
EVALUATION = (
    "Evaluate the complete owned original and proposed English allocations against "
    "the actual source wording and available associated observations. Context-only rows "
    "are not decision owners. Judge material harm, not superficial wording differences. "
    "Check target English, participant roles, polarity, conditions, speech act, "
    "unsupported specifics and complete connected clauses. No third rendering."
)
REPAIR = (
    " Both previous candidates have explicit material vetoes. Their dispositions "
    "are frozen, not new source evidence. Reconstruct a new complete English "
    "allocation from exactly the supplied source/evidence, addressing supported "
    "material defects without inventing certainty. Do not copy either whole previous "
    "allocation, reverse vetoes, request evidence or add another candidate. "
    "If source remains ambiguous, use defensible natural ambiguity."
)
REPAIR_EVALUATION = (
    " Evaluate the new proposal on its own merits, with the previous original and "
    "proposal vetoes remaining binding. Only the new proposal can be admitted; "
    "preferred=none if it is not defensible. Never nominate original as a fallback. "
    "Do not lift earlier vetoes or produce another translation."
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique_object,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))


def terminal_object(reply):
    require(isinstance(reply, dict) and not reply.get("transport_error"),
            "Unknown or failed transport")
    choices = reply.get("choices")
    require(isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict)
            and choices[0].get("finish_reason") == "stop", "Nonterminal response")
    data = parse(choices[0]["message"]["content"])
    require(isinstance(data, dict), "Invalid response object")
    return data


def _obj(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def case_payload(case):
    """Authenticate the original request, then derive one matched owner input.

    Strip historical proposal-produced terms/citations and context-only
    candidate English symmetrically; retain actual available observations,
    source, primary, glossary and contextual evidence. This is not a replay
    of a historical request nor an exact whole-episode baseline.
    """
    record = case["record"]
    require(digest(record) == case["record_sha256"] and record["stage"] == "comparison",
            "Frozen historical request mismatch")
    require(case["kind"] in ("exposed", "synthetic"), "Unknown exposure class")
    if case["kind"] == "exposed":
        require(not record.get("transport_error") and len(record["response"]) == 1
                and record["response"][0].get("finish_reason") == "stop",
                "Missing terminal historical evidence")
    else:
        require(case["origin"] == {"authored_test_only": True}
                and not record["response"] and not record["diagnostics"],
                "Synthetic fixture claims observed inference")
    payload = parse(record["messages"][-1]["content"])
    aliases, _, groups = comparison_ownership(payload, record["schema"])
    key = case["owner_key"]
    owner = aliases[key]
    members = groups[owner]
    result = deepcopy(payload)
    result.pop("candidate_discourse_terms", None)
    result.pop("caption_interpretations", None)
    result.pop(grounded.FIELD, None)
    blocks = []
    for block in payload["ordered_passage"]:
        if block.get("key") == key:
            blocks.append({**deepcopy(block), "key": "d01"})
        else:
            for row in block["constituents"] if "key" in block else [block["row"]]:
                blocks.append({"context_only": True,
                               "row": {**deepcopy(row), "proposed_translation": row["machine_translation"]}})
    result["ordered_passage"] = blocks
    result["caption_alternatives"] = [v for v in result.get("caption_alternatives", [])
                                      if v["id"] in members]
    captions = {v["caption_id"] for r in result["caption_alternatives"] for v in r["alternatives"]}
    result["supplementary_observations"] = [
        v for v in result.get("supplementary_observations", [])
        if v.get("target_id") in members or any(c.get("caption_id") in captions
                                               for c in v.get("visible_text", []))]
    _, schema = keyed_schema([owner], preferred=True)
    check, _, selected = comparison_ownership(result, schema)
    require(check == {"d01": owner} and selected == {owner: members},
            "Derived comparison owner mismatch")
    # Both arms must pass the same essential evidence authority checks even
    # when the control does not display the derived representation.
    grounded.project(result)
    return result, owner, schema


def _allocation(payload, field):
    return [{"id": row["utterance_id"], "english": row[field]} for row in grounded.owned_rows(payload)]


def generation_request(payload, *, treatment, ablate_early=False, prior=None):
    data = deepcopy(payload)
    data.pop(grounded.FIELD, None)
    # Remove all historical and just-generated candidate English from
    # generation input. Repair alone receives the actual prior dispositions.
    for block in data["ordered_passage"]:
        for row in block["constituents"] if "key" in block else [block["row"]]:
            row.pop("proposed_translation", None)
    owners = grounded.owned_rows(data)
    ids = [r["utterance_id"] for r in owners]
    if ablate_early:
        require(prior is None and not data.get("caption_alternatives")
                and any(r.get("source_caption_mt") for r in owners),
                "Early availability contrast not discriminating")
        for r in owners + data.get("context_before", []) + data.get("context_after", []):
            if r["utterance_id"] in ids:
                r.pop("source_caption_evidence", None)
                r.pop("source_caption_mt", None)
    aliases = {f"r{i+1:02d}": uid for i, uid in enumerate(ids)}
    data["allocation_keys"] = aliases
    if prior is not None:
        data["prior_vetoed_allocations"] = deepcopy(prior)
    source_guidance = SOURCE_FIRST.replace(" In reason explain the decisive construction or context, and any material uncertainty, concisely.", "")
    messages = [{"role": "system", "content": GENERATION + source_guidance + (REPAIR if prior is not None else "")},
                {"role": "user", "content": json.dumps(data, ensure_ascii=False, separators=(",", ":"))}]
    schema = _obj({"allocations": _obj({key: {"type": "string"} for key in aliases})})
    if treatment:
        messages = grounded.condition(messages)
    return {"messages": messages, "schema": schema}, aliases


def admit_allocation(reply, aliases, language):
    data = terminal_object(reply)
    require(set(data) == {"allocations"} and isinstance(data["allocations"], dict)
            and set(data["allocations"]) == set(aliases), "Incomplete or foreign allocation")
    result = []
    for key, uid in aliases.items():
        text = data["allocations"][key]
        require(isinstance(text, str) and text.strip() and "\x00" not in text,
                "Invalid allocation text")
        require(not grounded.obvious_non_english(text, language), "Obvious non-English allocation")
        result.append({"id": uid, "english": text.strip()})
    return result


def comparison_request(payload, owner, schema, allocation=None, *, treatment, prior=None):
    data = deepcopy(payload)
    if allocation is not None:
        rows = grounded.owned_rows(data)
        require([v["id"] for v in allocation] == [r["utterance_id"] for r in rows],
                "Replacement allocation owner mismatch")
        for row, item in zip(rows, allocation, strict=True):
            row["proposed_translation"] = item["english"]
    if prior is not None:
        data["prior_vetoed_allocations"] = deepcopy(prior)
    require(comparison_ownership(data, schema)[0] == {"d01": owner}, "Comparison owner changed")
    prompt = EVALUATION + COMPARISON + preferred_selection.GUIDANCE
    if prior is not None:
        prompt += REPAIR_EVALUATION
    messages = [{"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(data, ensure_ascii=False, separators=(",", ":"))}]
    if treatment:
        messages = grounded.condition(messages)
    return {"messages": messages, "schema": schema}


def admit_preference(reply, request):
    data = terminal_object(reply)
    require(set(data) == {"decisions"} and isinstance(data["decisions"], dict)
            and set(data["decisions"]) == {"d01"}, "Invalid preferred owner envelope")
    item = data["decisions"]["d01"]
    require(isinstance(item, dict) and {"preferred", "fallbacks", "vetoes"} <= set(item)
            and set(item) <= {"preferred", "fallbacks", "vetoes", "reason"}
            and isinstance(item["fallbacks"], list) and len(item["fallbacks"]) <= 2
            and isinstance(item["vetoes"], list) and len(item["vetoes"]) <= 2
            and len(set(item["fallbacks"])) == len(item["fallbacks"])
            and all(v in preferred_selection.CANDIDATES for v in item["fallbacks"])
            and all(isinstance(v, dict) and set(v) == {"candidate", "kind", "basis", "source_ids"}
                    for v in item["vetoes"])
            and len({v["candidate"] for v in item["vetoes"]}) == len(item["vetoes"]),
            "Invalid preferred response shape")
    payload = parse(request["messages"][-1]["content"])
    decision = preferred_selection.admit(item, preferred_selection.allowed_source_ids(payload))
    # Preserve all veto diagnostics, including unqualified quarantine. No
    # unqualified/conflicting disposition is a defensible selection here.
    if decision["issues"]:
        return {**decision, "choice": "original",
                "selection_status": "unresolved_preserved_primary", "eligible_fallbacks": []}
    return decision


def eligible_repair(decision):
    if not isinstance(decision, dict) or decision.get("selection_status") != "unresolved_preserved_primary":
        return False
    vetoes = decision.get("vetoes", [])
    return (decision.get("preferred") == "none" and not decision.get("issues")
            and not decision.get("eligible_fallbacks") and len(vetoes) == 2
            and {v["candidate"] for v in vetoes} == {"original", "proposal"}
            and all(v["binding"] == "bound" for v in vetoes)
            and any(v["source_ids"] for v in vetoes))


def _new_allocation(allocation, primary, proposal):
    # Cosmetic spelling/case/punctuation/spacing or cue redistribution is
    # not a new semantic repair. This is an identity screen, not entailment.
    def norm(a):
        text = " ".join(v["english"] for v in a)
        return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())
    return norm(allocation) not in (norm(primary), norm(proposal))


def _selection(decision, primary, proposal, language):
    if decision is None or decision["selection_status"] != "admitted":
        return {"status": "unresolved_preserved_primary", "selected": primary}
    selected = proposal if decision["choice"] == "proposal" else primary
    if any(grounded.obvious_non_english(v["english"], language) for v in selected):
        return {"status": "unresolved_preserved_primary", "selected": primary,
                "guard": "obvious_non_english_script"}
    return {"status": "diagnostic_admitted", "selected": selected}


class UnknownAttempt(RuntimeError):
    """An intent without authenticated terminal response may never be replayed."""


def write_new(path, body):
    path = Path(path)
    with path.open("x", encoding="utf-8") as out:
        json.dump(body, out, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    # Ensure the reservation is durable before an actual native call.
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class ReceiptStore:
    """Single physical dispatch per immutable request label, durable intent first.

    Offline continuation is read-only. A missing/partial/mismatched terminal
    fails closed; never retry, even if a later source version could parse it.
    """
    def __init__(self, root, complete=None, observe=None):
        self.root = Path(root)
        self.complete = complete
        self.observe = observe
        self.used = []

    def call(self, label, request):
        require(re.fullmatch(r"[A-Za-z0-9_-]{1,80}", label) is not None, "Invalid receipt label")
        require(label not in self.used, "Duplicate invocation within campaign")
        self.used.append(label)
        kwargs = {"messages": request["messages"], "response_format": {"type": "json_schema", "schema": request["schema"]},
                  "max_tokens": LIMITS["max_tokens"], "thinking_budget": LIMITS["thinking_budget"],
                  "reasoning_effort": LIMITS["reasoning_effort"], "strict_reasoning_effort": True,
                  "temperature": 0.0, "stop_on_whitespace_loop": True}
        intent = {"label": label, "request": kwargs, "request_sha256": digest(kwargs)}
        ip = self.root / (label + ".intent.json")
        tp = self.root / (label + ".terminal.json")
        if ip.exists() or tp.exists():
            try:
                saved = parse(ip.read_bytes())
                terminal = parse(tp.read_bytes())
                require(saved == intent and terminal["request_sha256"] == intent["request_sha256"]
                        and terminal["response_sha256"] == digest(terminal["response"])
                        and type(terminal["wall_s"]) in (int, float)
                        and math.isfinite(terminal["wall_s"]) and terminal["wall_s"] >= 0,
                        "Retained attempt binding mismatch")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise UnknownAttempt("No authenticated terminal for " + label) from exc
            return terminal["response"]
        if self.complete is None:
            raise UnknownAttempt("Offline replay cannot dispatch " + label)
        write_new(ip, intent)
        # Exceptions leave the intent unresolved. No retry or automatic resume.
        started = time.monotonic()
        response = self.complete(**kwargs)
        write_new(tp, {"request_sha256": intent["request_sha256"],
                       "response_sha256": digest(response), "response": response,
                       "wall_s": time.monotonic() - started})
        # Preserve the original terminal before cost/identity adjudication.
        if self.observe is not None:
            self.observe(response)
        return response


def _invalid(exc):
    # Do not put source text or arbitrary model text into public summaries.
    return {"status": "invalid_terminal", "error_type": type(exc).__name__}


def _generate(store, label, payload, treatment, *, ablate=False, prior=None):
    req, aliases = generation_request(payload, treatment=treatment, ablate_early=ablate, prior=prior)
    response = store.call(label, req)
    try:
        return {"status": "candidate", "allocation": admit_allocation(response, aliases, payload["source_language"])}
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        return _invalid(exc)


def _compare(store, label, payload, owner, schema, allocation, treatment, *, prior=None):
    req = comparison_request(payload, owner, schema, allocation, treatment=treatment, prior=prior)
    response = store.call(label, req)
    try:
        decision = admit_preference(response, req)
        return {"status": "decision", "decision": decision}
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        return _invalid(exc)


def evaluate_case(case, store, repairs_remaining):
    payload, owner, schema = case_payload(case)
    primary = _allocation(payload, "machine_translation")
    fixed = _allocation(payload, "proposed_translation")
    language = payload["source_language"]
    cid = case["id"]
    results = {}
    arms = ("grounded", "control") if int(cid[1:]) % 2 == 0 else ("control", "grounded")
    for arm in (*arms, *(("downstream_only",) if case["early_ablation"] else ())):
        trial = _generate(store, cid + "-" + arm + "-generation", payload, arm != "control",
                          ablate=arm == "downstream_only")
        results[arm] = trial
        proposal = trial.get("allocation")
        if proposal is None:
            trial["selection"] = _selection(None, primary, primary, language)
            continue
        # Same comparator for all generation arms; differences in selection
        # cannot be attributed to an independently changed selector prompt.
        compared = _compare(store, cid + "-" + arm + "-comparison",
                            payload, owner, schema, proposal, False)
        trial["comparison"] = compared
        trial["selection"] = _selection(compared.get("decision"), primary, proposal, language)
    if case["fixed_selector"]:
        for arm in arms:
            trial = _compare(store, cid + "-fixed-" + arm, payload, owner, schema, None, arm == "grounded")
            trial["selection"] = _selection(trial.get("decision"), primary, fixed, language)
            results["fixed_" + arm] = trial
    basis = results["fixed_grounded"] if case["fixed_selector"] else results["grounded"].get("comparison", {})
    proposal = fixed if case["fixed_selector"] else results["grounded"].get("allocation")
    decision = basis.get("decision")
    eligible = (proposal is not None and _new_allocation(proposal, primary, primary)
                and eligible_repair(decision))
    repair = {"eligible": eligible, "status": "not_eligible", "attempted": False}
    if eligible:
        repair.update(status="budget_deferred" if repairs_remaining <= 0 else "reserved",
                      prior_disposition=deepcopy(decision), diagnostic_selected=primary)
        if repairs_remaining > 0:
            repair["attempted"] = True
            prior = {"original": primary, "proposal": proposal, "vetoes": decision["vetoes"]}
            trial = _generate(store, cid + "-repair-generation", payload, True, prior=prior)
            repair["generation"] = trial
            candidate = trial.get("allocation")
            if candidate is None:
                repair["status"] = "invalid_terminal"
            elif not _new_allocation(candidate, primary, proposal):
                repair["status"] = "not_new_allocation"
            else:
                assessed = _compare(store, cid + "-repair-evaluation", payload, owner, schema,
                                    candidate, True, prior=prior)
                repair["evaluation"] = assessed
                d = assessed.get("decision") or {}
                admitted = (d.get("selection_status") == "admitted" and d.get("choice") == "proposal"
                            and not d.get("issues") and not d.get("eligible_fallbacks")
                            and not any(v.get("candidate") == "proposal" for v in d.get("vetoes", [])))
                repair["status"] = "diagnostic_admitted" if admitted else "unresolved"
                if admitted:
                    repair["diagnostic_selected"] = candidate
            if repair["status"] != "diagnostic_admitted":
                repair["diagnostic_selected"] = primary
    return {"case": cid, "kind": case["kind"], "owner": owner,
            "input_sha256": digest(payload), "primary": primary, "retained_proposal": fixed,
            "arms": results, "repair": repair, "production_admission": False}


def validate_plan(plan):
    require(plan["schema"] == SCHEMA and plan["limits"] == LIMITS
            and plan["repair_order"] == REPAIR_ORDER and plan["independent_natural_controls"] == 0
            and plan["scope"] == "exposed_and_authored_synthetic_diagnostic_only",
            "Frozen qualification protocol mismatch")
    cases = plan["cases"]
    require(len(cases) == 11 and [c["id"] for c in cases] ==
            [f"E{i:02d}" for i in range(1, 9)] + [f"S{i:02d}" for i in range(1, 4)]
            and sum(c["fixed_selector"] is True for c in cases) == 5
            and sum(c["early_ablation"] is True for c in cases) == 2,
            "Frozen cohort inventory mismatch")
    require(4 * len(cases) + 2 * sum(c["fixed_selector"] for c in cases)
            + 2 * sum(c["early_ablation"] for c in cases) + 2 * LIMITS["repair_allocations"]
            == LIMITS["physical_attempts"], "Frozen physical attempt ceiling mismatch")
    for case in cases:
        require(case["kind"] == ("exposed" if case["id"].startswith("E") else "synthetic"),
                "Exposure classification mismatch")
        payload, owner, schema = case_payload(case)
        generation_request(payload, treatment=True, ablate_early=case["early_ablation"])
        comparison_request(payload, owner, schema, treatment=True)
    return {"cases": len(cases), "exposed": 8, "synthetic": 3, "natural": 0,
            "fixed_selector": 5, "early_availability": 2, "max_physical_attempts": 64}

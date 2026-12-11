"""Issue 82 final controlled evidence experiment; never production admission.

The only inputs are authored injection fixtures. Fixture frame/crop/receipt
hashes identify authored records, not real media or actual observations.
Reuse the existing native owner/allocation validator and journalled campaign.
No oracle, scoring answers or hidden truth may enter a model request.
"""
from copy import deepcopy
import hashlib
import json

from nvidia_transcribe import grounded_realization as g, preferred_selection as p
from nvidia_transcribe import realization_investigation as t
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_execution import comparison_ownership, keyed_schema
from nvidia_transcribe.review_authority import COMPARISON

SCHEMA = "nemovox-82-controlled-qualification/v1"
SCOPE = "authored_injected_observation_diagnostic_only"
ORIGIN = "authored_test_only_no_native_observations"
IDS = [f"C{i:02d}" for i in range(1, 13)]
FIXED = {"C01", "C03", "C05", "C07", "C09", "C11"}
MASKED = {"C01", "C02", "C03", "C04"}
STATES = ("defensible", "materially_defective", "evidence_unresolved")
AUTHORITY = (
    " INTERPRETIVE AUTHORITY: The canonical transcript and its English are "
    "fallible inputs, not mandatory conclusions. Lack of permission to change "
    "the transcript does not prohibit a defensible localized English interpretation. "
    "Judge each consequential relation against the actual evidence and its scope: "
    "what a literal establishes, what acoustics establish, and what remains open. "
    "A derived advisory translation is not another source observation. Repeated "
    "inspection of the same frame is not independent corroboration; different frames "
    "can show persistence without independently confirming speech. A partial literal "
    "can establish an action or condition while leaving actor or consequence unknown. "
    "Preserve complete connected clauses, avoid unsupported specifics, and use "
    "natural ambiguity if material uncertainty remains. Do not change the source."
)
ADEQUACY = (
    " Assess each complete candidate independently against the supplied source "
    "and evidence. For each report defensible, materially_defective, or evidence_unresolved. "
    "Defensible means a natural English allocation with supported material meaning; "
    "it need not be literal or uniquely correct. Materially_defective requires "
    "an established consequential contradiction, unjustified specificity, continuity "
    "defect or malformed allocation. Evidence_unresolved means evidence is insufficient "
    "to determine material adequacy; do not turn mere uncertainty into a veto. "
    "Put the concise basis and actual source-bearing occurrence IDs in each candidate "
    "assessment; no top-level reason. Only material defects go in defects, with kind, "
    "basis and source IDs. No invented citations. "
    "After all candidates are classified, prefer one defensible candidate if any, "
    "otherwise none. Adequate alternatives are not defects merely because another is "
    "more fluent. Atomic allocations are indivisible. No third translation."
)
TARGETED = (
    " REPAIR CONDITIONING: Prior alternatives and their actual assessments are "
    "diagnostic history, not source evidence. Produce a new complete allocation "
    "using the same source/evidence. Correct supported consequential defects, "
    "do not copy a previously defective allocation or invent omitted facts. "
    "Do not overturn previous vetoes; keep unresolved relations explicit."
)


def require(ok, why):
    t.require(ok, why)


def _exact(obj, keys, why):
    require(isinstance(obj, dict) and set(obj) == set(keys), why)


def _owner(payload):
    rows = g.owned_rows(payload)
    ids = [r["utterance_id"] for r in rows]
    owner = ("passage:" + hashlib.sha256(json.dumps(ids).encode()).hexdigest()
             if len(ids) > 1 else ids[0])
    _, schema = keyed_schema([owner], preferred=True)
    aliases, _, members = comparison_ownership(payload, schema)
    require(aliases == {"d01": owner} and members == {owner: ids},
            "Fixture comparison ownership mismatch")
    return owner, schema


def _late(payload):
    """Check this deliberately narrow authored late-observation shape."""
    rows = {r["utterance_id"]: r for r in g.owned_rows(payload)}
    found = {}
    for obs in payload["supplementary_observations"]:
        _exact(obs, ("target_id", "request", "status", "kind", "frames", "observations",
                     "visible_text", "focus", "caption_absent_frame_ids",
                     "independently_confirmed", "visual_stream", "observation_sha256"),
               "Unexpected synthetic observation fields")
        uid = obs["target_id"]
        require(uid in rows and obs["status"] == "observed" and obs["kind"] == "visual"
                and not obs["observations"] and not obs["caption_absent_frame_ids"]
                and obs["independently_confirmed"] is False
                and obs["focus"] == "caption"
                and obs["request"] == {"kind": "visual", "reference_id": uid,
                    "question": "Read the source-language dialogue caption.", "focus": "caption"}
                and obs["visual_stream"] == {"selector": "0:V:0", "container_index": 0}
                and obs["observation_sha256"] == digest({k: v for k, v in obs.items()
                                                          if k != "observation_sha256"}),
                "Invalid authored visual receipt")
        frames = {f["id"]: f for f in obs["frames"]}
        require(len(frames) == len(obs["frames"]) == 1, "Unexpected fixture frame inventory")
        for frame in frames.values():
            _exact(frame, ("id", "requested_seek_s", "sha256"), "Unexpected frame fields")
            require(g._sha(frame["sha256"]) and type(frame["requested_seek_s"]) in (int, float)
                    and rows[uid]["start"] <= frame["requested_seek_s"] <= rows[uid]["end"],
                    "Invalid fixture frame reference")
        require(len(obs["visible_text"]) == 1, "Unexpected fixture caption inventory")
        for cap in obs["visible_text"]:
            _exact(cap, ("caption_id", "literal_text", "text_kind", "language",
                         "source_language_match", "frame_ids", "frame_sha256",
                         "related_occurrence_ids", "reference_occurrence_id",
                         "association_basis", "uncertainty", "independently_confirmed"),
                   "Unexpected synthetic caption fields")
            require(cap["caption_id"] not in found and cap["related_occurrence_ids"] == [uid]
                    and cap["reference_occurrence_id"] == uid
                    and cap["text_kind"] == "dialogue_caption"
                    and cap["language"] == payload["source_language"]
                    and cap["source_language_match"] is True
                    and cap["association_basis"] == "requested_seek_intersects_observed_event"
                    and cap["independently_confirmed"] is False
                    and len(cap["frame_ids"]) == 1 and set(cap["frame_ids"]) == set(frames)
                    and cap["frame_sha256"] == [frames[x]["sha256"] for x in cap["frame_ids"]],
                    "Unbound authored caption")
            found[cap["caption_id"]] = (uid, obs, cap, frames)
    references = [(entry["id"], alt["caption_id"]) for entry in payload["caption_alternatives"]
                  for alt in entry["alternatives"]]
    require(len(references) == len(found) and set(references) ==
            {(uid, cid) for cid, (uid, _, _, _) in found.items()}, "Caption inventory mismatch")
    return found


def compact(payload):
    """Replace raw duplicate fields on the controlled fixture domain only.

    Keep each distinct lexical literal once per owner; observation bindings
    remain distinct and frame identities are grouped, never counted as votes.
    Retain derived MT and acoustic readings separately. Original immutable
    fixtures and raw control requests remain in the private evidence archive.
    """
    require(payload.get("fixture_origin") == ORIGIN, "Research fixture only")
    # Existing early/late lexical and ownership checks remain mandatory.
    projected = g.project(payload)
    late = _late(payload)
    out = deepcopy(payload)
    owned = {r["utterance_id"]: r for r in g.owned_rows(out)}
    groups = []
    for record in projected:
        uid = record["id"]
        row = owned[uid]
        evidence = row.pop("source_caption_evidence", None)
        mt = row.pop("source_caption_mt", [])
        if evidence is not None:
            _exact(evidence, ("schema", "owner", "source_text_sha256", "interval",
                             "speaker", "alternatives", "deferred_alternatives", "sha256"),
                   "Unexpected early evidence fields")
            require(evidence["deferred_alternatives"] == 0 and len(evidence["alternatives"]) == 1,
                    "Unexpected early fixture alternative inventory")
            for alt in evidence["alternatives"]:
                _exact(alt, ("candidate_id", "literal", "points", "acoustic_observations",
                             "status", "source_truth_accepted"), "Unexpected early alternative fields")
                for point in alt["points"]:
                    _exact(point, ("literal", "seek_s", "frame_sha256", "caption_id",
                                   "observation_sha256"), "Unexpected early point fields")
                for acoustic in alt["acoustic_observations"]:
                    _exact(acoustic, ("case_id", "crop_sha256", "moss", "independent"),
                           "Unexpected acoustic fields")
                    require(g._sha(acoustic["crop_sha256"]), "Unbound acoustic fixture")
                    for reading in acoustic["moss"] + acoustic["independent"]:
                        _exact(reading, ("id", "source_text", "source_start", "source_end"),
                               "Unexpected reading fields")
                        require(reading["source_start"] == row["start"]
                                and reading["source_end"] == row["end"]
                                and isinstance(reading["source_text"], str)
                                and reading["source_text"].strip(), "Acoustic fixture owner mismatch")
        literals = {}
        acoustic_by_digest = {}
        for alt in record["alternatives"]:
            literal = alt["literal"]
            item = literals.setdefault(literal, {"literal": literal, "bindings": [],
                                                 "frames": {}, "advisory_mt": [],
                                                 "acoustic_case_ids": []})
            if alt["kind"] == "owner_bound_visual_literal":
                item["bindings"].append({"candidate_id": alt["id"],
                    "evidence_sha256": alt["evidence_sha256"],
                    "status": "advisory_literal_not_complete_occurrence",
                    "source_truth_accepted": False})
                for point in alt["frame_references"]:
                    item["frames"].setdefault(point["frame_sha256"], []).append(
                        {"caption_id": point["caption_id"], "observation_sha256": point["observation_sha256"],
                         "seek_s": point["seek_s"], "binding": "early_owner_bound"})
                for ac in alt["acoustic_observations"]:
                    require(not any(other["case_id"] == ac["case_id"] and other != ac
                                    for other in acoustic_by_digest.values()),
                            "Conflicting acoustic fixture case binding")
                    acoustic_by_digest[digest(ac)] = ac
                    if ac["case_id"] not in item["acoustic_case_ids"]:
                        item["acoustic_case_ids"].append(ac["case_id"])
                for tr in mt:
                    if tr["candidate_id"] == alt["id"]:
                        _exact(tr, ("schema", "owner", "source_evidence_sha256", "candidate_id",
                                    "literal", "id", "english", "state", "mt_receipt_sha256"),
                               "Unexpected advisory MT fields")
                        item["advisory_mt"].append({k: tr[k] for k in
                            ("id", "candidate_id", "english", "state", "mt_receipt_sha256")})
            else:
                lid, obs, cap, frames = late[alt["id"]]
                require(lid == uid, "Foreign late owner")
                item["bindings"].append({"caption_id": alt["id"], "uncertainty": cap["uncertainty"],
                    "text_kind": cap["text_kind"], "language": cap["language"],
                    "source_language_match": cap["source_language_match"],
                    "association_basis": cap["association_basis"], "independently_confirmed": False})
                for fid in cap["frame_ids"]:
                    f = frames[fid]
                    item["frames"].setdefault(f["sha256"], []).append(
                        {"caption_id": alt["id"], "observation_sha256": obs["observation_sha256"],
                         "seek_s": f["requested_seek_s"], "binding": "downstream_associated",
                         "frame_id": fid})
        groups.append({"owner": uid, "visual_literals": list(literals.values()),
                       "acoustic_observations": list(acoustic_by_digest.values())})
    out.pop("caption_alternatives")
    out.pop("supplementary_observations")
    out["evidence_by_owner"] = groups
    return out


def _facts(payload):
    """Compare semantic axes across authored pairs, not generated ID digests."""
    c = compact(payload)
    groups = c.pop("evidence_by_owner")
    return {"source_context_candidates": c,
            "literals": [(x["owner"], [v["literal"] for v in x["visual_literals"]]) for x in groups],
            "derived_english": [(x["owner"], [v["english"] for z in x["visual_literals"]
                                 for v in z["advisory_mt"]]) for x in groups],
            "acoustic": [(x["owner"], x["acoustic_observations"]) for x in groups],
            "frame_geometry": [(x["owner"], [(len(z["frames"]),
                sorted(len(y) for y in z["frames"].values())) for z in x["visual_literals"]]) for x in groups]}


def _request(system, payload, schema):
    return {"messages": [{"role": "system", "content": system},
                         {"role": "user", "content": json.dumps(payload, ensure_ascii=False,
                                                               separators=(",", ":"))}],
            "schema": schema}


def generation(payload, arm, prior=None):
    require(arm in ("A", "B", "C", "mask", "fresh", "targeted")
            and (prior is not None) == (arm == "targeted"), "Invalid generation arm")
    view = payload if arm == "A" else compact(payload)
    request, aliases = t.generation_request(view, treatment=False)
    data = t.parse(request["messages"][-1]["content"])
    system = request["messages"][0]["content"]
    if arm in ("C", "mask", "fresh", "targeted"):
        system += AUTHORITY
    if arm in ("mask", "fresh", "targeted"):
        for row in g.owned_rows(data):
            row.pop("machine_translation")
        # Frozen fixtures have no target duplicates, joint MT, or recording-context
        # copy; this is the target-only masking intervention on this domain.
    if arm == "targeted":
        system += TARGETED
        data["prior_defective_allocations"] = deepcopy(prior)
    return _request(system, data, request["schema"]), aliases


def _enum(values):
    return {"type": "string", "enum": list(values)}


def adequacy_schema(names):
    refs = {"type": "array", "items": {"type": "string"}, "maxItems": 8}
    defect = t._obj({"kind": _enum(p.VETO_KINDS), "basis": {"type": "string"}, "source_ids": refs})
    value = t._obj({"state": _enum(STATES), "basis": {"type": "string"}, "source_ids": refs,
                    "defects": {"type": "array", "items": defect, "maxItems": 4}})
    return t._obj({"candidates": t._obj({name: value for name in names}),
                   "preferred": _enum((*names, "none"))})


def adequacy_request(payload, allocation=None):
    if allocation is None:
        # Exactly the same raw comparison payload as the existing preference control.
        return _request(t.EVALUATION + COMPARISON + ADEQUACY, payload,
                        adequacy_schema(("original", "proposal")))
    data = compact(payload)
    rows = g.owned_rows(data)
    require([v["id"] for v in allocation] == [r["utterance_id"] for r in rows],
            "Repair evaluation owner mismatch")
    for row in rows:
        row.pop("machine_translation")
        row.pop("proposed_translation")
    data["candidate_allocations"] = {"replacement": deepcopy(allocation)}
    return _request("Evaluate the supplied replacement English alone against source/evidence. "
                    "Do not invent another translation." + AUTHORITY + ADEQUACY,
                    data, adequacy_schema(("replacement",)))


def admit_adequacy(reply, request):
    result = t.terminal_object(reply)
    _exact(result, ("candidates", "preferred"), "Invalid adequacy envelope")
    names = request["schema"]["properties"]["candidates"]["required"]
    _exact(result["candidates"], names, "Missing or foreign candidate assessment")
    refs = set(p.allowed_source_ids(t.parse(request["messages"][-1]["content"])))
    def valid_refs(values):
        return (isinstance(values, list) and len(values) <= 8 and
                all(isinstance(v, str) and v in refs for v in values)
                and len(set(values)) == len(values))
    def nonempty(value):
        return isinstance(value, str) and bool(value.strip())
    for item in result["candidates"].values():
        _exact(item, ("state", "basis", "source_ids", "defects"), "Invalid candidate state")
        require(item["state"] in STATES and nonempty(item["basis"]) and valid_refs(item["source_ids"])
                and isinstance(item["defects"], list) and len(item["defects"]) <= 4
                and bool(item["defects"]) == (item["state"] == "materially_defective"),
                "Unbound or conflicting adequacy state")
        require(bool(item["source_ids"]) or
                (item["state"] == "materially_defective" and
                 all(isinstance(d, dict) and d.get("kind") == "malformed_allocation"
                     for d in item["defects"])), "Missing source-relative assessment reference")
        for defect in item["defects"]:
            _exact(defect, ("kind", "basis", "source_ids"), "Invalid defect")
            require(defect["kind"] in p.VETO_KINDS and nonempty(defect["basis"])
                    and valid_refs(defect["source_ids"])
                    and (defect["kind"] == "malformed_allocation" or bool(defect["source_ids"])),
                    "Unbound material defect")
    eligible = [name for name, item in result["candidates"].items() if item["state"] == "defensible"]
    require(result["preferred"] in (eligible if eligible else ["none"]),
            "Preference conflicts with absolute adequacy")
    return {**result, "eligible": eligible, "selection_status":
            "diagnostic_admitted" if eligible else "unresolved_preserved_primary"}


def _alloc(payload, name):
    return t._allocation(payload, "machine_translation" if name == "original" else "proposed_translation")


def repair_eligible(decision, primary, proposal):
    if not decision or decision["preferred"] != "none" or decision["eligible"]:
        return False
    return (set(decision["candidates"]) == {"original", "proposal"}
            and all(v["state"] == "materially_defective"
                    and any(d["kind"] != "malformed_allocation" and d["source_ids"] for d in v["defects"])
                    for v in decision["candidates"].values())
            and t._new_allocation(proposal, primary, primary))


def _generate(store, label, payload, arm, prior=None):
    request, aliases = generation(payload, arm, prior)
    reply = store.call(label, request)
    try:
        return {"status": "candidate", "allocation": t.admit_allocation(reply, aliases,
                                                                          payload["source_language"])}
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        return t._invalid(exc)


def _judge(store, label, request, decoder):
    reply = store.call(label, request)
    try:
        return {"status": "decision", "decision": decoder(reply, request)}
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        return t._invalid(exc)


def evaluate_case(case, store, remaining):
    payload = case["payload"]
    cid = case["id"]
    owner, schema = _owner(payload)
    primary, proposal = _alloc(payload, "original"), _alloc(payload, "proposal")
    index = int(cid[1:]) - 1
    order = ("A", "B", "C")
    order = order[index % 3:] + order[:index % 3]
    arms = {arm: _generate(store, f"{cid}-{arm}-generation", payload, arm)
            for arm in (*order, *(("mask",) if case["mask_primary"] else ()))}
    fixed = {}
    repair = {"eligible": False, "attempted": False, "status": "not_evaluated", "arms": {}}
    if case["fixed_selector"]:
        requests = {"preferred": (t.comparison_request(payload, owner, schema, treatment=False),
                                   t.admit_preference),
                    "adequacy": (adequacy_request(payload), admit_adequacy)}
        require(t.parse(requests["preferred"][0]["messages"][-1]["content"]) == payload,
                "Fixed control payload drift")
        order = ("preferred", "adequacy") if index % 4 == 0 else ("adequacy", "preferred")
        for arm in order:
            request, decoder = requests[arm]
            fixed[arm] = _judge(store, f"{cid}-fixed-{arm}", request, decoder)
            d = fixed[arm].get("decision")
            if arm == "preferred":
                fixed[arm]["selection"] = t._selection(d, primary, proposal, payload["source_language"])
            else:
                fixed[arm]["selection"] = {
                    "status": d["selection_status"] if d else "unresolved_preserved_primary",
                    "selected": proposal if d and d["preferred"] == "proposal" else primary}
        decision = fixed["adequacy"].get("decision")
        eligible = repair_eligible(decision, primary, proposal)
        repair.update(eligible=eligible, status="not_eligible" if not eligible else "budget_deferred",
                      prior_disposition=deepcopy(decision),
                      diagnostic_fallback=primary)
        if eligible and remaining > 0:
            repair.update(attempted=True, status="paired_complete")
            prior = {"original": primary, "proposal": proposal, "assessment": decision}
            order = ("targeted", "fresh") if index % 4 == 0 else ("fresh", "targeted")
            for arm in order:
                candidate = _generate(store, f"{cid}-repair-{arm}-generation", payload, arm,
                                      prior if arm == "targeted" else None)
                item = {"generation": candidate, "status": "invalid_terminal",
                        "diagnostic_selected": primary}
                allocation = candidate.get("allocation")
                if allocation is not None:
                    if not t._new_allocation(allocation, primary, proposal):
                        item["status"] = "not_new_allocation"
                    else:
                        evaluation = _judge(store, f"{cid}-repair-{arm}-evaluation",
                                            adequacy_request(payload, allocation), admit_adequacy)
                        item["evaluation"] = evaluation
                        d = evaluation.get("decision")
                        item["status"] = "unresolved"
                        if d and d["preferred"] == "replacement" and d["eligible"] == ["replacement"]:
                            item.update(status="diagnostic_admitted", diagnostic_selected=allocation)
                repair["arms"][arm] = item
    return {"case": cid, "owner": owner, "input_sha256": digest(payload), "generation": arms,
            "fixed": fixed, "repair": repair, "production_admission": False}


def validate_plan(plan):
    _exact(plan, ("schema", "scope", "limits", "independent_natural_controls", "cases"),
           "Unexpected plan fields (no rubric or answer keys)")
    require(plan["schema"] == SCHEMA and plan["scope"] == SCOPE and plan["limits"] == t.LIMITS
            and plan["independent_natural_controls"] == 0
            and [c["id"] for c in plan["cases"]] == IDS, "Frozen protocol mismatch")
    facts = []
    for case in plan["cases"]:
        _exact(case, ("id", "payload", "fixed_selector", "mask_primary"), "Unexpected case fields")
        require(case["fixed_selector"] is (case["id"] in FIXED)
                and case["mask_primary"] is (case["id"] in MASKED), "Frozen arm mismatch")
        payload = case["payload"]
        _exact(payload, ("fixture_origin", "source_language", "context_before", "context_after",
                        "ordered_passage", "supplementary_observations", "caption_alternatives"),
               "Unexpected input fields")
        require(payload["fixture_origin"] == ORIGIN and payload["source_language"] in ("fr", "zh", "ja"),
                "Unexpected fixture origin or language")
        owner, schema = _owner(payload)
        for row in g.owned_rows(payload):
            require(set(row) <= {"utterance_id", "source_text", "machine_translation",
                "proposed_translation", "speaker", "start", "end", "native_dialogue",
                "source_quality_status", "unresolved_source_evidence", "source_caption_evidence",
                "source_caption_mt"}, "Unexpected target evidence field")
        require(not payload["context_after"] and all(set(r) ==
                {"utterance_id", "source_text", "speaker", "start", "end"} for r in payload["context_before"]),
                "Unexpected contextual English or target duplicate")
        facts.append(_facts(payload))
        a, aa = generation(payload, "A")
        b, ba = generation(payload, "B")
        c, ca = generation(payload, "C")
        require(aa == ba == ca and a["schema"] == b["schema"] == c["schema"]
                and a["messages"][0] == b["messages"][0] and a["messages"][-1] != b["messages"][-1]
                and b["messages"][-1] == c["messages"][-1] and b["messages"][0] != c["messages"][0],
                "Generation contrast mismatch")
        if case["mask_primary"]:
            m, ma = generation(payload, "mask")
            expected = t.parse(c["messages"][-1]["content"])
            for row in g.owned_rows(expected):
                row.pop("machine_translation")
            require(ma == ca and m["schema"] == c["schema"] and m["messages"][0] == c["messages"][0]
                    and t.parse(m["messages"][-1]["content"]) == expected, "Mask contrast mismatch")
        if case["fixed_selector"]:
            control = t.comparison_request(payload, owner, schema, treatment=False)
            candidate = adequacy_request(payload)
            require(t.parse(control["messages"][-1]["content"]) ==
                    t.parse(candidate["messages"][-1]["content"]) == payload,
                    "Fixed candidate contrast mismatch")
    axes = ("acoustic", "derived_english", "literals", "frame_geometry", "literals", "literals")
    for i, axis in enumerate(axes):
        left, right = facts[2*i:2*i+2]
        require({k for k in left if left[k] != right[k]} == {axis},
                f"Pair {i+1} has confounded semantic axes")
    require(3*len(IDS)+len(MASKED)+2*len(FIXED)+4*t.LIMITS["repair_allocations"] ==
            t.LIMITS["physical_attempts"], "Frozen attempt budget mismatch")
    return {"cases": 12, "synthetic_pairs": 6, "natural": 0,
            "generation": 36, "mask": 4, "fixed": 12, "repair_max": 12,
            "max_physical_attempts": 64, "pair_axes": list(axes)}


def cost_summary(by_label, results):
    """Measured matched contrasts, never semantic scores. Missing is not zero."""
    fields = ("uncached_work_tokens", "native_wall_s", "stage_wall_s")
    def total(labels):
        return {"requests": len(labels),
                **{k: sum(by_label[label][k] for label in labels) for k in fields}}
    def paired(pairs):
        left, right, missing = [], [], 0
        for a, b in pairs:
            if all(x in by_label for x in (*a, *b)):
                left.extend(a)
                right.extend(b)
            else:
                missing += 1
        l, r = total(left), total(right)
        ratios = {k: r[k] / l[k] if l[k] > 0 else None for k in fields}
        within = (not missing and bool(pairs) and all(ratios[k] is not None and
                  ratios[k] <= (1.5 if k == "uncached_work_tokens" else 2.0) for k in fields))
        return {"expected_pairs": len(pairs), "complete_pairs": len(pairs)-missing,
                "missing_pairs": missing, "control": l, "treatment": r,
                "treatment_over_control": ratios, "screen_pass": within}
    def gen(cid, arm):
        return [f"{cid}-{arm}-generation"]
    def fixed(cid, arm):
        return [f"{cid}-fixed-{arm}"]
    def repair(cid, arm, stages):
        return [f"{cid}-repair-{arm}-{s}" for s in stages]
    tried = [x["case"] for x in results if x["repair"]["attempted"]]
    return {
        "all": total(list(by_label)),
        "B_over_A": paired([(gen(cid,"A"),gen(cid,"B")) for cid in IDS]),
        "C_over_B": paired([(gen(cid,"B"),gen(cid,"C")) for cid in IDS]),
        "mask_over_C": paired([(gen(cid,"C"),gen(cid,"mask")) for cid in IDS if cid in MASKED]),
        "adequacy_over_preferred": paired([(fixed(cid,"preferred"),fixed(cid,"adequacy"))
                                            for cid in IDS if cid in FIXED]),
        "targeted_over_fresh_generation": paired([
            (repair(cid,"fresh",["generation"]),repair(cid,"targeted",["generation"])) for cid in tried]),
        "targeted_over_fresh_full_pair": paired([
            (repair(cid,"fresh",["generation","evaluation"]),
             repair(cid,"targeted",["generation","evaluation"])) for cid in tried]),
        "repair_eligible": sum(x["repair"]["eligible"] for x in results),
        "repair_pairs_attempted": len(tried),
        "repair_arm_outcomes": {arm: {
            status: sum(x["repair"]["arms"].get(arm,{}).get("status") == status for x in results)
            for status in ("diagnostic_admitted", "unresolved", "invalid_terminal", "not_new_allocation")}
            for arm in ("targeted","fresh")}}

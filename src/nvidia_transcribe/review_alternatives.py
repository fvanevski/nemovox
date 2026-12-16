"""Exact admitted review alternatives and common-criterion comparison.

A set is not a verdict. Construct it only from complete, canonically
admitted allocations. Original response bodies remain in ReviewProgress;
the durable seal commits their identities and the derived set, not a second
copy of the wire. Nothing here changes source, MT, timing or selection.
"""
from copy import deepcopy
import re

from nvidia_transcribe.recording_context import digest

POLICY = "admitted-review-alternatives/v1"
WIRE_POLICY = "exact-alternative-selection/v1"
UNRESOLVED = "review_unresolved_alternatives_preserved_machine_translation"
ASSESSMENT = "exact-allocation-assessment/v1"
MAX_ALTERNATIVES = 3
MAX_FINDINGS = 12
MAX_QUOTE = 1000


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _ref(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def build(targets, initial, supplementary, *, initial_ref, supplementary_ref, observations):
    """Derive one complete ordered allocation set from admitted proposal rows.

    Admission of native responses and observation/caption authority belongs to
    the caller's canonical validator. This function additionally verifies
    complete owner membership and exact English/MT change binding. Preserve
    distinct evidence authority even when English is identical. Retain every
    producing request reference when genuinely equivalent candidates collapse.
    """
    ids = [row["utterance_id"] for row in targets]
    _require(bool(ids) and len(ids) == len(set(ids)) and len(ids) <= 3
             and all(_text(uid) for uid in ids), "Invalid alternative ownership")
    _require(set(initial) == set(supplementary) == set(ids), "Incomplete alternative allocation")
    _require(_ref(initial_ref) and _ref(supplementary_ref) and initial_ref != supplementary_ref,
             "Invalid alternative request identity")
    _require(isinstance(observations, list) and
             all(isinstance(o, dict) and o.get("target_id") in ids for o in observations)
             and len({o["target_id"] for o in observations}) == len(observations)
             and any(o.get("status") == "observed" for o in observations),
             "Invalid supplementary observation scope")
    primary = {row["utterance_id"]: row["machine_translation"] for row in targets}
    _require(all(_text(value) for value in primary.values()), "Invalid primary allocation")
    observed = [digest(o) for o in observations if o["status"] == "observed"]
    alternatives = []

    def add(role, allocation, support, ref, evidence):
        body = {"allocation": allocation, "support": support,
                "observed_receipt_sha256s": evidence}
        identity = digest(body)
        origin = {"role": role, "request_sha256": ref}
        for existing in alternatives:
            if existing["content_sha256"] == identity:
                existing["origins"].append(origin)
                return
        alternatives.append({"id": "a" + str(len(alternatives)),
            "content_sha256": identity, **deepcopy(body), "origins": [origin]})

    add("primary", [{"id": uid, "english": primary[uid].strip()} for uid in ids], [], None, [])
    for role, values, ref, evidence in (
            ("initial", initial, initial_ref, []),
            ("supplementary", supplementary, supplementary_ref, observed)):
        allocation = []
        support = []
        for uid in ids:
            row = values[uid]
            english = row.get("corrected_text")
            _require(row.get("utterance_id") == uid and _text(english)
                     and type(row.get("changed")) is bool
                     and row["changed"] == (english.strip() != primary[uid].strip()),
                     "Invalid alternative English/change binding")
            terms = row.get("discourse_terms")
            caps = row.get("caption_evidence_ids", [])
            _require(isinstance(terms, list) and isinstance(caps, list)
                     and all(_text(c) for c in caps) and len(caps) == len(set(caps)),
                     "Invalid alternative support")
            _require(role != "initial" or not caps, "Initial proposal has supplementary citations")
            allocation.append({"id": uid, "english": english.strip()})
            # Nominations are not observations. Candidate discourse is still
            # hypothetical, and the exact response (including reason) is
            # authenticated by its origin reference rather than copied here.
            if terms or caps:
                support.append({"id": uid, "discourse_terms": deepcopy(terms),
                                "caption_evidence_ids": deepcopy(caps)})
        add(role, allocation, support, ref, evidence)
    body = {"schema": POLICY, "owner_ids": ids, "source_sha256": digest(targets),
            "alternatives": alternatives}
    return {**body, "set_sha256": digest(body)}


def seal(value):
    """Bounded checkpoint projection; resolve the full set from request receipts."""
    return {"owner_ids": deepcopy(value["owner_ids"]), "set_sha256": value["set_sha256"],
            "alternatives": [{"id": v["id"], "content_sha256": v["content_sha256"],
                              "origins": deepcopy(v["origins"])}
                             for v in value["alternatives"]]}


def exact_english_count(value):
    return len({digest(v["allocation"]) for v in value["alternatives"]})


def _obj(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def assessment_schema(value):
    """One shared-criterion decision for a supplied complete alternative set."""
    ids = [v["id"] for v in value["alternatives"]]
    _require(2 <= len(ids) <= MAX_ALTERNATIVES and len(ids) == len(set(ids)),
             "Invalid assessment alternatives")
    anchor = _obj({"id": {"type": "string", "enum": value["owner_ids"]},
                   "quote": {"type": "string", "minLength": 1, "maxLength": MAX_QUOTE}})
    status = _obj({"status": {"type": "string", "enum": ["supported", "deficient", "uncertain"]},
                   "basis": {"type": "string", "minLength": 1, "maxLength": MAX_QUOTE},
                   "anchor_kind": {"type": "string", "enum": ["literal", "absence", "uncertain"]},
                   "spans": {"type": "array", "items": anchor, "maxItems": 3}})
    finding = _obj({"dimension": {"type": "string", "enum": ["meaning", "readability"]},
                    "criterion": {"type": "string", "minLength": 1, "maxLength": MAX_QUOTE},
                    "source_basis": {"type": "string", "minLength": 1, "maxLength": MAX_QUOTE},
                    "materiality": {"type": "string", "enum": ["consequential", "minor"]},
                    "assessments": _obj({uid: status for uid in ids})})
    return _obj({"findings": {"type": "array", "items": finding, "minItems": 1,
                              "maxItems": MAX_FINDINGS},
                 "reason": {"type": "string", "minLength": 1, "maxLength": MAX_QUOTE}})


def reduce_assessment(value, response):
    """Deterministic common-criterion dominance, with exact owned English anchors.

    Literal membership is machine-verifiable; semantic entailment is not.
    Use the existing ordinary material-improvement/veto reducer on each
    pair, never free-text rationale, model ranking, or recency. A non-primary
    candidate must improve primary and not introduce a consequential loss
    against another surviving candidate. Incomparable repairs abstain.
    Equivalent consequential assessment vectors tie in canonical order.
    This is the semantic kernel; physical authority remains downstream.
    """
    _require(isinstance(response, dict) and set(response) == {"findings", "reason"}
             and _text(response["reason"]) and len(response["reason"]) <= MAX_QUOTE,
             "Invalid alternative assessment envelope")
    alternatives = value["alternatives"]
    ids = [v["id"] for v in alternatives]
    _require(2 <= len(ids) <= MAX_ALTERNATIVES and ids == ["a"+str(i) for i in range(len(ids))],
             "Invalid alternative assessment identities")
    english = {v["id"]: {r["id"]: r["english"] for r in v["allocation"]} for v in alternatives}
    findings = response["findings"]
    _require(isinstance(findings, list) and 1 <= len(findings) <= MAX_FINDINGS,
             "Invalid alternative findings")
    for f in findings:
        _require(isinstance(f, dict) and set(f) ==
                 {"dimension", "criterion", "source_basis", "materiality", "assessments"}
                 and f["materiality"] in ("minor", "consequential")
                 and _text(f["criterion"])
                 and " ".join(f["criterion"].casefold().split()) != "application_measured_reading_burden"
                 and isinstance(f["assessments"], dict) and set(f["assessments"]) == set(ids),
                 "Incomplete alternative finding")
        for cid, assessment in f["assessments"].items():
            _require(isinstance(assessment, dict) and set(assessment) ==
                     {"status", "basis", "anchor_kind", "spans"}
                     and assessment["status"] in ("supported", "deficient", "uncertain")
                     and _text(assessment["basis"]) and len(assessment["basis"]) <= MAX_QUOTE
                     and isinstance(assessment["spans"], list) and len(assessment["spans"]) <= 3,
                     "Invalid exact-English assessment")
            kind = assessment["anchor_kind"]
            spans = assessment["spans"]
            _require(kind in ("literal", "absence", "uncertain")
                     and (bool(spans) == (kind == "literal"))
                     and (kind != "uncertain" or assessment["status"] == "uncertain"),
                     "Invalid exact-English anchor mode")
            seen = set()
            for span in spans:
                _require(isinstance(span, dict) and set(span) == {"id", "quote"}
                         and isinstance(span["id"], str) and span["id"] in english[cid]
                         and _text(span["quote"]) and len(span["quote"]) <= MAX_QUOTE
                         and span["quote"] in english[cid][span["id"]],
                         "Unbound exact-English anchor")
                pair = (span["id"], span["quote"])
                _require(pair not in seen, "Duplicate exact-English anchor")
                seen.add(pair)

    statuses=[{**{k:f[k] for k in ("dimension","criterion","source_basis","materiality")},
               "assessments":{cid:a["status"] for cid,a in f["assessments"].items()}}
              for f in findings]
    return {**reduce_statuses(value,statuses,response["reason"]),
            "assessment_sha256":digest(response)}


def reduce_statuses(value, findings, reason):
    """Shared decision algebra after the caller validates assessment geometry.

    This result contains no anchor-validation or response receipt claim.
    The ordinary production route always calls reduce_assessment first.
    A private diagnostic can isolate candidate availability from grounding
    using the same decision algebra without manufacturing anchor evidence.
    """
    from nvidia_transcribe.review_execution import evaluate_findings
    ids=[v["id"] for v in value["alternatives"]]
    _require(2<=len(ids)<=MAX_ALTERNATIVES and ids==["a"+str(i) for i in range(len(ids))]
             and isinstance(findings,list) and 1<=len(findings)<=MAX_FINDINGS
             and _text(reason) and len(reason)<=MAX_QUOTE,"Invalid common assessment")
    for f in findings:
        _require(isinstance(f,dict) and set(f)==
                 {"dimension","criterion","source_basis","materiality","assessments"}
                 and _text(f["criterion"])
                 and " ".join(f["criterion"].casefold().split())!="application_measured_reading_burden"
                 and isinstance(f["assessments"],dict) and set(f["assessments"])==set(ids)
                 and all(v in ("supported","deficient","uncertain") for v in f["assessments"].values()),
                 "Invalid common assessment finding")

    def pair(original, proposal):
        return evaluate_findings({"reason": reason, "findings": [
            {**{k:f[k] for k in ("dimension", "criterion", "source_basis", "materiality")},
             "original": f["assessments"][original],
             "proposal": f["assessments"][proposal]}
            for f in findings]})["choice"] == "proposal"

    # Calling the ordinary reducer validates all criterion shapes and
    # duplicates, including the all-primary/no-improvement case.
    eligible = [cid for cid in ids[1:] if pair(ids[0], cid)]
    consequential = [f for f in findings if f["materiality"] == "consequential"]
    def vector(cid):
        return tuple(f["assessments"][cid] for f in consequential)
    winners = [cid for cid in eligible if all(
        vector(cid) == vector(other) or pair(other, cid) for other in eligible)]
    choice = winners[0] if winners else ids[0]
    return {"schema": ASSESSMENT, "set_sha256": value["set_sha256"],
            "selected_alternative_id": choice, "eligible_alternative_ids": eligible,
            "disposition": ("supported_repair" if winners else
                            "unresolved_preserved_primary" if eligible else "preserved_primary")}


GUIDANCE = (
    " For decision blocks containing alternative_set, the set is the complete set of eligible "
    "allocations; the binary constituent proposal is only the latest proposal projection. "
    "For THESE blocks use the alternative-set response schema, not the binary original/proposal "
    "or allocation_adequacy instructions. Read each ordered allocation as the actual English the "
    "viewer would see. Assess the same material source-based criterion across every supplied "
    "alternative ID. Establish the source relationship, then independently state what each "
    "English allocation ACTUALLY expresses about it. Do not attribute a relationship from a "
    "source explanation, proposal rationale, or a different candidate to its English. "
    "For each assessment, basis describes the actual English relation; anchor_kind literal "
    "requires exact nonempty substring(s) of that alternative's owned English at the given "
    "occurrence IDs. Use absence with empty spans for a missing relation or meaningful absence, "
    "and uncertain with empty spans for unresolved assessment. Never quote invented wording or "
    "borrow another candidate's quote. For a multi-row allocation read all constituents together. "
    "Assess participant/referent/agency, polarity, restriction, condition, chronology, quantity, "
    "material omissions/additions and actual comprehension where relevant; separate material "
    "harm from natural linguistic variation. Include all consequential differences, not only "
    "the proposal's claimed improvement. Candidate support entries are hypotheses/citations, "
    "not selected interpretations or new source authority. Observed receipts are shared actual "
    "context but a caption citation belongs only to the recorded candidate. No recency "
    "preference, score, new English or application-origin physical criterion. The application "
    "selects using shared material findings, not reason or basis as a verdict. "
    "For blocks without alternative_set follow their existing binary schema and instructions."
)


def requires_set(value):
    # Equivalent initial/primary leaves a complete binary choice. Identical
    # English needs no new comparison merely to choose wording.
    return len(value["alternatives"]) > 2 and exact_english_count(value) > 1


def role_candidate(value, role):
    found = [candidate for candidate in value["alternatives"]
             if any(origin["role"] == role for origin in candidate["origins"])]
    _require(len(found) == 1, "Ambiguous alternative origin")
    return found[0]


def validate_wire(value, rows):
    """Validate bounded wire structure and canonical source/latest projections.

    Actual admission is separately reconstructed from retained request
    receipts; a self-consistent wire hash alone is not admission evidence.
    """
    _require(isinstance(value, dict) and set(value) ==
             {"schema", "owner_ids", "source_sha256", "alternatives", "set_sha256"}
             and value["schema"] == POLICY, "Invalid comparison alternative set")
    ids = [row["utterance_id"] for row in rows]
    targets = [{k:v for k,v in row.items() if k != "proposed_translation"} for row in rows]
    _require(value["owner_ids"] == ids and 1 <= len(ids) <= 3
             and value["source_sha256"] == digest(targets)
             and value["set_sha256"] == digest({k:v for k,v in value.items() if k != "set_sha256"}),
             "Alternative wire source/set mismatch")
    candidates = value["alternatives"]
    _require(isinstance(candidates, list) and 2 <= len(candidates) <= MAX_ALTERNATIVES,
             "Invalid alternative wire cardinality")
    roles = []
    seen = set()
    for i, candidate in enumerate(candidates):
        _require(isinstance(candidate, dict) and set(candidate) ==
                 {"id", "content_sha256", "allocation", "support", "observed_receipt_sha256s", "origins"}
                 and candidate["id"] == "a"+str(i), "Invalid alternative wire candidate")
        allocation = candidate["allocation"]
        _require(isinstance(allocation, list) and len(allocation) == len(ids)
                 and all(isinstance(r, dict) and set(r) == {"id", "english"}
                         and r["id"] == uid and _text(r["english"])
                         for r,uid in zip(allocation,ids)), "Alternative wire ownership mismatch")
        support = candidate["support"]
        _require(isinstance(support, list) and len(support) <= len(ids)
                 and all(isinstance(r, dict) and set(r) == {"id", "discourse_terms", "caption_evidence_ids"}
                         and r["id"] in ids and isinstance(r["discourse_terms"], list)
                         and isinstance(r["caption_evidence_ids"], list) for r in support)
                 and len({r["id"] for r in support}) == len(support), "Invalid alternative wire support")
        observations = candidate["observed_receipt_sha256s"]
        _require(isinstance(observations, list) and len(observations) <= len(ids)
                 and all(_ref(ref) for ref in observations), "Invalid alternative wire observations")
        body = {k:candidate[k] for k in ("allocation", "support", "observed_receipt_sha256s")}
        identity = digest(body)
        _require(candidate["content_sha256"] == identity and identity not in seen,
                 "Alternative wire content identity mismatch")
        seen.add(identity)
        origins = candidate["origins"]
        _require(isinstance(origins, list) and bool(origins), "Missing alternative origin")
        for origin in origins:
            _require(isinstance(origin, dict) and set(origin) == {"role", "request_sha256"}
                     and origin["role"] in ("primary","initial","supplementary")
                     and (origin["request_sha256"] is None if origin["role"] == "primary"
                          else _ref(origin["request_sha256"])), "Invalid alternative origin")
            roles.append(origin["role"])
    _require(sorted(roles) == ["initial","primary","supplementary"]
             and role_candidate(value,"primary")["id"] == "a0", "Invalid alternative wire origins")
    _require(role_candidate(value,"primary")["allocation"] ==
             [{"id":r["utterance_id"],"english":r["machine_translation"].strip()} for r in rows]
             and role_candidate(value,"supplementary")["allocation"] ==
             [{"id":r["utterance_id"],"english":r["proposed_translation"].strip()} for r in rows],
             "Alternative wire primary/latest mismatch")
    _require(requires_set(value), "Unnecessary alternative-set comparison")


def project_decision(value, response):
    """One canonical verdict with a pair-shaped delivery view for existing guards."""
    verdict = reduce_assessment(value, response)
    selected = verdict["selected_alternative_id"]
    candidate = (role_candidate(value, "supplementary")["id"] if selected == "a0" else selected)
    verdict["proposal_alternative_id"] = candidate
    findings = [{**{k:f[k] for k in ("dimension","criterion","source_basis","materiality")},
                 "original":f["assessments"]["a0"]["status"],
                 "proposal":f["assessments"][candidate]["status"]} for f in response["findings"]]
    return {"choice": "original" if selected == "a0" else "proposal",
            "reason":response["reason"],"findings":findings,
            "alternative_selection":verdict,"alternative_findings":deepcopy(response["findings"])}


def project_entry(item, value, uid, primary):
    """Project the adjudicated alternative without mutating admission."""
    decision = item.get("comparative_review") or {}
    receipt = decision.get("alternative_selection")
    if receipt is None:
        return item
    _require(value is not None and receipt["set_sha256"] == value["set_sha256"],
             "Missing selected alternative binding")
    cid = receipt["proposal_alternative_id"]
    candidate, = [v for v in value["alternatives"] if v["id"] == cid]
    row, = [r for r in candidate["allocation"] if r["id"] == uid]
    result = deepcopy(item)
    result["corrected_text"] = row["english"]
    result["changed"] = row["english"].strip() != primary.strip()
    if cid == role_candidate(value,"initial")["id"] and cid != role_candidate(value,"supplementary")["id"]:
        _require(item["initial_proposal"]["corrected_text"].strip() == row["english"],
                 "Initial delivery projection mismatch")
        result["reason"] = item["initial_proposal"]["reason"]
        support = next((r for r in candidate["support"] if r["id"] == uid), {})
        result["discourse_terms"] = deepcopy(support.get("discourse_terms", []))
        result.pop("caption_evidence_ids", None)
        result.pop("caption_observations_used", None)
    if receipt["selected_alternative_id"] == "a0":
        result["discourse_terms"] = []
    if "passage_review" in result:
        result["passage_review"]["proposal_allocation"] = deepcopy(candidate["allocation"])
        result["passage_review"]["joined_proposal"] = " ".join(r["english"] for r in candidate["allocation"])
    return result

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

    add("primary", [{"id": uid, "english": primary[uid]} for uid in ids], [], None, [])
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
    from nvidia_transcribe.review_execution import evaluate_findings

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

    def pair(original, proposal):
        return evaluate_findings({"reason": response["reason"], "findings": [
            {**{k:f[k] for k in ("dimension", "criterion", "source_basis", "materiality")},
             "original": f["assessments"][original]["status"],
             "proposal": f["assessments"][proposal]["status"]}
            for f in findings]})["choice"] == "proposal"

    # Calling the ordinary reducer validates all criterion shapes and
    # duplicates, including the all-primary/no-improvement case.
    eligible = [cid for cid in ids[1:] if pair(ids[0], cid)]
    consequential = [f for f in findings if f["materiality"] == "consequential"]
    def vector(cid):
        return tuple(f["assessments"][cid]["status"] for f in consequential)
    winners = [cid for cid in eligible if all(
        vector(cid) == vector(other) or pair(other, cid) for other in eligible)]
    choice = winners[0] if winners else ids[0]
    return {"schema": ASSESSMENT, "set_sha256": value["set_sha256"],
            "selected_alternative_id": choice, "eligible_alternative_ids": eligible,
            "disposition": ("supported_repair" if winners else
                            "unresolved_preserved_primary" if eligible else "preserved_primary"),
            "assessment_sha256": digest(response)}

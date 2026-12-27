"""Current-version native review progress, keyed decision transport and scene context.

The immutable batch input selects a progress record; its actual advisory
snapshot is stored and hashed, never recomputed when continuing that record.
Each successful stage is durably committed before the next stage starts.
"""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import re
import tempfile
from nvidia_transcribe import allocation_contrast
from nvidia_transcribe.source_interpretation import restrict_advisory

import httpx

from nvidia_transcribe.recording_context import digest, term_applies
from nvidia_transcribe.semantic_context import text_digest
from nvidia_transcribe import preferred_selection


SCHEMA = "native-review-progress/v7"

# Shared criterion assessments are the only native selection authority.
# Natural-language explanations are diagnostic, not a second verdict.
# Bound in each base comparison payload. Under it: B3 (an adequate reviewed
# proposal wins a full-adequacy tie over primary MT) and B4 (a base-adequate
# incumbent is final: no earlier/repair challenge, and a later assessment that
# contradicts the base incumbent disposition never authorizes promotion).
# v2 adds R: when the review judges primary MT deficient and its own proposal
# only uncertain, with a consequential defect of primary and no finding where
# the proposal is worse, the less deficient proposal is selected and its
# residual uncertainty stays explicit. Each policy replays under its own rules.
SELECTION_POLICY = "adequate-proposal-consistent-incumbent-less-deficient/v2"
POLICY_FEATURES = {
    "adequate-proposal-consistent-incumbent/v1": frozenset({"adequate_tie", "consistent_incumbent"}),
    SELECTION_POLICY: frozenset({"adequate_tie", "consistent_incumbent", "less_deficient"}),
}


def policy_features(payload):
    """Selection rules declared by the request that produced a decision."""
    if not isinstance(payload, dict):
        return frozenset()
    return POLICY_FEATURES.get(payload.get("selection_policy"), frozenset())
_STATUS_RANK = {"supported": 2, "uncertain": 1, "deficient": 0}


def less_deficient(findings, original, proposal):
    """R: primary MT deficient, proposal only uncertain, never worse.

    Requires a consequential finding that rates primary deficient and no
    finding of any materiality that rates the proposal below primary.
    """
    return (original == "deficient" and proposal == "uncertain"
            and any(f.get("materiality") == "consequential" and f.get("original") == "deficient"
                    for f in findings)
            and not any(_STATUS_RANK.get(f.get("proposal"), 0) < _STATUS_RANK.get(f.get("original"), 0)
                        for f in findings))


def adequate_tie(findings, original, proposal):
    """B3: both complete alternatives adequate and nothing in the proposal worse.

    A reviewed proposal that is positively adequate, with no finding of any
    materiality where it is worse than primary MT, is preferred over primary.
    """
    return (original == proposal == "supported" and not any(
        _STATUS_RANK.get(f.get("proposal"), 0) < _STATUS_RANK.get(f.get("original"), 0) for f in findings))


CONSISTENCY_POLICY = "comparative-decision-consistency/v1"


def consistency_conflicts(decision):
    """Contradictions inside one structured comparison (#137 G5).

    Only structured fields are compared; the free-text reason is never
    authority. A role declared adequate while a consequential meaning finding
    rates it below supported, or a typed adequacy order that is the reverse of
    every consequential finding that separates the two, is an internally
    contradictory judgment.
    """
    adequacy=decision.get("allocation_adequacy")
    if not isinstance(adequacy,dict):
        return []
    conflicts=[]
    for role in ("original","proposal"):
        local=[f[role] for f in decision["findings"]
               if f["dimension"]=="meaning" and f.get("materiality","consequential")=="consequential"]
        if adequacy[role]["status"]=="supported" and any(status!="supported" for status in local):
            conflicts.append(role+"_adequacy_contradicts_findings")
    typed=_STATUS_RANK[adequacy["proposal"]["status"]]-_STATUS_RANK[adequacy["original"]["status"]]
    split=[_STATUS_RANK.get(f["proposal"],0)-_STATUS_RANK.get(f["original"],0) for f in decision["findings"]
           if f.get("materiality","consequential")=="consequential" and f["proposal"]!=f["original"]]
    if split and typed and all((d>0)!=(typed>0) for d in split):
        conflicts.append("typed_order_contradicts_findings")
    return conflicts


def settle_consistency(decision):
    """An internally contradictory judgment is unresolved: never a promotion.

    Primary MT is kept as a fallback, not as evidence it was judged adequate,
    and the contradiction is recorded. A consistent decision is unchanged.
    """
    decision.pop("decision_consistency",None)
    conflicts=consistency_conflicts(decision)
    if conflicts:
        decision["decision_consistency"]={"policy":CONSISTENCY_POLICY,"status":"unresolved",
            "conflicts":conflicts,"withheld_promotion":decision["choice"]=="proposal"}
        decision.update(choice="original",selection_authority="primary")
    return decision


FINDINGS_BINDING = (
    "For every decision assess both exact alternatives against the same source-supported "
    "criteria, using original for machine_translation and proposal for proposed_translation. "
    "Return findings with dimension (meaning or readability), a distinct criterion, specific "
    "source_basis, and original and proposal statuses (supported, deficient, uncertain). "
    "Supported means adequate for this criterion, not literally exhaustive or unique. "
    "Deficient means an actual error, loss or readability defect; uncertain means evidence is insufficient "
    "to judge that criterion. Mark materiality consequential when the contrast affects the best defensible "
    "coherent, cogent, comprehensible rendering of the story, and minor only for genuinely immaterial "
    "detail or stylistic variation. Omitted materiality is treated conservatively as consequential. "
    "Assess meaningful improvements in contextual interpretation, continuity, readability and natural "
    "condensation, not lexical similarity to ASR or primary MT. Include every consequential contrast, "
    "including new unsupported specificity or a material contradiction with reliable evidence. "
    "Use separate criteria for distinct consequential defects, without inventing bookkeeping criteria. "
    "For atomic=true assess the complete allocation and constituent meaning. "
    "Uncertain details do not erase clear supported meaning elsewhere. "
    "A changed form, omitted immaterial detail or context-supported explicit referent is not itself a defect. "
    "The application selects proposal for a consequential supported improvement and no consequential "
    "worsening or newly unresolved consequential criterion. Explicitly minor differences are diagnostic "
    "and do not veto a useful repair. "
    "Do not return a choice, preference, score, or a third rendering. "
    "Provide a concise reason describing the decisive contrast; the reason is not selection authority. "
)
BUDGET_LIMIT_GUIDANCE = (
    " Evidence marked batch_budget_exhausted was NOT acquired. Its request/question "
    "is a nomination, not an observation. For an owned allocation with this limitation, "
    "assess the existing alternatives only against actual native dialogue and admitted "
    "context/evidence. Separate supported core meaning from unresolved lexical details. "
    "A correction can remove unsupported specificity while retaining supported "
    "propositions; do not replace uncertainty with another guessed name, action, "
    "referent or concrete claim, or discard a supported detail. Do not claim the "
    "unavailable audio or image confirms any reading. If a proposal needs unavailable "
    "evidence, mark its affected criterion uncertain; preserve supported meaning and "
    "assess all regressions. Do not invent a third rendering."
)


FINDING_STATUSES = ("supported", "deficient", "uncertain")
FINDING_DIMENSIONS = ("meaning", "readability")
FINDING_MATERIALITY = ("consequential", "minor")
MAX_FINDINGS = 12
MAX_FINDING_TEXT = 1000
MAX_REASON_TEXT = 4000


def _finding_text(value):
    return isinstance(value, str) and bool(value.strip()) and len(value) <= MAX_FINDING_TEXT


def _reason_text(value):
    # Diagnostic prose is not a logical finding or selection authority.
    return isinstance(value, str) and bool(value.strip()) and len(value) <= MAX_REASON_TEXT


def evaluate_findings(item, *, allow_empty=False):
    """Choose a meaningful repair without an introduced consequential defect.

    Explicitly minor findings are retained as diagnostics, not hard vetoes.
    Missing materiality remains consequential rather than guessing it is minor.
    Equal deficiencies or uncertainty do not veto an independent repair.
    This is decision consistency, not a deterministic semantic oracle.
    """
    if not isinstance(item, dict) or set(item) != {"findings", "reason"} or not _reason_text(item["reason"]):
        raise ValueError("invalid_keyed_comparison_value")
    findings = item["findings"]
    if not isinstance(findings, list) or not (0 if allow_empty else 1) <= len(findings) <= MAX_FINDINGS:
        raise ValueError("invalid_keyed_comparison_findings")
    seen: dict[tuple[str, str, str], tuple[str, str, str]] = {}
    deduped = []
    improvements = 0
    regressions = 0
    for finding in findings:
        if (not isinstance(finding, dict)
                or set(finding) - {"dimension", "criterion", "source_basis", "original", "proposal", "materiality"}
                or not {"dimension", "criterion", "source_basis", "original", "proposal"} <= set(finding)
                or finding["dimension"] not in FINDING_DIMENSIONS
                or finding.get("materiality", "consequential") not in FINDING_MATERIALITY
                or not _finding_text(finding["criterion"])
                or not _finding_text(finding["source_basis"])
                or finding["original"] not in FINDING_STATUSES
                or finding["proposal"] not in FINDING_STATUSES):
            raise ValueError("invalid_keyed_comparison_finding")
        # Scope finding uniqueness to (dimension, criterion, source_basis):
        # distinct source_basis spans may share a generic category label, and
        # identical duplicate findings are deterministically deduplicated,
        # while contradictory judgments on the same basis remain rejected.
        identity = (
            finding["dimension"],
            " ".join(finding["criterion"].casefold().split()),
            " ".join(finding["source_basis"].casefold().split()),
        )
        sig = (
            finding.get("materiality", "consequential"),
            finding["original"],
            finding["proposal"],
        )
        if identity in seen:
            if seen[identity] != sig:
                raise ValueError("duplicate_keyed_comparison_criterion")
            continue
        seen[identity] = sig
        deduped.append(deepcopy(finding))
        if (finding.get("materiality", "consequential") != "minor"
                and finding["original"] != finding["proposal"]):
            if finding["proposal"] == "supported":
                improvements += 1
            else:
                regressions += 1
    return {"choice": "proposal" if improvements and not regressions else "original",
            "reason": item["reason"], "findings": deduped}


def evidence_decision_groups(payload):
    """Exact connected allocations one evidence request was asked to decide."""
    groups = payload.get("decision_groups")
    if (not isinstance(groups, list) or not groups
            or any(not isinstance(group, list) or not group for group in groups)):
        raise ValueError("Missing evidence decision groups")
    members = [uid for group in groups for uid in group]
    if (len(set(members)) != len(members)
            or members != [t["utterance_id"] for t in payload["target_utterances"]]
            or list((payload.get("response_keys") or {}).values()) != members):
        raise ValueError("Evidence decision group ownership mismatch")
    return groups


def retryable_review_transport(exc):
    """Shared policy for text review and supplementary acquisition transport."""
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return status in (408, 429) or 500 <= status <= 599
    return isinstance(exc, httpx.TransportError)


class ReviewProgress:
    def __init__(self, path, resume):
        self.path = Path(path) if path else None
        self.records = {}
        self.narrative_catalog = None
        self.continuity_smoothing = None
        self.term_consistency = None
        self.physical_reconciliation = None
        self._unsaved = False
        if resume and self.path and self.path.is_file():
            document = json.loads(self.path.read_text(encoding="utf-8"))
            # Clean-forward: do not silently promote old batch-cache records.
            if document.get("schema") == SCHEMA:
                wrapped_catalog = document.get("narrative_catalog")
                if wrapped_catalog is not None:
                    if (not isinstance(wrapped_catalog, dict) or set(wrapped_catalog) != {"record", "sha256"}
                            or digest(wrapped_catalog["record"]) != wrapped_catalog["sha256"]):
                        raise ValueError("Native narrative catalog digest mismatch")
                    self.narrative_catalog = wrapped_catalog["record"]
                wrapped_smoothing = document.get("continuity_smoothing")
                if wrapped_smoothing is not None:
                    if (not isinstance(wrapped_smoothing,dict) or set(wrapped_smoothing)!={"record","sha256"}
                            or digest(wrapped_smoothing["record"])!=wrapped_smoothing["sha256"]):
                        raise ValueError("Native smoothing digest mismatch")
                    self.continuity_smoothing=wrapped_smoothing["record"]
                wrapped_terms=document.get("term_consistency")
                if wrapped_terms is not None:
                    if (not isinstance(wrapped_terms,dict) or set(wrapped_terms)!={"record","sha256"}
                            or digest(wrapped_terms["record"])!=wrapped_terms["sha256"]):
                        raise ValueError("Native term consistency digest mismatch")
                    self.term_consistency=wrapped_terms["record"]
                wrapped_physical=document.get("physical_reconciliation")
                if wrapped_physical is not None:
                    if (not isinstance(wrapped_physical,dict) or set(wrapped_physical)!={"record","sha256"}
                            or digest(wrapped_physical["record"])!=wrapped_physical["sha256"]):
                        raise ValueError("Native physical reconciliation digest mismatch")
                    self.physical_reconciliation=wrapped_physical["record"]
                records = document.get("records")
                if not isinstance(records,dict):
                    raise ValueError("Invalid native review progress envelope")
                for key, wrapped in records.items():
                    if (not isinstance(wrapped,dict) or set(wrapped)!={"record","sha256"}
                            or digest(wrapped["record"])!=wrapped["sha256"]):
                        raise ValueError("Native review progress digest mismatch")
                    self.records[key]=wrapped["record"]

    def admit(self, base, terms, scenes, caption_context=None, *, literal_context=None):
        key=digest(base)
        record=self.records.get(key)
        if record is None:
            snapshot={"discourse_terms":deepcopy(terms),"scene_observations":deepcopy(scenes),
                      "caption_context":deepcopy(caption_context),
                      **({"literal_context":deepcopy(literal_context)} if literal_context is not None else {})}
            record={"base_sha256":key,"snapshot":snapshot,
                    "context_sha256":digest({"base":base,"snapshot":snapshot}),
                    "entries":None,"requests":{},"split":False}
            self.records[key]=record
        elif (record.get("base_sha256")!=key
                or record.get("context_sha256")!=digest({"base":base,"snapshot":record["snapshot"]})):
            raise ValueError("Native review snapshot identity mismatch")
        return record

    def save(self):
        if not self.path:
            return
        self.path.parent.mkdir(parents=True,exist_ok=True)
        document={"schema":SCHEMA,"records":{k:{"record":v,"sha256":digest(v)}
                                               for k,v in self.records.items()}}
        if self.narrative_catalog is not None:
            document["narrative_catalog"] = {"record": self.narrative_catalog,
                                             "sha256": digest(self.narrative_catalog)}
        if self.continuity_smoothing is not None:
            document["continuity_smoothing"]={"record":self.continuity_smoothing,
                                             "sha256":digest(self.continuity_smoothing)}
        if self.term_consistency is not None:
            document["term_consistency"]={"record":self.term_consistency,
                                          "sha256":digest(self.term_consistency)}
        if self.physical_reconciliation is not None:
            document["physical_reconciliation"]={"record":self.physical_reconciliation,
                                                  "sha256":digest(self.physical_reconciliation)}
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent,
                                             prefix="." + self.path.name + ".", delete=False) as handle:
                tmp = Path(handle.name)
                # One C-encoded string: streaming json.dump encodes in Python.
                handle.write(json.dumps(document, ensure_ascii=False, separators=(",", ":")))
                handle.flush()
                os.fsync(handle.fileno())
            tmp.replace(self.path)
            self._unsaved = False
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)

    def entries(self, record, entries):
        record["entries"]=deepcopy(entries)
        self.save()

    def defer(self, record=None, entries=None):
        """Note a change a resume can recompute from what is already saved.

        The next save carries it; `flush` writes it when no save follows. Model
        responses, acquisitions and attempt reservations must be saved at once.
        """
        if entries is not None:
            record["entries"]=deepcopy(entries)
        self._unsaved = True

    def flush(self):
        if self._unsaved:
            self.save()

    def request(self, record, stage, messages, schema, response):
        # Store the exact inference context, including local aliases, not
        # just the latest mutable advisory ledger. A response digest is an
        # integrity receipt, not an independent semantic judgment.
        body={"stage":stage,"messages":messages,"schema":schema,
              "response":response.get("choices",[]),
              "diagnostics":response.get("_client_request_diagnostics",{}),
              "transport_error":response.get("transport_error")}
        key=digest(body)
        record["requests"][key]=deepcopy(body)
        return key


def scene_projection(ledger, targets, limit=8):
    """Nearby observed scene facts are advisory, not proof of scene continuity."""
    selected=[]
    for obs in ledger:
        interval=obs.get("requested_seek_interval")
        if not isinstance(interval,list) or len(interval)!=2:
            continue
        if any(t["utterance_id"] in obs.get("related_occurrence_ids",[]) or
               (isinstance(t.get("start"),(int,float)) and isinstance(t.get("end"),(int,float))
                and t["start"]<=interval[1]+8 and t["end"]>=interval[0]-8) for t in targets):
            if obs not in selected:
                selected.append(obs)
    return selected[-limit:]


def observed_scenes(receipt):
    if receipt.get("status")=="observed" and receipt.get("kind")=="visual":
        return [x for x in receipt.get("observations",[]) if x.get("observation_id")]
    return []


def visual_digest(receipt):
    body = {k:receipt.get(k) for k in ("frames","observations","visible_text","focus")}
    # Older receipts are admitted only after stream-equivalence validation.
    if "visual_stream" in receipt:
        body["visual_stream"] = receipt["visual_stream"]
    if "caption_absent_frame_ids" in receipt:
        body["caption_absent_frame_ids"]=receipt["caption_absent_frame_ids"]
    if "caption_target" in receipt:
        body["caption_target"] = receipt["caption_target"]
    if "caption_pack" in receipt:
        body["caption_pack"] = receipt["caption_pack"]
    return digest(body)


def _unique(pairs):
    result={}
    for key,value in pairs:
        if key in result:
            raise ValueError("duplicate_json_key:"+key)
        result[key]=value
    return result


def keyed_schema(ids, *, preferred=False, explicit_materiality=False, typed_adequacy=False,
                 candidate_admission=False):
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError("Duplicate or empty comparison identities")
    aliases={f"d{i+1:02d}":uid for i,uid in enumerate(ids)}
    finding = {"type": "object", "properties": {
        "dimension": {"type": "string", "enum": list(FINDING_DIMENSIONS)},
        "criterion": {"type": "string"}, "source_basis": {"type": "string"},
        "materiality": {"type": "string", "enum": list(FINDING_MATERIALITY)},
        "original": {"type": "string", "enum": list(FINDING_STATUSES)},
        "proposal": {"type": "string", "enum": list(FINDING_STATUSES)}},
        "required": ["dimension", "criterion", "source_basis", "original", "proposal"],
        "additionalProperties": False}
    value = {"type": "object", "properties": {
        "findings": {"type": "array", "items": finding, "minItems": 1, "maxItems": MAX_FINDINGS},
        "reason": {"type": "string"}},
        "required": ["findings", "reason"], "additionalProperties": False}
    if preferred:
        value=preferred_selection.value_schema()
    elif explicit_materiality:
        finding["required"].append("materiality")
    if typed_adequacy:
        if preferred or not explicit_materiality:
            raise ValueError("Typed adequacy requires explicit ordinary findings")
        from nvidia_transcribe.physical_authority import adequacy_schema
        field="owned_meaning" if candidate_admission else "allocation_adequacy"
        if candidate_admission:
            value["properties"]["findings"]["minItems"]=0
        value["properties"][field]=adequacy_schema()
        value["required"].append(field)
    elif candidate_admission:
        raise ValueError("Candidate admission requires typed meaning adequacy")
    schema={"type":"object","properties":{"decisions":{"type":"object",
                "properties":{k:value for k in aliases},"required":list(aliases),
                "additionalProperties":False}},"required":["decisions"],"additionalProperties":False}
    return aliases,schema


_TEMPLATE_PLACEHOLDER_RE = re.compile(
    r"^\s*(?:placeholder|todo|tbd|template|fill[ _-]?in|dummy|stub|example|lorem|xxx+|\?+|-+|\.+)\s*$",
    re.IGNORECASE,
)
_EMPTY_FILLER_RE = re.compile(r"^\s*(?:n/?a|none|null|nil)\s*$", re.IGNORECASE)


def is_placeholder_text(text: Any) -> bool:
    """True when *text* is a template placeholder word or punctuation-only filler."""
    return isinstance(text, str) and bool(_TEMPLATE_PLACEHOLDER_RE.match(text.strip()))


def is_placeholder_assessment(reason: Any, *other_fields: Any) -> bool:
    """True when an assessment has no real content (template words or repeated short filler).

    Empirically tuned on 16,450 retained utterances (0 false positives, catches S3):
    a single 'n/a' secondary basis alongside a substantive reason is NOT rejected.
    """
    r = reason.strip() if isinstance(reason, str) else ""
    if is_placeholder_text(r):
        return True
    others = [f.strip() for f in other_fields if isinstance(f, str) and f.strip()]
    all_fields = [x for x in (r, *others) if x]
    if not all_fields:
        return True
    if all(is_placeholder_text(x) or bool(_EMPTY_FILLER_RE.match(x)) for x in all_fields):
        return True
    if len(all_fields) >= 2 and len({x.casefold() for x in all_fields}) == 1 and " " not in all_fields[0]:
        return True
    return False


def _assessment_bases(item):
    adequacy = item.get("owned_meaning") or item.get("allocation_adequacy") or {}
    return [(adequacy.get(role) or {}).get("basis") if isinstance(adequacy, dict)
            and isinstance(adequacy.get(role) or {}, dict) else None for role in ("original", "proposal")]


def settled_reason(item):
    """Return (item, derived): fill a blank or filler summary from its own two bases.

    The reason only summarizes the assessment; the status and basis of both
    alternatives carry it. A row without two substantive bases is unchanged and
    remains subject to rejection.
    """
    def hollow(text):
        return not text.strip() or is_placeholder_text(text) or bool(_EMPTY_FILLER_RE.match(text))
    reason, bases = item.get("reason"), _assessment_bases(item)
    if (not isinstance(reason, str) or not hollow(reason)
            or any(not _finding_text(b) or hollow(b) for b in bases)
            or is_placeholder_assessment(*bases)):
        return item, False
    return {**item, "reason": f"Original: {bases[0].strip()} Proposal: {bases[1].strip()}"}, True


def keyed_decisions(reply, aliases, *, schema=None, payload=None, rejected_errors=None):
    if schema is not None and preferred_schema(schema):
        if payload is None:
            raise ValueError("Preferred selection requires actual source payload")
        return preferred_selection.decode(reply,aliases,payload)
    choice=(reply.get("choices") or [{}])[0]
    if choice.get("finish_reason")!="stop":
        raise ValueError("incomplete_keyed_comparison")
    parsed=json.loads(choice["message"]["content"],object_pairs_hook=_unique)
    if not isinstance(parsed,dict) or set(parsed)!={"decisions"}:
        raise ValueError("invalid_keyed_comparison_envelope")
    values=parsed["decisions"]
    # The opt-in admission route can retain independently valid terminal
    # owners. Duplicate JSON keys still invalidate the envelope; foreign
    # keys never acquire ownership. Ordinary historical behavior is unchanged.
    from nvidia_transcribe.corrective_realization import POLICY
    partial=bool(payload is not None and payload.get("candidate_admission_policy")==POLICY
                 and schema is not None and typed_adequacy_schema(schema))
    if not isinstance(values,dict) or (not partial and set(values)!=set(aliases)):
        raise ValueError("invalid_keyed_comparison_ids")
    explicit=schema is not None and explicit_findings_schema(schema)
    if explicit:
        if payload is None:
            raise ValueError("Explicit findings require exact comparison payload")
        actual, _, _ = comparison_ownership(payload, schema)
        if actual != aliases:
            raise ValueError("Comparison response owner mismatch")
    # B3 is bound to the request that declared it, only for base comparison
    # (primary MT vs proposal), never for an alternate assessment pair.
    base=payload is not None and "assessment_pair" not in payload
    features=policy_features(payload) if base else frozenset()
    prefer="adequate_tie" in features
    lesser="less_deficient" in features
    result={}
    for alias in aliases:
        if alias not in values:
            continue
        try:
            decision=_decode_single_decision(alias,values[alias],schema=schema,payload=payload,
                                             prefer=prefer,lesser=lesser)
        except (ValueError,TypeError,KeyError,IndexError) as exc:
            if not partial:
                raise
            if isinstance(rejected_errors, dict):
                rejected_errors[aliases[alias]] = str(exc) or type(exc).__name__
            continue
        uid=aliases[alias]
        result[uid]={"utterance_id":uid,**decision}
    return result


def preferred_schema(schema):
    values=schema["properties"]["decisions"]["properties"].values()
    return bool(values) and all("preferred" in v["properties"] for v in values)


def explicit_findings_schema(schema):
    """Current explicit-materiality schema; optional materiality is historical."""
    values=schema["properties"]["decisions"]["properties"].values()
    return bool(values) and all("findings" in v["properties"] and
        "materiality" in v["properties"]["findings"]["items"]["required"] for v in values)


def typed_adequacy_schema(schema):
    values=schema["properties"]["decisions"]["properties"].values()
    return bool(values) and all(("allocation_adequacy" in v["properties"] or
                                 "owned_meaning" in v["properties"]) for v in values)


def candidate_adequacy_schema(schema):
    values=schema["properties"]["decisions"]["properties"].values()
    return bool(values) and all("owned_meaning" in v["properties"] for v in values)


CURRENT_FINDINGS_BINDING = FINDINGS_BINDING.replace(
    "Omitted materiality is treated conservatively as consequential.",
    "Return materiality explicitly for EVERY finding. If unsure of consequences, use consequential "
    "with an uncertain status; do not label a real material loss minor to obtain a preferred choice.")

ALLOCATION_GUIDANCE = (
    " For an atomic owner, read joined_english.original and joined_english.proposal as each "
    "complete ordered viewer realization before inspecting its exact constituent boundaries. "
    "The joined strings are a mechanical view of the actual alternatives, not new translations. "
    "An unfinished condition, object or modifier in one cue may be completed by the next cue "
    "within that same owner. Do not classify a cue fragment in isolation as a material defect "
    "if the ordered allocation preserves the relation. Preserve distinct speech acts and "
    "constituent ownership. For every claimed consequence specify the actual difference in "
    "viewer understanding and its evidence; mark redundant emphasis, linguistic form and "
    "recoverable immaterial detail appropriately. Do not claim to have heard or seen evidence "
    "not supplied in the request. "
)


def joined_english(rows):
    return {"original":" ".join(r["machine_translation"].strip() for r in rows),
            "proposal":" ".join(r["proposed_translation"].strip() for r in rows)}


MEASURED_GUIDANCE = (
    " physical_contrast records actual canonical dual-format counterfactual renders of exact "
    "alternatives with other owners held at primary English. Use these measurements rather than "
    "nominal source-span estimates for measured owners. They describe isolated opportunities, "
    "not final combined delivery or semantic evidence. If present, assess both complete alternatives "
    "with a consequential meaning finding named exactly complete_material_meaning: supported only "
    "for positive material communicative adequacy, deficient for material loss/addition, uncertain "
    "for unresolved consequential meaning. Keep distinct consequential findings. Natural condensation "
    "does not require literal completeness. The application accounts for measured protected reading "
    "burden gain; do not output application_measured_reading_burden or invent physical measurements. "
    "A physical gain cannot cure a material defect or uncertainty. "
)


TYPED_PHYSICAL_GUIDANCE = (
    " Return allocation_adequacy for every decision: independently assess complete original and "
    "proposal meaning with status supported, deficient or uncertain and a concrete source-based "
    "basis. Supported means positively adequate in context, not merely no defect noticed. "
    "Check participant number, roles, polarity, restrictions, modality, temporal relations and "
    "distinct acts when material. Keep distinct consequential findings; do not erase a defect "
    "or uncertainty by a global positive assessment. For a physical_contrast owner, actual "
    "protected reading-pressure preference is exclusively application authority. Do not infer "
    "a protected gain from shorter text, and do not use a meaning finding to claim physical "
    "relief. Linguistic readability findings remain useful diagnostics and regression guards; "
    "in this measured scope they cannot alone authorize a selection. Independent supported "
    "meaning repairs remain eligible. If physical evidence is unavailable or unprotected, "
    "there is no measured preference. Never return an application-origin criterion. "
)


def upgrade_physical_comparison(messages,schema):
    """Version the v6 explicit comparison without changing any owned alternatives."""
    alternate=deepcopy(messages)
    data=json.loads(alternate[-1]["content"])
    aliases,_,_=comparison_ownership(data,schema)
    if not explicit_findings_schema(schema) or typed_adequacy_schema(schema):
        raise ValueError("Expected explicit pre-authority comparison")
    if not any("physical_contrast" in b for b in data["ordered_passage"]):
        raise ValueError("Typed physical comparison requires an enrolled owner")
    _,current=keyed_schema(list(aliases.values()),explicit_materiality=True,typed_adequacy=True)
    system=alternate[0]["content"]
    if system.count(MEASURED_GUIDANCE)!=1:
        raise ValueError("Historical measured instruction mismatch")
    alternate[0]["content"]=system.replace(MEASURED_GUIDANCE,TYPED_PHYSICAL_GUIDANCE,1)
    comparison_ownership(data,current)
    return alternate,current


def validate_physical_binding(payload, expected, *, schema=None, require_typed=False):
    for block in payload["ordered_passage"]:
        if "physical_contrast" in block and (expected is None or
                block["physical_contrast"]["context_sha256"]!=expected):
            raise ValueError("Physical comparison context mismatch")
        if "physical_contrast" in block and require_typed and not typed_adequacy_schema(schema):
            raise ValueError("Current physical authority requires typed adequacy")


def strengthen_comparison(messages, schema, *, measurements=None, binding_authority=False, candidate_admission=False):
    """Canonical representation change, shared by ordinary review and matched trials."""
    alternate=deepcopy(messages)
    data=json.loads(alternate[-1]["content"])
    aliases, _, _ = comparison_ownership(data,schema)
    if preferred_schema(schema) or explicit_findings_schema(schema):
        raise ValueError("Expected ordinary pre-strengthening comparison")
    typed=(bool(measurements) and binding_authority) or candidate_admission
    _, current=keyed_schema(list(aliases.values()),explicit_materiality=True,typed_adequacy=typed,
                            candidate_admission=candidate_admission)
    for block in data["ordered_passage"]:
        if block.get("atomic") is True:
            block["joined_english"]=joined_english(block["constituents"])
        if "key" in block and aliases[block["key"]] in (measurements or {}):
            block["physical_contrast"]=deepcopy(measurements[aliases[block["key"]]])
    system=alternate[0]["content"]
    if system.count(FINDINGS_BINDING)!=1:
        raise ValueError("Comparison findings instruction identity")
    alternate[0]["content"]=system.replace(FINDINGS_BINDING,CURRENT_FINDINGS_BINDING,1)+ALLOCATION_GUIDANCE
    if any("physical_contrast" in b for b in data["ordered_passage"]) and not candidate_admission:
        alternate[0]["content"]+=TYPED_PHYSICAL_GUIDANCE if typed else MEASURED_GUIDANCE
    data["selection_policy"]=SELECTION_POLICY
    if candidate_admission:
        from nvidia_transcribe.corrective_realization import POLICY, ADMISSION_GUIDANCE
        data["candidate_admission_policy"]=POLICY
        alternate[0]["content"]=alternate[0]["content"].replace(CURRENT_FINDINGS_BINDING,ADMISSION_GUIDANCE,1)
    alternate[-1]["content"]=json.dumps(data,ensure_ascii=False,separators=(",",":"))
    comparison_ownership(data,current)
    return alternate, current


def comparison_ownership(payload, schema):
    """Validate the actual ordered wire allocation, including read-only rows.

    Return canonical aliases, complete ordered rows and owned member lists.
    Semantic reason correctness is not machine-verifiable here.
    """
    explicit = explicit_findings_schema(schema)
    typed = typed_adequacy_schema(schema)
    from nvidia_transcribe.corrective_realization import POLICY
    candidate=candidate_adequacy_schema(schema)
    policy=payload.get("candidate_admission_policy")
    if (candidate and policy!=POLICY) or (policy is not None and (policy!=POLICY or not candidate)):
        raise ValueError("Candidate admission policy/schema mismatch")
    pair=payload.get("assessment_pair")
    if "assessment_pair" in payload and (not candidate or not isinstance(pair,dict)):
        raise ValueError("Invalid corrective assessment scope")
    aliases = {}
    members_by_owner = {}
    rows = []
    seen = set()
    if (not isinstance(payload.get("ordered_passage"), list)
            or "comparisons" in payload or "complete_target_passage" in payload
            or "passage_checks" in payload):
        raise ValueError("Invalid current comparison passage")
    for block in payload["ordered_passage"]:
        if not isinstance(block, dict):
            raise ValueError("Invalid comparison block")
        if block.get("context_only") is True:
            if set(block) != {"context_only", "row"}:
                raise ValueError("Invalid context-only comparison block")
            constituents = [block["row"]]
        else:
            fields={"key", "atomic", "constituents"}
            if explicit and block.get("atomic") is True:
                fields.add("joined_english")
            if explicit and "physical_contrast" in block:
                fields.add("physical_contrast")
            if (set(block) != fields
                    or type(block["atomic"]) is not bool
                    or not isinstance(block["constituents"], list)
                    or not block["constituents"]
                    or (len(block["constituents"]) > 1) != block["atomic"]
                    or not isinstance(block["key"], str)
                    or block["key"] in aliases):
                raise ValueError("Invalid comparison ownership block")
            constituents = block["constituents"]
        members = []
        for row in constituents:
            if (not isinstance(row, dict)
                    or not isinstance(row.get("utterance_id"), str)
                    or not row["utterance_id"] or row["utterance_id"] in seen
                    or any(not isinstance(row.get(field), str) for field in
                           (("source_text", "machine_translation") if pair is not None and block.get("context_only") is True
                            else ("source_text", "machine_translation", "proposed_translation")))):
                raise ValueError("Invalid or duplicate comparison row")
            seen.add(row["utterance_id"])
            members.append(row["utterance_id"])
            rows.append(row)
        if block.get("context_only") is not True:
            if explicit and block["atomic"] and pair is None and block["joined_english"] != joined_english(constituents):
                raise ValueError("Joined English allocation mismatch")
            if "physical_contrast" in block:
                from nvidia_transcribe.allocation_physics import validate_measurement
                if typed:
                    from nvidia_transcribe.physical_authority import validate_contrast
                    validate_contrast(block["physical_contrast"],constituents)
                else:
                    validate_measurement(block["physical_contrast"],constituents)
            owner = ("passage:" + text_digest(json.dumps(members))
                     if block["atomic"] else members[0])
            if owner in members_by_owner:
                raise ValueError("Duplicate comparison owner")
            aliases[block["key"]] = owner
            members_by_owner[owner] = members
    if pair is not None:
        from nvidia_transcribe.corrective_realization import validate_assessment_pair
        if len(members_by_owner)!=1:
            raise ValueError("Corrective assessment requires one complete owner")
        owner,members=next(iter(members_by_owner.items()))
        owned=[row for row in rows if row["utterance_id"] in members]
        validate_assessment_pair(payload,owner,owned)
        block=next(b for b in payload["ordered_passage"] if "key" in b)
        if block["atomic"] and block["joined_english"]!={
                role:" ".join(x["english"] for x in value["allocation"]) for role,value in pair.items()}:
            raise ValueError("Joined corrective assessment pair mismatch")
        if any("proposed_translation" in b["row"] for b in payload["ordered_passage"] if b.get("context_only")):
            raise ValueError("Unexpected context-only candidate in corrective assessment")
        if "physical_contrast" in block:
            from nvidia_transcribe.physical_authority import UNAVAILABLE
            if (block["physical_contrast"]["schema"]!=UNAVAILABLE and
                    pair["original"]["kind"]!="primary"):
                raise ValueError("Corrective measured preference requires actual primary incumbent")
    keys = schema["properties"]["decisions"]["required"]
    if len(keys) != len(set(keys)) or list(aliases) != keys or list(schema["properties"]["decisions"]["properties"]) != keys:
        raise ValueError("Comparison schema/ownership mismatch")
    expected_aliases, expected_schema = keyed_schema([aliases[key] for key in keys],
                                                     preferred=preferred_schema(schema),
                                                     explicit_materiality=explicit,typed_adequacy=typed,
                                                     candidate_admission=candidate_adequacy_schema(schema))
    if aliases != expected_aliases or schema != expected_schema:
        raise ValueError("Invalid comparison schema or alias identity")
    return aliases, rows, members_by_owner


def comparison_messages(messages, ids, *, recovery=False, preferred=False, accessibility=False,
                        measurements=None, candidate_admission=False):
    """Bind each decision directly to ordered exact alternatives and context."""
    if candidate_admission and preferred:
        raise ValueError("Corrective admission requires ordinary comparison")
    if measurements and (preferred or not accessibility):
        raise ValueError("Invalid measured comparison scope")
    alternate=[dict(x) for x in messages]
    data=json.loads(alternate[-1]["content"])
    aliases,schema=keyed_schema(ids,preferred=preferred)
    by_id={v:k for k,v in aliases.items()}
    # Exact constituent rows preserve source and ownership. The strengthened
    # ordinary representation also exposes a mechanically joined English view.
    decisions=[]
    owned=set()
    for item in data["comparisons"]:
        uid=item["utterance_id"]
        if uid in by_id:
            decisions.append({"key":by_id[uid],"target_ids":[uid],"atomic":False})
            owned.add(uid)
    for passage in data["passage_checks"]:
        uid=passage["utterance_id"]
        if uid in by_id:
            decisions.append({"key":by_id[uid],"target_ids":passage["target_ids"],"atomic":True})
            owned.update(passage["target_ids"])
    if len(decisions) != len(aliases) or {x["key"] for x in decisions} != set(aliases):
        raise ValueError("Missing or duplicate comparison ownership")
    del data["comparisons"]
    del data["passage_checks"]
    restrict_advisory(data, owned)
    if "batch_literal_contexts" in data:
        from nvidia_transcribe import review_literal_context as literal_context
        kept = literal_context.filter_comparison_contexts(data.pop("batch_literal_contexts"), owned)
        if kept:
            data["batch_literal_contexts"] = kept
    pressure=data.pop("pressure_equivalence_targets",[])
    if pressure:
        if preferred or not isinstance(pressure,list) or any(not isinstance(uid,str) for uid in pressure):
            raise ValueError("Invalid pressure comparison scope")
        pressure=sorted(set(pressure)&owned)
        if pressure:
            data["pressure_equivalence_targets"]=pressure
            alternate[0]["content"]+=(
                " For each singleton decision whose occurrence ID is in pressure_equivalence_targets, "
                "include a consequential meaning finding with criterion exactly complete_material_meaning. "
                "Independently evaluate whether each exact English allocation conveys all materially "
                "supported propositions, roles, polarity, conditions, quantities, identities and relevant "
                "uncertainty, without invented facts or harmful omissions. Use supported only for positive "
                "adequacy, deficient for a material defect, uncertain when unresolved. In source_basis "
                "state the decisive source-supported propositions. Keep other distinct consequential "
                "contrasts; this is not a vote for the shorter text or permission to erase detail.")
    data["caption_interpretations"]=[x for x in data["caption_interpretations"] if x["id"] in owned]
    if "candidate_discourse_terms" in data:
        # Other decisions' relevant hypotheses remain context, never verdict
        # owners or accepted ledger entries, including during recovery.
        targets=[row for row in data["complete_target_passage"]
                 if row["utterance_id"] in owned]
        terms=[]
        for record in data["candidate_discourse_terms"]:
            if record["id"] in owned:
                terms.append(record)
            else:
                relevant=[term for term in record["terms"]
                          if any(term_applies(term,t) for t in targets)]
                if relevant:
                    terms.append({**record,"terms":relevant,"context_only":True})
        data["candidate_discourse_terms"]=terms
    cited={v for x in data["caption_interpretations"] for v in x["caption_ids"]}
    if "caption_alternatives" in data:
        data["caption_alternatives"]=[x for x in data["caption_alternatives"] if x["id"] in owned]
        cited.update(cap["caption_id"] for x in data["caption_alternatives"]
                     for cap in x["alternatives"])
    data["supplementary_observations"]=[x for x in data["supplementary_observations"]
        if x.get("target_id") in owned or any(v["caption_id"] in cited for v in x.get("visible_text",[]))]
    # Strip transport/usage metadata, retain exact observation content and
    # identities. Full receipts remain in progress and output.
    data["supplementary_observations"]=[{k:v for k,v in x.items() if k not in
        ("model_receipt","provider")} for x in data["supplementary_observations"]]
    rows = data.pop("complete_target_passage")
    row_ids = [row["utterance_id"] for row in rows]
    if len(row_ids) != len(set(row_ids)):
        raise ValueError("Duplicate comparison passage rows")
    by_id_row = {row["utterance_id"]: row for row in rows}
    owners = {}
    for decision in decisions:
        members = decision["target_ids"]
        if (not isinstance(members, list) or not members
                or len(members) != len(set(members))
                or not set(members) <= set(row_ids)
                or set(members).intersection(owners)
                or (len(members) > 1) != decision["atomic"]):
            raise ValueError("Invalid or overlapping comparison ownership")
        for member in members:
            owners[member] = decision
    ordered = []
    for row in rows:
        uid = row["utterance_id"]
        decision = owners.get(uid)
        if decision is None:
            ordered.append({"context_only": True, "row": row})
        elif uid == decision["target_ids"][0]:
            ordered.append({"key": decision["key"], "atomic": decision["atomic"],
                            "constituents": [by_id_row[m] for m in decision["target_ids"]]})
    # Alias, schema property/required, and passage order use one chronological
    # ownership sequence. Recovery subsets keep their complete context rows.
    original_aliases=aliases
    blocks=[block for block in ordered if "key" in block]
    aliases,schema=keyed_schema([original_aliases[block["key"]] for block in blocks],preferred=preferred)
    for key,block in zip(aliases,blocks,strict=True):
        block["key"]=key
    data["ordered_passage"] = ordered
    actual_aliases, reconstructed, _ = comparison_ownership(data, schema)
    if reconstructed != rows or actual_aliases != aliases:
        raise ValueError("Comparison passage order/content or owner changed")
    pressure_entry = allocation_contrast.pressure_payload_entry(
        data, accessibility=accessibility) if not preferred else None
    if pressure_entry is not None:
        data["nominal_pressure_opportunities"] = pressure_entry
    alternate[-1]["content"]=json.dumps(data,ensure_ascii=False,separators=(",",":"))
    if any(ob.get("status") == "batch_budget_exhausted"
           for ob in data["supplementary_observations"]):
        alternate[0]["content"] += BUDGET_LIMIT_GUIDANCE
    alternate[0]["content"]=alternate[0]["content"].replace(
        "Return one decision per supplied row AND passage ID.","").replace(
        "For each passage_checks ID","For each atomic comparison key").replace(
        "Inspect source_occurrences separately","Inspect constituent rows separately").replace(
        "Inspect constituent complete_target_passage rows separately","Inspect constituent rows separately").replace(
        "Return only supplied verdict IDs.","").replace(
        "For an atomic_connected_allocation passage","For a comparison with atomic=true")
    if preferred:
        alternate[0]["content"]+=preferred_selection.GUIDANCE
        if recovery:
            alternate[0]["content"]+=" This is a bounded recovery subset; judge only its keys."
        return alternate,aliases,schema
    alternate[0]["content"]+=(
        " RESPONSE CONTRACT: decision records in ordered_passage contain the only requested short keys. "
        "Read ordered_passage in order. Each decision record contains its exact constituent source, "
        "primary and proposal rows; atomic=true means evaluate the entire allocation as one decision. "
        "Records marked context_only are read-only. "
        "Return decisions as an OBJECT with exactly the supplied short keys, not an array, no utterance_id "
        "fields or canonical passage hashes. Each value contains findings and a concise specific reason. "
        + FINDINGS_BINDING
        + allocation_contrast.comparison_guidance(accessibility=accessibility)
        + "Avoid repeated whitespace and long reasoning in the final answer."
        + (" This is a bounded recovery subset; judge only its keys." if recovery else ""))
    alternate,schema=strengthen_comparison(alternate,schema,measurements=measurements,binding_authority=True,
                                           candidate_admission=candidate_admission)
    return alternate,aliases,schema


_WIRE_KEY_RE = re.compile(r"^d\d{2,}$")
_DIAG_FIELDS = (
    "stop_reason",
    "native_finish_reason",
    "prompt_tokens",
    "output_tokens",
    "max_tokens",
    "thinking_budget_sent",
    "model_thinking_tokens",
    "reported_thinking_tokens",
    "constraint_complete",
    "constraint_terminated",
    "wall_s",
)


def _has_decision_schema(schema) -> bool:
    return (isinstance(schema, dict)
            and isinstance(((schema.get("properties") or {}).get("decisions") or {}).get("properties"), dict))


def _decode_single_decision(alias, item, *, schema, payload, prefer, lesser):
    """Run the exact per-key decision validator and return the decoded decision or raise."""
    if isinstance(item, dict):
        item, _ = settled_reason(item)
        if is_placeholder_assessment(item.get("reason"), *_assessment_bases(item)):
            raise ValueError("placeholder_assessment")
    explicit = _has_decision_schema(schema) and explicit_findings_schema(schema)
    if explicit:
        if not isinstance(item, dict) or not isinstance(item.get("findings"), list) or any(
                not isinstance(f, dict) or "materiality" not in f for f in item["findings"]):
            raise ValueError("missing_explicit_finding_materiality")
        if not isinstance(payload, dict) or not isinstance(payload.get("ordered_passage"), list):
            raise ValueError("missing_ordered_passage")
        block = next((b for b in payload["ordered_passage"] if isinstance(b, dict) and b.get("key") == alias), None)
        if block is None:
            raise ValueError("missing_ordered_passage_key")
        if typed_adequacy_schema(schema):
            from nvidia_transcribe.physical_authority import reduce_assessment
            if candidate_adequacy_schema(schema):
                from nvidia_transcribe.corrective_realization import reduce_candidate_assessment
                decision = reduce_candidate_assessment(
                    item, block.get("physical_contrast"),
                    prefer_adequate_proposal=prefer,
                    less_deficient_proposal=lesser,
                )
                if "assessment_pair" in payload:
                    decision["assessment_pair"] = deepcopy(payload["assessment_pair"])
                return decision
            return reduce_assessment(item, block.get("physical_contrast"), prefer_adequate_proposal=prefer)
        from nvidia_transcribe.allocation_physics import apply_measured_finding
        item = apply_measured_finding(item, block.get("physical_contrast"))
    return evaluate_findings(item)


def _classify_duplicate_basis(val: dict) -> str:
    """Classify a duplicate_keyed_comparison_criterion failure as same_source_basis vs distinct_source_basis."""
    seen: dict[tuple[str, str, str], tuple[str, str, str]] = {}
    for f in val.get("findings") or ():
        if not isinstance(f, dict):
            continue
        key = (
            str(f.get("dimension") or ""),
            " ".join(str(f.get("criterion") or "").casefold().split()),
            " ".join(str(f.get("source_basis") or "").casefold().split()),
        )
        sig = (
            str(f.get("materiality", "consequential")),
            str(f.get("original") or ""),
            str(f.get("proposal") or ""),
        )
        if key in seen and seen[key] != sig:
            return "same_source_basis"
        seen[key] = sig
    return "distinct_source_basis"


def reconstruct_comparative_outcomes(checkpoint_doc: dict) -> dict:
    """Reconstruct comparative initial, recovery, and deferred outcomes from a current checkpoint.

    Independently counts missing, invalid, partial, limit-reached, and
    transport/unknown cases, detects any canonical-ID leaks in wire schema
    obligations, and records unavailable diagnostic fields explicitly.
    """
    from nvidia_transcribe.corrective_realization import POLICY as CANDIDATE_POLICY

    if not isinstance(checkpoint_doc, dict) or checkpoint_doc.get("schema") != SCHEMA:
        raise ValueError(f"Expected a {SCHEMA} checkpoint document")

    request_counts = {
        "total": 0,
        "initial": 0,
        "recovery": 0,
        "complete": 0,
        "partial": 0,
        "invalid_envelope": 0,
        "limit_reached": 0,
        "transport_or_unknown": 0,
        "canonical_id_leaks": 0,
    }
    decision_counts = {
        "total": 0,
        "admitted": 0,
        "missing": 0,
        "invalid": 0,
        "limit_reached": 0,
        "transport_or_unknown": 0,
    }
    invalid_reasons: dict[str, int] = {}
    duplicate_criterion_basis = {"distinct_source_basis": 0, "same_source_basis": 0}
    request_records: list[dict] = []
    owner_failures: dict[str, list[dict]] = {}
    deferred_utterances: dict[str, dict] = {}

    for batch_key, wrapped in (checkpoint_doc.get("records") or {}).items():
        rec = wrapped.get("record") if isinstance(wrapped, dict) else None
        if not isinstance(rec, dict):
            continue
        for uid, ent in (rec.get("entries") or {}).items():
            if isinstance(ent, dict) and isinstance(ent.get("deferred_comparison"), dict):
                dc = ent["deferred_comparison"]
                deferred_ids = list(dc.get("missing_verdict_ids") or dc.get("required_verdict_ids") or [])
                deferred_utterances[uid] = {
                    "utterance_id": uid,
                    "request_sha256": dc.get("request_sha256"),
                    "outcome": dc.get("outcome"),
                    "missing_verdict_ids": deferred_ids,
                }

        for req_sha, req_obj in (rec.get("requests") or {}).items():
            if not isinstance(req_obj, dict):
                continue
            stage = req_obj.get("stage")
            if stage not in ("comparison", "comparison_recovery"):
                continue
            request_counts["total"] += 1
            if stage == "comparison":
                request_counts["initial"] += 1
            else:
                request_counts["recovery"] += 1

            schema = req_obj.get("schema") or {}
            has_schema = _has_decision_schema(schema)
            req_keys = list(((schema.get("properties") or {}).get("decisions") or {}).get("required") or [])
            leaked_keys = [k for k in req_keys if not isinstance(k, str) or not _WIRE_KEY_RE.match(k)]
            if leaked_keys:
                request_counts["canonical_id_leaks"] += 1

            payload = None
            msgs = req_obj.get("messages") or []
            if msgs and isinstance(msgs[-1], dict) and isinstance(msgs[-1].get("content"), str):
                try:
                    payload = json.loads(msgs[-1]["content"])
                except ValueError:
                    payload = None

            aliases: dict[str, str] = {}
            if isinstance(payload, dict) and has_schema:
                try:
                    aliases, _, _ = comparison_ownership(payload, schema)
                except ValueError:
                    aliases = {k: k for k in req_keys}
            else:
                aliases = {k: k for k in req_keys}

            diag = req_obj.get("diagnostics") or {}
            attempts = diag.get("completion_attempts") or []
            last_att = attempts[-1] if attempts and isinstance(attempts[-1], dict) else {}
            usage_stop = {f: last_att.get(f) for f in _DIAG_FIELDS}
            unavailable_fields = [f for f in _DIAG_FIELDS if last_att.get(f) is None]

            transport_error = req_obj.get("transport_error")
            resp = req_obj.get("response")
            choice = (resp[0] if isinstance(resp, list) and resp and isinstance(resp[0], dict) else None)
            finish_reason = choice.get("finish_reason") if choice else None
            stop_reason = usage_stop.get("stop_reason")

            item_outcomes: dict[str, dict] = {}
            if transport_error is not None or choice is None:
                request_counts["transport_or_unknown"] += 1
                req_class = "transport_or_unknown"
                for k, owner in aliases.items():
                    decision_counts["total"] += 1
                    decision_counts["transport_or_unknown"] += 1
                    item_outcomes[k] = {"owner": owner, "status": "transport_or_unknown",
                                        "error": (transport_error or {}).get("type", "missing_response")}
                    owner_failures.setdefault(owner, []).append({
                        "request_sha256": req_sha, "stage": stage, "status": "transport_or_unknown",
                        "error": item_outcomes[k]["error"],
                    })
            elif finish_reason == "length" or stop_reason == "max_tokens":
                request_counts["limit_reached"] += 1
                req_class = "limit_reached"
                for k, owner in aliases.items():
                    decision_counts["total"] += 1
                    decision_counts["limit_reached"] += 1
                    item_outcomes[k] = {"owner": owner, "status": "limit_reached",
                                        "error": f"finish_reason={finish_reason}"}
                    owner_failures.setdefault(owner, []).append({
                        "request_sha256": req_sha, "stage": stage, "status": "limit_reached",
                        "error": item_outcomes[k]["error"],
                    })
            elif finish_reason != "stop":
                request_counts["transport_or_unknown"] += 1
                req_class = "transport_or_unknown"
                err_code = f"incomplete_keyed_comparison:finish_reason={finish_reason}"
                for k, owner in aliases.items():
                    decision_counts["total"] += 1
                    decision_counts["transport_or_unknown"] += 1
                    item_outcomes[k] = {"owner": owner, "status": "transport_or_unknown", "error": err_code}
                    owner_failures.setdefault(owner, []).append({
                        "request_sha256": req_sha, "stage": stage, "status": "transport_or_unknown",
                        "error": err_code,
                    })
            elif has_schema and preferred_schema(schema):
                try:
                    preferred_selection.decode({"choices": [choice]}, aliases, payload)
                    request_counts["complete"] += 1
                    req_class = "complete"
                    for k, owner in aliases.items():
                        decision_counts["total"] += 1
                        decision_counts["admitted"] += 1
                        item_outcomes[k] = {"owner": owner, "status": "admitted"}
                except (ValueError, TypeError, KeyError, IndexError) as exc:
                    request_counts["invalid_envelope"] += 1
                    req_class = "invalid_envelope"
                    err_code = str(exc) or type(exc).__name__
                    invalid_reasons[err_code] = invalid_reasons.get(err_code, 0) + len(aliases)
                    for k, owner in aliases.items():
                        decision_counts["total"] += 1
                        decision_counts["invalid"] += 1
                        item_outcomes[k] = {"owner": owner, "status": "invalid", "error": err_code}
                        owner_failures.setdefault(owner, []).append({
                            "request_sha256": req_sha, "stage": stage, "status": "invalid", "error": err_code,
                        })
            else:
                raw_content = (choice.get("message") or {}).get("content")
                parsed = None
                parse_err = None
                try:
                    parsed = json.loads(raw_content, object_pairs_hook=_unique) if isinstance(raw_content, str) else None
                except (ValueError, TypeError) as exc:
                    parse_err = str(exc) or type(exc).__name__
                is_partial_mode = bool(
                    isinstance(payload, dict)
                    and payload.get("candidate_admission_policy") == CANDIDATE_POLICY
                    and has_schema
                    and typed_adequacy_schema(schema)
                )
                if (not isinstance(parsed, dict) or set(parsed) != {"decisions"}
                        or not isinstance(parsed.get("decisions"), dict)
                        or (not is_partial_mode and set(parsed["decisions"]) != set(aliases))):
                    request_counts["invalid_envelope"] += 1
                    req_class = "invalid_envelope"
                    err_code = parse_err or (
                        "invalid_keyed_comparison_ids"
                        if isinstance(parsed, dict) and set(parsed) == {"decisions"}
                        and isinstance(parsed.get("decisions"), dict)
                        else "invalid_keyed_comparison_envelope"
                    )
                    values_obj = parsed["decisions"] if isinstance(parsed, dict) and isinstance(parsed.get("decisions"), dict) else {}
                    for k, owner in aliases.items():
                        decision_counts["total"] += 1
                        if isinstance(values_obj, dict) and values_obj and k not in values_obj:
                            decision_counts["missing"] += 1
                            item_outcomes[k] = {"owner": owner, "status": "missing", "error": "missing_wire_key"}
                            owner_failures.setdefault(owner, []).append({
                                "request_sha256": req_sha, "stage": stage, "status": "missing",
                                "error": "missing_wire_key",
                            })
                        else:
                            decision_counts["invalid"] += 1
                            invalid_reasons[err_code] = invalid_reasons.get(err_code, 0) + 1
                            item_outcomes[k] = {"owner": owner, "status": "invalid", "error": err_code}
                            owner_failures.setdefault(owner, []).append({
                                "request_sha256": req_sha, "stage": stage, "status": "invalid", "error": err_code,
                            })
                else:
                    values = parsed["decisions"]
                    base = isinstance(payload, dict) and "assessment_pair" not in payload
                    features = policy_features(payload) if base else frozenset()
                    prefer = "adequate_tie" in features
                    lesser = "less_deficient" in features
                    per_item: list[tuple[str, str, str, dict]] = []
                    for k, owner in aliases.items():
                        if k not in values:
                            per_item.append((k, owner, "missing", {"owner": owner, "status": "missing", "error": "missing_wire_key"}))
                            continue
                        val = values[k]
                        try:
                            _decode_single_decision(k, val, schema=schema, payload=payload,
                                                    prefer=prefer, lesser=lesser)
                            per_item.append((k, owner, "admitted", {
                                "owner": owner, "status": "admitted",
                                **({"normalized": "reason_from_bases"}
                                   if isinstance(val, dict) and settled_reason(val)[1] else {})}))
                        except (ValueError, TypeError, KeyError, IndexError) as exc:
                            code = str(exc) or type(exc).__name__
                            detail = {"owner": owner, "status": "invalid", "error": code}
                            if code == "duplicate_keyed_comparison_criterion" and isinstance(val, dict):
                                detail["duplicate_basis_kind"] = _classify_duplicate_basis(val)
                            per_item.append((k, owner, "invalid", detail))
                    admitted_n = sum(1 for _, _, st, _ in per_item if st == "admitted")
                    if admitted_n == len(aliases):
                        request_counts["complete"] += 1
                        req_class = "complete"
                        for k, _, _, detail in per_item:
                            decision_counts["total"] += 1
                            decision_counts["admitted"] += 1
                            item_outcomes[k] = detail
                    elif is_partial_mode:
                        request_counts["partial"] += 1
                        req_class = "partial"
                        for k, owner, st, detail in per_item:
                            decision_counts["total"] += 1
                            decision_counts[st] += 1
                            item_outcomes[k] = detail
                            if st != "admitted":
                                if st == "invalid":
                                    code = detail["error"]
                                    invalid_reasons[code] = invalid_reasons.get(code, 0) + 1
                                    if "duplicate_basis_kind" in detail:
                                        duplicate_criterion_basis[detail["duplicate_basis_kind"]] += 1
                                owner_failures.setdefault(owner, []).append({
                                    "request_sha256": req_sha, "stage": stage, "status": st,
                                    "error": detail["error"],
                                    **({"duplicate_basis_kind": detail["duplicate_basis_kind"]}
                                       if "duplicate_basis_kind" in detail else {}),
                                })
                    else:
                        # Non-partial mode: any invalid item rejects the entire batch.
                        request_counts["invalid_envelope"] += 1
                        req_class = "invalid_envelope"
                        for k, owner, st, detail in per_item:
                            decision_counts["total"] += 1
                            if st == "admitted":
                                decision_counts["invalid"] += 1
                                item_outcomes[k] = {"owner": owner, "status": "invalid", "error": "batch_rejected_non_partial"}
                                owner_failures.setdefault(owner, []).append({
                                    "request_sha256": req_sha, "stage": stage, "status": "invalid",
                                    "error": "batch_rejected_non_partial",
                                })
                            else:
                                decision_counts[st] += 1
                                item_outcomes[k] = detail
                                if st == "invalid":
                                    code = detail["error"]
                                    invalid_reasons[code] = invalid_reasons.get(code, 0) + 1
                                    if "duplicate_basis_kind" in detail:
                                        duplicate_criterion_basis[detail["duplicate_basis_kind"]] += 1
                                owner_failures.setdefault(owner, []).append({
                                    "request_sha256": req_sha, "stage": stage, "status": st,
                                    "error": detail["error"],
                                    **({"duplicate_basis_kind": detail["duplicate_basis_kind"]}
                                       if "duplicate_basis_kind" in detail else {}),
                                })

            request_records.append({
                "batch_key": batch_key,
                "request_sha256": req_sha,
                "stage": stage,
                "classification": req_class,
                "required_keys": req_keys,
                "leaked_canonical_keys": leaked_keys,
                "finish_reason": finish_reason,
                "usage_stop": usage_stop,
                "unavailable_fields": unavailable_fields,
                "items": item_outcomes,
            })

    deferred_summary = []
    for uid, info in sorted(deferred_utterances.items()):
        causes = []
        for owner in info["missing_verdict_ids"]:
            causes.extend(owner_failures.get(owner, []))
        deferred_summary.append({**info, "failure_chain": causes})

    return {
        "schema": "nemovox-comparative-review-diagnosis/v1",
        "request_counts": request_counts,
        "decision_counts": decision_counts,
        "invalid_reasons": dict(sorted(invalid_reasons.items())),
        "duplicate_criterion_basis": duplicate_criterion_basis,
        "deferred_utterances": deferred_summary,
        "requests": request_records,
    }

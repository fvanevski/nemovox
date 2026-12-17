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
import tempfile
from nvidia_transcribe import allocation_contrast
from nvidia_transcribe.source_interpretation import restrict_advisory

import httpx

from nvidia_transcribe.recording_context import digest, term_applies
from nvidia_transcribe.semantic_context import text_digest
from nvidia_transcribe import preferred_selection


SCHEMA = "native-review-progress/v6"

# Shared criterion assessments are the only native selection authority.
# Natural-language explanations are diagnostic, not a second verdict.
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
    "and do not veto a useful repair; otherwise preserve original. "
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


def _finding_text(value):
    return isinstance(value, str) and bool(value.strip()) and len(value) <= MAX_FINDING_TEXT


def evaluate_findings(item):
    """Choose a meaningful repair without an introduced consequential defect.

    Explicitly minor findings are retained as diagnostics, not hard vetoes.
    Missing materiality remains consequential rather than guessing it is minor.
    Equal deficiencies or uncertainty do not veto an independent repair.
    This is decision consistency, not a deterministic semantic oracle.
    """
    if not isinstance(item, dict) or set(item) != {"findings", "reason"} or not _finding_text(item["reason"]):
        raise ValueError("invalid_keyed_comparison_value")
    findings = item["findings"]
    if not isinstance(findings, list) or not 1 <= len(findings) <= MAX_FINDINGS:
        raise ValueError("invalid_keyed_comparison_findings")
    seen = set()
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
        identity = " ".join(finding["criterion"].casefold().split())
        if identity in seen:
            raise ValueError("duplicate_keyed_comparison_criterion")
        seen.add(identity)
        if (finding.get("materiality", "consequential") != "minor"
                and finding["original"] != finding["proposal"]):
            if finding["proposal"] == "supported":
                improvements += 1
            else:
                regressions += 1
    return {"choice": "proposal" if improvements and not regressions else "original",
            "reason": item["reason"], "findings": deepcopy(findings)}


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
        self.physical_reconciliation = None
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

    def admit(self, base, terms, scenes, caption_context=None):
        key=digest(base)
        record=self.records.get(key)
        if record is None:
            snapshot={"discourse_terms":deepcopy(terms),"scene_observations":deepcopy(scenes),
                      "caption_context":deepcopy(caption_context)}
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
        if self.physical_reconciliation is not None:
            document["physical_reconciliation"]={"record":self.physical_reconciliation,
                                                  "sha256":digest(self.physical_reconciliation)}
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent,
                                             prefix="." + self.path.name + ".", delete=False) as handle:
                tmp = Path(handle.name)
                json.dump(document, handle, ensure_ascii=False, separators=(",", ":"))
                handle.flush()
                os.fsync(handle.fileno())
            tmp.replace(self.path)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)

    def entries(self, record, entries):
        record["entries"]=deepcopy(entries)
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
    return digest(body)


def _unique(pairs):
    result={}
    for key,value in pairs:
        if key in result:
            raise ValueError("duplicate_json_key:"+key)
        result[key]=value
    return result


def keyed_schema(ids, *, preferred=False, explicit_materiality=False, typed_adequacy=False):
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
        value["properties"]["allocation_adequacy"]=adequacy_schema()
        value["required"].append("allocation_adequacy")
    schema={"type":"object","properties":{"decisions":{"type":"object",
                "properties":{k:value for k in aliases},"required":list(aliases),
                "additionalProperties":False}},"required":["decisions"],"additionalProperties":False}
    return aliases,schema


def keyed_decisions(reply, aliases, *, schema=None, payload=None):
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
    if not isinstance(values,dict) or set(values)!=set(aliases):
        raise ValueError("invalid_keyed_comparison_ids")
    result={}
    for alias,item in values.items():
        uid=aliases[alias]
        if schema is not None and explicit_findings_schema(schema):
            if payload is None:
                raise ValueError("Explicit findings require exact comparison payload")
            actual, _, _ = comparison_ownership(payload, schema)
            if actual != aliases:
                raise ValueError("Comparison response owner mismatch")
            if not isinstance(item,dict) or not isinstance(item.get("findings"),list) or any(
                    not isinstance(f,dict) or "materiality" not in f for f in item["findings"]):
                raise ValueError("missing_explicit_finding_materiality")
            block = next(b for b in payload["ordered_passage"] if b.get("key")==alias)
            if typed_adequacy_schema(schema):
                from nvidia_transcribe.physical_authority import reduce_assessment
                result[uid]={"utterance_id":uid,**reduce_assessment(item,block.get("physical_contrast"))}
                continue
            # Read-only interpretation of the historical v6 observation.
            from nvidia_transcribe.allocation_physics import apply_measured_finding
            item = apply_measured_finding(item, block.get("physical_contrast"))
        result[uid]={"utterance_id":uid,**evaluate_findings(item)}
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
    return bool(values) and all("allocation_adequacy" in v["properties"] for v in values)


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


# Model-facing clarification only. No new response field or decision authority.
COMPARATIVE_ENTAILMENT_GUIDANCE = (
    " For each material relation, check what each exact English allocation actually conveys "
    "to a viewer. Use viewer-available preceding English for comprehension; source-only context "
    "can justify a reading but cannot supply meaning absent from English. Do not assume other "
    "proposals are delivered. A proposition in your rationale is not thereby present in the English. "
    "Assess separately any clear relation and any unresolved identity, quantity or other detail; "
    "do not transfer uncertainty between them. Distinguish awkward but recoverable syntax "
    "from wording that materially obscures a relation or imposes a substantial reading burden. "
    "For consequential readability, state the concrete misunderstanding, loss of recoverability "
    "or comprehension burden caused by the wording, not just the grammatical defect. "
    "Retain consequential readability and meaning vetoes for genuine harm; do not infer "
    "physical reading-pressure gain or excuse unsupported specificity. "
)


def comparison_instruction_identity():
    return digest(COMPARATIVE_ENTAILMENT_GUIDANCE)


def refine_comparison_instruction(messages, schema):
    """One matched ordinary-comparison instruction change; no allocation edits.

    The same transformation is used for live candidate construction and offline
    fixed-pair preparation. Reject ambiguous, already-treated or nonordinary
    preimages instead of silently changing a different comparison policy.
    """
    if preferred_schema(schema) or not explicit_findings_schema(schema):
        raise ValueError("Expected explicit ordinary comparison for entailment refinement")
    if (not messages or messages[0].get("role") != "system"
            or messages[-1].get("role") != "user"):
        raise ValueError("Invalid comparison message order")
    comparison_ownership(json.loads(messages[-1]["content"]), schema)
    system = messages[0]["content"]
    if (system.count(CURRENT_FINDINGS_BINDING) != 1
            or system.count(ALLOCATION_GUIDANCE) != 1
            or COMPARATIVE_ENTAILMENT_GUIDANCE in system):
        raise ValueError("Comparison entailment instruction identity mismatch")
    alternate = deepcopy(messages)
    alternate[0]["content"] = system.replace(
        ALLOCATION_GUIDANCE, ALLOCATION_GUIDANCE + COMPARATIVE_ENTAILMENT_GUIDANCE, 1)
    return alternate


def validate_comparison_instruction(messages):
    """Current-policy resume must contain the exact admitted instruction once."""
    system = messages[0]["content"]
    if (messages[0].get("role") != "system"
            or system.count(COMPARATIVE_ENTAILMENT_GUIDANCE) != 1
            or system.count(ALLOCATION_GUIDANCE + COMPARATIVE_ENTAILMENT_GUIDANCE) != 1
            or system.count(CURRENT_FINDINGS_BINDING) != 1):
        raise ValueError("Native progress comparison instruction mismatch")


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


def strengthen_comparison(messages, schema, *, measurements=None, binding_authority=False):
    """Canonical representation change, shared by ordinary review and matched trials."""
    alternate=deepcopy(messages)
    data=json.loads(alternate[-1]["content"])
    aliases, _, _ = comparison_ownership(data,schema)
    if preferred_schema(schema) or explicit_findings_schema(schema):
        raise ValueError("Expected ordinary pre-strengthening comparison")
    typed=bool(measurements) and binding_authority
    _, current=keyed_schema(list(aliases.values()),explicit_materiality=True,typed_adequacy=typed)
    for block in data["ordered_passage"]:
        if block.get("atomic") is True:
            block["joined_english"]=joined_english(block["constituents"])
        if "key" in block and aliases[block["key"]] in (measurements or {}):
            block["physical_contrast"]=deepcopy(measurements[aliases[block["key"]]])
    system=alternate[0]["content"]
    if system.count(FINDINGS_BINDING)!=1:
        raise ValueError("Comparison findings instruction identity")
    alternate[0]["content"]=system.replace(FINDINGS_BINDING,CURRENT_FINDINGS_BINDING,1)+ALLOCATION_GUIDANCE
    if any("physical_contrast" in b for b in data["ordered_passage"]):
        alternate[0]["content"]+=TYPED_PHYSICAL_GUIDANCE if typed else MEASURED_GUIDANCE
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
                           ("source_text", "machine_translation", "proposed_translation"))):
                raise ValueError("Invalid or duplicate comparison row")
            seen.add(row["utterance_id"])
            members.append(row["utterance_id"])
            rows.append(row)
        if block.get("context_only") is not True:
            if explicit and block["atomic"] and block["joined_english"] != joined_english(constituents):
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
    keys = schema["properties"]["decisions"]["required"]
    if len(keys) != len(set(keys)) or list(aliases) != keys or list(schema["properties"]["decisions"]["properties"]) != keys:
        raise ValueError("Comparison schema/ownership mismatch")
    expected_aliases, expected_schema = keyed_schema([aliases[key] for key in keys],
                                                     preferred=preferred_schema(schema),
                                                     explicit_materiality=explicit,typed_adequacy=typed)
    if aliases != expected_aliases or schema != expected_schema:
        raise ValueError("Invalid comparison schema or alias identity")
    return aliases, rows, members_by_owner


def comparison_messages(messages, ids, *, recovery=False, preferred=False, accessibility=False,
                        measurements=None):
    """Bind each decision directly to ordered exact alternatives and context."""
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
        + allocation_contrast.comparison_guidance(data, accessibility=accessibility)
        + "Avoid repeated whitespace and long reasoning in the final answer."
        + (" This is a bounded recovery subset; judge only its keys." if recovery else ""))
    alternate,schema=strengthen_comparison(alternate,schema,measurements=measurements,binding_authority=True)
    alternate=refine_comparison_instruction(alternate,schema)
    return alternate,aliases,schema

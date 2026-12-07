"""Private, bounded novel fixed-alternative preparation. No comparator POST.

Reuse the canonical MOSS/MT/proposal stages; intercept only the already validated
native comparison call at the client boundary. No fabricated completion, verdict,
production output, or reference-bearing generation input.
"""
from copy import deepcopy
import json
import math
from pathlib import Path

from nvidia_transcribe import connected_units, translation_review as review
from nvidia_transcribe.basalt_messages_client import wire_body, canonical, sha
from nvidia_transcribe.media import probe_media, compute_file_sha256
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.moss_recording import process_moss_media, validate_moss_contract
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.refinement import GlossaryConfig
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.review_execution import (comparison_ownership, keyed_decisions,
                                               keyed_schema, _unique, MAX_FINDING_TEXT)
from nvidia_transcribe.review_uncertainty import bind_review_uncertainty
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig, StageInference
from nvidia_transcribe.specialist_translation import validate_translated_rows
from nvidia_transcribe.translation import TranslationConfig, translate_utterances
from scripts.semantic_evidence import admit_source, frozen, private_bundle, CASE_SCHEMA
from scripts.comparison_order_diagnostic import durable_write

PLAN_SCHEMA = "nemovox-novel-comparison-plan/v1"
INPUT_SCHEMA = "nemovox-novel-comparison-inputs/v1"
LABEL_SCHEMA = "nemovox-novel-proposition-labels/v1"
LANGS = ("fr", "ja", "zh")
MAX_SECONDS = 180
MAX_ROWS = 48
TARGET_ROWS = 12
PROPOSAL_CALLS = 2
CAP = 8192
EXPOSED_MEDIA = {
    "954cbeb0f59d0cad438e43f41c5faed8764b51a4b377b99db7b04c47a1f6cfdf",
    "f9c73596d3c386928e4704657af4755f71ee592f3089da7bea41dbbb9e59be94",
}
KINDS = ("participant_role", "predicate", "polarity_scope", "condition_modality",
         "quantity_time", "speech_act", "entity_terminology", "idiom_pragmatics",
         "discourse_continuity", "readability", "other")
MATERIALITY = ("material", "immaterial", "uncertain")
STATUSES = ("supported", "deficient", "uncertain")
EXTRA = ("criterion_type", "materiality", "original_basis", "proposal_basis")
GUIDANCE = (
    " For each owned allocation use criterion for one specific source proposition "
    "or concrete readability criterion, not a broad category. criterion_type identifies "
    "its kind; multiple distinct propositions can share that kind. source_basis states "
    "the actual source/context evidence and its limits. original_basis and proposal_basis "
    "state separately what the EXACT respective rendering conveys or omits, not an "
    "imagined correction. Compare these two entailments against the SAME proposition. "
    "If both omit a detail, do not call it a newly introduced omission. If evidence "
    "cannot distinguish a fact or entity, mark that criterion uncertain rather than "
    "supported by plausibility. materiality describes the consequence for intended "
    "meaning or usable subtitle readability (material, immaterial, uncertain); "
    "it does not change the application's existing strict selection rule. "
    "Return all applicable material contrasts and any concrete new readability defect; "
    "do not assert a defect solely for legitimate wording variation. "
    "Stay inside the current owner, including all its atomic constituents; context "
    "may support a finding but is never a separate owner."
)


def read_json(data):
    return json.loads(data, object_pairs_hook=_unique)


def structured_schema(base):
    schema = deepcopy(base)
    for value in schema["properties"]["decisions"]["properties"].values():
        item = value["properties"]["findings"]["items"]
        # keyed_schema shares one value instance among keys; update only once.
        if "criterion_type" in item["properties"]:
            continue
        item["properties"].update(
            criterion_type={"type": "string", "enum": list(KINDS)},
            materiality={"type": "string", "enum": list(MATERIALITY)},
            original_basis={"type": "string"}, proposal_basis={"type": "string"})
        item["required"].extend(EXTRA)
    return schema


def representation_arms(messages, schema):
    """A exact canonical comparison; B order-only; D structured findings on B."""
    payload = read_json(messages[-1]["content"])
    aliases, rows, members = comparison_ownership(payload, schema)
    keys = list(schema["properties"]["decisions"]["properties"])
    if keys != schema["properties"]["decisions"]["required"]:
        raise ValueError("Noncanonical schema order")
    if messages[-1]["content"] != json.dumps(payload, ensure_ascii=False, separators=(",", ":")):
        raise ValueError("Noncanonical comparison serialization")
    a = {"messages": deepcopy(messages), "schema": deepcopy(schema)}
    b = deepcopy(a)
    modified = deepcopy(payload)
    owned = [x for x in modified["ordered_passage"] if "key" in x]
    old_keys = [x["key"] for x in owned]
    for key, block in zip(keys, owned, strict=True):
        block["key"] = key
    b["messages"][-1]["content"] = json.dumps(modified, ensure_ascii=False, separators=(",", ":"))
    new_aliases, new_rows, new_members = comparison_ownership(modified, schema)
    if (new_aliases != {k: aliases[old] for k, old in zip(keys, old_keys, strict=True)}
            or new_rows != rows or new_members != members):
        raise ValueError("Alignment changed allocation")
    d = deepcopy(b)
    d["schema"] = structured_schema(b["schema"])
    d["messages"][0]["content"] += GUIDANCE
    return {"A": a, "B": b, "D": d}, members


def decode_structured(reply, aliases, schema):
    """Validate extra diagnostic fields, then use the unchanged production evaluator.

    Neither the added type nor materiality nor alternative basis participates in
    selection. Preserve the original extended findings separately for assessment.
    """
    _, base = keyed_schema([aliases[key] for key in schema["properties"]["decisions"]["required"]])
    if schema != structured_schema(base):
        raise ValueError("Structured response schema mismatch")
    choices = reply.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or choices[0].get("finish_reason") != "stop":
        raise ValueError("Incomplete structured comparison")
    parsed = read_json(choices[0]["message"]["content"])
    if not isinstance(parsed, dict) or set(parsed) != {"decisions"}:
        raise ValueError("Invalid structured envelope")
    values = parsed["decisions"]
    if not isinstance(values, dict) or set(values) != set(aliases):
        raise ValueError("Invalid structured keys")
    projection = deepcopy(parsed)
    extended = {}
    for key, item in values.items():
        if not isinstance(item, dict) or set(item) != {"findings", "reason"} or not isinstance(item["findings"], list):
            raise ValueError("Invalid structured decision")
        for i, f in enumerate(item["findings"]):
            if (not isinstance(f, dict)
                    or set(f) != {"dimension", "criterion", "source_basis", "original", "proposal", *EXTRA}
                    or f["criterion_type"] not in KINDS or f["materiality"] not in MATERIALITY
                    or (f["criterion_type"] == "readability") != (f["dimension"] == "readability")
                    or any(not isinstance(f[k], str) or not f[k].strip() or len(f[k]) > MAX_FINDING_TEXT
                           for k in ("original_basis", "proposal_basis"))):
                raise ValueError("Invalid structured finding")
            for field in EXTRA:
                del projection["decisions"][key]["findings"][i][field]
        extended[aliases[key]] = deepcopy(item)
    normalized = deepcopy(reply)
    normalized["choices"][0]["message"]["content"] = json.dumps(projection, ensure_ascii=False)
    return keyed_decisions(normalized, aliases), extended


def first_complete_batch(rows):
    """Select earliest contiguous complete connected groups; no output-based search."""
    groups = connected_units.groups(rows)
    selected = []
    for group in groups:
        if len(selected) + len(group) > TARGET_ROWS:
            break
        selected.extend(group)
    if not selected or selected != list(range(len(selected))):
        raise ValueError("No bounded complete first batch")
    return [connected_units.uid(rows[i]) for i in selected]


class ComparisonPrepared(BaseException):
    """Intentional non-production stop before comparison dispatch."""


class PreparationLimit(BaseException):
    """Hard budget/route stop; never caught as a retryable review error."""


class CaptureClient:
    def __init__(self, client):
        self.client = client
        self.proposal_calls = 0
        self.captured = None
        self.attempts = []

    def __getattr__(self, name):
        return getattr(self.client, name)

    def complete(self, **kwargs):
        fmt = kwargs.get("response_format") or {}
        schema = fmt.get("schema") or {}
        fields = set(schema.get("properties") or {})
        if set(fmt)!={"type","schema"} or fmt["type"]!="json_schema" or kwargs.get("strict_reasoning_effort") is not True:
            raise PreparationLimit("Explicit native schema and strict controls required")
        if fields == {"decisions"}:
            if self.captured is not None:
                raise PreparationLimit("Duplicate comparison capture")
            payload = read_json(kwargs["messages"][-1]["content"])
            comparison_ownership(payload, schema)
            if (kwargs.get("max_tokens") != CAP or kwargs.get("thinking_budget") != 1024
                    or kwargs.get("reasoning_effort") != "xhigh" or kwargs.get("temperature") != 0
                    or kwargs.get("retry_max_tokens") is not None):
                raise PreparationLimit("Comparison settings drift")
            self.captured = deepcopy(kwargs)
            raise ComparisonPrepared()
        if (fields != {"reviews"} or self.proposal_calls >= PROPOSAL_CALLS
                or kwargs.get("max_tokens") != CAP or kwargs.get("thinking_budget") != 2048
                or kwargs.get("reasoning_effort") != "xhigh" or kwargs.get("temperature") != 0
                or kwargs.get("retry_max_tokens") is not None):
            raise PreparationLimit("Unadmitted preparation call")
        self.proposal_calls += 1
        result = self.client.complete(**kwargs)
        attempts = result["_client_request_diagnostics"]["completion_attempts"]
        self.attempts.extend(deepcopy(attempts))
        if len(attempts) != 1:
            raise PreparationLimit("Unexpected physical proposal count")
        return result


def frozen_cases(language, media_sha, arms, rows, selected):
    """Build assessment-only views from actual wire allocations, not decisions."""
    payload = read_json(arms["A"]["messages"][-1]["content"])
    aliases, passage, members = comparison_ownership(payload, arms["A"]["schema"])
    if [r["utterance_id"] for r in passage] != selected:
        raise ValueError("Captured target passage does not cover frozen first batch")
    by_id = {connected_units.uid(r): r for r in rows}
    for wire in passage:
        row = by_id[wire["utterance_id"]]
        expected = {"source_text": row["source_text"], "machine_translation": row["machine_translated_text"],
                    "speaker": row.get("speaker_id") or row.get("global_speaker_id"),
                    "start": row.get("source_start"), "end": row.get("source_end")}
        if any(k not in wire or wire[k] != v for k, v in expected.items()):
            raise ValueError("Captured source/primary/speaker/timing mismatch")
        if not wire["proposed_translation"].strip():
            raise ValueError("Empty proposal")
    cases, mapping = [], {}
    # Include contextual SOURCE only; no prior verdict, rationale, or label.
    source_context = [{"id":connected_units.uid(r), "text":r["source_text"],
                       "speaker_id":r.get("speaker_id"), "start":r.get("source_start"),
                       "end":r.get("source_end")} for r in rows]
    ref = digest(arms["A"])
    for block in payload["ordered_passage"]:
        if "key" not in block:
            continue
        owner = aliases[block["key"]]
        cid = digest({"recording": media_sha, "request": ref, "owner": owner})
        allocation = block["constituents"]
        order = ("proposed_translation","machine_translation") if int(cid[-1],16)%2 else (
                 "machine_translation","proposed_translation")
        cases.append({"case_id":cid, "language":language,
                      "source":[{"id":r["utterance_id"],"text":r["source_text"],"speaker_id":r["speaker"],
                                 "start":r["start"],"end":r["end"]} for r in allocation],
                      "A":[r[order[0]] for r in allocation], "B":[r[order[1]] for r in allocation]})
        mapping[cid] = {"owner":owner, "members":members[owner],
                        "A":"primary" if order[0]=="machine_translation" else "proposal",
                        "B":"primary" if order[1]=="machine_translation" else "proposal"}
    return {"schema":CASE_SCHEMA,"cases":cases,"source_context":source_context}, mapping


def validate_labels(cases, labels, case_sha):
    """Admission structure only: actual competence and independence are adjudicated by Central."""
    if labels.get("schema") != LABEL_SCHEMA or labels.get("cases_sha256") != case_sha:
        raise ValueError("Novel assessment binding mismatch")
    assessor = labels.get("assessor")
    if (not isinstance(assessor, dict) or set(assessor) != {"id","competence","independence","evidence_scope"}
            or any(not isinstance(v,str) or not v.strip() for v in assessor.values())):
        raise ValueError("Missing assessor provenance")
    expected = {c["case_id"] for c in cases["cases"]}
    if len(expected)!=len(cases["cases"]) or not isinstance(labels.get("labels"),list):
        raise ValueError("Duplicate case or invalid labels")
    seen = set()
    grades = ("adequate","material_defect","critical_defect","uncertain","unavailable")
    for item in labels["labels"]:
        if (set(item) != {"case_id","A","B","source_assessment","propositions","rationale"}
                or item["case_id"] not in expected or item["case_id"] in seen
                or item["A"] not in grades or item["B"] not in grades
                or item["source_assessment"] not in ("supported","uncertain","unavailable")
                or not isinstance(item["rationale"],str) or not item["rationale"].strip()
                or not isinstance(item["propositions"],list) or not item["propositions"]):
            raise ValueError("Invalid novel assessment")
        seen.add(item["case_id"])
        props = set()
        for p in item["propositions"]:
            if (not isinstance(p,dict) or set(p)!={"criterion_type","proposition","source_basis","materiality","A","B"}
                    or p["criterion_type"] not in KINDS or p["materiality"] not in MATERIALITY
                    or p["A"] not in STATUSES or p["B"] not in STATUSES
                    or any(not isinstance(p[k],str) or not p[k].strip() for k in ("proposition","source_basis"))):
                raise ValueError("Invalid proposition assessment")
            key = " ".join(p["proposition"].casefold().split())
            if key in props:
                raise ValueError("Duplicate proposition")
            props.add(key)
    return {"labeled":len(seen), "unlabeled_case_ids":sorted(expected-seen),
            "scope":"structural_labels_not_independent_truth_certification"}


def admit_native_source(contract, item):
    # Do not import retired translation/review fields or other selected outputs
    # as if they were the original recording contract.
    if (any(k in contract for k in ("translation","translation_review","source_interpretation","validation_overlay"))
            or any(any(k in row for k in ("machine_translated_text","translation_review_status","mt_receipt"))
                   for row in contract["utterances"])
            or contract["source"]["selected_audio_stream"] != item["audio_stream"]):
        raise ValueError("Expected original native recording and exact audio stream")
    validate_moss_contract(contract, media_path=item["media"], source_language=item["language"])


def admit_plan(plan):
    if set(plan) not in ({"schema","recordings"}, {"schema","recordings","omitted"}) or plan["schema"] != PLAN_SCHEMA:
        raise ValueError("Invalid novel preparation plan")
    records = plan["recordings"]
    omitted = plan.get("omitted", {})
    if (not isinstance(records,list) or not records or not isinstance(omitted,dict)
            or any(k not in LANGS or not isinstance(v,str) or not v.strip() for k,v in omitted.items())
            or [r["language"] for r in records] != [lang for lang in LANGS if lang not in omitted]):
        raise ValueError("Require one frozen recording per non-omitted FR/JA/ZH in order")
    hashes = set()
    for item in records:
        if set(item) != {"language","media","media_sha256","audio_stream","recording_contract",
                        "recording_contract_sha256","selection_basis"}:
            raise ValueError("Invalid recording plan entry")
        if (type(item["audio_stream"]) is not int or item["audio_stream"]<0
                or not isinstance(item["selection_basis"],str) or not item["selection_basis"].strip()
                or item["media_sha256"] in EXPOSED_MEDIA or item["media_sha256"] in hashes
                or bool(item["recording_contract"]) != bool(item["recording_contract_sha256"])
                or item["language"]!="fr" and not item["recording_contract"]):
            raise ValueError("Invalid novelty, source or stream plan")
        hashes.add(item["media_sha256"])
        media = Path(item["media"])
        if compute_file_sha256(media) != item["media_sha256"]:
            raise ValueError("Media digest mismatch")
        info = probe_media(media, audio_stream_index=item["audio_stream"])
        if not math.isfinite(info.duration_s) or not 0 < info.duration_s <= MAX_SECONDS:
            raise ValueError("Recording duration exceeds preparation bound")
        if item["recording_contract"]:
            contract = read_json(frozen(item["recording_contract"],item["recording_contract_sha256"]))
            admit_native_source(contract, item)
            if not 1 <= len(contract["utterances"]) <= MAX_ROWS:
                raise ValueError("Retained recording row count exceeds bound")
    return records


def prepare_one(item, registry, output):
    output.mkdir(mode=0o700)
    manager = ModelLifecycle()
    gl = GlossaryConfig()
    lang = item["language"]
    receipt = {"language":lang,"media_sha256":item["media_sha256"],"status":"incomplete",
               "comparison_posts":0,"proposal_attempts":[]}
    try:
        if compute_file_sha256(Path(item["media"])) != item["media_sha256"]:
            raise ValueError("Media changed since plan admission")
        if item["recording_contract"]:
            original = frozen(item["recording_contract"],item["recording_contract_sha256"])
            contract = read_json(original)
        else:
            result = process_moss_media(item["media"],output_dir=output/"asr",resource=registry.resolve("asr",require_local_paths=True),
                       lifecycle=manager,source_language=lang,audio_stream_index=item["audio_stream"],resume=False)
            original = Path(result["contract_path"]).read_bytes()
            contract = read_json(original)
        admit_native_source(contract,item)
        if not 1 <= len(contract["utterances"]) <= MAX_ROWS:
            raise ValueError("Native row count exceeds bound")
        durable_write(output/"source.contract.json",original)
        rows = bind_review_uncertainty([{**row,"refined_text":row["source_text"]}
                       for row in contract["utterances"]],contract.get("source_quality"))
        resources = {role:registry.resolve(role,require_local_paths=True) for role in ("primary_translation","fallback_translation")}
        mt_cfg = TranslationConfig(backend="specialist",style="natural",target_language="en",
                  resource_fingerprint=resources["primary_translation"].fingerprint(),connected_hypotheses=True)
        rows, mt = translate_utterances(rows,source_language=lang,config=mt_cfg,glossary=gl,
                    lifecycle=manager,specialist_resources=resources,checkpoint_path=output/"mt.checkpoint.json",resume=False)
        validate_translated_rows(rows,mt)
        durable_write(output/"primary.contract.json",{**contract,"utterances":rows,"translation":mt})
        selected = first_complete_batch(rows)
        resource = registry.resolve("translation_review",require_local_paths=True)
        sem = SemanticProcessingConfig(proposal=StageInference("xhigh",2048,CAP),
                                       comparison=StageInference("xhigh",1024,CAP))
        cfg = review.TranslationReviewConfig(profile="balanced",style="natural",base_url=resource.endpoint,
                    model=resource.model,resource_fingerprint=resource.fingerprint(),wire_protocol="basalt_messages",
                    thinking_budget=2048,reasoning_effort="xhigh",max_tokens=CAP,timeout_s=120.,
                    max_evidence_requests_per_batch=0,semantic_processing=sem,batch_size=TARGET_ROWS)
        ck = output/"proposal.checkpoint.json"
        capture = None
        with managed_text_client(manager,resource,timeout_s=120.,reasoning_effort="xhigh",
                                 wire_protocol="basalt_messages") as client:
            capture = CaptureClient(client)
            receipt["review_runtime"] = client.execution_receipt
            try:
                _, summary = review.review_translated_utterances(rows,source_language=lang,config=cfg,
                      glossary=gl,text_client=capture,checkpoint_path=ck,resume=False,
                      target_utterance_ids=set(selected))
            except ComparisonPrepared:
                summary = None
            finally:
                receipt["proposal_attempts"] = capture.attempts
        if capture.captured is None:
            # Never select a different batch because the first has no changed proposal.
            receipt["status"] = "no_comparison_captured"
            receipt["review_status"] = summary.get("status") if summary else None
            return receipt
        if not ck.is_file():
            raise ValueError("Missing durable proposal progress")
        from nvidia_transcribe.review_execution import ReviewProgress
        progress = ReviewProgress(ck,True)
        payload = read_json(capture.captured["messages"][-1]["content"])
        _, passage, _ = comparison_ownership(payload,capture.captured["response_format"]["schema"])
        records = [r for r in progress.records.values()
                   if r.get("entries") and set(r["entries"])==set(selected)]
        if len(records)!=1:
            raise ValueError("Captured batch lacks complete durable proposal binding")
        record = records[0]
        prop_ref = record["proposal_request_sha256"]
        prop = record["requests"][prop_ref]
        if digest(prop)!=prop_ref or prop["stage"] not in ("proposal","proposal_recovery"):
            raise ValueError("Invalid proposal receipt identity")
        for row in passage:
            if record["entries"][row["utterance_id"]]["corrected_text"] != row["proposed_translation"]:
                raise ValueError("Captured proposal differs from admitted entries")
        arms,members = representation_arms(capture.captured["messages"],capture.captured["response_format"]["schema"])
        cases,mapping = frozen_cases(lang,item["media_sha256"],arms,rows,selected)
        inputs = {"schema":INPUT_SCHEMA,"language":lang,"media_sha256":item["media_sha256"],
                  "controls":{"cap":CAP,"thinking_budget":1024,"effort":"xhigh","temperature":0,"retry":False},
                  "arms":arms,"members":members,"source_bound_proposal_request":prop_ref,
                  "wire_sha256":{name:sha(canonical(wire_body(arm["messages"],CAP,1024,"xhigh",
                                 {"type":"json_schema","schema":arm["schema"]},0.)[0])) for name,arm in arms.items()},
                  "production_admission":False,"execution_authorized":False}
        private_bundle(output/"frozen",{"matched-inputs.json":inputs,"assessment-cases.json":cases,
                    "case-mapping.json":mapping},
                    {"original-contract.json":original,
                     "primary.contract.json":(output/"primary.contract.json").read_bytes(),
                     "proposal.checkpoint.json":ck.read_bytes()})
        receipt.update(status="frozen",owners=len(cases["cases"]),selected_ids=selected,
                       geometry="aligned" if inputs["wire_sha256"]["A"]==inputs["wire_sha256"]["B"] else "mixed",
                       manifest_sha256=compute_file_sha256(output/"frozen/manifest.json"))
        return receipt
    finally:
        receipt["selected_model_stages"] = manager.selected_stages
        receipt["media_after_sha256"] = compute_file_sha256(Path(item["media"]))
        receipt["source_after_sha256"] = (compute_file_sha256(Path(item["recording_contract"]))
                                        if item["recording_contract"] else None)
        durable_write(output/"preparation-receipt.json",receipt)


def prepare_public(args):
    execution = admit_source(args.source_root,args.expected_commit)
    if not Path(__file__).resolve().is_relative_to(Path(args.source_root).resolve()/"scripts"):
        raise ValueError("Wrong novel preparation import")
    plan_bytes = frozen(args.plan,args.plan_sha256)
    plan = read_json(plan_bytes)
    records = admit_plan(plan)
    output = Path(args.output).absolute()
    parent = output.parent.resolve(strict=True)
    if any((p/".git").exists() for p in (parent,*parent.parents)):
        raise ValueError("Private preparation outside Git required")
    output = parent/output.name
    output.mkdir(mode=0o700)
    durable_write(output/"plan.json",plan_bytes)
    durable_write(output/"execution.json",execution)
    if not args.prepare:
        return 0
    if not args.model_resources:
        raise ValueError("Explicit registry required")
    registry = load_model_resources(args.model_resources)
    for role in ("primary_translation","fallback_translation","translation_review"):
        registry.resolve(role,require_local_paths=True)
    if any(not r["recording_contract"] for r in records):
        registry.resolve("asr",require_local_paths=True)
    completed = []
    # Each selected recording attempted once; do not replace a negative result.
    # Stop on hard error or ambiguous lifecycle boundary, not restart in new root.
    try:
        for item in records:
            result = prepare_one(item,registry,output/item["language"])
            completed.append({"language":item["language"],"status":result["status"]})
            if (result["media_after_sha256"]!=item["media_sha256"]
                    or result["source_after_sha256"]!=item["recording_contract_sha256"]):
                raise ValueError("Frozen original changed")
    except PreparationLimit as exc:
        raise RuntimeError("Bounded preparation stopped") from exc
    finally:
        durable_write(output/"summary.json",{"execution":execution,"completed":completed,
                    "comparison_posts":0,"omitted_languages":plan.get("omitted",{}),
                    "scored_execution_authorized":False})
    return 0 if all(x["status"]=="frozen" for x in completed) and len(completed)==3 else 1


def labels_public(args):
    case_bytes = frozen(args.cases,args.cases_sha256)
    cases = read_json(case_bytes)
    if cases.get("schema") != CASE_SCHEMA:
        raise ValueError("Unknown assessment case schema")
    labels = read_json(frozen(args.labels,args.labels_sha256))
    print(json.dumps(validate_labels(cases,labels,args.cases_sha256)))
    return 0

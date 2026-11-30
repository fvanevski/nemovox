"""Private matched review evaluation: freeze source-bound selections, then run each policy.

Uses the production review and managed lifecycle, never the embedded destination subtitle
stream. The historical policy can run this same driver using its own authenticated checkout.
A selective output is an experiment, not an ordinary complete-recording render.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import subprocess
import sys

from nvidia_transcribe import connected_units
from nvidia_transcribe import translation_review
from nvidia_transcribe.media import compute_file_sha256
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.moss_recording import validate_moss_contract
from nvidia_transcribe.presentation import admit_observations
from nvidia_transcribe.refinement import load_glossary
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.review_evidence import ReviewEvidenceProvider
from nvidia_transcribe.review_execution import SCHEMA as REVIEW_SCHEMA
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    path=Path(path)
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    temp.replace(path)


def verify(path, expected):
    actual=compute_file_sha256(Path(path))
    if actual!=expected:
        raise ValueError(f"Input digest mismatch: {Path(path).name}")
    return actual


def spread(values, limit):
    if len(values)<=limit:
        return values
    return [values[round(i*(len(values)-1)/(limit-1))] for i in range(limit)]


def select_targets(contract, windows, include, *, explicit_only=False):
    """Select mechanism controls without treating model status as semantic truth."""
    rows=contract["utterances"]
    by_id={connected_units.uid(r):r for r in rows}
    chosen=defaultdict(set)
    def add(uid, reason):
        if uid not in by_id:
            raise ValueError(f"Unknown occurrence {uid}")
        chosen[uid].add(reason)
    for uid in include:
        add(uid,"documented_development_case")
    for i,(lo,hi) in enumerate(windows):
        if not 0<=lo<hi<=contract["source"]["duration_s"]:
            raise ValueError("Invalid reserved comparison window")
        for uid,r in by_id.items():
            s,e=r.get("source_start"),r.get("source_end")
            if s is not None and e is not None and s<hi and e>lo:
                add(uid,f"reserved_comparison_window_{i+1}")
    if not explicit_only:
        # All small historic visual sets, or an ordered spread of larger sets;
        # include acoustic negatives without assuming that every query was wasteful.
        assessments=contract["translation_review"].get("evidence_assessments",[])
        for kind,limit in (("visual",8),("acoustic",3)):
            for item in spread([r for r in assessments if r.get("kind")==kind],limit):
                add(item["target_id"],f"prior_{kind}_acquisition")
                if item.get("reference_id") in by_id:
                    add(item["reference_id"],f"prior_{kind}_reference")
        rejected=[uid for uid,r in by_id.items() if r.get("translation_review_status","").startswith("review_rejected")]
        for uid in spread(rejected,5):
            add(uid,"comparative_rejection_control")
        gender=re.compile(r"\b(?:he|she|him|her|his|hers|they|them|their)\b",re.I)
        changed=[uid for uid,r in by_id.items() if any(ch in r["source_text"] for ch in "他她它")
                 and {x.casefold() for x in gender.findall(r["machine_translated_text"])}
                     !={x.casefold() for x in gender.findall(r["translated_text"])}]
        for uid in spread(changed,5):
            add(uid,"referent_change_candidate")
        variants=defaultdict(lambda:defaultdict(list))
        for term in contract["translation_review"].get("discourse_terms",[]):
            variants[term["source"]][term["english"].casefold()].append(term["accepted_target_id"])
        conflicts=[v for v in variants.values() if len(v)>1]
        for group in conflicts[:4]:
            for occurrences in list(group.values())[:4]:
                add(occurrences[0],"terminology_variant_control")
    # Include the full atomic candidate, even when a reserved window straddles it.
    for block in connected_units.groups(rows):
        ids=[connected_units.uid(rows[i]) for i in block]
        if any(uid in chosen for uid in ids):
            for uid in ids:
                if uid not in chosen:
                    add(uid,"connected_allocation_member")
    if not chosen:
        raise ValueError("Empty evaluation selection")
    return [{"id":uid,"reasons":sorted(chosen[uid])} for uid in by_id if uid in chosen]


def freeze(args):
    baseline=read(args.baseline)
    verify(args.baseline,args.baseline_sha256)
    source=baseline["source"]
    if source["content_sha256"]!=args.media_sha256:
        raise ValueError("Media identity does not match the retained contract")
    if baseline["translation_review"]["status"]!="completed":
        raise ValueError("Use an ordinary completed baseline")
    admit_observations(read(args.presentation),source)
    plan={"schema":"nemovox-semantic-evaluation/v1","baseline_sha256":args.baseline_sha256,
          "media_sha256":args.media_sha256,
          "presentation_sha256":compute_file_sha256(Path(args.presentation)),
          "windows":args.reserved_window,"selection":select_targets(baseline,args.reserved_window,args.include,
              explicit_only=args.explicit_only),
          "controls":{"context_max_bytes":args.context_max_bytes,"evidence_budget":args.evidence_budget,
                      "visual_max_frames":args.visual_max_frames,"visual_thinking_budget":args.visual_thinking_budget}}
    path=Path(args.plan)
    if path.exists():
        raise FileExistsError("Freeze once; use the same plan for both policies")
    path.parent.mkdir(parents=True,exist_ok=True)
    write(path,plan)
    print(json.dumps({"plan":str(path),"sha256":compute_file_sha256(path),
                      "selected":len(plan["selection"])}))
    return 0


def admit_baseline_contract(baseline, media=None):
    from nvidia_transcribe.source_recovery_runtime import validate_interpretation
    validate_interpretation(baseline)
    ledger = baseline.get("source_interpretation")
    native = {**baseline, "utterances":ledger["native_utterances"]} if ledger is not None else baseline
    validate_moss_contract(native, media_path=media)


def request_audit(checkpoint, selected_ids):
    """Inspect actual keyed requests; no inference and no semantic grading.

    Whole request digests bind the private original checkpoint. Omit the
    recording-wide dialogue from the portable projection, retaining its
    digest and coverage; never call a projection the full original request.
    """
    checkpoint = Path(checkpoint)
    doc = read(checkpoint)
    if doc.get("schema") != "native-review-progress/v3":
        raise ValueError("Expected current native review progress")
    requested = set(selected_ids)
    batches = []
    seen = set()
    systems = {}
    for batch_key, wrapped in doc["records"].items():
        record = wrapped["record"]
        if digest(record) != wrapped["sha256"] or record["base_sha256"] != batch_key:
            raise ValueError("Review progress digest mismatch in audit")
        entries = record.get("entries") or {}
        owners = sorted(requested.intersection(entries))
        # Exhausted/invalid proposals may have requests but no admitted
        # entries. Preserve their target binding and actual failure receipt.
        decoded = []
        attempted = set(owners)
        for key, request in record["requests"].items():
            if digest(request) != key:
                raise ValueError("Review request digest mismatch in audit")
            payload = json.loads(request["messages"][-1]["content"])
            attempted.update(t["utterance_id"] for t in payload.get("target_utterances", []))
            decoded.append((key, request, payload))
        attempted = sorted(requested.intersection(attempted))
        if not attempted:
            continue
        seen.update(owners)
        requests = []
        for key, request, payload in decoded:
            messages = request["messages"]
            recording = payload.pop("recording_context", None)
            context = None if recording is None else {
                "sha256": digest(recording), "representation": recording.get("representation"),
                "coverage": recording.get("coverage"),
                "included_occurrences": recording.get("included_occurrences")}
            system = messages[0]["content"]
            system_key = digest(system)
            systems[system_key] = system
            response = request["response"]
            encoded = json.dumps(response, ensure_ascii=False, separators=(",", ":"))
            requests.append({"request_sha256": key, "stage": request["stage"],
                "system_sha256": system_key, "schema_sha256": digest(request["schema"]),
                "recording_context": context, "payload_projection": payload,
                "response_sha256": digest(response),
                "response": response if len(encoded.encode("utf-8")) <= 65536 else None,
                "response_omitted_for_size": len(encoded.encode("utf-8")) > 65536,
                "transport_error": request.get("transport_error"),
                "diagnostics": request.get("diagnostics", {})})
        batches.append({"batch_key": batch_key, "record_sha256": wrapped["sha256"],
            "context_sha256": record["context_sha256"], "selected_ids": owners,
            "attempted_ids": attempted, "requests": requests,
            "entries": {uid: entries[uid] for uid in owners}})
    return {"schema": "nemovox-review-request-audit/v1",
            "checkpoint_sha256": compute_file_sha256(checkpoint),
            "selected_ids": sorted(requested), "missing_entry_ids": sorted(requested-seen),
            "system_prompts": systems, "batches": batches,
            "projection_only": True}


def run(args):
    root=Path(args.source_root).resolve()
    if not Path(translation_review.__file__).resolve().is_relative_to(root/"src"):
        raise ValueError("Wrong review implementation imported")
    current=subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()
    if current!=args.expected_commit:
        raise ValueError("Wrong evaluation source commit")
    actual_prompt = getattr(translation_review, "_NATIVE_PROMPT_VERSION", None)
    if args.expected_native_prompt_version and actual_prompt != args.expected_native_prompt_version:
        raise ValueError("Wrong native semantic prompt version")
    expected_schema="native-review-progress/v1" if args.policy=="reference" else "native-review-progress/v3"
    if REVIEW_SCHEMA!=expected_schema:
        raise ValueError("Wrong evaluation review policy")
    subprocess.run(["git","-C",str(root),"diff","--quiet","HEAD","--"],check=True)
    verify(args.plan,args.plan_sha256)
    plan=read(args.plan)
    if plan.get("schema")!="nemovox-semantic-evaluation/v1":
        raise ValueError("Unknown selection schema")
    verify(args.baseline,plan["baseline_sha256"])
    verify(args.presentation,plan["presentation_sha256"])
    baseline=read(args.baseline)
    admit_baseline_contract(baseline,args.media)
    if baseline["source"]["content_sha256"]!=plan["media_sha256"]:
        raise ValueError("Evaluation media mismatch")
    observations=admit_observations(read(args.presentation),baseline["source"])
    rows=baseline["utterances"]
    ids={r["id"] for r in plan["selection"]}
    if len(ids)!=len(plan["selection"]) or not ids<={connected_units.uid(r) for r in rows}:
        raise ValueError("Invalid selected occurrences")
    report=baseline["translation_review"]
    settings=report["review_policy"]
    resources=load_model_resources(args.model_resources)
    review=resources.resolve("translation_review",resource_name=args.review_resource)
    visual=(review if resources.visual_inherits_review and args.visual_resource is None else
            resources.resolve("visual_inspection",resource_name=args.visual_resource))
    acoustic=resources.resolve("asr",resource_name=args.asr_resource)
    if review.fingerprint()!=report["resource_fingerprint"]:
        raise ValueError("Review resource changed since baseline")
    for evidence in report.get("supplementary_evidence",[]):
        old=evidence.get("provider") or {}
        for key,res in (("visual_resource",visual),("acoustic_resource",acoustic)):
            if old.get(key) and old[key]!=res.fingerprint():
                raise ValueError(f"Evidence resource mismatch: {key}")
    gl=load_glossary(args.glossary)
    if gl.digest()!=report["glossary_digest"]:
        raise ValueError("Glossary changed since baseline")
    control=plan["controls"]
    cfg=TranslationReviewConfig(profile=report["profile"],style=report["style"],
        target_language=settings["target_language"],context_utterances_before=settings["context_before"],
        context_utterances_after=settings["context_after"],batch_size=report["batch_size"],
        base_url=review.endpoint,model=review.model,resource_fingerprint=review.fingerprint(),
        api_key=review.credential(),timeout_s=600.,max_tokens=settings["max_tokens"],
        use_json_schema=True,temperature=settings["temperature"],reasoning_effort=settings["reasoning_effort"],
        wire_protocol=settings["wire_protocol"],thinking_budget=settings["thinking_budget"],
        context_mode=report["recording_context_receipts"][0]["representation"],
        context_max_bytes=control["context_max_bytes"],max_evidence_requests_per_batch=control["evidence_budget"])
    out=Path(args.output_dir)
    out.mkdir(parents=True,exist_ok=True)
    manifest={"source_commit":current,"policy":args.policy,"review_schema":REVIEW_SCHEMA,
              "plan_sha256":args.plan_sha256,
              "review_resource":review.fingerprint(),"visual_resource":visual.fingerprint(),
              "acoustic_resource":acoustic.fingerprint(),"glossary_digest":gl.digest()}
    if args.expected_native_prompt_version:
        manifest["native_prompt_version"]=actual_prompt
    marker=out/"evaluation-inputs.json"
    if marker.exists() and read(marker)!=manifest:
        raise ValueError("Evaluation output directory belongs to another run")
    write(marker,manifest)
    manager=ModelLifecycle()
    with managed_text_client(manager,review,timeout_s=cfg.timeout_s,
                             reasoning_effort=cfg.reasoning_effort,wire_protocol=cfg.wire_protocol) as client:
        provider=ReviewEvidenceProvider(media_path=args.media,contract=baseline,lifecycle=manager,
            review_resource=review,visual_resource=visual,acoustic_resource=acoustic,
            review_client=client,max_frames=control["visual_max_frames"],
            visual_thinking_budget=control["visual_thinking_budget"],
            **({"presentation_observations":observations} if args.policy!="reference" else {}))
        result,summary=review_translated_utterances(rows,source_language=baseline["source_language"],
            config=cfg,glossary=gl,text_client=client,checkpoint_path=out/"translation-review.checkpoint.json",
            target_utterance_ids=ids,evidence_provider=provider)
    if len(result)!=len(rows):
        raise ValueError("Recording occurrence count changed")
    immutable=("id","source_text","source_start","source_end","speaker_id","machine_translated_text")
    selected=[]
    for old,new in zip(rows,result):
        if any(old.get(k)!=new.get(k) for k in immutable):
            raise ValueError("Source or primary MT changed")
        if connected_units.uid(old) in ids:
            selected.append({"id":connected_units.uid(old),"before":old,"after":new})
        elif old!=new:
            raise ValueError("Nonselected row changed")
    connected_units.validate_selected_units(result,require_complete=True)
    write(out/"selected-results.json",selected)
    write(out/"review-summary.json",summary)
    if args.request_audit:
        checkpoint=out/"translation-review.checkpoint.json"
        if checkpoint.is_file():
            audit=request_audit(checkpoint,ids)
            audit["binding"]=manifest
            write(out/"request-audit.json",audit)
            if summary["status"]=="completed" and audit["missing_entry_ids"]:
                raise ValueError("Completed selective review lacks auditable entries")
        elif summary["status"]=="completed":
            raise ValueError("Completed selective review lacks checkpoint")
    print(json.dumps({"selected":len(selected),"status":summary["status"],
                     "reviewed":summary["reviewed"],"api_calls":summary["api_calls"],
                     "elapsed_s":summary["elapsed_s"],"execution":summary.get("review_execution")}))
    return 0 if summary["status"]=="completed" and summary["reviewed"]==len(ids) else 1


def audit_public(args):
    """Project an existing public run's actual review requests, without inference."""
    ids = list(args.include)
    binding = {"checkpoint_sha256": verify(args.checkpoint, args.checkpoint_sha256)}
    if args.contract:
        if not args.contract_sha256:
            raise ValueError("Contract digest required")
        binding["contract_sha256"] = verify(args.contract, args.contract_sha256)
        rows = read(args.contract)["utterances"]
        ids.extend(connected_units.uid(row) for row in rows)
    elif args.contract_sha256:
        raise ValueError("Contract required with contract digest")
    if not ids or any(not isinstance(uid, str) or not uid for uid in ids):
        raise ValueError("Explicit occurrence IDs or a hashed contract required")
    audit = request_audit(args.checkpoint, set(ids))
    audit["binding"] = binding
    write(args.output, audit)
    return 0


def prepare_supplement_replay(checkpoint, request_sha256):
    """Authenticate a historical native exhaustion; construct only its alternate geometry."""
    doc = read(checkpoint)
    if doc.get("schema") != "native-review-progress/v3":
        raise ValueError("Expected native review progress")
    matches = []
    for batch_key, wrapped in doc["records"].items():
        record = wrapped["record"]
        if digest(record) != wrapped["sha256"] or record["base_sha256"] != batch_key:
            raise ValueError("Review progress digest mismatch")
        if request_sha256 in record["requests"]:
            matches.append(record)
    if len(matches) != 1:
        raise ValueError("Expected exactly one matching historical request")
    record = matches[0]
    request = record["requests"][request_sha256]
    if digest(request) != request_sha256 or request["stage"] != "evidence_proposal":
        raise ValueError("Expected authenticated initial supplementary request")
    original = {"choices": request["response"], "_client_request_diagnostics": request["diagnostics"]}
    if request.get("transport_error") or not translation_review._native_output_exhausted(original):
        raise ValueError("Expected genuine native output exhaustion")
    payload = json.loads(request["messages"][-1]["content"])
    targets = payload["target_utterances"]
    ids = [t["utterance_id"] for t in targets]
    receipts = payload["supplementary_observations"]
    choices = {t["utterance_id"]: sorted(translation_review._available_captions(t, receipts))
               for t in targets}
    if (not ids or len(set(ids)) != len(ids)
            or not set(ids) <= set(record.get("entries") or {})
            or "response_keys" in payload or choices != payload["admissible_caption_ids"]
            or not any(r.get("status") == "observed" for r in receipts)):
        raise ValueError("Historical supplementary ownership or evidence mismatch")
    messages, schema, aliases = translation_review._keyed_supplement_request(
        request["messages"], request["schema"], ids, choices, output_exhausted=True)
    return request, targets, receipts, messages, schema, aliases


def replay_supplement(args):
    """One private alternate request; no production progress or evidence mutation."""
    root = Path(args.source_root).resolve()
    if not Path(translation_review.__file__).resolve().is_relative_to(root / "src"):
        raise ValueError("Wrong review implementation imported")
    current = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if current != args.expected_commit:
        raise ValueError("Wrong replay source commit")
    subprocess.run(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--"], check=True)
    out = Path(args.output)
    if out.exists():
        raise ValueError("Replay output already exists")
    verify(args.checkpoint, args.checkpoint_sha256)
    verify(args.contract, args.contract_sha256)
    request, targets, receipts, messages, schema, aliases = prepare_supplement_replay(
        args.checkpoint, args.request_sha256)
    contract = read(args.contract)
    admit_baseline_contract(contract)
    rows = {connected_units.uid(r): r for r in contract["utterances"]}
    payload = json.loads(request["messages"][-1]["content"])
    rc = payload.get("recording_context") or {}
    cols = rc.get("columns") or []
    mt_col = cols.index("provisional_english") if "provisional_english" in cols else None
    rc_mt = ({d[0]: d[mt_col] for d in (rc.get("dialogue") or [])
              if isinstance(d, list) and len(d) > mt_col}
             if mt_col is not None else {})
    validation_targets = []
    for t in targets:
        row = rows[t["utterance_id"]]
        target_mt = t.get("machine_translation", rc_mt.get(t["utterance_id"]))
        if (row["source_text"] != t["source_text"]
                or row["machine_translated_text"] != target_mt):
            raise ValueError("Historical target source/MT mismatch")
        validation_targets.append({**t, "machine_translation": target_mt})
    report = contract["translation_review"]
    settings = report["review_policy"]
    review = load_model_resources(args.model_resources).resolve(
        "translation_review", resource_name=args.review_resource)
    if review.fingerprint() != report["resource_fingerprint"]:
        raise ValueError("Historical review resource mismatch")
    diagnostics = request["diagnostics"]
    attempts = diagnostics["completion_attempts"]
    max_tokens = settings["max_tokens"]
    if (settings["wire_protocol"] != "ninfer_messages"
            or diagnostics["thinking_budget_sent"] != settings["thinking_budget"]
            or diagnostics["reasoning_effort_sent"] != settings["reasoning_effort"]
            or not attempts or attempts[0]["max_tokens"] != max_tokens
            or attempts[-1]["max_tokens"] != max(max_tokens, translation_review.QUALITY_RETRY_TOKENS)):
        raise ValueError("Historical request settings mismatch")
    manager = ModelLifecycle()
    with managed_text_client(manager, review, timeout_s=600.,
                             reasoning_effort=settings["reasoning_effort"],
                             wire_protocol=settings["wire_protocol"]) as client:
        response = client.complete(messages=messages, max_tokens=max_tokens,
            temperature=settings["temperature"], thinking_budget=settings["thinking_budget"],
            reasoning_effort=settings["reasoning_effort"], strict_reasoning_effort=True,
            response_format={"type": "json_schema", "schema": schema},
            **({"retry_max_tokens": translation_review.QUALITY_RETRY_TOKENS}
               if max_tokens < translation_review.QUALITY_RETRY_TOKENS else {}))
    error = None
    validated = {}
    try:
        if (response.get("choices") or [{}])[0].get("finish_reason") != "stop":
            raise translation_review.ProposalDecisionError("incomplete_supplemented_proposal")
        validated = translation_review._native_proposals(response, validation_targets, aliases, supplemented=True)
        for t in validation_targets:
            translation_review._caption_references(validated[t["utterance_id"]], t, receipts)
    except translation_review.ProposalDecisionError as exc:
        error = str(exc)
        validated = {}
    projection = json.loads(messages[-1]["content"])
    recording = projection.pop("recording_context", None)
    result = {"schema": "nemovox-private-supplement-replay/v1",
              "source_commit": current, "native_policy": translation_review._NATIVE_PROMPT_VERSION,
              "checkpoint_sha256": args.checkpoint_sha256, "contract_sha256": args.contract_sha256,
              "original_request_sha256": args.request_sha256,
              "original_response_sha256": digest(request["response"]),
              "review_resource": review.fingerprint(), "settings": settings,
              "alternate_messages_sha256": digest(messages), "alternate_schema_sha256": digest(schema),
              "system_prompt": messages[0]["content"], "schema_projection": schema,
              "recording_context_sha256": digest(recording), "payload_projection": projection,
              "response": response.get("choices", []),
              "response_sha256": digest(response.get("choices", [])),
              "diagnostics": response.get("_client_request_diagnostics", {}),
              "validation_error": error, "validated_proposals": validated,
              "production_admission": False, "comparison_executed": False}
    verify(args.checkpoint, args.checkpoint_sha256)
    verify(args.contract, args.contract_sha256)
    write(out, result)
    return 1 if error else 0


def prepare_source_nomination_replay(checkpoint, request_sha256, contract,
                                     provider, evidence_budget, missed_id):
    """Reconstruct the exact historical abstention batch, not a selected answer."""
    doc=read(checkpoint)
    if doc.get("schema")!="native-review-progress/v3":
        raise ValueError("Expected native review progress")
    matches=[]
    for batch_key,wrapped in doc["records"].items():
        record=wrapped["record"]
        if digest(record)!=wrapped["sha256"] or record["base_sha256"]!=batch_key:
            raise ValueError("Review progress digest mismatch")
        if request_sha256 in record["requests"]:
            matches.append(record)
    if len(matches)!=1:
        raise ValueError("Expected exactly one matching historical request")
    record=matches[0]
    request=record["requests"][request_sha256]
    if (digest(request)!=request_sha256 or record.get("proposal_request_sha256")!=request_sha256
            or request["stage"] not in ("proposal","proposal_recovery")
            or request.get("transport_error")
            or (request.get("response") or [{}])[0].get("finish_reason")!="stop"):
        raise ValueError("Expected admitted completed historical initial proposal")
    payload=json.loads(request["messages"][-1]["content"])
    by_id={connected_units.uid(row):translation_review._entry(row,i)
           for i,row in enumerate(contract["utterances"])}
    targets=payload["target_utterances"]
    rows=payload["context_before"]+targets+payload["context_after"]
    for row in rows:
        canonical=by_id.get(row["utterance_id"])
        if canonical is None or row!={k:v for k,v in canonical.items() if k!="machine_translation"}:
            raise ValueError("Historical source context mismatch")
    if (record["snapshot"]["caption_context"]!=payload["caption_context"]
            or provider.caption_context(rows,[])!=payload["caption_context"]):
        raise ValueError("Historical routing context mismatch")
    initial=translation_review._native_proposals({"choices":request["response"]},
        [by_id[t["utterance_id"]] for t in targets],payload.get("response_keys"),
        require_advisory=True,allow_evidence=True,reference_ids=set(by_id),
        allow_visual=translation_review._visual_nomination_allowed(payload["caption_context"]))
    if (missed_id not in initial or initial[missed_id]["evidence_request"]["kind"]!="none"):
        raise ValueError("Expected historical abstention on specified occurrence")
    spec=translation_review._source_nomination_spec(payload,initial,provider,
        evidence_budget,contract.get("source_language"))
    if spec is None or missed_id not in spec["aliases"].values():
        raise ValueError("Historical abstention is not screen-eligible")
    return request,initial,spec


def replay_nomination(args):
    """One diagnostic source-only request, never a production checkpoint or acquisition."""
    import httpx
    from nvidia_transcribe.review_execution import ReviewProgress
    root=Path(args.source_root).resolve()
    if not Path(translation_review.__file__).resolve().is_relative_to(root/"src"):
        raise ValueError("Wrong review implementation imported")
    current=subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()
    if current!=args.expected_commit or translation_review._NATIVE_PROMPT_VERSION!=args.expected_native_prompt_version:
        raise ValueError("Wrong nomination replay source or policy")
    subprocess.run(["git","-C",str(root),"diff","--quiet","HEAD","--"],check=True)
    out=Path(args.output)
    if out.exists():
        raise ValueError("Replay output already exists")
    bindings=[(args.checkpoint,args.checkpoint_sha256),(args.contract,args.contract_sha256),
              (args.presentation,args.presentation_sha256)]
    for path,expected in bindings:
        verify(path,expected)
    contract=read(args.contract)
    admit_baseline_contract(contract,args.media)
    if contract["translation_review"]["status"]!="completed":
        raise ValueError("Expected completed historical contract")
    report=contract["translation_review"]
    settings=report["review_policy"]
    resources=load_model_resources(args.model_resources)
    review=resources.resolve("translation_review",resource_name=args.review_resource)
    visual=(review if resources.visual_inherits_review and args.visual_resource is None
            else resources.resolve("visual_inspection",resource_name=args.visual_resource))
    acoustic=resources.resolve("asr",resource_name=args.asr_resource)
    if review.fingerprint()!=report["resource_fingerprint"]:
        raise ValueError("Historical review resource mismatch")
    if not 1<=args.evidence_budget<=12:
        raise ValueError("Invalid evidence budget")
    observations=admit_observations(read(args.presentation),contract["source"])
    manager=ModelLifecycle()
    # Construction validates static media/stream routing; no collect call.
    provider=ReviewEvidenceProvider(media_path=args.media,contract=contract,lifecycle=manager,
        review_resource=review,visual_resource=visual,acoustic_resource=acoustic,review_client=None,
        max_frames=args.visual_max_frames,visual_thinking_budget=args.visual_thinking_budget,
        presentation_observations=observations)
    original,initial,spec=prepare_source_nomination_replay(
        args.checkpoint,args.request_sha256,contract,provider,args.evidence_budget,args.missed_id)
    diagnostics=original["diagnostics"]
    attempts=diagnostics["completion_attempts"]
    if (settings["wire_protocol"]!="ninfer_messages"
            or diagnostics["thinking_budget_sent"]!=settings["thinking_budget"]
            or diagnostics["reasoning_effort_sent"]!=settings["reasoning_effort"]
            or not attempts or attempts[0]["max_tokens"]!=settings["max_tokens"]):
        raise ValueError("Historical request settings mismatch")
    with managed_text_client(manager,review,timeout_s=600.,
                             reasoning_effort=settings["reasoning_effort"],
                             wire_protocol=settings["wire_protocol"]) as client:
        try:
            response=client.complete(messages=spec["messages"],max_tokens=settings["max_tokens"],
                temperature=settings["temperature"],thinking_budget=settings["thinking_budget"],
                reasoning_effort=settings["reasoning_effort"],strict_reasoning_effort=True,
                response_format={"type":"json_schema","schema":spec["schema"]})
        except httpx.HTTPError as exc:
            if not translation_review.retryable_review_transport(exc):
                raise
            response={"transport_error":{"type":type(exc).__name__,"reason":str(exc)[:500]}}
    progress=ReviewProgress(None,False)
    state={"requests":{}}
    ref=progress.request(state,"source_nomination",spec["messages"],spec["schema"],response)
    state["source_nomination_request_sha256"]=ref
    effective,summary=translation_review._resolve_source_nomination(initial,spec,state)
    for path,expected in bindings:
        verify(path,expected)
    write(out,{"schema":"nemovox-private-nomination-replay/v1","source_commit":current,
        "native_policy":translation_review._NATIVE_PROMPT_VERSION,
        "checkpoint_sha256":args.checkpoint_sha256,"contract_sha256":args.contract_sha256,
        "presentation_sha256":args.presentation_sha256,"original_request_sha256":args.request_sha256,
        "original_response_sha256":digest(original["response"]),"provider":provider.identity,
        "settings":settings,"request_sha256":ref,"request":state["requests"][ref],
        "initial_nominations":{uid:item["evidence_request"] for uid,item in initial.items()},
        "effective_nominations":{uid:item["evidence_request"] for uid,item in effective.items()},
        "screen":summary,"missed_id":args.missed_id,
        "production_admission":False,"acquisition_executed":False,"comparison_executed":False})
    return 0 if summary["status"]=="completed" else 1


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    f=sub.add_parser("freeze")
    for name in ("baseline","baseline-sha256","media-sha256","presentation","plan"):
        f.add_argument("--"+name,required=True)
    f.add_argument("--reserved-window",type=float,nargs=2,action="append",default=[])
    f.add_argument("--include",action="append",default=[])
    f.add_argument("--explicit-only", action="store_true",
                   help="Select only supplied windows/IDs and their complete connected allocations")
    f.add_argument("--context-max-bytes",type=int,required=True)
    f.add_argument("--evidence-budget",type=int,required=True)
    f.add_argument("--visual-max-frames",type=int,required=True)
    f.add_argument("--visual-thinking-budget",type=int,required=True)
    e=sub.add_parser("run")
    for name in ("baseline","presentation","plan","plan-sha256","media","source-root","expected-commit",
                 "model-resources","output-dir"):
        e.add_argument("--"+name,required=True)
    e.add_argument("--policy",choices=("reference","matched-baseline","candidate"),required=True)
    e.add_argument("--expected-native-prompt-version")
    e.add_argument("--request-audit", action="store_true",
                   help="Emit private v3 request/response projections with full-checkpoint digests")
    for name in ("glossary","review-resource","visual-resource","asr-resource"):
        e.add_argument("--"+name)
    a=sub.add_parser("audit", help="Project existing private public-workflow review requests")
    for name in ("checkpoint", "checkpoint-sha256", "output"):
        a.add_argument("--"+name, required=True)
    a.add_argument("--contract")
    a.add_argument("--contract-sha256")
    a.add_argument("--include", action="append", default=[])
    p=sub.add_parser("replay-supplement", help="Execute one alternate geometry for an authenticated historical exhaustion")
    for name in ("checkpoint", "checkpoint-sha256", "request-sha256", "contract",
                 "contract-sha256", "source-root", "expected-commit", "model-resources", "output"):
        p.add_argument("--"+name, required=True)
    p.add_argument("--review-resource")
    n=sub.add_parser("replay-nomination",help="One private source-only screen of an authenticated historical abstention batch")
    for name in ("checkpoint","checkpoint-sha256","request-sha256","contract","contract-sha256",
                 "presentation","presentation-sha256","media","missed-id","source-root","expected-commit",
                 "expected-native-prompt-version","model-resources","output"):
        n.add_argument("--"+name,required=True)
    for name in ("evidence-budget","visual-max-frames","visual-thinking-budget"):
        n.add_argument("--"+name,type=int,required=True)
    for name in ("review-resource","visual-resource","asr-resource"):
        n.add_argument("--"+name)
    args=parser.parse_args(argv)
    if args.command=="replay-nomination":
        return replay_nomination(args)
    if args.command=="audit":
        return audit_public(args)
    if args.command=="replay-supplement":
        return replay_supplement(args)
    return freeze(args) if args.command=="freeze" else run(args)


if __name__=="__main__":
    sys.exit(main())

"""Private matched review evaluation: freeze source-bound selections, then run each policy.

Uses the production review and managed lifecycle, never the embedded destination subtitle
stream. The historical policy can run this same driver using its own authenticated checkout.
A selective output is an experiment, not an ordinary complete-recording render.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from nvidia_transcribe import connected_units
from nvidia_transcribe import execution_provenance as provenance
from nvidia_transcribe import translation_review
from nvidia_transcribe.media import compute_file_sha256
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.moss_recording import validate_moss_contract
from nvidia_transcribe.presentation import admit_observations
from nvidia_transcribe.refinement import load_glossary
from nvidia_transcribe.reasoning_uses import ReasoningUse, ReasoningUses
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.review_evidence import ReviewEvidenceProvider
from nvidia_transcribe.review_execution import SCHEMA as REVIEW_SCHEMA
from nvidia_transcribe.review_execution import comparison_ownership, keyed_decisions
from nvidia_transcribe.review_projection import replay_comparisons
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig
from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances


def recorded_uses(report):
    """The baseline's own effort and limits for each review step, length retry included."""
    missing=[use for use in ("proposal","evidence_proposal","comparison")
             if not isinstance(report.get("effective_"+use),dict)]
    if missing:
        raise ValueError("Baseline is too old: it does not record the settings of "+", ".join(missing)
                         +"; make a new baseline with the current version")
    return ReasoningUses.from_mapping({
        use:{"effort":recorded["reasoning_effort"],"thinking_budget":recorded["thinking_budget"],
             "max_tokens":recorded["max_tokens"]}
        for use in ("proposal","evidence_proposal","comparison")
        for recorded in (report["effective_"+use],)},{})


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
    if doc.get("schema") != REVIEW_SCHEMA:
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
            if request["stage"] in ("comparison", "comparison_recovery") and "ordered_passage" in payload:
                # Context-only rows are not verdict owners. Use the production
                # ownership contract, including failed comparison responses.
                _, _, members = comparison_ownership(payload, request["schema"])
                attempted.update(uid for group in members.values() for uid in group)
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
    expected_schema={"reference":"native-review-progress/v1",
                     "matched-baseline":"native-review-progress/v3",
                     "candidate":"native-review-progress/v7"}[args.policy]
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
    uses=recorded_uses(report)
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
        timeout_s=600.,
        use_json_schema=True,temperature=settings["temperature"],
        wire_protocol=settings["wire_protocol"],
        context_mode=report["recording_context_receipts"][0]["representation"],
        context_max_bytes=control["context_max_bytes"],max_evidence_requests_per_batch=control["evidence_budget"],
        semantic_processing=SemanticProcessingConfig())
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
    with managed_text_client(manager,review,timeout_s=cfg.timeout_s, wire_protocol=cfg.wire_protocol,
                             uses=uses) as client:
        provider=ReviewEvidenceProvider(media_path=args.media,contract=baseline,lifecycle=manager,
            review_resource=review,visual_resource=visual,acoustic_resource=acoustic,
            review_client=client,max_frames=control["visual_max_frames"],
            visual_controls=ReasoningUse("xhigh",control["visual_thinking_budget"],None).controls(answer_tokens=4096),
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
    audit["execution_provenance"] = {
        "checkpoint": provenance.input_reference(args.checkpoint, "review_checkpoint",
            expected_sha=binding["checkpoint_sha256"]),
        **({"selected": provenance.input_reference(args.contract, "selected",
            expected_sha=binding["contract_sha256"])} if args.contract else {})}
    write(args.output, audit)
    return 0


def replay_comparisons_public(args):
    """Read exact frozen bytes; write one owner-private projection, never a model call."""
    def frozen(path, expected):
        data = Path(path).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Frozen input digest mismatch")
        return json.loads(data)

    contract = frozen(args.contract, args.contract_sha256)
    checkpoint = frozen(args.checkpoint, args.checkpoint_sha256)
    admit_baseline_contract(contract)
    connected_units.validate_selected_units(contract["utterances"])
    if contract["translation_review"]["review_policy"]["wire_protocol"] != "ninfer_messages":
        raise ValueError("Expected selected native review contract")
    result = replay_comparisons(contract, checkpoint)
    result["binding"] = {"contract_sha256": args.contract_sha256,
                         "checkpoint_sha256": args.checkpoint_sha256}
    result["execution_provenance"] = {
        "checkpoint": provenance.input_reference(args.checkpoint, "review_checkpoint",
            expected_sha=args.checkpoint_sha256),
        "selected": provenance.input_reference(args.contract, "selected",
            expected_sha=args.contract_sha256)}
    output = Path(args.output)
    encoded = json.dumps(result, ensure_ascii=False, indent=2).encode("utf-8")
    # Exclusive creation prevents overwriting prior evidence and follows no
    # pre-existing symlink. Caller must choose a private directory outside Git.
    fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    return 0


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
                   help="Emit private current request/response projections with full-checkpoint digests")
    for name in ("glossary","review-resource","visual-resource","asr-resource"):
        e.add_argument("--"+name)
    a=sub.add_parser("audit", help="Project existing private public-workflow review requests")
    for name in ("checkpoint", "checkpoint-sha256", "output"):
        a.add_argument("--"+name, required=True)
    a.add_argument("--contract")
    a.add_argument("--contract-sha256")
    a.add_argument("--include", action="append", default=[])
    q=sub.add_parser("replay-comparisons", help="Reconstruct native comparator decisions from frozen private artifacts without inference")
    for name in ("checkpoint", "checkpoint-sha256", "contract", "contract-sha256", "output"):
        q.add_argument("--"+name, required=True)
    foundation=sub.add_parser("export-foundation", help="Export frozen native evidence and separate assessment cases without inference")
    for name in ("contract", "checkpoint", "mt-checkpoint", "metadata", "srt", "ass", "presentation"):
        foundation.add_argument("--"+name, required=name in ("contract", "checkpoint"))
        foundation.add_argument("--"+name+"-sha256", required=name in ("contract", "checkpoint"))
    for name in ("source-root", "expected-commit", "output"):
        foundation.add_argument("--"+name, required=True)
    assessment=sub.add_parser("assess-foundation", help="Reconcile independently supplied labels with frozen evidence")
    for name in ("cases", "evidence", "labels"):
        assessment.add_argument("--"+name, required=True)
        assessment.add_argument("--"+name+"-sha256", required=True)
    for name in ("source-root", "expected-commit", "output"):
        assessment.add_argument("--"+name, required=True)
    bundle=sub.add_parser("verify-foundation", help="Verify a private evidence bundle byte inventory")
    bundle.add_argument("--bundle", required=True)
    args=parser.parse_args(argv)
    if args.command=="audit":
        return audit_public(args)
    if args.command=="replay-comparisons":
        return replay_comparisons_public(args)
    if args.command=="export-foundation":
        from scripts.semantic_evidence import export_foundation
        return export_foundation(args)
    if args.command=="assess-foundation":
        from scripts.semantic_evidence import assess_public
        return assess_public(args)
    if args.command=="verify-foundation":
        from scripts.semantic_evidence import verify_bundle
        print(json.dumps(verify_bundle(args.bundle)))
        return 0
    return freeze(args) if args.command=="freeze" else run(args)


if __name__=="__main__":
    sys.exit(main())

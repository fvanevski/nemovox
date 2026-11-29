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


def run(args):
    root=Path(args.source_root).resolve()
    if not Path(translation_review.__file__).resolve().is_relative_to(root/"src"):
        raise ValueError("Wrong review implementation imported")
    current=subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()
    if current!=args.expected_commit:
        raise ValueError("Wrong evaluation source commit")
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
    feedback_args=(args.feedback_canonical,args.feedback_canonical_sha256,args.feedback_recovery_dir)
    if any(feedback_args) and not all(feedback_args):
        raise ValueError("Feedback evaluation requires canonical contract, hash and recovery input directory")
    if all(feedback_args):
        if args.policy!="candidate":
            raise ValueError("Only the candidate has contextual source feedback")
        verify(args.feedback_canonical,args.feedback_canonical_sha256)
        manifest["feedback_canonical_sha256"]=args.feedback_canonical_sha256
        if bool(args.feedback_mt_checkpoint)!=bool(args.feedback_mt_checkpoint_sha256):
            raise ValueError("MT checkpoint requires a path and digest")
        if args.feedback_mt_checkpoint:
            verify(args.feedback_mt_checkpoint,args.feedback_mt_checkpoint_sha256)
            manifest["feedback_mt_checkpoint_sha256"]=args.feedback_mt_checkpoint_sha256
    elif args.feedback_mt_checkpoint or args.feedback_mt_checkpoint_sha256:
        raise ValueError("MT checkpoint is only applicable to feedback")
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
    if all(feedback_args) and summary["status"]=="completed" and summary["reviewed"]==len(ids):
        # Diagnostic selection uses the very same production admission
        # mechanism on actual review receipts, not forced caption or oracle
        # nominations. Full recording context remains read-only in this arm.
        from nvidia_transcribe.source_feedback import recover_feedback
        from nvidia_transcribe.source_recovery_runtime import row_projection, validate_interpretation
        canonical=read(args.feedback_canonical)
        validate_interpretation(canonical)
        if (canonical.get("source_interpretation") is None
                or row_projection(canonical["utterances"])!=row_projection(rows)
                or canonical["source"]!=baseline["source"]
                or canonical["native_dialogue"]!=baseline["native_dialogue"]
                or canonical["source_interpretation"]!=baseline.get("source_interpretation")):
            raise ValueError("Canonical contract does not bind matched baseline source")
        receipts=summary.get("supplementary_evidence",[])
        if any(r.get("provider")!=provider.identity or r.get("target_id") not in ids for r in receipts):
            raise ValueError("Feedback evidence escaped matched selection or provider")
        corrected,feedback=recover_feedback(canonical,receipts=receipts,media_path=args.media,
            resources={"source_challenger":resources.resolve("source_challenger")},
            output_dir=out,recovery_input_dir=args.feedback_recovery_dir)
        write(out/"feedback-result.json",feedback)
        if feedback["status"]=="admitted":
            write(out/"feedback-canonical.contract.json",corrected)
            from nvidia_transcribe.refinement import RefinementConfig, refine_utterances_with_text_model
            from nvidia_transcribe.translation import TranslationConfig, translate_utterances
            from nvidia_transcribe.review_uncertainty import bind_review_uncertainty
            import shutil
            riva=resources.resolve("riva_translation",require_local_paths=True)
            if (baseline["translation"]["backend"]!="riva"
                    or baseline["translation"]["resource_fingerprint"]!=riva.fingerprint()):
                raise ValueError("Feedback evaluation primary MT resource mismatch")
            clean,_=refine_utterances_with_text_model(corrected["utterances"],
                source_language=corrected["source_language"],config=RefinementConfig(backend="off",profile="off"),
                glossary=gl)
            clean=bind_review_uncertainty(clean,corrected["source_quality"])
            checkpoint=out/"feedback-translation.checkpoint.json"
            if args.feedback_mt_checkpoint and not checkpoint.exists():
                shutil.copyfile(args.feedback_mt_checkpoint,checkpoint)
                verify(checkpoint,args.feedback_mt_checkpoint_sha256)
            translated,mt_summary=translate_utterances(clean,source_language=corrected["source_language"],
                config=TranslationConfig(backend="riva",style=cfg.style,target_language=cfg.target_language,
                    resource_fingerprint=riva.fingerprint(),riva_model_path=riva.checkpoint_path,
                    riva_python=riva.worker_python,riva_device=riva.device or "cuda:0",connected_hypotheses=True),
                glossary=gl,lifecycle=manager,riva_resource_name=riva.name,checkpoint_path=checkpoint)
            translated=bind_review_uncertainty(translated,corrected["source_quality"])
            final_ids=ids|{r["id"] for r in translated if
                (r.get("source_lineage") or {}).get("kind")=="corroborated_lexical_correction"}
            for group in connected_units.groups(translated):
                group_ids={connected_units.uid(translated[i]) for i in group}
                if group_ids&final_ids:
                    final_ids.update(group_ids)
            with managed_text_client(manager,review,timeout_s=cfg.timeout_s,
                    reasoning_effort=cfg.reasoning_effort,wire_protocol=cfg.wire_protocol) as client:
                updated_provider=ReviewEvidenceProvider(media_path=args.media,contract=corrected,lifecycle=manager,
                    review_resource=review,visual_resource=visual,acoustic_resource=acoustic,review_client=client,
                    max_frames=control["visual_max_frames"],visual_thinking_budget=control["visual_thinking_budget"],
                    presentation_observations=observations)
                final,final_summary=review_translated_utterances(translated,
                    source_language=corrected["source_language"],config=cfg,glossary=gl,text_client=client,
                    checkpoint_path=out/"translation-review.checkpoint.json",
                    target_utterance_ids=final_ids,evidence_provider=updated_provider)
            if (row_projection(final)!=row_projection(corrected["utterances"])
                    or any(r["machine_translated_text"]!=t["machine_translated_text"]
                           for r,t in zip(final,translated))):
                raise ValueError("Final review changed selected source or dedicated MT")
            connected_units.validate_selected_units(final)
            write(out/"feedback-mt-summary.json",mt_summary)
            write(out/"feedback-review-summary.json",final_summary)
            write(out/"feedback-selected-results.json",
                  [{"id":r["id"],"after":r} for r in final if r["id"] in final_ids])
            if final_summary["status"]!="completed" or final_summary["reviewed"]!=len(final_ids):
                return 1
        verify(args.feedback_canonical,args.feedback_canonical_sha256)
    verify(args.baseline,plan["baseline_sha256"])
    verify(args.plan,args.plan_sha256)
    subprocess.run(["git","-C",str(root),"diff","--quiet","HEAD","--"],check=True)
    print(json.dumps({"selected":len(selected),"status":summary["status"],
                     "reviewed":summary["reviewed"],"api_calls":summary["api_calls"],
                     "elapsed_s":summary["elapsed_s"],"execution":summary.get("review_execution")}))
    return 0 if summary["status"]=="completed" and summary["reviewed"]==len(ids) else 1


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
    for name in ("glossary","review-resource","visual-resource","asr-resource",
                 "feedback-canonical","feedback-canonical-sha256","feedback-recovery-dir",
                 "feedback-mt-checkpoint","feedback-mt-checkpoint-sha256"):
        e.add_argument("--"+name)
    args=parser.parse_args(argv)
    return freeze(args) if args.command=="freeze" else run(args)


if __name__=="__main__":
    sys.exit(main())

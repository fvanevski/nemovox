"""#92 B1: immutable retained-source diagnosis plus bounded independent CPU ASR.

No GPU acquisition, new source correction, candidate generation, comparison,
or reference-conditioned recognition. Historic source and review artifacts
remain read-only. The selection of the existing audit's exact nominated cases
is a host-bound evidence projection, not an opportunity to select outcomes.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import tarfile
import time

from nvidia_transcribe import connected_units
from nvidia_transcribe.media import extract_wav_segment, probe_media
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.moss_recording import validate_moss_contract
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_uncertainty import current_uncertainty
from nvidia_transcribe.source_recovery_runtime import validate_interpretation, worker, worker_identity
from nvidia_transcribe.semantic_processing import unique_object
from scripts.reference_qc import is_sha, read, require, sha_file, write_new
from scripts.semantic_evidence import admit_source, mt_inventory, private_bundle, verify_bundle

SCHEMA="nemovox-92-b1/v1"
A1_SHA="3222cde6e88ac2bc37e7b4e6a5fd8b84df52fc2dc4a0cecea88b1c9de3bc9d5d"
A1_MANIFEST="3359eed299da9b7ce8f88d76804717dd04fc5e742ba48edabf5eab71e11322bd"
AUDIT_SHA="2fa10a3d394d73b0c10fd27b3c4a5902e440559759a06740b7582d73067f69d5"
AUDIT_MANIFEST="75ef57c9dd85f5d628e733de6a4a173259bc3c6e813ceac01506bf6a2fabe931"
MAIN="a63b64fb97020a869511f3f3d077126c1bcd298e"
JOB="1989d67ac1114950b1960f179699c954"
LIMITS={"source_hypotheses":10,"reference_gaps":4,"controls_max":6,
        "clips_max":20,"clip_seconds":30,"total_clip_seconds":600,
        "challenger_batches":1,"challenger_elapsed_s":1800,"margin_s":2}
RECORD_MEMBERS=("findings.jsonl","alignment-groups.jsonl","occurrence-index.jsonl")
KINDS=("source_hypothesis","reference_gap","control")
CLASSES=("dialogue","interruption_or_overlap","silence","song_or_vocalization",
         "visible_text_or_editorial","mixed","unresolved")
BOUNDARIES=("source_recognition","source_evidence","source_interpretation","primary_mt",
            "proposal","comparison_elicitation","selection_policy","continuity",
            "timing_or_editorial","no_material_defect","unresolved")
ASSESSMENTS=("unverified","independent_model_support","independent_model_conflict",
             "independent_human_observation","independent_verified_transcript")


def raw_sha(data):
    return hashlib.sha256(data).hexdigest()


def parse(data):
    return json.loads(data,object_pairs_hook=unique_object,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))


def archive_bytes(path, expected, size, manifest_sha, members, commitments=None):
    require(Path(path).stat().st_size==size and sha_file(path)==expected,"Archive identity mismatch")
    with tarfile.open(path,"r:gz") as tar:
        inventory=tar.getmembers()
        names={m.name for m in inventory}
        require(len(inventory)==len(names)==members and all(
            m.isfile() and Path(m.name).name==m.name and 0<=m.size<=4_000_000 for m in inventory),
            "Archive membership/size mismatch")
        data={m.name:tar.extractfile(m).read() for m in inventory}
    require(raw_sha(data["manifest.json"])==manifest_sha,"Manifest identity mismatch")
    expected_members=commitments if commitments is not None else parse(data["manifest.json"])["members"]
    require(len(expected_members)==members-1
            and {x["path"] for x in expected_members}|{"manifest.json"}==names,"Manifest coverage")
    for x in expected_members:
        require(len(data[x["path"]])==x["bytes"] and raw_sha(data[x["path"]])==x["sha256"],
                "Archive payload identity mismatch")
    return data


def evidence(a1,audit):
    one=archive_bytes(a1,A1_SHA,117777,A1_MANIFEST,6)
    admission=parse(one["admission.json"])
    require(admission["original_job_inputs"]["job_id"]==JOB
            and admission["source_identity"]["accepted_main_commit"]==MAIN,
            "Prior admission mismatch")
    previous=admission["audit_archive"]
    require(previous["sha256"]==AUDIT_SHA and previous["manifest_sha256"]==AUDIT_MANIFEST,
            "Prior audit binding mismatch")
    original=archive_bytes(audit,AUDIT_SHA,409671,AUDIT_MANIFEST,22,
                           previous["payload_reconciliation"])
    return admission,one,original


def indexed_records(original):
    return {name:[{"line":i+1,"sha256":raw_sha(line),"record":parse(line)}
                  for i,line in enumerate(original[name].splitlines()) if line.strip()]
            for name in RECORD_MEMBERS}


def private_dir(path):
    p=Path(path).absolute()
    require(not any((x/".git").exists() for x in (p.parent,*p.parent.parents)),
            "Private evidence must be outside checkout")
    p.mkdir(mode=0o700,parents=False,exist_ok=False)
    return p


def source(root,commit):
    result=admit_source(root,commit)
    from nvidia_transcribe import source_recovery_runtime, review_evidence, source_interpretation
    root=Path(root).resolve()
    for m in (source_recovery_runtime,review_evidence,source_interpretation):
        require(Path(m.__file__).resolve().is_relative_to(root/"src"),"Wrong candidate import")
    require(Path(__file__).resolve().is_relative_to(root/"scripts"),"Wrong producer import")
    return result


def observed_files(admission):
    inputs=admission["original_job_inputs"]
    roots={"internal_92":Path(inputs["job_dir"]),"export_11":Path(inputs["export_dir"])}
    result={}
    for scope,root in roots.items():
        result[scope]={}
        for rel,old in admission["before_artifact_map"][scope].items():
            p=root/rel
            require(p.resolve().is_relative_to(root.resolve()),"Artifact path escapes original root")
            if not p.is_file():
                result[scope][rel]={"status":"missing"}
                continue
            before=p.stat()
            sha=sha_file(p)
            result[scope][rel]={"sha256":sha,"size":before.st_size,
                                "mtime_ns":before.st_mtime_ns,"inode":before.st_ino,
                                "device":before.st_dev,"matches_original":
                                    sha==old["sha256"] and before.st_size==old["size"]}
    return result


def authenticated_file(admission,inventory,rel):
    item=inventory["internal_92"][rel]
    require(item.get("matches_original") is True,"Required original artifact unavailable or changed: "+rel)
    p=Path(admission["original_job_inputs"]["job_dir"])/rel
    raw=p.read_bytes()
    require(raw_sha(raw)==item["sha256"],"Original changed during read")
    return parse(raw)


def all_scalars(value):
    if isinstance(value,dict):
        for v in value.values():
            yield from all_scalars(v)
    elif isinstance(value,list):
        for v in value:
            yield from all_scalars(v)
    else:
        yield value


def at_path(value,path):
    require(isinstance(path,list) and 1<=len(path)<=12,"Invalid evidence field path")
    for key in path:
        require((isinstance(value,dict) and isinstance(key,str) and key in value)
                or (isinstance(value,list) and type(key) is int and 0<=key<len(value)),
                "Invalid evidence field path")
        value=value[key]
    return value


def selected_records(nomination,index):
    records=[]
    require(isinstance(nomination["records"],list) and 1<=len(nomination["records"])<=4,
            "Bounded audit provenance required")
    for ref in nomination["records"]:
        require(set(ref)=={"member","line","sha256"} and ref["member"] in index
                and type(ref["line"]) is int and is_sha(ref["sha256"]),"Invalid audit record selector")
        matches=[x for x in index[ref["member"]] if x["line"]==ref["line"]]
        require(len(matches)==1 and matches[0]["sha256"]==ref["sha256"],"Audit record mismatch")
        records.append({**ref,"record":matches[0]["record"]})
    require(len({(x["member"],x["line"]) for x in records})==len(records),"Duplicate audit record")
    return records


def interval(row):
    a,b=row.get("source_start"),row.get("source_end")
    if type(a) in (int,float) and type(b) in (int,float) and math.isfinite(a) and math.isfinite(b) and 0<=a<b:
        return [a,b]
    return None


def make_cases(nominations,index,rows,duration,owners):
    require(isinstance(nominations,list) and 14<=len(nominations)<=20,"Cohort cardinality")
    counts=Counter(n["kind"] for n in nominations)
    require(set(counts)<=set(KINDS) and counts["source_hypothesis"]==10
            and counts["reference_gap"]==4 and 0<=counts["control"]<=6,
            "Freeze all original hypotheses and reference gaps")
    by_id={r["id"]:r for r in rows}
    require(len(by_id)==len(rows),"Duplicate retained occurrence")
    ids=set(); cases=[]
    for n in nominations:
        require(set(n)=={"id","kind","class","records","source_ids","gap_fields"}
                and isinstance(n["id"],str) and 1<=len(n["id"])<=100 and n["id"] not in ids
                and isinstance(n["class"],str) and 1<=len(n["class"])<=100,"Invalid nomination")
        ids.add(n["id"])
        records=selected_records(n,index)
        values=[v for record in records for v in all_scalars(record["record"])]
        members=n["source_ids"]
        require(isinstance(members,list) and len(members)==len(set(members))
                and len(members)<=16 and all(isinstance(x,str) and x in by_id and x in values for x in members),
                "Unbound occurrence IDs")
        require(n["kind"]=="control" or n["id"] in values,"Audit case/group identity unbound")
        if n["gap_fields"] is not None:
            require(n["kind"] in ("reference_gap","control"),"Only gap/control uses original interval fields")
            g=n["gap_fields"]
            require(isinstance(g,dict) and set(g)=={"record","start","end"}
                    and type(g["record"]) is int and 0<=g["record"]<len(records),
                    "Gap needs exact existing interval fields")
            record=records[g["record"]]["record"]
            core=[at_path(record,g["start"]),at_path(record,g["end"])]
            require(all(type(x) in (int,float) and math.isfinite(x) for x in core)
                    and 0<=core[0]<core[1]<=duration,"Invalid original gap interval")
        else:
            # Missing exact geometry is an unavailable observation, not a
            # reason to invent timing or block the other frozen cases.
            spans=[interval(by_id[x]) for x in members]
            core=[min(x[0] for x in spans),max(x[1] for x in spans)] if spans and all(spans) else None
            if n["kind"]=="reference_gap":
                core=None  # never replace a reference interval with ASR geometry
        atomic={x for o in owners if set(o["members"]) & set(members)
                for x in o["members"]}
        require(atomic<=set(by_id),"Unknown atomic context")
        context=set(members)|atomic
        if core:
            context.update(r["id"] for r in rows if interval(r) and
                           interval(r)[0]<core[1]+2 and interval(r)[1]>core[0]-2)
        # Whole nominated span or explicit unavailable; never silently trim
        # away a consequential part of the audit case to make a clip fit.
        geometry=core
        if core and atomic and n["kind"]!="reference_gap":
            spans=[interval(by_id[x]) for x in atomic]
            geometry=[min(core[0],*(x[0] for x in spans)),max(core[1],*(x[1] for x in spans))] if all(spans) else None
        clip=([round(max(0,geometry[0]-2),6),round(min(duration,geometry[1]+2),6)] if geometry else None)
        if clip and clip[1]-clip[0]>LIMITS["clip_seconds"]:
            clip=None
        cases.append({"id":n["id"],"kind":n["kind"],"class":n["class"],"source_ids":members,
                      "core_interval_s":core,"clip_interval_s":clip,
                      "clip_status":"eligible" if clip else "unavailable_geometry",
                      "records":records,"atomic_context_ids":sorted(atomic),
                      "context_ids":[r["id"] for r in rows if r["id"] in context],
                      "exposure":"prior_audit_diagnostic_not_held_out"})
    require(sum(c["clip_interval_s"][1]-c["clip_interval_s"][0] for c in cases
                if c["clip_interval_s"])<=LIMITS["total_clip_seconds"],"Clip duration ceiling")
    return cases


def native_cost_inventory(review):
    """Current retained application terminals only; never infer missing native work."""
    records={}; missing=0
    for stage, attempts in [("text",review.get("native_attempts",[]))]+[
        ("visual",x.get("model_receipt",{}).get("completion_attempts",[]))
        for x in review.get("supplementary_evidence",[]) if x.get("request",{}).get("kind")=="visual"]:
        for x in attempts:
            key=(x.get("session_id"),x.get("native_request_id"))
            if not isinstance(key[0],str) or type(key[1]) is not int:
                missing+=1
                continue
            fields=("session_id","native_request_id","engine_request_id","request_sha256",
                    "response_sha256","native_log_sha256","native_start_sha256","wall_s",
                    "prompt_tokens","uncached_prompt_tokens","cached_prompt_tokens","output_tokens",
                    "stop_reason","native_finish_reason")
            projected={k:x.get(k) for k in fields}
            if key in records:
                require(records[key]["terminal"]==projected,"Conflicting native terminal")
            else:
                records[key]={"stage":x.get("stage",stage),"terminal":projected}
    return {"scope":"retained_application_receipts_not_full_native_log",
            "unique_terminals":list(records.values()),"unbound_receipts":missing,
            "supplementary_statuses":dict(Counter(x.get("status","missing")
                                                 for x in review.get("supplementary_evidence",[]))),
            "native_verified_error_count":len(review.get("native_verified_errors",[])),
            "execution":review.get("review_execution",{}),
            "absence_not_zero_work":True}


def inspect(a):
    source(a.root,a.commit)
    admission,_,audit=evidence(a.a1,a.audit)
    directory=private_dir(a.output)
    write_new(directory/"audit-index.json",indexed_records(audit))
    write_new(directory/"admitted-job.json",admission["original_job_inputs"])
    write_new(directory/"scope.json",{"schema":SCHEMA,"audit_sha256":AUDIT_SHA,"a1_sha256":A1_SHA,
                                      "limits":LIMITS,"source_truth_accepted":False})


def prepare(a):
    src=source(a.root,a.commit)
    admission,one,audit=evidence(a.a1,a.audit)
    inventory=observed_files(admission)
    required=lambda rel: authenticated_file(admission,inventory,rel)
    native=required("asr/recording.contract.json")
    canonical=required("output/canonical-source.contract.json")
    translated=required("output/translated.contract.json")
    checkpoint=required("output/translation-review.checkpoint.json")
    mt=mt_inventory(translated,required("output/translation.checkpoint.json"))
    quality=required("output/source-quality.json")
    media=Path(a.media or native["source"]["path"]).resolve(strict=True)
    validate_moss_contract(native,media_path=media,source_language="zh")
    validate_interpretation(canonical)
    require(canonical["source"]["content_sha256"]==translated["source"]["content_sha256"]==
            native["source"]["content_sha256"],"Source identity mismatch")
    require(canonical["source_interpretation"]["native_utterances"]==native["utterances"],
            "Canonical native ledger mismatch")
    stream=native["source"]["selected_audio_stream"]
    probe=probe_media(media,audio_stream_index=stream)
    duration=native["native_dialogue"]["decoded_duration_s"]
    require(probe.duration_s==native["source"]["duration_s"]
            and probe.selected_audio_stream==stream and duration>0,
            "Original media probe/stream mismatch")
    rows=translated["utterances"]; owners=parse(one["owner-ledger-projection.json"])
    require(len(owners)==277 and len(rows)==380 and sum(bool(o["atomic"]) for o in owners)==74,
            "A1 owner inventory mismatch")
    require(all(isinstance(o["members"],list) and o["member_count"]==len(o["members"])
                and len(o["members"])==len(set(o["members"])) and bool(o["members"])
                for o in owners),"A1 retained owner membership mismatch")
    nominations=read(a.nominations)
    require(nominations["schema"]==SCHEMA and nominations["audit_sha256"]==AUDIT_SHA,
            "Nomination authority mismatch")
    cases=make_cases(nominations["cases"],indexed_records(audit),rows,duration,owners)
    all_ids={uid for c in cases for uid in c["context_ids"]}
    # Only exact retained recovery artifacts selected by the existing manifest,
    # not guessed directory glob or a new recovery execution.
    windows=[]; previous=[]; recovery_observations=[]
    for rel in sorted(inventory["internal_92"]):
        if rel.startswith("output/source-recovery/") and rel.endswith("/windows.json"):
            windows.append({"artifact":rel,"record":required(rel)})
        elif rel.startswith("output/source-recovery/") and rel.endswith("/independent.json"):
            old=required(rel)
            require(old.get("digest")==digest(old["raw"]) and old["raw"]["device"]=="cpu",
                    "Retained independent receipt integrity")
            previous.append({"artifact":rel,"key":old["key"],"result":old["raw"]["result"]})
        elif rel.startswith("output/source-recovery/") and rel.endswith("/observations.json"):
            recovery_observations.append({"artifact":rel,"record":required(rel)})
    require(windows and previous and recovery_observations,"Missing source recovery evidence")
    effective={r["id"]:r for r in canonical["utterances"]}
    native_by_id={r["id"]:r for r in native["utterances"]}
    case_rows=[]
    for row in rows:
        if row["id"] not in all_ids:
            continue
        uid=row["id"]; c=effective.get(uid)
        require(c is not None and all(row.get(k)==c.get(k) for k in
                    ("source_text","source_start","source_end","speaker_id")),
                "Retained translation/canonical source mismatch")
        case_rows.append({"id":uid,"native":native_by_id.get(uid),"effective":c,
            "primary_mt":row.get("machine_translated_text"),"proposal":row.get("translation_reviewed_text"),
            "selected":row.get("translated_text"),"review_status":row.get("translation_review_status"),
            "source_uncertainty":current_uncertainty(row),"source_quality_status":row.get("source_quality_status"),
            "nomination":row.get("translation_review_evidence_assessment"),
            "acquisition":row.get("translation_review_evidence"),
            "mt_receipt_sha256":row.get("mt_receipt_sha256"),
            "comparison_request_sha256":row.get("translation_review_comparison_request_sha256")})
    matching=[o for o in owners if set(o["members"]) & all_ids]
    # Retain exact selected comparison receipt commitments, not full raw checkpoints.
    record_refs={r["comparison_request_sha256"] for r in case_rows if r["comparison_request_sha256"]}
    requests={}
    for wrapped in checkpoint["records"].values():
        require(digest(wrapped["record"])==wrapped["sha256"],"Review progress commitment mismatch")
        for ref,req in wrapped["record"]["requests"].items():
            if ref in record_refs:
                require(digest(req)==ref,"Review request commitment mismatch")
                requests[ref]={"stage":req["stage"],"sha256":ref,
                    "messages_sha256":digest(req["messages"]),"schema_sha256":digest(req["schema"]),
                    "response_sha256":digest(req["response"])}
    require(set(requests)==record_refs,"Missing selected comparison request")
    directory=private_dir(a.output)
    baseline={"schema":SCHEMA,"source":src,"source_quality":quality,
              "recovery_windows":windows,"recovery_observations":recovery_observations,
              "retained_independent":previous,"rows":case_rows,"owner_projection":matching,
              "comparison_commitments":requests,"mt_inventory_sha256":digest(mt),
              "mt_attempt_counts":mt["attempt_counts"],
              "native_cost":native_cost_inventory(translated["translation_review"]),
              "audit_native_index_sha256":raw_sha(audit["native-attempt-index.jsonl"]),
              "source_truth_accepted":False}
    write_new(directory/"baseline.json",baseline)
    # Include original native index to reconcile all physical attempts,
    # including the historical native-only visual terminal. No raw traces.
    with (directory/"audit-native-index.jsonl").open("xb") as out:
        out.write(audit["native-attempt-index.jsonl"])
    write_new(directory/"plan.json",{"schema":SCHEMA,"source":src,"job":JOB,"limits":LIMITS,
        "audit_sha256":AUDIT_SHA,"a1_sha256":A1_SHA,"nomination_sha256":sha_file(a.nominations),
        "baseline_sha256":sha_file(directory/"baseline.json"),"media_sha256":sha_file(media),
        "media":str(media),"stream":stream,"duration_s":duration,"cases":cases,
        "original_artifacts":inventory,"source_truth_accepted":False})


def admit_plan(a):
    source(a.root,a.commit)
    require(sha_file(a.plan)==a.plan_sha256,"Frozen plan drift")
    plan=read(a.plan)
    require(plan["schema"]==SCHEMA and plan["source"]["commit"]==a.commit
            and plan["limits"]==LIMITS and plan["audit_sha256"]==AUDIT_SHA
            and plan["a1_sha256"]==A1_SHA,"Plan source/limits mismatch")
    require(sha_file(Path(a.plan).parent/"baseline.json")==plan["baseline_sha256"],"Baseline drift")
    require(sha_file(plan["media"])==plan["media_sha256"],"Media changed")
    return plan


def exact_reuse(previous,crop_sha):
    candidates=[]
    for prior in previous:
        key=prior["key"]
        if key.get("inputs",{}).get("language")!="zh":
            continue
        for old,sha in key.get("pcm_sha256",{}).items():
            if sha==crop_sha:
                require(old in prior["result"],"Retained PCM missing result")
                candidates.append({"kind":"retained_independent_model","artifact":prior["artifact"],
                                   "prior_id":old,"identity":key["identity"],"result":prior["result"][old]})
    if candidates:
        require(all(x["result"]==candidates[0]["result"] for x in candidates),"Conflicting exact retained observations")
        return candidates[0]
    return None


def acquire(a):
    require(a.confirm_live,"Explicit bounded CPU acquisition required")
    plan=admit_plan(a); root=private_dir(a.output)
    baseline=read(Path(a.plan).parent/"baseline.json")
    clips=[]; items=[]; observations={}; started=time.monotonic()
    for i,c in enumerate(plan["cases"],1):
        uid=c["id"]; span=c["clip_interval_s"]
        if span is None:
            observations[uid]={"kind":"unavailable_geometry"}
            continue
        wav=root/f"clip-{i:02d}.wav"
        duration=extract_wav_segment(plan["media"],start_s=span[0],duration_s=span[1]-span[0],
                                    out_wav=wav,audio_stream_index=plan["stream"])
        require(0<duration<=LIMITS["clip_seconds"]+.001 and abs(duration-(span[1]-span[0]))<=.05,
                "Actual clip geometry mismatch")
        sha=sha_file(wav)
        clips.append({"id":uid,"file":wav.name,"sha256":sha,"start_s":span[0],
                      "requested_end_s":span[1],"actual_duration_s":duration,
                      "media_sha256":plan["media_sha256"],"stream":plan["stream"]})
        old=exact_reuse(baseline["retained_independent"],sha)
        if old is not None:
            observations[uid]=old
        else:
            items.append({"id":uid,"path":str(wav)})
    require(len(clips)<=LIMITS["clips_max"] and
            sum(x["actual_duration_s"] for x in clips)<=LIMITS["total_clip_seconds"]+.02,
            "Measured clip bound")
    write_new(root/"clips.json",clips)
    if items:
        if not a.registry:
            for item in items:
                observations[item["id"]]={"kind":"independent_resource_unavailable"}
        else:
            registry_sha=sha_file(a.registry)
            resource=load_model_resources(a.registry).resolve("source_challenger",require_local_paths=True)
            require(resource.adapter=="whisper_challenger" and resource.device=="cpu",
                    "Only existing admitted CPU challenger authorized")
            identity=worker_identity(resource)
            write_new(root/"challenger-intent.json",{"identity":identity,"registry_sha256":registry_sha,
                 "item_ids":[x["id"] for x in items],
                 "pcm_sha256":{x["id"]:sha_file(x["path"]) for x in items},
                 "language":"zh","physical_batch_ceiling":1})
            t=time.monotonic()
            try:
                result=worker(resource,identity,{"items":items,"language":"zh"},
                              root/"challenger.json",resume=False)
                require(set(result)=={x["id"] for x in items},"Challenger result inventory")
                require(time.monotonic()-t<=LIMITS["challenger_elapsed_s"]
                        and sha_file(a.registry)==registry_sha,"Challenger elapsed/resource drift")
                by_clip={x["id"]:x for x in clips}
                for uid,value in result.items():
                    require(value["language"]=="zh"
                            and abs(value["duration_s"]-by_clip[uid]["actual_duration_s"])<=.001,
                            "Challenger language/geometry mismatch")
                    observations[uid]={"kind":"new_independent_model","identity":identity,"result":value}
                write_new(root/"challenger-terminal.json",{"status":"completed",
                    "receipt_sha256":sha_file(root/"challenger.json"),"wall_s":time.monotonic()-t,
                    "physical_batches":1,"source_truth_accepted":False})
            except BaseException as exc:
                write_new(root/"challenger-failure.json",{"type":type(exc).__name__,
                    "wall_s":time.monotonic()-t,"outcome":"failed_no_replay"})
                raise
    require(all(sha_file(root/x["file"])==x["sha256"] for x in clips)
            and sha_file(plan["media"])==plan["media_sha256"],"Input changed")
    require(set(observations)=={c["id"] for c in plan["cases"]},"Observation inventory")
    write_new(root/"blind-observations.json",{"schema":SCHEMA,"plan_sha256":a.plan_sha256,
            "clips":clips,"observations":observations,"elapsed_s":time.monotonic()-started,
            "scope":"independent_model_observations_not_verified_speech; no English or source truth accepted"})


def validate_independent_freeze(plan,blind,initial,blind_sha):
    require(initial["schema"]==SCHEMA and initial["blind_sha256"]==blind_sha
            and isinstance(initial.get("assessor"),str) and initial["assessor"].strip(),
            "Independent observation identity")
    cases={c["id"] for c in plan["cases"]}
    clips={x["id"]:x["sha256"] for x in blind.get("clips",[])}
    values=initial["cases"]
    require(isinstance(values,list) and len(values)==len(cases)
            and {v["id"] for v in values}==cases,"Independent observation coverage")
    for x in values:
        require(set(x)=={"id","method","clip_sha256","spoken_class","source_observation","basis"}
                and x["method"] in ("unavailable","model_only","human_listening","verified_transcript")
                and x["clip_sha256"]==clips.get(x["id"])
                and x["spoken_class"] in CLASSES
                and all(isinstance(x[k],str) and 0<len(x[k])<=4000 for k in ("source_observation","basis")),
                "Invalid initial observation")
        if x["method"]=="model_only":
            require(blind["observations"][x["id"]]["kind"] in
                    ("retained_independent_model","new_independent_model"),
                    "Missing independent model observation")
        if x["method"] in ("unavailable","model_only"):
            require(x["spoken_class"]=="unresolved",
                    "ASR-only observation cannot establish spoken/nonspoken class")
        else:
            require(is_sha(x["clip_sha256"]),"Human/transcript observation must bind actual clip")
    return {x["id"]:x for x in values}


def validate_assessments(plan,blind,labels,blind_sha,*,initial=None,initial_sha=None):
    require(labels["schema"]==SCHEMA and labels["blind_sha256"]==blind_sha
            and isinstance(labels.get("assessor"),str) and labels["assessor"].strip()
            and labels.get("assessed_independent_before_baseline") is True,
            "Assessment identity/order")
    cases={c["id"]:c for c in plan["cases"]}
    if initial is not None:
        require(labels.get("initial_sha256")==initial_sha,"Independent observation freeze mismatch")
        frozen=validate_independent_freeze(plan,blind,initial,blind_sha)
    else:
        frozen=None
    values=labels["cases"]
    require(isinstance(values,list) and len(values)==len(cases)
            and {v["id"] for v in values}==set(cases),"Assessment coverage")
    for x in values:
        require(set(x)=={"id","assessment","spoken_class","source_observation","basis","boundary"}
                and x["assessment"] in ASSESSMENTS and x["spoken_class"] in CLASSES
                and x["boundary"] in BOUNDARIES
                and all(isinstance(x[k],str) and 0<len(x[k])<=4000 for k in ("source_observation","basis")),
                "Invalid assessment")
        if x["assessment"].startswith("independent_model"):
            require(blind["observations"][x["id"]]["kind"] in
                    ("retained_independent_model","new_independent_model"),"Missing independent model observation")
        if x["assessment"]=="unverified":
            require(x["spoken_class"]=="unresolved" or x["boundary"]=="unresolved",
                    "Unverified assessment must retain unresolved disposition")
        if frozen is not None:
            first=frozen[x["id"]]
            require(x["source_observation"]==first["source_observation"]
                    and x["spoken_class"]==first["spoken_class"],"Independent observation rewritten")
            allowed={"unavailable":("unverified",),
                     "model_only":("independent_model_support","independent_model_conflict","unverified"),
                     "human_listening":("independent_human_observation","unverified"),
                     "verified_transcript":("independent_verified_transcript","unverified")}
            require(x["assessment"] in allowed[first["method"]],"Assessment exceeds observed authority")
    return {"counts":dict(Counter(x["assessment"] for x in values)),
            "classes":dict(Counter(x["spoken_class"] for x in values)),
            "boundaries":dict(Counter(x["boundary"] for x in values)),
            "source_truth_accepted":False,"promotion":"NOT_ASSESSED"}


def finish(a):
    plan=admit_plan(a); admission,_,_=evidence(a.a1,a.audit)
    pdir=Path(a.plan).parent; acq=Path(a.acquisition)
    blind=read(acq/"blind-observations.json")
    require(blind["plan_sha256"]==a.plan_sha256,"Observation plan mismatch")
    blind_sha=sha_file(acq/"blind-observations.json")
    require(sha_file(a.labels)==a.labels_sha256,"Label commitment mismatch")
    labels=read(a.labels)
    require(sha_file(a.initial)==a.initial_sha256,"Initial observation commitment mismatch")
    initial=read(a.initial)
    summary=validate_assessments(plan,blind,labels,blind_sha,
                                 initial=initial,initial_sha=a.initial_sha256)
    after=observed_files(admission)
    require(after==plan["original_artifacts"],"Original job artifact preservation failed")
    require(all(sha_file(acq/x["file"])==x["sha256"] for x in blind["clips"]),"Clip preservation failed")
    originals={name:(pdir/name).read_bytes() for name in ("plan.json","baseline.json","audit-native-index.jsonl")}
    for name in ("clips.json","blind-observations.json","challenger-intent.json","challenger.json","challenger-terminal.json"):
        if (acq/name).is_file():
            originals[name]=(acq/name).read_bytes()
    originals["labels.json"]=Path(a.labels).read_bytes()
    originals["initial-observations.json"]=Path(a.initial).read_bytes()
    summary.update(schema=SCHEMA,source=plan["source"]["commit"],plan_sha256=a.plan_sha256,
        blind_sha256=blind_sha,initial_sha256=a.initial_sha256,labels_sha256=a.labels_sha256,
        original_artifacts_preserved=True,
        original_artifact_match_counts={scope:dict(Counter(
            "matches_original" if x.get("matches_original") else x.get("status","changed")
            for x in items.values())) for scope,items in after.items()},
        prior_archive_preserved=True,cohort=dict(Counter(c["kind"] for c in plan["cases"])),
        clip_count=len(blind["clips"]),observation_kinds=dict(Counter(x["kind"] for x in blind["observations"].values())),
        independent_source_truth_not_certified=True)
    private_bundle(a.output,{"summary.json":summary},originals)
    verify_bundle(a.output)
    out=Path(a.output); dest=Path(a.archive)
    with tarfile.open(dest,"x:gz") as tar:
        for member in sorted(out.iterdir()):
            tar.add(member,arcname=member.name,recursive=False)
    with tarfile.open(dest,"r:gz") as tar:
        members=tar.getmembers()
        require(len(members)==len(list(out.iterdir())) and all(m.isfile() for m in members)
                and {m.name for m in members}=={x.name for x in out.iterdir()},"Archive inventory")
        for m in members:
            require(raw_sha(tar.extractfile(m).read())==sha_file(out/m.name),"Archive digest")
    public={**summary,"private_attachment":{"bytes":dest.stat().st_size,"sha256":sha_file(dest),
                "manifest_sha256":sha_file(out/"manifest.json"),"regular_members":len(members)}}
    write_new(a.public_summary,public)


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    for mode,fields in (("inspect",("a1","audit","output")),
                        ("prepare",("a1","audit","nominations","output")),
                        ("acquire",("plan","plan-sha256","output")),
                        ("finish",("plan","plan-sha256","a1","audit","acquisition","initial","initial-sha256",
                                   "labels","labels-sha256","output","archive","public-summary"))):
        s=sub.add_parser(mode)
        for field in ("root","commit",*fields):
            s.add_argument("--"+field,required=True)
        if mode=="prepare":
            s.add_argument("--media")
        if mode=="acquire":
            s.add_argument("--registry")
            s.add_argument("--confirm-live",action="store_true")
    args=p.parse_args()
    {"inspect":inspect,"prepare":prepare,"acquire":acquire,"finish":finish}[args.mode](args)


if __name__=="__main__":
    main()

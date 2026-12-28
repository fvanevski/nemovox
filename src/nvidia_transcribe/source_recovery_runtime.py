"""Managed, content-bound acquisition for selective source recovery.

The original recording contract is never modified. The current interpreted
contract is a downstream document, not a replacement native ASR checkpoint.
"""
from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
import wave

from nvidia_transcribe.media import compute_file_sha256, extract_wav_segment, probe_media
from nvidia_transcribe.moss_recording import (
    _resource_identity, process_moss_media, process_moss_supplementary_batch, validate_moss_contract,
)
from nvidia_transcribe.speech_activity import assess_recording_activity
from nvidia_transcribe.source_assessment import (assess_native_dialogue, _source_identity, UNSUPPORTED_POLICY,
                                                  SUNG_LYRIC_POLICY, nominate_track_differences)
from nvidia_transcribe import source_assessment, source_track
from nvidia_transcribe import source_recovery as policy

_WORKER=Path(__file__).with_name("_source_evidence_worker.py")
REQUIRED_ROLES=("speech_activity","source_overlap","source_challenger","asr")
OPTIONAL_ROLES=("source_voice",)
SCHEMA="nemovox-source-interpretation/v1"
TELEMETRY_SCHEMA="nemovox-source-recovery-telemetry/v1"
TELEMETRY_NAME="telemetry.json"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name("."+path.name+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8")
    os.replace(tmp,path)


def sha(path):
    return compute_file_sha256(Path(path))


def configured(resources):
    return all((resources or {}).get(role) is not None for role in REQUIRED_ROLES)


def worker_identity(resource):
    allowed_devices = ("cpu", "cuda:0") if resource.adapter in {"whisper_challenger", "pyannote_powerset"} else ("cpu",)
    if resource.device not in allowed_devices or resource.adapter not in {
        "pyannote_powerset","whisper_challenger","wespeaker_embedding"}:
        raise ValueError("Source evidence requires an admitted adapter/device")
    root=Path(resource.checkpoint_path).resolve(strict=True)
    if not Path(resource.worker_python).is_file():
        raise ValueError("Source evidence worker interpreter unavailable")
    if resource.adapter=="whisper_challenger":
        if not root.is_dir() or not all((root/n).is_file() for n in ("model.bin","config.json","tokenizer.json")):
            raise ValueError("Expected installed CTranslate2 Whisper checkpoint and tokenizer")
        files={p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob("*"))
               if p.is_file() and not any(x.startswith(".") for x in p.relative_to(root).parts)}
    else:
        if not root.is_file():
            raise ValueError("Specify the local pyannote segmentation or embedding checkpoint file")
        files={root.name:sha(root)}
    if not files:
        raise ValueError("Empty source evidence checkpoint")
    result=subprocess.run([resource.worker_python,str(_WORKER),"--adapter",resource.adapter,"--identity"],
                          check=True,capture_output=True,text=True,timeout=60,env=cpu_env())
    # pyannote imports may emit warnings to stderr; stdout must remain a receipt.
    return {"resource_fingerprint":resource.fingerprint(),"assets":files,
            "runtime":json.loads(result.stdout),"worker_sha256":sha(_WORKER)}


def cpu_env():
    # pyannote has its own model-init metrics, independent of HF telemetry.
    # Set the opt-out in the child environment before imports or model loading.
    return {**os.environ,"CUDA_VISIBLE_DEVICES":"","HF_HUB_OFFLINE":"1",
            "TRANSFORMERS_OFFLINE":"1","HF_HUB_DISABLE_TELEMETRY":"1",
            "PYANNOTE_METRICS_ENABLED":"0"}


def gpu_env():
    env = {**os.environ, "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
           "PYANNOTE_METRICS_ENABLED": "0"}
    if env.get("CUDA_VISIBLE_DEVICES") == "":
        env.pop("CUDA_VISIBLE_DEVICES", None)
    return env


def worker(resource, identity, inputs, output, resume, *, prior_outputs=(), lifecycle=None, metrics=None):
    """Persist raw worker results; reuse only exactly matching acquisition keys.

    A changed interpretation policy must not force another inference when
    the actual worker, inputs and model identity remain identical.
    """
    t_total = time.perf_counter()
    lifecycle_admission_s = 0.0
    worker_wall_s = 0.0
    worker_start_s = 0.0
    model_load_s = 0.0
    inference_s = 0.0
    validation_s = 0.0
    write_s = 0.0

    expected_device = getattr(resource, "device", None) or "cpu"
    use_cuda = expected_device.startswith("cuda")
    if use_cuda and lifecycle is None:
        raise ValueError("CUDA source evidence worker requires an owned ModelLifecycle")
    output=Path(output)
    t_val = time.perf_counter()
    key={"identity":identity,"inputs":inputs}
    if "audio" in inputs:
        key["audio_sha256"]=sha(inputs["audio"])
    else:
        key["pcm_sha256"]={x["id"]:sha(x["path"]) for x in inputs["items"]}
    # Scratch paths are not semantic identity. Retain only IDs and byte hashes.
    key["inputs"]={k:v for k,v in inputs.items() if k not in ("audio","items")}
    if "items" in inputs:
        key["item_ids"]=[x["id"] for x in inputs["items"]]
    validation_s += time.perf_counter() - t_val
    if resume:
        for candidate in (output,*prior_outputs):
            candidate=Path(candidate)
            if not candidate.is_file():
                continue
            t_val = time.perf_counter()
            retained=read(candidate)
            if retained.get("key")!=key:
                validation_s += time.perf_counter() - t_val
                continue
            raw=retained.get("raw")
            if (not isinstance(raw,dict) or raw.get("device")!=expected_device or "result" not in raw
                    or retained.get("digest")!=policy.digest(raw)):
                raise ValueError("Corrupt source evidence checkpoint")
            validation_s += time.perf_counter() - t_val
            reused_from_prior = candidate != output
            if reused_from_prior:
                t_wr = time.perf_counter()
                atomic(output,retained)
                write_s += time.perf_counter() - t_wr
            if isinstance(metrics, dict):
                metrics.update({
                    "status": "reused",
                    "reused_from_prior_run": reused_from_prior,
                    "adapter": resource.adapter,
                    "device": expected_device,
                    "lifecycle_admission_s": 0.0,
                    "worker_wall_s": 0.0,
                    "worker_start_s": 0.0,
                    "model_load_s": 0.0,
                    "inference_s": 0.0,
                    "model_loaded": False,
                    "validation_s": round(validation_s, 4),
                    "write_s": round(write_s, 4),
                    "total_s": round(time.perf_counter() - t_total, 4),
                })
            return raw["result"]
    output.parent.mkdir(parents=True,exist_ok=True)
    guard = lifecycle.worker(resource_name=resource.name, min_free_vram_mb=4096) if use_cuda else nullcontext()
    with TemporaryDirectory(prefix="source-worker-",dir=output.parent) as td:
        inp=Path(td)/"input.json"
        raw_path=Path(td)/"result.json"
        t_wr = time.perf_counter()
        atomic(inp,inputs)
        write_s += time.perf_counter() - t_wr
        try:
            t_lc_enter = time.perf_counter()
            with guard:
                lifecycle_admission_s += time.perf_counter() - t_lc_enter
                t_worker = time.perf_counter()
                process=subprocess.run([resource.worker_python,str(_WORKER),"--adapter",resource.adapter,
                                "--checkpoint",str(Path(resource.checkpoint_path).resolve()),
                                "--device",expected_device,
                                "--input",str(inp),"--output",str(raw_path)],check=True,
                               timeout=1800,env=gpu_env() if use_cuda else cpu_env(),
                               capture_output=True,text=True)
                worker_wall_s += time.perf_counter() - t_worker
                t_lc_exit = time.perf_counter()
            lifecycle_admission_s += time.perf_counter() - t_lc_exit
        except subprocess.CalledProcessError as exc:
            output.with_suffix(".stderr.log").write_text(exc.stderr or "",encoding="utf-8")
            raise RuntimeError(f"{resource.adapter} source evidence worker failed") from exc
        t_wr = time.perf_counter()
        output.with_suffix(".stderr.log").write_text(process.stderr or "",encoding="utf-8")
        write_s += time.perf_counter() - t_wr
        t_val = time.perf_counter()
        raw=read(raw_path)
    if raw.get("device")!=expected_device or "result" not in raw or worker_identity(resource)!=identity:
        raise ValueError("Source evidence worker identity/device mismatch")
    if "audio" in inputs:
        if sha(inputs["audio"])!=key["audio_sha256"]:
            raise ValueError("Source evidence audio changed")
    elif {x["id"]:sha(x["path"]) for x in inputs["items"]}!=key["pcm_sha256"]:
        raise ValueError("Source evidence crop changed")
    validation_s += time.perf_counter() - t_val
    if isinstance(raw.get("load_s"), (int, float)) and not isinstance(raw.get("load_s"), bool):
        model_load_s = float(raw["load_s"])
    if isinstance(raw.get("inference_s"), (int, float)) and not isinstance(raw.get("inference_s"), bool):
        inference_s = float(raw["inference_s"])
    worker_start_s = max(0.0, worker_wall_s - model_load_s - inference_s)
    t_wr = time.perf_counter()
    atomic(output,{"key":key,"raw":raw,"digest":policy.digest(raw)})
    write_s += time.perf_counter() - t_wr
    if isinstance(metrics, dict):
        metrics.update({
            "status": "fresh",
            "reused_from_prior_run": False,
            "adapter": resource.adapter,
            "device": expected_device,
            "lifecycle_admission_s": round(lifecycle_admission_s, 4),
            "worker_wall_s": round(worker_wall_s, 4),
            "worker_start_s": round(worker_start_s, 4),
            "model_load_s": round(model_load_s, 4),
            "inference_s": round(inference_s, 4),
            "model_loaded": True,
            "validation_s": round(validation_s, 4),
            "write_s": round(write_s, 4),
            "total_s": round(time.perf_counter() - t_total, 4),
            **({"item_inference_s": raw["item_inference_s"]} if isinstance(raw.get("item_inference_s"), dict) else {}),
        })
    return raw["result"]


def pcm_slice(parent,target,lo,hi):
    with wave.open(str(parent),"rb") as f:
        if (f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getcomptype())!=(1,2,policy.RATE,"NONE"):
            raise ValueError("Parent PCM format mismatch")
        if not 0<=lo<hi<=f.getnframes():
            raise ValueError("Source crop outside parent clock")
        f.setpos(lo)
        data=f.readframes(hi-lo)
    if len(data)!=(hi-lo)*2:
        raise ValueError("Truncated source crop")
    target.parent.mkdir(parents=True,exist_ok=True)
    # Publish whole: an interrupted write must not be reused as a complete crop.
    tmp=target.with_name("."+target.name+".tmp")
    try:
        with wave.open(str(tmp),"wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(policy.RATE)
            f.writeframes(data)
        os.replace(tmp,target)
    finally:
        tmp.unlink(missing_ok=True)


def _loop_text(text):
    normalized=policy.normalized(text)
    # Quarantine long exact periodic strings, not ordinary short repetitions.
    # Raw recognizer observations remain available for diagnostic adjudication.
    return any(len(normalized)>=max(16,8*n) and
               normalized==normalized[:n]*(len(normalized)//n)
               for n in range(1,min(12,len(normalized)//8)+1)
               if len(normalized)%n==0)


def project(rows,w,*,independent=False):
    """Project bounded segments; quarantine clearly pathological ASR loops."""
    lo,hi=w["start_sample"]/policy.RATE,w["end_sample"]/policy.RATE
    duration=hi-lo
    accepted=[]
    rejected=[]
    seen=set()
    loops=set()
    if independent:
        # A long uninterrupted run of identical segment hypotheses is not
        # eight independently corroborated speech occurrences. Retain them
        # as rejected evidence without affecting ordinary short repetitions.
        runs=[]
        for i,row in enumerate(rows):
            txt=policy.normalized(row.get("source_text","")) if isinstance(row.get("source_text"),str) else ""
            if runs and txt and runs[-1][0]==txt:
                runs[-1][1].append(i)
            else:
                runs.append((txt,[i]))
        loops={i for txt,indices in runs if txt and len(indices)>=8 for i in indices}
    for i,row in enumerate(rows):
        uid=row.get("id")
        if not isinstance(uid,str) or uid in seen or not isinstance(row.get("source_text"),str):
            raise ValueError("Invalid observation identity")
        seen.add(uid)
        iv=policy.interval(row)
        if (iv is None or iv[1]>duration+.000001 or not row["source_text"].strip()
                or independent and any(type(row.get(k)) not in (float,int)
                    or not math.isfinite(row[k]) for k in ("avg_logprob","no_speech_prob"))):
            rejected.append({"row":row,"reason":"unusable_crop_segment"})
            continue
        if independent and (i in loops or _loop_text(row["source_text"])):
            rejected.append({"row":row,"reason":"pathological_repetition_hypothesis"})
            continue
        accepted.append({**row,"source_start":lo+iv[0],"source_end":min(hi,lo+iv[1]),
                         "crop_interval":iv,"source_offset_s":lo})
    return accepted,rejected


def row_projection(rows):
    return [{k:r.get(k) for k in ("id","source_text","speaker_id","source_start","source_end",
                                  "source_lineage","timestamp_provenance")} for r in rows]


def build_interpretation(recording, rows, decisions, *, acquisition):
    native_rows=deepcopy(recording["utterances"])
    ledger={"schema":SCHEMA,"policy":policy.POLICY,
            "native_source_identity":_source_identity(recording),
            "native_utterances":native_rows,"native_utterances_sha256":policy.digest(native_rows),
            "selected_source_sha256":policy.digest(row_projection(rows)),
            "decisions":decisions,"acquisition":acquisition}
    out={**recording,"utterances":rows,"source_interpretation":ledger}
    # Native speaker inventory stays available as native observation. Effective
    # labels are an explicit independent projection, not overwritten identity.
    ledger["effective_speaker_ids"]=list(dict.fromkeys(r["speaker_id"] for r in rows))
    validate_interpretation(out)
    return out


def validate_interpretation(contract):
    """Validate immutable origin and selected row identity for offline consumers."""
    for key in ("native_dialogue","source_quality","source_interpretation"):
        if contract.get(key) is not None and not isinstance(contract[key],dict):
            raise ValueError(f"Invalid {key} contract metadata")
    native_header=contract.get("native_dialogue") or {}
    if "supplementary_observation" in native_header:
        raise ValueError("Supplementary MOSS observation cannot be used as a recording or subtitle contract")
    ledger=contract.get("source_interpretation")
    if ledger is None:
        quality=contract.get("source_quality") or {}
        if ("source_recovery" in quality or
                any((r.get("source_lineage") or {}).get("policy")==policy.POLICY
                    or (r.get("timestamp_provenance") or {}).get("speaker_scope")=="interpreted_occurrence"
                    or r.get("alignment_status")=="source_interpreted"
                    for r in contract.get("utterances",[]))):
            raise ValueError("Source interpretation ledger missing")
        return
    if ledger.get("schema")!=SCHEMA or ledger.get("policy")!=policy.POLICY:
        raise ValueError("Unsupported source interpretation policy")
    native=ledger["native_utterances"]
    base={**contract,"utterances":native}
    validate_moss_contract(base)
    if (ledger["native_utterances_sha256"]!=policy.digest(native)
            or ledger["native_source_identity"]!=_source_identity(base)
            or ledger["selected_source_sha256"]!=policy.digest(row_projection(contract["utterances"]))):
        raise ValueError("Source interpretation identity mismatch")
    by_id={r["id"]:r for r in native}
    rows=contract["utterances"]
    ids=[r["id"] for r in rows]
    withheld={d.get("native_id") for d in ledger["decisions"] if d.get("kind")=="withheld"}
    if (len(ids)!=len(set(ids)) or not set(by_id)-withheld<=set(ids) or withheld&set(ids)
            or any(r.get("utterance_id") not in (None,r["id"]) for r in rows)):
        raise ValueError("Source interpretation loses, duplicates or aliases native occurrence")
    changed={r["id"] for r in rows if r.get("source_lineage")}
    decided=[uid for decision in ledger["decisions"] for uid in decision["interpreted_ids"]]
    if len(decided)!=len(set(decided)) or set(decided)!=changed:
        raise ValueError("Source interpretation decision inventory mismatch")
    selected={r["id"]:r for r in rows}
    kinds={"split":"repeated_occurrence_split","retiming":"corroborated_retiming",
           "speaker_reassignment":"provisional_speaker_reassignment",
           "secondary_speech":"secondary_speech","uncovered_speech":"uncovered_speech",
           "source_track_reading":"source_track_reading"}
    for decision in ledger["decisions"]:
        kind=decision.get("kind")
        outputs=decision["interpreted_ids"]
        origin=decision.get("native_id")
        if kind=="withheld":
            # A withheld native event leaves the selected source; the native
            # observation stays in the ledger.
            pol=decision.get("policy")
            quality=contract.get("source_quality") or {}
            if origin not in by_id or outputs or pol not in (UNSUPPORTED_POLICY,SUNG_LYRIC_POLICY):
                raise ValueError("Source interpretation decision lineage mismatch")
            nom_key="unsupported_event_nominations" if pol==UNSUPPORTED_POLICY else "sung_event_nominations"
            if quality:
                noms=quality.get(nom_key)
                if (not isinstance(noms,list)
                        or not any(n["event_id"]==origin and n["disposition"]=="withheld"
                                   for n in noms)):
                    raise ValueError("Source interpretation decision lineage mismatch")
            continue
        if kind in {"secondary_speech","uncovered_speech"}:
            valid=(len(outputs)==1 and origin is None and outputs[0] not in by_id)
            expected_origins=[]
        elif kind in {"split","retiming","speaker_reassignment","source_track_reading"}:
            valid=(origin in by_id and len(outputs)==(2 if kind=="split" else 1)
                   and outputs[0]==origin and all(uid not in by_id for uid in outputs[1:]))
            expected_origins=[origin]
        else:
            valid=False
            expected_origins=[]
        if (not valid or any(selected[uid]["source_lineage"].get("kind")!=kinds.get(kind)
                             or selected[uid]["source_lineage"].get("native_occurrence_ids")!=expected_origins
                             for uid in outputs)):
            raise ValueError("Source interpretation decision lineage mismatch")
    quality=contract.get("source_quality") or {}
    if "source_recovery" in quality:
        summary=quality["source_recovery"]
        if (not isinstance(summary,dict) or summary.get("decisions")!=ledger["decisions"]
                or quality.get("applied_corrections")!=len(ledger["decisions"])
                or quality.get("selected_source_sha256")!=ledger["selected_source_sha256"]):
            raise ValueError("Source recovery report disagrees with interpretation")
    if ledger.get("effective_speaker_ids")!=list(dict.fromkeys(r["speaker_id"] for r in rows)):
        raise ValueError("Effective speaker inventory mismatch")
    duration=contract["native_dialogue"]["decoded_duration_s"]
    track=quality.get("source_track")
    short_cues=policy._short_caption_gaps(track)
    claimed_cues=set()
    for r in rows:
        uid=r["id"]
        ln=r.get("source_lineage")
        if not ln:
            if uid not in by_id or row_projection([r])!=row_projection([by_id[uid]]):
                raise ValueError("Unbound source interpretation change")
        else:
            if (ln.get("policy")!=policy.POLICY or not policy.interval(r)
                    or r["source_end"]>duration
                    or not set(ln.get("native_occurrence_ids",[]))<=set(by_id)):
                raise ValueError("Invalid interpreted occurrence")
            evidence=ln.get("evidence") or {}
            if evidence.get("correspondence")=="short_caption_acoustic_match" or "caption_cue_id" in evidence:
                cue_id=evidence.get("caption_cue_id")
                cue=short_cues.get(cue_id)
                if (ln.get("kind")!="uncovered_speech" or not isinstance(cue_id,str) or not cue_id
                        or cue_id in claimed_cues or not evidence.get("caption_alignment_sha256")
                        or evidence.get("correspondence")!="short_caption_acoustic_match"
                        or ln.get("speaker_status")!="unresolved_crop_local" or r["speaker_id"]!="unknown-"+uid
                        or evidence.get("moss_interval")!=policy.interval(r)
                        or not evidence.get("independent_id")
                        or (track is not None and (cue is None
                             or evidence["caption_alignment_sha256"]!=policy.caption_alignment_sha256(track, cue_id)
                             or policy.normalized(cue["text"])!=policy.normalized(r["source_text"])
                             or policy.overlap(cue["interval"],policy.interval(r))<=0))):
                    raise ValueError("Recovered caption occurrence lost its cue binding")
                claimed_cues.add(cue_id)
            for origin_id in ln.get("native_occurrence_ids",[]):
                origin=by_id[origin_id]
                if (ln.get("native_interval")!=policy.interval(origin)
                        or ln.get("native_speaker_id")!=origin["speaker_id"]):
                    raise ValueError("Interpreted observation lost native lineage")


def withhold_unsupported(native, contract, report):
    """Withhold native events the source-quality report nominates for withholding.

    An event a source decision already reinterpreted is left to that decision.
    Confirmed editorial dialogue cues (from lyric-marking embedded tracks or
    burned-in dialogue captions) protect sung-nominated events from suppression.
    Returns the contract and the report with the decision inventory updated.
    """
    protected=set((report.get("source_track") or {}).get("dialogue_protected_event_ids") or ())
    sung_nominations=report.get("sung_event_nominations")
    sung_updated=False
    if sung_nominations is not None and protected:
        updated=[]
        for n in sung_nominations:
            if n["disposition"]=="withheld" and n["event_id"] in protected:
                updated.append({**n,"disposition":"unresolved","reason":"protected_by_track_dialogue_cue"})
                sung_updated=True
            else:
                updated.append(n)
        if sung_updated:
            report={**report,"sung_event_nominations":updated}
            sung_nominations=updated
    wanted=[]
    seen=set()
    for n in report.get("unsupported_event_nominations") or []:
        if n["disposition"]=="withheld" and n["event_id"] not in seen:
            wanted.append((n["event_id"],UNSUPPORTED_POLICY,None))
            seen.add(n["event_id"])
    for n in sung_nominations or []:
        if n["disposition"]=="withheld" and n["event_id"] not in seen:
            wanted.append((n["event_id"],SUNG_LYRIC_POLICY,n.get("reason") or "sustained_sung_passage_without_speech"))
            seen.add(n["event_id"])
    ledger=contract.get("source_interpretation")
    decisions=list(ledger["decisions"]) if ledger else []
    touched={uid for d in decisions for uid in d["interpreted_ids"]}|{d.get("native_id") for d in decisions}
    wanted=[item for item in wanted if item[0] not in touched]
    if not wanted:
        if sung_updated and "source_quality" in contract:
            return {**contract,"source_quality":report},report
        return contract,report
    drop_ids={uid for uid,_,_ in wanted}
    rows=[r for r in contract["utterances"] if r["id"] not in drop_ids]
    for uid,pol,reason in wanted:
        entry={"kind":"withheld","native_id":uid,"interpreted_ids":[],"policy":pol}
        if reason is not None:
            entry["reason"]=reason
        decisions.append(entry)
    base={k:v for k,v in contract.items() if k not in ("source_interpretation","source_quality")}
    result=build_interpretation({**base,"utterances":native["utterances"]},rows,decisions,
                                acquisition=ledger["acquisition"] if ledger else {"status":"speech_activity_only"})
    report={**report,"applied_corrections":len(decisions),
            "selected_source_sha256":result["source_interpretation"]["selected_source_sha256"]}
    if "source_recovery" in report:
        report["source_recovery"]={**report["source_recovery"],"decisions":decisions}
    result["source_quality"]=report
    validate_interpretation(result)
    return result,report


def code_identity():
    """Digests of the code that chooses windows and admits observations."""
    return {"runtime":sha(__file__),"policy":sha(policy.__file__),
            "source_track":sha(source_track.__file__),"assessment":sha(source_assessment.__file__)}


def _window_budget_kind(window):
    return "track" if (window.get("reasons") or [{}])[0].get("kind") in ("track", "silence_drift") else "shared"


def _burned_caption_alignment(recording, track, cues, *, observations=()):
    track = {k: v for k, v in track.items() if k != "supplemental_cue_ids"}
    supplemental_ids = [c["id"] for c in cues if "native_owner" in c]
    supplemental_ids.extend(o["cue"]["id"] for o in observations if o["native_owner"] is None)
    if supplemental_ids:
        track["supplemental_cue_ids"] = supplemental_ids
    if observations:
        track["supplemental_acoustic_sha256"] = policy.digest(observations)
    record = source_track.align(recording["utterances"], cues, recording["source_language"])
    return {**record, "recording_sha256": policy.digest(recording), "track": track}


def _promote_burned_captions(recording, baseline, candidates, cases, *, tracks, overlaps, ordinary_rows=()):
    from nvidia_transcribe.recognition_hints import select_burned_caption_supplements

    observed = policy.corroborated_caption_observations(
        recording, candidates, cases, speech=tracks["speech"], overlaps=overlaps, singing=tracks["singing"],
    )
    observed = [o for o in observed if "gap_occurrence" not in o
                or not any(_late_gap_conflicts(o, row) for row in ordinary_rows)]
    supported = [{**o["cue"], **({"native_owner": o["native_owner"]} if o["native_owner"] else {})}
                 for o in observed]
    selected = select_burned_caption_supplements(
        recording["utterances"], baseline, supported, recording["source_language"],
    )
    accepted = {c["id"] for c in selected}
    return selected, [o for o in observed if o["cue"]["id"] in accepted]


def _late_gap_conflicts(observation, row):
    if policy.overlap(observation["gap_occurrence"], policy.interval(row)) > 0:
        return True
    heard = observation.get("independent_interval")
    if observation.get("kind") == "captioned_gap" and heard and policy.overlap(heard, policy.interval(row)) > .15:
        return True
    evidence = (row.get("source_lineage") or {}).get("evidence") or {}
    if (observation["window_id"], observation["independent_id"]) == (
        evidence.get("case_id"), evidence.get("independent_id"),
    ):
        return True
    prior = evidence.get("independent_interval")
    return bool(prior and heard and policy.overlap(prior, heard) > .5 * min(prior[1] - prior[0], heard[1] - heard[0])
                and policy.normalized(row["source_text"]) == policy.normalized(observation["cue"].get("text", "")))


def _append_late_caption_gaps(recording, rows, observations, cases, *, track, speech, overlaps, outcomes):
    """Allocate only exact late acoustic pairs, keeping ordinary rows and decisions."""
    missed = {c["cue_id"]: c for c in track["missed_lines"]}
    by_window = {c["window"]["id"]: c for c in cases}
    accepted, decisions, recovered_cues = list(rows), [], set()
    used = set()
    for item in observations:
        cue_id = item["cue"]["id"]
        if cue_id not in missed or "moss_id" not in item:
            continue
        key = (item["window_id"], item["independent_id"])
        if key in used or any(_late_gap_conflicts(item, r) for r in accepted):
            continue
        case = by_window[item["window_id"]]
        scope = {**track, "missed_lines": [missed[cue_id]], "silence_timing_drifts": []}
        scoped_case = {**case, "window": {**case["window"], "reasons": [{
            "kind": item["kind"], "interval": missed[cue_id]["interval"], "native_ids": [], "cue_id": cue_id,
        }]}, "moss": [r for r in case["moss"] if r["id"] == item["moss_id"]],
            "independent": [r for r in case["independent"] if r["id"] == item["independent_id"]]}
        local_outcomes = {}
        proposed, new_decisions = policy.reconcile(recording, [scoped_case], speech, overlaps,
                                                    track_block=scope, caption_outcomes=local_outcomes)
        if new_decisions:
            added_id, = new_decisions[0]["interpreted_ids"]
            added = next(r for r in proposed if r["id"] == added_id)
            accepted.append(added)
            decisions.extend(new_decisions)
            recovered_cues.add(cue_id)
            used.add(key)
            outcomes.update(local_outcomes)
    if decisions:
        accepted.sort(key=lambda r: (policy.interval(r) is None, (policy.interval(r) or [0])[0]))
    return accepted, decisions, recovered_cues


def recover_source(recording, *, media_path, resources, lifecycle, output_dir,
                   resume=True, track_alignment=None, prior_activity=None):
    t_total = time.perf_counter()
    extract_decode_s = 0.0
    lifecycle_admission_s = 0.0
    worker_start_s = 0.0
    model_load_s = 0.0
    inference_s = 0.0
    validation_s = 0.0
    adjudication_s = 0.0
    write_s = 0.0
    model_load_counts = {
        "source_overlap": 0,
        "source_challenger": 0,
        "asr": 0,
        "source_voice": 0,
        "audio_adjudication": 0,
    }
    stage_timings = {}

    if not configured(resources) or lifecycle is None or media_path is None:
        raise ValueError("Source recovery needs original media and admitted acoustic resources")
    t0 = time.perf_counter()
    validate_moss_contract(recording,media_path=media_path)
    validation_s += time.perf_counter() - t0
    root=Path(output_dir).resolve()/"source-recovery"
    root.mkdir(parents=True,exist_ok=True)
    report,activity_resume=assess_recording_activity(recording,media_path=media_path,
                 resource=resources["speech_activity"],output_dir=root,resume=resume,
                 prior=prior_activity)
    t0 = time.perf_counter()
    activity=read(root/"speech-activity.raw.json")["activity"]
    if assess_native_dialogue(recording,activity)!=report:
        raise ValueError("Retained activity report mismatch")
    tracks=activity["event_intervals"]
    native=recording["native_dialogue"]
    track_block=None
    caption_candidates, caption_cues, non_story_intervals = [], [], []
    caption_observations = []
    caption_checks = {}
    projected_alignment = None
    if track_alignment is not None:
        track_block=nominate_track_differences(recording,track_alignment,
            language=recording["source_language"],activity=activity)
        track = track_alignment.get("track") or {}
        if track.get("origin") == "burned_in_caption" and track.get("reader_sha256"):
            from nvidia_transcribe.burned_caption_reader import TEXT_POLICY, burned_caption_cues
            from nvidia_transcribe.recognition_hints import _in_recording_script, read_burned_caption_track

            reader, _ = read_burned_caption_track(output_dir, track)
            if reader is None or reader.get("media_sha256") != recording["source"]["content_sha256"]:
                if track.get("supplemental_cue_ids"):
                    raise ValueError("Supplemental caption evidence does not bind the recording")
            else:
                non_story_intervals = [{"start_s": c["start_s"], "end_s": c["end_s"], "kind": c["segment_kind"]}
                                       for c in reader.get("captions") or []
                                       if c.get("segment_kind") in {"advertisement", "credits"}]
                if reader.get("text_policy") == TEXT_POLICY:
                    language = recording["source_language"]
                    supplemental = set(track.get("supplemental_cue_ids") or ())
                    singing = policy.union(tracks["singing"], native["decoded_duration_s"])
                    caption_cues = _in_recording_script([
                        c for c in burned_caption_cues(reader) if "native_owner" not in c
                        or c["id"] in supplemental and policy.covered([c["start"], c["end"]], singing)
                        < 0.5 * (c["end"] - c["start"])
                    ], language)
                    caption_candidates = _in_recording_script(burned_caption_cues(reader, pending=True), language)
                    if supplemental - {c["id"] for c in caption_cues}:
                        projected_alignment = _burned_caption_alignment(recording, track, caption_cues)
                        track_block = nominate_track_differences(recording, projected_alignment,
                                                                 language=language, activity=activity)
        report={**report,"source_track":track_block}
    identities={role:worker_identity(resources[role]) for role in
                ("source_overlap","source_challenger",*OPTIONAL_ROLES) if resources.get(role)}
    identities["asr"]=_resource_identity(resources["asr"])
    binding={"policy":policy.POLICY,"source_identity":_source_identity(recording),
             "activity_identity":policy.digest(activity),"resources":identities,
             "source_track_alignment_sha256":(track_block or {}).get("alignment_sha256"),
             **({"burned_caption_candidates_sha256":policy.digest(caption_candidates)} if caption_candidates else {}),
             "code":code_identity()}
    run=root/policy.digest(binding)[:32]
    run.mkdir(exist_ok=True)
    marker=run/"inputs.json"
    if marker.is_file() and read(marker)!=binding:
        raise ValueError("Source recovery checkpoint binding mismatch")
    validation_s += time.perf_counter() - t0
    t_wr = time.perf_counter()
    atomic(marker,binding)
    write_s += time.perf_counter() - t_wr
    def prior_receipts(name):
        return sorted(p for p in root.glob("*/"+name) if p.parent!=run)

    overlap_metrics = {}
    challenger_metrics = {}
    voice_metrics = {}
    per_crop_moss = []
    moss_fresh = 0
    moss_reused = 0
    moss_unavailable = 0
    adjudication_result = None
    adjudication_status = "skipped_no_source_track"
    adjudication_worker_metrics = []
    voice_items = []
    remaining_shared_budget = 0
    adjudication_budget = 0

    with TemporaryDirectory(prefix="parent-pcm-",dir=run) as temp:
        parent=Path(temp)/"recording.wav"
        t0 = time.perf_counter()
        media=probe_media(media_path,audio_stream_index=recording["source"]["selected_audio_stream"])
        duration=extract_wav_segment(media.path,start_s=0,duration_s=media.duration_s,out_wav=parent,
                                  audio_stream_index=recording["source"]["selected_audio_stream"])
        extract_decode_s += time.perf_counter() - t0
        t0 = time.perf_counter()
        if duration!=native["decoded_duration_s"] or sha(parent)!=native["audio_sha256"]:
            raise ValueError("Decoded parent audio mismatch")
        validation_s += time.perf_counter() - t0
        obs=worker(resources["source_overlap"],identities["source_overlap"],{"audio":str(parent)},
                   run/"overlap.json",resume,prior_outputs=prior_receipts("overlap.json"),
                   lifecycle=lifecycle,metrics=overlap_metrics)
        lifecycle_admission_s += overlap_metrics.get("lifecycle_admission_s", 0.0)
        worker_start_s += overlap_metrics.get("worker_start_s", 0.0)
        model_load_s += overlap_metrics.get("model_load_s", 0.0)
        inference_s += overlap_metrics.get("inference_s", 0.0)
        validation_s += overlap_metrics.get("validation_s", 0.0)
        write_s += overlap_metrics.get("write_s", 0.0)
        if overlap_metrics.get("model_loaded"):
            model_load_counts["source_overlap"] += 1
        stage_timings["overlap"] = {k: overlap_metrics[k] for k in (
            "status","lifecycle_admission_s","worker_start_s","model_load_s","inference_s",
            "validation_s","write_s","total_s") if k in overlap_metrics}
        t0 = time.perf_counter()
        if obs["duration_s"]!=duration:
            raise ValueError("Overlap observation duration mismatch")
        overlaps=policy.union([[max(0.,s),min(duration,e)] for s,e in obs["intervals"]
                               if 0<=s<e<=duration+.000001],duration)
        # Reject, rather than silently omit, malformed detector output.
        if any(not 0<=s<e<=duration+.000001 for s,e in obs["intervals"]):
            raise ValueError("Invalid overlap observation bounds")
        windows,deferred=policy.windows(recording,report,overlaps,tracks["speech"],
                                        non_story_intervals=non_story_intervals or None,
                                        caption_candidates=caption_candidates, caption_singing=tracks["singing"])
        validation_s += time.perf_counter() - t0
        t_wr = time.perf_counter()
        atomic(run/"windows.json",{"windows":windows,"deferred":deferred})
        write_s += time.perf_counter() - t_wr
        cases=[]
        items=[]
        crops=[]
        try:
            t_slice = time.perf_counter()
            for w in windows:
                case=run/w["id"]
                crop=case/"crop.wav"
                pcm_slice(parent,crop,w["start_sample"],w["end_sample"])
                crops.append(crop)
                items.append({"id":w["id"],"path":str(crop)})
            extract_decode_s += time.perf_counter() - t_slice
            if items:
                independent=worker(resources["source_challenger"],identities["source_challenger"],
                        {"items":items,"language":recording["source_language"]},
                        run/"independent.json",resume,prior_outputs=prior_receipts("independent.json"),
                        lifecycle=lifecycle,metrics=challenger_metrics)
                lifecycle_admission_s += challenger_metrics.get("lifecycle_admission_s", 0.0)
                worker_start_s += challenger_metrics.get("worker_start_s", 0.0)
                model_load_s += challenger_metrics.get("model_load_s", 0.0)
                inference_s += challenger_metrics.get("inference_s", 0.0)
                validation_s += challenger_metrics.get("validation_s", 0.0)
                write_s += challenger_metrics.get("write_s", 0.0)
                if challenger_metrics.get("model_loaded"):
                    model_load_counts["source_challenger"] += 1
                stage_timings["challenger"] = {k: challenger_metrics[k] for k in (
                    "status","lifecycle_admission_s","worker_start_s","model_load_s","inference_s",
                    "validation_s","write_s","total_s") if k in challenger_metrics}
                t0 = time.perf_counter()
                if set(independent)!={w["id"] for w in windows}:
                    raise ValueError("Independent ASR response inventory mismatch")
                validation_s += time.perf_counter() - t0
            else:
                independent={}
                stage_timings["challenger"] = {"status": "empty", "total_s": 0.0}
            moss_stage_t0 = time.perf_counter()
            moss_batch_items = []
            crop_shas = {}
            for w, item in zip(windows, items):
                case = run / w["id"]
                crop = Path(item["path"])
                t0 = time.perf_counter()
                crop_sha = sha(crop)
                validation_s += time.perf_counter() - t0
                crop_shas[w["id"]] = crop_sha
                moss_batch_items.append({
                    "id": w["id"],
                    "crop_path": crop,
                    "output_dir": case / "recognition",
                    "expected_duration_s": (w["end_sample"] - w["start_sample"]) / policy.RATE,
                    "crop_sha256": crop_sha,
                })
            moss_batch = process_moss_supplementary_batch(
                moss_batch_items,
                resource=resources["asr"],
                lifecycle=lifecycle,
                source_language=recording["source_language"],
                resume=resume,
                hotwords=tuple((recording.get("native_dialogue") or {}).get("recognition_hotwords") or ()),
                identity=identities["asr"],
                work_dir=temp,
            )
            batch_meta = moss_batch["batch"]
            if batch_meta.get("model_loaded"):
                model_load_counts["asr"] += 1
            batch_lc_s = batch_meta.get("lifecycle_admission_s", 0.0)
            batch_start_s = batch_meta.get("worker_start_s", 0.0)
            batch_load_s = batch_meta.get("load_s", 0.0)
            batch_id_s = batch_meta.get("identity_s", 0.0)
            lifecycle_admission_s += batch_lc_s
            worker_start_s += batch_start_s
            model_load_s += batch_load_s
            validation_s += batch_id_s

            for w, item in zip(windows, items):
                t_crop = time.perf_counter()
                case = run / w["id"]
                crop = Path(item["path"])
                crop_sha = crop_shas[w["id"]]
                expected_duration = (w["end_sample"] - w["start_sample"]) / policy.RATE
                item_res = moss_batch["items"][w["id"]]
                mt = item_res.get("timings") or {}
                crop_status = item_res["status"]

                t0 = time.perf_counter()
                independent_raw = independent[w["id"]]
                if (independent_raw["duration_s"] != round(expected_duration, 6)
                        or independent_raw["language"] != recording["source_language"]):
                    raise ValueError("Independent crop duration/language mismatch")
                other, invalid_other = project(independent_raw["segments"], w, independent=True)

                if crop_status == "unknown_attempt":
                    moss, invalid_moss = [], []
                    moss_gen_sha = None
                    moss_disp = {
                        "status": "unknown_attempt",
                        "nonlexical_spans": [],
                        "reason": item_res.get("reason", "unresolved_prior_attempt"),
                    }
                    moss_unavailable += 1
                else:
                    observed = item_res["contract"]
                    if (observed["native_dialogue"]["decoded_duration_s"] != round(expected_duration, 6)
                            or observed["native_dialogue"]["audio_sha256"] != crop_sha
                            or sha(crop) != crop_sha
                            or observed["model_provenance"]["resource_identity"] != identities["asr"]):
                        raise ValueError("MOSS crop receipt mismatch")
                    moss, invalid_moss = project(observed["utterances"], w)
                    moss_gen_sha = observed["native_dialogue"]["generation_sha256"]
                    moss_disp = observed["native_dialogue"]["supplementary_observation"]
                    if (moss_disp or {}).get("status", "").startswith("rejected_"):
                        moss_unavailable += 1
                    elif crop_status == "reused":
                        moss_reused += 1
                    else:
                        moss_fresh += 1

                crop_val_s = mt.get("validation_s", 0.0) + (time.perf_counter() - t0)
                body = {
                    "window": w,
                    "crop_sha256": crop_sha,
                    "moss_generation_sha256": moss_gen_sha,
                    "moss_disposition": moss_disp,
                    "moss": moss,
                    "independent": other,
                    "invalid_moss": invalid_moss,
                    "invalid_independent": invalid_other,
                }
                t_wr = time.perf_counter()
                atomic(case / "observations.json", body)
                crop_wr_s = mt.get("write_s", 0.0) + (time.perf_counter() - t_wr)
                cases.append(body)

                crop_ext_s = mt.get("extract_decode_s", 0.0)
                crop_inf_s = mt.get("inference_s", 0.0)
                extract_decode_s += crop_ext_s
                inference_s += crop_inf_s
                validation_s += crop_val_s
                write_s += crop_wr_s
                disp_status = (moss_disp or {}).get("status", "")
                per_crop_moss.append({
                    "window_id": w["id"],
                    "budget": _window_budget_kind(w),
                    "status": crop_status,
                    "disposition": disp_status,
                    "extract_decode_s": round(crop_ext_s, 4),
                    "identity_s": 0.0,
                    "lifecycle_admission_s": 0.0,
                    "worker_start_s": 0.0,
                    "model_load_s": 0.0,
                    "inference_s": round(crop_inf_s, 4),
                    "validation_s": round(crop_val_s, 4),
                    "write_s": round(crop_wr_s, 4),
                    "total_s": round(mt.get("total_s", 0.0) + (time.perf_counter() - t_crop), 4),
                })
            stage_timings["moss_crops"] = {
                "count": len(per_crop_moss),
                "fresh": moss_fresh,
                "reused": moss_reused,
                "unavailable": moss_unavailable,
                "model_load_count": model_load_counts["asr"],
                "extract_decode_s": round(sum(c["extract_decode_s"] for c in per_crop_moss), 4),
                "identity_s": round(batch_id_s, 4),
                "lifecycle_admission_s": round(batch_lc_s, 4),
                "worker_start_s": round(batch_start_s, 4),
                "model_load_s": round(batch_load_s, 4),
                "inference_s": round(sum(c["inference_s"] for c in per_crop_moss), 4),
                "validation_s": round(sum(c["validation_s"] for c in per_crop_moss), 4),
                "write_s": round(sum(c["write_s"] for c in per_crop_moss), 4),
                "peak_allocated_bytes": batch_meta.get("peak_allocated_bytes"),
                "peak_reserved_bytes": batch_meta.get("peak_reserved_bytes"),
                "total_s": round(time.perf_counter() - moss_stage_t0, 4),
            }
            t0 = time.perf_counter()
            caption_outcomes={r["cue_id"]:{"status":"deferred","reason":r.get("skipped","shared_window_budget")}
                              for r in deferred if r["kind"]=="captioned_gap"}
            rows,decisions=policy.reconcile(recording,cases,tracks["speech"],overlaps,
                                            track_block=track_block,caption_outcomes=caption_outcomes)
            validation_s += time.perf_counter() - t0
            advice=[]
            voice_profiles={}
            if resources.get("source_voice"):
                t0 = time.perf_counter()
                targets=policy.voice_targets(recording,tracks["speech"],tracks["music"],
                                              tracks["singing"],overlaps)
                profiles=policy.voice_target_profiles(recording,tracks["speech"],tracks["music"],
                                                       tracks["singing"],overlaps)
                voice_profiles={r["id"]:profiles[r["id"]] for r in targets}
                validation_s += time.perf_counter() - t0
                t_slice = time.perf_counter()
                for row in targets:
                    path=run/"voice-crops"/(row["id"]+".wav")
                    pcm_slice(parent,path,round(row["source_start"]*policy.RATE),
                              round(row["source_end"]*policy.RATE))
                    crops.append(path)
                    voice_items.append({"id":row["id"],"path":str(path)})
                extract_decode_s += time.perf_counter() - t_slice
                if voice_items:
                    vectors=worker(resources["source_voice"],identities["source_voice"],
                                   {"items":voice_items},run/"voice.json",resume,
                                   prior_outputs=prior_receipts("voice.json"),metrics=voice_metrics)
                    lifecycle_admission_s += voice_metrics.get("lifecycle_admission_s", 0.0)
                    worker_start_s += voice_metrics.get("worker_start_s", 0.0)
                    model_load_s += voice_metrics.get("model_load_s", 0.0)
                    inference_s += voice_metrics.get("inference_s", 0.0)
                    validation_s += voice_metrics.get("validation_s", 0.0)
                    write_s += voice_metrics.get("write_s", 0.0)
                    if voice_metrics.get("model_loaded"):
                        model_load_counts["source_voice"] += 1
                    stage_timings["voice"] = {k: voice_metrics[k] for k in (
                        "status","lifecycle_admission_s","worker_start_s","model_load_s","inference_s",
                        "validation_s","write_s","total_s") if k in voice_metrics}
                    t0 = time.perf_counter()
                    if set(vectors)!={r["id"] for r in targets}:
                        raise ValueError("Voice observation inventory mismatch")
                    advice=policy.voice_advice(targets,vectors,provisional_ids={
                        uid for uid,profile in voice_profiles.items() if profile["provisional_eligible"]})
                    validation_s += time.perf_counter() - t0
                t0 = time.perf_counter()
                rows,voice_decisions=policy.apply_voice_advice(recording,rows,advice)
                decisions.extend(voice_decisions)
                validation_s += time.perf_counter() - t0
                t_wr = time.perf_counter()
                atomic(run/"voice-advice.json",{"target_ids":[r["id"] for r in targets],
                                                "profiles":voice_profiles,
                                                "advice":advice,"decisions":voice_decisions})
                write_s += time.perf_counter() - t_wr
            shared_windows=sum(1 for w in windows if _window_budget_kind(w)=="shared")
            remaining_shared_budget=max(0,policy.MAX_WINDOWS-shared_windows)
            adjudication_budget=remaining_shared_budget
            if track_block is not None:
                from nvidia_transcribe import audio_adjudication
                adjudication_budget=max(
                    remaining_shared_budget,
                    audio_adjudication.DEDICATED_ADJUDICATION_BUDGET,
                )
                heard=[s for c in cases for s in c["independent"]]
                if not track_block.get("nominations"):
                    adjudication_status = "skipped_no_nominations"
                else:
                    adjudication_status = "ran"
                    t_adj = time.perf_counter()
                    adj_sub_before = (
                        extract_decode_s + lifecycle_admission_s + worker_start_s
                        + model_load_s + inference_s + validation_s + write_s
                    )
                    existing_observations = [
                        {
                            "case_id": c["window"]["id"],
                            "crop_window_s": [
                                round(c["window"]["start_sample"] / policy.RATE, 3),
                                round(c["window"]["end_sample"] / policy.RATE, 3),
                            ],
                            "crop_sha256": c["crop_sha256"],
                            "model_binding": identities["source_challenger"],
                            "whisper_segments": c["independent"],
                            "moss_text": " ".join(m["source_text"] for m in c["moss"]) or None,
                        }
                        for c in cases
                    ]
                    def _acquire_dispute_crop(item):
                        nonlocal extract_decode_s, lifecycle_admission_s, worker_start_s, model_load_s
                        nonlocal inference_s, validation_s, write_s
                        lo_s,hi_s=item["crop_window_s"]
                        lo=max(0,int(round(lo_s*policy.RATE)))
                        hi=min(int(round(duration*policy.RATE)),int(round(hi_s*policy.RATE)))
                        if hi<=lo:
                            raise ValueError("Crop outside parent PCM")
                        d_dir=run/"dispute-crops"/item["event_id"]
                        crop_wav=d_dir/"crop.wav"
                        t_s = time.perf_counter()
                        pcm_slice(parent,crop_wav,lo,hi)
                        extract_decode_s += time.perf_counter() - t_s
                        crops.append(crop_wav)
                        c_sha=sha(crop_wav)
                        wm = {}
                        raw_w=worker(resources["source_challenger"],identities["source_challenger"],
                                     {"items":[{"id":item["event_id"],"path":str(crop_wav)}],
                                      "language":recording["source_language"]},
                                     d_dir/"independent.json",resume,lifecycle=lifecycle,metrics=wm)
                        adjudication_worker_metrics.append(wm)
                        lifecycle_admission_s += wm.get("lifecycle_admission_s", 0.0)
                        worker_start_s += wm.get("worker_start_s", 0.0)
                        model_load_s += wm.get("model_load_s", 0.0)
                        inference_s += wm.get("inference_s", 0.0)
                        validation_s += wm.get("validation_s", 0.0)
                        write_s += wm.get("write_s", 0.0)
                        if wm.get("model_loaded"):
                            model_load_counts["audio_adjudication"] += 1
                        segs=[]
                        for seg in (raw_w.get(item["event_id"]) or {}).get("segments") or []:
                            segs.append({**seg,
                                         "source_start":round(lo_s+float(seg["source_start"]),3),
                                         "source_end":round(lo_s+float(seg["source_end"]),3)})
                        return {"whisper_segments":segs,"moss_text":None,"crop_sha256":c_sha}

                    adjudication_result=audio_adjudication.adjudicate_disputed_lines(
                        rows,track_block,language=recording["source_language"],
                        duration_s=duration,media_sha256=recording["source"]["content_sha256"],
                        checkpoint_path=run/audio_adjudication.CHECKPOINT_NAME,
                        acquire_crop=_acquire_dispute_crop,max_windows=adjudication_budget,
                        resume=resume,model_binding=identities["source_challenger"],
                        existing_observations=existing_observations)
                    t_wr = time.perf_counter()
                    atomic(run/"audio-adjudication.json",adjudication_result)
                    write_s += time.perf_counter() - t_wr
                    for seg in adjudication_result["admitted_independent_segments"]:
                        if seg not in heard:
                            heard.append(seg)
                    track_block={**track_block,"audio_adjudication":{
                        k:adjudication_result[k] for k in ("schema","crop_shape","shared_budget",
                                                           "selected_count","deferred_count",
                                                           "reused_existing_count","counts",
                                                           "disposition_counts","dispositions","verdicts")}}
                    adj_wall_s = time.perf_counter() - t_adj
                    adj_sub_after = (
                        extract_decode_s + lifecycle_admission_s + worker_start_s
                        + model_load_s + inference_s + validation_s + write_s
                    )
                    adjudication_s += max(0.0, adj_wall_s - (adj_sub_after - adj_sub_before))
                    stage_timings["adjudication"] = {
                        "status": "ran",
                        "worker_calls": len(adjudication_worker_metrics),
                        "model_load_count": model_load_counts["audio_adjudication"],
                        "disposition_counts": adjudication_result["disposition_counts"],
                        "wall_s": round(adj_wall_s, 4),
                        "total_s": round(adjudication_s, 4),
                    }
                t0 = time.perf_counter()
                rows, track_decisions, dispositions = source_track.admit(
                    rows, track_block, language=recording["source_language"], independent=heard,
                    lineage_policy=policy.POLICY,
                )
                decisions.extend(track_decisions)
                if caption_candidates:
                    for case in cases:
                        for reason in case["window"]["reasons"]:
                            if reason["kind"] == "burned_caption_check":
                                caption_checks.setdefault(reason["cue_id"], []).append({
                                    "window_id": case["window"]["id"], "crop_sha256": case["crop_sha256"],
                                })
                    promoted, caption_observations = _promote_burned_captions(
                        recording, caption_cues, caption_candidates, cases, tracks=tracks, overlaps=overlaps,
                        ordinary_rows=rows,
                    )
                    if promoted:
                        ordinary_block = track_block

                        def _project_late(cur_promoted, cur_observations):
                            alignment = _burned_caption_alignment(
                                recording, ordinary_block["track"], [*caption_cues, *cur_promoted],
                                observations=cur_observations,
                            )
                            proj = nominate_track_differences(
                                recording, alignment, language=recording["source_language"], activity=activity,
                            )
                            cue_map = {o["cue"]["id"]: o for o in cur_observations}
                            noms = [n for n in proj["nominations"] if len(n["cue_ids"]) == 1
                                    and n["cue_ids"][0] in cue_map]
                            blk = {
                                **ordinary_block,
                                "alignment_sha256": proj["alignment_sha256"],
                                "ordinary_alignment_sha256": ordinary_block["alignment_sha256"],
                                "late_promoted_cue_ids": [c["id"] for c in cur_promoted],
                                "track": proj["track"],
                                "nominations": [*ordinary_block["nominations"], *noms],
                                "missed_lines": [*ordinary_block["missed_lines"],
                                    *(c for c in proj["missed_lines"] if c["cue_id"] in cue_map)],
                            }
                            short = policy._short_caption_gaps(ordinary_block)
                            if short:
                                blk["ordinary_short_caption_alignment"] = {
                                    "sha256": ordinary_block["alignment_sha256"], "cue_ids": list(short),
                                }
                            return alignment, blk, noms, cue_map

                        cand_alignment, cand_block, late_nominations, by_cue = _project_late(
                            promoted, caption_observations,
                        )
                        late_outcomes = {}
                        late_rows, late_gap_decisions, recovered_gaps = _append_late_caption_gaps(
                            recording, rows, caption_observations, cases, track=cand_block,
                            speech=tracks["speech"], overlaps=overlaps, outcomes=late_outcomes,
                        )
                        unrecovered_gap_ids = {
                            o["cue"]["id"] for o in caption_observations
                            if o["native_owner"] is None and o["cue"]["id"] not in recovered_gaps
                        }
                        if unrecovered_gap_ids:
                            promoted = [c for c in promoted if c["id"] not in unrecovered_gap_ids]
                            caption_observations = [
                                o for o in caption_observations if o["cue"]["id"] not in unrecovered_gap_ids
                            ]
                            if promoted:
                                cand_alignment, cand_block, late_nominations, by_cue = _project_late(
                                    promoted, caption_observations,
                                )
                                late_outcomes = {}
                                late_rows, late_gap_decisions, _ = _append_late_caption_gaps(
                                    recording, rows, caption_observations, cases, track=cand_block,
                                    speech=tracks["speech"], overlaps=overlaps, outcomes=late_outcomes,
                                )
                        if promoted:
                            projected_alignment = cand_alignment
                            track_block = cand_block
                            rows = late_rows
                            decisions.extend(late_gap_decisions)
                            caption_outcomes.update(late_outcomes)
                            evidence_cases = {c["window"]["id"]: c for c in cases}
                            for n in late_nominations:
                                obs = by_cue[n["cue_ids"][0]]
                                evidence = [r for r in evidence_cases[obs["window_id"]]["independent"]
                                            if r["id"] == obs["independent_id"]]
                                rows, edits, owner_dispositions = source_track.admit(
                                    rows, {**track_block, "nominations": [n]}, language=recording["source_language"],
                                    independent=evidence, lineage_policy=policy.POLICY,
                                )
                                decisions.extend(edits)
                                dispositions.extend(owner_dispositions)
                track_block={**track_block,"admission_policy":source_track.ADMISSION_POLICY,
                             "dispositions":dispositions}
                report={**report,"source_track":track_block}
                validation_s += time.perf_counter() - t0
        finally:
            for crop in crops:
                crop.unlink(missing_ok=True)
        t0 = time.perf_counter()
        if sha(parent)!=native["audio_sha256"] or sha(media_path)!=recording["source"]["content_sha256"]:
            raise ValueError("Source media changed during recovery")
        validation_s += time.perf_counter() - t0
    t0 = time.perf_counter()
    for role,identity in identities.items():
        actual=(_resource_identity(resources[role]) if role=="asr" else worker_identity(resources[role]))
        if actual!=identity:
            raise ValueError("Source recovery resource changed during acquisition")
    alignment_path = run / "corroborated-caption-alignment.json"
    if projected_alignment is not None:
        t_wr = time.perf_counter()
        atomic(alignment_path, projected_alignment)
        write_s += time.perf_counter() - t_wr
        track_block = {**track_block, "alignment_artifact": str(alignment_path.relative_to(Path(output_dir).resolve()))}
        report = {**report, "source_track": track_block}
    accepted_captions = {o["cue"]["id"] for o in caption_observations}
    caption_deferrals = {r["cue_id"]: r["skipped"] for r in deferred if r["kind"] == "burned_caption_check"}
    caption_dispositions = [{"cue_id": c["id"],
        "status": ("corroborated" if c["id"] in accepted_captions else
                   "unresolved" if c["id"] in caption_checks else "deferred"),
        **({"checks": caption_checks[c["id"]]} if c["id"] in caption_checks else
           {"reason": caption_deferrals.get(c["id"], "no_covering_acoustic_crop")}),
    } for c in caption_candidates]
    acquisition={"binding_sha256":policy.digest(binding),"windows":windows,"deferred":deferred,
                 "case_observations_sha256":policy.digest(cases),
                 **({"burned_caption_corroboration": caption_observations,
                     "burned_caption_dispositions": caption_dispositions} if caption_candidates else {}),
                 "moss_dispositions":[{"case_id":c["window"]["id"],
                    "observation":c["moss_disposition"]} for c in cases],
                 "overlap_intervals":overlaps,"voice_advice":advice,"voice_profiles":voice_profiles,
                 "status":("bounded_observations_with_rejected_crops" if any(
                     c["moss_disposition"]["status"].startswith("rejected_")
                     or c["moss_disposition"]["status"] == "unknown_attempt" for c in cases)
                     else "bounded_observations_not_global_truth")}
    result=build_interpretation(recording,rows,decisions,acquisition=acquisition)
    validation_s += time.perf_counter() - t0

    t_wr = time.perf_counter()
    atomic(run/"interpretation.json",result["source_interpretation"])
    write_s += time.perf_counter() - t_wr

    track_window_count = sum(1 for w in windows if _window_budget_kind(w) == "track")
    shared_window_count = len(windows) - track_window_count
    deferred_by_kind = dict(sorted(Counter(d.get("kind", "unknown") for d in deferred).items()))
    challenger_fresh = len(windows) if items and challenger_metrics.get("status") == "fresh" else 0
    challenger_reused = len(windows) if items and challenger_metrics.get("status") == "reused" else 0
    adj_fresh = int((adjudication_result or {}).get("acquired_count", 0))
    adj_reused = int((adjudication_result or {}).get("reused_count", 0)) + int(
        (adjudication_result or {}).get("reused_existing_count", 0)
    )
    adj_deferred = int((adjudication_result or {}).get("deferred_count", 0))
    adj_outside = sum(1 for v in (adjudication_result or {}).get("verdicts") or []
                      if v.get("crop_window_s") is None)
    adj_unavailable = int((adjudication_result or {}).get("unknown_attempt_count", 0)) + adj_outside
    adj_selected = int((adjudication_result or {}).get("selected_count", 0))

    selected_runtime = {
        role: {
            "name": resources[role].name,
            "adapter": resources[role].adapter,
            "device": getattr(resources[role], "device", None) or ("cuda:0" if role == "asr" else "cpu"),
        }
        for role in ("source_overlap", "source_challenger", "asr", *OPTIONAL_ROLES)
        if resources.get(role) is not None
    }
    adj_artifact_present = (run / "audio-adjudication.json").is_file()
    adj_report_present = bool(track_block and "audio_adjudication" in track_block)
    adj_expected = adjudication_status == "ran"
    expected_artifacts = {
        "inputs.json": True,
        "windows.json": True,
        "overlap.json": True,
        "independent.json": bool(items),
        "voice.json": bool(voice_items),
        "voice-advice.json": bool(resources.get("source_voice")),
        "audio-adjudication.json": adj_expected,
        alignment_path.name: projected_alignment is not None,
        "interpretation.json": True,
        TELEMETRY_NAME: True,
    }
    artifact_inventory = {
        name: {"present": (True if name == TELEMETRY_NAME else (run / name).is_file()), "expected": exp}
        for name, exp in expected_artifacts.items()
    }
    artifacts_reconciled = all(v["present"] == v["expected"] for v in artifact_inventory.values())

    total_wall_s = time.perf_counter() - t_total
    timings_s = {
        "extract_decode_s": round(extract_decode_s, 4),
        "lifecycle_admission_s": round(lifecycle_admission_s, 4),
        "worker_start_s": round(worker_start_s, 4),
        "model_load_s": round(model_load_s, 4),
        "worker_start_model_load_s": round(worker_start_s + model_load_s, 4),
        "inference_s": round(inference_s, 4),
        "validation_s": round(validation_s, 4),
        "adjudication_s": round(adjudication_s, 4),
        "write_s": round(write_s, 4),
        "total_wall_s": round(total_wall_s, 4),
    }
    telemetry_summary = {
        "schema": TELEMETRY_SCHEMA,
        "binding_sha256": policy.digest(binding),
        "timings_s": timings_s,
        "stage_timings_s": stage_timings,
        "model_load_counts": {**model_load_counts, "total": sum(model_load_counts.values())},
        "windows": {
            "total": len(windows),
            "track_funded": track_window_count,
            "shared": shared_window_count,
            "shared_budget": policy.MAX_WINDOWS,
            "shared_remaining": remaining_shared_budget,
            "adjudication_budget": adjudication_budget,
            "deferred": len(deferred),
            "deferred_by_kind": deferred_by_kind,
        },
        "items": {
            "moss_crops": {
                "total": len(windows),
                "fresh": moss_fresh,
                "reused": moss_reused,
                "deferred": 0,
                "unavailable": moss_unavailable,
            },
            "challenger_crops": {
                "total": len(windows),
                "fresh": challenger_fresh,
                "reused": challenger_reused,
                "deferred": 0,
                "unavailable": 0,
            },
            "adjudication_disputes": {
                "selected": adj_selected,
                "fresh": adj_fresh,
                "reused": adj_reused,
                "deferred": adj_deferred,
                "unavailable": adj_unavailable,
            },
            "totals": {
                "fresh": moss_fresh + challenger_fresh + adj_fresh,
                "reused": moss_reused + challenger_reused + adj_reused,
                "deferred": len(deferred) + adj_deferred,
                "unavailable": moss_unavailable + adj_unavailable,
            },
        },
        "reconciliation": {
            "selected_runtime": selected_runtime,
            "scheduling": {
                "has_source_track": track_block is not None,
                "track_nomination_count": len((track_block or {}).get("nominations") or []),
                "shared_window_count": shared_window_count,
                "shared_window_budget": policy.MAX_WINDOWS,
                "remaining_shared_budget": remaining_shared_budget,
                "remaining_adjudication_budget": adjudication_budget,
                "non_story_interval_count": len(non_story_intervals),
            },
            "audio_adjudication": {
                "status": adjudication_status,
                "artifact_present": adj_artifact_present,
                "report_present": adj_report_present,
                "reconciled": adj_artifact_present == adj_report_present == adj_expected,
            },
            "artifacts": artifact_inventory,
            "reconciled": artifacts_reconciled and (adj_artifact_present == adj_report_present == adj_expected),
        },
    }
    atomic(run / TELEMETRY_NAME, {**telemetry_summary, "per_crop_moss": per_crop_moss})

    report={**report,"scope":"geometry_acoustic_activity_and_selective_recovery",
            "applied_corrections":len(decisions),"selected_source_sha256":
                result["source_interpretation"]["selected_source_sha256"],
            "source_recovery":{"policy":policy.POLICY,"window_count":len(windows),
                "deferred_nomination_count":len(deferred),"decisions":decisions,
                "moss_dispositions":[{"case_id":c["window"]["id"],
                     "status":c["moss_disposition"]["status"],
                     "nonlexical_count":len(c["moss_disposition"]["nonlexical_spans"])}
                     for c in cases],
                "speaker_evidence_target_count":len(voice_profiles),
                "speaker_provisional_eligible_count":sum(r["provisional_eligible"] for r in voice_profiles.values()),
                "speaker_advice_count":len(advice),"overlap_detection_verified":False,
                "unrecovered_captioned_lines":policy.unrecovered_captioned_lines(track_block,rows,caption_outcomes),
                **({"captioned_gap_outcomes":[{"cue_id":uid,**status} for uid,status in caption_outcomes.items()]}
                   if caption_outcomes else {}),
                "telemetry":telemetry_summary}}
    result["source_quality"]=report
    return result,report,activity_resume

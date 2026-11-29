"""Managed, content-bound acquisition for selective source recovery.

The original recording contract is never modified. The current interpreted
contract is a downstream document, not a replacement native ASR checkpoint.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import wave

from nvidia_transcribe.media import compute_file_sha256, extract_wav_segment, probe_media
from nvidia_transcribe.moss_recording import (
    _resource_identity, process_moss_media, validate_moss_contract,
)
from nvidia_transcribe.speech_activity import assess_recording_activity
from nvidia_transcribe.source_assessment import assess_native_dialogue, _source_identity
from nvidia_transcribe import source_recovery as policy

_WORKER=Path(__file__).with_name("_source_evidence_worker.py")
REQUIRED_ROLES=("speech_activity","source_overlap","source_challenger","asr")
OPTIONAL_ROLES=("source_voice",)
SCHEMA="nemovox-source-interpretation/v1"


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
    if resource.device!="cpu" or resource.adapter not in {
        "pyannote_powerset","whisper_challenger","wespeaker_embedding"}:
        raise ValueError("Source evidence requires an admitted CPU adapter")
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
    return {**os.environ,"CUDA_VISIBLE_DEVICES":"","HF_HUB_OFFLINE":"1",
            "TRANSFORMERS_OFFLINE":"1","HF_HUB_DISABLE_TELEMETRY":"1"}


def worker(resource, identity, inputs, output, resume, *, prior_outputs=()):
    """Persist raw CPU results; reuse only exactly matching acquisition keys.

    A changed interpretation policy must not force another CPU inference when
    the actual worker, inputs and model identity remain identical.
    """
    output=Path(output)
    key={"identity":identity,"inputs":inputs}
    if "audio" in inputs:
        key["audio_sha256"]=sha(inputs["audio"])
    else:
        key["pcm_sha256"]={x["id"]:sha(x["path"]) for x in inputs["items"]}
    # Scratch paths are not semantic identity. Retain only IDs and byte hashes.
    key["inputs"]={k:v for k,v in inputs.items() if k not in ("audio","items")}
    if "items" in inputs:
        key["item_ids"]=[x["id"] for x in inputs["items"]]
    if resume:
        for candidate in (output,*prior_outputs):
            candidate=Path(candidate)
            if not candidate.is_file():
                continue
            retained=read(candidate)
            if retained.get("key")!=key:
                continue
            raw=retained.get("raw")
            if (not isinstance(raw,dict) or raw.get("device")!="cpu" or "result" not in raw
                    or retained.get("digest")!=policy.digest(raw)):
                raise ValueError("Corrupt source evidence checkpoint")
            if candidate!=output:
                atomic(output,retained)
            return raw["result"]
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix="source-worker-",dir=output.parent) as td:
        inp=Path(td)/"input.json"
        raw_path=Path(td)/"result.json"
        atomic(inp,inputs)
        try:
            process=subprocess.run([resource.worker_python,str(_WORKER),"--adapter",resource.adapter,
                            "--checkpoint",str(Path(resource.checkpoint_path).resolve()),
                            "--input",str(inp),"--output",str(raw_path)],check=True,
                           timeout=1800,env=cpu_env(),capture_output=True,text=True)
        except subprocess.CalledProcessError as exc:
            output.with_suffix(".stderr.log").write_text(exc.stderr or "",encoding="utf-8")
            raise RuntimeError(f"{resource.adapter} source evidence worker failed") from exc
        output.with_suffix(".stderr.log").write_text(process.stderr or "",encoding="utf-8")
        raw=read(raw_path)
    if raw.get("device")!="cpu" or "result" not in raw or worker_identity(resource)!=identity:
        raise ValueError("Source evidence worker identity/device mismatch")
    if "audio" in inputs:
        if sha(inputs["audio"])!=key["audio_sha256"]:
            raise ValueError("Source evidence audio changed")
    elif {x["id"]:sha(x["path"]) for x in inputs["items"]}!=key["pcm_sha256"]:
        raise ValueError("Source evidence crop changed")
    atomic(output,{"key":key,"raw":raw,"digest":policy.digest(raw)})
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
    with wave.open(str(target),"wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(policy.RATE)
        f.writeframes(data)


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
    if (len(ids)!=len(set(ids)) or not set(by_id)<=set(ids)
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
           "lexical_correction":"corroborated_lexical_correction"}
    for decision in ledger["decisions"]:
        kind=decision.get("kind")
        outputs=decision["interpreted_ids"]
        origin=decision.get("native_id")
        if kind in {"secondary_speech","uncovered_speech"}:
            valid=(len(outputs)==1 and origin is None and outputs[0] not in by_id)
            expected_origins=[]
        elif kind in {"split","retiming","speaker_reassignment","lexical_correction"}:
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
    lexical = [d for d in ledger["decisions"] if d["kind"] == "lexical_correction"]
    acquisition = ledger["acquisition"]
    inputs = acquisition.get("lexical_inputs")
    if lexical or inputs is not None:
        if (not isinstance(inputs, dict) or inputs.get("policy") != policy.LEXICAL_POLICY
                or acquisition.get("lexical_inputs_sha256") != policy.digest(inputs)
                or acquisition.get("case_observations_sha256") != policy.digest(inputs["cases"])
                or [c["window"] for c in inputs["cases"]] != acquisition.get("windows")
                or len(inputs["cases"]) > policy.MAX_WINDOWS
                or sum(c["window"]["end_sample"]-c["window"]["start_sample"]
                       for c in inputs["cases"]) > policy.MAX_SECONDS*policy.RATE
                or len(inputs["visual_receipts"]) > policy.MAX_LEXICAL_VISUAL):
            raise ValueError("Lexical interpretation acquisition mismatch")
        lexical_ids = {d["native_id"] for d in lexical}
        # Translation/refinement add fields downstream. Reconstruct the
        # native row only for rows not otherwise changed by source recovery.
        before = [by_id[r["id"]] if r["id"] in by_id and
                  (r["id"] in lexical_ids or not r.get("source_lineage")) else r for r in rows]
        audit = []
        expected = policy.lexical_challenges(base, before, inputs["cases"], inputs["speech"],
                       acquisition["overlap_intervals"], inputs["music"], inputs["singing"], audit=audit)
        if expected != inputs["challenges"] or audit != inputs["audit"]:
            raise ValueError("Lexical challenge evidence mismatch")
        pending = [c["native_id"] for c in expected if not c["acoustic_pair"]][:policy.MAX_LEXICAL_VISUAL]
        if not set(inputs["visual_receipts"]) <= set(pending):
            raise ValueError("Unbound lexical visual receipt")
        expected_rows, expected_decisions = policy.apply_lexical(
            base, before, expected, inputs["visual_receipts"])
        expected_by_id = {r["id"]:r for r in expected_rows}
        if expected_decisions != lexical or any(
                row_projection([selected[uid]]) != row_projection([expected_by_id[uid]])
                or any(selected[uid].get(k) != by_id[uid].get(k) for k in
                       ("source_words","source_characters","source_unit_ids","unit_count",
                        "timed_unit_count","untimed_unit_count","alignment_status",
                        "raw_speaker_tag","local_speaker_id","chunk_indices"))
                for uid in lexical_ids):
            raise ValueError("Lexical interpretation decision mismatch")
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
            for origin_id in ln.get("native_occurrence_ids",[]):
                origin=by_id[origin_id]
                if (ln.get("native_interval")!=policy.interval(origin)
                        or ln.get("native_speaker_id")!=origin["speaker_id"]):
                    raise ValueError("Interpreted observation lost native lineage")


def recover_source(recording, *, media_path, resources, lifecycle, output_dir,
                   resume=True, lexical_visual=False, visual_max_frames=6,
                   visual_thinking_budget=1024):
    if not configured(resources) or lifecycle is None or media_path is None:
        raise ValueError("Source recovery needs original media and admitted acoustic resources")
    validate_moss_contract(recording,media_path=media_path)
    root=Path(output_dir).resolve()/"source-recovery"
    root.mkdir(parents=True,exist_ok=True)
    report,activity_resume=assess_recording_activity(recording,media_path=media_path,
                 resource=resources["speech_activity"],output_dir=root,resume=resume)
    activity=read(root/"speech-activity.raw.json")["activity"]
    if assess_native_dialogue(recording,activity)!=report:
        raise ValueError("Retained activity report mismatch")
    tracks=activity["event_intervals"]
    native=recording["native_dialogue"]
    identities={role:worker_identity(resources[role]) for role in
                ("source_overlap","source_challenger",*OPTIONAL_ROLES) if resources.get(role)}
    identities["asr"]=_resource_identity(resources["asr"])
    visual_resource = resources.get("visual_inspection") if lexical_visual else None
    binding={"policy":policy.POLICY,"source_identity":_source_identity(recording),
             "activity_identity":policy.digest(activity),"resources":identities,
             "code":{"runtime":sha(__file__),"policy":sha(policy.__file__)},
             "lexical_visual": {"resource":visual_resource.fingerprint(),
                 "max_frames":visual_max_frames,"thinking_budget":visual_thinking_budget,
                 "provider_sha256":sha(Path(__file__).with_name("review_evidence.py"))}
                 if visual_resource is not None else None}
    run=root/policy.digest(binding)[:32]
    run.mkdir(exist_ok=True)
    marker=run/"inputs.json"
    if marker.is_file() and read(marker)!=binding:
        raise ValueError("Source recovery checkpoint binding mismatch")
    atomic(marker,binding)
    def prior_receipts(name):
        return sorted(p for p in root.glob("*/"+name) if p.parent!=run)
    with TemporaryDirectory(prefix="parent-pcm-",dir=run) as temp:
        parent=Path(temp)/"recording.wav"
        media=probe_media(media_path,audio_stream_index=recording["source"]["selected_audio_stream"])
        duration=extract_wav_segment(media.path,start_s=0,duration_s=media.duration_s,out_wav=parent,
                                  audio_stream_index=recording["source"]["selected_audio_stream"])
        if duration!=native["decoded_duration_s"] or sha(parent)!=native["audio_sha256"]:
            raise ValueError("Decoded parent audio mismatch")
        obs=worker(resources["source_overlap"],identities["source_overlap"],{"audio":str(parent)},
                   run/"overlap.json",resume,prior_outputs=prior_receipts("overlap.json"))
        if obs["duration_s"]!=duration:
            raise ValueError("Overlap observation duration mismatch")
        overlaps=policy.union([[max(0.,s),min(duration,e)] for s,e in obs["intervals"]
                               if 0<=s<e<=duration+.000001],duration)
        # Reject, rather than silently omit, malformed detector output.
        if any(not 0<=s<e<=duration+.000001 for s,e in obs["intervals"]):
            raise ValueError("Invalid overlap observation bounds")
        windows,deferred=policy.windows(recording,report,overlaps,tracks["speech"])
        atomic(run/"windows.json",{"windows":windows,"deferred":deferred})
        cases=[]
        items=[]
        crops=[]
        try:
            for w in windows:
                case=run/w["id"]
                crop=case/"crop.wav"
                pcm_slice(parent,crop,w["start_sample"],w["end_sample"])
                crops.append(crop)
                items.append({"id":w["id"],"path":str(crop)})
            if items:
                independent=worker(resources["source_challenger"],identities["source_challenger"],
                        {"items":items,"language":recording["source_language"]},
                        run/"independent.json",resume,prior_outputs=prior_receipts("independent.json"))
                if set(independent)!={w["id"] for w in windows}:
                    raise ValueError("Independent ASR response inventory mismatch")
            else:
                independent={}
            for w,item in zip(windows,items):
                case=run/w["id"]
                crop=Path(item["path"])
                crop_sha=sha(crop)
                result=process_moss_media(crop,output_dir=case/"recognition",
                       resource=resources["asr"],lifecycle=lifecycle,
                       source_language=recording["source_language"],audio_stream_index=0,resume=resume,
                       supplementary=True)
                observed=result["contract"]
                # MOSS re-decodes the PCM input. Prove identical samples,
                # duration and the actual worker WAV digest before projection.
                check=Path(temp)/"worker.wav"
                expected_duration=(w["end_sample"]-w["start_sample"])/policy.RATE
                actual_duration=extract_wav_segment(crop,start_s=0,duration_s=expected_duration,
                                                    out_wav=check,audio_stream_index=0)
                if (actual_duration!=round(expected_duration,6) or
                        sha(check)!=observed["native_dialogue"]["audio_sha256"] or sha(crop)!=crop_sha
                        or observed["model_provenance"]["resource_identity"]!=identities["asr"]):
                    raise ValueError("MOSS crop receipt mismatch")
                with wave.open(str(crop),"rb") as f,wave.open(str(check),"rb") as g:
                    if f.readframes(f.getnframes())!=g.readframes(g.getnframes()):
                        raise ValueError("MOSS crop PCM changed")
                independent_raw=independent[w["id"]]
                if (independent_raw["duration_s"]!=round(expected_duration,6)
                        or independent_raw["language"]!=recording["source_language"]):
                    raise ValueError("Independent crop duration/language mismatch")
                moss,invalid_moss=project(observed["utterances"],w)
                other,invalid_other=project(independent_raw["segments"],w,independent=True)
                body={"window":w,"crop_sha256":crop_sha,
                      "moss_generation_sha256":observed["native_dialogue"]["generation_sha256"],
                      "moss_disposition":observed["native_dialogue"]["supplementary_observation"],
                      "moss":moss,"independent":other,"invalid_moss":invalid_moss,
                      "invalid_independent":invalid_other}
                atomic(case/"observations.json",body)
                cases.append(body)
            rows,decisions=policy.reconcile(recording,cases,tracks["speech"],overlaps)
            advice=[]
            voice_profiles={}
            if resources.get("source_voice"):
                targets=policy.voice_targets(recording,tracks["speech"],tracks["music"],
                                              tracks["singing"],overlaps)
                profiles=policy.voice_target_profiles(recording,tracks["speech"],tracks["music"],
                                                       tracks["singing"],overlaps)
                voice_profiles={r["id"]:profiles[r["id"]] for r in targets}
                voice_items=[]
                for row in targets:
                    path=run/"voice-crops"/(row["id"]+".wav")
                    pcm_slice(parent,path,round(row["source_start"]*policy.RATE),
                              round(row["source_end"]*policy.RATE))
                    crops.append(path)
                    voice_items.append({"id":row["id"],"path":str(path)})
                if voice_items:
                    vectors=worker(resources["source_voice"],identities["source_voice"],
                                   {"items":voice_items},run/"voice.json",resume,
                                   prior_outputs=prior_receipts("voice.json"))
                    if set(vectors)!={r["id"] for r in targets}:
                        raise ValueError("Voice observation inventory mismatch")
                    advice=policy.voice_advice(targets,vectors,provisional_ids={
                        uid for uid,profile in voice_profiles.items() if profile["provisional_eligible"]})
                rows,voice_decisions=policy.apply_voice_advice(recording,rows,advice)
                decisions.extend(voice_decisions)
                atomic(run/"voice-advice.json",{"target_ids":[r["id"] for r in targets],
                                                "profiles":voice_profiles,
                                                "advice":advice,"decisions":voice_decisions})
            lexical_audit = []
            challenges = policy.lexical_challenges(recording, rows, cases, tracks["speech"],
                            overlaps, tracks["music"], tracks["singing"], audit=lexical_audit)
            visual_receipts = {}
            pending = [c for c in challenges if not c["acoustic_pair"]][:policy.MAX_LEXICAL_VISUAL]
            if pending and visual_resource is not None:
                from nvidia_transcribe.review_evidence import ReviewEvidenceProvider
                from nvidia_transcribe.caption_context import CAPTION_FOCUS, CAPTION_QUESTION
                from nvidia_transcribe.resource_lifecycle import managed_text_client
                # The existing model lease is lazy; no-video media does not
                # start a text/vision service. No separate inference cache.
                with managed_text_client(lifecycle, visual_resource, timeout_s=600,
                                         wire_protocol="ninfer_messages") as client:
                    provider = ReviewEvidenceProvider(media_path=media_path, contract=recording,
                        lifecycle=lifecycle, review_resource=visual_resource,
                        visual_resource=visual_resource, acoustic_resource=None, review_client=client,
                        max_frames=visual_max_frames, visual_thinking_budget=visual_thinking_budget)
                    for challenge in pending:
                        uid = challenge["native_id"]
                        request = {"kind":"visual","reference_id":uid,
                                   "question":CAPTION_QUESTION,"focus":CAPTION_FOCUS}
                        path = run / ("lexical-visual-" + policy.digest(uid)[:20] + ".json")
                        marker = {"provider":provider.identity,"challenge":policy.digest(challenge)}
                        if resume and path.is_file():
                            stored = read(path)
                            if stored.get("binding") != marker:
                                raise ValueError("Lexical visual checkpoint binding mismatch")
                            receipt = stored["receipt"]
                            if receipt.get("status") == "observed":
                                provider.validate_retained_visual(receipt)
                                if (receipt.get("provider") != provider.identity or receipt.get("request") != request
                                        or receipt.get("target_id") != uid):
                                    raise ValueError("Lexical visual receipt identity mismatch")
                            else:
                                receipt = provider.collect(uid, request)
                        else:
                            receipt = provider.collect(uid, request)
                        atomic(path, {"binding":marker,"receipt":receipt})
                        visual_receipts[uid] = receipt
            rows, lexical_decisions = policy.apply_lexical(recording, rows, challenges, visual_receipts)
            decisions.extend(lexical_decisions)
            lexical_inputs = {"policy":policy.LEXICAL_POLICY,"cases":cases,
                "speech":tracks["speech"],"music":tracks["music"],"singing":tracks["singing"],
                "challenges":challenges,"audit":lexical_audit,"visual_receipts":visual_receipts}
        finally:
            for crop in crops:
                crop.unlink(missing_ok=True)
        if sha(parent)!=native["audio_sha256"] or sha(media_path)!=recording["source"]["content_sha256"]:
            raise ValueError("Source media changed during recovery")
    for role,identity in identities.items():
        actual=(_resource_identity(resources[role]) if role=="asr" else worker_identity(resources[role]))
        if actual!=identity:
            raise ValueError("Source recovery resource changed during acquisition")
    if visual_resource is not None and visual_resource.fingerprint()!=binding["lexical_visual"]["resource"]:
        raise ValueError("Lexical visual resource changed during acquisition")
    acquisition={"binding_sha256":policy.digest(binding),"windows":windows,"deferred":deferred,
                 "case_observations_sha256":policy.digest(cases),
                 "lexical_inputs":lexical_inputs,
                 "lexical_inputs_sha256":policy.digest(lexical_inputs),
                 "moss_dispositions":[{"case_id":c["window"]["id"],
                    "observation":c["moss_disposition"]} for c in cases],
                 "overlap_intervals":overlaps,"voice_advice":advice,"voice_profiles":voice_profiles,
                 "status":("bounded_observations_with_rejected_crops" if any(
                     c["moss_disposition"]["status"].startswith("rejected_") for c in cases)
                     else "bounded_observations_not_global_truth")}
    result=build_interpretation(recording,rows,decisions,acquisition=acquisition)
    report={**report,"scope":"geometry_acoustic_activity_and_selective_recovery",
            "applied_corrections":len(decisions),"selected_source_sha256":
                result["source_interpretation"]["selected_source_sha256"],
            "source_recovery":{"policy":policy.POLICY,"window_count":len(windows),
                "deferred_nomination_count":len(deferred),"decisions":decisions,
                "lexical_challenge_count":len(challenges),
                "lexical_visual_attempt_count":len(visual_receipts),
                "lexical_unresolved_ids":[c["native_id"] for c in challenges
                    if not any(d["native_id"]==c["native_id"] for d in lexical_decisions)],
                "moss_dispositions":[{"case_id":c["window"]["id"],
                     "status":c["moss_disposition"]["status"],
                     "nonlexical_count":len(c["moss_disposition"]["nonlexical_spans"])}
                     for c in cases],
                "speaker_evidence_target_count":len(voice_profiles),
                "speaker_provisional_eligible_count":sum(r["provisional_eligible"] for r in voice_profiles.values()),
                "speaker_advice_count":len(advice),"overlap_detection_verified":False}}
    result["source_quality"]=report
    atomic(run/"interpretation.json",result["source_interpretation"])
    return result,report,activity_resume

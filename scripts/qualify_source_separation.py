"""Bounded private speech separation experiment on previously frozen source plans.

Never change canonical source, model resources or destination subtitle state.
MOSS and Whisper on separated stems share the transform, not independent
acoustic evidence. Sample count alone is not proof of alignment or identity.
"""
from __future__ import annotations

import argparse
from array import array
from contextlib import nullcontext
import json
import math
import os
import shutil
import sys
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import wave

from scripts.evaluate_source_recovery import admit_plan, verify
from nvidia_transcribe import source_recovery as policy
from nvidia_transcribe.media import extract_wav_segment, probe_media
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.moss_recording import process_moss_media, validate_moss_contract, _resource_identity
from nvidia_transcribe.resource_lifecycle import ModelLifecycle
from nvidia_transcribe.source_recovery_runtime import (
    atomic, cpu_env, pcm_slice, project, read, sha, worker, worker_identity,
)

_WORKER=Path(__file__).resolve().parents[1]/"src/nvidia_transcribe/_source_separation_worker.py"


def validate_stems(root,receipt,items,device):
    cases=receipt["cases"]
    if set(cases)!={x["id"] for x in items}:
        raise ValueError("Separation case inventory mismatch")
    result=[]
    for item in items:
        row=cases[item["id"]]
        if row["device"]!=device or row["input_sha256"]!=sha(item["path"]):
            raise ValueError("Separation input/device binding mismatch")
        with wave.open(str(item["path"]),"rb") as f:
            count=f.getnframes()
        if row["samples"]!=count or len(row["stems"])!=2:
            raise ValueError("Separation sample count mismatch")
        for i,s in enumerate(row["stems"]):
            if s["id"]!=f"stem-{i}" or s["name"]!=f"stem-{i}.wav" or s["samples"]!=count:
                raise ValueError("Invalid separated stream identity")
            path=root/item["id"]/s["name"]
            verify(path,s["sha256"])
            with wave.open(str(path),"rb") as f:
                if (f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getnframes())!=(1,2,policy.RATE,count):
                    raise ValueError("Separated stream PCM geometry mismatch")
            result.append({"id":item["id"]+"-"+s["id"],"case_id":item["id"],
                           "stem_id":s["id"],"path":str(path)})
    return result


def stem_energy(stems):
    """Use emitted PCM RMS, not unscaled separator tensor amplitudes.

    The conservative joint relative/absolute gate is trial policy only. It
    may abstain on real quiet speech. Keep Whisper negative-control diagnostics.
    """
    rms={}
    for item in stems:
        with wave.open(item["path"],"rb") as f:
            samples=array("h",f.readframes(f.getnframes()))
        if sys.byteorder!="little":
            samples.byteswap()
        rms[item["id"]]=math.sqrt(sum((x/32768.)**2 for x in samples)/len(samples))
    result={}
    for item in stems:
        value=rms[item["id"]]
        peak=max(rms[x["id"]] for x in stems if x["case_id"]==item["case_id"])
        relative=value/peak if peak else 0.
        result[item["id"]]={"pcm_rms":value,"relative_rms":relative,
                            "low_energy_abstention":value<.02 and relative<.15}
    return result


def cross_stem_duplicates(outputs):
    """Report plausible bleed; never infer independent voices from stream IDs."""
    flags=[]
    for i,a in enumerate(outputs):
        for b in outputs[i+1:]:
            if a["case_id"]!=b["case_id"] or a["stem_id"]==b["stem_id"]:
                continue
            for x in a["moss"]:
                for y in b["moss"]:
                    if policy.near_duplicate(x,y):
                        flags.append({"case_id":a["case_id"],"stem_a":a["stem_id"],
                                      "observation_a":x["id"],"stem_b":b["stem_id"],
                                      "observation_b":y["id"],"status":"possible_bleed"})
    return flags


def import_separation(prior, destination, binding, items):
    """Reuse only the exact source/transform binding; ASR is a separate stage."""
    prior=Path(prior).resolve()
    retained=read(prior/"inputs.json")
    keys=("schema","plan_sha256","windows","media_sha256","recording_sha256","separator","device")
    if any(retained.get(k)!=binding[k] for k in keys):
        raise ValueError("Prior separation acquisition binding mismatch")
    origin=prior/"separated"
    receipt=read(origin/"separation.json")
    if receipt["identity"]!=binding["separator"]:
        raise ValueError("Prior separator identity mismatch")
    stems=validate_stems(origin,receipt,items,binding["device"])
    for stem in stems:
        path=Path(stem["path"])
        target=destination/stem["case_id"]/path.name
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            verify(target,sha(path))
        else:
            shutil.copyfile(path,target)
            verify(target,sha(path))
    validate_stems(destination,receipt,items,binding["device"])
    atomic(destination/"separation.json",receipt)


def run(args):
    root=Path(args.source_root).resolve()
    from nvidia_transcribe import source_recovery_runtime
    if not Path(source_recovery_runtime.__file__).resolve().is_relative_to(root/"src"):
        raise ValueError("Wrong candidate import")
    if not Path(__file__).resolve().is_relative_to(root/"scripts"):
        raise ValueError("Wrong evaluation source")
    current=subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()
    if current!=args.expected_commit:
        raise ValueError("Wrong candidate commit")
    subprocess.run(["git","-C",str(root),"diff","--quiet","HEAD","--"],check=True)
    verify(args.plan,args.plan_sha256)
    plan=read(args.plan)
    verify(args.recording,plan["recording_sha256"])
    recording=read(args.recording)
    validate_moss_contract(recording,media_path=args.media)
    allowed=admit_plan(plan,recording,plan["recording_sha256"])
    selected=set(args.case)
    if not 1<=len(selected)<=4 or len(selected)!=len(args.case) or not selected<={w["id"] for w in allowed}:
        raise ValueError("Select 1..4 distinct frozen case IDs")
    windows=[w for w in allowed if w["id"] in selected]
    if (any(not policy.RATE<=w["end_sample"]-w["start_sample"]<=24*policy.RATE for w in windows)
            or sum(w["end_sample"]-w["start_sample"] for w in windows)>60*policy.RATE):
        raise ValueError("Separation budget exceeds 24 s/case or 60 s total")
    registry=load_model_resources(args.model_resources)
    asr=registry.resolve("asr",resource_name=args.asr_resource)
    challenger=registry.resolve("source_challenger")
    checkpoint=Path(args.checkpoint).resolve(strict=True)
    # Preserve a virtualenv's launcher path; resolving its symlink can invoke
    # system Python and silently discard the admitted package environment.
    interpreter=Path(args.separation_python).absolute()
    if not interpreter.is_file():
        raise ValueError("Separation worker interpreter unavailable")
    env=cpu_env() if args.device=="cpu" else {**os.environ,"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"}
    def separator_identity():
        result=subprocess.run([str(interpreter),str(_WORKER),"--checkpoint",str(checkpoint),"--identity"],
                              check=True,capture_output=True,text=True,env=env,timeout=60)
        return json.loads(result.stdout)
    sep_id=separator_identity()
    challenger_id=worker_identity(challenger)
    asr_id=_resource_identity(asr)
    binding={"schema":"nemovox-separation-feasibility/v1","commit":current,
             "plan_sha256":args.plan_sha256,"windows":windows,
             "media_sha256":plan["media_sha256"],"recording_sha256":plan["recording_sha256"],
             "separator":sep_id,"device":args.device,"asr":asr_id,"challenger":challenger_id}
    out=Path(args.output_dir).resolve()
    out.mkdir(parents=True,exist_ok=True)
    marker=out/"inputs.json"
    if marker.exists():
        if read(marker)!=binding:
            raise ValueError("Separation trial output belongs to another binding")
    else:
        if any(out.iterdir()):
            raise ValueError("Use an empty output directory")
        atomic(marker,binding)
    manager=ModelLifecycle()
    with TemporaryDirectory(prefix="parent-",dir=out) as td:
        parent=Path(td)/"recording.wav"
        native=recording["native_dialogue"]
        media=probe_media(args.media,audio_stream_index=recording["source"]["selected_audio_stream"])
        duration=extract_wav_segment(media.path,start_s=0,duration_s=media.duration_s,out_wav=parent,
                                  audio_stream_index=recording["source"]["selected_audio_stream"])
        if duration!=native["decoded_duration_s"]:
            raise ValueError("Separation parent duration mismatch")
        verify(parent,native["audio_sha256"])
        items=[]
        for w in windows:
            path=out/"crops"/(w["id"]+".wav")
            candidate=Path(td)/"crop.wav"
            pcm_slice(parent,candidate,w["start_sample"],w["end_sample"])
            expected=sha(candidate)
            if path.exists():
                verify(path,expected)
            else:
                path.parent.mkdir(exist_ok=True)
                candidate.replace(path)
            items.append({"id":w["id"],"path":str(path)})
        sep_dir=out/"separated"
        receipt_path=sep_dir/"separation.json"
        prior=Path(args.reuse_separation_from).resolve() if args.reuse_separation_from else None
        if prior==out:
            raise ValueError("Use a distinct output for prior separation reuse")
        if not receipt_path.is_file() and prior is not None:
            import_separation(prior,sep_dir,binding,items)
        if not receipt_path.is_file():
            inp=out/"separator-inputs.json"
            atomic(inp,items)
            lease=(manager.worker(resource_name="source-separation-evaluation",min_free_vram_mb=8500)
                   if args.device=="cuda:0" else nullcontext())
            with lease:
                subprocess.run([str(interpreter),str(_WORKER),"--checkpoint",str(checkpoint),
                                "--device",args.device,"--input",str(inp),"--output-dir",str(sep_dir)],
                               check=True,env=env,timeout=900)
        receipt=read(receipt_path)
        if receipt["identity"]!=sep_id or separator_identity()!=sep_id:
            raise ValueError("Separation identity mismatch")
        stems=validate_stems(sep_dir,receipt,items,args.device)
        energy=stem_energy(stems)
        # Keep independent negative-control diagnostics even on weak stems.
        # They never constitute production evidence; MOSS abstains on weak stems.
        # Matched mixed and separated independent ASR, one CPU model load.
        mixed=[{"id":x["id"]+"-mixed","path":x["path"]} for x in items]
        independent=worker(challenger,challenger_id,
                          {"items":[*mixed,*stems],"language":recording["source_language"]},
                          out/"challenger.json",True,
                          prior_outputs=([prior/"challenger.json"] if prior else ()))
        if set(independent)!={x["id"] for x in [*mixed,*stems]}:
            raise ValueError("Separation challenger inventory mismatch")
        by_case={w["id"]:w for w in windows}
        outputs=[]
        for item in stems:
            w=by_case[item["case_id"]]
            path=Path(item["path"])
            original_sha=sha(path)
            duration=(w["end_sample"]-w["start_sample"])/policy.RATE
            if (independent[item["id"]]["duration_s"]!=round(duration,6)
                    or independent[item["id"]]["language"]!=recording["source_language"]):
                raise ValueError("Separated challenger duration/language mismatch")
            other,invalid_other=project(independent[item["id"]]["segments"],w,independent=True)
            if energy[item["id"]]["low_energy_abstention"]:
                outputs.append({"case_id":item["case_id"],"stem_id":item["stem_id"],
                    "stem_sha256":original_sha,"energy":energy[item["id"]],
                    "moss_generation_sha256":None,"moss":[],"invalid_moss":[],
                    "independent":[],"invalid_independent":invalid_other+
                        [{"row":r,"reason":"low_energy_diagnostic_only"} for r in other],
                    "admitted":False,"status":"low_energy_abstention"})
                continue
            m=process_moss_media(path,output_dir=out/"recognition"/item["id"],
                resource=asr,lifecycle=manager,source_language=recording["source_language"],
                audio_stream_index=0,resume=True,supplementary=True)["contract"]
            check=Path(td)/"decoded-stem.wav"
            d=extract_wav_segment(path,start_s=0,duration_s=duration,out_wav=check,audio_stream_index=0)
            if (d!=round(duration,6) or sha(check)!=m["native_dialogue"]["audio_sha256"]
                    or sha(path)!=original_sha or m["model_provenance"]["resource_identity"]!=asr_id):
                raise ValueError("Separated MOSS receipt mismatch")
            with wave.open(str(path),"rb") as a,wave.open(str(check),"rb") as b:
                if a.readframes(a.getnframes())!=b.readframes(b.getnframes()):
                    raise ValueError("Separated stem decoder changed PCM")
            moss,invalid_moss=project(m["utterances"],w)
            outputs.append({"case_id":item["case_id"],"stem_id":item["stem_id"],
                            "stem_sha256":original_sha,"energy":energy[item["id"]],
                            "moss_generation_sha256":m["native_dialogue"]["generation_sha256"],
                            "moss_disposition":m["native_dialogue"]["supplementary_observation"],
                            "moss":moss,"independent":other,"invalid_moss":invalid_moss,
                            "invalid_independent":invalid_other,"admitted":False,
                            "status":"shared_transform_observations_only"})
        mixed_outputs=[]
        for item in items:
            w=by_case[item["id"]]
            r=independent[item["id"]+"-mixed"]
            if (r["duration_s"]!=round((w["end_sample"]-w["start_sample"])/policy.RATE,6)
                    or r["language"]!=recording["source_language"]):
                raise ValueError("Mixed challenger duration/language mismatch")
            valid,invalid=project(r["segments"],w,independent=True)
            mixed_outputs.append({"case_id":item["id"],"independent":valid,
                                  "invalid_independent":invalid})
        report={"schema":binding["schema"],"binding_sha256":policy.digest(binding),
                "stems":outputs,"mixed":mixed_outputs,"possible_bleed":cross_stem_duplicates(outputs),
                "status":"separation_feasibility_only",
                "source_corrections_applied":0}
        atomic(out/"observations.json",report)
        verify(parent,native["audio_sha256"])
    verify(args.media,plan["media_sha256"])
    verify(args.recording,plan["recording_sha256"])
    verify(args.plan,args.plan_sha256)
    subprocess.run(["git","-C",str(root),"diff","--quiet","HEAD","--"],check=True)
    print(json.dumps({"cases":len(windows),"stems":len(outputs),"status":report["status"]}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source-root","expected-commit","plan","plan-sha256","recording","media",
              "model-resources","output-dir","checkpoint","separation-python"):
        p.add_argument("--"+k,required=True)
    p.add_argument("--device",choices=("cpu","cuda:0"),default="cpu")
    p.add_argument("--asr-resource")
    p.add_argument("--reuse-separation-from",help="Prior exact source/transform trial directory; validate before reusing stems and CPU receipts")
    p.add_argument("--case",required=True,action="append")
    run(p.parse_args())


if __name__=="__main__":
    main()

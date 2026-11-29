"""Exact-head matched source recovery and bounded caption-acquisition evaluation.

Uses the ordinary acoustic recovery implementation for each arm. Retained
private media, detector receipts and outputs are inputs, never Git artifacts.
No destination subtitle or oracle enters an inference request.
"""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import subprocess
import time

from nvidia_transcribe import source_recovery as policy
from nvidia_transcribe import source_recovery_runtime as runtime
from nvidia_transcribe.media import compute_file_sha256
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.moss_recording import validate_moss_contract
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.source_assessment import assess_native_dialogue
from nvidia_transcribe.review_evidence import ReviewEvidenceProvider
from nvidia_transcribe.caption_context import CAPTION_FOCUS, CAPTION_QUESTION


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    runtime.atomic(Path(path), value)


def verify(path, expected):
    if compute_file_sha256(Path(path)) != expected:
        raise ValueError("Input digest mismatch: " + Path(path).name)


def exact(args):
    root = Path(args.source_root).resolve()
    if any(not Path(module.__file__).resolve().is_relative_to(root/"src")
           for module in (policy,runtime)):
        raise ValueError("Wrong arm implementation imported")
    head = subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()
    if head != args.expected_commit:
        raise ValueError("Wrong arm source commit")
    subprocess.run(["git","-C",str(root),"diff","--quiet","HEAD","--"],check=True)
    verify(args.recording,args.recording_sha256)
    recording = read(args.recording)
    if recording.get("source_interpretation") is not None:
        raise ValueError("Use immutable native recording, not selected source")
    validate_moss_contract(recording)
    return recording


def schedule(args, recording):
    verify(args.activity,args.activity_sha256)
    verify(args.overlap,args.overlap_sha256)
    raw = read(args.activity)
    native = recording["native_dialogue"]
    key = raw["key"]
    if (key["audio_sha256"] != native["audio_sha256"]
            or key["media_sha256"] != recording["source"]["content_sha256"]
            or key["stream"] != recording["source"]["selected_audio_stream"]
            or key["decoded_duration_s"] != native["decoded_duration_s"]):
        raise ValueError("Wrong activity receipt identity")
    from nvidia_transcribe.speech_activity import _normalize
    activity = _normalize(raw["raw"],duration=native["decoded_duration_s"],
                 audio_sha=native["audio_sha256"],identity=key["resource"])
    if activity != raw["activity"]:
        raise ValueError("Activity receipt mismatch")
    report = assess_native_dialogue(recording,activity)
    overlap = read(args.overlap)
    if (overlap["key"]["audio_sha256"] != native["audio_sha256"]
            or overlap["raw"]["device"] != "cpu"
            or overlap["digest"] != policy.digest(overlap["raw"])):
        raise ValueError("Wrong overlap receipt identity")
    result = overlap["raw"]["result"]
    duration = native["decoded_duration_s"]
    if result["duration_s"] != duration or any(not 0<=s<e<=duration+.000001 for s,e in result["intervals"]):
        raise ValueError("Overlap geometry mismatch")
    overlaps = policy.union([[max(0.,s),min(duration,e)] for s,e in result["intervals"]],duration)
    windows,deferred = policy.windows(recording,report,overlaps,activity["event_intervals"]["speech"])
    write(args.output,{"source_commit":args.expected_commit,"recording_sha256":args.recording_sha256,
          "activity_sha256":args.activity_sha256,"overlap_sha256":args.overlap_sha256,
          "windows":windows,"deferred":deferred,
          "seconds":sum(w["end_sample"]-w["start_sample"] for w in windows)/policy.RATE})


def registry(args):
    config = load_model_resources(args.model_resources)
    roles = {role:config.resolve(role) for role in
             (*runtime.REQUIRED_ROLES,*runtime.OPTIONAL_ROLES,"visual_inspection")
             if role in config.roles}
    return roles


def run(args, recording):
    validate_moss_contract(recording, media_path=args.media)
    resources = registry(args)
    root = Path(args.output_dir).resolve()
    root.mkdir(parents=True,exist_ok=True)
    marker = root/"matched-source-arm.json"
    supports_lexical = "lexical_visual" in inspect.signature(runtime.recover_source).parameters
    if args.lexical_visual and not supports_lexical:
        raise ValueError("Requested lexical vision on a baseline without that implementation")
    binding = {"source_commit":args.expected_commit,"recording_sha256":args.recording_sha256,
               "media_sha256":recording["source"]["content_sha256"],
               "resources":{role:r.fingerprint() for role,r in resources.items()},
               "lexical_visual":args.lexical_visual,"visual_max_frames":args.visual_max_frames,
               "visual_thinking_budget":args.visual_thinking_budget}
    if marker.is_file() and read(marker) != binding:
        raise ValueError("Arm output directory belongs to another input")
    write(marker,binding)
    kwargs = {"lexical_visual":args.lexical_visual,"visual_max_frames":args.visual_max_frames,
              "visual_thinking_budget":args.visual_thinking_budget} if supports_lexical else {}
    start = time.perf_counter()
    selected,report,resume = runtime.recover_source(recording,media_path=args.media,
        resources=resources,lifecycle=ModelLifecycle(),output_dir=root,resume=True,**kwargs)
    runtime.validate_interpretation(selected)
    ledger = selected["source_interpretation"]
    if ledger["native_utterances"] != recording["utterances"]:
        raise ValueError("Native occurrence inventory changed")
    write(root/"canonical-source.contract.json",selected)
    write(root/"source-quality.json",report)
    write(root/"arm-summary.json",{"binding":binding,"selected_source_sha256":ledger["selected_source_sha256"],
          "native_count":len(recording["utterances"]),"selected_count":len(selected["utterances"]),
          "decisions":ledger["decisions"],"windows":ledger["acquisition"]["windows"],
          "deferred":ledger["acquisition"]["deferred"],"activity_resume":resume,
          "elapsed_s":time.perf_counter()-start})
    validate_moss_contract(recording, media_path=args.media)


def captions(args, recording):
    """Matched literal acquisition on explicit frozen IDs, diagnostic only."""
    validate_moss_contract(recording,media_path=args.media)
    verify(args.selection,args.selection_sha256)
    plan = read(args.selection)
    ids = plan["occurrence_ids"]
    if (plan["recording_sha256"] != args.recording_sha256 or
            plan["media_sha256"] != recording["source"]["content_sha256"] or
            not 1<=len(ids)<=12 or len(set(ids))!=len(ids)
            or not set(ids)<={r["id"] for r in recording["utterances"]}):
        raise ValueError("Invalid frozen caption comparison selection")
    resources = registry(args)
    resource = resources["visual_inspection"]
    manager = ModelLifecycle()
    root = Path(args.output_dir).resolve()
    root.mkdir(parents=True,exist_ok=True)
    marker = root/"caption-inputs.json"
    binding = {"source_commit":args.expected_commit,"selection_sha256":args.selection_sha256,
        "resource":resource.fingerprint(),"max_frames":args.visual_max_frames,
        "thinking_budget":args.visual_thinking_budget}
    if marker.exists() and read(marker)!=binding:
        raise ValueError("Caption comparison output binding mismatch")
    write(marker,binding)
    with managed_text_client(manager,resource,timeout_s=600,wire_protocol="ninfer_messages") as client:
        provider = ReviewEvidenceProvider(media_path=args.media,contract=recording,lifecycle=manager,
            review_resource=resource,visual_resource=resource,acoustic_resource=None,review_client=client,
            max_frames=args.visual_max_frames,visual_thinking_budget=args.visual_thinking_budget)
        receipts=[]
        for uid in ids:
            request={"kind":"visual","reference_id":uid,"question":CAPTION_QUESTION,"focus":CAPTION_FOCUS}
            path=root/("caption-"+policy.digest(uid)[:20]+".json")
            if path.is_file():
                receipt=read(path)
                if receipt.get("provider")!=provider.identity or receipt.get("request")!=request or receipt.get("target_id")!=uid:
                    raise ValueError("Caption checkpoint identity mismatch")
                if receipt.get("status")=="observed":
                    provider.validate_retained_visual(receipt)
                else:
                    receipt=provider.collect(uid,request)
            else:
                receipt=provider.collect(uid,request)
            write(path,receipt)
            receipts.append(receipt)
        write(root/"caption-summary.json",{"binding":binding,"receipts":receipts,"telemetry":provider.telemetry})
    verify(args.selection,args.selection_sha256)
    validate_moss_contract(recording,media_path=args.media)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    for name in ("schedule","run","captions"):
        cmd=sub.add_parser(name)
        for field in ("source-root","expected-commit","recording","recording-sha256"):
            cmd.add_argument("--"+field,required=True)
        if name=="schedule":
            for field in ("activity","activity-sha256","overlap","overlap-sha256","output"):
                cmd.add_argument("--"+field,required=True)
        else:
            for field in ("media","model-resources","output-dir"):
                cmd.add_argument("--"+field,required=True)
            cmd.add_argument("--visual-max-frames",type=int,default=6)
            cmd.add_argument("--visual-thinking-budget",type=int,default=1024)
            if name=="run":
                cmd.add_argument("--lexical-visual",action="store_true")
            else:
                cmd.add_argument("--selection",required=True)
                cmd.add_argument("--selection-sha256",required=True)
    args=parser.parse_args()
    recording=exact(args)
    {"schedule":schedule,"run":run,"captions":captions}[args.command](args,recording)
    exact(args)


if __name__=="__main__":
    main()

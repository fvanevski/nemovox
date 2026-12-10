"""Issue 81 finite, non-production caption acquisition/reconciliation probe.

Never modifies the native contract or invokes translation. Requested seeks are
observations, not speech timestamps. The resulting dispositions are hypotheses,
not an admission policy. All input paths and outputs are private.
"""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import time

from nvidia_transcribe import source_recovery as recovery
from nvidia_transcribe.caption_context import CAPTION_FOCUS, CAPTION_QUESTION
from nvidia_transcribe.media import compute_file_sha256, visual_stream_index
from nvidia_transcribe.moss_recording import validate_moss_contract
from nvidia_transcribe.review_execution import visual_digest
from nvidia_transcribe.source_assessment import _source_identity, assess_native_dialogue
from nvidia_transcribe.recording_context import digest

SCHEMA = "nemovox-81-caption-probe/v1"
ROLES = ("exposed", "novel_caption", "novel_no_caption")
LIMITS = {"vision_calls": 14, "frames_per_call": 6, "native_wall_s": 900,
          "work_tokens": 450000, "elapsed_s": 1800, "acoustic_calls": 0}

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def write(path, obj):
    with Path(path).open("x", encoding="utf-8") as out:
        json.dump(obj, out, ensure_ascii=False, allow_nan=False, indent=2)

def sha(path):
    return compute_file_sha256(Path(path))

def bounded(a, b, duration):
    return (round(max(0., a), 3), round(min(duration, b), 3))

def sample_plan(rows, duration, exposed=()):
    """Freeze inspection windows before vision; no English or outcomes."""
    require(type(duration) in (int, float) and math.isfinite(duration) and duration > 0,
            "invalid duration")
    require(len(exposed) <= 6, "exposed window ceiling")
    if exposed:
        windows = []
        for pair in exposed:
            require(isinstance(pair, list) and len(pair) == 2
                    and all(type(x) in (int, float) and math.isfinite(x) for x in pair)
                    and 0 <= pair[0] < pair[1] <= duration and pair[1]-pair[0] <= 12,
                    "invalid exposed inspection window")
            windows.append(tuple(pair))
        require(len(set(windows)) == len(windows), "duplicate exposed window")
        return [list(x) for x in windows]
    spans = recovery.union([recovery.interval(r) for r in rows if recovery.interval(r)], duration)
    gaps = []
    last = 0.
    for a, b in [*spans, [duration, duration]]:
        if .25 <= a-last <= 6:
            gaps.append((last, a))
        last = b
    chosen = [bounded(duration*f-2, duration*f+2, duration) for f in (.25, .75)]
    for a,b in sorted(gaps, key=lambda x: (-(x[1]-x[0]), x[0])):
        if len(chosen) >= 4:
            break
        window = bounded(a-.5,b+.5,duration)
        if not any(recovery.overlap(window, prior) > 0 for prior in chosen):
            chosen.append(window)
    for f in (.5, .125, .875):
        if len(chosen) >= 4:
            break
        window = bounded(duration*f-2,duration*f+2,duration)
        if not any(recovery.overlap(window, prior) > 0 for prior in chosen):
            chosen.append(window)
    return [list(x) for x in sorted(set(chosen)) if x[1] > x[0]]

def project_candidates(recording, receipts, stream):
    """Temporal deduplication of literal observations, never source mutations."""
    points, rejected = [], []
    duration = recording["native_dialogue"]["decoded_duration_s"]
    source = recording["source"]["content_sha256"]
    for receipt in receipts:
        if receipt.get("status") != "observed":
            rejected.append({"window_id": receipt.get("window_id"), "reason": receipt.get("status")})
            continue
        require(receipt.get("provider", {}).get("media_sha256") == source
                and receipt.get("visual_stream") == {"selector": "0:V:0", "container_index": stream}
                and receipt.get("observation_sha256") == visual_digest(receipt),
                "visual receipt identity mismatch")
        frames = {f["id"]: f for f in receipt["frames"]}
        require(len(frames) == len(receipt["frames"]), "duplicate frame identity")
        for lit in receipt["visible_text"]:
            text = lit["literal_text"]
            refs = lit["frame_ids"]
            require(refs and len(set(refs)) == len(refs) and all(f in frames for f in refs)
                    and lit["frame_sha256"] == [frames[f]["sha256"] for f in refs],
                    "literal frame binding")
            if (lit["text_kind"] != "dialogue_caption" or lit["source_language_match"] is not True
                    or lit["uncertainty"].strip() or not recovery.normalized(text)):
                rejected.append({"caption_id": lit["caption_id"], "reason": "non_dialogue_language_or_uncertainty"})
                continue
            for fid in refs:
                f = frames[fid]
                t = f["requested_seek_s"]
                require(type(t) in (int, float) and math.isfinite(t) and 0 <= t <= duration,
                        "invalid seek")
                if fid in receipt.get("caption_absent_frame_ids", []):
                    rejected.append({"caption_id": lit["caption_id"], "reason": "conflicting_absence",
                                     "frame_sha256": f["sha256"]})
                    continue
                point = {"literal":text, "normalized":recovery.normalized(text), "seek_s":t,
                         "frame_sha256":f["sha256"], "observation_sha256":receipt["observation_sha256"],
                         "caption_id":lit["caption_id"]}
                if point not in points:
                    points.append(point)
    clusters = []
    for p in sorted(points, key=lambda x: (x["normalized"], x["seek_s"], x["frame_sha256"])):
        if (clusters and p["normalized"] == clusters[-1][0]["normalized"]
                and p["seek_s"] - clusters[-1][-1]["seek_s"] <= 2):
            clusters[-1].append(p)
        else:
            clusters.append([p])
    candidates = []
    for cluster in clusters:
        first, last = cluster[0]["seek_s"], cluster[-1]["seek_s"]
        near = [r for r in recording["utterances"] if recovery.interval(r)
                and r["source_start"] <= last + 1.5 and r["source_end"] >= first - 1.5]
        text = cluster[0]["normalized"]
        matches = [r["id"] for r in near
                   if text == recovery.normalized(r["source_text"])]
        overlap_ids = [r["id"] for r in near if any(
            r["source_start"] <= p["seek_s"] <= r["source_end"] for p in cluster)]
        # Adjacent caption lead-ins are not independently established speech.
        # Preserve nearby candidates even if no individual row contains the literal.
        combined = any(text == recovery.normalized(a["source_text"]+b["source_text"])
                       for a,b in zip(near,near[1:]) if a["speaker_id"] == b["speaker_id"]
                       and 0 <= b["source_start"]-a["source_end"] <= 1.5)
        conflicts = any(p["seek_s"] == q["seek_s"] and p["frame_sha256"] == q["frame_sha256"]
                        and p["normalized"] != q["normalized"] for p in cluster for q in points)
        disposition = ("ambiguous_same_frame_literals" if conflicts else
                       "already_expressed_or_lead_in" if matches or combined else
                       "lexical_alternative" if overlap_ids else "uncovered_candidate")
        body = {"points":cluster, "nearby_native_ids":[r["id"] for r in near],
                "overlapping_native_ids":overlap_ids, "matching_native_ids":matches,
                "disposition":disposition, "speech_verified":False, "source_admitted":False}
        candidates.append({"id":"caption-probe-"+digest(body)[:24], **body})
    return {"candidates":candidates, "rejected":rejected}

def admitted(item):
    require(item["role"] in ROLES and item["lineage"] == "original_recording", "input lineage")
    require(item["role"] == "exposed" or item.get("exposure_attested") is True,
            "novel exposure unestablished")
    require(sha(item["media"]) == item["media_sha256"] == item["parent_media_sha256"],
            "original media identity")
    require(sha(item["contract"]) == item["contract_sha256"], "contract identity")
    recording = read(item["contract"])
    validate_moss_contract(recording, media_path=item["media"])
    require("source_interpretation" not in recording, "native only")
    require(sha(item["contract"]) == item["contract_sha256"], "contract changed")
    require(recording["native_dialogue"]["decoded_duration_s"] <= 3600, "recording duration bound")
    return recording

def prepare(args):
    inventory = read(args.inventory)
    require(inventory["schema"] == SCHEMA and inventory["exposure_inventory_complete"] is True,
            "exposure inventory not established")
    items = inventory["items"]
    require(1 <= len(items) <= 3 and len({x["role"] for x in items}) == len(items)
            and len({x["parent_media_sha256"] for x in items}) == len(items)
            and any(x["role"] == "exposed" for x in items), "specimen inventory")
    require(all(x["role"] == "exposed" or x["parent_media_sha256"] not in inventory["exposed_parent_sha256"]
                for x in items), "exposed parent reused as novel")
    result = []
    for item in sorted(items,key=lambda x:ROLES.index(x["role"])):
        recording = admitted(item)
        stream = visual_stream_index(item["media"])
        exposed = item.get("exposed_windows", [])
        require(item["role"] == "exposed" or not exposed, "novel outcome selection")
        require(item["role"] != "exposed" or exposed, "exposed witness windows missing")
        windows = sample_plan(recording["utterances"],recording["native_dialogue"]["decoded_duration_s"],exposed)
        result.append({**item,"stream":stream,"windows":windows if stream is not None else [],
                       "native_source_identity":_source_identity(recording)})
    require(sum(len(x["windows"]) for x in result) <= LIMITS["vision_calls"], "vision ceiling")
    write(args.plan, {"schema":SCHEMA,"limits":LIMITS,"items":result,
                      "inventory_sha256":sha(args.inventory),"registry_sha256":sha(args.registry)})

class Budget:
    def __init__(self, client, root, start):
        self.client, self.root, self.start = client, root, start
        self.calls, self.wall, self.work = 0, 0., 0
    def __getattr__(self,name):
        return getattr(self.client,name)
    def complete(self, **kwargs):
        require(self.calls < LIMITS["vision_calls"] and self.wall < LIMITS["native_wall_s"]
                and self.work < LIMITS["work_tokens"] and time.monotonic()-self.start < LIMITS["elapsed_s"]
                and kwargs.get("retry_max_tokens") is None, "vision budget exhausted")
        from scripts.native_cost_receipt import cost_receipt
        self.calls += 1
        path = self.root / ("call-%03d" % self.calls)
        write(path.with_suffix(".intent.json"), {"request_sha256":digest(kwargs)})
        try:
            result = self.client.complete(**kwargs)
            attempts = [cost_receipt(x) for x in result["_client_request_diagnostics"]["completion_attempts"]]
            require(len(attempts)==1,"unexpected physical attempts")
            attempt = attempts[0]
            self.wall += attempt["wall_s"]
            self.work += attempt["uncached_prompt_tokens"]+attempt["output_tokens"]
            write(path.with_suffix(".terminal.json"), {"attempt":attempt,"response":result})
            return result
        except BaseException as exc:
            write(path.with_suffix(".failure.json"), {"error_type":type(exc).__name__,
                                                    "replay_authorized":False})
            raise

def run(args):
    from nvidia_transcribe.model_resources import load_model_resources
    from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
    from nvidia_transcribe.review_evidence import ReviewEvidenceProvider
    require(sha(args.plan)==args.plan_sha256,"frozen plan mismatch")
    plan=read(args.plan)
    require(plan["schema"]==SCHEMA and plan["limits"]==LIMITS
            and sha(args.registry)==plan["registry_sha256"],"plan or registry mismatch")
    root=Path(args.output)
    root.mkdir(mode=0o700,exist_ok=False)
    write(root/"plan.json",plan)
    records=[(item,admitted(item)) for item in plan["items"]]
    for item,recording in records:
        require(_source_identity(recording)==item["native_source_identity"]
                and visual_stream_index(item["media"])==item["stream"],"admission moved")
    lifecycle=ModelLifecycle()
    start=time.monotonic()
    budget=None
    try:
        if any(item["windows"] for item,_ in records):
            registry=load_model_resources(args.registry)
            resource=registry.resolve("translation_review",require_local_paths=True)
            visual=registry.resolve("visual_inspection",require_local_paths=True)
            require(resource.fingerprint()==visual.fingerprint(),"vision binding mismatch")
            with managed_text_client(lifecycle,resource,timeout_s=180,reasoning_effort="xhigh") as client:
                client.bind_native_attempt_journal(root/"vision-checkpoint.json")
                write(root/"runtime.json",client.execution_receipt)
                budget=Budget(client,root,start)
                for item,recording in records:
                    if item["stream"] is None:
                        write(root/f'{item["role"]}-projection.json', {"candidates":[], "rejected":[],
                              "status":"no_video","speech_verified":False})
                        continue
                    provider=ReviewEvidenceProvider(media_path=item["media"],contract=recording,
                        lifecycle=lifecycle,review_resource=resource,visual_resource=visual,
                        acoustic_resource=None,review_client=budget,max_frames=6,visual_thinking_budget=1024)
                    receipts=[]
                    for i,(a,b) in enumerate(item["windows"]):
                        uid=f"diagnostic-window-{i+1:02d}"
                        # Canonical observation implementation, with an explicitly diagnostic
                        # reference. No fabricated occurrence enters the native contract.
                        receipt=provider._visual(a,b,CAPTION_QUESTION,uid,CAPTION_FOCUS)
                        receipt={**receipt,"window_id":uid,"provider":provider.identity}
                        write(root/f'{item["role"]}-{uid}.json',receipt)
                        receipts.append(receipt)
                    write(root/f'{item["role"]}-projection.json',project_candidates(recording,receipts,item["stream"]))
        else:
            for item,_ in records:
                write(root/f'{item["role"]}-projection.json',{"candidates":[],"rejected":[],
                      "status":"no_video","speech_verified":False})
    finally:
        write(root/"lifecycle.json",lifecycle.selected_stages)
        write(root/"cost.json",{"calls":budget.calls if budget else 0,
             "native_wall_s":budget.wall if budget else 0,"work_tokens":budget.work if budget else 0,
             "elapsed_s":time.monotonic()-start})
    require(all(x.get("gpu_restored") is True and x.get("stage_completed") is True
                for x in lifecycle.selected_stages),"owned lifecycle release unproved")
    for item,recording in records:
        require(_source_identity(admitted(item))==_source_identity(recording),"native input changed")
    write(root/"result.json",{"status":"diagnostic_complete","canonical_mutations":0,
          "translation_calls":0,"acoustic_calls":0,"scoped_source_admission":"not_evaluated",
          "novel_roles":[x["role"] for x,_ in records if x["role"]!="exposed"]})

def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="command",required=True)
    for name in ("prepare","run"):
        p=subs.add_parser(name)
        for flag in ("plan","registry"):
            p.add_argument("--"+flag,required=True)
        for flag in (("inventory",) if name=="prepare" else ("plan-sha256","output")):
            p.add_argument("--"+flag,required=True)
    args=parser.parse_args()
    (prepare if args.command=="prepare" else run)(args)

if __name__=="__main__":
    main()

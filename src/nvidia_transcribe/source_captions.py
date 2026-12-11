"""Bounded pre-MT source-caption acquisition and advisory reconciliation.

A caption is a visual literal, not a speech occurrence. The native recording
and acoustic observations remain independent authorities. No model-specific
new endpoint, global glossary, or caption-derived word/speaker timing.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

from nvidia_transcribe import source_recovery as acoustic
from nvidia_transcribe.caption_context import CAPTION_FOCUS, CAPTION_QUESTION, literal_use
from nvidia_transcribe.media import MediaInspectionError, compute_file_sha256, visual_stream_index
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_execution import visual_digest
from nvidia_transcribe.source_assessment import _source_identity

SCHEMA = "nemovox-source-captions/v1"
ROW_SCHEMA = "nemovox-source-caption-row/v1"
MT_SCHEMA = "nemovox-source-caption-mt/v1"
MAX_DISCOVERY = 4
MAX_WINDOWS = 8
MAX_NATIVE_WALL = 300
MAX_WORK = 120000
MAX_ELAPSED = 600
MAX_ALTERNATIVES = 12
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_CLAUSES = re.compile(r"[，。！？、；：,.!?;:\n]+")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def file_sha(path):
    return compute_file_sha256(Path(path))


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def hexid(value):
    return isinstance(value, str) and _HEX.fullmatch(value) is not None


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="."+path.name+".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump(value, out, ensure_ascii=False, allow_nan=False, indent=2)
            out.flush()
            os.fsync(out.fileno())
        os.replace(name, path)
        from nvidia_transcribe.ninfer_native_contract import sync_parent
        sync_parent(path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def check_pending(output_dir):
    # The application reservation covers terminal-native / not-yet-persisted
    # observations as well as unresolved native transport attempts.
    root = Path(output_dir)
    checkpoint = root / "source-captions.checkpoint.json"
    from nvidia_transcribe.ninfer_native_contract import NInferAttemptJournal
    if root.is_dir():
        NInferAttemptJournal(checkpoint).check_clear()
        marker = root / ".source-captions.pending"
        if os.path.lexists(marker):
            raise ValueError("Unresolved source-caption acquisition; do not replay")


def plan_windows(recording, report, presentation=None):
    """Select dispersed uncertainty-bearing windows, not the earliest hints.

    Geometry and detector activity route investigation, never establish
    lexical truth. No specimen-specific coordinates or language word lists.
    """
    duration = recording["native_dialogue"]["decoded_duration_s"]
    require(finite(duration) and duration > 0, "Invalid caption duration")
    initial, later, selected = [], [], []
    def add(target, center, radius):
        w=[round(max(0.,center-radius),3),
           min(duration,round(min(duration,center+radius),3))]
        if w[1]<=w[0] or any(acoustic.overlap(w,x)>.25*min(
                w[1]-w[0],x[1]-x[0]) for x in selected):
            return False
        target.append(w)
        selected.append(w)
        return True

    hints=[]
    for n in report.get("investigation_nominations",[]):
        s,e=n["start_s"],n["end_s"]
        length=e-s
        if .15<=length<=8 and n.get("kind")=="speech_activity_outside_native_events":
            quality=min(length,2.)/(1+.35*max(0.,length-2.))
            quality*=1-.8*min(1.,n.get("singing_overlap_s",0)/length)
            quality*=1-.3*min(1.,n.get("music_overlap_s",0)/length)
            hints.append((0,quality,(s+e)/2,min(5.,max(1.5,length/2+.75))))
    spans=acoustic.union([acoustic.interval(r) for r in recording["utterances"]
                          if acoustic.interval(r)],duration)
    end=0.
    for s,e in spans+[[duration,duration]]:
        length=s-end
        if .25<=length<=5.:
            hints.append((1,min(length,1.5)/(1+max(0.,length-1.5)),
                          (s+end)/2,max(1.5,length/2+.75)))
        end=e
    for r in recording["utterances"]:
        iv=acoustic.interval(r)
        if iv and iv[1]-iv[0]>=1.:
            length=iv[1]-iv[0]
            score=length/max(1,len(acoustic.normalized(r["source_text"])))
            hints.append((2,score,sum(iv)/2,min(5.,max(1.5,length/2))))
    for sample in (presentation or {}).get("samples",[]):
        if sample.get("caption_candidates"):
            hints.append((3,1.,sample["time_s"],2.))

    def choose(target,center,kinds):
        for kind in kinds:
            options=[v for v in hints if v[0]==kind and abs(v[2]-center)<=duration/4]
            for _,score,t,radius in sorted(options,key=lambda x:(
                    -x[1],abs(x[2]-center),x[2],x[3])):
                if add(target,t,radius):
                    return
        add(target,center,2.)

    # Representative and detector/ledger-directed samples in both halves.
    choose(initial,duration*.25,(0,1,2,3))
    choose(initial,duration*.375,(3,))
    choose(initial,duration*.75,(0,1,2,3))
    choose(initial,duration*.875,(3,))
    for fraction in (.125,.625,.5,.25,.75):
        if len(initial)>=MAX_DISCOVERY:
            break
        add(initial,duration*fraction,2.)
    for fraction,kinds in ((.125,(1,0,2,3)),(.625,(2,0,1,3)),
                           (.375,(0,1,3,2)),(.875,(2,1,0,3))):
        if len(initial)+len(later)>=MAX_WINDOWS:
            break
        choose(later,duration*fraction,kinds)
    return {"discovery":initial,"targeted":later}


def _candidate_points(recording, records, stream):
    source = recording["source"]["content_sha256"]
    language = recording["source_language"]
    duration = recording["native_dialogue"]["decoded_duration_s"]
    points, rejected = [], []
    absent_points=set()
    for index, record in enumerate(records):
        receipt = record["observation"]
        status = receipt["status"]
        if status != "observed":
            rejected.append({"window": index, "reason": status})
            continue
        require(receipt["kind"] == "visual" and receipt["focus"] == CAPTION_FOCUS
                and receipt.get("visual_stream") == {"selector":"0:V:0","container_index":stream}
                and receipt["provider"]["media_sha256"] == source
                and receipt["provider"]["source_language"] == language
                and receipt["observation_sha256"] == visual_digest(receipt),
                "Caption receipt source/stream/digest mismatch")
        frames = {f["id"]:f for f in receipt["frames"]}
        require(len(frames) == len(receipt["frames"]) and 1 <= len(frames) <= 8,
                "Caption frame inventory")
        lo, hi = record["window"]
        for frame in frames.values():
            require(hexid(frame["sha256"]) and finite(frame["requested_seek_s"])
                    and 0 <= frame["requested_seek_s"] <= duration
                    and lo-.001 <= frame["requested_seek_s"] <= hi+.001,
                    "Caption frame identity/bounds")
        absent = receipt.get("caption_absent_frame_ids", [])
        require(len(set(absent)) == len(absent) and set(absent) <= set(frames),
                "Caption absence frame binding")
        absent_points.update((frames[f]["requested_seek_s"],frames[f]["sha256"]) for f in absent)
        for literal in receipt["visible_text"]:
            refs = literal["frame_ids"]
            text = literal["literal_text"]
            require(isinstance(text,str) and 0 < len(text.strip()) <= 500
                    and refs and len(set(refs)) == len(refs) and set(refs) <= set(frames)
                    and literal["frame_sha256"] == [frames[x]["sha256"] for x in refs]
                    and isinstance(literal["uncertainty"],str)
                    and isinstance(literal["caption_id"],str),
                    "Caption literal frame binding")
            reason = ("non_dialogue_language_or_uncertainty"
                      if literal_use(literal) != "dialogue"
                      or literal["source_language_match"] is not True
                      or not acoustic.normalized(text) else None)
            if reason:
                rejected.append({"window":index,"caption_id":literal["caption_id"],"reason":reason})
                continue
            for fid in refs:
                frame = frames[fid]
                if fid in absent:
                    rejected.append({"window":index,"caption_id":literal["caption_id"],
                                     "reason":"contradictory_absence","frame_sha256":frame["sha256"]})
                    continue
                point = {"literal":text,"seek_s":frame["requested_seek_s"],
                         "frame_sha256":frame["sha256"],"caption_id":literal["caption_id"],
                         "observation_sha256":receipt["observation_sha256"]}
                if point not in points:
                    points.append(point)
    kept=[]
    for p in points:
        if (p['seek_s'],p['frame_sha256']) in absent_points:
            rejected.append({'caption_id':p['caption_id'],'reason':'contradictory_absence_across_windows'})
        else:
            kept.append(p)
    return kept, rejected, absent_points


def project(recording, records, stream):
    """Exact clause matches are routing evidence; substring alone is not."""
    points, rejected, absent_points = _candidate_points(recording,records,stream)
    clusters = []
    for p in sorted(points,key=lambda p:(acoustic.normalized(p["literal"]),p["seek_s"],
                                        p["frame_sha256"],p["caption_id"])):
        if (clusters and acoustic.normalized(p["literal"]) ==
                acoustic.normalized(clusters[-1][0]["literal"])
                and p["seek_s"]-clusters[-1][-1]["seek_s"] <= 2.
                and p["seek_s"]-clusters[-1][0]["seek_s"] <= 8.
                and not any(clusters[-1][-1]['seek_s']<t<p['seek_s'] for t,_ in absent_points)
                and not any(clusters[-1][-1]['seek_s']<q['seek_s']<p['seek_s']
                            and acoustic.normalized(q['literal'])!=acoustic.normalized(p['literal']) for q in points)):
            clusters[-1].append(p)
        else:
            clusters.append([p])
    candidates = []
    for group in clusters:
        first,last = group[0]["seek_s"],group[-1]["seek_s"]
        text = acoustic.normalized(group[0]["literal"])
        nearby = [r for r in recording["utterances"] if acoustic.interval(r)
                  and r["source_start"] <= last+1.5 and r["source_end"] >= first-1.5]
        inside = [r for r in nearby if any(r["source_start"] <= p["seek_s"] <= r["source_end"]
                                          for p in group)]
        exact = [r["id"] for r in nearby if text == acoustic.normalized(r["source_text"])
                 or text in {acoustic.normalized(x) for x in _CLAUSES.split(r["source_text"]) if x}]
        partial = [r["id"] for r in nearby if text in acoustic.normalized(r["source_text"])
                   or acoustic.normalized(r["source_text"]) in text]
        conflict = any(p["seek_s"] == q["seek_s"] and p["frame_sha256"] == q["frame_sha256"]
                       and acoustic.normalized(q["literal"]) != text for p in group for q in points)
        # Preserve both same-frame literals as ambiguous; a multi-speaker
        # caption is not independent proof of simultaneous acoustic turns.
        if conflict or len(inside) > 1 or len(exact) > 1:
            kind = "ambiguous"
        elif exact:
            kind = "represented_or_lead_in"
        elif len(inside) == 1:
            owner_text=acoustic.normalized(inside[0]["source_text"])
            # A proper subspan is not a complete competing reading.
            # Preserve the observation, never infer polarity from omission.
            longer=any(text!=acoustic.normalized(q["literal"])
                       and text in acoustic.normalized(q["literal"])
                       and inside[0]["source_start"]<=q["seek_s"]<=inside[0]["source_end"]
                       for q in points)
            kind = ("incomplete_literal" if (text!=owner_text and text in owner_text) or longer
                    else "lexical_alternative")
        elif partial or nearby:
            kind = "adjacent_unresolved"
        else:
            kind = "uncovered"
        body = {"literal":group[0]["literal"],"points":group,
                "overlapping_native_ids":[r["id"] for r in inside],
                "nearby_native_ids":[r["id"] for r in nearby],"exact_clause_ids":exact,
                "partial_native_ids":partial,"kind":kind,
                "speech_verified":False,"source_admitted":False}
        candidates.append({"id":"caption-"+digest(body)[:32],**body})
    return {"candidates":candidates,"rejected":rejected}


def discovery_signal(recording, records, stream):
    """A frame-bound investigative signal is not an admissible speech candidate."""
    # Validate all original receipt bindings before examining excluded literals.
    projection=project(recording, records, stream)
    if projection["candidates"]:
        return True
    absent={(f["requested_seek_s"],f["sha256"])
            for r in records if r["observation"]["status"]=="observed"
            for f in r["observation"]["frames"]
            if f["id"] in r["observation"].get("caption_absent_frame_ids",[])}
    for r in records:
        o=r["observation"]
        if o["status"]!="observed":
            continue
        for literal in o["visible_text"]:
            if (literal_use(literal)=="investigate"
                    and literal["source_language_match"] is True
                    and acoustic.normalized(literal["literal_text"])
                    and any(f["id"] in literal["frame_ids"]
                            and (f["requested_seek_s"],f["sha256"]) not in absent
                            for f in o["frames"])):
                return True
    return False


def validate_document(recording, doc):
    require(isinstance(doc,dict) and set(doc)=={"body","sha256"}
            and digest(doc["body"])==doc["sha256"],"Caption document digest")
    body=doc["body"]
    binding=body["binding"]
    require(body["schema"]==SCHEMA and binding["native_source_identity"]==_source_identity(recording)
            and binding["media_sha256"]==recording["source"]["content_sha256"]
            and binding["language"]==recording["source_language"]
            and binding["duration_s"]==recording["native_dialogue"]["decoded_duration_s"],
            "Caption document recording binding")
    stream=binding["stream"]
    records=body["records"]
    plan=binding["plan"]
    all_windows=plan["discovery"]+plan["targeted"]
    require(len(plan["discovery"])<=MAX_DISCOVERY and len(all_windows)<=MAX_WINDOWS
            and all(isinstance(w,list) and len(w)==2 and all(finite(x) for x in w)
                    and 0<=w[0]<w[1]<=binding["duration_s"] and w[1]-w[0]<=10.001
                    for w in all_windows)
            and len(records)<=len(all_windows)
            and [r["window"] for r in records]==all_windows[:len(records)],
            "Caption window inventory")
    require(body['status'] in ('partial','complete','no_video','inspection_unavailable')
            and (body['status']=='partial' or len(records)==len(all_windows)), 'Caption completion inventory')
    if stream is None:
        require(not records and not all_windows and body["status"] in ('no_video','inspection_unavailable'),
                "Audio-only caption observation")
    else:
        require(type(stream) is int and stream>=0 and isinstance(binding["runtime"],str),
                "Caption visual execution binding")
        for r in records:
            o=r["observation"]
            require(o["status"] in ("observed","acquisition_failed","visual_media_unavailable",
                                    "visual_resource_unavailable","reference_untimed","deferred_budget",
                                    "deferred_no_positive_caption"),"Caption acquisition disposition")
            if o["status"]=="observed":
                require(o["provider"]["visual_resource"]==binding["runtime"],
                        "Caption observation runtime mismatch")
    expected=project(recording,records,stream)
    require(body["projection"]==expected,"Caption candidate projection mismatch")
    return expected["candidates"]


def _document(binding, records, status, recording):
    body={"schema":SCHEMA,"binding":binding,"records":deepcopy(records),"status":status,
          "projection":project(recording,records,binding["stream"])}
    return {"body":body,"sha256":digest(body)}


def acquire(recording, report, *, media_path, resources, lifecycle, output_dir,
            presentation=None, resume=True, max_frames=6, thinking_budget=1024):
    """Same owned visual path as review, with one job-bound durable reservation."""
    from nvidia_transcribe.review_evidence import ReviewEvidenceProvider
    from nvidia_transcribe.resource_lifecycle import managed_text_client, ResourceLifecycleError
    from nvidia_transcribe.moss_recording import validate_moss_contract
    from nvidia_transcribe.ninfer_native_contract import sync_parent
    validate_moss_contract(recording,media_path=media_path)
    root=Path(output_dir)
    root.mkdir(parents=True,exist_ok=True)
    check_pending(root)
    path=root/"source-captions.checkpoint.json"
    marker=root/".source-captions.pending"
    probe_failed=False
    try:
        stream=visual_stream_index(Path(media_path))
    except MediaInspectionError:
        stream=None
        probe_failed=True
    binding={"native_source_identity":_source_identity(recording),
             "media_sha256":recording["source"]["content_sha256"],
             "duration_s":recording["native_dialogue"]["decoded_duration_s"],
             "language":recording["source_language"],"stream":stream,
             "plan":plan_windows(recording,report,presentation) if stream is not None
                    else {"discovery":[],"targeted":[]},
             "frames":max_frames,"thinking_budget":thinking_budget,
             "code":{"caption":file_sha(__file__),
                     "provider":file_sha(Path(__file__).with_name("review_evidence.py"))},
             "runtime":None}
    if stream is None:
        doc=_document(binding,[],"inspection_unavailable" if probe_failed else "no_video",recording)
        atomic(path,doc)
        return doc
    review=resources["translation_review"]
    visual=resources.get("visual_inspection",review)
    require(review.adapter=="ninfer_qwen4" and review.fingerprint()==visual.fingerprint(),
            "Caption acquisition requires the configured owned vision resource")
    with managed_text_client(lifecycle,review,timeout_s=180,reasoning_effort="xhigh",
                             wire_protocol="ninfer_messages") as client:
        binding["runtime"]=client.execution_fingerprint
        client.bind_native_attempt_journal(path)
        records=[]
        if resume and path.is_file():
            old=json.loads(path.read_text(encoding="utf-8"))
            validate_document(recording,old)
            require(old["body"]["binding"]==binding,"Caption checkpoint identity changed; explicit fresh required")
            if old["body"]["status"]!="partial":
                return old
            records=old["body"]["records"]
        class Capture:
            def __init__(self,client):
                self.client=client
                self.result=None
            def __getattr__(self,key):
                return getattr(self.client,key)
            def complete(self,**kwargs):
                self.result=self.client.complete(**kwargs)
                return self.result
        capture=Capture(client)
        provider=ReviewEvidenceProvider(media_path=media_path,contract=recording,lifecycle=lifecycle,
            review_resource=review,visual_resource=visual,acoustic_resource=None,review_client=capture,
            max_frames=max_frames,visual_thinking_budget=thinking_budget,
            presentation_observations=presentation)
        start=time.monotonic()
        def attempts():
            return [a for r in records for a in r["observation"].get("model_receipt",{}).get(
                    "completion_attempts",[])]
        discovery=binding["plan"]["discovery"]
        windows=discovery+binding["plan"]["targeted"]
        for i,w in enumerate(windows[len(records):],start=len(records)):
            prior=attempts()
            work=sum(x["uncached_prompt_tokens"]+x["output_tokens"] for x in prior)
            wall=sum(x["wall_s"] for x in prior)
            positive=discovery_signal(recording,records,stream)
            if i>=len(discovery) and not positive:
                obs={"status":"deferred_no_positive_caption"}
            elif len(prior)>=MAX_WINDOWS or work>=MAX_WORK or wall>=MAX_NATIVE_WALL or time.monotonic()-start>=MAX_ELAPSED:
                obs={"status":"deferred_budget"}
            else:
                # Exclusive intent, persisted before any frame/model call.
                # Never remove an ambiguous intent in exception cleanup.
                fd=os.open(marker,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
                with os.fdopen(fd,"w") as intent:
                    json.dump({"binding_sha256":digest(binding),"window":w,"index":i},intent)
                    intent.flush()
                    os.fsync(intent.fileno())
                sync_parent(marker)
                capture.result=None
                try:
                    obs=provider.inspect_caption_window(w)
                except ResourceLifecycleError:
                    raise
                except (ValueError,OSError,subprocess.SubprocessError,MediaInspectionError,KeyError,IndexError,TypeError) as exc:
                    from nvidia_transcribe.ninfer_native_contract import NInferAttemptJournal
                    NInferAttemptJournal(path).check_clear()
                    obs={'status':'acquisition_failed','error_type':type(exc).__name__,
                         'model_receipt':(capture.result or {}).get('_client_request_diagnostics',{})}
                # Any unexpected exception retains the reservation. A failure
                # is not absence; no automatic retry or fresh-root replay.
                require(file_sha(media_path)==binding["media_sha256"],"Caption media changed")
                obs={**obs,"provider":provider.identity}
                records.append({"window":w,"observation":obs})
                partial=_document(binding,records,"partial",recording)
                validate_document(recording,partial)
                atomic(path,partial)
                marker.unlink()
                sync_parent(marker)
                continue
            records.append({"window":w,"observation":obs})
            atomic(path,_document(binding,records,"partial",recording))
        doc=_document(binding,records,"complete",recording)
        validate_document(recording,doc)
        atomic(path,doc)
        return doc


def caption_support(moss, independent, window, candidates, *, kinds):
    """Three-way exact lexical support and localized independent segment timing.

    Caption seeks locate a challenge, not an event boundary or speaker.
    """
    mv,pv=acoustic.interval(moss),acoustic.interval(independent)
    if not mv or not pv or max(abs(a-b) for a,b in zip(mv,pv))>.5:
        return None
    literal=acoustic.normalized(moss["source_text"])
    if not literal or literal!=acoustic.normalized(independent["source_text"]):
        return None
    requested={r.get("caption_candidate_id") for r in window["reasons"] if r["kind"]=="caption"}
    hits=[c for c in candidates if c["id"] in requested and c["kind"] in kinds
          and acoustic.normalized(c["literal"])==literal
          and (c['kind']!='adjacent_unresolved' or not c['partial_native_ids'])
          and any(mv[0]-.75<=p["seek_s"]<=mv[1]+.75 for p in c["points"])]
    return hits[0] if len(hits)==1 else None


def lexical_corrections(recording, rows, decisions, cases, speech, candidates):
    """A whole native event may change wording only on unique three-way support.

    Preserve native timing and anonymous owner. Partial clauses, unlocalized
    audio, competing rows, and unresolved modalities remain advisory.
    """
    current={r["id"]:deepcopy(r) for r in rows}
    native={r["id"]:r for r in recording["utterances"]}
    changed={uid for d in decisions for uid in d["interpreted_ids"]}
    added=[]
    used={(e.get('case_id'),e.get('independent_id')) for r in rows
          for e in [(r.get('source_lineage') or {}).get('evidence') or {}]}
    for uid, original in native.items():
        iv=acoustic.interval(original)
        if uid in changed or not iv or current[uid]!=original:
            continue
        if any(r["id"]!=uid and acoustic.overlap(iv,acoustic.interval(r))>.15
               for r in current.values()):
            continue
        choices=[]
        for case in cases:
            w=case["window"]
            span=[w["start_sample"]/acoustic.RATE,w["end_sample"]/acoustic.RATE]
            for m in case["moss"]:
                p=acoustic.paired(m,case["independent"],span,recording["source_language"])
                if p is None or (w['id'],p['id']) in used:
                    continue
                c=caption_support(m,p,w,candidates,kinds={"lexical_alternative"})
                if (c is None or c["overlapping_native_ids"]!=[uid]
                        or acoustic.normalized(c["literal"])==acoustic.normalized(original["source_text"])
                        or max(abs(a-b) for a,b in zip(iv,acoustic.interval(m)))>.5
                        or max(abs(a-b) for a,b in zip(iv,acoustic.interval(p)))>.5
                        or acoustic.overlap(iv,acoustic.interval(m)) < .8*(iv[1]-iv[0])
                        or acoustic.covered(iv,speech)<.5*(iv[1]-iv[0])):
                    continue
                choices.append((c,m,p,w))
        if len(choices)!=1:
            continue
        c,m,p,w=choices[0]
        used.add((w['id'],p['id']))
        evidence={"caption_candidate_id":c["id"],"case_id":w["id"],
                  "moss_id":m["id"],"independent_id":p["id"],
                  "moss_interval":acoustic.interval(m),"independent_interval":acoustic.interval(p)}
        r=acoustic.interpreted(original,new_id=uid,observation={**m,"source_start":iv[0],
                "source_end":iv[1]},origin=original,kind="corroborated_caption_lexical",evidence=evidence)
        r["source_lineage"]["timing_status"]="unchanged_native_segment"
        current[uid]=r
        added.append({"kind":"caption_lexical","native_id":uid,"interpreted_ids":[uid]})
    return [current[r["id"]] for r in rows],added


def bind_rows(rows, candidates, cases):
    """Bound advisory literals; no new owners, timing, or accepted glossary."""
    result=[]
    for row in rows:
        r=deepcopy(row)
        r.pop("source_caption_evidence",None)
        iv=acoustic.interval(r)
        if iv:
            matches=[]
            for c in candidates:
                if (c["kind"]!="lexical_alternative" or c["overlapping_native_ids"]!=[r["id"]]
                        or acoustic.normalized(c["literal"])==acoustic.normalized(r["source_text"])
                        or not any(iv[0]<=p["seek_s"]<=iv[1] for p in c["points"])):
                    continue
                relevant=[]
                for case in cases:
                    w=case["window"]
                    if not any(w["start_sample"]/acoustic.RATE<=p["seek_s"]<=w["end_sample"]/acoustic.RATE
                               for p in c["points"]):
                        continue
                    relevant.append({"case_id":w["id"],"crop_sha256":case["crop_sha256"],
                        "moss":[{k:m[k] for k in ("id","source_text","source_start","source_end")}
                                for m in case["moss"] if acoustic.overlap(iv,acoustic.interval(m))>0],
                        "independent":[{k:m[k] for k in ("id","source_text","source_start","source_end",
                                                         "avg_logprob","no_speech_prob")}
                                for m in case["independent"] if acoustic.overlap(iv,acoustic.interval(m))>0]})
                matches.append({"candidate_id":c["id"],"literal":c["literal"],
                    "points":deepcopy(c["points"]),"acoustic_observations":relevant,
                    "status":"advisory_literal_not_complete_occurrence","source_truth_accepted":False,
                    "scope":"localized_literal_only_no_claim_about_omitted_context"})
            if matches:
                body={"schema":ROW_SCHEMA,"owner":r["id"],"source_text_sha256":digest(r["source_text"]),
                      "interval":iv,"speaker":r["speaker_id"],"alternatives":matches[:2],
                      "deferred_alternatives":len(matches[2:])}
                r["source_caption_evidence"]={**body,"sha256":digest(body)}
        result.append(r)
    return result


def row_evidence(row):
    value=row.get("source_caption_evidence")
    if not isinstance(value,dict) or value.get("schema")!=ROW_SCHEMA:
        return None
    require(value["sha256"]==digest({k:v for k,v in value.items() if k!="sha256"})
            and value["owner"]==row["id"] and value["source_text_sha256"]==digest(row["source_text"])
            and value["interval"]==acoustic.interval(row) and value["speaker"]==row["speaker_id"],
            "Caption row evidence ownership")
    return value


def mt_alternatives(rows):
    """Finite additional specialist literal requests, never new source rows."""
    result=[]
    for row in rows:
        evidence=row_evidence(row)
        if evidence is None:
            continue
        for alt in evidence["alternatives"]:
            body={"schema":MT_SCHEMA,"owner":row["id"],"source_evidence_sha256":evidence["sha256"],
                  "candidate_id":alt["candidate_id"],"literal":alt["literal"]}
            result.append((row["id"],"caption-mt-"+digest(body)[:32],body))
    return result[:MAX_ALTERNATIVES]

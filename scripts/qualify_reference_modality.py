"""Issue #54 A3 reference-supervised evaluation; diagnostic, never production input."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import wave

from nvidia_transcribe.media import extract_wav_segment, validate_wav_file
from nvidia_transcribe.moss_recording import validate_moss_contract, build_native_recording
from nvidia_transcribe import subtitles
from scripts import evaluate_delivery_disposition as a
from scripts.delivery_disposition import decisions, POLICIES
from scripts import reference_modality as ref

SCHEMA="nemovox-reference-modality/v1"
LIBRARY="/media/filip/Media Library/Library/Anime"
EXT={".mkv",".mp4",".m4v",".webm",".ts",".mov"}
CODECS={"subrip":"srt","ass":"ass"}
LANG={"jpn":"ja","eng":"en","zho":"zh","chi":"zh","cmn":"zh","spa":"es","fre":"fr","fra":"fr","kor":"ko"}
ARMS=("retain","local","region","context")
HEX=re.compile(r"[0-9a-f]{64}")
CASE=re.compile(r"[A-Za-z0-9_-]{1,64}")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return a.read(path)


def write(path,data):
    if Path(path).exists():
        raise FileExistsError(path)
    a.write(path,data)


def identity(expected):
    return {**a.exact_source(expected),"a3_runner_sha256":sha(__file__),
            "a3_alignment_sha256":sha(ref.__file__)}


def checked(path,digest):
    if not HEX.fullmatch(digest) or sha(path)!=digest:
        raise ValueError("Artifact digest mismatch: "+str(path))
    return read(path)


def cmd(args):
    r=subprocess.run(args,check=True,capture_output=True,text=True)
    return r.stdout


def probe(path):
    return json.loads(cmd(["ffprobe","-v","error","-show_format","-show_streams","-of","json",str(path)]))


def packets(path, selector, first=False):
    args=["ffprobe","-v","error","-select_streams",selector]
    if first:
        args+=["-read_intervals","%+#32"]
    return json.loads(cmd(args+["-show_packets","-show_entries","packet=pts_time,duration_time",
                                "-of","json",str(path)]))["packets"]


def lang(value):
    v=value.strip().lower().split("-")[0]
    return LANG.get(v,v)


def inventory(root,limit,output):
    root=Path(root).resolve(strict=True)
    if not root.is_dir() or not 1<=limit<=500:
        raise ValueError("Invalid inventory scope")
    # Round-robin by immediate title directory. No candidate policy or
    # transcript information participates in media discovery.
    groups={}
    for p in sorted(root.rglob("*")):
        if p.is_file() and not p.is_symlink() and p.suffix.lower() in EXT and p.resolve().is_relative_to(root):
            rel=p.relative_to(root)
            groups.setdefault(rel.parts[0] if len(rel.parts)>1 else ".",[]).append(p)
    selected=[]
    for depth in range(max((len(v) for v in groups.values()),default=0)):
        for title in sorted(groups):
            if depth<len(groups[title]):
                selected.append((title,groups[title][depth]))
            if len(selected)>=limit:
                break
        if len(selected)>=limit:
            break
    rows=[]
    for title,p in selected:
        try:
            d=probe(p)
            streams=[{k:s.get(k) for k in ("index","codec_type","codec_name","start_time","duration","tags","disposition")}
                     for s in d["streams"] if s["codec_type"] in ("audio","subtitle")]
            rows.append({"title_group":title,"path":str(p),"duration":d["format"].get("duration"),
                         "streams":streams,"text_subtitle_count":sum(s["codec_name"] in CODECS for s in streams
                                                                     if s["codec_type"]=="subtitle")})
        except (OSError,ValueError,KeyError,subprocess.CalledProcessError) as e:
            rows.append({"title_group":title,"path":str(p),"error":repr(e)})
    write(output,{"schema":SCHEMA,"root":str(root),"titles":len(groups),
                  "files_discovered":sum(map(len,groups.values())),"probed":len(rows),"rows":rows})


def inspect(media,audio,tracks,out):
    media=Path(media).resolve(strict=True)
    out=Path(out)
    out.mkdir(mode=0o700)
    d=probe(media)
    streams=d["streams"]
    audio_streams=[s for s in streams if s["codec_type"]=="audio"]
    subtitles=[s for s in streams if s["codec_type"]=="subtitle"]
    if not 0<=audio<len(audio_streams) or not tracks or len(set(tracks))!=len(tracks):
        raise ValueError("Invalid audio/track selection")
    # Exact decoded audio clock requires a practically zero-start source.
    # Do not estimate alignment from subtitle words or tune offsets to scores.
    fmt_start=float(d["format"]["start_time"])
    audio_start=float(audio_streams[audio]["start_time"])
    first=packets(media,f"a:{audio}",True)
    first_pts=float(first[0]["pts_time"])
    if not all(math.isfinite(x) and abs(x)<=.05 for x in (fmt_start,audio_start,first_pts)):
        raise ValueError("Nonzero/ambiguous source clock; choose a suitable recording, do not shift by guessed offset")
    duration=float(d["format"]["duration"])
    if not math.isfinite(duration) or not 0<duration<=5400:
        raise ValueError("Invalid source duration")
    media_hash=sha(media)
    evidence=[]
    for idx in tracks:
        s=next((x for x in subtitles if x["index"]==idx),None)
        if s is None or s["codec_name"] not in CODECS:
            raise ValueError("Selected stream is not native ASS/SubRip text")
        codec=s["codec_name"]
        target=out/f"track-{idx}.{CODECS[codec]}"
        args=["ffmpeg","-nostdin","-v","error","-n","-copyts","-i",str(media),
              "-map",f"0:{idx}","-c:s","copy","-avoid_negative_ts","disabled",str(target)]
        cmd(args)
        cues=ref.parse(target.read_text(encoding="utf-8-sig"),codec)
        ordinal=subtitles.index(s)
        pk=packets(media,f"s:{ordinal}")
        # Verify every extracted event's source packet PTS and duration,
        # not just first-cue alignment. ASS/SRT quantization is bounded.
        raw=[]
        for p in pk:
            start=float(p["pts_time"])
            end=start+float(p["duration_time"])
            if not all(map(math.isfinite,(start,end))) or end<=start:
                raise ValueError("Invalid reference packet clock")
            raw.append((start,end))
        parsed=sorted((r["start"],r["end"]) for r in cues)
        if len(raw)!=len(parsed) or any(abs(s1-s2)>.03 or abs(e1-e2)>.03
                for (s1,e1),(s2,e2) in zip(sorted(raw),parsed)):
            raise ValueError("Reference extraction altered packet inventory/timing")
        packet_file=out/f"track-{idx}-packets.json"
        write(packet_file,pk)
        cue_file=out/f"track-{idx}-cues.json"
        write(cue_file,cues)
        evidence.append({"index":idx,"codec":codec,"stream":s,"file":target.name,"sha256":sha(target),
                         "packet_file":packet_file.name,"packet_sha256":sha(packet_file),
                         "cue_file":cue_file.name,"cue_sha256":sha(cue_file),
                         "events":len(cues),"styles":dict(Counter(r["style"] for r in cues)),
                         "music_marker_events":sum(any(c in ref.MUSIC for c in r["raw"]) for r in cues),
                         "extraction_command":args})
    if sha(media)!=media_hash:
        raise ValueError("Source media changed during extraction")
    write(out/"inspection.json",{"schema":SCHEMA,"media":str(media),"media_sha256":media_hash,
          "audio_ordinal":audio,"audio_stream":audio_streams[audio],"duration":duration,
          "clock":{"format_start":fmt_start,"audio_start":audio_start,"first_audio_pts":first_pts,
                   "packet_tolerance_s":.03},"probe":d,"tracks":evidence})


def survey(inspection,admission,out):
    """Reference-only region inventory for a prospective editorial review."""
    inspection=Path(inspection)
    spec=read(admission)
    doc=read(inspection/"inspection.json")
    by_idx={r["index"]:r for r in doc["tracks"]}
    def load(rule):
        if rule is None:
            return []
        item=by_idx[rule["index"]]
        raw=inspection/item["file"]
        if sha(raw)!=item["sha256"]:
            raise ValueError("Inspection bytes changed")
        return ref.annotate(ref.parse(raw.read_text(encoding="utf-8-sig"),item["codec"]),rule["rules"])
    mod=load(spec["modality_track"])
    ordinary=load(spec["ordinary_track"])
    groups=[]
    for row in sorted((r for r in mod if r["mode"]=="song"),key=lambda r:(r["start"],r["end"],r["id"])):
        if groups and row["start"]<=groups[-1]["end"]+2:
            groups[-1]["end"]=max(groups[-1]["end"],row["end"])
            groups[-1]["lyrics"].append(row)
        else:
            groups.append({"start":row["start"],"end":row["end"],"lyrics":[row]})
    for g in groups:
        span=(g["start"],g["end"])
        nearby=(span[0]-10,span[1]+10)
        g["source_cue_ids"]=[r["id"] for r in g["lyrics"]]
        g["source_context"]=[r for r in mod if r["mode"]!="song" and ref.overlap(nearby,(r["start"],r["end"]))>0]
        g["ordinary_context"]=[r for r in ordinary if ref.overlap(nearby,(r["start"],r["end"]))>0]
        g["ordinary_overlap_ids"]=[r["id"] for r in ordinary if r["mode"]!="non_dialogue"
                                   and ref.overlap(span,(r["start"],r["end"]))>0]
    write(out,{"schema":SCHEMA,"inspection_sha256":sha(inspection/"inspection.json"),
               "admission_sha256":sha(admission),"regions":groups,
               "note":"Reference-only inventory, not a finding of narrative ineligibility."})


def prepare(inspection,admission,out,expected):
    source=identity(expected)
    inspection=Path(inspection)
    doc=read(inspection/"inspection.json")
    spec=read(admission)
    required={"case_id","exposure","selection_basis","source_language","language_evidence",
              "recording_independence","modality_track","ordinary_track","editorial_regions"}
    if set(spec)!=required or not CASE.fullmatch(spec["case_id"]) or spec["exposure"]!="independent":
        raise ValueError("Explicit predeclared independent case required")
    for k in ("selection_basis","language_evidence","recording_independence"):
        if not isinstance(spec[k],str) or not spec[k].strip():
            raise ValueError("Missing admission basis: "+k)
    if not re.fullmatch(r"[a-z]{2,3}",spec["source_language"]):
        raise ValueError("Explicit actual source language code required")
    if doc["schema"]!=SCHEMA or sha(doc["media"])!=doc["media_sha256"]:
        raise ValueError("Inspection media identity mismatch")
    by_idx={r["index"]:r for r in doc["tracks"]}
    out=Path(out)
    out.mkdir(mode=0o700)
    private=out/"reference"
    private.mkdir(mode=0o700)
    candidate=out/"candidate"
    candidate.mkdir(mode=0o700)
    files={}
    def admit(role,rule):
        if rule is None and role=="ordinary":
            return None
        if not isinstance(rule,dict) or set(rule)!={"index","language","provenance","role_basis","coverage_scope","rules"}:
            raise ValueError("Invalid track admission")
        if not all(isinstance(rule[k],str) and rule[k].strip() for k in ("language","provenance","role_basis")):
            raise ValueError("Explicit track provenance/language/role required")
        item=by_idx[rule["index"]]
        if rule["coverage_scope"] not in {"full_dialogue","lyrics_only"}:
            raise ValueError("Explicit track coverage scope required")
        if role=="ordinary" and (rule["coverage_scope"]!="full_dialogue"
                or (item["stream"].get("disposition") or {}).get("forced")):
            raise ValueError("Forced or incomplete destination track is not ordinary-dialogue authority")
        tag=(item["stream"].get("tags") or {}).get("language","und")
        if tag not in ("und","") and lang(tag)!=lang(rule["language"]):
            raise ValueError("Declared reference language conflicts with stream metadata")
        if role=="ordinary" and lang(rule["language"])!="en":
            raise ValueError("Ordinary destination witness must be English")
        for key,dkey in (("file","sha256"),("packet_file","packet_sha256"),("cue_file","cue_sha256")):
            p=inspection/item[key]
            if sha(p)!=item[dkey]:
                raise ValueError("Inspection reference bytes changed")
            dst=private/(role+"-"+p.name)
            dst.write_bytes(p.read_bytes())
            files[dst.name]=sha(dst)
        raw=ref.parse((inspection/item["file"]).read_text(encoding="utf-8-sig"),item["codec"])
        if raw!=read(inspection/item["cue_file"]):
            raise ValueError("Parsed reference drift")
        rows=ref.annotate(raw,rule["rules"])
        if role=="modality" and not any(r["mode"]=="song" for r in rows):
            raise ValueError("No explicit lyric annotations in admitted track")
        if rule["coverage_scope"]=="full_dialogue" and not any(r["mode"]=="dialogue" for r in rows):
            raise ValueError("Claimed full dialogue track lacks admitted dialogue evidence")
        dest=private/(role+"-annotated.json")
        write(dest,rows)
        files[dest.name]=sha(dest)
        return rows
    mod=admit("modality",spec["modality_track"])
    ordinary=admit("ordinary",spec["ordinary_track"])
    if spec["ordinary_track"] and spec["ordinary_track"]["index"]==spec["modality_track"]["index"]:
        raise ValueError("One track cannot serve both roles")
    if not isinstance(spec["editorial_regions"],list):
        raise ValueError("Editorial review must be explicit list, possibly empty")
    seen=set()
    by_id={r["id"]:r for r in mod}
    for region in spec["editorial_regions"]:
        if (set(region)!={"source_cue_ids","observer","qualification","context_basis","rationale"}
                or not ordinary or spec["modality_track"]["coverage_scope"]!="full_dialogue"
                or not region["source_cue_ids"]
                or any(not isinstance(region[k],str) or not region[k].strip()
                       for k in ("observer","qualification","context_basis","rationale"))):
            raise ValueError("Incomplete independent editorial region assessment")
        ids=region["source_cue_ids"]
        if len(set(ids))!=len(ids) or seen.intersection(ids) or any(by_id.get(i,{}).get("mode")!="song" for i in ids):
            raise ValueError("Invalid/duplicate editorial cue IDs")
        seen.update(ids)
    # Source subtitles never enter the candidate directory or CLI invocation.
    # Use exact existing PCM extraction path, not stream remux assumptions.
    wav=candidate/"input.wav"
    isolation=["ffmpeg","-nostdin","-v","error","-n","-ss","0.000000","-t",f'{doc["duration"]:.6f}',
               "-i",doc["media"],"-map",f'0:a:{doc["audio_ordinal"]}',
               "-map_metadata","-1","-map_chapters","-1","-vn","-sn","-dn",
               "-ac","1","-ar","16000","-c:a","pcm_s16le",str(wav)]
    cmd(isolation)
    duration,_=validate_wav_file(wav)
    if sha(doc["media"])!=doc["media_sha256"]:
        raise ValueError("Media changed during isolation")
    # Container duration may include a short video/subtitle tail. Never stretch
    # the PCM to fit it, and retain out-of-audio reference events as unmatched.
    if duration>doc["duration"]+.05 or doc["duration"]-duration>max(2.,doc["duration"]*.005):
        raise ValueError("Decoded duration inconsistent with reference clock")
    isolated_probe=probe(wav)
    streams=isolated_probe["streams"]
    if (len(streams)!=1 or streams[0]["codec_type"]!="audio" or streams[0]["codec_name"]!="pcm_s16le"
            or set((isolated_probe["format"].get("tags") or {}))-{"encoder"}
            or set((streams[0].get("tags") or {}))-{"encoder"}):
        raise ValueError("Candidate input not isolated metadata-free PCM")
    write(private/"isolation-receipt.json",{"command":isolation,"parent_sha256":doc["media_sha256"],
              "audio_sha256":sha(wav),"duration":duration,"pcm":pcm(wav),"probe":isolated_probe})
    files["isolation-receipt.json"]=sha(private/"isolation-receipt.json")
    cand={"schema":SCHEMA,"source":source,"case_id":spec["case_id"],
          "source_language":spec["source_language"],"language_evidence":spec["language_evidence"],
          "audio_sha256":sha(wav),"duration":duration,"parent_media_sha256":doc["media_sha256"],
          "audio_ordinal":doc["audio_ordinal"]}
    write(candidate/"candidate.json",cand)
    write(private/"inspection.json",doc)
    files["inspection.json"]=sha(private/"inspection.json")
    write(private/"admission.json",spec)
    files["admission.json"]=sha(private/"admission.json")
    write(out/"reference-seal.json",{"schema":SCHEMA,"source":source,"case_id":spec["case_id"],
          "candidate_sha256":sha(candidate/"candidate.json"),"files":files,
          "same_language":lang(spec["modality_track"]["language"])==lang(spec["source_language"]),
          "reference_counts":{"modality":dict(Counter(r["mode"] for r in mod)),
                              "ordinary":dict(Counter(r["mode"] for r in ordinary or []))}})


def seal_cohort(cases,out,expected):
    source=identity(expected)
    rows=[]
    seen=set()
    parents=set()
    audio=set()
    for p in cases:
        p=Path(p).resolve(strict=True)
        seal=read(p/"reference-seal.json")
        cand=checked(p/"candidate/candidate.json",seal["candidate_sha256"])
        if seal["source"]!=source or cand["source"]!=source or cand["case_id"]!=seal["case_id"] or cand["case_id"] in seen or cand["parent_media_sha256"] in parents or cand["audio_sha256"] in audio:
            raise ValueError("Duplicate or mismatched independent case")
        seen.add(cand["case_id"])
        parents.add(cand["parent_media_sha256"])
        audio.add(cand["audio_sha256"])
        for name,h in seal["files"].items():
            if sha(p/"reference"/name)!=h:
                raise ValueError("Unsealed reference")
        if sha(p/"candidate/input.wav")!=cand["audio_sha256"]:
            raise ValueError("Candidate audio changed")
        rows.append({"case_id":cand["case_id"],"path":str(p),"reference_seal_sha256":sha(p/"reference-seal.json"),
                     "candidate_sha256":seal["candidate_sha256"],"parent_media_sha256":cand["parent_media_sha256"]})
    if not 1<=len(rows)<=3:
        raise ValueError("Bounded cohort requires 1-3 distinct recordings")
    write(out,{"schema":SCHEMA,"source":source,"cases":rows})
    print(sha(out))


def pcm(path):
    with wave.open(str(path),"rb") as w:
        if (w.getnchannels(),w.getsampwidth(),w.getframerate())!=(1,2,16000):
            raise ValueError("Unexpected native PCM format")
        h=hashlib.sha256()
        while chunk:=w.readframes(65536):
            h.update(chunk)
        return {"frames":w.getnframes(),"sha256":h.hexdigest()}


def capture(candidate,native_dir,activity,out,expected,selected=None,config=None,observations=None,public_dir=None):
    # This phase has no reference path or reference data argument.
    source=identity(expected)
    candidate,native_dir,out=map(Path,(candidate,native_dir,out))
    c=read(candidate/"candidate.json")
    wav=candidate/"input.wav"
    if c["schema"]!=SCHEMA or c["source"]!=source or sha(wav)!=c["audio_sha256"]:
        raise ValueError("Candidate input identity changed")
    recording=native_dir/"recording.contract.json"
    r=read(recording)
    validate_moss_contract(r,media_path=wav,source_language=c["source_language"])
    n=r["native_dialogue"]
    if r["source"]["selected_audio_stream"]!=0 or n["decoded_duration_s"]!=c["duration"]:
        raise ValueError("Native recording clock or stream mismatch")
    # MOSS deliberately deletes recording.wav in finally. Reproduce the exact
    # decode locally and check its identity, without rerunning recognition.
    with TemporaryDirectory(dir=candidate) as td:
        native_wav=Path(td)/"recording.wav"
        recreated_duration=extract_wav_segment(wav,start_s=0,duration_s=r["source"]["duration_s"],
                                                out_wav=native_wav,audio_stream_index=0)
        native_pcm=pcm(native_wav)
        isolated_pcm=pcm(wav)
        if (recreated_duration!=n["decoded_duration_s"] or sha(native_wav)!=n["audio_sha256"]
                or native_pcm!=isolated_pcm):
            raise ValueError("Native decoded PCM does not match reference-isolated input")
    manifest=read(native_dir/"manifest.json")
    generation=native_dir/"native-dialogue.raw.json"
    if (manifest["recording_sha256"]!=sha(recording) or manifest["generation_file_sha256"]!=sha(generation)
        or manifest["key"]["media_sha256"]!=c["audio_sha256"] or manifest["key"]["stream"]!=0
        or manifest["audio_sha256"]!=n["audio_sha256"] or manifest["decoded_duration_s"]!=n["decoded_duration_s"]
        or build_native_recording(r["source"],r["source_language"],manifest["key"]["resource"],
                                  read(generation),n["decoded_duration_s"],n["audio_sha256"])!=r):
        raise ValueError("Native generation/manifest reconstruction mismatch")
    raw=read(activity) if activity else None
    native,tracks,duration=a.admit(r,r,raw)
    ledger=decisions(r["utterances"],tracks=tracks,duration=duration,native_rows=native)
    out.mkdir(mode=0o700)
    copied={}
    def copy(name,path):
        p=out/name
        p.write_bytes(Path(path).read_bytes())
        copied[name]=sha(p)
    copy("recording.contract.json",recording)
    copy("native-manifest.json",native_dir/"manifest.json")
    copy("native-dialogue.raw.json",generation)
    if activity:
        copy("speech-activity.raw.json",activity)
    result={"schema":SCHEMA,"source":source,"case_id":c["case_id"],"candidate_sha256":sha(candidate/"candidate.json"),
            "native_pcm":native_pcm,"isolated_pcm":isolated_pcm,"native_audio_sha256":n["audio_sha256"],
            "detector_admitted":tracks is not None,"decision_ledger":ledger,"files":copied}
    if selected:
        if not config or not public_dir:
            raise ValueError("Selected render requires exact config and actual public CLI output")
        sc=read(selected)
        a.admit(sc,r,raw)
        inputs={"contract":str(Path(selected).resolve()),"recording":str(recording.resolve()),
                "config":str(Path(config).resolve())}
        for k,p in (("activity",activity),("observations",observations)):
            if p:
                inputs[k]=str(Path(p).resolve())
        spec=out/"render-spec.json"
        write(spec,{"cases":[{"case_id":c["case_id"],"exposure":"independent",
                             "selection_basis":"Predeclared reference-isolated selected qualification",
                             "episode_stem":"a3","files":inputs}]})
        frozen=out/"render-freeze.json"
        h=a.freeze(spec,frozen,expected)
        rc=a.run(frozen,h,out/"render",expected)
        result["selected_render"]={"return_code":rc,"freeze_sha256":h,
                                    "report_sha256":sha(out/"render/report.json")}
        public_dir=Path(public_dir).resolve()
        metadata_path=public_dir/"subtitles.metadata.json"
        meta=read(metadata_path)
        retain=read(out/"render/report.json")["cases"][0]["arms"].get("retain",{})
        checks={}
        if (sha(public_dir/"translated.contract.json")!=sha(selected)
                or meta.get("episode_stem")!="a3" or meta.get("target_language")!="en"
                or meta.get("render_status") in {"failed_no_renderable_dialogue","rendered_with_review_errors"}
                or retain.get("status")!="executed"):
            raise ValueError("Public baseline not bound to successful selected contract")
        copy("public-subtitles.metadata.json",metadata_path)
        for fmt, key in (("ass","cue_lineage"),("srt","srt_cue_lineage")):
            artifact=Path(meta["files"][fmt]).resolve()
            if artifact.parent!=public_dir:
                raise ValueError("Public output outside admitted job")
            copy("public."+fmt,artifact)
            checks[fmt]={"bytes_match":sha(artifact)==retain["first"]["output_sha256"][fmt],
                         "lineage_match":meta[key]==retain["first"]["result"][key]}
        result["selected_render"]["public_retain_checks"]=checks
        result["selected_render"]["public_retain_match"]=all(all(v.values()) for v in checks.values())
        copy("translated.contract.json",selected)
        copy("subtitle-config.json",config)
        if observations:
            copy("presentation.observations.json",observations)
        for p in sorted((out/"render").rglob("*")):
            if p.is_file():
                copied[p.relative_to(out).as_posix()]=sha(p)
        for p in (spec,frozen):
            copied[p.name]=sha(p)
    write(out/"capture.json",result)
    print(sha(out/"capture.json"))


def score(cohort,cohort_sha,case,capture_dir,capture_sha,out,expected):
    source=identity(expected)
    cohort=checked(cohort,cohort_sha)
    if cohort["schema"]!=SCHEMA or cohort["source"]!=source:
        raise ValueError("Cohort source mismatch")
    c=next(x for x in cohort["cases"] if x["case_id"]==case)
    root=Path(c["path"])
    seal=checked(root/"reference-seal.json",c["reference_seal_sha256"])
    if seal["source"]!=source or seal["candidate_sha256"]!=c["candidate_sha256"]:
        raise ValueError("Reference seal mismatch")
    cand=checked(root/"candidate/candidate.json",c["candidate_sha256"])
    private=root/"reference"
    for name,h in seal["files"].items():
        if sha(private/name)!=h:
            raise ValueError("Reference evidence changed")
    cap=Path(capture_dir)
    capdoc=checked(cap/"capture.json",capture_sha)
    if capdoc["source"]!=source or capdoc["case_id"]!=case or capdoc["candidate_sha256"]!=c["candidate_sha256"]:
        raise ValueError("Capture does not bind sealed candidate")
    for name,h in capdoc["files"].items():
        if sha(cap/name)!=h:
            raise ValueError("Captured candidate evidence changed")
    r=read(cap/"recording.contract.json")
    raw=read(cap/"speech-activity.raw.json") if capdoc["detector_admitted"] else None
    native,tracks,duration=a.admit(r,r,raw)
    if r["source"]["content_sha256"]!=cand["audio_sha256"] or r["native_dialogue"]["decoded_duration_s"]!=cand["duration"]:
        raise ValueError("Candidate recording mismatch")
    ledger=decisions(r["utterances"],tracks=tracks,duration=duration,native_rows=native)
    if ledger!=capdoc["decision_ledger"]:
        raise ValueError("Decision reconstruction mismatch")
    spec=read(private/"admission.json")
    mod=read(private/"modality-annotated.json")
    ord_file=private/"ordinary-annotated.json"
    ordinary=read(ord_file) if ord_file.is_file() else []
    assess=ref.assess(r["utterances"],mod,ordinary,seal["same_language"],spec["editorial_regions"])
    matched={uid for row in assess for uid in row["primary"]["reference_ids"]}
    summary=ref.summarize(ledger,assess,ARMS)
    result={"schema":SCHEMA,"source":source,"case_id":case,"cohort_sha256":cohort_sha,
            "capture_sha256":capture_sha,"reference_seal_sha256":c["reference_seal_sha256"],
            "reference_counts":seal["reference_counts"],"same_language":seal["same_language"],
            "assessments":assess,"native_summary":summary,
            "reference_song_cues_without_exact_occurrence_link":[x["id"] for x in mod if x["mode"]=="song" and x["id"] not in matched],
            "reference_dialogue_cues_without_exact_occurrence_link":[x["id"] for x in mod if x["mode"]=="dialogue" and x["id"] not in matched],
            "qualification":"Conditional subtitle-derived witnesses; no automatic promotion, acoustic absence or population claim."}
    out=Path(out)
    out.mkdir(mode=0o700)
    if "selected_render" in capdoc:
        report=read(cap/"render/report.json")
        if (sha(cap/"render/report.json")!=capdoc["selected_render"]["report_sha256"]
                or report["freeze_sha256"]!=capdoc["selected_render"]["freeze_sha256"]):
            raise ValueError("Physical render identity mismatch")
        selected=read(cap/"translated.contract.json")
        a.admit(selected,r,raw)
        s=report["cases"][0]
        sl=decisions(selected["utterances"],tracks=tracks,duration=duration,native_rows=native)
        if sl!=s["decision_ledger"] or s["contract_sha256"]!=sha(cap/"translated.contract.json"):
            raise ValueError("Selected decision/contract mismatch")
        aligned=ref.assess(selected["utterances"],mod,ordinary,seal["same_language"],spec["editorial_regions"])
        labels={"schema":"nemovox-delivery-evaluation/v1","freeze_sha256":report["freeze_sha256"],
                "labels":[{"case_id":case,"occurrence_id":v["occurrence_id"],"contract_sha256":s["contract_sha256"],
                           "label":v["label"],"basis":{"kind":"reference_witness","primary":v["primary"],
                           "clock_stable":v["label_stable"]},"assessor":"reference-derived; Central adjudication required"}
                          for v in aligned]}
        write(out/"selected-labels.json",labels)
        a.score(cap/"render/report.json",out/"selected-labels.json",out/"physical-score.json")
        result["selected"]={"assessments":aligned,"summary":ref.summarize(sl,aligned,ARMS),
                            "structural_return_code":capdoc["selected_render"]["return_code"],
                            "public_retain_match":capdoc["selected_render"]["public_retain_match"],
                            "public_retain_checks":capdoc["selected_render"]["public_retain_checks"]}
        if not seal["same_language"] and lang(spec["modality_track"]["language"])==lang(selected.get("target_language","")):
            # A translated annotation can independently witness delivered
            # English, but cannot establish native source occurrence linkage.
            # This comparison is explicitly diagnostic and not used by a.score.
            projected=[{**row,"source_text":subtitles._select_utterance_display_text(row)}
                       for row in selected["utterances"]
                       if any(str(row.get(k) or "").strip() for k in ("translated_text","english_text"))]
            result["selected"]["translated_reference_alignment_diagnostic"]=ref.assess(
                projected,mod,ordinary,True,[])
            result["selected"]["translated_reference_limit"]="Target lexical witness only; not native acoustic linkage."
    write(out/"score.json",result)


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    i=sub.add_parser("inventory")
    i.add_argument("--root",default=LIBRARY)
    i.add_argument("--limit",type=int,default=120)
    i.add_argument("--output",required=True)
    i=sub.add_parser("inspect")
    i.add_argument("--media",required=True)
    i.add_argument("--audio",type=int,required=True)
    i.add_argument("--track",type=int,action="append",required=True)
    i.add_argument("--output",required=True)
    q=sub.add_parser("survey")
    for k in ("inspection","admission","output"):
        q.add_argument("--"+k,required=True)
    q=sub.add_parser("prepare")
    q.add_argument("--inspection",required=True)
    q.add_argument("--admission",required=True)
    q.add_argument("--output",required=True)
    q.add_argument("--expected-commit",required=True)
    q=sub.add_parser("seal")
    q.add_argument("--case",action="append",required=True)
    q.add_argument("--output",required=True)
    q.add_argument("--expected-commit",required=True)
    q=sub.add_parser("capture")
    for k in ("candidate","native-dir","output","expected-commit"):
        q.add_argument("--"+k,required=True)
    for k in ("activity","selected","config","observations","public-dir"):
        q.add_argument("--"+k)
    q=sub.add_parser("score")
    for k in ("cohort","cohort-sha256","case","capture","capture-sha256","output","expected-commit"):
        q.add_argument("--"+k,required=True)
    args=p.parse_args()
    if args.command=="inventory":
        inventory(args.root,args.limit,args.output)
    elif args.command=="inspect":
        inspect(args.media,args.audio,args.track,args.output)
    elif args.command=="survey":
        survey(args.inspection,args.admission,args.output)
    elif args.command=="prepare":
        prepare(args.inspection,args.admission,args.output,args.expected_commit)
    elif args.command=="seal":
        seal_cohort(args.case,args.output,args.expected_commit)
    elif args.command=="capture":
        capture(args.candidate,args.native_dir,args.activity,args.output,args.expected_commit,args.selected,args.config,args.observations,args.public_dir)
    else:
        score(args.cohort,args.cohort_sha256,args.case,args.capture,args.capture_sha256,args.output,args.expected_commit)


if __name__=="__main__":
    main()

"""Bounded source-only diagnostics on the sealed #73 corpus roster.

No source/destination semantic grades are assigned. The caller projects the
exact owner-private roster's metadata into this explicit narrow input schema.
Protected holdout stays metadata-only; no English reference text is accessed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess

from scripts import reference_qc as qc
from nvidia_transcribe.recording_context import digest

LANG = {"fr":{"fr","fre","fra","french"},"ja":{"ja","jpn","japanese"},
        "zh":{"zh","chi","zho","cmn","zh-cn","zh-hans","zh-hant","mandarin","chinese"}}


def source_diagnostic(text, language):
    counts={"latin":0,"kana":0,"han":0,"letters":0}
    for c in text:
        v=ord(c)
        if c.isalpha():
            counts["letters"]+=1
        if 0x0041<=v<=0x005a or 0x0061<=v<=0x007a or 0x00c0<=v<=0x024f:
            counts["latin"]+=1
        if 0x3040<=v<=0x30ff or 0x31f0<=v<=0x31ff or 0xff66<=v<=0xff9f:
            counts["kana"]+=1
        if 0x3400<=v<=0x4dbf or 0x4e00<=v<=0x9fff or 0xf900<=v<=0xfaff or 0x20000<=v<=0x323af:
            counts["han"]+=1
    supported={"fr":counts["latin"]>0,"ja":counts["kana"]+counts["han"]>0,
               "zh":counts["han"]>0}[language]
    return {"script_counts":counts,"script_status":"compatible_script" if supported else "suspect_wrong_script",
            "spoken_language_verified":False,"source_fidelity_verified":False}


def within_roots(path, roots):
    p=Path(path)
    resolved=p.resolve(strict=True)
    qc.require(p.is_absolute() and p==resolved and any(resolved.is_relative_to(root.resolve(strict=True))
               for root in roots if root.is_dir()),"Media path outside authorized roots")
    return resolved


def inspect(row, ffprobe, ffmpeg, roots=()):
    language=row["language"]
    qc.require(language in LANG and isinstance(row["alias"],str),"Invalid source cohort language/alias")
    if row["split"] != "development":
        return {"alias":row["alias"],"status":"sealed_no_content_access",
                "source_fidelity_verified":False,"spoken_language_verified":False}
    media=within_roots(row["media_path"], roots)
    before=qc._stat(media.stat())
    qc.require(qc.sha_file(media)==row["media_sha256"],"Source media digest mismatch")
    raw=subprocess.run([ffprobe,"-v","error","-nofind_stream_info","-protocol_whitelist","file,pipe",
        "-show_entries","stream=index,codec_type,codec_name:stream_tags=language,title:stream_disposition=forced,comment,hearing_impaired",
        "-of","json",str(media)],capture_output=True,check=True,timeout=30)
    streams=json.loads(raw.stdout)["streams"]
    audio=[s for s in streams if s["index"]==row["audio_index"] and s["codec_type"]=="audio"]
    qc.require(len(audio)==1 and audio[0].get("tags",{}).get("language","").casefold() in LANG[language]
               and not audio[0].get("disposition",{}).get("comment")
               and not qc.INELIGIBLE.search(audio[0].get("tags",{}).get("title","")),
               "Source audio metadata mismatch")
    track=row.get("source_track")
    if track is None:
        qc.require(qc._stat(media.stat())==before,"Media changed")
        return {"alias":row["alias"],"status":"source_subtitle_absent","source_fidelity_verified":False,
                "spoken_language_verified":False,"audio_metadata_matches":True}
    qc.require(track["language"]==language and track["codec"] in qc.TEXT_CODECS
               and track.get("forced") is False and track.get("commentary") is False,
               "Unadmitted source subtitle")
    if track["kind"]=="embedded":
        chosen=[s for s in streams if s["index"]==track["index"] and s["codec_type"]=="subtitle"]
        qc.require(len(chosen)==1,"Source subtitle stream missing")
        s=chosen[0]
        tags=s.get("tags",{})
        qc.require(s["codec_name"]==track["codec"] and tags.get("language","").casefold() in LANG[language]
                   and not s.get("disposition",{}).get("forced") and not s.get("disposition",{}).get("comment")
                   and not qc.INELIGIBLE.search(tags.get("title","")),"Source subtitle metadata mismatch")
        source=media
        mapping="0:"+str(track["index"])
    elif track["kind"]=="sidecar":
        source=within_roots(track["path"], roots)
        qc.require(source.parent in (media.parent,media.parent/"Subs",media.parent/"Subtitles",media.parent/"subtitles")
                   and source.stem.casefold().startswith(media.stem.casefold()+".")
                   and source.stem[len(media.stem)+1:].split(".")[0].casefold() in LANG[language]
                   and not qc.INELIGIBLE.search(source.stem[len(media.stem)+1:])
                   and qc.sha_file(source)==track["sha256"],"Source sidecar binding mismatch")
        mapping="0:s:0"
    else:
        raise ValueError("Invalid source track kind")
    source_before=qc._stat(source.stat())
    out=subprocess.run([ffmpeg,"-nostdin","-v","error","-nofind_stream_info",
        "-codec_whitelist","srt,subrip,ass,ssa,webvtt,mov_text,text","-vn","-an","-dn",
        "-protocol_whitelist","file,pipe","-i",str(source),"-map",mapping,"-c:s","srt","-f","srt","pipe:1"],
        capture_output=True,check=True,timeout=180)
    qc.require(qc._stat(media.stat())==before and qc._stat(source.stat())==source_before
               and len(out.stdout)<=16*1024*1024,"Source media changed or subtitle too large")
    events=qc.parse_srt(out.stdout.decode("utf-8-sig"),sdh=track.get("sdh") is True)
    result=source_diagnostic("\n".join(e["text"] for e in events),language)
    return {"alias":row["alias"],"status":"source_script_checked","language":language,
            "audio_metadata_matches":True,"source_cues":len(events),**result}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest","manifest-sha256","roster","roster-sha256","ffprobe","ffmpeg","output"):
        p.add_argument("--"+arg,required=True)
    p.add_argument("--library-root",action="append",required=True)
    p.add_argument("--admission-projection",required=True)
    p.add_argument("--admission-projection-sha256",required=True)
    a=p.parse_args(argv)
    roots=tuple(Path(r).resolve(strict=True) for r in a.library_root)
    qc.require(all(r.is_dir() for r in roots),"Invalid library root")
    qc.require(qc.sha_file(a.roster)==a.roster_sha256 and qc.sha_file(a.manifest)==a.manifest_sha256,
               "Frozen roster/projection mismatch")
    manifest=qc.read(a.manifest)
    qc.require(manifest["schema"]=="nemovox-corpus-source-check/v1"
               and manifest["roster_sha256"]==a.roster_sha256 and 0<len(manifest["rows"])<=30,
               "Invalid corpus projection")
    rows=manifest["rows"]
    qc.require(len({r["alias"] for r in rows})==len(rows),"Duplicate corpus alias")
    qc.require(all(r["split"] in ("development","prospective_holdout","reserved") for r in rows),
               "Unknown corpus split")
    qc.require(qc.sha_file(a.admission_projection)==a.admission_projection_sha256,
               "Admission projection digest mismatch")
    admitted=qc.read(a.admission_projection)
    allowed={r["alias"]:r for r in admitted["active_candidates_and_reserves_projection"]}
    roster=qc.read(a.roster)
    for row in rows:
        r=allowed[row["alias"]]
        expected="development" if r["target_split"]=="development" and r["slot_role"]=="candidate" else "reserved"
        qc.require(row["language"]==r["language"] and
                   (row["split"]==expected or (expected=="reserved" and row["split"]=="prospective_holdout")),
                   "Source cohort split mismatch")
        entry=roster
        for part in row["roster_entry_path"]:
            qc.require(type(part) in (str,int),"Invalid roster entry path")
            entry=entry[part]
        qc.require(isinstance(entry,dict) and entry.get("alias")==row["alias"] and
                   digest(entry)==row["roster_entry_sha256"],"Roster entry binding mismatch")
    results=[]
    for row in rows:
        try:
            results.append(inspect(row,a.ffprobe,a.ffmpeg,roots))
        except (ValueError,OSError,subprocess.SubprocessError,KeyError,UnicodeError) as exc:
            # Do not expose paths, text or native stderr.
            results.append({"alias":row["alias"],"status":"blocked","failure_type":type(exc).__name__})
    qc.write_new(a.output,{"schema":"nemovox-corpus-source-result/v1","roster_sha256":a.roster_sha256,
        "projection_sha256":a.manifest_sha256,"results":results,
        "counts":dict(Counter(r["status"] for r in results)),
        "qualification":"source_script_only_not_acoustic_fidelity_or_professional_origin"})
    return 0


if __name__=="__main__":
    raise SystemExit(main())

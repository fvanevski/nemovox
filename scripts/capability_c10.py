"""C10: private Plex-derived prospective corpus preparation; no inference."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import unicodedata

from scripts.capability_eval import (canonical,digest,keys,require,hexid,
    private_root,private_file,read_private,write_private,verify_git_source,verify_execution_source,_pairs)

ROOT=Path(__file__).resolve().parents[1]
CONTRACT=ROOT/"docs/capability-evaluation/ISSUE_59_C10_CONTRACT.json"
LANG={"jpn":"ja","ja":"ja","japanese":"ja","chi":"zh","zho":"zh","cmn":"zh","zh":"zh","zh-cn":"zh",
      "zh-hans":"zh","zh-hant":"zh","mandarin":"zh","chinese":"zh","fra":"fr","fre":"fr","fr":"fr",
      "french":"fr","eng":"en","en":"en","english":"en"}
BAD=re.compile(r"\b(forced|signs(?:\s*(?:and|&|\+)\s*songs)?|songs.only|dub(?:bed|titles)?|commentary|karaoke)\b",re.I)
EP=re.compile(r"(?i)(?:^|[ ._\-])s(\d{1,3})e(\d{1,4})(?!\d|[ ._\-]*e\d|-\d)")
SEASON=re.compile(r"(?i)^season\s+\d+$")
TIME=re.compile(r"^(\d{1,3}):([0-5]\d):([0-5]\d)[,.](\d{3})$")
LINE=re.compile(r"^(\d{1,3}:[0-5]\d:[0-5]\d[,.]\d{3})\s+-->\s+(\d{1,3}:[0-5]\d:[0-5]\d[,.]\d{3})(?:\s.*)?$")
SUBTITLE_DECODERS="srt,subrip,ass,ssa,webvtt,mov_text,text"
PROBE_FIELDS=("format=duration:stream=index,codec_type,codec_name,duration:"
              "stream_tags=language,title:stream_disposition=default,forced,hearing_impaired,comment")

def probe_argv(exe,p,level="error"):
    # ffprobe may initialize decoder contexts even without reading frames.
    # No frame/packet analysis or avformat_find_stream_info is requested.
    return [str(exe),"-v",level,"-nofind_stream_info","-protocol_whitelist","file,pipe",
            "-show_entries",PROBE_FIELDS,"-of","json",str(p)]

def extract_argv(exe,p,mapping,level="error"):
    require(re.fullmatch(r"0:(?:[0-9]+|s:0)",mapping) is not None,"subtitle_mapping")
    # Input options, before -i. Do not rely on an output-only map to suppress
    # the earlier stream discovery pass. Restrict decoder implementations
    # separately from the selected text subtitle stream.
    return [str(exe),"-nostdin","-v",level,"-nofind_stream_info",
            "-codec_whitelist",SUBTITLE_DECODERS,"-vn","-an","-dn",
            "-protocol_whitelist","file,pipe","-i",str(p),"-map",mapping,
            "-c:s","srt","-f","srt","pipe:1"]

def media_duration(d):
    def positive(v):
        try:
            n=float(v)
            return n if math.isfinite(n) and n>0 else None
        except (ValueError,TypeError):return None
    raw=positive(d.get("format",{}).get("duration"))
    if raw is not None:return round(raw*1000),"container_duration"
    vals=[positive(x.get("duration")) for x in d.get("streams",[]) if x.get("codec_type") in {"audio","video"}]
    vals=[v for v in vals if v is not None]
    require(bool(vals),"duration_unavailable_without_stream_discovery")
    return round(max(vals)*1000),"av_stream_duration"

def contract():return json.loads(CONTRACT.read_text())
def norm(s):return unicodedata.normalize("NFKC",s).casefold().strip()
def language(s):return LANG.get(norm(str(s or "")))
def bad_label(s):
    return bool(BAD.search(re.sub(r"[_./-]+"," ",str(s))))
def sig(p):
    st=p.stat()
    require(stat.S_ISREG(st.st_mode),"not_regular_media")
    return [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns]
def resolve_file(p,roots):
    p=Path(p)
    require(p.is_absolute(),"absolute_media_path_required")
    q=p.resolve(strict=True)
    require(q==p and any(q.is_relative_to(r) for r in roots) and q.is_file(),"media_path_boundary")
    return q
def sha_file(p):
    before=sig(p);h=hashlib.sha256()
    with p.open("rb") as f:
        while b:=f.read(8*1024*1024):h.update(b)
    require(sig(p)==before,"asset_changed_during_hash")
    return {"sha256":h.hexdigest(),"stat":before}
def verify_sig(p,s):
    require(sig(p)==s,"asset_stat_drift")
def committed_input(path,c):
    # Bind the preserved projection prospectively to the authenticated blocked
    # continuation handback, before resolving any library paths.
    expected=c["continuation"]["input_projection"]
    raw=private_file(path).read_bytes()
    require(len(raw)==expected["bytes"] and hashlib.sha256(raw).hexdigest()==expected["raw_sha256"],
            "preserved_input_raw_identity")
    x=json.loads(raw.decode("utf-8"),object_pairs_hook=_pairs,
                 parse_constant=lambda _:require(False,"nonfinite_json"))
    require(digest(x)==expected["canonical_sha256"],"preserved_input_canonical_identity")
    return x

def config(path,c):
    x=committed_input(path,c)
    keys(x,"schema roots plex_metadata exposure")
    require(x["schema"]=="nemovox-c10-input/v1" and isinstance(x["roots"],list) and 0<len(x["roots"])<=24,"input_roots")
    roots=[]
    for r in x["roots"]:
        keys(r,"path language_hint")
        p=Path(r["path"])
        require(p.is_absolute() and p.resolve(strict=True)==p and p.is_dir() and p!=Path("/")
                and r["language_hint"] in [*c["policy"]["languages"],None],"root_boundary")
        require(not any(p.is_relative_to(q) or q.is_relative_to(p) for q in roots),"overlapping_roots")
        roots.append(p)
    require(isinstance(x["plex_metadata"],list) and len(x["plex_metadata"])<=c["policy"]["max_files"],"plex_metadata")
    for row in x["plex_metadata"]:
        keys(row,"path episode_guid series_guid season episode original_language metadata_basis")
        require(all(isinstance(row[k],str) and 0<len(row[k])<=1024 for k in ("path","episode_guid","series_guid","metadata_basis"))
                and type(row["season"]) is int and row["season"]>=0 and type(row["episode"]) is int and row["episode"]>=0
                and row["original_language"] in [*c["policy"]["languages"],None],"plex_row")
        resolve_file(row["path"],roots)
    require(len({r["path"] for r in x["plex_metadata"]})==len(x["plex_metadata"]),"duplicate_plex_path")
    e=x["exposure"];keys(e,"paths episode_guids series_guids series_names coverage basis")
    for k in ("paths","episode_guids","series_guids","series_names"):
        require(isinstance(e[k],list) and all(isinstance(v,str) for v in e[k]),"exposure_shape")
    require(e["coverage"] in {"partial","unknown","operator_confirmed_review"} and isinstance(e["basis"],str),"exposure_basis")
    return x,roots

def scan(cfg,roots,policy):
    known={r["path"]:r for r in cfg["plex_metadata"]}
    e=cfg["exposure"];excluded_paths=set(e["paths"]);excluded_ep=set(e["episode_guids"])
    excluded_series=set(e["series_guids"]);excluded_names={norm(v) for v in e["series_names"]}
    counts=Counter();rows=[]
    for root,decl in zip(roots,cfg["roots"],strict=True):
        for directory,dirs,names in os.walk(root,followlinks=False):
            dirs[:]=sorted(d for d in dirs if not d.startswith(".") and not (Path(directory)/d).is_symlink()
                           and norm(d) not in {"extras","featurettes","trailers","samples","subtitles"})
            for name in sorted(names):
                if Path(name).suffix.lower() not in policy["formats"]:continue
                counts["files_seen"]+=1
                if counts["files_seen"]>policy["max_files"]:
                    return rows,dict(counts),False
                p=Path(directory)/name
                try:
                    p=resolve_file(p,roots)
                    parts=p.relative_to(root).parts[:-1]
                    show=next((v for v in parts if not SEASON.fullmatch(v)),None)
                    if not show:counts["unresolved_series"]+=1;continue
                    meta=known.get(str(p));m=EP.search(p.stem)
                    if meta:
                        season,episode=meta["season"],meta["episode"]
                        # Avoid multi-episode/stacked material when filename declares it.
                        if re.search(r"(?i)s\d+e\d+(?:[ ._-]*e\d+|-\d+)",p.stem):
                            counts["multi_episode"]+=1;continue
                        series="plex:"+meta["series_guid"]
                        record="plex:"+meta["episode_guid"]
                        basis="plex_metadata_operator_export"
                        hint=meta["original_language"] or decl["language_hint"]
                    elif m:
                        season,episode=map(int,m.groups())
                        series="name:"+norm(show)
                        record=f"{series}/s{season}/e{episode}"
                        basis="filename_provisional"
                        hint=decl["language_hint"]
                    else:counts["unresolved_episode"]+=1;continue
                    if season==0:counts["special_excluded"]+=1;continue
                    if (str(p) in excluded_paths or norm(show) in excluded_names or
                        (meta and (meta["episode_guid"] in excluded_ep or meta["series_guid"] in excluded_series))):
                        counts["known_exposed_excluded"]+=1;continue
                    rows.append({"path":str(p),"series":series,"series_name":norm(show),
                        "record":record,"season":season,"episode":episode,"identity_basis":basis,
                        "hint":hint,"original_language":meta["original_language"] if meta else None,
                        "metadata_basis":meta["metadata_basis"] if meta else None,"stat":sig(p)})
                except (OSError,ValueError):counts["unreadable_or_unsafe"]+=1
    return rows,dict(counts),True

def cmd_json(argv,timeout):
    r=subprocess.run(argv,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=timeout,check=False)
    require(r.returncode==0 and len(r.stdout)<=8*1024*1024,"metadata_probe_failed")
    return json.loads(r.stdout,object_pairs_hook=_pairs)

def track_from(s,policy):
    tags=s.get("tags") or {};disp=s.get("disposition") or {};title=str(tags.get("title",""))
    lang=language(tags.get("language"))
    return {"kind":"embedded","index":int(s["index"]),"codec":s.get("codec_name"),
        "language":lang,"title":title,"default":bool(disp.get("default")),
        "forced":bool(disp.get("forced")),"sdh":bool(disp.get("hearing_impaired")) or bool(re.search(r"\b(sdh|hi)\b",title,re.I)),
        "excluded":bool(disp.get("forced") or disp.get("comment") or bad_label(title)),
        "text":s.get("codec_name") in policy["text_codecs"],"provenance":"UNKNOWN"}

def sidecars(p,policy):
    # Plex basename.language[.forced|.sdh] convention; unknown suffixes not guessed.
    result=[]
    for directory in (p.parent,p.parent/"subtitles",p.parent/"Subs",p.parent/"Subtitles"):
        if not directory.is_dir() or directory.is_symlink():continue
        for q in sorted(directory.iterdir()):
            if q.suffix.lower() not in policy["sidecar_formats"] or not q.is_file() or q.is_symlink():continue
            if not q.stem.casefold().startswith(p.stem.casefold()+"."):continue
            suffix=q.stem[len(p.stem)+1:].split(".");lang=language(suffix[0])
            if not lang:continue
            flags=" ".join(suffix[1:])
            result.append({"kind":"sidecar","path":str(q),"codec":q.suffix.lower(),"language":lang,
                "title":flags,"default":False,"forced":"forced" in norm(flags).split(),"sdh":bool(re.search(r"\b(sdh|hi)\b",flags,re.I)),
                "excluded":bad_label(flags),"text":True,"provenance":"UNKNOWN","stat":sig(q)})
    return result

def choose_track(tracks,lang):
    eligible=[t for t in tracks if t["language"]==lang and t["text"] and not t["excluded"]]
    if not eligible:return None
    # Rank transport convenience, not semantic quality or professional provenance.
    return sorted(eligible,key=lambda t:(t["sdh"],not t["default"],t["kind"]!="embedded",digest(t)))[0]

def classify(row,streams,duration,policy,external):
    audio=[track_from(s,policy) for s in streams if s.get("codec_type")=="audio"]
    subs=[track_from(s,policy) for s in streams if s.get("codec_type")=="subtitle"]+external
    audio=[t for t in audio if t["language"] in policy["languages"] and not t["excluded"]]
    langs={t["language"] for t in audio}
    # A root hint is not original-language proof; ambiguous multi-language
    # streams without an original-language metadata assertion stay unresolved.
    lang=row["original_language"] or (next(iter(langs)) if len(langs)==1 else None)
    if lang not in langs:return None,"original_language_unresolved"
    if row["hint"] is not None and row["hint"]!=lang:return None,"language_hint_conflict"
    en=choose_track(subs,"en");src=choose_track(subs,lang)
    if not en:return None,"no_eligible_english_text"
    if not policy["minimum_duration_ms"]<=duration<=policy["maximum_duration_ms"]:return None,"duration_outside_scope"
    aa=sorted([t for t in audio if t["language"]==lang],key=lambda t:(not t["default"],t["index"]))[0]
    return {**row,"language":lang,"duration_ms":duration,"audio":aa,"source_track":src,"english_track":en,
        "tracks":subs,"tier":"dual_text" if src else "english_only",
        "original_language_status":"metadata_assertion" if row["original_language"] else "single_supported_audio_language_inference"},None

def probe(row,policy,ffprobe):
    p=Path(row["path"]);verify_sig(p,row["stat"])
    d=cmd_json(probe_argv(ffprobe,p),30)
    try:duration,basis=media_duration(d)
    except ValueError:
        verify_sig(p,row["stat"]);return None,"duration_unavailable_without_stream_discovery"
    result,reason=classify(row,d.get("streams",[]),duration,policy,sidecars(p,policy))
    if result is not None:result["duration_basis"]=basis
    verify_sig(p,row["stat"]);return result,reason

def inventory(cfg,roots,policy,ffprobe,budget):
    rows,counts,complete=scan(cfg,roots,policy);c=Counter(counts)
    buckets={l:[] for l in [*policy["languages"],None]}
    for r in rows:buckets[r["hint"]].append(r)
    for v in buckets.values():v.sort(key=lambda r:digest([policy["seed"],r["record"],r["path"]]))
    # Round robin by language hint, so a large anime library cannot consume all
    # the probe budget before French/Mandarin paths are considered.
    queue=[]
    for i in range(max((len(v) for v in buckets.values()),default=0)):
        for l in buckets:
            if i<len(buckets[l]):queue.append(buckets[l][i])
    candidates=[]
    for r in queue[:budget]:
        c["probe_attempted"]+=1
        try:
            v,reason=probe(r,policy,ffprobe)
            if v:
                candidates.append(v);c["eligible_"+v["language"]+"_"+v["tier"]]+=1
                c["eligible_duration_"+v["duration_basis"]]+=1
            else:c[reason]+=1
        except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError):c["probe_failed"]+=1
    return {"schema":"nemovox-c10-inventory/v1","input_sha256":digest(cfg),"policy_sha256":digest(policy),
        "scan_complete":complete,"probe_complete":len(queue)<=budget,"discovered":len(queue),"counts":dict(c),
        "exposure_coverage":cfg["exposure"]["coverage"],"candidates":candidates}

def recording_alias(r):
    return (r["series_name"],r["season"],r["episode"])

def rank_candidate(r,policy):
    return (r["tier"]!="dual_text",r["identity_basis"]!="plex_metadata_operator_export",
            digest([policy["seed"],r["record"],r["path"]]))

def deduplicate(rows,policy):
    # Deduplicate both Plex identities and filesystem aliases before selection.
    unique=[];seen=set();aliases=set();inodes=set()
    for r in sorted(rows,key=lambda r:rank_candidate(r,policy)):
        alias=recording_alias(r);ino=tuple(r["stat"][:2])
        if r["record"] in seen or alias in aliases or ino in inodes:continue
        seen.add(r["record"]);aliases.add(alias);inodes.add(ino);unique.append(r)
    return unique

def select_candidates(rows,policy):
    unique=deduplicate(rows,policy)
    chosen=[];n=policy["target_per_split"]
    for l in policy["languages"]:
        pool=[r for r in unique if r["language"]==l]
        splits={"validation":[],"holdout":[]}
        for _ in range(n):
            for split in splits:
                other="holdout" if split=="validation" else "validation"
                if not pool:break
                cross={r["series_name"] for r in splits[other]}
                own={r["series_name"] for r in splits[split]}
                # Dual text is primary for MT isolation. Within that tier
                # prefer separate series and diversity within the split.
                r=min(pool,key=lambda r:(r["tier"]!="dual_text",r["series_name"] in cross,r["series_name"] in own,rank_candidate(r,policy)))
                pool.remove(r);splits[split].append(r)
        for split,rs in splits.items():
            chosen.extend((split,r) for r in rs)
    return chosen

def windows(duration,policy):
    count=policy["windows_per_parent"];w=policy["window_ms"];ctx=policy["context_ms"]
    lo=max(ctx,round(duration*.08));hi=min(duration-ctx-w,round(duration*.92)-w)
    require(hi>=lo and (count==1 or (hi-lo)//(count-1)>=w+2*ctx),"window_geometry")
    return [{"start_ms":lo+(hi-lo)*i//max(1,count-1),"end_ms":lo+(hi-lo)*i//max(1,count-1)+w,
             "context_ms":ctx} for i in range(count)]

def freeze(inv,cfg,roots,policy):
    require(inv["input_sha256"]==digest(cfg) and inv["policy_sha256"]==digest(policy),"inventory_binding")
    chosen=select_candidates(inv["candidates"],policy);parents=[];skipped=Counter();media=set();sidecars_seen=set()
    reserved={r["path"] for _,r in chosen}
    reserve=[r for r in deduplicate(inv["candidates"],policy) if r["path"] not in reserved]
    queue=list(chosen);replacements=0
    def replace_before_seal(split,r):
        nonlocal replacements
        pool=[x for x in reserve if x["language"]==r["language"]]
        if not pool or replacements>=policy["max_prefreeze_replacements"]:return
        cross={x["series_name"] for x in parents if x["split"]!=split and x["language"]==r["language"]}
        cross.update(x["series_name"] for s,x in queue if s!=split and x["language"]==r["language"])
        own={x["series_name"] for x in parents if x["split"]==split and x["language"]==r["language"]}
        own.update(x["series_name"] for s,x in queue if s==split and x["language"]==r["language"])
        v=min(pool,key=lambda x:(x["tier"]!="dual_text",x["series_name"] in cross,x["series_name"] in own,rank_candidate(x,policy)))
        reserve.remove(v);queue.append((split,v));replacements+=1
    while queue:
        split,r=queue.pop(0)
        try:
            p=resolve_file(r["path"],roots);verify_sig(p,r["stat"]);m=sha_file(p)
            require(m["stat"]==r["stat"],"media_drift")
            if m["sha256"] in media:
                skipped["duplicate_media_bytes"]+=1;replace_before_seal(split,r);continue
            tracks={}
            for role in ("source_track","english_track"):
                t=r[role]
                if t is None:tracks[role]=None;continue
                if t["kind"]=="sidecar":
                    q=resolve_file(t["path"],roots);verify_sig(q,t["stat"])
                    asset=sha_file(q);require(asset["stat"]==t["stat"],"sidecar_drift")
                    if asset["sha256"] in sidecars_seen:raise ValueError("duplicate_selected_sidecar")
                    tracks[role]={**t,"asset":asset}
                else:tracks[role]={**t,"asset":{"sha256":m["sha256"],"stream_index":t["index"]}}
            ws=windows(r["duration_ms"],policy)
            parent={k:r[k] for k in ("path","series","series_name","record","season","episode","identity_basis",
                    "language","original_language_status","metadata_basis","duration_ms","duration_basis","audio","tier")}
            parent.update(split=split,media=m,recording_identity_sha256=digest(["provisional_recording",r["record"]]),
                windows=ws,**tracks,exposure_clearance="NOT_ESTABLISHED",
                reference_provenance="UNKNOWN",hosted_processing="NOT_AUTHORIZED")
            media.add(m["sha256"])
            sidecars_seen.update(t["asset"]["sha256"] for t in tracks.values() if t and t["kind"]=="sidecar")
            parents.append(parent)
        except (OSError,ValueError,KeyError):
            skipped["selected_parent_unavailable_or_conflicting"]+=1
            replace_before_seal(split,r)
    # No replacement after commitment; all failures and missing strata remain visible.
    skipped["prefreeze_replacements"]=replacements
    return {"schema":"nemovox-c10-parent-window-roster/v1","inventory_sha256":digest(inv),
        "policy_sha256":digest(policy),"parents":parents,"selection_failures":dict(skipped),
        "exposure_coverage":inv["exposure_coverage"],"specimen_commitment":"NOT_ESTABLISHED",
        "qualification":False,"hosted_processing":"NOT_AUTHORIZED"}

def roster_summary(roster,policy):
    groups={}
    for l in policy["languages"]:
        sub={s:[p for p in roster["parents"] if p["language"]==l and p["split"]==s] for s in ("validation","holdout")}
        groups[l]={s:{"parents":len(v),"dual_text":sum(x["tier"]=="dual_text" for x in v),
            "windows":sum(len(x["windows"]) for x in v),"identity_bases":dict(Counter(x["identity_basis"] for x in v)),
            "series":len({x["series_name"] for x in v})} for s,v in sub.items()}
        groups[l]["cross_split_series_overlap"]=len({p["series_name"] for p in sub["validation"]}&{p["series_name"] for p in sub["holdout"]})
    return {"roster_sha256":digest(roster),"validation_parent_window_sha256":digest([p for p in roster["parents"] if p["split"]=="validation"]),
        "holdout_parent_window_sha256":digest([p for p in roster["parents"] if p["split"]=="holdout"]),
        "groups":groups,"selection_failures":roster["selection_failures"],"exposure_coverage":roster["exposure_coverage"],
        "provenance":"UNKNOWN_UNTIL_DOCUMENTED","holdout_semantic_content_opened":False,
        "specimen_commitment":"NOT_ESTABLISHED","qualification":False,"hosted_processing":"NOT_AUTHORIZED"}

def millis(s):
    m=TIME.fullmatch(s);require(m is not None,"subtitle_timestamp")
    h,mi,sec,ms=map(int,m.groups());return ((h*60+mi)*60+sec)*1000+ms

def parse_srt(raw):
    text=raw.decode("utf-8-sig",errors="strict").replace("\r\n","\n").replace("\r","\n").strip()
    require(bool(text) and len(raw)<=16*1024*1024,"subtitle_size")
    cues=[]
    for block in re.split(r"\n[ \t]*\n",text):
        ls=block.splitlines()
        require(len(ls)>=3 and ls[0].strip().isdigit(),"srt_index")
        m=LINE.fullmatch(ls[1].strip());require(m is not None,"srt_timing")
        a,b=map(millis,m.groups());body="\n".join(ls[2:]).strip()
        require(0<=a<b and bool(body),"srt_cue")
        cues.append({"start_ms":a,"end_ms":b,"text":body})
    return sorted(cues,key=lambda x:(x["start_ms"],x["end_ms"],x["text"]))

def extract(parent,track,roots,ffmpeg):
    require(parent["split"]=="validation","holdout_extraction_forbidden")
    p=resolve_file(parent["path"],roots);verify_sig(p,parent["media"]["stat"])
    if track["kind"]=="embedded":
        require(track["asset"]=={"sha256":parent["media"]["sha256"],"stream_index":track["index"]},"embedded_track_binding")
        source=p;mapping="0:"+str(track["index"]);identity=parent["media"]["stat"]
    else:
        source=resolve_file(track["path"],roots);mapping="0:s:0";identity=track["asset"]["stat"]
    verify_sig(source,identity)
    require(track["text"] and not track["excluded"],"ineligible_subtitle_track")
    r=subprocess.run(extract_argv(ffmpeg,source,mapping),capture_output=True,timeout=180,check=False)
    require(r.returncode==0,"subtitle_extract_failed")
    verify_sig(source,identity);verify_sig(p,parent["media"]["stat"])
    return parse_srt(r.stdout)

def overlap(c,w,context=0):
    return c["start_ms"]<w["end_ms"]+context and c["end_ms"]>w["start_ms"]-context

def project_windows(cues,ws):
    return [{"window":w,"core":[i for i,c in enumerate(cues) if overlap(c,w)],
        "context":[i for i,c in enumerate(cues) if overlap(c,w,w["context_ms"])]} for w in ws]

def temporal_overlap_counts(a,b):
    """Count cues overlapping at least one cue in the other track, not alignments."""
    def covered(left,right):
        j=0;furthest=-1;n=0
        for cue in sorted(left,key=lambda x:x["start_ms"]):
            # A long previous cue can still overlap the current cue. Use a
            # bounded forward scan of start times and maximum end seen.
            while j<len(right) and right[j]["start_ms"]<cue["start_ms"]:
                furthest=max(furthest,right[j]["end_ms"]);j+=1
            n+=int(furthest>cue["start_ms"] or
                   (j<len(right) and right[j]["start_ms"]<cue["end_ms"] and right[j]["end_ms"]>cue["start_ms"]))
        return n
    a=sorted(a,key=lambda x:x["start_ms"]);b=sorted(b,key=lambda x:x["start_ms"])
    return {"source_cues_with_temporal_overlap":covered(a,b),"english_cues_with_temporal_overlap":covered(b,a)}

def provenance_template(roster):
    return {"schema":"nemovox-c10-provenance-observations/v1","roster_sha256":digest(roster),
        "rows":[{"parent":digest(p),"role":role,"track_sha256":digest(p[role]),"origin":"unknown","basis":None}
                for p in roster["parents"] for role in ("source_track","english_track") if p[role] is not None]}

def provenance_summary(roster,doc):
    keys(doc,"schema roster_sha256 rows")
    expected=provenance_template(roster)
    require(doc["schema"]==expected["schema"] and doc["roster_sha256"]==expected["roster_sha256"]
            and isinstance(doc["rows"],list),"provenance_roster_binding")
    lookup={(x["parent"],x["role"]):x for x in expected["rows"]}
    parents={digest(p):p for p in roster["parents"]};seen=set();groups={}
    for x in doc["rows"]:
        keys(x,"parent role track_sha256 origin basis")
        k=(x["parent"],x["role"])
        require(k in lookup and k not in seen and x["track_sha256"]==lookup[k]["track_sha256"],"provenance_track_binding")
        require(x["origin"] in {"unknown","professional_claim_documented","fan_claim_documented","dub_or_ineligible_documented"},"provenance_origin")
        if x["origin"]=="unknown":require(x["basis"] is None,"unknown_provenance_basis")
        else:require(isinstance(x["basis"],str) and 20<=len(x["basis"].strip())<=4000,"provenance_basis_required")
        seen.add(k)
    # Missing observations explicitly remain unknown, never inferred official.
    rows={(x["parent"],x["role"]):x for x in doc["rows"]}
    for k,v in lookup.items():
        p=parents[k[0]]
        counts=groups.setdefault(p["language"],{}).setdefault(p["split"],{}).setdefault(k[1],Counter())
        counts[rows.get(k,v)["origin"]]+=1
    return {"roster_sha256":digest(roster),"provenance_observations_sha256":digest(doc),"groups":groups,
            "authority":"DOCUMENTED_ORIGIN_CLAIMS_NOT_AUTHENTICATED_SEMANTIC_TRUTH",
            "qualification":False,"hosted_processing":"NOT_AUTHORIZED"}

def validation_extract(roster,roots,ffmpeg,root):
    require(roster["schema"]=="nemovox-c10-parent-window-roster/v1","roster_schema")
    d=root/"validation-private";d.mkdir(mode=0o700)
    summary=[]
    for p in roster["parents"]:
        if p["split"]!="validation":continue
        tag=digest(p)[:24];folder=d/tag;folder.mkdir(mode=0o700)
        # Persist separate source/reference objects; no target-bearing generation input.
        report={"language":p["language"],"tier":p["tier"],"windows":len(p["windows"]),"status":"blocked"}
        try:
            en=extract(p,p["english_track"],roots,ffmpeg)
            src=extract(p,p["source_track"],roots,ffmpeg) if p["source_track"] else []
            s=project_windows(src,p["windows"]);e=project_windows(en,p["windows"])
            source={"cues":src,"windows":s};reference={"cues":en,"windows":e}
            write_private(folder/"source-private.json",source)
            write_private(folder/"reference-private.json",reference)
            report.update(status="extracted",source_cues=len(src),english_cues=len(en),
                source_windows=sum(bool(w["core"]) for w in s),english_windows=sum(bool(w["core"]) for w in e),
                both_windows=sum(bool(a["core"] and b["core"]) for a,b in zip(s,e,strict=True)),
                source_only_windows=sum(bool(a["core"] and not b["core"]) for a,b in zip(s,e,strict=True)),
                english_only_windows=sum(bool(b["core"] and not a["core"]) for a,b in zip(s,e,strict=True)),
                neither_windows=sum(not a["core"] and not b["core"] for a,b in zip(s,e,strict=True)),
                source_cross_boundary_cues=sum(c["start_ms"]<w["start_ms"] or c["end_ms"]>w["end_ms"]
                    for w in p["windows"] for c in src if overlap(c,w)),
                **temporal_overlap_counts(src,en),
                source_outside_media=sum(c["end_ms"]>p["duration_ms"]+1000 for c in src),
                english_outside_media=sum(c["end_ms"]>p["duration_ms"]+1000 for c in en),
                private_source_sha256=digest(source),private_reference_sha256=digest(reference))
        except (OSError,ValueError,KeyError,subprocess.SubprocessError,UnicodeError):
            report["status"]="extraction_failed"
        summary.append(report)
    # Avoid per-parent content-derived digests in exported projection.
    totals={}
    for lang in ("ja","zh","fr"):
        rows=[r for r in summary if r["language"]==lang];counts=Counter()
        for r in rows:
            counts[r["status"]]+=1
            for k,v in r.items():
                if type(v) is int:counts[k]+=v
        totals[lang]=dict(counts)
    write_private(d/"private-index.json",summary)
    return {"roster_sha256":digest(roster),"private_extraction_commitment":digest(summary),
        "totals":totals,"holdout_extraction_attempted":False,"timing_overlap_is_not_semantic_alignment":True,
        "source_authority":"NOT_ESTABLISHED","qualification":False}

def tool_identity(a,c):
    identities={}
    for k in ("ffprobe","ffmpeg"):
        spec=c["continuation"]["media_tools"][k];exe=Path(getattr(a,k)).resolve(strict=True)
        require(str(exe)==spec["path"],"native_media_tool_path:"+k)
        actual=sha_file(exe)
        require(actual["sha256"]==spec["sha256"],"native_media_tool_hash:"+k)
        version=subprocess.check_output([str(exe),"-version"],text=True,timeout=15).splitlines()[0]
        require("g"+c["continuation"]["source_revision"][:10] in version,"native_media_tool_version:"+k)
        identities[k]={"path":str(exe),"sha256":actual["sha256"],"version":version}
    libs={}
    for name,expected in c["continuation"]["libraries"].items():
        q=Path(name).resolve(strict=True);actual=sha_file(q)
        require(actual["sha256"]==expected,"media_library_hash")
        libs[name]={"resolved":str(q),"sha256":actual["sha256"]}
    return {"executables":identities,"libraries":libs}

def preflight_tools(root,tools,code,release_sha):
    """Public synthetic conformance only; never accepts a library path."""
    d=root/"synthetic-tool-preflight";d.mkdir(mode=0o700)
    probe=tools["executables"]["ffprobe"]["path"];ffmpeg=tools["executables"]["ffmpeg"]["path"]
    side=d/"synthetic.en.srt"
    fd=os.open(side,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,"wb") as f:f.write(b"1\n00:00:00,000 --> 00:00:01,000\nSynthetic only\n")
    def run(argv,name,expected=True):
        r=subprocess.run(argv,capture_output=True,timeout=60,check=False)
        # Only synthetic commands and logs are stored. No library data.
        write_private(d/(name+".json"),{"argv":argv,"exit":r.returncode,
            "stdout":r.stdout.decode("utf-8",errors="replace"),"stderr":r.stderr.decode("utf-8",errors="replace")})
        require((r.returncode==0)==expected,"synthetic_command_disposition:"+name)
        return r
    def assert_no_discovery(r):
        require(b"Before avformat_find_stream_info" not in r.stderr and b"After avformat_find_stream_info" not in r.stderr,
                "synthetic_stream_discovery_observed")
    results={}
    for ext,ac,sc in (("mkv","pcm_s16le","srt"),("mp4","aac","mov_text")):
        media=d/("synthetic."+ext)
        run([ffmpeg,"-nostdin","-v","error","-f","lavfi","-i","color=size=64x64:duration=2:rate=5",
             "-f","lavfi","-i","anullsrc=r=8000:cl=mono","-i",str(side),"-t","2",
             "-map","0:v","-map","1:a","-map","2:s","-c:v","mpeg4","-c:a",ac,"-c:s",sc,
             "-metadata:s:a:0","language=jpn","-metadata:s:s:0","language=eng",str(media)],"create-"+ext)
        pr=run(probe_argv(probe,media,"debug"),"probe-"+ext);assert_no_discovery(pr)
        doc=json.loads(pr.stdout,object_pairs_hook=_pairs);dur,basis=media_duration(doc)
        streams=doc["streams"]
        require(1900<=dur<=2200 and [x["codec_type"] for x in streams]==["video","audio","subtitle"]
                and language(streams[1].get("tags",{}).get("language"))=="ja"
                and language(streams[2].get("tags",{}).get("language"))=="en","synthetic_metadata")
        idx=streams[2]["index"]
        ex=run(extract_argv(ffmpeg,media,"0:"+str(idx),"debug"),"extract-"+ext);assert_no_discovery(ex)
        require([x["text"] for x in parse_srt(ex.stdout)]==["Synthetic only"],"synthetic_subtitle")
        for i in (0,1):
            neg=run(extract_argv(ffmpeg,media,"0:"+str(streams[i]["index"]),"debug"),f"reject-{ext}-{i}",False)
            assert_no_discovery(neg)
        results[ext]={"duration_ms":dur,"duration_basis":basis,"subtitle_exact":True,"av_maps_rejected":True}
    ex=run(extract_argv(ffmpeg,side,"0:s:0","debug"),"extract-sidecar");assert_no_discovery(ex)
    require([x["text"] for x in parse_srt(ex.stdout)]==["Synthetic only"],"synthetic_sidecar")
    return {"schema":"nemovox-c10-media-preflight/v1","code_sha":code,"release_sha256":release_sha,
        "tools":tools,"results":results,"sidecar_exact":True,"synthetic_only":True,
        "no_stream_discovery_markers_observed":True,"passed":True,
        "limitation":"synthetic behavior and exact command guards; local source-path inspection required, not proof of absence of all decoder initialization"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["preflight","inventory","freeze","extract-validation","summarize-provenance"])
    for k in ("root","inputs","release","prior-archive","prior-c10-archive","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--release-sha",required=True)
    p.add_argument("--ffprobe",default="/usr/bin/ffprobe");p.add_argument("--ffmpeg",default="/usr/bin/ffmpeg")
    p.add_argument("--probe-budget",type=int)
    p.add_argument("--roster-sha");p.add_argument("--provenance",type=Path)
    p.add_argument("--confirm-local-reference-processing",action="store_true")
    a=p.parse_args();c=contract();policy=c["policy"];root=private_root(a.root)
    code=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    verify_git_source(ROOT,code,[Path(__file__).absolute(),CONTRACT]);verify_execution_source({"code_sha":code},{})
    rel=read_private(a.release)
    require(rel=={"schema":"nemovox-issue59-c10-release/v1","code_sha":code,"contract_sha256":digest(c),
        "prior_head":c["prior_head"]} and digest(rel)==a.release_sha,"release_binding")
    prior=private_file(a.prior_archive);raw=prior.read_bytes()
    require(len(raw)==c["prior_archive"]["bytes"] and hashlib.sha256(raw).hexdigest()==c["prior_archive"]["sha256"],"prior_archive_binding")
    prior10=private_file(a.prior_c10_archive);raw10=prior10.read_bytes()
    require(len(raw10)==c["continuation"]["archive"]["bytes"]
            and hashlib.sha256(raw10).hexdigest()==c["continuation"]["archive"]["sha256"],"prior_c10_archive_binding")
    cfg,roots=config(a.inputs,c)
    require(not any(root.is_relative_to(r) or r.is_relative_to(root) for r in roots),"scratch_media_separation")
    out=Path(a.output).absolute();private_root(out.parent)
    require(not any(out.is_relative_to(r) for r in roots),"output_media_separation")
    tools=tool_identity(a,c)
    proof=root/"media-preflight.json"
    if a.action=="preflight":
        require(a.roster_sha is None and not a.confirm_local_reference_processing and a.provenance is None,"preflight_only")
        report=preflight_tools(root,tools,code,a.release_sha)
        write_private(proof,report);write_private(a.output,report);return 0
    report=read_private(proof)
    require(report["schema"]=="nemovox-c10-media-preflight/v1" and report["code_sha"]==code
            and report["release_sha256"]==a.release_sha and report["tools"]==tools
            and report["passed"] is True,"native_media_preflight_required")
    if a.action=="inventory":
        require(a.roster_sha is None and not a.confirm_local_reference_processing,"inventory_only")
        budget=a.probe_budget if a.probe_budget is not None else policy["default_probe"]
        require(1<=budget<=policy["max_probe"],"probe_budget")
        exe=Path(a.ffprobe).resolve(strict=True);require(exe.is_file(),"ffprobe")
        inv=inventory(cfg,roots,policy,str(exe),budget)
        inv.update(code_sha=code,release_sha256=a.release_sha,ffprobe_sha256=tools["executables"]["ffprobe"]["sha256"],
                   media_preflight_sha256=digest(report),probe_budget=budget)
        write_private(root/"inventory-private.json",inv)
        write_private(a.output,{k:v for k,v in inv.items() if k!="candidates"}|{"inventory_sha256":digest(inv)})
    elif a.action=="freeze":
        require(a.roster_sha is None and not a.confirm_local_reference_processing,"freeze_only")
        inv=read_private(root/"inventory-private.json")
        require(inv["code_sha"]==code and inv["release_sha256"]==a.release_sha
                and inv["media_preflight_sha256"]==digest(report),"inventory_release")
        roster=freeze(inv,cfg,roots,policy)
        roster.update(code_sha=code,release_sha256=a.release_sha)
        write_private(root/"roster-private.json",roster)
        write_private(root/"provenance-template-private.json",provenance_template(roster))
        write_private(a.output,roster_summary(roster,policy))
    else:
        require(hexid(a.roster_sha),"roster_commitment_required")
        inv=read_private(root/"inventory-private.json");roster=read_private(root/"roster-private.json")
        require(digest(roster)==a.roster_sha and roster["inventory_sha256"]==digest(inv)
                and inv["input_sha256"]==digest(cfg) and inv["media_preflight_sha256"]==digest(report) and roster["code_sha"]==code
                and roster["release_sha256"]==a.release_sha,"roster_drift")
        if a.action=="summarize-provenance":
            require(not a.confirm_local_reference_processing,"provenance_only")
            doc=read_private(a.provenance or root/"provenance-template-private.json")
            write_private(a.output,provenance_summary(roster,doc))
        else:
            require(a.confirm_local_reference_processing and a.provenance is None,"local_reference_processing_admission")
            exe=Path(a.ffmpeg).resolve(strict=True);require(exe.is_file(),"ffmpeg")
            report=validation_extract(roster,roots,str(exe),root)
            report["ffmpeg_sha256"]=sha_file(exe)["sha256"]
            write_private(a.output,report)
    return 0

if __name__=="__main__":
    raise SystemExit(main())

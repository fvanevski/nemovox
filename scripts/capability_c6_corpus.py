"""C6 private MSLT registry and prospective roster, no natural model inference.

A data-only mapping is supplied by the local custodian from actual publisher
documentation. No guessed session grouping, no test text/audio reads.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path,PurePosixPath
import re
import zipfile
from scripts.capability_eval import require,digest,private_root,read_private,write_private,keys
from scripts.capability_adapters import file_sha
from scripts.capability_c4_corpus import catalog

ASSETS={
 "1.0":(2138729988,"ecad9990539279ecfe6a79ce0507c3d1d5fbb09f1761f1cd090802c1487d514d"),
 "1.1":(1907614298,"287331441ecb8ac049af8a98d371910e873cac42fadf04179b86762de3351f9a")}
LANGS={"1.0":{"fr"},"1.1":{"ja","zh"}}
SEED="nemovox-issue59-mslt-prospective-v1"
DOC_LIMIT=4*2**20
TEXT_LIMIT=128*1024

def authenticated(root,version):
    p=Path(root)/version/"MSLT_Corpus.zip"
    size,sha=ASSETS[version]
    require(p.resolve()==p and p.is_file() and p.stat().st_size==size
            and file_sha(p)==sha,"mslt_archive_drift")
    catalog(p,version)
    return p

def doc_member(i):
    n=PurePosixPath(i.filename)
    # Auxiliary documentation only; do not treat arbitrary natural .txt
    # members or split-specific files as documentation.
    if i.is_dir() or any(re.search(r"(?:^|[^a-z])(dev|test)(?:[^a-z]|$)",p,re.I) for p in n.parts):
        return False
    if len(n.parts)>3 or n.suffix.lower() not in {".txt",".pdf",".md"}:
        return False
    stem=n.stem.lower()
    named=bool(re.match(r"^(readme|license|licence|documentation|description)(?:$|[._ -])",stem))
    paper=n.suffix.lower()==".pdf" and "corpus" in stem
    return (named or paper) and i.file_size<=DOC_LIMIT

def structure(z):
    counts=Counter()
    # Names stay private. Full extension and numeric layer counts; no lexical
    # path values in aggregate. Custodian can inspect docs/private name samples.
    for i in z.infolist():
        if i.is_dir():continue
        n=PurePosixPath(i.filename)
        ext=n.suffix.lower()
        ext=ext if re.fullmatch(r"\.[a-z0-9]{1,12}",ext) else "other"
        layer=re.search(r"(?:^|[._-])(T[0-3])(?:[._-]|$)",n.name,re.I)
        counts[(len(n.parts),ext,layer.group(1).upper() if layer else "unknown")]+=1
    return [{"depth":d,"extension":e,"layer_hint":l,"count":n} for (d,e,l),n in sorted(counts.items())]

def discover(path,root,version):
    with zipfile.ZipFile(path) as z:
        docs=[]
        for i in z.infolist():
            if doc_member(i):
                data=z.read(i)
                h=hashlib.sha256(data).hexdigest()
                # Only documented auxiliary text/PDF, never natural T layers.
                name="doc-"+h+PurePosixPath(i.filename).suffix.lower()
                out=root/name
                if not out.exists():
                    import os
                    fd=os.open(out,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
                    with os.fdopen(fd,"wb") as f:f.write(data)
                require(file_sha(out)==h,"documentation_drift")
                docs.append({"member":i.filename,"sha256":h,"local_name":name})
        shapes=structure(z)
        # Bounded private path examples, no file contents. One sample per
        # structural signature, deterministic sorted archive names.
        sample={}
        for n in sorted(z.namelist()):
            if n.endswith("/"):continue
            q=PurePosixPath(n)
            layer=re.search(r"(?:^|[._-])(T[0-3])(?:[._-]|$)",q.name,re.I)
            key=(len(q.parts),q.suffix.lower(),layer.group(1).upper() if layer else "unknown")
            if key not in sample and len(sample)<80:sample[key]=n
        write_private(root/("discovery-"+version+".json"),
                      {"version":version,"docs":docs,"private_path_examples":list(sample.values()),
                       "structure":shapes})
        return {"version":version,"documentation_sha256s":sorted({d["sha256"] for d in docs}),
                "structure":shapes,"test_content_read":False}

def mapping_contract(m,version,docs):
    keys(m,"version authority_sha256 authority_note t0_regex suffixes split_values language_values pair_scope")
    require(m["version"]==version and m["authority_sha256"] in docs
            and isinstance(m["authority_note"],str) and 0<len(m["authority_note"])<=2000,
            "mapping_document_authority")
    require(m["pair_scope"] in {"publisher_global_within_release","unverified"},"mapping_pair_scope")
    require(isinstance(m["t0_regex"],str) and len(m["t0_regex"])<=600,"mapping_regex_bound")
    pattern=re.compile(m["t0_regex"])
    groups=set(pattern.groupindex)
    require({"stem","lang","split"}<=groups<={"stem","lang","split","session","pair","speaker","turn"},
            "mapping_identity_groups")
    if m["pair_scope"]=="publisher_global_within_release":
        require(groups=={"stem","lang","split","session","pair","speaker","turn"},
                "mapping_full_identity_required")
    require(set(m["suffixes"])=={"T1","T2","T3"} and all(
        isinstance(v,str) and len(v)<=80 and "/" not in v and "\\" not in v and ".." not in v
        and v.startswith(".") for v in m["suffixes"].values()),"mapping_suffixes")
    require(bool(m["split_values"]) and set(m["split_values"].values())<={"dev","test"}
            and bool(m["language_values"]) and set(m["language_values"].values())<=LANGS[version],
            "mapping_scope")
    return pattern

def registry(z,m,version,docs):
    pattern=mapping_contract(m,version,docs)
    names=set(z.namelist())
    rows=[]
    gaps=Counter()
    keys_seen=set()
    for n in sorted(names):
        if not n.lower().endswith(".wav"):continue
        match=pattern.fullmatch(n)
        if not match:
            gaps["unmapped_wav"]+=1
            continue
        g=match.groupdict()
        if not all(g.get(k) for k in ("stem","lang","split")) or g["lang"] not in m["language_values"] or g["split"] not in m["split_values"]:
            gaps["unmapped_identity"]+=1
            continue
        require(n.startswith(g["stem"]+".") and g["stem"] not in {"","."},"mapping_stem_binding")
        lang=m["language_values"][g["lang"]]
        split=m["split_values"][g["split"]]
        turn=g.get("turn")
        numeric=turn is not None and turn.isascii() and turn.isdigit()
        full=(m["pair_scope"]=="publisher_global_within_release" and numeric
              and all(g.get(k) for k in ("session","pair","speaker")))
        if not full:gaps["identity_incomplete"]+=1
        associated={}
        for layer,suffix in m["suffixes"].items():
            # Only these two fixed substitutions; no format expressions.
            require("{" not in suffix.replace("{lang}","").replace("{target}","")
                    and "}" not in suffix.replace("{lang}","").replace("{target}",""),"suffix_placeholder")
            path=g["stem"]+suffix.replace("{lang}",g["lang"]).replace("{target}","EN")
            if path not in names or z.getinfo(path).is_dir() or z.getinfo(path).file_size>TEXT_LIMIT:
                gaps["missing_or_oversize_"+layer]+=1
            else:
                associated[layer]=path
        if full:
            key=(g["session"],g["speaker"],int(turn))
            require(key not in keys_seen,"duplicate_session_turn")
            keys_seen.add(key)
        rows.append({"version":version,"language":lang,"split":split,
                     "session":g.get("session"),"pair":g.get("pair"),"speaker":g.get("speaker"),
                     "turn":int(turn) if numeric else None,"identity_documented":full,
                     "complete_layers":len(associated)==3,
                     "audio":n,"audio_crc":z.getinfo(n).CRC,"audio_bytes":z.getinfo(n).file_size,
                     "layers":associated})
    return rows,dict(gaps)

def audit_registry(rows):
    # A parent/pair/speaker within release must not occur across publisher splits.
    identities=defaultdict(set)
    audios=defaultdict(set)
    for r in rows:
        if r["identity_documented"]:
            for kind in ("session","pair","speaker"):
                identities[(r["version"],kind,r[kind])].add(r["split"])
        audios[(r["audio_crc"],r["audio_bytes"])].add(r["split"])
    return {"cross_split_identity_conflicts":sum(len(s)>1 for s in identities.values()),
            "cross_split_audio_crc_size_candidates":sum(len(s)>1 for s in audios.values()),
            "crc_size_is_not_content_hash":True,
            "cross_release_identity_authority":"UNVERIFIED",
            "training_exposure":"UNKNOWN_PUBLIC_BENCHMARK","project_exposure":"UNVERIFIED"}

def select(rows):
    # Metadata-only roster. A chunk is not an independently assessed owner;
    # actual T2 segment counts, source completeness and bilingual adequacy later.
    result=[]
    for lang in ("fr","ja","zh"):
        for split in ("dev","test"):
            by=defaultdict(list)
            for r in rows:
                if (r["language"]==lang and r["split"]==split
                        and r["identity_documented"] and r["complete_layers"]):
                    by[(r["version"],r["pair"],r["session"])].append(r)
            chosen=[]
            pairs=set()
            for parent in sorted(by,key=lambda x:digest([SEED,lang,split,list(x)])):
                if parent[:2] in pairs:continue
                ordered=sorted(by[parent],key=lambda r:(r["turn"],r["speaker"]))
                # Preserve publisher turn ordering; no claim of contiguous
                # discourse if turn IDs have gaps or speakers use local counters.
                if len({r["turn"] for r in ordered})!=len(ordered) or len(ordered)<7:continue
                start=int(digest([SEED,list(parent),"window"])[:16],16)%(len(ordered)-6)
                chosen.extend(ordered[start:start+7])
                pairs.add(parent[:2])
                if len(pairs)==3:break
            result.append({"language":lang,"split":split,"distinct_pairs":len(pairs),
                           "chunks":chosen,"target_coverage_met":len(pairs)==3 and len(chosen)>=20})
    return result

def decode_layer(raw):
    # Publisher papers specify UTF-16 LE. BOM optional; no guessed encoding.
    require(len(raw)<=TEXT_LIMIT and not raw.startswith(b"\xfe\xff"),"mslt_layer_encoding")
    return raw.decode("utf-16-le").removeprefix("\ufeff")

def dev_packet(z,roster,version):
    out=[]
    for group in roster:
        if group["split"]!="dev":continue
        for r in group["chunks"]:
            if r["version"]!=version:continue
            require(r["split"]=="dev","test_text_forbidden")
            layers={k:decode_layer(z.read(n)) for k,n in r["layers"].items()}
            out.append({"record_sha256":digest(r),"language":r["language"],
                        "layers":layers,"source_authority":"PUBLISHER_REFERENCE_REVIEW_PENDING",
                        "independent_assessment":"NOT_PERFORMED"})
    return out

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["discover","registry"])
    parser.add_argument("--archives",type=Path,required=True)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--mapping",type=Path)
    a=parser.parse_args()
    root=private_root(a.root)
    data={v:authenticated(a.archives,v) for v in ASSETS}
    if a.action=="discover":
        reports=[discover(path,root,v) for v,path in data.items()]
        write_private(a.output,{"schema":"nemovox-mslt-c6-discovery/v1","reports":reports,
                                "natural_admission":False})
        return 0
    require(a.mapping is not None,"documented_mapping_required")
    mappings=read_private(a.mapping)
    require(isinstance(mappings,list) and len(mappings)<=2 and len({m["version"] for m in mappings})==len(mappings),
            "mapping_versions")
    rows=[];gaps={}
    for m in mappings:
        v=m["version"]
        d=read_private(root/("discovery-"+v+".json"))
        docs={x["sha256"] for x in d["docs"]}
        with zipfile.ZipFile(data[v]) as z:
            records,missing=registry(z,m,v,docs)
            rows.extend(records);gaps[v]=missing
    audit=audit_registry(rows)
    roster=select(rows)
    # Private candidate roster and registry, not accepted natural plans or
    # cohort commitments. No test layer bytes, no audio read.
    write_private(root/"registry.json",{"rows":rows,"mapping_sha256":digest(mappings),"audit":audit})
    write_private(root/"prospective-roster.json",roster)
    packets=[]
    if not audit["cross_split_identity_conflicts"] and not audit["cross_split_audio_crc_size_candidates"]:
        for v,path in data.items():
            with zipfile.ZipFile(path) as z:
                packets.extend(dev_packet(z,roster,v))
    write_private(root/"development-review-private.json",packets)
    write_private(a.output,{"schema":"nemovox-mslt-c6-registry-summary/v1","registry_sha256":digest(rows),
                            "roster_sha256":digest(roster),"mapping_sha256":digest(mappings),"gaps":gaps,
                            "registry_records":len(rows),"complete_layer_records":sum(r["complete_layers"] for r in rows),
                            "documented_identity_records":sum(r["identity_documented"] for r in rows),
                            "audit":audit,"groups":[{k:v for k,v in x.items() if k!="chunks"}|
                            {"chunk_count":len(x["chunks"])} for x in roster],
                            "development_review_records":len(packets),"test_content_read":False,
                            "natural_admission":False,"cohort_freeze_ready":False})
    return 0

if __name__=="__main__":
    raise SystemExit(main())

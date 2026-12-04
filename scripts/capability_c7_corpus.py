"""MSLT provisional development records, not a #58 qualification cohort."""
from __future__ import annotations
from collections import Counter, defaultdict
import hashlib
import re
import unicodedata
import zipfile
from pathlib import Path
from scripts.capability_eval import require,digest,read_private
from scripts.capability_c6_corpus import authenticated,decode_layer,ASSETS,TEXT_LIMIT

COUNTS={"fr":{"dev":2381,"test":2120},"ja":{"dev":3179,"test":4160},"zh":{"dev":1256,"test":1285}}
SEED="nemovox-issue59-c7-mslt-dev-v1"
LAYERS={"T1","T2","T3"}

def registry_rows(path,contract):
    r=read_private(path)
    require(r["mapping_sha256"]==contract["mapping_sha256"]
            and digest(r["rows"])==contract["registry_sha256"],"c6_registry_identity")
    rows=r["rows"]
    counts=Counter((x["language"],x["split"]) for x in rows)
    require(counts==Counter({(l,s):n for l,ss in COUNTS.items() for s,n in ss.items()})
            and len({(r["version"],r["audio"]) for r in rows})==len(rows)
            and all(x["complete_layers"] and set(x["layers"])==LAYERS for x in rows),"c6_registry_coverage")
    return rows

def normalized(text):
    return " ".join(unicodedata.normalize("NFKC",text).casefold().split())

def lines(raw):
    t=decode_layer(raw)
    if any(unicodedata.category(ch).startswith("C") and ch not in "\r\n\t" for ch in t):
        raise ValueError("control_character")
    if re.search(r"<[^>]*>",t):
        raise ValueError("annotation_tag")
    parts=[x.strip() for x in t.splitlines() if x.strip()]
    if not parts or not all(any(ch.isalnum() for ch in x) for x in parts):
        raise ValueError("empty_or_nonlinguistic")
    return parts

def eligible(z,row):
    require(row["split"]=="dev","test_content_forbidden")
    # Full record, not an inferred line-level translation correspondence.
    a,b=(z.read(row["layers"][k]) for k in ("T2","T3"))
    src,ref=lines(a),lines(b)
    if len(src)!=len(ref):
        raise ValueError("line_count_mismatch")
    source,reference=" ".join(src)," ".join(ref)
    if len(source)>320 or len(reference)>512:
        raise ValueError("length_bound")
    return {"id":digest(row),"direction":row["language"]+"-en","source":source,
            "reference":reference,"source_layer_sha256":hashlib.sha256(a).hexdigest(),
            "reference_layer_sha256":hashlib.sha256(b).hexdigest(),"line_count":len(src),
            "audio_key":[row["audio_crc"],row["audio_bytes"]]}

def select(records,target=40):
    # Candidate-independent deduplication and source-length tercile sampling.
    # Equal-source reference variants remain a declared limitation.
    ranked=sorted(records,key=lambda r:digest([SEED,r["id"]]))
    kept=[];sources=set();audio=set();dup=Counter()
    for r in ranked:
        key=normalized(r["source"]);ak=tuple(r["audio_key"])
        if key in sources:
            dup["duplicate_normalized_source"]+=1
            continue
        if ak in audio:
            dup["duplicate_audio_crc_size_candidate"]+=1
            continue
        kept.append(r);sources.add(key);audio.add(ak)
    ordered=sorted(kept,key=lambda r:(len(r["source"]),r["id"]))
    n=len(ordered)
    bands=[ordered[:n//3],ordered[n//3:2*n//3],ordered[2*n//3:]]
    chosen=[]
    quotas=[(target+2)//3,(target+1)//3,target//3]
    for idx,(band,q) in enumerate(zip(bands,quotas,strict=True)):
        for r in sorted(band,key=lambda r:digest([SEED,"band",idx,r["id"]]))[:q]:
            chosen.append({**r,"length_band":idx})
    ids={r["id"] for r in chosen}
    for r in sorted(kept,key=lambda r:digest([SEED,"fill",r["id"]])):
        if len(chosen)>=target:break
        if r["id"] not in ids:
            band=next(i for i,b in enumerate(bands) if r in b)
            chosen.append({**r,"length_band":band});ids.add(r["id"])
    return sorted(chosen,key=lambda r:r["id"]),dict(dup),len(kept)

def prepare(archives,registry,contract):
    rows=registry_rows(registry,contract)
    eligible_by=defaultdict(list);gaps=defaultdict(Counter)
    dev_index={}
    for version in ASSETS:
        path=authenticated(archives,version)
        with zipfile.ZipFile(path) as z:
            for r in rows:
                if r["version"]!=version or r["split"]!="dev":continue
                # No natural test layer or audio bytes opened.
                key=r["language"];gaps[key]["dev_records"]+=1
                try:
                    rec=eligible(z,r)
                except (ValueError,UnicodeError) as exc:
                    reason=str(exc)
                    allowed={"control_character","annotation_tag","empty_or_nonlinguistic","line_count_mismatch","length_bound","mslt_layer_encoding"}
                    gaps[key][reason if reason in allowed else "decode_or_format_error"]+=1
                    continue
                eligible_by[key].append(rec);dev_index[rec["id"]]=r
    selected=[];coverage={}
    for lang in COUNTS:
        chosen,dup,unique=select(eligible_by[lang])
        coverage[lang]={"dev_records":COUNTS[lang]["dev"],"eligible":len(eligible_by[lang]),
                        "unique":unique,"excluded":dict(gaps[lang]),"dedup":dup,
                        "selected":len(chosen),"length_bands":dict(Counter(str(r["length_band"]) for r in chosen))}
        selected.extend(chosen)
    # T1 is for private source review, never generation input. Decode error
    # remains explicit rather than silently replacing a selected item.
    for version in ASSETS:
        path=Path(archives)/version/"MSLT_Corpus.zip"
        with zipfile.ZipFile(path) as z:
            for rec in selected:
                r=dev_index[rec["id"]]
                if r["version"]!=version:continue
                raw=z.read(r["layers"]["T1"])
                rec["t1_sha256"]=hashlib.sha256(raw).hexdigest()
                try:rec["t1"]=decode_layer(raw)
                except (ValueError,UnicodeError):rec["t1"]=None
    return {"schema":"nemovox-c7-mslt-provisional-cohort/v1",
            "registry_sha256":contract["registry_sha256"],"selection_seed":SEED,
            "coverage":coverage,"records":selected,
            "test_content_read":False,"conversation_independence":"UNVERIFIED",
            "assessment_authority":"PUBLISHER_REFERENCE_ONLY","qualification":False}

def request(r):
    return {"task":"direct","direction":r["direction"],"owners":[{"id":r["id"],"source":r["source"]}]}

def multiset_f1(a,b):
    a,b=Counter(a),Counter(b);na=sum(a.values());nb=sum(b.values())
    return 2*sum((a&b).values())/(na+nb) if na+nb else None

def reference_metrics(hyp,ref):
    a,b=normalized(hyp),normalized(ref)
    tokens=lambda x:re.findall(r"\w+|[^\w\s]",x,flags=re.UNICODE)
    scores=[multiset_f1([a[i:i+n] for i in range(len(a)-n+1)],
                        [b[i:i+n] for i in range(len(b)-n+1)]) for n in range(1,7)]
    scores=[s for s in scores if s is not None]
    return {"token_multiset_f1":multiset_f1(tokens(a),tokens(b)),
            "character_ngram_multiset_f1":sum(scores)/len(scores) if scores else None}

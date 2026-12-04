"""Conditional official MSLT acquisition and ZIP-header-only inventory."""
from __future__ import annotations
import argparse
from collections import Counter
from html.parser import HTMLParser
import json
import os
from pathlib import Path,PurePosixPath
import shutil
from urllib.parse import urlparse,urljoin
from urllib.request import build_opener,HTTPRedirectHandler,Request
import zipfile
from scripts.capability_eval import require,private_root,write_private,read_private
from scripts.capability_adapters import file_sha
from scripts.capability_c4_corpus import catalog

PAGES={"1.0":"https://www.microsoft.com/en-us/download/details.aspx?id=54689",
       "1.1":"https://www.microsoft.com/en-us/download/details.aspx?id=55951"}
CAP=5*2**30
RESERVE=22*2**30
HOSTS={"www.microsoft.com","download.microsoft.com"}

def allowed_url(url,download=False):
    p=urlparse(url)
    require(p.scheme=="https" and p.hostname in ({"download.microsoft.com"} if download else HOSTS)
            and p.username is None and p.password is None and p.port in {None,443},
            "publisher_url")
    if download:
        require(PurePosixPath(p.path).name.lower()=="mslt_corpus.zip","publisher_archive_name")
    return url

class SafeRedirect(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        allowed_url(newurl,download=urlparse(req.full_url).hostname=="download.microsoft.com")
        return super().redirect_request(req,fp,code,msg,headers,newurl)

class Links(HTMLParser):
    def __init__(self):
        super().__init__();self.links=set()
    def handle_starttag(self,tag,attrs):
        if tag=="a":
            href=dict(attrs).get("href","")
            if href:
                self.links.add(href)

def publisher_link(page,html):
    parser=Links();parser.feed(html)
    candidates=set()
    for href in parser.links:
        u=urljoin(page,href)
        if urlparse(u).hostname=="download.microsoft.com" and PurePosixPath(urlparse(u).path).name.lower()=="mslt_corpus.zip":
            candidates.add(allowed_url(u,True))
    require(len(candidates)==1,"publisher_link_not_unique")
    return candidates.pop()

def layout(path,version):
    result=catalog(path,version)
    counts=Counter()
    # Structural hints only; no member names or contents exported.
    langs={"french":"fr","fr":"fr","fr-fr":"fr","japanese":"ja","ja":"ja","ja-jp":"ja",
           "chinese":"zh","zh":"zh","zh-cn":"zh","english":"en","en":"en","en-us":"en","german":"de","de":"de","de-de":"de"}
    with zipfile.ZipFile(path) as z:
        for i in z.infolist():
            if i.is_dir():continue
            dirs={x.lower().replace("_","-") for x in PurePosixPath(i.filename).parts[:-1]}
            splits=dirs&{"dev","test"}
            l={langs[x] for x in dirs if x in langs}
            split=next(iter(splits)) if len(splits)==1 else "unknown"
            language=next(iter(l)) if len(l)==1 else "unknown"
            ext=PurePosixPath(i.filename).suffix.lower()
            counts[(split,language,ext if ext in {".wav",".txt",".xml",".tsv",".csv",".json",".zip"} else "other")]+=1
    result["path_token_counts"]=[{"split_hint":s,"language_hint":l,"extension":e,"count":n}
                                 for (s,l,e),n in sorted(counts.items())]
    result["hints_are_not_parent_or_source_authority"]=True
    return result

def acquire(root,version,remaining,opener):
    target=root/version
    if not target.exists():target.mkdir(mode=0o700)
    private_root(target)
    archive=target/"MSLT_Corpus.zip"
    receipt=target/"download.json"
    if archive.exists():
        r=read_private(receipt)
        require(r["version"]==version and file_sha(archive)==r["sha256"]
                and archive.stat().st_size==r["bytes"]<=remaining,"corpus_reuse_identity")
        return r,layout(archive,version)
    require(not (target/"partial.zip").exists() and not receipt.exists(),"corpus_partial_preserved")
    page=PAGES[version]
    with opener.open(Request(page,headers={"User-Agent":"Nemovox research intake"}),timeout=30) as res:
        allowed_url(res.geturl())
        raw=res.read(4*2**20+1)
        require(len(raw)<=4*2**20,"publisher_page_bound")
        link=publisher_link(page,raw.decode("utf-8",errors="replace"))
    require(shutil.disk_usage(root).free>=RESERVE+remaining,"corpus_storage_reserve")
    partial=target/"partial.zip"
    size=0
    with opener.open(Request(link,headers={"User-Agent":"Nemovox research intake"}),timeout=60) as res:
        final=allowed_url(res.geturl(),True)
        length=res.headers.get("Content-Length")
        expected=int(length) if length is not None else None
        require(expected is None or 0<expected<=remaining,"corpus_content_length")
        fd=os.open(partial,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,"wb") as f:
            while chunk:=res.read(1024*1024):
                size+=len(chunk)
                require(size<=remaining and shutil.disk_usage(root).free>=RESERVE+len(chunk),"corpus_transfer_bound")
                f.write(chunk)
            f.flush();os.fsync(f.fileno())
        require(size>0 and (expected is None or size==expected),"corpus_transfer_size")
    result=layout(partial,version)
    # No replace. Link newly verified file into final name, unlink only owned partial.
    os.link(partial,archive,follow_symlinks=False);partial.unlink()
    r={"version":version,"page":page,"url":link,"final_url":final,"bytes":size,
       "sha256":result["sha256"],"publisher_checksum_verified":False}
    write_private(receipt,r)
    return r,result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--operator-authorized",action="store_true")
    a=p.parse_args()
    require(a.operator_authorized,"operator_corpus_authorization_required")
    root=private_root(a.root)
    opener=build_opener(SafeRedirect())
    remaining=CAP; rows=[]
    for v in PAGES:
        r,l=acquire(root,v,remaining,opener)
        remaining-=r["bytes"]
        rows.append({"download":r,"metadata":l})
    write_private(a.output,{"schema":"nemovox-mslt-c5-intake/v1","archives":rows,
                            "combined_bytes":CAP-remaining,"natural_admission":False})
    return 0

if __name__=="__main__":
    raise SystemExit(main())

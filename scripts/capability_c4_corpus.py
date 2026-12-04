"""MSLT metadata-only ZIP catalog; never extract/open members."""
from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path, PurePosixPath
import stat
import zipfile
from scripts.capability_eval import require, write_private
from scripts.capability_adapters import file_sha

def catalog(path,version):
    p=Path(path).absolute()
    require(version in {"1.0","1.1"} and p.is_file() and not p.is_symlink()
            and p.resolve()==p and p.stat().st_size<=5*2**30,"corpus_archive_identity")
    count=Counter()
    seen=set()
    total=0
    with zipfile.ZipFile(p) as z:
        for i in z.infolist():
            n=i.filename
            parts=PurePosixPath(n).parts
            require(n and not n.startswith("/") and "\\" not in n and ":" not in n
                    and all(x not in {"..","."} for x in parts) and n not in seen
                    and not i.flag_bits&1,"corpus_member_identity")
            seen.add(n)
            mode=(i.external_attr>>16)&0o170000
            require(mode in {0,stat.S_IFREG,stat.S_IFDIR},"corpus_member_type")
            require(len(seen)<=500000,"corpus_member_count")
            if not i.is_dir():
                total+=i.file_size
                require(total<=30*2**30,"corpus_expansion_bound")
                ext=PurePosixPath(n).suffix.lower()
                count[ext if ext in {".wav",".txt",".xml",".tsv",".csv",".json",".pdf",".md",".zip"} else "other"]+=1
    return {"schema":"nemovox-mslt-metadata/v1","version":version,"bytes":p.stat().st_size,
            "sha256":file_sha(p),"member_count":len(seen),"extensions":dict(count),
            "declared_expanded_bytes":total,"contents_opened":False,
            "session_authority":"UNVERIFIED","natural_admission":False}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version",choices=["1.0","1.1"],required=True)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    write_private(a.output,catalog(a.archive,a.version))
    return 0

if __name__=="__main__":
    raise SystemExit(main())

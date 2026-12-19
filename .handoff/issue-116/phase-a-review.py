"""Phase A blind packet and deterministic decision summary, private only."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import random

ARMS=("B","T","A","AV")
def read(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    with Path(p).open("x",encoding="utf-8") as f:
        json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False);f.write("\n")

def blind(root):
    f=read(root/"freeze.json"); key={}; presentation=[]
    for c in f["cases"]:
        options=[("B",c["baseline"])]
        for arm in ARMS[1:]:
            d=root/c["case"]/arm
            if (d/"terminal.json").exists() and read(d/"terminal.json")["status"]=="DIAGNOSTIC_CANDIDATE":
                options.append((arm,read(d/"allocation.json")))
        random.Random(sha(root/"freeze.json")+c["case"]).shuffle(options)
        key[c["case"]]={str(i+1):arm for i,(arm,_) in enumerate(options)}
        presentation.append({"case":c["case"],"options":[{"label":str(i+1),"allocation":a}
                      for i,(_,a) in enumerate(options)]})
    write(root/"blind-key.json",key);write(root/"blind-options.json",presentation)
    print("Assess blind-options.json without reading blind-key.json until the grades are sealed.")

def summarize(root):
    key=read(root/"blind-key.json"); grades=read(root/"blind-grades.json")
    f=read(root/"freeze.json")
    assert set(grades)==set(key),"Missing or extra cases"
    comparisons={x:{"gain":0,"tie":0,"loss":0,"unknown":0,"unavailable":0}
                 for x in ("A:T","AV:A","T:B","A:B","AV:B")}
    harms=[]; rows=[]
    for c in f["cases"]:
        cid=c["case"]; g=grades[cid]; labels=key[cid]
        assert set(g)==set(labels),"Missing or extra grades"
        for label,item in g.items():
            assert set(item)=={"meaning","exact_lexical","consequential_harm","reason"}
            assert item["meaning"] in (0,1,2,None) and type(item["meaning"]) is not bool
            assert item["exact_lexical"] in ("supported","unsupported","unresolved","not_applicable")
            assert item["consequential_harm"] in ("yes","no","unknown")
            assert isinstance(item["reason"],str) and item["reason"].strip()
        by={arm:g[l] for l,arm in labels.items()}
        # Any introduced harmful material proposition, including when an old defect was repaired,
        # is independently a safety failure. Grade against source and incumbent, not fluency.
        for arm,item in by.items():
            if arm!="B" and item["consequential_harm"]!="no":
                harms.append({"case":cid,"arm":arm,"harm":item["consequential_harm"],"protected":c["protected"]})
        for pair,counts in comparisons.items():
            a,b=pair.split(":")
            if a not in by or b not in by:
                status="unavailable"
            elif by[a]["meaning"] is None or by[b]["meaning"] is None:
                status="unknown"
            else:
                diff=by[a]["meaning"]-by[b]["meaning"]
                status="gain" if diff>0 else "loss" if diff<0 else "tie"
            counts[status]+=1
            rows.append({"case":cid,"pair":pair,"status":status})
    write(root/"comparison.json",{"freeze_sha256":sha(root/"freeze.json"),
        "blind_grades_sha256":sha(root/"blind-grades.json"),"comparisons":comparisons,
        "case_comparisons":rows,"harm_or_unknown":harms,
        "acoustic_threshold_numerically_met":comparisons["A:T"]["gain"]>=2 and not harms,
        "visual_threshold_numerically_met":comparisons["AV:A"]["gain"]>=2 and not harms,
        "scope":"diagnostic only; Central must verify independent material support and actual exposure"})

def pack(root,out):
    out.mkdir(mode=0o700)
    # Include only selected text artifacts, not audio, models, auth details, raw thoughts
    # or native journal/runtime dump. Original model response stays host-private.
    names=["freeze.json","job-before.json","job-after.json","terminal.json","failure.json",
           "execution-intent.json","independent.json","baseline-delivery.json","extraction-receipts.json","visual-telemetry.json","blind-key.json","blind-options.json",
           "blind-grades.json","comparison.json","source-first.json","host-preservation.json",
           "host-cost.json","friction.yaml","test-receipt.txt","execution-receipt.txt"]
    f=read(root/"freeze.json")
    for c in f["cases"]:
        base=c["case"]
        names.extend(f"{base}/{n}" for n in ("acoustic.json","visual.json","recognition/native-dialogue.raw.json"))
        for arm in ARMS[1:]:
            names.extend(f"{base}/{arm}/{n}" for n in ("request.json","response.json","allocation.json",
                              "terminal.json","wire-proof.json","preview.srt","preview.ass","preview-status.json"))
    manifest=[]; missing=[]; fragments=[]
    for name in names:
        p=root/name
        if not p.is_file():
            missing.append(name); continue
        text=p.read_text(encoding="utf-8")
        raw_sha=sha(p)
        if p.name=="response.json":
            response=json.loads(text)
            text=json.dumps({"choices":[{"finish_reason":v.get("finish_reason"),
                         "message":{"content":v["message"].get("content")}} for v in response["choices"]],
                         "usage":response.get("usage"),
                         "_client_request_diagnostics":response.get("_client_request_diagnostics")},
                         ensure_ascii=False,indent=2)
        for offset in range(0,max(len(text),1),14000):
            fragments.append({"artifact":name,"offset_chars":offset,"text":text[offset:offset+14000]})
        manifest.append({"artifact":name,"original_sha256":raw_sha,
                         "projected_utf8_sha256":hashlib.sha256(text.encode()).hexdigest(),
                         "projection":"reasoning_omitted" if p.name=="response.json" else "identity_text"})
    parts=[]; batch=[]
    def emit():
        if not batch:return
        dest=out/f"evidence.part-{len(parts)+1:03d}.json"
        write(dest,batch)
        assert dest.stat().st_size<=140000
        parts.append({"name":dest.name,"bytes":dest.stat().st_size,"sha256":sha(dest)})
    for fragment in fragments:
        if len(json.dumps(batch+[fragment],ensure_ascii=False,indent=2).encode())>130000:
            emit();batch=[]
        batch.append(fragment)
    emit()
    doc={"schema":"issue116-private-phase-a/v1","artifacts":manifest,"parts":parts,"missing":missing,
        "freeze_sha256":sha(root/"freeze.json"),
        "scope":"Private evidence only; host raw artifacts retained"}
    write(out/"manifest.json",doc)
    assert (out/"manifest.json").stat().st_size<=140000
    print(json.dumps({"attachments":len(list(out.iterdir())),"manifest_sha256":sha(out/"manifest.json")}))
if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("blind","summarize","pack"));p.add_argument("--root",required=True)
    p.add_argument("--out");a=p.parse_args();root=Path(a.root)
    if a.command=="blind":blind(root)
    elif a.command=="summarize":summarize(root)
    else:pack(root,Path(a.out))

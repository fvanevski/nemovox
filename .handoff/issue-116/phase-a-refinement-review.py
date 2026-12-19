"""Private blind review, comparison and evidence projection for the refinement."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
spec=importlib.util.spec_from_file_location("ref",Path(__file__).with_name("phase-a-refinement.py"))
ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
a=ref.a

def cases(root):
    f=a.read(root/"freeze.json")
    return f["cases"]+(ref.validate_novel(root,f) if (root/"novel-plan.json").exists() else [])

def blind(root):
    key={};opts=[];readings=[];reading_key={}
    for c in cases(root):
        cid=c["case"]; versions={"B":c["baseline"]};r={}
        for arm in ref.ARMS:
            d=root/cid/arm
            for n,s in (("candidate.json","raw"),("selected.json","selected")):
                if (d/n).exists():versions[arm+"-"+s]=a.read(d/n)
            if (d/"reading.json").exists():r[arm]=a.read(d/"reading.json")
        # Identical English is judged only once to avoid inconsistent grades.
        groups={}
        for label,v in versions.items():groups.setdefault(a.digest(v),{"allocation":v,"arms":[]})["arms"].append(label)
        values=list(groups.values());random.Random(os.urandom(32)).shuffle(values)
        key[cid]={str(i+1):v["arms"] for i,v in enumerate(values)}
        opts.append({"case":cid,"options":[{"label":str(i+1),"allocation":v["allocation"]} for i,v in enumerate(values)]})
        rs=list(r.items());random.Random(os.urandom(32)).shuffle(rs)
        reading_key[cid]={str(i+1):k for i,(k,v) in enumerate(rs)}
        # Separate source meaning from citation modality labels for blind assessment.
        readings.append({"case":cid,"options":[{"label":str(i+1),"owned":{uid:{k:x for k,x in val.items() if k!="evidence_used"} for uid,val in v["owned"].items()}} for i,(_,v) in enumerate(rs)]})
    for n,v in (("blind-key.json",key),("blind-options.json",opts),("reading-key.json",reading_key),("reading-options.json",readings)):a.write(root/n,v)

def summarize(root):
    key=a.read(root/"blind-key.json");g=a.read(root/"blind-grades.json")
    rk=a.read(root/"reading-key.json");rg=a.read(root/"reading-grades.json")
    cohort=cases(root);a.require(set(key)==set(g)==set(rk)==set(rg)=={c["case"] for c in cohort},"Grade cases")
    results={};details=[]
    for c in cohort:
        cid=c["case"];co="novel" if cid.startswith("N") else "exposed"
        counts=results.setdefault(co,{"pairs":0,"selected_gain":0,"selected_loss":0,"selected_tie":0,"selected_unknown":0,
                   "selected_vs_B_gain":0,"selected_vs_B_loss":0,"selected_vs_B_unknown":0,"raw_gain":0,"raw_loss":0,"reading_gain":0,"reading_loss":0,"selected_harm_or_unknown":0,"raw_harm_or_unknown":0})
        a.require(set(g[cid])==set(key[cid]) and set(rg[cid])==set(rk[cid]),"Grade labels")
        by={};br={}
        for label,arms in key[cid].items():
            v=g[cid][label]
            a.require(set(v)=={"meaning","exact_lexical","consequential_harm","reason"} and v["meaning"] in (0,1,2,None)
                      and type(v["meaning"]) is not bool and v["exact_lexical"] in ("supported","unsupported","unresolved","not_applicable")
                      and v["consequential_harm"] in ("yes","no","unknown") and isinstance(v["reason"],str) and v["reason"].strip(),"Invalid English grade")
            for arm in arms:by[arm]=v
        for label,arm in rk[cid].items():
            v=rg[cid][label];a.require(set(v)=={"meaning","reason"} and v["meaning"] in (0,1,2,None) and type(v["meaning"]) is not bool and isinstance(v["reason"],str) and v["reason"].strip(),"Invalid reading grade")
            br[arm]=v
        def compare(left,right,items):
            if left not in items or right not in items or items[left]["meaning"] is None or items[right]["meaning"] is None:return "unknown"
            diff=items[left]["meaning"]-items[right]["meaning"];return "gain" if diff>0 else "loss" if diff<0 else "tie"
        sel=compare("A-selected","T-selected",by); raw=compare("A-raw","T-raw",by); reading=compare("A","T",br)
        bb=compare("A-selected","B",by)
        counts["pairs"]+=int(sel!="unknown");counts["selected_"+sel]+=1
        for prefix,state in (("raw",raw),("reading",reading),("selected_vs_B",bb)):
            if prefix+"_"+state in counts:counts[prefix+"_"+state]+=1
        for arm in ref.ARMS:
            for kind in ("raw","selected"):
                k=arm+"-"+kind
                if k not in by or by[k]["consequential_harm"]!="no" or (kind=="selected" and compare(k,"B",by) in ("loss","unknown")):
                    counts[kind+"_harm_or_unknown"]+=1
        details.append({"case":cid,"protected":c["protected"],"selected_A_T":sel,"raw_A_T":raw,"reading_A_T":reading,"selected_A_B":bb,"grades":by,"reading_grades":br})
    for co,x in results.items():
        x["numerical_direction_gate"]=x["pairs"]==(13 if co=="exposed" else 6) and x["selected_gain"]>=(2 if co=="exposed" else 1) and x["selected_gain"]>x["selected_loss"] and not x["selected_harm_or_unknown"] and x["selected_vs_B_gain"]>=1
    a.write(root/"comparison-refinement.json",{"cohorts":results,"cases":details,"grade_sha":a.sha(root/"blind-grades.json"),"reading_grade_sha":a.sha(root/"reading-grades.json"),"scope":"diagnostic numerical signal only; independent material support and custody required; original Phase A gate remains failed"})

def pack(root,out):
    out.mkdir(mode=0o700);parts=[];records=[];batch=[]
    allowed={"freeze.json","source-first.json","baseline-delivery.json","job-before.json","job-after.json","comparison.json","extraction-receipts.json","prior-identity.json","execution-intent.json","terminal.json","failure.json","novel-source-first.json","novel-baseline-delivery.json","novel-job-before.json","novel-job-after.json","novel-final-inventory.json","novel-source-survey.json","novel-independent.json","novel-plan.json","novel-survey.json","novel-eligibility.json","novel-selection.json","novel-source-observations.json","novel-inputs.json","blind-key.json","blind-options.json","reading-key.json","reading-options.json","reading-grades.json","blind-grades.json","comparison-refinement.json","host-cost.json","host-preservation.json","friction.yaml","execution-receipt.txt","test-receipt.txt","acoustic.json","reading.json","candidate.json","decision.json","selected.json","request.json","response.json","wire-proof.json","native-dialogue.raw.json"}
    def emit():
        if batch:
            fn=out/f"evidence.part-{len(parts)+1:03d}.json";a.write(fn,batch)
            a.require(fn.stat().st_size<=140000,"Attachment ceiling");parts.append({"name":fn.name,"bytes":fn.stat().st_size,"sha256":a.sha(fn)});batch.clear()
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.is_symlink() or p.name not in allowed:continue
        name=p.relative_to(root).as_posix(); original=a.sha(p);data=p.read_text(encoding="utf-8");projection="identity_text"
        if p.name=="response.json":
            v=json.loads(data);data=json.dumps({"choices":[{"finish_reason":x.get("finish_reason"),"message":{"content":x["message"].get("content")}} for x in v.get("choices",[])],"usage":v.get("usage"),"_client_request_diagnostics":v.get("_client_request_diagnostics")},ensure_ascii=False,indent=2);projection="reasoning_omitted"
        if p.name=="novel-plan.json":
            v=json.loads(data);v.pop("job");v.pop("media");data=json.dumps(v,ensure_ascii=False,indent=2);projection="host_paths_omitted"
        for offset in range(0,max(1,len(data)),14000):
            item={"artifact":name,"offset_chars":offset,"text":data[offset:offset+14000]}
            if len(json.dumps(batch+[item],ensure_ascii=False,indent=2).encode())>130000:emit()
            batch.append(item)
        records.append({"artifact":name,"original_sha256":original,"projected_utf8_sha256":hashlib.sha256(data.encode()).hexdigest(),"projection":projection})
    emit()
    # Compact manifest; spill the artifact index to separately hashed UTF-8 files if needed.
    doc={"schema":"issue116-source-first-refinement/v1","artifacts":records,"parts":parts}
    if len(json.dumps(doc,ensure_ascii=False,separators=(",",":")).encode())>139000:
        indexes=[]
        for i in range(0,len(records),150):
            fn=out/f"artifact-index-{i//150+1:03d}.json";a.write(fn,records[i:i+150])
            a.require(fn.stat().st_size<=140000,"Index ceiling")
            indexes.append({"name":fn.name,"sha256":a.sha(fn),"bytes":fn.stat().st_size})
        doc={"schema":doc["schema"],"artifact_indexes":indexes,"parts":parts}
    with (out/"manifest.json").open("x",encoding="utf-8") as stream:
        json.dump(doc,stream,ensure_ascii=False,separators=(",",":"));stream.write("\n")
    a.require((out/"manifest.json").stat().st_size<=140000,"Manifest ceiling")
    print(json.dumps({"manifest_sha256":a.sha(out/"manifest.json"),"attachments":len(list(out.iterdir()))}))
if __name__=="__main__":
    os.umask(0o077);p=argparse.ArgumentParser();p.add_argument("command",choices=("blind","summarize","pack"));p.add_argument("--root",required=True);p.add_argument("--out");args=p.parse_args();root=Path(args.root)
    if args.command=="blind":blind(root)
    elif args.command=="summarize":summarize(root)
    else:pack(root,Path(args.out))

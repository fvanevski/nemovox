"""Read-only physical scoring for frozen #83 deterministic experiments.

Human/Central adjudication is still required; never infer natural independence
or production acceptance from these screens. No inference or rerendering.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from scripts.qualify_issue83_slice2 import read, write, require, file_sha, FIXTURES


COMPARATORS={"A1":"A0","A2":"A0","A3":"A0","A4":"A3","A5":"A3","A6":"A5","A7":"A3"}


def visible(lineage):
    by=defaultdict(list)
    for r in lineage:
        if r["disposition"]=="displayed" and r["display_interval"] is not None:
            by[r["occurrence_id"]].append(r)
    for rows in by.values():
        rows.sort(key=lambda r:(r["display_interval"][0],r["display_event_id"]))
    return by


def physical_blocks(path,fmt):
    text=path.read_text(encoding="utf-8")
    if fmt=="srt":
        return [b.splitlines()[2:] for b in re.split(r"\n\s*\n",text.strip()) if b]
    blocks=[]
    for line in text.splitlines():
        if line.startswith("Dialogue: "):
            raw=line[10:].split(",",9)[9]
            raw=re.sub(r"^\{\\an5\\pos\(\d+,\d+\)\}","",raw)
            raw=re.sub(r"\\(\\|N|\{|\})",lambda m:"\n" if m[1]=="N" else m[1],raw)
            blocks.append(raw.splitlines())
    return blocks


def token(word):
    return re.sub(r"^[^\w]+|[^\w]+$","",word).casefold()


def boundary_counts(path,fmt,lineage,key):
    protected={tuple(token(w) for w in pair) for pair in key.get("protected_pairs",[])}
    if not protected:
        return None
    bad_lines=[]
    for block in physical_blocks(path,fmt):
        for a,b in zip(block,block[1:]):
            if a.split() and b.split():
                pair=(token(a.split()[-1]),token(b.split()[0]))
                if pair in protected:
                    bad_lines.append(pair)
    rows=visible(lineage).get(key["owner"],[])
    bad_temporal=[]
    for a,b in zip(rows,rows[1:]):
        pair=(token(a["text"].split()[-1]),token(b["text"].split()[0]))
        if pair in protected:
            bad_temporal.append(pair)
    return {"spatial":len(bad_lines),"temporal":len(bad_temporal),
            "bad_lines":bad_lines,"bad_temporal":bad_temporal}


def concurrency(lineage,threshold):
    groups=visible(lineage)
    concurrent=set()
    for a,aa in groups.items():
        for b,bb in groups.items():
            if a>=b:
                continue
            for l in aa:
                for r in bb:
                    i,j=l.get("effective_event_interval"),r.get("effective_event_interval")
                    x,y=l["display_interval"],r["display_interval"]
                    if i and j:
                        overlap=min(i[1],j[1])-max(i[0],j[0])
                        shorter=min(i[1]-i[0],j[1]-j[0])
                        if overlap>0 and overlap>=min(threshold,.5*shorter) and min(x[1],y[1])>max(x[0],y[0]):
                            concurrent.add((a,b))
    return concurrent


def collisions(lineage):
    events={}
    for r in lineage:
        if r["disposition"]=="displayed" and r.get("display_interval") and r.get("ass_bounds"):
            events[r["display_event_id"]]=r
    count=0
    for i,a in enumerate(events.values()):
        for b in list(events.values())[i+1:]:
            x,y=a["display_interval"],b["display_interval"]
            p,q=a["ass_bounds"],b["ass_bounds"]
            if min(x[1],y[1])>max(x[0],y[0]) and min(p[2],q[2])>max(p[0],q[0]) and min(p[3],q[3])>max(p[1],q[1]):
                count+=1
    return count


def load_arm(path,stem,casekey):
    receipt=read(path.parent/(path.name+".receipt.json"))
    if receipt["state"]!="COMPLETE":
        return {"receipt":receipt}
    metrics=read(path/"metrics.json")
    lineage=read(path/"private-lineage.json")
    own=read(path/"private-composition.json")
    threshold=metrics["config"]["overlap_threshold_s"]
    out={"receipt":receipt,"metrics":metrics,"formats":{},"trial":read(path/"trial.json")}
    for fmt in ("srt","ass"):
        rows=lineage[fmt]
        shown=visible(rows)
        flags={r["occurrence_id"] for r in rows if any(x.startswith("placement_caption_region_conflict")
                for x in r.get("conflicts",[]))}
        out["formats"][fmt]={"owners":own[fmt],"shown":sorted(shown),
            "missing":sorted({r["occurrence_id"] for r in rows if r["disposition"]!="displayed"}),
            "onsets":{uid:rs[0]["display_interval"][0] for uid,rs in shown.items()},
            "source":{uid:rs[0]["actual_event_interval"] for uid,rs in shown.items()},
            "concurrent":sorted(concurrency(rows,threshold)),"placement_conflict_owners":sorted(flags),
            "collisions":collisions(rows) if fmt=="ass" else 0,
            "boundary":boundary_counts(path/"first"/(stem+".en."+fmt),fmt,rows,casekey),
            "rates":metrics["formats"][fmt]["cps_distribution"],
            "overlap":metrics["formats"][fmt]["overlap_pairs"]}
    return out


def compare(before,after):
    if "formats" not in before or "formats" not in after:
        return {"state":"INCOMPLETE"}
    results={}
    for fmt in ("srt","ass"):
        a,b=before["formats"][fmt],after["formats"][fmt]
        warning=after["metrics"]["config"]["target_cps"]+4
        common=set(a["owners"])&set(b["owners"])
        severe=[]; gains=[]; worse=[]
        for uid in sorted(common):
            p=a["owners"][uid]["peak_attributed_event_cps"]
            q=b["owners"][uid]["peak_attributed_event_cps"]
            if (p<=warning<q or q>warning and q-p>=4):
                severe.append(uid)
            if p-q>=1:
                gains.append(uid)
            if q-p>1:
                worse.append(uid)
        coverage=set(a["shown"])<=set(b["shown"]) and not set(b["missing"])-set(a["missing"])
        physical=coverage and all(a["source"][u]==b["source"][u] and a["onsets"][u]==b["onsets"][u]
             for u in set(a["shown"])&set(b["shown"])) and set(map(tuple,a["concurrent"]))<=set(map(tuple,b["concurrent"]))
        physical=physical and b["collisions"]<=a["collisions"] and not set(b["placement_conflict_owners"])-set(a["placement_conflict_owners"])
        p95a,p95b=a["rates"]["p95"],b["rates"]["p95"]
        p95delta=p95b-p95a if p95a is not None and p95b is not None else None
        pressure=b["rates"]["above_warning"]<=a["rates"]["above_warning"] and not severe and (p95delta is None or p95delta<=1)
        boundary=None
        if a["boundary"] is not None and b["boundary"] is not None:
            boundary={k:b["boundary"][k]-a["boundary"][k] for k in ("spatial","temporal")}
        results[fmt]={"protected_physical_screen":physical,"pressure_screen":pressure,
            "gained_owner_peak_ge_1":gains,"worsened_owner_peak_gt_1":worse,"new_severe":severe,
            "warning_delta":b["rates"]["above_warning"]-a["rates"]["above_warning"],
            "p95_delta":p95delta,"protected_boundary_delta":boundary,
            "sequential_overlap_delta_s":b["overlap"]["sequential_or_subthreshold"]["pair_seconds"]-
                                         a["overlap"]["sequential_or_subthreshold"]["pair_seconds"]}
    pa,pb=before["receipt"].get("pixels"),after["receipt"].get("pixels")
    pixels=None
    if pa is not None and pb is not None:
        pixels=all(y["mask_intersection_pixels"]<=x["mask_intersection_pixels"]
                   and (not x["foreground_pixels"] or y["foreground_pixels"]>0) for x,y in zip(pa,pb))
    a,b=before["metrics"]["two_render_wall_s"],after["metrics"]["two_render_wall_s"]
    return {"state":"MEASURED","formats":results,"pixel_screen":pixels,
            "control_two_render_s":a,"trial_two_render_s":b,
            "trial_plus_control_s":a+b,"cost_screen":b<=max(2*a,a+5)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--campaign",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    frozen=read(args.campaign/"freeze.json")
    campaign=read(args.campaign/"campaign.json")
    require(campaign["plan_sha256"]==file_sha(args.campaign/"freeze.json") and campaign["input_unchanged"],
            "Unbound campaign")
    path=args.root/FIXTURES/"boundary-keys.json"
    require(file_sha(path)==frozen["score_key_sha256"],"Boundary key mismatch")
    keys={r["id"]:r for r in read(path)["cases"]}
    out=[]
    for c in frozen["cases"]:
        casekey=keys.get(c["key"],{})
        folder=args.campaign/"cases"/c["key"]/"arms"
        arms={a:load_arm(folder/a,c["stem"],casekey) for a in c["arms"]}
        contrasts=[]
        for label in c["arms"]:
            ref=COMPARATORS.get(label)
            if ref in arms:
                contrasts.append({"control":ref,"candidate":label,**compare(arms[ref],arms[label])})
        for ref in ("A1","A2"):
            if ref in arms and "A3" in arms:
                contrasts.append({"control":ref,"candidate":"A3",**compare(arms[ref],arms["A3"])})
        prior_match=None
        if c["cohort"]=="exposed" and "formats" in arms.get("A3",{}):
            old=folder.parent/"slice1-reference"/"first"
            new=folder/"A3"/"first"
            prior_match={fmt:file_sha(old/(c["stem"]+".en."+fmt))==file_sha(new/(c["stem"]+".en."+fmt))
                         for fmt in ("ass","srt")}
        out.append({"case":c["key"],"cohort":c["cohort"],"family":c["family"],
                    "arms":arms,"contrasts":contrasts,"slice1_A3_physical_byte_match":prior_match})
    write(args.output,{"schema":"nemovox-83-physical-score/v1","campaign_sha256":file_sha(args.campaign/"campaign.json"),
          "results":out,"natural_independence":"PENDING_CENTRAL","production_admission":False})


if __name__=="__main__":
    main()

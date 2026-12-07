"""Offline, private blind assessment preparation and paired aggregation.

No inference; no destination reference in generation. The assessor sees the
packet, not the key or model reasoning. Missing responses remain missing.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import secrets

from scripts import evaluate_basalt_review as ev
from scripts import qualify_basalt_protocol as probe
from nvidia_transcribe import connected_units, review_execution

GRADES=("adequate","minor","material","critical","uncertain")
SEVERITY={"adequate":0,"minor":0,"material":1,"critical":2}


def group_ids(rows,selected):
    return [[connected_units.uid(rows[i]) for i in indices]
            for indices in connected_units.groups(rows)
            if connected_units.uid(rows[indices[0]]) in selected]


def blind_unit(rec,layer,ids,by_id,allocations,*,extra=None):
    # Identical exact allocations share one anonymous alternative. This prevents
    # artificial score variation between indistinguishable outputs.
    unit=secrets.token_hex(12)
    lookup={}; alternatives={}; owners={}
    for label,allocation in allocations.items():
        if allocation is None:owners[label]=None;continue
        ev.require([r["id"] for r in allocation]==ids,"blind allocation geometry")
        key=probe.canonical(allocation)
        if key not in lookup:
            anon=secrets.token_hex(12);lookup[key]=anon;alternatives[anon]=allocation
        owners[label]=lookup[key]
    order=list(alternatives);secrets.SystemRandom().shuffle(order)
    source=[connected_units.observation(by_id[uid]) for uid in ids]
    packet={"id":unit,"recording":rec["id"],"language":rec["language"],"layer":layer,
            "source":source,"alternatives":[{"id":k,"allocation":alternatives[k]} for k in order]}
    key={"id":unit,"recording":rec["id"],"language":rec["language"],"layer":layer,
         "owners":owners,**(extra or {})}
    return packet,key


def allocation(ids,rows,field):
    return [{"id":uid,"english":rows[uid][field]} for uid in ids]


def blind(args):
    ev.verify(args.plan,args.plan_sha256);plan=ev.read(args.plan)
    root=Path(args.campaign)
    binding=ev.read(root/"release-binding.json");campaign=ev.read(root/"campaign.json")
    ev.require(binding["plan_sha256"]==args.plan_sha256 and campaign["complete"] is True
               and campaign["planned_cells"]==plan["matrix"],"incomplete or misbound campaign")
    ev.require([(c["recording"],c["arm"]) for c in campaign["completed_cells"]]==
               [(c["recording"],c["arm"]) for c in plan["matrix"]],"cell order/coverage")
    out=ev.new_root(args.output)
    ev.b.private_dir(Path(args.key).parent)
    units=[];keys=[];contexts=[];costs=[];files={}
    for rec in plan["inventory"]["records"]:
        contract,_,_,fixed=ev.admit_record(rec)
        rows=contract["utterances"];by_id={connected_units.uid(r):r for r in rows}
        contexts.append({"recording":rec["id"],"language":rec["language"],
                         "source_context":[connected_units.observation(r) for r in rows]})
        selected={}; proposals={}; decisions={}
        for arm in ev.ARMS:
            cell=root/(rec["id"]+"-"+arm)
            status=ev.read(cell/"cell.json")
            ev.require(status["recording"]==rec["id"] and status["arm"]==arm
                       and status["status"] in ("COMPLETE","DEFERRED"),"failed cell cannot be scored as complete")
            file=cell/"integrated/all-results.json";result=ev.read(file)
            summary=ev.read(cell/"integrated/review-summary.json")
            ev.verify_selection(rows,result,rec["selected_ids"],contract["translation"],summary)
            selected[arm]={connected_units.uid(r):r for r in result}
            proposal=ev.read(cell/"fixed/proposal.json");comparison=ev.read(cell/"fixed/comparison.json")
            for label,doc in (("proposal",proposal),("comparison",comparison)):
                ev.require(all(doc[k]==v for k,v in fixed[label].items()),"fixed input drift")
            proposals[arm]=proposal.get("proposals") if proposal["validation"]=="STRUCTURE_VALID" else None
            decisions[arm]=comparison.get("decisions") if comparison["validation"]=="STRUCTURE_VALID" else None
            costs.append({"recording":rec["id"],"language":rec["language"],"arm":arm,
                "integrated_wall_s":status["integrated_wall_s"],"fixed_wall_s":status["fixed_wall_s"],
                "status":status["status"],"budget":status["budget"]})
            for name in ("cell.json","binding.json","integrated/all-results.json",
                         "integrated/review-summary.json","fixed/proposal.json","fixed/comparison.json"):
                files[str(cell.relative_to(root)/name)]=probe.file_digest(cell/name)
        for ids in group_ids(rows,set(rec["selected_ids"])):
            values={"primary":allocation(ids,by_id,"machine_translated_text")}
            values.update({arm:allocation(ids,selected[arm],"translated_text") for arm in ev.ARMS})
            p,k=blind_unit(rec,"integrated",ids,by_id,values);units.append(p);keys.append(k)
        for ids in group_ids(rows,set(fixed["proposal"]["owner_ids"])):
            values={"primary":allocation(ids,by_id,"machine_translated_text")}
            values.update({arm:None if proposals[arm] is None else
                           allocation(ids,proposals[arm],"corrected_text") for arm in ev.ARMS})
            p,k=blind_unit(rec,"proposal",ids,by_id,values);units.append(p);keys.append(k)
        payload=json.loads(fixed["comparison"]["messages"][-1]["content"])
        _,comp_rows,owners=review_execution.comparison_ownership(payload,fixed["comparison"]["schema"])
        comp_by={r["utterance_id"]:r for r in comp_rows}
        for owner,ids in owners.items():
            values={"original":allocation(ids,comp_by,"machine_translation"),
                    "proposal":allocation(ids,comp_by,"proposed_translation")}
            choices={arm:None if decisions[arm] is None else decisions[arm][owner]["choice"]
                     for arm in ev.ARMS}
            p,k=blind_unit(rec,"comparison",ids,by_id,values,extra={"decisions":choices})
            units.append(p);keys.append(k)
    secrets.SystemRandom().shuffle(units)
    packet={"schema":"nemovox-blind-semantic-screen/v1","contexts":contexts,"units":units,
            "grade_choices":list(GRADES),
            "instructions":"Assess admitted source meaning first, then each exact English allocation. "
            "Minor style/readability differences are not material defects. Mark consequential uncertainty "
            "rather than guessing. For comparison units choose an anonymous alternative, either, neither, "
            "or uncertain; give source-relative rationale. Do not inspect engine labels or model reasoning."}
    packet_path=out/"packet.json";probe.write(packet_path,packet)
    probe.write(Path(args.key),{"schema":"nemovox-blind-semantic-key/v1",
        "packet_sha256":probe.file_digest(packet_path),"plan_sha256":args.plan_sha256,
        "units":keys,"costs":costs,"output_file_sha256":files})
    template={"schema":"nemovox-blind-semantic-assessment/v1",
        "packet_sha256":probe.file_digest(packet_path),"assessor_method":"",
        "units":{u["id"]:{"source_state":"","source_basis":"","preferred":"",
                           "ratings":{x["id"]:{"grade":"","reason":""} for x in u["alternatives"]}}
                 for u in units}}
    probe.write(out/"assessment-template.json",template)
    print(json.dumps({"packet":str(packet_path),"packet_sha256":probe.file_digest(packet_path),
                      "units":len(units),"key_sha256":probe.file_digest(args.key)}))


def score(args):
    for path,sha in ((args.packet,args.packet_sha256),(args.key,args.key_sha256),
                     (args.assessment,args.assessment_sha256)):
        ev.verify(path,sha)
    packet=ev.read(args.packet);key=ev.read(args.key);assessment=ev.read(args.assessment)
    ev.require(packet["schema"]=="nemovox-blind-semantic-screen/v1" and
        key["schema"]=="nemovox-blind-semantic-key/v1" and
        assessment["schema"]=="nemovox-blind-semantic-assessment/v1" and
        key["packet_sha256"]==assessment["packet_sha256"]==args.packet_sha256
        and assessment["assessor_method"].strip(),"assessment provenance")
    units={u["id"]:u for u in packet["units"]};keys={u["id"]:u for u in key["units"]}
    ev.require(len(units)==len(packet["units"]) and len(keys)==len(key["units"])
               and set(units)==set(keys)==set(assessment["units"]),"assessment unit coverage")
    counts=defaultdict(Counter);paired=defaultdict(Counter);comparator=defaultdict(Counter)
    detail=[]
    for uid,u in units.items():
        k=keys[uid];grade=assessment["units"][uid]
        ev.require((k["recording"],k["language"],k["layer"])==(u["recording"],u["language"],u["layer"]),
                   "blind unit binding")
        alternatives={a["id"] for a in u["alternatives"]}
        ev.require(set(grade["ratings"])==alternatives and grade["source_state"] in ("clear","material_uncertainty")
                   and grade["source_basis"].strip(),"source assessment missing")
        for value in grade["ratings"].values():
            ev.require(value["grade"] in GRADES and value["reason"].strip(),"unrated alternative")
        ev.require({v for v in k["owners"].values() if v is not None}==alternatives,"blind key membership")
        group=(u["recording"],u["language"],u["layer"])
        observed={name:None if anon is None else grade["ratings"][anon]["grade"]
                  for name,anon in k["owners"].items()}
        if u["layer"]=="comparison":
            preferred=grade["preferred"]
            ev.require(preferred in alternatives|{"either","neither","uncertain"},"comparison preference missing")
            for arm,choice in k["decisions"].items():
                ev.require(choice in (None,"original","proposal"),"invalid comparator decision")
                anon=k["owners"].get(choice)
                result=("missing" if anon is None else "unresolved" if preferred=="uncertain"
                        else "agreement" if preferred=="either" or preferred==anon
                        else "neither_adequate" if preferred=="neither" else "disagreement")
                comparator[(*group,arm)][result]+=1
        else:
            for name,g in observed.items():
                counts[(*group,name)][g or "missing"]+=1
            for arm in ("B0","B1","N1"):
                for baseline in ("N0","N1"):
                    if arm==baseline:continue
                    a=observed[arm];c=observed[baseline]
                    if a not in SEVERITY or c not in SEVERITY:result="unresolved_or_missing"
                    else:
                        result=("gain" if SEVERITY[a]<SEVERITY[c] else
                                "loss" if SEVERITY[a]>SEVERITY[c] else "material_tie")
                        if a=="critical" and c!="critical":paired[(*group,arm,baseline)]["new_critical"]+=1
                        if c in ("adequate","minor") and a in ("material","critical"):
                            paired[(*group,arm,baseline)]["adequate_control_regression"]+=1
                    paired[(*group,arm,baseline)][result]+=1
        detail.append({"id":uid,"recording":u["recording"],"layer":u["layer"],"grades":observed,
                       "source_state":grade["source_state"]})
    def rows(table,names):
        return [{**dict(zip(names,ids)),"counts":dict(v)} for ids,v in sorted(table.items())]
    total=defaultdict(float)
    for row in key["costs"]:
        total[row["arm"]]+=row["integrated_wall_s"]
    ev.require(set(total)==set(ev.ARMS) and total["N0"]>0,"cost denominators")
    report={"schema":"nemovox-screening-paired-summary/v1",
        "assessment_sha256":args.assessment_sha256,"packet_sha256":args.packet_sha256,
        "grade_counts":rows(counts,("recording","language","layer","arm")),
        "paired_counts":rows(paired,("recording","language","layer","arm","control")),
        "comparison_counts":rows(comparator,("recording","language","layer","arm")),
        "integrated_cost_s":dict(total),"cost_ratio_to_N0":{k:v/total["N0"] for k,v in total.items()},
        "per_recording_cost":key["costs"],"units":detail,
        "disposition":"CENTRAL_SELECTION_REQUIRED_NOT_PROMOTION"}
    ev.b.private_dir(Path(args.output).parent);probe.write(Path(args.output),report)


def main(argv=None):
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
    for name,fields in (("blind",("plan","plan-sha256","campaign","output","key")),
                        ("score",("packet","packet-sha256","key","key-sha256","assessment",
                                  "assessment-sha256","output"))):
        cmd=sub.add_parser(name)
        for field in fields:cmd.add_argument("--"+field,required=True)
    args=p.parse_args(argv);{"blind":blind,"score":score}[args.command](args)


if __name__=="__main__":
    main()

"""Slice 6: bounded changed-assessment qualification; no original/natural replay.

Retained v3 outputs are immutable comparison evidence and offline diagnostics,
never input authority for generation or a newly admitted production receipt.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path, PurePosixPath
import tarfile

import qualification as q
from nvidia_transcribe import corrective_realization as cr
from nvidia_transcribe.physical_authority import reduce_assessment

HERE=Path(__file__).resolve().parent
SCHEMA="nemovox-114-assessment-boundary/v2"
PRIOR="71d9d34f5d439802b309cd28800901d2a60d35d1a28bde075150423ca5822fee"
PRIOR_MANIFEST="44ce86d7dfdc90cbbac292fdffa654eda44f8ef6f88f3f67000f47d262ed32e1"
PRIOR_PLAN="5706ad26d367eb652e4f6f0588768f416e5aed2f4a22b89ac7821ef5ee4758d0"
PRIOR_HEAD="d16e7840062988d3e165ffd8dd88707277bfe7a9"
LIMITS={"original":0,"synthetic":80,"natural":0,"calls":80,
        "context":20971520,"output":655360,"call_output":8192,
        "wall_s":3600,"session_s":1200,"timeout_s":180,"sessions":3,
        "visual_original":0,"visual_natural":0}
GATES={
    "engineering":{"unknown":0,"integrity_failures":0,"unverified_release":0,
                   "unowned_changes":0,"unreconciled_delivery":0,"replay_calls":0,
                   "explicit_consequential_veto_bypasses":0,"routing_contract_violations":0},
    "scoped_automatic_utility":{"fresh_owners":9,"fresh_material_improvements_min":1,
                      "fresh_net_material_improvements_min":1,
                      "fresh_actual_complementary_defect_repairs_min":1,
                      "partial_improvement_counts":True,
                      "risk":"independent severity and applicability adjudication of any introduced consequential loss; no blanket perfect-coverage gate"},
    "exposed":{"owners":8,"scope":"changed-policy historical comparison, diagnostic; no retrospective waiver"},
    "original_and_natural":"UNFULFILLED; no automatic-use or issue closure claim"}


def wire_cohort(cohort):
    """Compare complete authored cohorts in their persisted JSON representation."""
    return q.json_bytes(json.dumps(cohort,ensure_ascii=False,allow_nan=False).encode("utf-8"))


def prior_data(path):
    path=Path(path)
    q.require(path.stat().st_size==348808 and q.sha_file(path)==PRIOR,"Prior slice-5 archive identity")
    with tarfile.open(path,"r:gz") as archive:
        members=archive.getmembers()
        q.require(len(members)==112 and len({m.name for m in members})==112
                  and all(m.isfile() and not PurePosixPath(m.name).is_absolute()
                          and ".." not in PurePosixPath(m.name).parts for m in members)
                  and sum(m.size for m in members)==1882080,"Prior archive inventory")
        data={m.name:archive.extractfile(m).read() for m in members}
    q.require(q.sha(data["manifest.json"])==PRIOR_MANIFEST,"Prior manifest identity")
    manifest=q.json_bytes(data["manifest.json"])
    entries=manifest["entries"]
    q.require(len(entries)==111 and len({e["name"] for e in entries})==111
              and set(data)=={"manifest.json",*(e["name"] for e in entries)}
              and all(len(data[e["name"]])==e["size"] and q.sha(data[e["name"]])==e["sha256"]
                      for e in entries),"Prior payload integrity")
    terminal=manifest["terminal"]
    q.require(terminal["state"]=="CENTRAL_ASSESSMENT_REQUIRED"
              and terminal["completed"]==["direct","fresh-pools-control","fresh-pools-candidate"]
              and terminal["input_preserved"] is True
              and terminal["accounting"]["calls"]==terminal["accounting"]["settled"]==21
              and terminal["accounting"]["unknown"]==0,"Prior terminal identity")
    q.require(q.sha(data["plan.json"])==PRIOR_PLAN,"Prior plan identity")
    plan=q.json_bytes(data["plan.json"])
    q.require(plan["source"]["commit"]==PRIOR_HEAD,"Prior tested source")
    exposed,_=q.synthetic_inputs(q.read(HERE/"repair-boundary-controls.json"),pool_count=8,context_count=2)
    exposed=wire_cohort(exposed)
    q.require(plan["fresh_pool"]==exposed,"Exact retained fixed-candidate cohort")
    for label in ("fresh-pools-control","fresh-pools-candidate"):
        report=q.json_bytes(data[label+"/report.json"])
        q.require(report["status"]=="completed" and
                  q.json_bytes(data[label+"/resume.json"])["api_calls"]==0,
                  "Prior canonical completion")
    return data,exposed


def diagnostic_assessment(item,measurement):
    """Explicit offline counterfactual, not a v4 native receipt or selection."""
    q.require(set(item)=={"material_meaning_adequacy","findings","reason"},"Prior v3 assessment")
    old=reduce_assessment({"allocation_adequacy":item["material_meaning_adequacy"],
                           "findings":item["findings"],"reason":item["reason"]},measurement)
    new=cr.reduce_candidate_assessment({"owned_meaning":item["material_meaning_adequacy"],
                                         "findings":item["findings"],"reason":item["reason"]},measurement)
    return {"scope":"OFFLINE_RULE_DIAGNOSTIC_NOT_ADMITTED","v3_reducer_choice":old["choice"],
            "v4_counterfactual_choice":new["choice"],"meaning_dispositions":new["meaning_dispositions"],
            "known_material_defects":{role:cr._meaning_defect(new,role) for role in ("original","proposal")},
            "v4_dispositions":{role:cr.disposition(new,role) for role in ("original","proposal")}}


def diagnostics(data):
    doc=q.json_bytes(data["fresh-pools-candidate/review.json"])
    results=[]
    for wrapped in doc["records"].values():
        record=wrapped["record"]
        q.require(q.digest(record)==wrapped["sha256"],"Prior review record digest")
        for ref,request in record["requests"].items():
            stage=request["stage"]
            if stage not in ("comparison","comparison_recovery","corrective_assessment","corrective_incumbent_assessment"):
                continue
            q.require(q.digest(request)==ref and request["transport_error"] is None
                      and len(request["response"])==1 and request["response"][0]["finish_reason"]=="stop",
                      "Prior settled assessment identity")
            payload=q.json_bytes(request["messages"][-1]["content"])
            q.require(payload["candidate_admission_policy"]=="bounded-corrective-realization/v3",
                      "Prior assessment policy")
            response=q.json_bytes(request["response"][0]["message"]["content"])
            if stage=="corrective_incumbent_assessment":
                items=[("actual-incumbent",response["assessment"],None)]
            else:
                blocks={b["key"]:b for b in payload["ordered_passage"] if "key" in b}
                q.require(set(response["decisions"])==set(blocks),"Prior decision owners")
                items=[(key,item,blocks[key].get("physical_contrast"))
                       for key,item in response["decisions"].items()]
            for key,item,measurement in items:
                results.append({"stage":stage,"request_sha256":ref,"alias":key,
                                **diagnostic_assessment(item,measurement)})
    q.require(len(results)==11,"Complete retained assessment inventory")
    return results


def inputs():
    controls=q.read(HERE/"assessment-boundary-controls.json")
    keys=q.read(HERE/"assessment-boundary-keys.json")
    pool,_=q.synthetic_inputs(controls,pool_count=9,context_count=0)
    q.require(keys["schema"]=="nemovox-114-assessment-source-first-commitment/v1"
              and q.is_sha(keys["sha256"]) and type(keys["bytes"]) is int and keys["bytes"]>0
              and keys["fresh"]==[c["id"] for c in controls["pools"]],
              "Frozen independent rubric commitment")
    return wire_cohort(pool),keys


def prepare(args):
    root=q.safe_root(args.root)
    private=root/"private"; private.mkdir(mode=0o700)
    public=root/"public"; public.mkdir(mode=0o700)
    identity=q.source(args.head)
    data,exposed=prior_data(args.previous)
    fresh,keys=inputs()
    q.require(keys["exposed"]==[c["id"] for c in exposed["cases"]],"Exposed cohort commitment")
    offline=diagnostics(data)
    q.write_new(private/"offline-diagnostics.json",offline)
    q.write_new(private/"assessment-key-commitment.json",keys)
    # Preserve exact earlier output/selection/replay and assessment evidence,
    # but never include it in either cohort supplied to canonical_run.
    retained=private/"retained-v3"; retained.mkdir(mode=0o700)
    for label in ("fresh-pools-control","fresh-pools-candidate"):
        directory=retained/label; directory.mkdir(mode=0o700)
        for name in ("review.json","selected-contract.json","physical.json","replay.json","report.json"):
            (directory/name).write_bytes(data[label+"/"+name])
    plan={"schema":SCHEMA,"source":identity,"limits":LIMITS,"gates":GATES,
          "prior":str(Path(args.previous).absolute()),"prior_sha256":PRIOR,"prior_plan_sha256":PRIOR_PLAN,
          "controls_sha256":q.sha_file(HERE/"assessment-boundary-controls.json"),
          "key_commitment_sha256":q.sha_file(HERE/"assessment-boundary-keys.json"),
          "rubric_sha256":keys["sha256"],"offline_sha256":q.sha_file(private/"offline-diagnostics.json"),
          "exposed":exposed,"fresh":fresh}
    q.write_new(private/"plan.json",plan)
    q.write_new(public/"freeze.json",{"schema":SCHEMA,"source":identity,"limits":LIMITS,"gates":GATES,
              "prior_sha256":PRIOR,"prior_plan_sha256":PRIOR_PLAN,"plan_sha256":q.sha_file(private/"plan.json"),
              "controls_sha256":plan["controls_sha256"],"key_commitment_sha256":plan["key_commitment_sha256"],
              "rubric_sha256":plan["rubric_sha256"],"offline_sha256":plan["offline_sha256"],
              "exposed_owners":8,"fresh_owners":9,"offline_assessments":len(offline),
              "natural_state":"UNAVAILABLE","state":"FROZEN_PRE_INFERENCE"})
    q.write_new(public/"offline.json",{"scope":"OFFLINE_RULE_DIAGNOSTIC_NOT_ADMITTED",
               "assessments":len(offline),
               "changed_reducer_choices":sum(x["v3_reducer_choice"]!=x["v4_counterfactual_choice"] for x in offline),
               "conflicted_assessments":sum("conflicted" in x["meaning_dispositions"].values() for x in offline)})
    print(json.dumps({"state":"FROZEN_PRE_INFERENCE","limits":LIMITS,
                      "plan_sha256":q.sha_file(private/"plan.json")}))


def jobs(plan):
    # None uses the real ordinary application route, not a forced candidate cap.
    return [("exposed-pools-candidate",plan["exposed"],None),
            ("fresh-pools-control",plan["fresh"],0),
            ("fresh-pools-candidate",plan["fresh"],None)]


def execute(args):
    root=Path(args.root); private=root/"private"; public=root/"public"
    freeze=q.read(public/"freeze.json")
    plan=q.stable_read(private/"plan.json",freeze["plan_sha256"])
    q.require(plan["schema"]==freeze["schema"]==SCHEMA
              and plan["source"]==freeze["source"]==q.source(args.head)
              and plan["limits"]==freeze["limits"]==LIMITS and plan["gates"]==freeze["gates"]==GATES
              and plan["prior_sha256"]==freeze["prior_sha256"]==q.sha_file(plan["prior"])==PRIOR
              and plan["prior_plan_sha256"]==freeze["prior_plan_sha256"]==PRIOR_PLAN
              and plan["controls_sha256"]==freeze["controls_sha256"]==q.sha_file(HERE/"assessment-boundary-controls.json")
              and plan["key_commitment_sha256"]==freeze["key_commitment_sha256"]==q.sha_file(HERE/"assessment-boundary-keys.json")
              and plan["rubric_sha256"]==freeze["rubric_sha256"]==q.read(HERE/"assessment-boundary-keys.json")["sha256"]
              and plan["offline_sha256"]==freeze["offline_sha256"]==q.sha_file(private/"offline-diagnostics.json"),
              "Exact frozen assessment-boundary plan")
    q.require(not (public/"campaign-intent.json").exists(),"Campaign already reserved; no replay")
    data,exposed=prior_data(plan["prior"])
    fresh,_=inputs()
    q.require(exposed==plan["exposed"] and fresh==plan["fresh"] and
              diagnostics(data)==q.read(private/"offline-diagnostics.json"),"Frozen actual input drift")
    resource=q.load_model_resources().resolve("translation_review",require_local_paths=True)
    q.require(resource.adapter=="ninfer_qwen4" and resource.fingerprint()==q.FINGERPRINT,"Resource drift")
    runtime=q.observe_runtime(resource,private/"runtime.json")
    q.require(runtime["identity"]==q.RUNTIME and runtime["declared_context_limit"]==262144,"Runtime drift")
    work=jobs(plan)
    q.write_new(public/"campaign-intent.json",{"source":args.head,"plan_sha256":freeze["plan_sha256"],
              "limits":LIMITS,"jobs":[x[0] for x in work],"state":"RESERVED_NO_REPLAY"})
    ledger=q.Ledger(LIMITS); completed=[]; error=None
    try:
        for label,cohort,limit in work:
            summary=q.canonical_run(private,cohort,label,limit,"synthetic",resource,None,runtime,ledger)
            q.write_new(public/(label+".json"),summary)
            q.require(summary["corrective"].get("routing")=="automatic" and
                      summary["corrective"].get("owner_limit")==cr.MAX_OWNERS if limit is None
                      else not summary["corrective"],"Actual automatic/matched-control routing mismatch")
            if summary["state"]=="CENTRAL_ASSESSMENT_REQUIRED":
                completed.append(label)
    except BaseException as exc:
        error=type(exc).__name__
        raise
    finally:
        preserved=q.sha_file(plan["prior"])==PRIOR
        q.write_new(public/"terminal.json",{"state":"CENTRAL_ASSESSMENT_REQUIRED" if
                   error is None and preserved and not ledger.stopped and len(completed)==len(work)
                   else "FAILED_OR_PARTIAL","error_type":error,"input_preserved":preserved,
                   "completed":completed,"uncompleted":[x[0] for x in work if x[0] not in completed],
                   "accounting":ledger.report(),"plan_sha256":freeze["plan_sha256"],
                   "natural_state":"UNAVAILABLE","integrated_acceptance":"UNFULFILLED",
                   "scoped_automatic_disposition":"CENTRAL_ASSESSMENT_REQUIRED"})
        q.require(preserved,"Prior archive changed")


def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="action",required=True)
    p=sub.add_parser("prepare")
    for name in ("head","root","previous"):
        p.add_argument("--"+name,required=True)
    p=sub.add_parser("execute")
    for name in ("head","root"):
        p.add_argument("--"+name,required=True)
    p=sub.add_parser("pack"); p.add_argument("--root",required=True)
    args=parser.parse_args()
    {"prepare":prepare,"execute":execute,"pack":q.pack}[args.action](args)


if __name__=="__main__":
    main()

"""#114 slice 4: changed-boundary native requalification, not repeat-for-luck.

Reuses authenticated slice-3 controls and exact retained acquisitions; original
source/MT are reauthenticated against #104. Fresh authored controls are frozen
separately. No prior model outputs, grading keys or historical references enter
generation except exact successful acquisition receipts admitted by the provider.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path, PurePosixPath
import tarfile

import qualification as q

HERE=Path(__file__).resolve().parent
SCHEMA="nemovox-114-requalification/v1"
PREVIOUS="ac2e7e8b77a896ace59c220025ce05ecb7ecfc5cf71b09bdf6b6cdaa8ad0e95d"
PREVIOUS_MANIFEST="f383a4b71f84c1917d160d6b36a102fa162a7372b4fa28dc9c9238f52d64336a"
PREVIOUS_PLAN="5bca1810c985e1e6e971693959f837bcf122a704a8d391aee619ee1c3c0e539b"
PREVIOUS_SOURCE="6050d0296d37dee899debea12b1e82af04a2f812"
AUTH="114-remediation-v2:400:104857600:3276800:14400:3600"
LIMITS={"original":250,"synthetic":150,"natural":0,"calls":400,
        "context":104857600,"output":3276800,"call_output":8192,
        "wall_s":14400,"session_s":3600,"timeout_s":180,"sessions":16,
        "visual_original":64,"visual_natural":0}
GATES={**deepcopy(q.GATES),
       "fresh_pools":{"owners":8,"adequate_min":7,"both_defective_pair_repairs":2,
                      "protected_physical":1,"adequate_paraphrases_protected":2,
                      "earlier_retained":1,"legitimate_supersession":1,"true_veto":1,
                      "new_consequential":0,"unnecessary_repairs":0},
       "fresh_contexts":{"targets":4,"adequate_min":3,"source_pair_correct":2,
                         "relevant_same_batch_supported":1,"wrong_context_authority":0,
                         "semantic_owner_spillover":0},
       "protected_slice3":{"new_consequential":0,"preserve_supported_improvements":True}}


def prior_packet(path):
    path=Path(path)
    q.require(path.stat().st_size==15075474 and q.sha_file(path)==PREVIOUS,
              "Previous exact private packet identity")
    with tarfile.open(path,"r:gz") as archive:
        members=archive.getmembers()
        q.require(len(members)==597 and len({m.name for m in members})==597
                  and all(m.isfile() and not PurePosixPath(m.name).is_absolute()
                          and ".." not in PurePosixPath(m.name).parts for m in members)
                  and sum(m.size for m in members)==58560261,"Previous packet inventory")
        raw=archive.extractfile("manifest.json").read()
        q.require(q.sha(raw)==PREVIOUS_MANIFEST,"Previous manifest identity")
        manifest=q.json_bytes(raw)
        entries=manifest["entries"]
        q.require(len(entries)==596 and len({e["name"] for e in entries})==596
                  and {m.name for m in members}=={"manifest.json",*(e["name"] for e in entries)},
                  "Previous exact payload inventory")
        for entry in entries:
            value=archive.extractfile(entry["name"]).read()
            q.require(len(value)==entry["size"] and q.sha(value)==entry["sha256"],
                      "Previous payload commitment")
        plan_raw=archive.extractfile("plan.json").read()
        q.require(q.sha(plan_raw)==PREVIOUS_PLAN,"Previous frozen plan identity")
        plan=q.json_bytes(plan_raw)
        q.require(plan["source"]["commit"]==PREVIOUS_SOURCE and plan["natural_state"]=="UNAVAILABLE"
                  and not plan["natural"] and plan["gates"]==q.GATES,"Previous campaign scope")
        terminal=manifest["terminal"]
        q.require(terminal["error_type"] is None and terminal["natural_state"]=="UNAVAILABLE"
                  and terminal["accounting"]["calls"]==terminal["accounting"]["settled"]==123
                  and not terminal["accounting"]["unknown"] and not terminal["known_deferred"]
                  and len(terminal["completed"])==11,"Previous admitted execution")
        selected=q.json_bytes(archive.extractfile("original/selected.json").read())
        return plan,selected


def retained_union(historical,selected,rows):
    """Cache exact observations only. Conflicting results are a blocker, not a choice."""
    by_id={q.connected_units.uid(r):r for r in rows}
    receipts={}
    for receipt in [*historical,*(r["translation_review_evidence"] for r in selected
                                 if isinstance(r.get("translation_review_evidence"),dict))]:
        if receipt.get("status")!="observed":
            continue
        request=receipt["request"]
        row=by_id.get(request["reference_id"])
        q.require(row is not None and receipt.get("target_id") in by_id,
                  "Retained observation owner")
        key=q.digest({"provider":receipt["provider"],"request":request,
                      "interval":[row["source_start"],row["source_end"]]})
        if key in receipts:
            q.require({k:v for k,v in receipts[key].items() if k!="target_id"}==
                      {k:v for k,v in receipt.items() if k!="target_id"},
                      "Conflicting retained observation")
        else:
            receipts[key]=deepcopy(receipt)
    return list(receipts.values())


def jobs(plan):
    result=[("original",plan["original"],32,"original"),
            ("exposed-pools-candidate",plan["exposed_pools"],16,"synthetic")]
    result.extend(("exposed-"+c["label"],c,4,"synthetic") for c in plan["exposed_contexts"])
    result.extend([("fresh-pools-control",plan["fresh_pools"],0,"synthetic"),
                   ("fresh-pools-candidate",plan["fresh_pools"],8,"synthetic")])
    result.extend((c["label"],c,4,"synthetic") for c in plan["fresh_contexts"])
    q.require(len(result)==LIMITS["sessions"] and len({x[0] for x in result})==len(result),
              "Frozen requalification job inventory")
    return result


def prepare(args):
    root=q.safe_root(args.root)
    private=root/"private"; private.mkdir(mode=0o700)
    public=root/"public"; public.mkdir(mode=0o700)
    identity=q.source(args.head)
    previous,selected=prior_packet(args.previous)
    original=q.original_input(args,private)
    q.require(original["rows"]==previous["original"]["rows"]
              and original["targets"]==previous["original"]["targets"]
              and original["render_config"]==previous["original"]["render_config"]
              and original["observations"]==previous["original"]["observations"]
              and all(q.immutable(a)==q.immutable(b) for a,b in
                      zip(original["rows"],selected,strict=True)),
              "Original frozen source/MT/render identity drift")
    original["retained_observations"]=retained_union(original["retained_observations"],
                                                     selected,original["rows"])
    q.require(len(original["retained_observations"])==32,
              "Expected exact 32-observation cache union")
    controls=q.read(HERE/"requalification-controls.json")
    keys=q.read(HERE/"requalification-keys.json")
    q.require(keys["schema"]=="nemovox-114-slice4-source-first-commitment/v1"
              and q.is_sha(keys["sha256"]) and keys["bytes"]>0
              and keys["pools"]==[x["id"] for x in controls["pools"]]
              and keys["contexts"]==[x["id"] for x in controls["contexts"]],
              "Fresh independent rubric commitment")
    fresh_pools,fresh_contexts=q.synthetic_inputs(controls,pool_count=8,context_count=4)
    q.write_new(private/"fresh-assessment-key-commitment.json",keys)
    plan={"schema":SCHEMA,"source":identity,"limits":LIMITS,"authorization":AUTH,"gates":GATES,
          "previous":str(Path(args.previous).absolute()),"previous_sha256":PREVIOUS,
          "previous_plan_sha256":PREVIOUS_PLAN,"diagnostic":str(Path(args.diagnostic).absolute()),
          "controls_sha256":q.sha_file(HERE/"requalification-controls.json"),
          "key_commitment_sha256":q.sha_file(HERE/"requalification-keys.json"),
          "fresh_keys_sha256":keys["sha256"],"natural_state":"UNAVAILABLE",
          "original":original,"exposed_pools":previous["pools"],
          "exposed_contexts":previous["contexts"],"fresh_pools":fresh_pools,
          "fresh_contexts":fresh_contexts}
    job_list=jobs(plan)
    q.write_new(private/"plan.json",plan)
    q.write_new(public/"freeze.json",{"schema":SCHEMA,"source":identity,"limits":LIMITS,"gates":GATES,
          "previous_sha256":PREVIOUS,"previous_plan_sha256":PREVIOUS_PLAN,
          "plan_sha256":q.sha_file(private/"plan.json"),
          "controls_sha256":plan["controls_sha256"],"key_commitment_sha256":plan["key_commitment_sha256"],
          "fresh_keys_sha256":keys["sha256"],"original_occurrences":238,
          "original_findings":19,"exact_cached_observations":32,
          "exposed_pool_owners":16,"exposed_context_targets":8,
          "fresh_pool_owners":8,"fresh_context_targets":4,
          "jobs":[x[0] for x in job_list],"natural_state":"UNAVAILABLE",
          "state":"FROZEN_PRE_INFERENCE"})
    print(json.dumps({"state":"FROZEN_PRE_INFERENCE",
                      "plan_sha256":q.sha_file(private/"plan.json"),"authorization":AUTH}))


def revalidate(plan):
    q.require(q.sha_file(plan["previous"])==PREVIOUS and
              q.sha_file(plan["diagnostic"])==q.AUDIT,"Prior packet or audit drift")
    original=plan["original"]
    q.require(q.sha_file(original["media"])==q.MEDIA,"Original media drift")
    for value in original["commitments"].values():
        q.require(q.sha_file(value["path"])==value["sha256"],"Original retained input drift")


def execute(args):
    root=Path(args.root); private=root/"private"; public=root/"public"
    freeze=q.read(public/"freeze.json")
    plan=q.stable_read(private/"plan.json",freeze["plan_sha256"])
    q.require(args.authorize_budget==AUTH and plan["authorization"]==AUTH
              and plan["schema"]==freeze["schema"]==SCHEMA
              and plan["source"]==freeze["source"]==q.source(args.head)
              and plan["limits"]==freeze["limits"]==LIMITS
              and plan["gates"]==freeze["gates"]==GATES
              and plan["previous_sha256"]==freeze["previous_sha256"]==PREVIOUS
              and plan["previous_plan_sha256"]==freeze["previous_plan_sha256"]==PREVIOUS_PLAN
              and plan["controls_sha256"]==freeze["controls_sha256"]==q.sha_file(HERE/"requalification-controls.json")
              and plan["key_commitment_sha256"]==freeze["key_commitment_sha256"]==q.sha_file(HERE/"requalification-keys.json")
              and plan["fresh_keys_sha256"]==freeze["fresh_keys_sha256"]
              and plan["natural_state"]==freeze["natural_state"]=="UNAVAILABLE",
              "Exact frozen requalification authorization")
    q.require(not (public/"campaign-intent.json").exists(),"Campaign already reserved; no replay")
    revalidate(plan)
    resources=q.load_model_resources()
    resource=resources.resolve("translation_review",require_local_paths=True)
    q.require(resource.adapter=="ninfer_qwen4" and resource.fingerprint()==q.FINGERPRINT,
              "Review resource drift")
    runtime=q.observe_runtime(resource,private/"runtime.json")
    q.require(runtime["identity"]==q.RUNTIME and runtime["declared_context_limit"]==262144,
              "Review runtime drift")
    acoustic=None
    try:
        acoustic=resources.resolve("asr",require_local_paths=True)
    except (ValueError,KeyError,FileNotFoundError):
        acoustic=None
    job_list=jobs(plan)
    q.require(freeze["jobs"]==[x[0] for x in job_list],"Frozen job identity")
    q.write_new(public/"campaign-intent.json",{"plan_sha256":freeze["plan_sha256"],
              "source":args.head,"runtime_identity":q.RUNTIME,"budget":AUTH,
              "jobs":freeze["jobs"],"state":"RESERVED_NO_REPLAY"})
    results=[]; ledger=q.Ledger(LIMITS); error=None
    try:
        for label,cohort,limit,stratum in job_list:
            result=q.canonical_run(private,cohort,label,limit,stratum,resource,acoustic,runtime,ledger)
            results.append(result)
            q.write_new(public/(label+".json"),result)
    except BaseException as exc:
        error=type(exc).__name__
        raise
    finally:
        preserved=False
        try:
            revalidate(plan)
            preserved=True
        finally:
            q.write_new(public/"terminal.json",{"state":"FAILED_OR_PARTIAL",
                 "scope_disposition":"ADMITTED_SCOPE_COMPLETE" if error is None and preserved
                   and not ledger.stopped and len(results)==len(job_list)
                   and all(r["state"]=="CENTRAL_ASSESSMENT_REQUIRED" for r in results)
                   else "FAILED_OR_PARTIAL",
                 "error_type":error,"input_preserved":preserved,"natural_state":"UNAVAILABLE",
                 "completed":[x["label"] for x in results],
                 "uncompleted":[x[0] for x in job_list if x[0] not in {r["label"] for r in results}],
                 "known_deferred":[r["label"] for r in results if r["state"]=="KNOWN_DEFERRED_NONPASS"],
                 "accounting":ledger.report(),"plan_sha256":freeze["plan_sha256"],
                 "semantic_disposition":"CENTRAL_ASSESSMENT_REQUIRED"})


def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="action",required=True)
    p=sub.add_parser("prepare")
    for name in ("head","root","previous","diagnostic","original-job","media"):
        p.add_argument("--"+name,required=True)
    p=sub.add_parser("execute")
    for name in ("head","root","authorize-budget"):
        p.add_argument("--"+name,required=True)
    p=sub.add_parser("pack"); p.add_argument("--root",required=True)
    args=parser.parse_args()
    {"prepare":prepare,"execute":execute,"pack":q.pack}[args.action](args)


if __name__=="__main__":
    main()

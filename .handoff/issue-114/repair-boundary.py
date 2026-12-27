"""#114 slice 5: narrow repair-representation qualification.

Exposed direct generation comparison on exact retained v2 inputs (not replay
or retroactive admission). Fresh authored direct writing controls and actual
canonical fixed-pool control/candidate delivery. No audio, image acquisition,
ASR, MT, natural cohort or full original-episode review.
"""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path, PurePosixPath
import tarfile

import qualification as q
from nvidia_transcribe import corrective_realization as cr

HERE=Path(__file__).resolve().parent
SCHEMA="nemovox-114-repair-boundary/v1"
PRIOR="ac8c6c1666fc28f11729c36a7f5eecbb361de720048fc1b6c862eb3504fb62a3"
PRIOR_MANIFEST="92335211a74323620f13388641a868d27370c480067e29406683a1bf06ccd91a"
PRIOR_PLAN="06fc9b9b78cf73c499cecefa86afd8d3834c0e09e1a469d90152595c15889b09"
PRIOR_HEAD="262eba05e575f5179c7cbfc4ff6bf68ae4dd5bcf"
OLD_JOBS=("original","exposed-pools-candidate","fresh-pools-candidate")
AUTH="114-repair-boundary-v3:80:20971520:655360:5400:1800"
LIMITS={"original":2,"synthetic":78,"natural":0,"calls":80,
        "context":20971520,"output":655360,"call_output":8192,
        "wall_s":5400,"session_s":1800,"timeout_s":180,"sessions":3,
        "visual_original":0,"visual_natural":0}
GATES={"exposed":{"cases":10,"settled_invalid":0,"recovered_invalid_cases_min":3,
                  "previous_good_preserved":2,"new_consequential":0,
                  "no_unjustified_new_candidate":True},
       "fresh_writing":{"cases":2,"valid_responses":2,"supported_relevant_alias":1,
                        "unrelated_authority_violations":0,"new_consequential":0},
       "fresh_pool":{"owners":8,"adequate_min":8,"required_repairs":4,
                     "protected_controls":4,"unjustified_generation":0,
                     "introduced_consequential":0,"settled_invalid":0},
       "structural":{"unknown":0,"errors":0,"unverified_release":0,
                     "unowned_changes":0,"unreconciled_delivery":0,"replay_calls":0},
       "scope":"generation boundary and fresh canonical delivery only; original full and natural gates unfulfilled"}


def project_retained(request, members):
    # Only the original source, evidence, actual alternatives and diagnoses
    # from the v2 request enter generation. Never include its response.
    payload=q.json_bytes(request["messages"][-1]["content"])
    q.require(payload["candidate_admission_policy"]=="bounded-corrective-realization/v2"
              and payload["corrective_context"]["policy"]=="bounded-corrective-realization/v2"
              and payload["corrective_context"]["members"]==members
              and list(payload["allocation_keys"].values())==members,
              "Retained repair input identity")
    # Preserve the prior assessment policy marker: this is a diagnostic
    # comparison on its exact inputs, not a v3 checkpoint or live admission.
    messages,schema=cr._repair_projection(payload,members)
    projected=q.json_bytes(messages[-1]["content"])
    q.require({k:v for k,v in projected.items()
               if k not in ("owned_source_binding","writing_references")}==payload,
              "Unexpected change to frozen exposed input")
    return messages,schema


def prior_cases(path):
    path=Path(path)
    q.require(path.stat().st_size==18116294 and q.sha_file(path)==PRIOR,
              "Prior private archive identity")
    with tarfile.open(path,"r:gz") as archive:
        members=archive.getmembers()
        q.require(len(members)==793 and len({m.name for m in members})==793
                  and all(m.isfile() and not PurePosixPath(m.name).is_absolute()
                          and ".." not in PurePosixPath(m.name).parts for m in members)
                  and sum(m.size for m in members)==66938876,"Prior archive inventory")
        raw=archive.extractfile("manifest.json").read()
        q.require(q.sha(raw)==PRIOR_MANIFEST,"Prior manifest identity")
        manifest=q.json_bytes(raw); entries=manifest["entries"]
        q.require(len(entries)==596+196 and len({e["name"] for e in entries})==792
                  and {m.name for m in members}=={"manifest.json",*(e["name"] for e in entries)},
                  "Prior payload inventory")
        for e in entries:
            value=archive.extractfile(e["name"]).read()
            q.require(len(value)==e["size"] and q.sha(value)==e["sha256"],"Prior payload digest")
        raw=archive.extractfile("plan.json").read()
        q.require(q.sha(raw)==PRIOR_PLAN and q.json_bytes(raw)["source"]["commit"]==PRIOR_HEAD,
                  "Prior plan identity")
        terminal=manifest["terminal"]
        q.require(terminal["scope_disposition"]=="ADMITTED_SCOPE_COMPLETE"
                  and terminal["natural_state"]=="UNAVAILABLE"
                  and terminal["accounting"]["calls"]==terminal["accounting"]["settled"]==162
                  and terminal["accounting"]["unknown"]==0,"Prior execution identity")
        cases=[]
        for job in OLD_JOBS:
            review=q.json_bytes(archive.extractfile(job+"/review.json").read())
            native={}
            for m in members:
                if not m.name.startswith(job+"/native-") or not m.name.endswith("/terminal.json"):
                    continue
                value=q.json_bytes(archive.extractfile(m.name).read())
                ref=value["receipt"]["request_sha256"]
                q.require(ref not in native,"Duplicate prior physical wire")
                native[ref]=(m.name,value)
            for wrapped in review["records"].values():
                record=wrapped["record"]
                q.require(q.digest(record)==wrapped["sha256"],"Prior application record")
                for owner,slot in record.get("corrective_realization",{}).items():
                    if "generation" not in slot["attempts"]:
                        continue
                    attempt=slot["attempts"]["generation"]
                    ref=attempt["request_sha256"]
                    request=record["requests"][ref]
                    q.require(attempt["status"]=="received" and request["stage"]=="corrective_generation"
                              and request["transport_error"] is None and q.digest(request)==ref,
                              "Prior repair terminal binding")
                    controls=cr._controls(None,"corrective_generation")
                    q.require(controls["max_tokens"]==3072 and controls["thinking_budget"]==1024
                              and controls["reasoning_effort"]=="high","Unmatched generation envelope")
                    body,images=q.wire_body(request["messages"],controls["max_tokens"],
                         controls["thinking_budget"],controls["reasoning_effort"],
                         {"type":"json_schema","schema":request["schema"]},controls["temperature"])
                    wire=q.wire_bytes(body); wire_ref=q.sha(wire)
                    name,value=native[wire_ref]
                    actual=archive.extractfile(name.rsplit("/",1)[0]+"/wire.json").read()
                    q.require(not images and wire==actual and value["response"]["choices"]==request["response"]
                              and q.cost_receipt(request["diagnostics"]["completion_attempts"][0])==value["receipt"],
                              "Prior actual native request/response identity")
                    messages,schema=project_retained(request,slot["plan"]["members"])
                    cases.append({"id":f"exposed-{len(cases)+1:02d}","prior_job":job,"owner":owner,
                        "stratum":"original" if job=="original" else "synthetic",
                        "old_application_request_sha256":ref,"old_wire_sha256":wire_ref,
                        "old_disposition":slot["result"]["generation"]["status"],
                        "messages":messages,"schema":schema})
        q.require(len(cases)==10 and Counter(x["old_disposition"] for x in cases)==
                  {"settled_invalid":4,"unresolved":4,"candidate":2}
                  and sum(x["stratum"]=="original" for x in cases)==2,
                  "Complete prior generation cohort")
        return cases


def fresh_inputs(controls):
    pool,contexts=q.synthetic_inputs(controls,pool_count=8,context_count=2)
    probes=[]
    for spec,cohort in zip(controls["contexts"],contexts,strict=True):
        rows=[q._entry(r,i) for i,r in enumerate(cohort["rows"])]
        provider=q.FixtureProvider(cohort)
        receipt=provider.collect("anchor",{"kind":"visual","reference_id":"anchor",
                    "question":"What visible writing is present?","focus":"text"})
        frozen=q.review_literal_context.freeze([receipt],rows,["target"],q.digest(provider.identity),
                                               excluded=["target"])
        q.require(len(frozen["observations"])==1,"Authored writing projection unavailable")
        owned=next(r for r in rows if r["utterance_id"]=="target")
        anchor=next(r for r in rows if r["utterance_id"]=="anchor")
        payload={"source_language":"zh","ordered_passage":[
            {"key":"d01","atomic":False,"constituents":[{**owned,
                                          "proposed_translation":spec["proposal"]}]},
            {"context_only":True,"row":{**anchor,"proposed_translation":anchor["machine_translation"]}}],
            "batch_literal_contexts":q.review_literal_context.comparison_contexts(
                {"literal_supplement_contexts":{"target":frozen}}),
            "candidate_admission_policy":cr.POLICY,
            "corrective_context":{"policy":cr.POLICY,"owner":"target","members":["target"],
              "primary":{"allocation":[{"id":"target","english":spec["primary"]}]},
              "proposal":{"allocation":[{"id":"target","english":spec["proposal"]}]},
              "base_decision":{"reason":"Authored diagnostic: assess the exact destination without inventing its type."}}}
        messages,schema=cr._repair_projection(payload,["target"])
        probes.append({"id":spec["id"],"stratum":"synthetic","messages":messages,"schema":schema,
                       "fixture_observation":receipt,"scope":"AUTHORED_WRITING_NOT_NATIVE_ACQUISITION"})
    return pool,probes


def key_commitment(controls, exposed):
    keys=q.read(HERE/"repair-boundary-keys.json")
    q.require(keys["schema"]=="nemovox-114-slice5-source-first-commitment/v1"
              and q.is_sha(keys["sha256"]) and type(keys["bytes"]) is int and keys["bytes"]>0
              and keys["exposed"]==[x["id"] for x in exposed]
              and keys["fresh_pools"]==[x["id"] for x in controls["pools"]]
              and keys["fresh_writing"]==[x["id"] for x in controls["contexts"]],
              "Independent frozen source-first rubric commitment")
    return keys


def prepare(args):
    root=q.safe_root(args.root); private=root/"private"; private.mkdir(mode=0o700)
    public=root/"public"; public.mkdir(mode=0o700)
    identity=q.source(args.head)
    controls=q.read(HERE/"repair-boundary-controls.json")
    exposed=prior_cases(args.previous)
    pool,probes=fresh_inputs(controls)
    keys=key_commitment(controls,exposed)
    q.write_new(private/"assessment-key-commitment.json",keys)
    plan={"schema":SCHEMA,"source":identity,"limits":LIMITS,"gates":GATES,"authorization":AUTH,
          "prior":str(Path(args.previous).absolute()),"prior_sha256":PRIOR,"prior_plan_sha256":PRIOR_PLAN,
          "controls_sha256":q.sha_file(HERE/"repair-boundary-controls.json"),
          "key_commitment_sha256":q.sha_file(HERE/"repair-boundary-keys.json"),
          "rubric_sha256":keys["sha256"],
          "exposed":exposed,"fresh_writing":probes,"fresh_pool":pool}
    q.write_new(private/"plan.json",plan)
    q.write_new(public/"freeze.json",{"schema":SCHEMA,"source":identity,
          "limits":LIMITS,"gates":GATES,"prior_sha256":PRIOR,"prior_plan_sha256":PRIOR_PLAN,
          "controls_sha256":plan["controls_sha256"],"plan_sha256":q.sha_file(private/"plan.json"),
          "key_commitment_sha256":plan["key_commitment_sha256"],"rubric_sha256":plan["rubric_sha256"],
          "exposed_generation_inputs":10,"fresh_writing_targets":2,"fresh_pool_owners":8,
          "natural_state":"UNAVAILABLE","state":"FROZEN_PRE_INFERENCE"})
    print(json.dumps({"state":"FROZEN_PRE_INFERENCE","authorization":AUTH,
                      "plan_sha256":q.sha_file(private/"plan.json")}))


def direct_case(client,case):
    payload=q.json_bytes(case["messages"][-1]["content"])
    controls=cr._controls(client,"corrective_generation")
    response=client.complete_without_recovery(messages=case["messages"],
                    response_format={"type":"json_schema","schema":case["schema"]},**controls)
    try:
        parsed=cr._parse_repair(response,payload)
    except (ValueError,TypeError,KeyError,IndexError) as exc:
        return {"id":case["id"],"state":"settled_invalid","error_type":type(exc).__name__,
                "physical_index":client.calls}
    if parsed is None:
        return {"id":case["id"],"state":"unresolved","physical_index":client.calls}
    texts,support=parsed
    allocation=cr._allocation(list(payload["allocation_keys"].values()),texts)
    context=payload["corrective_context"]
    duplicate=any(allocation==context[k]["allocation"] for k in ("primary","proposal","earlier")
                  if context.get(k) is not None)
    return {"id":case["id"],"state":"duplicate_existing" if duplicate else "candidate",
            "allocation":allocation,"support":support,"physical_index":client.calls,
            "semantic_disposition":"CENTRAL_ASSESSMENT_REQUIRED_NOT_ADMITTED"}


def direct_run(private,plan,resource,runtime,ledger):
    directory=private/"direct"; directory.mkdir(mode=0o700)
    q.require(not ledger.stopped and ledger.sessions<LIMITS["sessions"],"Session bound")
    ledger.sessions+=1
    life=q.ModelLifecycle(); results=[]
    try:
        with q.managed_text_client(life,resource,timeout_s=LIMITS["timeout_s"],
                                   reasoning_effort="xhigh",recover_verified_errors=False) as owned:
            q.require_campaign_runtime(owned,runtime)
            # The actual deferred native client requires the job journal
            # before first acquisition. Do not use a separate raw client.
            owned.bind_native_attempt_journal(directory/"checkpoint.json")
            bound=q.SingleAttempt(owned,directory,ledger,"original")
            for case in [*plan["exposed"],*plan["fresh_writing"]]:
                bound.stratum=case["stratum"]
                result=direct_case(bound,case)
                q.write_new(directory/(case["id"]+".json"),result)
                results.append(result)
            owned.attempt_journal.check_clear()
            q.require(len(results)==12 and bound.calls==12 and len(bound.receipts)==12,
                      "Direct generation accounting")
    finally:
        q.write_new(directory/"lifecycle.json",q.lifecycle_projection(life.selected_stages))
        q.write_new(directory/"cost.json",ledger.report())
    q.require(len(life.selected_stages)==1 and life.selected_stages[0].get("gpu_restored") is True
              and life.selected_stages[0].get("stage_completed") is True,"Owned direct release")
    return {"state":"CENTRAL_ASSESSMENT_REQUIRED_NOT_ADMITTED","calls":len(results),
            "exposed":dict(Counter(x["state"] for x in results[:10])),
            "fresh_writing":dict(Counter(x["state"] for x in results[10:]))}


def execute(args):
    root=Path(args.root); private=root/"private"; public=root/"public"
    freeze=q.read(public/"freeze.json")
    plan=q.stable_read(private/"plan.json",freeze["plan_sha256"])
    q.require(args.authorize_budget==AUTH and plan["authorization"]==AUTH
              and plan["schema"]==freeze["schema"]==SCHEMA
              and plan["source"]==freeze["source"]==q.source(args.head)
              and plan["limits"]==freeze["limits"]==LIMITS
              and plan["gates"]==freeze["gates"]==GATES
              and plan["prior_sha256"]==freeze["prior_sha256"]==q.sha_file(plan["prior"])==PRIOR
              and plan["prior_plan_sha256"]==freeze["prior_plan_sha256"]==PRIOR_PLAN
              and plan["controls_sha256"]==freeze["controls_sha256"]==q.sha_file(HERE/"repair-boundary-controls.json")
              and plan["key_commitment_sha256"]==freeze["key_commitment_sha256"]==q.sha_file(HERE/"repair-boundary-keys.json")
              and plan["rubric_sha256"]==freeze["rubric_sha256"]==q.read(HERE/"repair-boundary-keys.json")["sha256"]
              and len(plan["exposed"])==10 and len(plan["fresh_writing"])==2,
              "Exact frozen repair-boundary authorization")
    q.require(not (public/"campaign-intent.json").exists(),"Campaign already reserved; no replay")
    resource=q.load_model_resources().resolve("translation_review",require_local_paths=True)
    q.require(resource.adapter=="ninfer_qwen4" and resource.fingerprint()==q.FINGERPRINT,"Review resource drift")
    runtime=q.observe_runtime(resource,private/"runtime.json")
    q.require(runtime["identity"]==q.RUNTIME and runtime["declared_context_limit"]==262144,"Runtime drift")
    q.write_new(public/"campaign-intent.json",{"source":args.head,"plan_sha256":freeze["plan_sha256"],
              "budget":AUTH,"jobs":["direct","fresh-pools-control","fresh-pools-candidate"],
              "state":"RESERVED_NO_REPLAY"})
    ledger=q.Ledger(LIMITS); completed=[]; error=None
    try:
        direct=direct_run(private,plan,resource,runtime,ledger)
        q.write_new(public/"direct.json",direct); completed.append("direct")
        for label,limit in (("fresh-pools-control",0),("fresh-pools-candidate",8)):
            result=q.canonical_run(private,plan["fresh_pool"],label,limit,"synthetic",resource,None,runtime,ledger)
            q.write_new(public/(label+".json"),result)
            if result["state"]=="CENTRAL_ASSESSMENT_REQUIRED":
                completed.append(label)
    except BaseException as exc:
        error=type(exc).__name__
        raise
    finally:
        preserved=q.sha_file(plan["prior"])==PRIOR
        q.write_new(public/"terminal.json",{"state":"CENTRAL_ASSESSMENT_REQUIRED" if
                   error is None and preserved and not ledger.stopped and len(completed)==3
                   else "FAILED_OR_PARTIAL","error_type":error,"input_preserved":preserved,
                   "completed":completed,"uncompleted":[k for k in
                       ("direct","fresh-pools-control","fresh-pools-candidate") if k not in completed],
                   "accounting":ledger.report(),"plan_sha256":freeze["plan_sha256"],
                   "natural_state":"UNAVAILABLE","integrated_acceptance":"UNFULFILLED"})
        q.require(preserved,"Prior archive changed")


def main():
    parser=argparse.ArgumentParser(); sub=parser.add_subparsers(dest="action",required=True)
    p=sub.add_parser("prepare")
    for name in ("head","root","previous"):
        p.add_argument("--"+name,required=True)
    p=sub.add_parser("execute")
    for name in ("head","root","authorize-budget"):
        p.add_argument("--"+name,required=True)
    p=sub.add_parser("pack"); p.add_argument("--root",required=True)
    args=parser.parse_args()
    {"prepare":prepare,"execute":execute,"pack":q.pack}[args.action](args)


if __name__=="__main__":
    main()

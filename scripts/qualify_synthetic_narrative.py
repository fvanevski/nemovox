"""Fixed, authored ambiguity study. Research only; no natural media or judge."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

from nvidia_transcribe.recording_context import digest
from scripts import (narrative_situation as n, proportionate_narrative as p,
                     qualify_narrative_situation as q, reference_qc as qc,
                     staged_narrative_review as s)
from scripts.semantic_evidence import admit_source

SCHEMA = "nemovox-synthetic-mechanism/v1"
FIXTURES = Path("tests/fixtures/narrative_ambiguity")
PHASE1_CAP = 80
PHASE2_CAP = 106  # N1 48, N2 40, N3 12, full-catalog diagnostic 6
CAP = PHASE1_CAP + PHASE2_CAP
SELECT_CAP = 8192
CAT_CAP = 16384
WALL_STOP_S = 3600
WORK_STOP = 2_000_000
BASE_ARMS = ("B", "O", "R", "X")
CAT_ARMS = ("N1", "N2", "N3", "N1_full")
PROGRESS = p.CAT_PROMPT.replace("Aim to cover the recording exactly once.",
    "Cover only the requested next group exactly once.") + """
Construct only the next group of explicit consecutive owner intervals.
Read the COMPLETE source, including later dialogue. Prior units are
defeasible interpretations. Do not edit them here. Stay inside the
allowed first/last boundary band; cover each owner in this group exactly
once. If a new interpretation materially challenges a prior unit,
nominate its a-prefixed unit identifier when one is supplied in the
schema. Do not invent nominations merely to fill the list. Compact JSON."""
RECONCILE = p.CAT_PROMPT.replace("Aim to cover the recording exactly once.",
    "Keep the existing partition; return only affected replacement intervals.") + """
Reconsider the exact progressive catalog jointly against the COMPLETE
source. Earlier and later interpretations are equally defeasible.
Distinguish changed circumstances, reported beliefs and deception from
actual contradiction. Compare explanatory adequacy and reliable support;
preserve unresolved ambiguity. Return only complete replacement prose
for existing affected intervals; use their exact first/last owner IDs.
Never add/split/merge intervals or edit source. Omit unchanged units;
an empty units array means no replacement proposed, not proved correct.
Consider the nominated units and any other genuinely affected units.
Compact JSON."""
SELECT = p.SELECT_PROMPT + """
A context note may be an advisory account, a pointer to literal source
dialogue, or irrelevant information. Distinguish those roles. Do not
treat a note as authority overriding clear source. No additional text."""

def require(ok, msg):
    s.require(ok, msg)


def compact(unit):
    return {"unit_id": "a"+str(unit["unit"]), "first_owner": "o"+str(unit["first_owner"]),
            "last_owner": "o"+str(unit["end_owner"]), "narrative": unit["narrative"],
            "supporting_occurrences": ["r"+str(a["ordinal"]) for a in unit["anchors"]]}


def context(note, support=()):
    body = {"status": "advisory_narrative_interpretation",
            "narrative": note, "support": list(support)}
    return {**body, "arc_id": digest(body)}


def catalog_context(cat, owner):
    found = p.context(cat, owner) if cat is not None else None
    # Do not mistake a change in catalog identity or segmentation alone
    # for changed selector-visible semantics.
    return context(found["narrative"], found["support"]) if found else None


def oracle(case, arm):
    if arm == "B":
        return None
    if arm == "O":
        return context(case["advice"])
    if arm == "X":
        return context(case["misleading"] or case["irrelevant"])
    require(arm == "R", "Unknown information control")
    refs = n.anchor_refs(case["view"], case["remote"])
    return context("Relevant distant source dialogue is provided below. Interpret it in context.",
                   [{"evidence_id": "r"+str(a["ordinal"]), "id": a["id"],
                     "source": a["quote"]} for a in refs])


def selector(case, ctx):
    pools = {case["owner"]: case["pool"]}
    payload, schema, _ = p.selector_request(case["view"], pools)
    payload["decisions"][0]["narrative"] = ctx
    return payload, schema, pools, {case["owner"]: ctx}


def selection(case, ctx, reply):
    payload, schema, pools, contexts = selector(case, ctx)
    data, _ = p.terminal_json(reply)
    out = p.select_result(pools, reply, contexts)
    owner = case["owner"]
    decision = out["decisions"].get(owner)
    if decision is None:
        return {"status": "REJECTED_OWNER", "choice": None, "detail": out}
    raw = data[owner]
    # Explicit none is different from a missing, veto-conflicted or invalid
    # decision. Never turn an unresolved parser result into a correct abstention.
    explicit_none = (raw.get("preferred") == "none" and
                     raw.get("fallbacks", []) == [] and not decision["issues"])
    choice = "none" if explicit_none else decision["choice"]
    return {"status": "EXPLICIT_NONE" if explicit_none else
            "ADMITTED" if choice is not None else "UNRESOLVED",
            "choice": choice, "detail": out}


def read_suite(root):
    root = Path(root)
    cases_doc = qc.read(root/FIXTURES/"corpus.json")
    keys_doc = qc.read(root/FIXTURES/"answer_keys.json")
    require(cases_doc["schema"] == "nemovox-synthetic-corpus/v1" and
            keys_doc["schema"] == "nemovox-synthetic-keys/v1", "Wrong frozen suite schema")
    cases = {x["id"]: x for x in cases_doc["cases"]}
    keys = {x["id"]: x for x in keys_doc["cases"]}
    require(len(cases)==len(cases_doc["cases"])==len(keys)==len(keys_doc["cases"])==24,
            "Duplicate or missing frozen case")
    validate(cases, keys)
    return cases, keys, {"corpus_sha256": digest(cases_doc), "keys_sha256": digest(keys_doc),
                         "corpus_file_sha256": qc.sha_file(root/FIXTURES/"corpus.json"),
                         "keys_file_sha256": qc.sha_file(root/FIXTURES/"answer_keys.json")}


def families(keys):
    pairs = {}
    for key in keys.values():
        if key["variant"] is not None:
            pairs.setdefault(key["family"], []).append(key["id"])
    return pairs


def validate(cases, keys):
    expected = [f"p{i:02d}{v}" for i in range(1,9) for v in ("a","b")] + [
        f"k{i:02d}" for i in range(1,9)]
    require(list(cases) == list(keys) == expected, "Frozen case inventory drift")
    require(len(families(keys)) == 8 and sum(k["n2"] for k in keys.values()) == 10
            and sum(k["revision"] for k in keys.values()) == 6
            and sum(k["cross"] for k in keys.values()) == 6, "Frozen allocation drift")
    for id_, case in cases.items():
        key = keys[id_]
        view = case["view"]
        require(set(case) == {"id","view","owner","pool","advice","remote","irrelevant","misleading"}
                and view["schema"] == "nemovox-synthetic-dialogue/v1"
                and view["media_sha256"] == "synthetic-not-media"
                and view["language"] in ("fr","ja","zh"), "Synthetic input boundary")
        n.ledger(view)
        owner = case["owner"]
        members = s.ownermap(view)[owner]
        pool = case["pool"]
        require(3 <= len(pool) <= 4 and "original" in pool and
                len({digest(v) for v in pool.values()}) == len(pool) and
                all(len(v) == len(members) and all(isinstance(x,str) and x.strip() for x in v)
                    for v in pool.values()) and
                pool["original"] == [s.rowmap(view)[m]["primary"] for m in members],
                "Invalid frozen candidate allocation")
        require(key["accept"] and set(key["accept"]) <= set(pool)|{"none"} and
                set(key["critical"]) <= set(pool) and
                not set(key["accept"]) & set(key["critical"]) and key["fact"],
                "Invalid semantic key")
        local = {r["id"] for r in s.local(view,[owner])}
        require(all(view["rows"][i-1]["id"] not in local for i in case["remote"]),
                "Decisive remote evidence leaked into local window")
        if key["variant"] is not None:
            require(any(i in case["remote"] for i in key["decisive_occurrences"]),
                    "Pair lacks declared remote evidence")
    for pair in families(keys).values():
        require(len(pair)==2 and {keys[i]["variant"] for i in pair}=={"a","b"} and
                not set(keys[pair[0]]["accept"]) & set(keys[pair[1]]["accept"]),
                "Non-discriminating counterfactual pair")
        a,b = (cases[i] for i in pair)
        require(a["pool"] == b["pool"], "Paired pool drift")
        ar,br = a["view"]["rows"], b["view"]["rows"]
        require(len(ar)==len(br) and any(x!=y for x,y in zip(ar,br)) and
                all(x==y or j in a["remote"] for j,(x,y) in enumerate(zip(ar,br),1)),
                "Pair differs outside prescribed remote evidence")
        for arm in ("B","X"):
            left = selector(a, oracle(a,arm))
            right = selector(b, oracle(b,arm))
            require(q.wire(q.request("select",SELECT,*left[:2],1024,cap=SELECT_CAP)) ==
                    q.wire(q.request("select",SELECT,*right[:2],1024,cap=SELECT_CAP)),
                    "Paired control wire not identical")
        for arm in ("O","R"):
            require(oracle(a,arm)!=oracle(b,arm),"Missing paired intervention")
    require(PHASE1_CAP == 16+24+24+16 and CAP == 186, "Prospective cap drift")


def grade(key, decision):
    if decision is None or decision.get("choice") is None:
        return "unavailable"
    c = decision["choice"]
    return ("acceptable" if c in key["accept"] else
            "critical" if c in key["critical"] else "material")


def intended(keys, arm):
    return [i for i,k in keys.items() if arm in BASE_ARMS or arm=="N1" or
            arm=="N2" and k["n2"] or arm=="N3" and k["revision"] or
            arm=="N1_full" and k["cross"]]


def compare(keys, outcomes, arm, before="B"):
    ids = intended(keys,arm)
    pairs = {}
    counts=Counter({k:0 for k in ("intended","acceptable","material","critical",
        "unavailable","unmatched","matched","repairs","regressions","new_critical",
        "matched_controls","control_regressions")})
    per_case={}
    for i in ids:
        old=grade(keys[i],outcomes.get(before,{}).get(i))
        new=grade(keys[i],outcomes.get(arm,{}).get(i))
        counts["intended"]+=1
        counts[new]+=1
        per_case[i]={"before":old,"after":new,"control":keys[i]["control"]}
        if "unavailable" in (old,new):
            counts["unmatched"]+=1
            continue
        counts["matched"]+=1
        counts["repairs"]+=old!="acceptable" and new=="acceptable"
        counts["regressions"]+=old=="acceptable" and new!="acceptable"
        counts["new_critical"]+=old!="critical" and new=="critical"
        if keys[i]["control"]:
            counts["matched_controls"]+=1
            counts["control_regressions"]+=old=="acceptable" and new!="acceptable"
    for family,pair in families(keys).items():
        if not all(i in per_case for i in pair):
            continue
        old=[per_case[i]["before"] for i in pair]
        new=[per_case[i]["after"] for i in pair]
        before_ok=None if "unavailable" in old else all(x=="acceptable" for x in old)
        after_ok=None if "unavailable" in new else all(x=="acceptable" for x in new)
        pairs[family]={"ids":pair,"before":before_ok,"after":after_ok}
    repaired=sum(v["before"] is False and v["after"] is True for v in pairs.values())
    harmed=sum(v["before"] is True and v["after"] is False for v in pairs.values())
    controls=sum(bool(keys[i]["control"]) for i in ids)
    # Missing evidence cannot certify an unregressed control. For the phase
    # escalation gate only, observed positive repair and no observed harm
    # may justify the diagnostic, but a complete screen requires coverage.
    threshold=min(3,len(pairs))
    signal=(threshold>0 and repaired>=threshold and repaired>harmed and
            counts["repairs"]>counts["regressions"] and not counts["new_critical"]
            and not counts["control_regressions"])
    return {"arm":arm,"before":before,"counts":dict(counts),"pairs":pairs,
            "pair_success":sum(v["after"] is True for v in pairs.values()),
            "pair_repairs":repaired,"pair_regressions":harmed,
            "signal":signal,
            "screen_pass":signal and counts["matched_controls"]==controls and
                          counts["matched"]==counts["intended"],
            "per_case":per_case}


def reindex(unit,index):
    u=deepcopy(unit)
    u.pop("arc_id")
    u["unit"]=index
    return {**u,"arc_id":digest(u)}


def progress_payload(view,prefix,step,nominations):
    lo,hi=n.progress_band(len(view["owners"]),step,prefix)
    start=prefix[-1]["end_owner"]+1 if prefix else 1
    schema=p.catalog_schema(view)
    fields=schema["properties"]["units"]["items"]["properties"]
    permitted=["o"+str(i) for i in range(start,hi+1)]
    fields["first_owner"]=s.enum(permitted)
    fields["last_owner"]=s.enum(permitted)
    if prefix:
        schema["properties"]["revision_nominations"]=s.arr(s.enum(
            ["a"+str(u["unit"]) for u in prefix]))
        schema["required"].append("revision_nominations")
    return {"source":p.alias_ledger(view),"prior_units":[compact(u) for u in prefix],
            "prior_nominations":list(nominations),"group":step+1,
            "group_count":3,"required_start":"o"+str(start),
            "allowed_group_end":["o"+str(lo),"o"+str(hi)]},schema


def progress_result(view,prefix,step,reply):
    data,_=p.terminal_json(reply)
    cat=p.catalog_result(view,reply)
    units=cat["units"]
    lo,hi=n.progress_band(len(view["owners"]),step,prefix)
    cursor=prefix[-1]["end_owner"]+1 if prefix else 1
    s.require_response(bool(units) and not cat["rejected"],"Invalid progressive group")
    for u in units:
        s.require_response(u["first_owner"]==cursor,"Progressive group gap")
        cursor=u["end_owner"]+1
    s.require_response(lo<=cursor-1<=hi,"Progressive group outside band")
    raw=data.get("revision_nominations",[])
    allowed={"a"+str(u["unit"]) for u in prefix}
    # Nominations are advisory diagnostics, not a prerequisite for a
    # valid narrative group. Invalid pointers cannot create revision authority.
    nominations=list(dict.fromkeys(x for x in raw if isinstance(x,str) and x in allowed)) if isinstance(raw,list) else []
    return {"units":[*deepcopy(prefix),*[reindex(u,len(prefix)+i) for i,u in enumerate(units,1)]],
            "nominations":nominations,"rejected_nomination_count":
            len(raw)-len(nominations) if isinstance(raw,list) else 1}


def reconcile_payload(view,initial,nominations):
    schema=p.catalog_schema(view)
    schema["properties"]["units"]["minItems"]=0
    return {"source":p.alias_ledger(view),"units":[compact(u) for u in initial["units"]],
            "revision_nominations":list(nominations)},schema


def reconcile_result(view,initial,reply):
    replacement=p.catalog_result(view,reply)
    s.require_response(not replacement["rejected"],"Rejected replacement interval")
    old={(u["first_owner"],u["end_owner"]):u for u in initial["units"]}
    replacements={}
    for u in replacement["units"]:
        interval=(u["first_owner"],u["end_owner"])
        s.require_response(interval in old and interval not in replacements,
                           "Reconciliation changed segmentation")
        replacements[interval]=reindex(u,old[interval]["unit"])
    units=[replacements.get(interval,u) for interval,u in old.items()]
    return {**initial,"units":units,"revisions":[{"unit":old[k]["unit"],
            "before":old[k]["arc_id"],"after":v["arc_id"]} for k,v in replacements.items()]}


def full_context(cat,owner):
    applicable=catalog_context(cat,owner)
    if applicable is None:
        return None
    others=[u for u in cat["units"] if owner not in u["owners"] and u["available"]]
    if not others:
        return applicable
    support={x["evidence_id"]:x for x in applicable["support"]}
    for u in others:
        for a in u["anchors"]:
            ref="r"+str(a["ordinal"])
            support[ref]={"evidence_id":ref,"id":a["id"],"source":a["quote"]}
    return context(applicable["narrative"]+"\nOther recording situations:\n"+
                   "\n".join(u["narrative"] for u in others),support.values())


def spend(receipts):
    work=sum(r["native"]["uncached_prompt_tokens"]+r["native"]["output_tokens"]
             for r in receipts)
    wall=sum(r["native"]["wall_s"] for r in receipts)
    return {"physical":len(receipts),"uncached_plus_output":work,"native_wall_s":wall}


def execute(call,cases,keys):
    outcomes={a:{} for a in (*BASE_ARMS,*CAT_ARMS)}
    catalogs={}
    exposures={}
    ledger={}
    requests={}
    failures={}
    cache={}

    def stage(name,prompt,payload,schema,parse,budget=1024):
        require(name not in ledger,"Duplicate logical stage")
        cap=SELECT_CAP if name.startswith("select-") else CAT_CAP
        req=q.request(name,prompt,payload,schema,budget,cap=cap)
        identity=digest(req)
        wire=q.wire(req)
        record={"intent_sha256":identity,"wire_sha256":q.sha(wire)}
        cache_key=(identity,wire)
        ledger[name]=record
        if cache_key in cache:
            reply,origin=cache[cache_key]
            record.update(mode="EXACT_REQUEST_REUSE",origin=origin)
        else:
            cost=spend(call.receipts)
            if cost["native_wall_s"]>=WALL_STOP_S or cost["uncached_plus_output"]>=WORK_STOP:
                record["mode"]="COST_STOP"
                return None
            try:
                reply=call(name,prompt,payload,schema,budget=budget,cap=cap)
            except q.CapacityAdmissionError as exc:
                record["mode"]="CAPACITY_BLOCKED"
                failures[name]=exc.proof
                return None
            record.update(mode="PHYSICAL",origin=name)
            cache[cache_key]=(reply,name)
            requests[name]=req
        try:
            return parse(reply)
        except s.ModelResponseError as exc:
            failures[name]={"status":"MODEL_OUTPUT_CONTRACT_REJECTED",
                "reason":str(exc),"response_sha256":digest(reply),
                "finish_reason":reply["choices"][0]["finish_reason"]}
            return None

    def select(id_,arm,ctx):
        case=cases[id_]
        if arm not in BASE_ARMS and ctx is None:
            outcomes[arm][id_]={"status":"UNAVAILABLE_CONTEXT","choice":None}
            return
        payload,schema,*_=selector(case,ctx)
        base=selector(case,None)[0]
        normalized=deepcopy(payload)
        normalized["decisions"][0]["narrative"]=None
        require(normalized==base,"Unmatched selector input")
        name=f"select-{arm}-{id_}"
        value=stage(name,SELECT,payload,schema,lambda r:selection(case,ctx,r))
        outcomes[arm][id_]=value or {"status":"UNAVAILABLE_OUTPUT","choice":None}
        exposures[name]={"context_sha256":digest(ctx),"context":ctx,
                         "intent_sha256":ledger[name]["intent_sha256"]}

    # Counterbalanced O/R order; every variant isolated, B/X reuse only on
    # exact semantic requests. No gold keys or arm/family identifiers in wire.
    for j,(id_,case) in enumerate(cases.items()):
        order=("B","O","R","X") if j%2==0 else ("R","X","B","O")
        for arm in order:
            select(id_,arm,oracle(case,arm))
    require(len(call.receipts)<=PHASE1_CAP,"Information-control cap exceeded")
    phase1_physical=len(call.receipts)
    info={a:compare(keys,outcomes,a) for a in ("O","R","X")}
    escalate=info["O"]["signal"] or info["R"]["signal"]
    if escalate:
        for id_,case in cases.items():
            view=case["view"];owner=case["owner"];key=keys[id_]
            cats={}
            catalogs[id_]=cats
            first=stage("N1-"+id_,p.CAT_PROMPT,p.alias_ledger(view),p.catalog_schema(view),
                        lambda r:p.catalog_result(view,r),2048)
            cats["N1"]=first
            select(id_,"N1",catalog_context(first,owner))
            if key["cross"]:
                select(id_,"N1_full",full_context(first,owner) if first else None)
            if not key["n2"]:
                continue
            prefix=[];nominations=[];groups=[]
            for step in range(3):
                payload,schema=progress_payload(view,prefix,step,nominations)
                batch=stage(f"N2-{id_}-{step}",PROGRESS,payload,schema,
                            lambda r:progress_result(view,prefix,step,r),2048)
                if batch is None:
                    break
                groups.append(batch)
                prefix=batch["units"]
                nominations=list(dict.fromkeys([*nominations,*batch["nominations"]]))
            cats["progress_groups"]=groups
            second=None
            if len(groups)==3 and prefix[-1]["end_owner"]==len(view["owners"]):
                second={"schema":p.VERSION,"source_sha256":n.ledger(view)["source_sha256"],
                        "units":prefix,"complete":True,"nominations":nominations}
            cats["N2"]=second
            select(id_,"N2",catalog_context(second,owner))
            if key["revision"]:
                third=None
                if second:
                    payload,schema=reconcile_payload(view,second,nominations)
                    third=stage("N3-"+id_,RECONCILE,payload,schema,
                                lambda r:reconcile_result(view,second,r),2048)
                cats["N3"]=third
                select(id_,"N3",catalog_context(third,owner))
    require(len(call.receipts)<=CAP and len(call.receipts)-phase1_physical<=PHASE2_CAP,
            "Synthetic diagnostic cap exceeded")
    metrics={**info}
    if escalate:
        metrics.update({a:compare(keys,outcomes,a) for a in CAT_ARMS})
        metrics["N2_vs_N1"]=compare(keys,outcomes,"N2","N1")
        metrics["N3_vs_N2"]=compare(keys,outcomes,"N3","N2")
        metrics["full_vs_applicable"]=compare(keys,outcomes,"N1_full","N1")
    language_metrics={}
    arm_coverage={}
    for arm in (*BASE_ARMS,*CAT_ARMS):
        ids=intended(keys,arm)
        arm_coverage[arm]={k:sum(grade(keys[i],outcomes[arm].get(i))==k for i in ids)
                           for k in ("acceptable","material","critical","unavailable")}
        language_metrics[arm]={lang:dict(Counter(grade(keys[i],outcomes[arm].get(i))
                                      for i in ids if cases[i]["view"]["language"]==lang))
                               for lang in ("fr","ja","zh")}
    revision_exposure={}
    for id_ in intended(keys,"N3"):
        c2=exposures.get(f"select-N2-{id_}")
        c3=exposures.get(f"select-N3-{id_}")
        revision_exposure[id_]={"actual_changed_context":(
            c2["context_sha256"]!=c3["context_sha256"] if c2 and c3 else None),
            "before":grade(keys[id_],outcomes["N2"].get(id_)),
            "after":grade(keys[id_],outcomes["N3"].get(id_))}
    return {"schema":SCHEMA,"phase2_authorized_by_signal":escalate,
            "outcomes":outcomes,"metrics":metrics,"catalogs":catalogs,
            "arm_coverage":arm_coverage,"language_metrics":language_metrics,
            "revision_exposure":revision_exposure,"exposures":exposures,
            "ledger":ledger,"requests":requests,"failures":failures,"cost":spend(call.receipts),
            "physical_phase1":phase1_physical,"physical_phase2":len(call.receipts)-phase1_physical,
            "cost_stop":any(v["mode"]=="COST_STOP" for v in ledger.values()),
            "prior_natural_generation":92,"prior_reference_assessment":15,
            "scope":"authored_exposed_diagnostic_not_production_or_held_out"}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    for cmd in ("admit","run","project"):
        x=sub.add_parser(cmd)
        for key in ("source-root","expected-commit","output"):
            x.add_argument("--"+key,required=True)
        if cmd!="admit":
            x.add_argument("--admission",required=True)
        if cmd=="run":
            x.add_argument("--model-resources",required=True)
            x.add_argument("--confirm-live",action="store_true",required=True)
        if cmd=="project":
            x.add_argument("--run-root",required=True)
            x.add_argument("--producer-commit",required=True)
    args=parser.parse_args(argv)
    admit_source(args.source_root,args.expected_commit)
    require(Path(__file__).resolve().is_relative_to(Path(args.source_root).resolve()) and
            all(Path(m.__file__).resolve().is_relative_to(Path(args.source_root).resolve())
                for m in (p,n,s,q,qc)),"Wrong synthetic runner import root")
    cases,keys,commitment=read_suite(args.source_root)
    admission={"schema":SCHEMA,"fixture":commitment,"cases":24,"pairs":8,
               "phase1_cap":PHASE1_CAP,"phase2_cap":PHASE2_CAP,"cap":CAP,
               "wall_stop_s":WALL_STOP_S,"work_stop":WORK_STOP,
               "selector_cap":SELECT_CAP,"catalog_cap":CAT_CAP,
               "selector_thinking_budget":1024,"catalog_thinking_budget":2048,
               "prompt_sha256":digest([SELECT,p.CAT_PROMPT,PROGRESS,RECONCILE]),
               "runtime_fingerprint":q.RUNTIME,"resource_config_sha256":q.CONFIG}
    if args.command=="admit":
        qc.write_new(args.output,admission)
        print(json.dumps(admission))
        return 0
    require(qc.read(args.admission)==admission,"Frozen admission drift")
    if args.command=="run":
        root=q.private_dir(args.output)
        producer=q.execution_identity(args,args.expected_commit)
        qc.write_new(root/"run-identity.json",producer)
        qc.write_new(root/"admission.json",admission)
        with q.owned_client(args.model_resources,root) as client:
            call=q.Caller(client,root,CAP)
            result=execute(call,cases,keys)
        call.journal.check_clear()
    else:
        root=Path(args.run_root)
        producer=q.retained_execution(args,root)
        require(qc.read(root/"admission.json")==admission,"Retained admission drift")
        call=q.Replay(root,CAP)
        result=execute(call,cases,keys)
        call.finish()
    seal={"schema":SCHEMA,"producer":producer,"admission_sha256":digest(admission),
          "result_sha256":digest(result),"stage_receipts_sha256":digest(call.receipts),
          "result":result,"receipts":call.receipts}
    if args.command=="project":
        require(qc.read(root/"observation.json")==seal,"Exact synthetic replay mismatch")
        qc.write_new(args.output,seal)
    else:
        qc.write_new(root/"observation.json",seal)
    print(json.dumps({"phase2_executed":result["phase2_authorized_by_signal"],
                      "cost":result["cost"],"metrics":{k:{x:v[x] for x in
                      ("pair_success","pair_repairs","pair_regressions","screen_pass")}
                      for k,v in result["metrics"].items()}}))
    return 0


if __name__=="__main__":
    raise SystemExit(main())

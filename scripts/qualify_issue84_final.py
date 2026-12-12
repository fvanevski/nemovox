"""Final #84 owned native experiment. Immutable receipts and offline replay."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import os
import hashlib
import stat
import time

from scripts import issue84_grounding as g, issue84_media as m

CONTROL_LIMITS = {"physical": 36, "work": 180000, "native_s": 900, "elapsed_s": 1200}
BRIDGE_LIMITS = {"physical": 18, "work": 100000, "native_s": 600, "elapsed_s": 900}
CONTROL_DIGEST = "81c2f3141783a71bf06f35f0412525c154b4c2ed0f7f1d91097e27068a55b1e8"


def control_plan():
    p = g.freeze()
    g.require(g.digest(p) == CONTROL_DIGEST and p["physical_count"] == 25, "prospective freeze mismatch")
    return p


def source(args):
    from scripts import qualify_issue84_scope as prior
    result = prior.source(args)
    root = Path(args.root).resolve(strict=True)
    for module in (g,m):
        g.require(Path(module.__file__).resolve().is_relative_to(root/"scripts"), "wrong final experiment import")
    g.require(Path(__file__).resolve().is_relative_to(root/"scripts"), "wrong final driver import")
    return result


def native_receipt(response):
    from scripts.qualify_issue84_scope import receipt
    return receipt(response)


def costs(attempts):
    return {"physical": len(attempts), "work": sum(a["uncached_prompt_tokens"]+a["output_tokens"] for a in attempts),
            "native_s": sum(a["wall_s"] for a in attempts)}


def within(attempts, elapsed, limits, *, before=False):
    values = {**costs(attempts), "elapsed_s": elapsed}
    return all(0 <= v < limits[k] if before else 0 <= v <= limits[k] for k,v in values.items())


def run_phase(plan, root, attempts, *, dispatch=None, after=None, receipt_reader=native_receipt):
    """Execute each distinct request once. Replay never opens any client."""
    root = Path(root)
    if dispatch is not None:
        root.mkdir(mode=0o700, exist_ok=False)
        (root/"receipts").mkdir(mode=0o700)
        m.write(root/"plan.json", plan)
    else:
        g.require(m.read(root/"plan.json") == plan, "replay plan drift")
    seen, results = {}, []
    expected = set()
    for job in plan["jobs"]:
        key = job["request_sha256"]
        g.require(g.digest(job["request"]) == key, "request mismatch")
        ip = root/"receipts"/(key+".intent.json")
        tp = root/"receipts"/(key+".terminal.json")
        expected.update((ip.name,tp.name))
        reused = key in seen
        if not reused:
            if dispatch is None:
                g.require(m.read(ip) == job["request"], "intent mismatch")
                response = m.read(tp)
            else:
                m.write(ip,job["request"])
                response = dispatch(job["request"])
                m.write(tp,response)
            receipt = receipt_reader(response)
            ident = (receipt["session_id"],receipt["native_request_id"])
            g.require(ident not in {(a["session_id"],a["native_request_id"]) for a in attempts}, "duplicate physical identity")
            attempts.append(receipt)
            seen[key] = (response,receipt)
            if after is not None:
                after(job, response, receipt)
        response, receipt = seen[key]
        results.append({"case": job["case"], "arm": job["arm"], "kind": job["kind"], "request_sha256": key,
                        "source_sha256": job["source_sha256"], "reused": reused, "native": receipt,
                        **g.decode(job,response)})
    g.require(len(seen) == plan["physical_count"] and {p.name for p in (root/"receipts").iterdir()} == expected,
              "physical inventory mismatch")
    if dispatch is None:
        g.require(m.read(root/"results.json") == results, "replay results mismatch")
    else:
        m.write(root/"results.json", results)
    return results



def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def selected_raw_rows(data, receipt):
    """Copy only the two exact receipt-bound original rows, not unrelated logs."""
    expected = (receipt["native_start_sha256"], receipt["native_log_sha256"])
    g.require(expected[0] != expected[1], "identical native row identities")
    out = []
    for wanted in expected:
        matches = [line for line in data.splitlines(keepends=True) if sha_bytes(line) == wanted]
        g.require(len(matches)==1 and matches[0].endswith(b"\n"), "exact native log row unavailable")
        out.append(matches[0])
    return out


def prove_raw(job, receipt, start, done):
    from nvidia_transcribe.ninfer_request_log import parse, project
    from nvidia_transcribe.ninfer_messages_client import wire_body, wire_bytes
    g.require(sha_bytes(start)==receipt["native_start_sha256"] and sha_bytes(done)==receipt["native_log_sha256"], "raw row digest drift")
    a,b = parse(start),parse(done)
    actual = project(a,b,receipt["response_id"])
    request = job["request"]
    wire,_ = wire_body(request["messages"], request["max_tokens"], request["thinking_budget"],
                      request["reasoning_effort"],request["response_format"],request["temperature"])
    g.require(sha_bytes(wire_bytes(wire))==receipt["request_sha256"]
              and b["request"]["request_id"]==receipt["native_request_id"]
              and b["request"]["engine_request_id"]==receipt["engine_request_id"]
              and actual["http_request_id"]==receipt["http_request_id"]
              and actual["prompt_tokens"]==receipt["prompt_tokens"]
              and actual["prefix_cache_hit_tokens"]==receipt["cached_prompt_tokens"]
              and actual["completion_tokens"]==receipt["output_tokens"], "raw native join mismatch")


def capture_raw(root, client, job, receipt):
    # The existing diagnostic client owns the session and destroys its scratch on release.
    # Read the exact currently owned file before that happens. Never mutate the runtime.
    guard = client._guard
    g.require(guard is not None, "owned native log guard missing")
    guard()
    fd = os.open(Path(guard.root)/"requests-private.jsonl",os.O_RDONLY|os.O_NOFOLLOW)
    with os.fdopen(fd,"rb") as f:
        st=os.fstat(f.fileno())
        g.require(stat.S_ISREG(st.st_mode) and st.st_uid==os.getuid() and not st.st_mode&0o077
                  and 0<st.st_size<=64*1024*1024,"native log file admission")
        data=f.read(st.st_size)
        g.require(len(data)==st.st_size,"native log read length")
    start,done=selected_raw_rows(data,receipt)
    prove_raw(job,receipt,start,done)
    key=job["request_sha256"]
    (root/(key+".start.jsonl")).write_bytes(start)
    (root/(key+".done.jsonl")).write_bytes(done)
    guard()


def check_raw_inventory(root, phases, results):
    by={r["request_sha256"]:r for r in results}
    jobs={j["request_sha256"]:j for p in phases for j in p["jobs"]}
    g.require(set(by)==set(jobs),"raw log request inventory mismatch")
    expected={key+suffix for key in jobs for suffix in (".start.jsonl",".done.jsonl")}
    g.require({p.name for p in root.iterdir()}==expected,"native log file inventory mismatch")
    for key,job in jobs.items():
        prove_raw(job,by[key]["native"],(root/(key+".start.jsonl")).read_bytes(),(root/(key+".done.jsonl")).read_bytes())

def matched_cost(results):
    """Three denominators: formal valid, semantic diagnostic, and all settled distinct."""
    by = {(r["case"],r["arm"]):r for r in results if r["kind"]=="grounding"}
    report = {}
    for control in ("local","unscoped","same_scene"):
        pairs = []
        for (case, arm), candidate in by.items():
            if arm != "scoped" or (case,control) not in by:
                continue
            baseline = by[(case,control)]
            g.require(candidate["source_sha256"] == baseline["source_sha256"], "matched source drift")
            equal = candidate["request_sha256"] == baseline["request_sha256"]
            row = {"case":case,"equal":equal,"formal":candidate["terminal_valid"] and baseline["terminal_valid"],
                   "semantic":candidate["semantic_available"] and baseline["semantic_available"],
                   "scoped":costs([candidate["native"]]),"control":costs([baseline["native"]])}
            pairs.append(row)
        groups = {}
        for name, predicate in (("formal",lambda p:p["formal"]),("semantic",lambda p:p["semantic"]),("settled",lambda p:True)):
            eligible = [p for p in pairs if not p["equal"] and predicate(p)]
            ratios = {}
            for metric in ("work","native_s"):
                denominator = sum(p["control"][metric] for p in eligible)
                numerator = sum(p["scoped"][metric] for p in eligible)
                ratios[metric] = numerator/denominator if denominator else None
            groups[name] = {"pairs":len(eligible),"ratios":ratios,
                            "screen_pass":bool(eligible) and all(v is not None and v<=1.5 for v in ratios.values())}
        report[control] = {"pairs":pairs,"groups":groups,"equal":sum(p["equal"] for p in pairs)}
    return report


def summary(results):
    return {"logical":len(results),"reuses":sum(r["reused"] for r in results),
            "formal_valid":sum(r["terminal_valid"] for r in results),"semantic_available":sum(r["semantic_available"] for r in results),
            "payload_status":dict(Counter(r["payload_status"] for r in results)),
            "matched_cost":matched_cost(results)}


def live(args, identity):
    from nvidia_transcribe.model_resources import load_model_resources
    from nvidia_transcribe.qwen4_runtime import Qwen4Snapshot
    from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
    from scripts.qualify_practical_review import runtime_projection, require_campaign_runtime, lifecycle_projection
    from scripts.qualify_issue84_scope import PRIOR_RUNTIME

    g.require(args.confirm_live and args.registry, "live admission required")
    root = Path(args.output).resolve()
    root.mkdir(mode=0o700,exist_ok=False)
    bridge = args.action == "bridge"
    limits = BRIDGE_LIMITS if bridge else CONTROL_LIMITS
    initial = m.vision_plan(args.media,args.prepared) if bridge else control_plan()
    g.require(initial["physical_count"] <= limits["physical"], "initial plan ceiling")
    if not initial["jobs"]:
        m.write(root/"summary.json", {"status":"BLOCKED_NO_PREPARED_MEDIA","source":identity,"attempts":0})
        return
    registry = Path(args.registry).resolve(strict=True)
    registry_sha = m.sha(registry)
    resource = load_model_resources(registry).resolve("translation_review",require_local_paths=True)
    snapshot = Qwen4Snapshot.observe(resource)
    snapshot.check(source=True)
    runtime = runtime_projection(snapshot)
    g.require(runtime["identity"] == PRIOR_RUNTIME and runtime["binding"] == resource.fingerprint(), "runtime drift")
    if bridge:
        prepared_index = m.read(Path(args.prepared)/"index.json")
        g.require(prepared_index["registry_sha256"] == registry_sha and prepared_index["source"] == identity, "prepared identity drift")
    m.write(root/"admission.json", {"source":identity,"runtime":runtime,"registry_sha256":registry_sha,
            "initial_plan_sha256":g.digest(initial),"limits":limits,"bridge":bridge})
    manager, attempts, results = ModelLifecycle(), [], []
    phases = [initial]
    raw_root = root/"native-logs"
    raw_root.mkdir(mode=0o700)
    started = time.monotonic()
    status = "BLOCKED_OR_INTERRUPTED"
    try:
        with managed_text_client(manager,resource,timeout_s=180,reasoning_effort="xhigh") as client:
            require_campaign_runtime(client,runtime)
            client.bind_native_attempt_journal(root/"native-campaign.json")
            def check():
                g.require(m.sha(registry)==registry_sha,"registry drift")
                require_campaign_runtime(client,runtime)
                client.check_execution_identity()
            def dispatch(req):
                check()
                g.require(within(attempts,time.monotonic()-started,limits,before=True),"pre-dispatch budget exhausted")
                return client.complete(**req)
            def after(job, response, receipt):
                check()
                capture_raw(raw_root,client,job,receipt)
                g.require(within(attempts,time.monotonic()-started,limits),"measured budget exceeded")
            first = run_phase(initial,root/("vision" if bridge else "control"),attempts,dispatch=dispatch,after=after)
            results.extend(first)
            if bridge:
                cases,gaps = m.bridge_cases(args.media,args.prepared,first)
                downstream = g.plan(cases)
                g.require(initial["physical_count"]+downstream["physical_count"] <= limits["physical"], "bridge plan ceiling")
                m.write(root/"bridge-freeze.json", {"plan_sha256":g.digest(downstream),"gaps":gaps,
                        "vision_results_sha256":g.digest(first)})
                phases.append(downstream)
                results.extend(run_phase(downstream,root/"grounding",attempts,dispatch=dispatch,after=after))
            check()
            check_raw_inventory(raw_root,phases,results)
        stages = manager.selected_stages
        g.require(len(stages)==1 and stages[0].get("gpu_restored") is True and stages[0].get("stage_completed") is True,
                  "owned release missing")
        g.require(within(attempts,time.monotonic()-started,limits), "elapsed through release exceeded")
        status = "DIAGNOSTIC_COMPLETE"
    finally:
        elapsed = time.monotonic()-started
        m.write(root/"lifecycle.json",lifecycle_projection(manager.selected_stages))
        m.write(root/"cost.json", {"attempts":attempts,**costs(attempts),"elapsed_s":elapsed,"within":within(attempts,elapsed,limits)})
        m.write(root/"summary.json", {"status":status,"source":identity,"results_sha256":g.digest(results),
                "assessment":"CENTRAL_PENDING","production_admission":False,**summary(results)})


def replay(args, identity):
    from scripts.qualify_issue84_scope import PRIOR_RUNTIME
    root = Path(args.output).resolve(strict=True)
    record = m.read(root/"summary.json")
    g.require(record["status"]=="DIAGNOSTIC_COMPLETE", "incomplete native campaign; no replay")
    admission = m.read(root/"admission.json")
    bridge = admission["bridge"]
    limits = BRIDGE_LIMITS if bridge else CONTROL_LIMITS
    g.require(admission["source"]==identity and admission["runtime"]["identity"]==PRIOR_RUNTIME
              and admission["limits"]==limits,"replay admission mismatch")
    if bridge:
        prepared_index = m.read(Path(args.prepared)/"index.json")
        g.require(prepared_index["source"]==identity and prepared_index["registry_sha256"]==admission["registry_sha256"], "prepared replay identity")
    initial = m.vision_plan(args.media,args.prepared) if bridge else control_plan()
    g.require(g.digest(initial)==admission["initial_plan_sha256"],"initial plan replay mismatch")
    attempts = []
    phases = [initial]
    results = run_phase(initial,root/("vision" if bridge else "control"),attempts)
    if bridge:
        cases,gaps = m.bridge_cases(args.media,args.prepared,results)
        downstream = g.plan(cases)
        g.require(m.read(root/"bridge-freeze.json")=={"plan_sha256":g.digest(downstream),"gaps":gaps,
                  "vision_results_sha256":g.digest(results)},"derived bridge freeze mismatch")
        phases.append(downstream)
        results.extend(run_phase(downstream,root/"grounding",attempts))
    check_raw_inventory(root/"native-logs",phases,results)
    cost = m.read(root/"cost.json")
    g.require(cost["attempts"]==attempts and all(cost[k]==v for k,v in costs(attempts).items())
              and cost["within"] is True and within(attempts,cost["elapsed_s"],limits),"cost replay mismatch")
    g.require(record=={"status":"DIAGNOSTIC_COMPLETE","source":identity,"results_sha256":g.digest(results),
              "assessment":"CENTRAL_PENDING","production_admission":False,**summary(results)},"summary replay mismatch")
    print({"zero_calls":True,"results_sha256":g.digest(results),"physical":len(attempts),"logical":len(results)})


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("check","controlled","bridge","replay"))
    for name in ("root","commit","output"):
        p.add_argument("--"+name,required=True)
    for name in ("registry","media","prepared"):
        p.add_argument("--"+name)
    p.add_argument("--confirm-live",action="store_true")
    a = p.parse_args()
    identity = source(a)
    if a.action=="check":
        plan=control_plan()
        m.write(a.output,{"source":identity,"plan_sha256":g.digest(plan),"plan":plan,"limits":CONTROL_LIMITS})
    elif a.action=="replay":
        replay(a,identity)
    else:
        if a.action=="bridge":
            g.require(a.media and a.prepared,"bridge input paths required")
        live(a,identity)


if __name__=="__main__":
    main()

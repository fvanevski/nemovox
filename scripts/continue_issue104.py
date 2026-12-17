"""#104 one-shot residual execution, reusing authenticated settled evidence.

No original plan rerun, no new MT, no B01 dispatch, no changed semantic wires.
CPU replay is not native execution. Only previously unexecuted owners may infer.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import time

SCRIPT = Path(__file__).resolve()
spec = importlib.util.spec_from_file_location("issue104_campaign", SCRIPT.with_name("qualify_issue104.py"))
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)

PRIOR_COMMIT = "5327eccb89b2898839b24cd26322e100932b0f73"
PRIOR_TREE = "ccfbdb2a9bbe52d9c2e4298d8ca80c6a7ff61c3e"
PRIOR_EVIDENCE = "6f8cc870dd732e9ec0b4f6f9d488b2728f8a9ccb"
PRIOR_EVIDENCE_TREE = "ceb96c97549b2a4dae10f8e04beb7527a35ab2a1"
PRIOR_EVIDENCE_BLOBS = {
    "admission.json": "a91e08f1100b63d4fe0b036f357a83f86d941bbc",
    "friction.yaml": "f3069ac2e3e6f38581a2c198789cf9584f9a7e09",
    "manifest.json": "b7cf7566b446555378baf01d206ae4eeda2a96f8",
    "preflight.json": "7564ffde254662229ff3eb3e61ca2e7e3da9dde3",
    "preservation.json": "017ba713c0183a880493f45e8165ca78cf3b0daa",
    "summary.json": "612d9a5f20373485f341482bb3a3b415e7d83694",
}
PRIOR_PLAN = "e95cc391c41f124ec50d6c6df37b7df6fae1eb09fe893b00d9b68eefbba7827d"
PRIOR_ARCHIVE = "52425d119f490bbc7959067e698f4cee05bd155c4ad8c96a7ba86141ccc1f36f"
PRIOR_MANIFEST = "ee07bb941ea71d534dfdf34a983bfc08fa8786e1c17f6d92602cfdb9bcb65f7a"
PRIOR_PRODUCER = "fc2b0508728f0ed838847affadd177d9ce95a06429bf52b3edb765ae5b0b5abb"
PRIOR_BENCH = "f261cdb38910bcfa22bc46a738f48ca681e6add98827d007118e33c2866152ff"
REGISTRY = "16ed15f793c44070459ba8bd9afa07fd5ca0cfba49115585d8e268b7642eff30"
RUNTIME = "ed4d17684e349b43c4499c5df6d7f32e62b31907a55c8b5566c9bc07bd291e23"
PRIOR_SESSION = "f84e0a3d78d8472da369a0d3f6a7662f"
PRIOR_ELAPSED_CHARGE = 180  # conservative charge, not an observed duration
MAX_TOTAL_TEXT = 70
PREFIX = "nemovox-104-private/"
REQUIRE = q.require


def admitted_archive(path):
    REQUIRE(path.stat().st_size==27755 and q.sha_file(path)==PRIOR_ARCHIVE,"prior_archive_identity")
    with tarfile.open(path,"r:gz") as t:
        members=t.getmembers()
        names=[m.name for m in members]
        REQUIRE(len(names)==len(set(names))==15 and all(m.isfile() and m.name.startswith(PREFIX)
            and not PurePosixPath(m.name).is_absolute() and ".." not in PurePosixPath(m.name).parts
            and str(PurePosixPath(m.name))==m.name for m in members),"prior_archive_inventory")
        REQUIRE(sum(m.size for m in members)<=8*1024*1024,"prior_archive_size")
        raw={m.name[len(PREFIX):]:t.extractfile(m).read() for m in members}
    REQUIRE(q.sha(raw["manifest.json"])==PRIOR_MANIFEST,"prior_manifest")
    man=json.loads(raw["manifest.json"])
    REQUIRE(set(man["payloads"])==set(raw)-{"manifest.json"} and
        all(q.sha(raw[k])==v["sha256"] and len(raw[k])==v["bytes"] for k,v in man["payloads"].items()),
        "prior_payload_commitments")
    REQUIRE(man["plan_sha256"]==PRIOR_PLAN and man["benchmark_sha256"]==PRIOR_BENCH
            and man["assessment_key_sha256"]==q.KEY_SHA,"prior_manifest_scope")
    return raw


def admitted_prior_checkout(root):
    """Authenticate historical execution separately from its published handback.

    The only admitted current checkout is the known evidence-only direct child.
    No arbitrary descendant, reset, source modification or relaxed clean check.
    """
    root = Path(root).resolve(strict=True)
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root)

    checkout = q.external_root(root, PRIOR_EVIDENCE)
    REQUIRE(checkout == {"commit": PRIOR_EVIDENCE, "tree": PRIOR_EVIDENCE_TREE},
            "prior_evidence_checkout_identity")
    REQUIRE(git("rev-list", "--parents", "-n", "1", PRIOR_EVIDENCE).decode().split()
            == [PRIOR_EVIDENCE, PRIOR_COMMIT]
            and git("rev-parse", PRIOR_COMMIT+"^{tree}").decode().strip() == PRIOR_TREE,
            "prior_evidence_parent_identity")
    raw = git("diff-tree", "--no-commit-id", "-r", "--raw", "--no-abbrev",
              "--no-renames", "-z", PRIOR_COMMIT, PRIOR_EVIDENCE)
    parts = raw.split(b"\0")
    REQUIRE(parts[-1] == b"" and len(parts) == 2*len(PRIOR_EVIDENCE_BLOBS)+1,
            "prior_evidence_delta_inventory")
    actual = list(zip(parts[1:-1:2], parts[0:-1:2], strict=True))
    expected = [
        ((".handoff/issue-104/evidence/final/"+name).encode(),
         (":000000 100644 "+"0"*40+" "+blob+" A").encode())
        for name, blob in PRIOR_EVIDENCE_BLOBS.items()
    ]
    REQUIRE(sorted(actual) == sorted(expected), "prior_evidence_delta_identity")
    REQUIRE(q.sha_file(root/"scripts/qualify_issue104.py") == PRIOR_PRODUCER,
            "original_candidate_drift")
    return checkout


def admitted_prior(args):
    old=Path(args.prior_root).resolve(strict=True)
    REQUIRE(old.is_dir() and old.stat().st_uid==os.getuid() and not old.stat().st_mode&0o077,
            "prior_private_root")
    plan_path=old/"preflight/plan.json"
    REQUIRE(q.sha_file(plan_path)==PRIOR_PLAN and q.sha_file(args.benchmark)==PRIOR_BENCH
            and q.sha_file(args.registry)==REGISTRY,"prior_frozen_input")
    p=q.read(plan_path)
    REQUIRE(p["source"]=={"commit":PRIOR_COMMIT,"tree":PRIOR_TREE}
            and p["producer_sha256"]==PRIOR_PRODUCER and p["registry_sha256"]==REGISTRY
            and p["runtime"]["identity"]==RUNTIME and p["benchmark_sha256"]==PRIOR_BENCH
            and p["assessment_key_sha256"]==q.KEY_SHA and p["limits"]==q.LIMITS
            and p["maximum_text_attempts"]==MAX_TOTAL_TEXT
            and p["unavailable"]==[{"case":"D06","reason":"no_protected_physical_gain_in_frozen_fixture"}],
            "prior_plan_identity")
    admitted_prior_checkout(old/"candidate")
    permit={"plan_sha256":PRIOR_PLAN,"output":str((old/"run").resolve())}
    REQUIRE(q.read(old/"preflight/live-consumption.json")==permit
            and q.read(old/"run/campaign-start.json")==permit,"prior_consumption_identity")
    raw=admitted_archive(old/"run/private-evidence.tar.gz")
    summary=json.loads(raw["summary.json"])
    REQUIRE(summary["status"]=="blocked_or_partial" and summary["plan_sha256"]==PRIOR_PLAN
            and summary["source"]==p["source"],"prior_summary")
    cost=summary["cost"]
    REQUIRE(cost=={"text_attempts":4,"mt_rows":4,"mt_batches":1,"known_work":12856,
        "unknown_charge":0,"native_wall":89.39782275800826,"reserved":110598,
        "stopped":False,"inflight":None},"prior_cost")
    ledger=q.read(old/"run/ledger.json")
    REQUIRE(all(ledger[k]==v for k,v in cost.items()) and
            ledger["identities"]==[[PRIOR_SESSION,i] for i in range(1,5)],"prior_ledger_binding")
    lifecycle=json.loads(raw["b/text/lifecycle.json"])
    REQUIRE(len(lifecycle)==1 and lifecycle[0]["identity"]==RUNTIME
            and lifecycle[0]["gpu_restored"] is True and lifecycle[0]["stage_completed"] is False,
            "prior_release_receipt")
    for name in ("b/editorial/outcome.json","b/text/B01-control/outcome.json","summary.json",
                 "b/text/lifecycle.json"):
        REQUIRE((old/"run"/name).read_bytes()==raw[name],"prior_retained_output_drift")
    work=0; reserve=0; wall=0.; ids=[]
    for arm in ("control","treatment"):
        for stage in ("proposal","comparison"):
            prefix=f"b/text/B01-{arm}/{stage}"
            intent=json.loads(raw[prefix+".intent.json"])
            term=json.loads(raw[prefix+".terminal.json"])
            REQUIRE((old/"run"/(prefix+".intent.json")).read_bytes()==raw[prefix+".intent.json"]
                and (old/"run"/(prefix+".terminal.json")).read_bytes()==raw[prefix+".terminal.json"],
                "prior_intent_terminal_drift")
            reply_path=old/"run"/(prefix+".raw-terminal-local.json")
            REQUIRE(q.sha_file(reply_path)==term["raw_terminal_sha256"],"prior_raw_terminal_digest")
            reply=q.read(reply_path)
            attempt,=reply["_client_request_diagnostics"]["completion_attempts"]
            rec=q.cost_receipt(attempt)
            REQUIRE(rec==term["receipt"] and rec["request_sha256"]==intent["native"]["sha256"]
                and q.wire_info(intent["wire"])==intent["native"]
                and reply["choices"][0]["finish_reason"]==term["finish_reason"]=="stop"
                and json.loads(reply["choices"][0]["message"]["content"])==term["response_projection"],
                "prior_native_terminal_binding")
            work+=rec["uncached_prompt_tokens"]+rec["output_tokens"]
            reserve+=intent["native"]["reserve"];wall+=rec["wall_s"]
            ids.append([rec["session_id"],rec["native_request_id"]])
    mt_int=json.loads(raw["b/editorial/mt-1.intent.json"])
    mt=json.loads(raw["b/editorial/mt-1.terminal.json"])
    REQUIRE((old/"run/b/editorial/mt-1.intent.json").read_bytes()==raw["b/editorial/mt-1.intent.json"]
            and q.sha_file(old/"run/b/editorial/mt-1.terminal.json")==mt["raw_terminal_sha256"]
            and mt["batch"]["gpu_restored"] is True and len(mt["rows"])==4
            and all(r["state"]=="succeeded" for r in mt["rows"]),"prior_mt_terminal_binding")
    work+=sum(r["input_tokens"]+r["output_tokens"] for r in mt["rows"])
    reserve+=mt_int["reserve"];wall+=mt["batch"]["wall_s"]
    REQUIRE(work==cost["known_work"] and reserve==cost["reserved"] and
            math.isclose(wall,cost["native_wall"],rel_tol=0,abs_tol=1e-6) and ids==ledger["identities"],
            "prior_cost_reconciliation")
    return old,p,raw,ledger


def source_binding(old,p):
    from nvidia_transcribe import embedded_source as es
    pre=old/"preflight/b"
    media=pre/"authored.mkv"
    receipt=q.read(pre/"supplement-receipt.json")
    source=q.read(pre/"editorial-contract.json")["source"]
    # Re-observe actual unchanged container (CPU only); no regeneration or
    # fabricated media identity. Require exact retained receipt and source.
    observed,actual=es.acquire(media,route="supplement",stream=1,audio=0,language="zh")
    REQUIRE(q.sha_file(media)==p["b"]["media_sha256"]
        and observed==receipt and receipt["sha256"]==p["b"]["supplement_sha256"]
        and actual==source,"retained_media_binding")
    return receipt,source


class ReplayLedger:
    """Only an exact retained reply may satisfy each expected canonical call."""
    def __init__(self,old,raw):
        self.old=old;self.raw=raw;self.used=[]
        self.state={"stopped":False}
    def stop(self,reason):
        self.state["stopped"]=True
    def dispatch(self,client,wire,prefix,canonical_sha=None):
        stage=prefix.name
        REQUIRE(not self.state["stopped"] and stage in ("proposal","comparison")
                and stage not in self.used,"unexpected_replay_request")
        p="b/text/B01-treatment/"+stage
        intent=json.loads(self.raw[p+".intent.json"])
        term=json.loads(self.raw[p+".terminal.json"])
        REQUIRE(wire==intent["wire"] and q.wire_info(wire)==intent["native"]
                and canonical_sha==intent["canonical_wire_sha256"],"replay_wire_drift")
        raw_path=self.old/"run"/(p+".raw-terminal-local.json")
        REQUIRE(q.sha_file(raw_path)==term["raw_terminal_sha256"],"replay_response_drift")
        self.used.append(stage)
        return q.read(raw_path)


class NoNative:
    def __init__(self,report):
        self.execution_receipt=report["observed_review_runtime"]
        self.execution_fingerprint=report["resource_fingerprint"]
        self.verified_errors=report["native_verified_errors"]
    def complete(self,**kwargs):
        raise AssertionError("offline replay must not dispatch native requests")


def capture_case(case,arm,plan,dest,**kwargs):
    c=q.review_case(case,arm,capture_directory=dest,**kwargs)
    expected=plan["cases"][case["id"]][arm]
    wires=deepcopy(expected["wires"])
    if case["id"].startswith("D") and arm=="treatment":
        wires["comparison"]=expected["d_control"]
    REQUIRE(c["wires"]==wires and c["fixture_initial_sha256"]==expected["fixture_initial_sha256"]
            and c["geometry"]==expected["geometry"]
            and c["provider_receipts"]==expected["provider_receipts"],"residual_frozen_wire_drift")
    return c


def b_preflight(args):
    old,p,raw,_=admitted_prior(args)
    REQUIRE(q.exact_root(Path.cwd(),q.B_SHA)==p["b_source"],"b_candidate_identity")
    receipt,source=source_binding(old,p)
    output=Path(args.output)
    captures=[]
    for case in q.benchmark(args.benchmark)["cases"]:
        if not case["id"].startswith("B"):continue
        for arm in q.arms(case):
            capture_case(case,arm,p,output/(case["id"]+"-"+arm),
                embedded=receipt if arm=="treatment" else None,
                embedded_media_source=source if arm=="treatment" else None)
            captures.append([case["id"],arm])
    original=q.read(old/"run/b/text/B01-treatment/raw-review-local.json")
    case=next(c for c in q.benchmark(args.benchmark)["cases"] if c["id"]=="B01")
    replay=ReplayLedger(old,raw)
    dest=q.mkdir(output/"recovered")
    result=q.review_case(case,"treatment",client=NoNative(original),ledger=replay,
        directory=dest,planned=p["cases"]["B01"]["treatment"],embedded=receipt,
        embedded_media_source=source,delivery_replay=True)
    REQUIRE(result is not None and replay.used==["proposal","comparison"] and
            not replay.state["stopped"],"incomplete_retained_reply_replay")
    after=q.read(dest/"raw-review-local.json")
    fields=("status","resource_fingerprint","embedded_source_review","reviewed","changed",
            "comparative_calls","comparative_rejections","recording_context_sha256",
            "native_attempts","native_verified_errors","errors")
    REQUIRE(all(after[k]==original[k] for k in fields),"replayed_review_semantic_or_attempt_drift")
    REQUIRE(all(result["physical"][fmt]["events"] for fmt in ("srt","ass")),"recovered_delivery_missing")
    # Exercise the actual B validator, including failures which a bare
    # receipt attachment or report-dropping workaround would conceal.
    from nvidia_transcribe.embedded_text import EmbeddedTextError
    co,_=q.cohort(case,"treatment")
    rows=q.read(dest/"selected-local.json")
    negatives=[]
    for label,bad_receipt,bad_source,bad_report,reason in (
        ("media",receipt,{**source,"content_sha256":"0"*64},after,"embedded_source_media_binding"),
        ("receipt",{**receipt,"sha256":"0"*64},source,after,"embedded_route_receipt_identity"),
        ("review",receipt,source,{**after,"embedded_source_review":{
            **after["embedded_source_review"],"eligible_groups_sha256":"0"*64}},"embedded_review_source_binding")):
        rejected=output/("negative-"+label)
        try:
            q.render_bound_case(rejected,co,rows,bad_report,bad_receipt,bad_source)
        except EmbeddedTextError as exc:
            REQUIRE(str(exc)==reason and not rejected.exists(),"wrong_negative_render_boundary")
            negatives.append({"case":label,"reason":reason,"status":"rejected_before_render"})
        else:
            raise q.Blocked("invalid_embedded_render_admitted:"+label)
    q.write(output/"recovery.json",{"status":"offline_replay_pass",
        "prior_archive_sha256":PRIOR_ARCHIVE,"prior_plan_sha256":PRIOR_PLAN,
        "original_report_sha256":q.sha_file(old/"run/b/text/B01-treatment/raw-review-local.json"),
        "replayed_report_sha256":q.sha_file(dest/"raw-review-local.json"),
        "recovered_outcome_sha256":q.sha_file(dest/"outcome.json"),
        "matched_report_fields":list(fields),"reused_native_ids":[[PRIOR_SESSION,3],[PRIOR_SESSION,4]],
        "new_native_attempts":0,"cpu_rendered_arms":captures,"negative_authority_checks":negatives})


def child(root,mode,args,output,extra=()):
    env={**os.environ,"PYTHONPATH":"src:.","PYTHONDONTWRITEBYTECODE":"1"}
    subprocess.run([sys.executable,str(SCRIPT),mode,"--prior-root",str(args.prior_root),
        "--benchmark",str(args.benchmark),"--registry",str(args.registry),"--output",str(output),
        *map(str,extra)],cwd=root,env=env,check=True)


def prepare(args):
    old,p,_,ledger=admitted_prior(args)
    ident=q.exact_root(Path.cwd(),args.commit)
    REQUIRE(q.external_root(args.b_root,q.B_SHA)==p["b_source"]
            and q.external_root(args.d_root,q.D_SHA)==p["d_source"],"preserved_candidate_drift")
    root=q.safe_root(args.output)
    cases=q.benchmark(args.benchmark)["cases"]
    captures=[];d={}
    for case in cases:
        cid=case["id"]
        if cid.startswith("B") or cid=="D06":continue
        for arm in q.arms(case):
            cap=capture_case(case,arm,p,root/(cid+"-"+arm))
            captures.append([cid,arm])
            if cid.startswith("D") and arm=="control":
                d[cid]={"control":cap}
    q.write(root/"d-input.json",d)
    q.child(args.d_root,"d-transform",["--input",root/"d-input.json","--output",root/"d-plan.json"])
    transformed=q.read(root/"d-plan.json")
    for cid in d:
        REQUIRE(transformed[cid]==p["cases"][cid],"frozen_d_transform_drift")
    bdir=q.mkdir(root/"b")
    child(args.b_root,"b-preflight",args,bdir)
    recovery=q.read(bdir/"recovery.json")
    REQUIRE(recovery["status"]=="offline_replay_pass" and recovery["new_native_attempts"]==0
            and len(recovery["negative_authority_checks"])==3,
            "recovered_b01_not_qualified")
    runtime=q.observe_runtime(q.load_model_resources(args.registry).resolve(
        "translation_review",require_local_paths=True),root/"runtime.json")
    REQUIRE(all(runtime[k]==p["runtime"][k] for k in ("identity","binding","policy","files","declared_context_limit"))
            and runtime["declared_context_limit"]>=q.MAX_RESERVE,"runtime_drift")
    # Same plan semantics, no new media or request projection. Bind correction
    # and predecessor costs without changing the original consumed plan.
    plan=deepcopy(p)
    plan["source"]=ident
    plan["producer_sha256"]=q.sha_file(q.SCRIPT)
    plan["continuation"]={"prior_plan_sha256":PRIOR_PLAN,"prior_archive_sha256":PRIOR_ARCHIVE,
        "prior_source":p["source"],"prior_checkout":admitted_prior_checkout(old/"candidate"),
        "retained_cost":{k:ledger[k] for k in (
            "text_attempts","mt_rows","mt_batches","known_work","unknown_charge","native_wall","reserved")},
        "prior_elapsed_charge_s":PRIOR_ELAPSED_CHARGE,"max_new_text_attempts":66,
        "new_mt_rows":0,"reused_cases":["B01-control","B01-treatment","b/editorial"],
        "recovered_outcome_sha256":recovery["recovered_outcome_sha256"],
        "recovery_sha256":q.sha_file(bdir/"recovery.json"),
        "continuation_producer_sha256":q.sha_file(SCRIPT),
        "cpu_rendered_arms":captures+recovery["cpu_rendered_arms"]}
    REQUIRE(len(plan["continuation"]["cpu_rendered_arms"])==38,"preflight_arm_inventory")
    q.write(root/"plan.json",plan)
    print(json.dumps({"status":"continuation_preflight_pass","plan_sha256":q.sha_file(root/"plan.json"),
        "cpu_rendered_arms":38,"new_native_attempts":0,"max_new_text_attempts":66,
        "remaining_charged_work":q.MAX_WORK-ledger["known_work"],
        "remaining_native_wall_s":q.MAX_NATIVE_WALL-ledger["native_wall"],
        "remaining_elapsed_s":q.MAX_ELAPSED-PRIOR_ELAPSED_CHARGE}))


class ResidualLedger(q.Ledger):
    def reserve(self,reserve,wall,*,text=0,mt_rows=0):
        if not (text==1 and mt_rows==0 and self.state["text_attempts"]<MAX_TOTAL_TEXT):
            self.stop("residual_inventory_exceeded")
            raise q.Blocked("residual_inventory_exceeded")
        super().reserve(reserve,wall,text=text,mt_rows=mt_rows)


def admitted_continuation(args,p):
    plan=q.load_plan(args)
    c=plan["continuation"]
    REQUIRE(c["prior_plan_sha256"]==PRIOR_PLAN and c["prior_archive_sha256"]==PRIOR_ARCHIVE
            and c["continuation_producer_sha256"]==q.sha_file(SCRIPT)
            and c["max_new_text_attempts"]==66 and c["new_mt_rows"]==0
            and c["prior_elapsed_charge_s"]==PRIOR_ELAPSED_CHARGE
            and c["prior_checkout"]=={"commit":PRIOR_EVIDENCE,"tree":PRIOR_EVIDENCE_TREE}
            and len(c["cpu_rendered_arms"])==38,"continuation_admission")
    baseline=deepcopy(plan)
    del baseline["continuation"]
    baseline["source"]=p["source"]
    baseline["producer_sha256"]=p["producer_sha256"]
    REQUIRE(baseline==p,"continuation_changed_frozen_plan")
    pre=Path(args.plan).parent/"b"
    REQUIRE(q.sha_file(pre/"recovery.json")==c["recovery_sha256"]
            and q.sha_file(pre/"recovered/outcome.json")==c["recovered_outcome_sha256"],
            "continuation_recovery_drift")
    return plan


def b_live(args):
    old,p,_,_=admitted_prior(args)
    plan=admitted_continuation(args,p)
    REQUIRE(q.exact_root(Path.cwd(),q.B_SHA)==p["b_source"],"b_candidate_identity")
    root=Path(args.output)
    permit={"plan_sha256":args.plan_sha256,"output":str(root.parent.resolve()),
            "prior_plan_sha256":PRIOR_PLAN}
    REQUIRE(q.read(old/"continuation-consumption.json")==permit
        and q.read(root.parent/"continuation.json")==permit and root==root.parent/"b",
        "residual_b_authority")
    q.write(root/"started.json",permit)
    receipt,source=source_binding(old,p)
    q.text_phase(q.mkdir(root/"text"),q.benchmark(args.benchmark),plan,args.registry,
        ResidualLedger(root.parent),b_only=True,embedded=receipt,embedded_media_source=source,
        skip_cases=("B01",))


def run(args):
    REQUIRE(args.confirm_live,"explicit_continuation_authority")
    old,p,_,prior_ledger=admitted_prior(args)
    plan=admitted_continuation(args,p)
    REQUIRE(q.exact_root(Path.cwd(),args.commit)==plan["source"] and
        q.external_root(args.b_root,q.B_SHA)==p["b_source"] and
        q.external_root(args.d_root,q.D_SHA)==p["d_source"],"continuation_source_identity")
    root=q.safe_root(args.output)
    permit={"plan_sha256":args.plan_sha256,"output":str(root.resolve()),"prior_plan_sha256":PRIOR_PLAN}
    # Separate one-time continuation authority, never edit prior consumed
    # plan, ledger, execution output or archive.
    q.write(old/"continuation-consumption.json",permit)
    q.write(root/"continuation.json",permit)
    copied=deepcopy(prior_ledger)
    copied["started"]=time.monotonic()-PRIOR_ELAPSED_CHARGE
    q.write(root/"ledger.json",copied)
    ledger=ResidualLedger(root)
    pre=Path(args.plan).parent/"b"
    recovered=q.mkdir(root/"recovered")
    shutil.copyfile(pre/"recovered/outcome.json",recovered/"outcome.json")
    shutil.copyfile(pre/"recovery.json",recovered/"recovery.json")
    status="blocked_or_partial"
    try:
        child(args.b_root,"b-live",args,q.mkdir(root/"b"),
            ("--plan",args.plan,"--plan-sha256",args.plan_sha256))
        ledger=ResidualLedger(root)
        q.text_phase(q.mkdir(root/"main"),q.benchmark(args.benchmark),plan,args.registry,ledger)
        status="executed_pending_assessment"
    finally:
        if q.sha_file(args.registry)!=REGISTRY:
            status="registry_drift"
        q.export(root,plan,args.plan_sha256,status)


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="mode",required=True)
    for mode in ("prepare","run","b-preflight","b-live"):
        p=sub.add_parser(mode)
        for field in ("prior-root","benchmark","registry","output"):
            p.add_argument("--"+field,required=True,type=Path)
        if mode in ("prepare","run"):
            for field in ("commit","b-root","d-root"):
                p.add_argument("--"+field,required=True)
        if mode in ("run","b-live"):
            p.add_argument("--plan",required=True,type=Path)
            p.add_argument("--plan-sha256",required=True)
        if mode=="run":
            p.add_argument("--confirm-live",action="store_true")
    args=parser.parse_args()
    {"prepare":prepare,"run":run,"b-preflight":b_preflight,"b-live":b_live}[args.mode](args)


if __name__=="__main__":
    main()

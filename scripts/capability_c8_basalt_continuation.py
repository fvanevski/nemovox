"""C8 Basalt-only continuation. Retained C8 plan and controls are immutable."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

from scripts.capability_eval import (
    _pairs, digest, keys, private_file, private_root, read_private, require,
    verify_git_source, verify_execution_source, write_private,
)
from scripts.capability_adapters import file_sha, gpu
from scripts.capability_c7 import read_result
from scripts.capability_c7_runtime import preflight
from scripts.capability_c8 import release_check, run_reasoning
from scripts.capability_c8_evidence import (
    control_cfg, load_rows, qe_requests, reason_plan, reason_summary, retained,
)
from scripts.capability_c8_runtime import (
    ROOT, basalt_session, c8_contract, check_basalt, require_free, stat_identity,
)

CONTRACT=ROOT/"docs/capability-evaluation/ISSUE_59_C8_BASALT_CONTINUATION.json"

def contract():
    return json.loads(CONTRACT.read_text(encoding="utf-8"))

def verify_release(release, expected, code, c):
    keys(release,"schema code_sha contract_sha256 prior_plan_sha256 config_sha256")
    require(release=={"schema":"nemovox-issue59-c8-basalt-release/v1",
                       "code_sha":code,"contract_sha256":digest(c),
                       "prior_plan_sha256":c["plan_sha256"],
                       "config_sha256":c["config"]["sha256"]}
            and digest(release)==expected,"continuation_release_binding")

def sha(data):
    return hashlib.sha256(data).hexdigest()

def accepted_summary(archive,c):
    # Exact accepted archive, no extraction and no use of untrusted filenames.
    p=private_file(archive)
    require(p.stat().st_size==26301,"prior_archive_size")
    raw=p.read_bytes()
    require(sha(raw)==c["prior_archive_sha256"],"prior_archive_identity")
    with tarfile.open(fileobj=io.BytesIO(raw),mode="r:gz") as t:
        members=t.getmembers()
        require(len(members)==45 and len({m.name for m in members})==45
                and all(m.isfile() and Path(m.name).name==m.name
                        and m.name not in {".",".."} for m in members),"prior_archive_members")
        b=t.extractfile("summary.json").read()
    require(sha(b)==c["prior_summary_sha256"],"prior_summary_identity")
    s=json.loads(b,object_pairs_hook=_pairs)
    require(s["schema"]=="nemovox-c8-summary/v1" and s["code_sha"]==c["prior_head"]
            and s["release_sha256"]==c["prior_release_sha256"]
            and s["qualification"] is False and s["test_content_read"] is False,
            "prior_summary_scope")
    return s

def ensure_unattempted(path,plan):
    private_root(path)
    require(not any((path/name).exists() for name in
            ("attempt.json","stage.json","ready.json","deployment.json","release.json",
             "server-private.log","gpu-samples.json"))
            and not list(path.glob("*.attempt"))
            and not load_rows(path,plan["requests"],individual_attempts=True),
            "prior_basalt_attempt_exists")

def continuity(prior,dev,archive,old_release,c):
    old=c8_contract()
    require(digest(old)==c["prior_contract_sha256"],"prior_contract_identity")
    release_check(read_private(old_release),c["prior_release_sha256"],c["prior_head"],old)
    s=accepted_summary(archive,c)
    cohort,rows=retained(dev,old)
    plan=read_private(prior/"reason-plan-private.json")
    require(digest(plan)==c["plan_sha256"]
            and plan==reason_plan(cohort,rows,c["prior_head"],c["prior_release_sha256"])
            and Counter(x["kind"] for x in plan["requests"])==c["work"],"prior_plan_identity")
    ensure_unattempted(prior/"basalt",plan)
    # Validate every retained request/receipt pair, not merely summary counts.
    n=load_rows(prior/"ninfer",plan["requests"],individual_attempts=True)
    q=load_rows(prior/"metricx",qe_requests(plan))
    r,state,res=read_result(prior/"riva",cohort,control_cfg("riva"),
                            c["prior_head"],c["prior_release_sha256"])
    require(len(n)==76 and len(q)==72 and len(r)==120 and state=="returned"
            and all(x["state"]=="succeeded" for group in (n,q,r) for x in group.values())
            and digest(n)==c["receipt_sets"]["ninfer"]
            and digest(q)==c["receipt_sets"]["metricx"]
            and digest(res)==c["receipt_sets"]["riva"],"completed_receipt_sets")
    # Original complete safe projection must reproduce, including attempts.
    require(reason_summary(plan,prior)==s["reasoning"]
            and s["translation"]["riva_receipt_set_sha256"]==digest(res)
            and s["translation"]["cohort_sha256"]==digest(cohort)
            and all(g["all_model_matched"]==40 for g in s["translation"]["groups"].values()),
            "prior_projection_mismatch")
    for name,key in (("candidate-review-private","review_packet_sha256"),
                     ("source-review-private","source_review_sha256"),
                     ("reference-and-blind-key-private","key_sha256")):
        require(digest(read_private(prior/(name+".json")))==s["translation"][key],"prior_review_packet_drift")
    return plan,s

def exclusive_bytes(path,data):
    private_root(path.parent)
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,"wb") as f:
        f.write(data);f.flush();os.fsync(f.fileno())

def bound_config(old,c,path,template):
    spec=c["config"]
    data=template.read_bytes()
    require(len(data)==spec["bytes"] and sha(data)==spec["sha256"],"frozen_config_identity")
    if path.exists():
        require(private_file(path).read_bytes()==data,"private_config_drift")
    else:
        exclusive_bytes(path,data)
    cfg=deepcopy(old["basalt"])
    live=spec["live_path"]
    matches=[i for i,f in enumerate(cfg["files"]) if f[0]==live]
    require(len(matches)==1 and cfg["files"][matches[0]][2]==spec["sha256"],"original_config_binding")
    idx=matches[0]
    cfg["files"][idx]=[str(path),spec["bytes"],spec["sha256"]]
    argv=cfg["argv"]
    require(argv.count("--config")==1 and argv[argv.index("--config")+1]==Path(live).name,
            "original_config_argv")
    argv[argv.index("--config")+1]=str(path)
    return cfg

def live_snapshot(path):
    p=Path(path)
    before=stat_identity(p)
    require(p.resolve(strict=True)==p and p.is_file(),"ordinary_config_path")
    h=file_sha(p)
    require(stat_identity(p)==before,"ordinary_config_read_race")
    return {"sha256":h,"stat_identity":before}

def retry_allowed(d,plan):
    # No replay of any submitted or uncertain request, even a failed probe.
    require((d/"attempt.json").exists()
            and read_private(d/"attempt.json")=={"plan_sha256":digest(plan),"arm":"basalt"}
            and not list(d.glob("*.attempt"))
            and not load_rows(d,plan["requests"],individual_attempts=True),"retry_request_boundary")
    stage=read_private(d/"stage.json")
    require(stage["failure_kind"] is not None and not stage["stage_completed"]
            and not stage["counts"],"retry_startup_failure")
    samples=read_private(d/"gpu-samples.json")["summary"]
    require(samples["resource_restored"] is True and samples["owned_cleanup_proved"] is True,
            "retry_restoration")
    if samples["owned_workload_started"]:
        release=read_private(d/"release.json")
        require(release["released"] is True and release["port_free"] is True,"retry_owned_release")

def run_arm(root,plan,c,retry,reason):
    # Separate attempt directory for the one admissible startup-only recovery.
    # Same plan, same configuration, no modification of C8 or first attempt.
    target=root/"recovery" if retry else root/"initial"
    if retry:
        require(isinstance(reason,str) and 0<len(reason.strip())<=500,"recovery_reason_required")
        retry_allowed(root/"initial"/"basalt",plan)
        require(not target.exists(),"recovery_exists")
    else:
        require(not (root/"recovery").exists() and reason is None,"initial_attempt_only")
    if not target.exists():
        target.mkdir(mode=0o700)
        (target/"basalt").mkdir(mode=0o700)
    target=private_root(target);d=private_root(target/"basalt")
    require(not (d/"attempt.json").exists(),"no_replay")
    cfg=bound_config(c8_contract(),c,d/"config.json",ROOT/c["config"]["path"])
    # Full exact asset verification before attempt marker and native launch.
    live=Path(c["config"]["live_path"])
    before=live_snapshot(live)
    ident=check_basalt(cfg)
    require_free(8001);gpu(27000)
    _,baseline=preflight(d)
    require_free(8001);gpu(27000)
    if retry:
        write_private(d/"recovery-authority.json",{"reason":reason,"prior_zero_requests":True,
                      "prior_restoration_verified":True,"plan_sha256":digest(plan)})
    write_private(d/"continuation-admission.json",{"prior_plan_sha256":digest(plan),
        "config_sha256":c["config"]["sha256"],"ordinary_config_before":before,
        "ordinary_config_matches_uploaded":before["sha256"]==c["config"]["observed_live_sha256"],
        "argv_sha256":digest(cfg["argv"]),"recovery":retry})
    try:
        return run_reasoning("basalt",target,plan,basalt_session(cfg,d,baseline,ident))
    finally:
        after=live_snapshot(live)
        write_private(d/"ordinary-config-continuity.json",{"before":before,"after":after,
                     "unchanged":before==after,"evaluation_config_sha256":file_sha(d/"config.json")})
        require(before==after,"ordinary_config_changed_during_run")
        require(file_sha(d/"config.json")==c["config"]["sha256"],"evaluation_config_drift")

def public_rubric(reason):
    # Authored expectations only; dependent reversals are not independent cases.
    from scripts.capability_c8_evidence import fixture
    rubric={r["specimen"]:r for r in fixture()["rubric"]}
    result={}
    for name,arm in reason["arms"].items():
        cats={};cases={}
        for row in arm["authored"]:
            r=rubric[row["specimen"]]
            key=r["category"]
            if r["provisional_preference"]=="option-x":key="decisive"
            elif r["provisional_preference"]=="both_bad":key="both_bad"
            elif r["provisional_preference"]=="ambiguous":key="ambiguous"
            elif r["provisional_preference"]=="equivalent":key="equivalent"
            cat=cats.setdefault(key,{"planned":0,"valid":0,"rubric_agreement":0})
            cat["planned"]+=1
            if row["state"]=="succeeded":
                cat["valid"]+=1
                cat["rubric_agreement"]+=int(row["choice"]==r["provisional_preference"])
            cases.setdefault(row["specimen"],[]).append(row)
        matched=[x for x in cases.values() if len(x)==2 and all(r["state"]=="succeeded" for r in x)]
        result[name]={"categories":cats,"distinct_cases":len(cases),
                      "both_orders_valid":len(matched),
                      "consistent_orders":sum(x[0]["choice"]==x[1]["choice"] for x in matched)}
    return result

def summarize(root,prior,plan,s,c,code,release_sha):
    # An admission-only recovery directory is NOT a new evaluated attempt.
    initial=root/"initial"/"basalt";recovery=root/"recovery"/"basalt"
    chosen=recovery if (recovery/"attempt.json").exists() else initial
    if chosen==recovery:
        retry_allowed(initial,plan)
        recovery_record=read_private(recovery/"recovery-authority.json")
        require(recovery_record["plan_sha256"]==digest(plan),"recovery_plan_binding")
    # Preserve original C8 projection unchanged except Basalt and comparisons.
    result=reason_summary(plan,prior,basalt_root=chosen)
    require(result["arms"]["ninfer"]==s["reasoning"]["arms"]["ninfer"]
            and result["metricx"]["receipt_set_sha256"]==c["receipt_sets"]["metricx"]
            and result["plan_sha256"]==c["plan_sha256"],"retained_projection_drift")
    attempts=[]
    for d in (initial,recovery):
        if not d.exists():continue
        x={"attempt":d.parent.name,"attempt_recorded":(d/"attempt.json").exists()}
        for name in ("continuation-admission","ordinary-config-continuity","stage","recovery-authority"):
            if (d/(name+".json")).exists():x[name]=read_private(d/(name+".json"))
        if (d/"deployment.json").exists():
            x["deployment"]=read_private(d/"deployment.json")
        attempts.append(x)
    return {"schema":"nemovox-c8-basalt-continuation-summary/v1","code_sha":code,
            "release_sha256":release_sha,"prior_head":c["prior_head"],
            "prior_archive_sha256":c["prior_archive_sha256"],"prior_plan_sha256":digest(plan),
            "translation":s["translation"],"reasoning":result,"authored_rubric":public_rubric(result),
            "basalt_attempts":attempts,"qualification":False,"test_content_read":False,
            "conversation_independence":"UNVERIFIED","natural_assessment":"NOT_ASSESSED"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","run","summarize"])
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--prior-c8",required=True,type=Path)
    p.add_argument("--prior-dev",required=True,type=Path)
    p.add_argument("--prior-archive",required=True,type=Path)
    p.add_argument("--prior-release",required=True,type=Path)
    p.add_argument("--release",required=True,type=Path)
    p.add_argument("--release-sha",required=True)
    p.add_argument("--output",type=Path)
    p.add_argument("--live",action="store_true")
    p.add_argument("--recover-startup",action="store_true")
    p.add_argument("--recovery-reason")
    a=p.parse_args()
    root=private_root(a.root);prior=private_root(a.prior_c8);dev=private_root(a.prior_dev)
    require(all(root!=x and not root.is_relative_to(x) and not x.is_relative_to(root)
                for x in (prior,dev)),"separate_continuation_root")
    c=contract()
    code=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    verify_git_source(ROOT,code,[Path(__file__).absolute(),CONTRACT,ROOT/c["config"]["path"],
            ROOT/"scripts/capability_c8.py",ROOT/"scripts/capability_c8_runtime.py",
            ROOT/"scripts/capability_c8_evidence.py"])
    verify_execution_source({"code_sha":code},{})
    verify_release(read_private(a.release),a.release_sha,code,c)
    plan,s=continuity(prior,dev,a.prior_archive,a.prior_release,c)
    prepared={"prior_plan_sha256":digest(plan),"prior_archive_sha256":c["prior_archive_sha256"],
              "receipt_sets":c["receipt_sets"],"work":c["work"],"code_sha":code,
              "release_sha256":a.release_sha,"config_sha256":c["config"]["sha256"]}
    if a.action=="prepare":
        require(not a.live and not a.recover_startup and a.recovery_reason is None
                and a.output is not None,"prepare_only")
        require(sha((ROOT/c["config"]["path"]).read_bytes())==c["config"]["sha256"],"frozen_config_identity")
        write_private(root/"prepared.json",prepared);write_private(a.output,prepared)
        return 0
    require(read_private(root/"prepared.json")==prepared,"prepared_identity")
    if a.action=="summarize":
        require(not a.live and not a.recover_startup and a.recovery_reason is None
                and a.output is not None,"summary_only")
        write_private(a.output,summarize(root,prior,plan,s,c,code,a.release_sha))
        return 0
    require(a.live and a.output is None and shutil.disk_usage(root).free>=22*2**30,"live_or_storage")
    return run_arm(root,plan,c,a.recover_startup,a.recovery_reason)

if __name__=="__main__":
    raise SystemExit(main())

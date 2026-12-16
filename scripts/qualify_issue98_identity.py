"""Issue 98 focused identity/title and conservative admission refinement.

Existing B3 archives are immutable controls/diagnostics, not successful v2
gate qualification. At most two new natural allocations plus the two
specifically affected retained controls; no new inference on prior exposed
adequate Case 1 or original unexecuted Case 2.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
import os
import sys
from pathlib import Path, PurePosixPath
import tarfile

from nvidia_transcribe import connected_units, evidence_proportionality as ep
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.translation_review import _evidence_request_schema, _native_proposals
from scripts.qualify_issue98 import (LIMITS, Ledger, Bounded, inputs, prior_evidence,
    realized, source, work)
from scripts.qualify_issue97 import safe_root
from scripts.qualify_practical_review import (private_dir, stable_read, observe_runtime,
    require_campaign_runtime, lifecycle_projection)
from scripts.reference_qc import require, sha_file, write_new, is_sha

SCHEMA = "nemovox-98-contextual-identity-refinement/v1"
ARCHIVE = "10b05be41ff65523d2bf275955ecbd3ed9a0d10b9deff0b92e3d08ad6f37944c"
MANIFEST = "72e39021185db43b335a52bafc3d4e3700b4bb3af37c3b6598503964945dfc65"
PRODUCER = "080596038184737e09925155a83c601fb6a8b101"
PLAN = "c78d42e651918ef3ac45e827e038c3f3ba048da01baccd01aa1ac0f9c2d588bf"


def retained(archive_path, prior_path):
    old = prior_evidence(prior_path)
    require(sha_file(archive_path) == ARCHIVE, "Wrong continuation archive")
    with tarfile.open(archive_path, "r:gz") as archive:
        members = archive.getmembers()
        names = [m.name for m in members]
        require(len(names) == len(set(names)) == 151
                and all(m.isfile() and not PurePosixPath(m.name).is_absolute()
                        and ".." not in PurePosixPath(m.name).parts
                        and str(PurePosixPath(m.name)) == m.name for m in members),
                "Unsafe continuation inventory")
        def raw(name):
            return archive.extractfile(name).read()
        manifest = raw("manifest.json")
        require(hashlib.sha256(manifest).hexdigest() == MANIFEST, "Wrong continuation manifest")
        items = json.loads(manifest)["items"]
        require(set(items) == set(names)-{"manifest.json"}, "Incomplete continuation manifest")
        for name, item in items.items():
            data = raw(name)
            require(len(data) == item["size"] and hashlib.sha256(data).hexdigest() == item["sha256"],
                    "Continuation payload mismatch")
        plan_raw = raw("plan/plan.json")
        require(hashlib.sha256(plan_raw).hexdigest() == PLAN, "Wrong continuation plan")
        old_plan = json.loads(plan_raw)
        campaign = json.loads(raw("campaign/campaign.json"))
        require(campaign["source_commit"] == PRODUCER and campaign["plan_sha256"] == PLAN
                and campaign["prior"] == old and old_plan["prior"] == old,
                "Continuation source/prior mismatch")
        l = campaign["ledger"]
        require(l["attempts_reserved"] == l["successful_terminals"] == l["settled"] == 15
                and l["visual_reserved"] == 4 and l["known_work_tokens"] == 123145
                and l["unknown_work_attempts"] == l["verified_error_terminals"] == 0
                and not l["stopped"], "Continuation ledger mismatch")
        cases = old_plan["cases"]
        require(len(cases)==2 and [c["stratum"] for c in cases]==["caption_empty","caption_positive"],
                "Unexpected retained controls")
        diagnostics = []
        for i, case in enumerate(cases,1):
            selected = json.loads(raw(f"campaign/case-{i:02d}/A/selected.json"))
            obs = [r["translation_review_evidence"] for r in selected
                   if connected_units.uid(r) in case["target_ids"] and "translation_review_evidence" in r]
            require(obs and all(r["status"]=="observed" for r in obs), "Missing retained observation")
            diagnostics.append({"case": case, "observations": obs})
        template = json.loads(raw("campaign/case-01/A/call-001.terminal.json"))["wire"]
        prior = {**old, "continuation_archive": ARCHIVE, "continuation_plan": PLAN,
                 "attempts_reserved": old["attempts_reserved"]+l["attempts_reserved"],
                 "visual_reserved": old["visual_reserved"]+l["visual_reserved"],
                 "known_work_tokens": old["known_work_tokens"]+l["known_work_tokens"],
                 "native_wall_s": old["native_wall_s"]+l["native_wall_s"],
                 "elapsed_s": old["elapsed_s"]+l["elapsed_s"],
                 "success_terminals": old["success_terminals"]+l["successful_terminals"],
                 "excluded_media": sorted(set(old["excluded_media"])|{c["media_sha256"] for c in cases}),
                 "excluded_families": sorted(set(old["excluded_families"])|{c["source_family"] for c in cases})}
    require(sha_file(archive_path)==ARCHIVE, "Continuation archive drift")
    return prior, diagnostics, template


def validate_new(cases, prior):
    require(isinstance(cases,list) and len(cases)<=2, "At most two new natural families")
    for c in cases:
        require(c["exposure"]=="novel_screened" and c["stratum"] in ("caption_empty",)
                and isinstance(c["source_family"],str) and c["source_family"]
                and c["source_family"] not in prior["excluded_families"]
                and c["media_sha256"] not in prior["excluded_media"]
                and is_sha(c["source_first_key_sha256"])
                and sha_file(c["source_first_key"])==c["source_first_key_sha256"]
                and isinstance(c["screening_basis"],str) and c["screening_basis"],
                "New source-first independent admission required")
        inputs(c)
    for field in ("media_sha256","source_family"):
        require(len({c[field] for c in cases})==len(cases), "Duplicate new family/media")


def controls(template):
    """One authored negative control; no real recording or acoustic claim.

    Real multiple people with a rank attached to only one. Synthetic source
    context is evidence for this authored task, not a prior answer leak.
    """
    wire=deepcopy(template)
    payload=json.loads(wire["messages"][-1]["content"])
    snippets=[
        ("auth-0", "S01", "到着した三人は誰ですか？", "Who are the three arrivals?"),
        ("auth-1", "S02", "アミル、レナ、それからカリム将軍だ。", None),
        ("auth-2", "S01", "三人とも別の部隊を率いているんですね。", "They each lead a different unit.")]
    dialogue=[[uid, speaker, float(i*4), float(i*4+3), text, english]
              for i,(uid,speaker,text,english) in enumerate(snippets)]
    def row(i):
        uid,speaker,text,_=snippets[i]
        return {"utterance_id":uid,"speaker":speaker,"start":float(i*4),
                "end":float(i*4+3),"source_text":text,"native_dialogue":True}
    payload={"recording_context":{**payload["recording_context"],"total_occurrences":3,
                                 "included_occurrences":3,"dialogue":dialogue},
             "advisory_discourse_terms":[],"advisory_scene_observations":[],
             "caption_context":{"video_status":"no_video"},
             "glossary_characters":[],"glossary_terms":[],"series_notes":"",
             "operator_translation_examples":[],"context_before":[row(0)],
             "target_utterances":[row(1)],"context_after":[row(2)]}
    system=wire["messages"][0]["content"]
    anchor=" Native boundaries are evidence, not punctuation."
    require(system.count(anchor)==1, "Context prompt anchor drift")
    system=system.replace(anchor,ep.CONTEXT_GUIDANCE+anchor,1)
    system=system.split("For EACH target return evidence_request",1)[0]+(
        "For EACH target return evidence_request with kind none, empty reference_id and question, "
        "focus none and reason. No acquisition is available."+ep.RISK_GUIDANCE)
    wire["messages"]=[{"role":"system","content":system},
                      {"role":"user","content":json.dumps(payload,ensure_ascii=False,separators=(",",":"))}]
    item=wire["response_format"]["schema"]["properties"]["reviews"]["items"]
    item["properties"]["utterance_id"]["enum"]=["auth-1"]
    item["properties"]["evidence_request"]=_evidence_request_schema(False, assess_residual=True)
    return wire


def run_control(directory, wire, registry, plan, ledger):
    life=ModelLifecycle()
    try:
        with managed_text_client(life, registry.resolve("translation_review",require_local_paths=True),
                                 timeout_s=LIMITS["timeout_s"],reasoning_effort="xhigh",
                                 recover_verified_errors=False) as client:
            require_campaign_runtime(client,plan["runtime"])
            client.bind_native_attempt_journal(directory/"control-journal.json")
            bounded=Bounded(client,directory,ledger)
            response=bounded.complete(**wire)
            require(response["choices"][0]["finish_reason"]=="stop","Incomplete authored control")
            parsed=_native_proposals(response,[{"utterance_id":"auth-1","machine_translation":""}],
                                     require_advisory=True,allow_evidence=False,
                                     reference_ids=["auth-0","auth-1","auth-2"],allow_visual=False)
            write_new(directory/"proposal.json",parsed)
    finally:
        write_new(directory/"lifecycle.json",lifecycle_projection(life.selected_stages))
        if sys.exc_info()[0] is None:
            require(life.selected_stages and all(s.get("gpu_restored") is True
                    and s.get("stage_completed") is True for s in life.selected_stages), "Control release unproved")


def prepare(args):
    source(args.root,args.commit)
    require(Path(__file__).resolve().is_relative_to(Path(args.root).resolve()/"scripts"),"Wrong refinement import")
    prior, diagnostic, template=retained(args.continuation,args.prior_b3)
    spec=stable_read(args.spec,args.spec_sha256)
    validate_new(spec["cases"],prior)
    for d in diagnostic:
        inputs(d["case"])
        require(sha_file(d["case"]["source_first_key"])==d["case"]["source_first_key_sha256"],
                "Retained source-first key drift")
    require(sha_file(args.registry)==prior["registry_sha256"],"Registry drift")
    root=safe_root(args.output)
    registry=load_model_resources(args.registry)
    runtime=observe_runtime(registry.resolve("translation_review",require_local_paths=True),
                            root/"runtime-observation.json")
    require(runtime["identity"]==prior["runtime_identity"] and sha_file(args.registry)==prior["registry_sha256"],"Runtime or registry drift")
    plan={"schema":SCHEMA,"source_commit":args.commit,"limits":LIMITS,"prior":prior,
          "runtime":runtime,"registry_sha256":prior["registry_sha256"],
          "spec_sha256":args.spec_sha256,"cases":spec["cases"],
          "diagnostic_cases":[d["case"] for d in diagnostic],
          "authored_control_sha256":None}
    from nvidia_transcribe.recording_context import digest
    plan["authored_control_sha256"]=digest(controls(template))
    write_new(root/"plan.json",plan)
    print(json.dumps({"plan_sha256":sha_file(root/"plan.json"),"novel_cases":len(spec["cases"])}))


def run(args):
    require(args.confirm_live,"Explicit execution authorization")
    source(args.root,args.commit)
    require(Path(__file__).resolve().is_relative_to(Path(args.root).resolve()/"scripts"),"Wrong refinement import")
    plan=stable_read(args.plan,args.plan_sha256)
    prior, diagnostic, template=retained(args.continuation,args.prior_b3)
    require(plan["schema"]==SCHEMA and plan["source_commit"]==args.commit and plan["limits"]==LIMITS
            and plan["prior"]==prior and plan["diagnostic_cases"]==[d["case"] for d in diagnostic]
            and plan["registry_sha256"]==sha_file(args.registry)==prior["registry_sha256"]
            and plan["runtime"]["identity"]==prior["runtime_identity"],"Frozen refinement plan mismatch")
    validate_new(plan["cases"],prior)
    for d in diagnostic:
        require(sha_file(d["case"]["source_first_key"])==d["case"]["source_first_key_sha256"],
                "Retained source-first key drift")
        inputs(d["case"])
    from nvidia_transcribe.recording_context import digest
    wire=controls(template)
    require(digest(wire)==plan["authored_control_sha256"],"Authored control drift")
    root=safe_root(args.output)
    registry=load_model_resources(args.registry)
    ledger=Ledger(prior)
    summaries=[]
    try:
        # The specific failure and actual positive control are exposed
        # diagnostic requalifications; no new frame acquisition permitted.
        for i,d in enumerate(diagnostic,1):
            directory=private_dir(root/f"retained-{i:02d}")
            item={"kind":"exposed_diagnostic","case":i,"state":"started"}
            summaries.append(item)
            result=realized(d["case"],directory,"D",registry,plan,ledger,
                            retained_observations=d["observations"])
            item.update(state=result["status"],physical_work=work(result["records"]),
                        retained_observations_used=len(result["observations"]))
            write_new(directory/"summary.json",item)
        item={"kind":"authored_true_enumeration","state":"started"}
        summaries.append(item)
        run_control(private_dir(root/"authored-control"),wire,registry,plan,ledger)
        item["state"]="completed_proposal_only"
        # Both matched arms have the refined prompt and risk schema. A
        # bypasses ONLY suppression, B reuses A's exact input responses/receipts.
        for i,case in enumerate(plan["cases"],1):
            directory=private_dir(root/f"novel-{i:02d}")
            item={"kind":"novel_matched","case":i,"state":"A_pending"}
            summaries.append(item)
            a=realized(case,private_dir(directory/"A"),"A",registry,plan,ledger)
            item.update(A=work(a["records"]),state="B_pending")
            write_new(directory/"A-summary.json",item)
            b=realized(case,private_dir(directory/"B"),"B",registry,plan,ledger,a)
            item.update(B=work(b["records"]+[r for r in a["records"] if r["stage"]=="visual"]),
                        gate_activated=bool(b["report"][ep.REPORT_KEY]["groups"]),
                        A_supplement_calls=sum(r["stage"]=="supplement" for r in a["records"]),
                        B_supplement_calls=sum(r["stage"]=="supplement" for r in b["records"]),
                        state="AB_completed")
            write_new(directory/"AB-summary.json",item)
        # Exactly one additional unpatched integrated witness, first frozen
        # new family only, after both primary pairs. No repeat for activation.
        if plan["cases"]:
            item={"kind":"novel_integrated","case":1,"state":"started"}
            summaries.append(item)
            d=realized(plan["cases"][0],private_dir(root/"novel-01-D"),"D",registry,plan,ledger)
            item.update(state="completed",work=work(d["records"]),
                        gate_activated=bool(d["report"][ep.REPORT_KEY]["groups"]))
    except BaseException as exc:
        ledger.stopped=True
        write_new(root/"campaign-failure.json",{"error_type":type(exc).__name__,"summaries":summaries})
        raise
    finally:
        write_new(root/"campaign.json",{"schema":SCHEMA,"plan_sha256":args.plan_sha256,
                  "source_commit":args.commit,"prior":prior,"summaries":summaries,
                  "ledger":ledger.report(),"qualification":"Central adjudication required"})


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="command",required=True)
    a=subs.add_parser("prepare")
    b=subs.add_parser("run")
    for q in (a,b):
        for name in ("root","commit","registry","output","prior-b3","continuation"):
            q.add_argument("--"+name,required=True)
    for name in ("spec","spec-sha256"):
        a.add_argument("--"+name,required=True)
    for name in ("plan","plan-sha256"):
        b.add_argument("--"+name,required=True)
    b.add_argument("--confirm-live",action="store_true")
    args=parser.parse_args()
    (prepare if args.command=="prepare" else run)(args)


if __name__=="__main__":
    main()

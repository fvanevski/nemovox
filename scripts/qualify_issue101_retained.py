"""Issue 101 retained diagnostic, no media/model acquisition except bounded text comparison.

This is a private experimental producer, not a production compatibility mode.
Prepare re-admits the original successful native allocations using their exact
historical validator in an isolated checkout; current selection and support
authority applies only to derived comparison sets. No historical state is edited.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
import time

ARCHIVE_SHA="c88b4d605d4cd600a02c719f0b773e0697ef3d27147e86503c217fd4a2f09626"
MANIFEST_SHA="97db0717dc53e4dfd7d1c03e70534107f50d5b522ced05ab19f18b1b437ca903"
HISTORICAL="e0d90b44c26a975b7d86aaf140621d75e4183159"
HISTORICAL_TREE="ce7f6a98d68faef6e1ff7ea5cf3e46e59cf1fc61"
CASES=(("retained-01",1,2,3),("retained-02",1,2,3),
       ("novel-01-D",1,3,4),("novel-02/A",1,4,5))
LIMITS={"attempts":8,"known_work_tokens":180000,"reserved_tokens":600000,
        "native_wall_s":600,"elapsed_s":900,"timeout_s":180}
SCHEMA="nemovox-101-retained-comparator/v1"


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(value):
    return sha(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode())


def file_sha(path):
    return sha(Path(path).read_bytes())


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path,value):
    # Exclusive, private, durable output; preserve native schema key order.
    require(path.parent.is_dir() and not path.parent.stat().st_mode&0o077,"Private output root required")
    fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,"w",encoding="utf-8") as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())


def archive(path):
    raw=Path(path).read_bytes()
    require(len(raw)==2302309 and sha(raw)==ARCHIVE_SHA,"Original archive identity mismatch")
    import io
    with tarfile.open(fileobj=io.BytesIO(raw),mode="r:gz") as t:
        members=t.getmembers()
        require(len(members)==154 and len({m.name for m in members})==154
                and all(m.isfile() and not PurePosixPath(m.name).is_absolute()
                        and ".." not in PurePosixPath(m.name).parts for m in members),
                "Unsafe archive inventory")
        contents={m.name:t.extractfile(m).read() for m in members}
    require(sha(contents["manifest.json"])==MANIFEST_SHA,"Original manifest identity mismatch")
    items=json.loads(contents["manifest.json"])["items"]
    require(set(items)==set(contents)-{"manifest.json"} and all(
        v=={"sha256":sha(contents[k]),"size":len(contents[k])} for k,v in items.items()),
        "Original payload commitment mismatch")
    return contents


def git(root,*args):
    return subprocess.check_output(["git","-C",str(root),*args],text=True).strip()


def checkout(root,commit,tree=None):
    require(git(root,"rev-parse","HEAD")==commit and
            (tree is None or git(root,"rev-parse","HEAD^{tree}")==tree)
            and not git(root,"status","--porcelain","--untracked-files=all"),
            "Unclean or incorrect qualification checkout")
    return git(root,"rev-parse","HEAD^{tree}")


def bind_text_request(contents,case,n,state,ref):
    p=f"campaign/{case}/call-{n:03d}"
    intent=json.loads(contents[p+".intent.json"])
    terminal=json.loads(contents[p+".terminal.json"])
    q=state["requests"][ref]
    wire=intent["wire"]
    require(digest(q)==ref and wire==terminal["wire"] and
            digest(wire)==intent["wire_sha256"]==terminal["wire_sha256"]
            and q["messages"]==wire["messages"]
            and q["schema"]==wire["response_format"]["schema"]
            and q["response"]==terminal["response"]["choices"]
            and len(q["response"])==1 and q["response"][0]["finish_reason"]=="stop"
            and not q.get("transport_error")
            and terminal["receipt"]["request_sha256"]==intent["native_wire_sha256"]
            and terminal["receipt"]["stop_reason"]=="end_turn",
            "Archived native terminal/request mismatch")
    return wire,terminal


def historical_cases(path,root):
    """Worker runs ONLY with original historical source imported."""
    checkout(root,HISTORICAL,HISTORICAL_TREE)
    sys.path[:0]=[str(root/"src"),str(root)]
    import nvidia_transcribe
    require(Path(nvidia_transcribe.__file__).resolve().is_relative_to(root/"src"),
            "Historical import identity mismatch")
    from nvidia_transcribe.translation_review import (_entry,_native_proposals,
        _caption_references,_evidence_request,_check_acquisition_outcome,visual_digest,
        _visual_nomination_allowed,ProposalDecisionError)
    from nvidia_transcribe.review_execution import comparison_ownership,keyed_decisions
    data=archive(path)
    result=[]
    for case,first,supp,last in CASES:
        prefix="campaign/"+case+"/"
        wrapped=list(json.loads(data[prefix+"review.json"])["records"].values())
        require(len(wrapped)==1 and digest(wrapped[0]["record"])==wrapped[0]["sha256"],
                "Historical checkpoint integrity")
        state=wrapped[0]["record"]
        rows=json.loads(data[prefix+"selected.json"])
        source={_entry(r,i)["utterance_id"]:_entry(r,i) for i,r in enumerate(rows)}
        ids=list(state["entries"])
        require(len(ids)==1,"Unexpected retained ownership")
        uid=ids[0]
        item=state["entries"][uid]
        targets=[source[u] for u in ids]
        ref1=state["proposal_request_sha256"]
        ref2=item["supplement_request_sha256"]
        ref3=item["comparison_request_sha256"]
        require(set(state["requests"])=={ref1,ref2,ref3} or case=="novel-02/A",
                "Unexpected historical stage inventory")
        initial_wire,_=bind_text_request(data,case,first,state,ref1)
        revised_wire,_=bind_text_request(data,case,supp,state,ref2)
        binary,terminal=bind_text_request(data,case,last,state,ref3)
        q1,q2,q3=[state["requests"][r] for r in (ref1,ref2,ref3)]
        p1,p2,p3=[json.loads(q["messages"][-1]["content"]) for q in (q1,q2,q3)]
        for payload in (p1,p2):
            expected=[{k:v for k,v in t.items() if k!="machine_translation"} for t in targets]
            require(payload["target_utterances"]==expected or
                    payload["target_utterances"]==[{k:v for k,v in t.items() if k!="connected_hypothesis"}
                                                 for t in expected],
                    "Historical source projection mismatch")
        initial=_native_proposals({"choices":q1["response"]},targets,p1.get("response_keys"),
            require_advisory=True,allow_evidence=True,reference_ids=frozenset(source),
            allow_visual=_visual_nomination_allowed(state["snapshot"]["caption_context"]))
        revised=_native_proposals({"choices":q2["response"]},targets,p2.get("response_keys"),supplemented=True)
        observation=item["supplementary_observation"]
        require(observation["target_id"]==uid and observation["request"]==_evidence_request(initial[uid])
                and _check_acquisition_outcome(observation)=="observed"
                and observation["kind"]=="visual" and visual_digest(observation)==observation["observation_sha256"],
                "Historical observation receipt mismatch")
        require(p2["supplementary_observations"]==[{k:v for k,v in observation.items()
                    if k not in ("model_receipt","provider")}]
                and p2["initial_affected_proposals"]==[{"id":uid,"english":initial[uid]["corrected_text"],
                                                       "reason":initial[uid]["reason"]}]
                and item["initial_proposal"]=={k:initial[uid][k] for k in ("corrected_text","reason")}
                and item["evidence_request"]==initial[uid]["evidence_request"]
                and all(item.get(k)==v for k,v in revised[uid].items())
                and _caption_references(revised[uid],targets[0],[observation])==item["caption_observations_used"],
                "Historical admitted response/evidence mismatch")
        aliases,passage,members=comparison_ownership(p3,q3["schema"])
        require(list(members.values())==[ids] and len(passage)==1 and
                {k:v for k,v in passage[0].items() if k!="proposed_translation"}==targets[0]
                and passage[0]["proposed_translation"]==item["corrected_text"],
                "Historical comparison allocation mismatch")
        decision=keyed_decisions({"choices":q3["response"]},aliases,schema=q3["schema"],payload=p3)[uid]
        require(item["comparative_review"]==decision,"Historical verdict mismatch")
        rejected=None
        if case=="novel-02/A":
            refs=set(state["requests"])-{ref1,ref2,ref3}
            require(len(refs)==1,"Unexpected rejected response inventory")
            rejected_ref,=refs
            rejected_wire,rejected_terminal=bind_text_request(data,case,3,state,rejected_ref)
            rejected_request=state["requests"][rejected_ref]
            try:
                _native_proposals({"choices":rejected_request["response"]},targets,supplemented=True)
            except ProposalDecisionError as exc:
                require(str(exc)=="invalid_structured_discourse_term","Different original rejection")
                rejected={"request_sha256":rejected_ref,"validator_error":str(exc),
                          "native_request_sha256":rejected_terminal["receipt"]["request_sha256"]}
            else:
                raise ValueError("Historical rejected response unexpectedly admitted")
        result.append({"case":case,"targets":targets,"source_entries":source,"entries":state["entries"],
            "initial":initial,"revised":revised,"initial_ref":ref1,"supplement_ref":ref2,
            "observations":[observation],"binary":binary,"historical_decision":decision,
            "historical_terminal_sha256":sha(data[f"campaign/{case}/call-{last:03d}.terminal.json"]),
            "historical_work":terminal["receipt"]["uncached_prompt_tokens"]+terminal["receipt"]["output_tokens"],
            "rejected":rejected})
    return result


def admitted_cases(path,historical_root):
    # No runtime monkeypatch of the current validator. Its removed #98
    # experimental nomination metadata cannot be interpreted as current
    # native progress. Use a separate, exact historical process instead.
    result=subprocess.run([sys.executable,"-I",str(Path(__file__).resolve()),
        "historical-worker","--archive",str(path),"--historical",str(historical_root)],
        check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=60)
    return json.loads(result.stdout)


def control_schema(value):
    from nvidia_transcribe.review_alternatives import assessment_schema
    spec=assessment_schema(value)
    findings=spec["properties"]["findings"]["items"]["properties"]
    for cid in findings["assessments"]["properties"]:
        findings["assessments"]["properties"][cid]={"type":"string","enum":["supported","deficient","uncertain"]}
    return spec


CONTROL_GUIDANCE=(
    " For a decision block containing alternative_set, compare every complete supplied "
    "alternative using the same source-based consequential/minor criteria. The binary "
    "constituent proposal is only the latest proposal. Give supported, deficient or "
    "uncertain for each alternative ID under assessments, with criterion and source_basis. "
    "No recency preference, new English, ranking or application physical criterion. "
    "The application chooses by material improvement and vetoes, not the reason. "
    "Use the alternative-set response schema rather than the binary fields."
)


def derive(case):
    from nvidia_transcribe import review_alternatives as al
    from nvidia_transcribe.recording_context import supported_terms
    from nvidia_transcribe.review_execution import attach_alternative_sets,comparison_ownership
    from nvidia_transcribe.translation_review import validate_comparison_sets
    source=case["source_entries"]
    targets=case["targets"]
    uid=targets[0]["utterance_id"]
    def bound(entries,supplemented=False):
        rows=deepcopy(entries)
        for key,item in rows.items():
            if supplemented:
                item["caption_observations_used"]=case["entries"][key]["caption_observations_used"]
            item["discourse_terms"]=[term for term in item["discourse_terms"] if
                supported_terms({**item,"discourse_terms":[term]},source[key],source)]
        return rows
    value=al.build(targets,bound(case["initial"]),bound(case["revised"],True),
        initial_ref=case["initial_ref"],supplementary_ref=case["supplement_ref"],
        observations=case["observations"])
    binary=case["binary"]
    original_payload=json.loads(binary["messages"][-1]["content"])
    schema=binary["response_format"]["schema"]
    aliases,_,members=comparison_ownership(original_payload,schema)
    require(list(aliases.values())==[uid] and list(members.values())==[[uid]]
            and not any("physical_contrast" in b for b in original_payload["ordered_passage"]),
            "Diagnostic requires one unmeasured ordinary owner")
    key,=aliases
    active=al.requires_set(value)
    require(active==(case["case"]!="retained-02"),"Unexpected exact-set applicability")
    if not active:
        # Identical initial/primary: same binary wire suffices for the
        # positive-caption protection. Do not spend another identical arm.
        arms={"binary_bypass":binary}
    else:
        messages,candidate_schema=attach_alternative_sets(binary["messages"],schema,{uid:value})
        payload=json.loads(messages[-1]["content"])
        validate_comparison_sets(payload,candidate_schema,{uid:value},case["entries"],source_entries=source)
        candidate={**binary,"messages":messages,
                   "response_format":{"type":"json_schema","schema":candidate_schema}}
        arms={"binary":binary}
        if case["case"]=="novel-01-D":
            # Identical complete candidate-set payload and decision algebra.
            # Only the explicit grounding instruction/output geometry differs.
            ctrl=deepcopy(candidate)
            ctrl["messages"][0]["content"]=binary["messages"][0]["content"]+CONTROL_GUIDANCE
            ctrl["response_format"]["schema"]["properties"]["decisions"]["properties"][key]=control_schema(value)
            arms["availability_only"]=ctrl
        arms["grounded_set"]=candidate
    return {"case":case["case"],"value":value,"owner":uid,"alias":key,"arms":arms,
            "historical_decision":case["historical_decision"],
            "historical_terminal_sha256":case["historical_terminal_sha256"],
            "historical_work":case["historical_work"],"rejected":case["rejected"]}


def native_sha(wire):
    from nvidia_transcribe.ninfer_messages_client import wire_body,wire_bytes
    require(set(wire)=={"messages","max_tokens","temperature","reasoning_effort","thinking_budget",
                        "strict_reasoning_effort","stop_on_whitespace_loop","response_format"}
            and wire["max_tokens"]==16384 and wire["thinking_budget"]==1024
            and wire["reasoning_effort"]=="xhigh" and wire["temperature"]==0
            and wire["strict_reasoning_effort"] is True and wire["stop_on_whitespace_loop"] is True,
            "Unexpected native comparison envelope")
    body,images=wire_body(wire["messages"],wire["max_tokens"],wire["thinking_budget"],
                         wire["reasoning_effort"],wire["response_format"],wire["temperature"])
    require(not images,"Image inference forbidden")
    raw=wire_bytes(body)
    return sha(raw),len(raw)+8192+wire["max_tokens"]


def freeze(args):
    import nvidia_transcribe
    root=Path.cwd().resolve()
    tree=checkout(root,args.commit)
    require(Path(nvidia_transcribe.__file__).resolve().is_relative_to(root/"src"),"Candidate import mismatch")
    cases=[derive(c) for c in admitted_cases(args.archive.resolve(),args.historical.resolve())]
    wires=[w for case in cases for w in case["arms"].values()]
    reservations=[native_sha(w)[1] for w in wires]
    require(len(wires)==LIMITS["attempts"] and sum(reservations)<=LIMITS["reserved_tokens"],
            "Prospective campaign reservation exceeded")
    return {"schema":SCHEMA,"source_commit":args.commit,"source_tree":tree,
            "archive_sha256":ARCHIVE_SHA,"historical_commit":HISTORICAL,
            "limits":LIMITS,"cases":cases,"reserved_tokens":sum(reservations)}


def decode(case,arm,wire,reply):
    from nvidia_transcribe import review_alternatives as al
    from nvidia_transcribe.review_execution import keyed_decisions,_unique
    owner=case["owner"]
    key=case["alias"]
    value=case["value"]
    if arm=="availability_only":
        require(len(reply["choices"])==1 and reply["choices"][0]["finish_reason"]=="stop","Incomplete comparison")
        parsed=json.loads(reply["choices"][0]["message"]["content"],object_pairs_hook=_unique)
        require(set(parsed)=={"decisions"} and set(parsed["decisions"])=={key},"Invalid ablation ownership")
        item=parsed["decisions"][key]
        require(set(item)=={"findings","reason"},"Invalid ablation envelope")
        verdict=al.reduce_statuses(value,item["findings"],item["reason"])
        selected=verdict["selected_alternative_id"]
    else:
        payload=json.loads(wire["messages"][-1]["content"])
        verdict=keyed_decisions(reply,{key:owner},schema=wire["response_format"]["schema"],payload=payload)[owner]
        selected=(verdict["alternative_selection"]["selected_alternative_id"] if arm=="grounded_set"
                  else al.role_candidate(value,"supplementary" if verdict["choice"]=="proposal" else "primary")["id"])
    chosen,=[v for v in value["alternatives"] if v["id"]==selected]
    return {"verdict":verdict,"selected_alternative_id":selected,
            "allocation":chosen["allocation"],"origins":chosen["origins"]}


def execute(args):
    from nvidia_transcribe.model_resources import load_model_resources
    from nvidia_transcribe.resource_lifecycle import ModelLifecycle,managed_text_client
    from scripts.qualify_practical_review import observe_runtime,require_campaign_runtime,lifecycle_projection
    from scripts.native_cost_receipt import cost_receipt
    require(args.confirm_live and file_sha(args.plan)==args.plan_sha256,"Explicit frozen plan required")
    plan=read(args.plan)
    require(plan==freeze(args),"Frozen plan/source/retained evidence mismatch")
    out=args.output
    out.mkdir(mode=0o700)
    registry_hash=file_sha(args.registry)
    resource=load_model_resources(args.registry).resolve("translation_review",require_local_paths=True)
    runtime=observe_runtime(resource,out/"runtime.json")
    life=ModelLifecycle()
    started=time.monotonic()
    attempts=0
    work=wall=0
    seen=set()
    reservations=0
    pending_reservation=0
    dispositions=[]
    status="blocked"
    try:
        with managed_text_client(life,resource,timeout_s=LIMITS["timeout_s"],
                                 reasoning_effort="xhigh",recover_verified_errors=False) as client:
            require_campaign_runtime(client,runtime)
            client.bind_native_attempt_journal(out/"comparison-journal.json")
            for case in plan["cases"]:
                for arm,wire in case["arms"].items():
                    expected,reserve=native_sha(wire)
                    require(attempts<LIMITS["attempts"] and work+reserve<=LIMITS["known_work_tokens"]
                            and reservations+reserve<=LIMITS["reserved_tokens"]
                            and wall+LIMITS["timeout_s"]<=LIMITS["native_wall_s"]
                            and time.monotonic()-started+LIMITS["timeout_s"]<=LIMITS["elapsed_s"],
                            "Campaign budget exhausted")
                    require_campaign_runtime(client,runtime)
                    require(file_sha(args.registry)==registry_hash,"Registry drift")
                    attempts+=1
                    reservations+=reserve
                    pending_reservation=reserve
                    prefix=f"call-{attempts:03d}"
                    write(out/(prefix+".intent.json"),{"case":case["case"],"arm":arm,
                        "wire":wire,"wire_sha256":digest(wire),"native_sha256":expected,
                        "reservation":reserve})
                    # No implicit retry, no retry of failed/unknown terminal.
                    try:
                        reply=client.complete(**wire)
                        receipts=reply["_client_request_diagnostics"]["completion_attempts"]
                        require(len(receipts)==1,"Native physical-attempt count mismatch")
                        receipt=cost_receipt(receipts[0])
                        identity=(receipt["session_id"],receipt["native_request_id"])
                        n=receipt["uncached_prompt_tokens"]+receipt["output_tokens"]
                        w=receipt["wall_s"]
                        require(receipt["request_sha256"]==expected and identity not in seen
                                and type(n) is int and n>=0 and type(w) in (int,float)
                                and math.isfinite(w) and w>=0,"Native identity/cost mismatch")
                        seen.add(identity)
                        pending_reservation=0
                        work+=n
                        wall+=w
                        write(out/(prefix+".terminal.json"),{"receipt":receipt,"response":reply})
                    except BaseException as exc:
                        write(out/(prefix+".failure.json"),{"error_type":type(exc).__name__,
                            "verified_error_receipt":getattr(exc,"receipt",None)})
                        raise
                    require(work<=LIMITS["known_work_tokens"] and wall<=LIMITS["native_wall_s"]
                            and time.monotonic()-started<=LIMITS["elapsed_s"],"Actual budget exceeded")
                    try:
                        decoded=decode(case,arm,wire,reply)
                        outcome={"status":"valid","decision":decoded}
                    except (ValueError,KeyError,TypeError,IndexError) as exc:
                        outcome={"status":"invalid_assessment","error_type":type(exc).__name__}
                    write(out/(prefix+".decision.json"),outcome)
                    dispositions.append({"case":case["case"],"arm":arm,"status":outcome["status"],
                                         "terminal":prefix+".terminal.json"})
        require(len(life.selected_stages)==1 and life.selected_stages[0].get("gpu_restored") is True
                and life.selected_stages[0].get("stage_completed") is True,"Owned resource release unproved")
        require(file_sha(args.registry)==registry_hash and checkout(Path.cwd(),args.commit)==plan["source_tree"],
                "Post-execution identity drift")
        status="completed_diagnostic" if len(dispositions)==LIMITS["attempts"] else "partial"
    finally:
        write(out/"lifecycle.json",lifecycle_projection(life.selected_stages))
        write(out/"campaign.json",{"schema":SCHEMA,"status":status,"plan_sha256":args.plan_sha256,
            "source_commit":args.commit,"source_tree":plan["source_tree"],"runtime_identity":runtime["identity"],
            "registry_sha256":registry_hash,"attempts_reserved":attempts,"settled":len(seen),
            "known_work_tokens":work,"unknown_reservation_count":attempts-len(seen),
            "unsettled_reservation_charge":pending_reservation,
            "reserved_tokens":reservations,"native_wall_s":wall,"elapsed_s":time.monotonic()-started,
            "outcomes":dispositions,"qualification":"Central adjudication required; exposed only"})


def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="command",required=True)
    for name in ("historical-worker","prepare","run"):
        q=sub.add_parser(name)
        q.add_argument("--archive",required=True,type=Path)
        q.add_argument("--historical",required=True,type=Path)
        if name!="historical-worker":
            q.add_argument("--commit",required=True)
            q.add_argument("--output",required=True,type=Path)
        if name=="run":
            q.add_argument("--registry",required=True,type=Path)
            q.add_argument("--plan",required=True,type=Path)
            q.add_argument("--plan-sha256",required=True)
            q.add_argument("--confirm-live",action="store_true")
    args=p.parse_args()
    os.umask(0o077)
    if args.command=="historical-worker":
        print(json.dumps(historical_cases(args.archive,args.historical.resolve()),ensure_ascii=False))
    elif args.command=="prepare":
        args.output.mkdir(mode=0o700)
        write(args.output/"plan.json",freeze(args))
    else:
        execute(args)


if __name__=="__main__":
    main()

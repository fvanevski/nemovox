"""Offline projection of staged research evidence and blinded ratings.

No inference, no source/production mutation, no destination-reference access.
Original text and provider thought stay host-only. Output only bounded
identities, temporal geometry, categorical findings and receipt commitments.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_execution import comparison_ownership,keyed_decisions
from scripts import reference_qc as qc, staged_narrative_review as s
from scripts.native_cost_receipt import cost_receipt
from scripts.qualify_staged_narrative import execute,source_rows,blind_package,CAP
from nvidia_transcribe.review_projection import replay_comparisons
from scripts.semantic_evidence import admit_source

def project_run(root,contract,expected_contract,expected_plan,output):
    root=Path(root)
    plan=qc.read(root/"plan.json")
    seal=qc.read(root/"seal.json")
    s.require(digest(plan)==expected_plan and seal["plan_sha256"]==expected_plan
              and plan["contract_sha256"]==expected_contract,"Current plan identity mismatch")
    view=plan["view"]
    rows=source_rows(contract)
    s.require(digest(rows)==plan["source_rows_sha256"] and
              s.project(rows,view["language"],view["media_sha256"])==view,"Current source input mismatch")
    class Replay:
        def __init__(self):
            self.receipts=[]
        def __call__(self,stage,prompt,payload,schema,budget=1024):
            name=f"{len(self.receipts):03d}-{stage}"
            req=qc.read(root/(name+".intent.json"))
            expected={"messages":s.message(prompt,payload),"max_tokens":CAP,"temperature":0.,
                       "response_format":{"type":"json_schema","schema":schema},
                       "reasoning_effort":"xhigh","thinking_budget":budget,
                       "strict_reasoning_effort":True,"stop_on_whitespace_loop":True}
            s.require(req==expected,"Current stage exact request mismatch")
            reply=qc.read(root/(name+".response.json"))
            receipt=qc.read(root/(name+".receipt.json"))
            attempts=reply["_client_request_diagnostics"]["completion_attempts"]
            s.require(len(attempts)==1 and receipt["stage"]==stage
                      and receipt["intent_sha256"]==digest(req) and receipt["response_sha256"]==digest(reply)
                      and receipt["native"]==cost_receipt(attempts[0]),"Current stage receipt mismatch")
            self.receipts.append(receipt)
            return reply
    output=Path(output)
    output.mkdir(mode=0o700,parents=False,exist_ok=False)
    replay=Replay()
    # Never instantiate a client. Only consume the exact recorded requests
    # and replies, while rerunning the deterministic stage transformations.
    reconstructed=execute(replay,view,rows,plan["windows"],output,
                          reverse_order=plan["alias"]!="rec_04")
    s.require(seal["stage_receipts_sha256"]==digest(replay.receipts),"Stage receipt set mismatch")
    intents=list(root.glob("[0-9][0-9][0-9]-*.intent.json"))
    s.require(len(intents)==len(replay.receipts),"Extra or missing stage requests")
    report=qc.read(root/"baseline.report.json")
    selected=qc.read(root/"baseline.selected.json")
    s.require(digest(report)==seal["baseline_report_sha256"] and report["status"]=="completed",
              "Baseline report mismatch")
    own={i for w in plan["windows"] for o in w for i in s.ownermap(view)[o]}
    for before,after in zip(rows,selected,strict=True):
        s.require(all(before.get(k)==after.get(k) for k in
                    ("id","utterance_id","source_text","source_start","source_end",
                     "speaker_id","global_speaker_id","machine_translated_text")),
                  "Baseline source/primary mismatch")
        if (before.get("utterance_id") or before["id"]) not in own:
            s.require(before==after,"Baseline unowned mutation")
    reconstructed["tracks"]["A"]={(r.get("utterance_id") or r["id"]):r["translated_text"] for r in selected}
    s.require(reconstructed==seal["result"],"Reconstructed staged selection differs from seal")
    baseline_replay=replay_comparisons({"source":contract["source"],"source_language":view["language"],
                           "utterances":selected,"translation_review":report},qc.read(root/"baseline.checkpoint.json"))
    seal_sha=digest(seal)
    questions,mapping=blind_package(view,reconstructed,seal_sha)
    s.require(questions==qc.read(root/"assessment-questions.json") and
              mapping==qc.read(root/"assessment-mapping.json"),"Blinded package mismatch")
    by_owner={}
    for o,pool in reconstructed["pools"].items():
        detail={"members":s.ownermap(view)[o],"candidate_allocation_hashes":{c:digest(v) for c,v in pool.items()},
                "applicable_arc":(s.arc_for(reconstructed["catalog"],o) or {}).get("arc_id"),
                "rankings":{},"choices":{a:v[o] for a,v in reconstructed["choices"].items()},
                "track_allocations_sha256":{a:digest([track[i] for i in s.ownermap(view)[o]])
                                           for a,track in reconstructed["tracks"].items()}}
        for a,ranks in reconstructed["rankings"].items():
            item=ranks[o]
            detail["rankings"][a]={"ranking":item["ranking"],"choice":item["choice"],
                    "all_vetoed":item["all_vetoed"],"narrative_use":item["narrative_use"],
                    "claim_ids":item["claim_ids"],"reason_sha256":digest(item["reason"]),
                    "vetoes":[{"candidate":v["candidate"],"kind":v["kind"],"basis_sha256":digest(v["basis"])}
                              for v in item["vetoes"]]}
        if o in reconstructed["smoothing"]:
            x=reconstructed["smoothing"][o]
            detail["smoothing"]={**{k:v for k,v in x.items() if k!="basis"},"basis_sha256":digest(x["basis"])}
        by_owner[o]=detail
    summary=qc.read(root/"summary.json")
    s.require(summary["seal_sha256"]==seal_sha and summary["native_stages"]==replay.receipts
              and summary["native_baseline"]==[cost_receipt(a) for a in report["native_attempts"]],
              "Summary execution identity mismatch")
    projection={"scope":"offline_reconstruction_of_exact_research_selection_not_independent_quality",
                "alias":plan["alias"],"plan_sha256":expected_plan,"seal_sha256":seal_sha,
                "source_rows_sha256":plan["source_rows_sha256"],"runtime":seal["runtime"],
                "catalog":s.catalog_metrics(view,reconstructed["catalog"]),
                "owners":by_owner,"baseline_decision_count":baseline_replay["decision_count"],
                "baseline_findings":[{"owner":v["owner"],"choice":v["replayed_choice"],
                    "request_sha256":v["request_sha256"],"response_sha256":v["response_sha256"],
                    "findings_sha256":digest(v["findings"]),"reason_sha256":digest(v["reason"])}
                    for v in baseline_replay["decisions"]],
                "summary":summary,"questions_sha256":digest(questions),"mapping_sha256":digest(mapping),
                "arc_assessment_questions_sha256":qc.sha_file(root/"arc-assessment-questions.json"),
                "quality_authority":"NOT_ESTABLISHED"}
    # The replay directory is host-only, including its raw reconstructed
    # pools and tracks. Only this screened projection is transportable.
    qc.write_new(output/"screened-projection.json",projection)
    return projection


GRADES=("adequate","minor_defect","material_defect","critical_defect","uncertain")
DIMENSIONS=("comprehensibility","narrative_coherence","natural_english",
            "reasonable_recoverable_meaning","clear_material_errors","introduced_continuity_defects")


def assess(seal,seal_sha,plan,questions,mapping,ratings):
    """Compare blinded human assessments only; never infer quality from flips."""
    s.require(digest(plan)==seal["plan_sha256"],"Assessment plan identity mismatch")
    expected_questions,expected_mapping=blind_package(plan["view"],seal["result"],seal_sha)
    s.require(questions==expected_questions and mapping==expected_mapping,"Blinded mapping mismatch")
    s.require(digest(seal)==seal_sha and questions["seal_sha256"]==seal_sha
              and mapping["questions_sha256"]==digest(questions)
              and ratings.get("questions_sha256")==digest(questions),"Assessment binding mismatch")
    s.require(ratings.get("assessor_kind")=="independent_human" and
              ratings.get("blinded_to_arm_reasons_arcs") is True and
              ratings.get("source_and_english_competence") is True and
              s.bounded_text(ratings.get("assessor_id")),"Independent source-relative assessor attestation missing")
    expected_owners=set(seal["result"]["pools"])
    s.require(set(mapping["tracks"].values())=={"A","B","C","D"} and
              len(mapping["tracks"])==4,"Track mapping mismatch")
    tracks=ratings["tracks"]
    s.require(set(tracks)==set(mapping["tracks"]),"Incomplete blinded track denominator")
    by_arm={}
    for blind,items in tracks.items():
        s.require(set(items)==expected_owners,"Incomplete owner grade denominator")
        for owner,entry in items.items():
            s.require(set(entry)==set(DIMENSIONS)|{"overall"} and
                      all(v in GRADES for v in entry.values()),"Invalid pragmatic grade")
        by_arm[mapping["tracks"][blind]]=items
    comparisons={}
    for name,base,alt in (("A_to_B","A","B"),("B_to_C","B","C"),
                          ("C_to_D","C","D"),("A_to_D","A","D")):
        count=Counter()
        for o in expected_owners:
            x,y=by_arm[base][o]["overall"],by_arm[alt][o]["overall"]
            if "uncertain" in (x,y):
                count["uncertain"]+=1
                continue
            delta=GRADES.index(y)-GRADES.index(x)
            if y=="critical_defect" and x!="critical_defect":
                count["new_critical"]+=1
            count["improved" if delta<0 else "regressed" if delta>0 else "equivalent"]+=1
            if delta and (x in GRADES[2:4] or y in GRADES[2:4]):
                count["material_gain" if delta<0 else "material_regression"]+=1
        dimensions={}
        for dim in DIMENSIONS:
            grades=Counter()
            for o in expected_owners:
                x,y=by_arm[base][o][dim],by_arm[alt][o][dim]
                if "uncertain" in (x,y):
                    grades["uncertain"]+=1
                else:
                    delta=GRADES.index(y)-GRADES.index(x)
                    grades["improved" if delta<0 else "regressed" if delta>0 else "equivalent"]+=1
                    if y=="critical_defect" and x!="critical_defect":
                        grades["new_critical"]+=1
            dimensions[dim]=dict(grades)
        comparisons[name]={**dict(count),"dimensions":dimensions}
    candidate_grades=ratings["candidates"]
    s.require(set(candidate_grades)==set(mapping["candidates"]) and all(v in GRADES for v in candidate_grades.values()),
              "Incomplete blinded candidate denominator")
    grades={o:{} for o in expected_owners}
    for k,identity in mapping["candidates"].items():
        grades[identity["owner"]][identity["candidate"]]=candidate_grades[k]
    opportunity=Counter()
    for o,pool in grades.items():
        known=[GRADES.index(v) for v in pool.values() if v!="uncertain"]
        if len(known)!=len(pool):
            opportunity["uncertain_candidate_pool"]+=1
            continue
        best=min(known)
        a=by_arm["A"][o]["overall"]
        if a!="uncertain" and best<GRADES.index(a):
            opportunity["candidate_better_than_A"]+=1
        if best<GRADES.index(pool["original"]):
            opportunity["candidate_better_than_primary"]+=1
        if best>=2:
            opportunity["all_candidates_materially_defective"]+=1
        for arm,choices in seal["result"]["choices"].items():
            if GRADES.index(pool[choices[o]])==best:
                opportunity[arm+"_best_available"]+=1
    return {"scope":"attested_blinded_pragmatic_assessment_exposed_development_only",
            "seal_sha256":seal_sha,"owners":len(expected_owners),"comparisons":comparisons,
            "candidate_opportunity":dict(opportunity),
            "assessor_authority":"attestation_requires_central_adjudication"}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    score=sub.add_parser("assess")
    for arg in ("seal","seal-sha256","plan","questions","mapping","ratings"):
        score.add_argument("--"+arg,required=True)
    projection=sub.add_parser("project-run")
    for arg in ("run-root","contract","contract-sha256","plan-sha256"):
        projection.add_argument("--"+arg,required=True)
    for cmd in (score,projection):
        for arg in ("source-root","expected-commit","output"):
            cmd.add_argument("--"+arg,required=True)
    a=p.parse_args(argv)
    admit_source(a.source_root,a.expected_commit)
    if a.command=="project-run":
        s.require(qc.sha_file(a.contract)==a.contract_sha256,"Projection contract digest mismatch")
        project_run(a.run_root,qc.read(a.contract),a.contract_sha256,a.plan_sha256,a.output)
        return 0
    else:
        result=assess(qc.read(a.seal),a.seal_sha256,qc.read(a.plan),qc.read(a.questions),
                      qc.read(a.mapping),qc.read(a.ratings))
    qc.write_new(a.output,result)
    return 0


if __name__=="__main__":
    raise SystemExit(main())

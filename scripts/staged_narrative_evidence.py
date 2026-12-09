"""Offline recovery of previous #73 flat-catalog evidence and blinded ratings.

No inference, no source/production mutation, no destination-reference access.
Original text and provider thought stay host-only. Output only bounded
identities, temporal geometry, categorical findings and receipt commitments.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from nvidia_transcribe import narrative_context as old
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_execution import comparison_ownership,keyed_decisions
from scripts import reference_qc as qc, staged_narrative_review as s
from scripts.qualify_narrative_context import variant_messages
from scripts.semantic_evidence import admit_source

OLD={
 "fr-full":{
  "plan":"ab0d81b246acf6cecc6afbe66a51404135ee14150e377f920d309e056a59200a",
  "seal":"4ee7794db2026a0a00438abc8f669f453f01ce9e8ef6c762565c260fc87a05d1",
  "catalog":"52dc421210785959868d9aa6fd9ea7dae33d3e3a71a36a215c984023f17f7b6a",
  "receipt":"18ade096d2ca0bf5fabedff12e70ffdf7cb28fa47e4990ff1c8869a39dc34a12",
  "files":{
    "plan.json":"c4117a054239336bff2a0d9d0438edb4871b65345f674a019a18355e91733b6f",
    "seal.json":"2f8919dd8c1f1c732ed899fa451561ec628072e016ab5ba8aca4ab4c63591fbb",
    "catalog-checkpoint.json":"5dff572022c438bc297d252ce427533947abe7d0b4f847908534a94bdeda9473",
    "00-A.intent.json":"104ad38914915dcdfd1d63e66e8204c8aa73471119f35d067a93c1bf237c1454",
    "00-A.response.json":"d064a1726f70863e6fcfa7b73377e979897681f8fe261853c2e3de2c99dfac4e",
    "00-B.intent.json":"7493fbc6559b69a562ed24b82d13441301dcaf68285bd8a19aa9a13f1cd5fe10",
    "00-B.response.json":"939840310b5d140e5e2b87df1f672d1e61ff2438ddbcd5d8bba0ea3091167e70",
    "00-D.intent.json":"8cb73065dacf09521de9c45d5bd4fbc6bb5dc53d49bc69a764aff3bbf26b9bff",
    "00-D.response.json":"77647cb13180bb489fc60e22b8a47445b8640cb4e5c37796bf6091766b91e2b0"}},
 "fr-bounded-1024":{
  "plan":"6f9f74ce098c41d28cf8ff97f837af664a733bd888e334b38edb734536b16bce",
  "seal":"5ab495b42c55895fd662bfbfb484f37f4db39040f9ec3b7bec7d443be07d6dfd",
  "catalog":"57b00f63251c7337c1c92564cc2d929d603e7258db5065b647e9dc445518e783",
  "receipt":"5cd8feeaaa69eef4a96430a7fcfe3d70726a23824d187b667891041542172068",
  "files":{
    "plan.json":"7c0298344ae7c3c2f022a31e685c55d0769fa9fc6f380caff91226b25f563a50",
    "seal.json":"be97953af54b74d0c28ae722fc45c0b2e8319a59a97f68bf733af787edeb24de",
    "catalog-checkpoint.json":"0a35140d4375c77d4792eeea26997a1a4a8d5e3c52f96bba34137004bac65e8c",
    "00-A.intent.json":"086f5451b806978c80be7cac7e264b140108355570d8e09d0167186508d6d8c3",
    "00-A.response.json":"6fe9ff3edaa737df244063d842d3ea1d6adf564a49d861268c56b09f66f294fa",
    "00-B.intent.json":"1cd16cc6e8a854053a1a75701e63f6b7309ea5936d1ccc6dcab66bb2b30d46ac",
    "00-B.response.json":"532f966b17506bd326a9b383fae000d56fa9cfcc7ed4d5862d31582cfb413118",
    "00-D.intent.json":"9fee1e63d16247ddd291a6093bec04317e3c656908aa5b76d4828d6fdb7b2858",
    "00-D.response.json":"29a43af7e9533bb23d157f5b98ad74eea80a49ea36b3d7457174ce2b17efe240"}}
}


def recover(root,stratum):
    expected=OLD[stratum]
    docs={}
    for name,sha in expected["files"].items():
        p=Path(root)/name
        s.require(qc.sha_file(p)==sha,"Prior artifact mismatch: "+name)
        docs[name]=qc.read(p)
    plan=docs["plan.json"]
    s.require(digest(plan)==expected["plan"],"Prior canonical plan mismatch")
    evaluation=qc.verify_seal(docs["seal.json"],expected["seal"])
    s.require(evaluation["plan_sha256"]==expected["plan"],"Prior plan/seal mismatch")
    view=plan["view"]
    rows=[{"id":r["id"],"source_text":r["source"],"speaker_id":r["speaker"],
           "source_start":r["start"],"source_end":r["end"]} for r in view["rows"]]
    catalog,receipt=old.validate_retained(docs["catalog-checkpoint.json"],rows,
                         view["source_language"],view["media_sha256"])
    s.require(digest(catalog)==expected["catalog"] and receipt==expected["receipt"],
              "Prior catalog/receipt mismatch")
    by_id={r["id"]:r for r in view["rows"]}
    metrics=[]
    sets=[]
    for arc in catalog["arcs"]:
        members={c["id"] for c in arc["citations"]}
        intervals=[(by_id[i]["start"],by_id[i]["end"]) for i in members if by_id[i]["start"] is not None]
        sets.append(members)
        metrics.append({"arc_id":arc["arc_id"],"cited_ids":sorted(members),
                        "unique_occurrences":len(members),"citation_count":len(arc["citations"]),
                        "citation_span_s":max(e for a,e in intervals)-min(a for a,e in intervals) if intervals else None,
                        "anchor_hashes":[digest(c) for c in arc["citations"]],
                        "meaning_sha256":digest(arc["meaning"]),"function_sha256":digest(arc["function"])})
    batch=plan["batches"][0]
    variants=variant_messages(batch["messages"],catalog,receipt,view)
    findings={}
    links={}
    for arm in ("A","B","D"):
        req=docs[f"00-{arm}.intent.json"]
        reply=docs[f"00-{arm}.response.json"]["response"]
        s.require(req["messages"]==variants[arm] and req["schema"]==batch["schema"],
                  "Prior actual intervention mismatch")
        payload=json.loads(req["messages"][-1]["content"])
        aliases,_,members=comparison_ownership(payload,req["schema"])
        if arm=="B":
            old.validate_projection(req["messages"],catalog,receipt)
        if arm!="A":
            links[arm]={aliases[k]:v for k,v in payload["narrative_context"]["owned_arcs"].items()}
        verdicts=keyed_decisions(reply,aliases)
        for uid,verdict in verdicts.items():
            frozen=evaluation["arms"][arm][uid]
            s.require(frozen["choice"]==verdict["choice"] and frozen["request_sha256"]==digest(req)
                      and frozen["response_sha256"]==digest(reply),"Prior selected decision binding mismatch")
        findings[arm]={uid:{"choice":v["choice"],"reason_sha256":digest(v["reason"]),
                           "findings_sha256":digest(v["findings"]),
                           "dimensions":dict(Counter(x["dimension"] for x in v["findings"])),
                           "explicit_arc_id_mentions":sum(a["arc_id"] in v["reason"] for a in catalog["arcs"])}
                       for uid,v in verdicts.items()}
    return {"stratum":stratum,"scope":"exact_original_geometry_and_structured_findings_not_semantic_grade",
            "plan_sha256":expected["plan"],"seal_sha256":expected["seal"],"catalog_sha256":expected["catalog"],
            "catalog_receipt_sha256":receipt,"arcs":metrics,"owner_links":links,"findings":findings,
            "distinct_cited_occurrences":len(set.union(*sets)),
            "overlapping_arc_pairs":sum(bool(x&y) for i,x in enumerate(sets) for y in sets[i+1:]),
            "semantic_accuracy":"NOT_ESTABLISHED","actual_narrative_use":"NOT_ESTABLISHED_BY_REASON_HASH"}


GRADES=("adequate","minor_defect","material_defect","critical_defect","uncertain")
DIMENSIONS=("comprehensibility","narrative_coherence","natural_english",
            "reasonable_recoverable_meaning","clear_material_errors","introduced_continuity_defects")


def assess(seal,seal_sha,questions,mapping,ratings):
    """Compare blinded human assessments only; never infer quality from flips."""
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
        comparisons[name]=dict(count)
    return {"scope":"attested_blinded_pragmatic_assessment_exposed_development_only",
            "seal_sha256":seal_sha,"owners":len(expected_owners),"comparisons":comparisons,
            "assessor_authority":"attestation_requires_central_adjudication"}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    recovery=sub.add_parser("recover")
    recovery.add_argument("--prior-root",required=True)
    score=sub.add_parser("assess")
    for arg in ("seal","seal-sha256","questions","mapping","ratings"):
        score.add_argument("--"+arg,required=True)
    for cmd in (recovery,score):
        for arg in ("source-root","expected-commit","output"):
            cmd.add_argument("--"+arg,required=True)
    a=p.parse_args(argv)
    admit_source(a.source_root,a.expected_commit)
    if a.command=="recover":
        results={}
        for name in OLD:
            try:
                results[name]=recover(Path(a.prior_root)/name,name)
            except (ValueError,OSError,KeyError,TypeError) as exc:
                results[name]={"status":"BLOCKED","failure_type":type(exc).__name__}
        result={"strata":results}
    else:
        result=assess(qc.read(a.seal),a.seal_sha256,qc.read(a.questions),
                      qc.read(a.mapping),qc.read(a.ratings))
    qc.write_new(a.output,result)
    return 0


if __name__=="__main__":
    raise SystemExit(main())

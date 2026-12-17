"""Final bounded editorial-review refinement, qualification only.

One treatment of the existing text-only review reducer: bounded literal
retrieval and symmetric material-entailment guidance. Historical direct
translations, prior proposals and decisions are authenticated comparisons,
not fresh inference and never reference answers in generation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import time

import context_qualification as cq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = "f2d1ac440cdc575146cb1815096d8314de01fa38"
PRIOR_SHA = "eb3d031a12b8d6f88ba067899085049b90617a5a"
PRIOR_TREE = "74fea8fc93b9149ece387215ed0f1bcd83f39588"
ARCHIVE_SHA = "4802aef1259efa0261c7ca123a6d69e61b0d84649deaf5dec47318093a98903d"
ARCHIVE_BYTES = 523448
MANIFEST_SHA = "f7c1b32b3612d4c7f91fb84facc235ca2b201df5a00968aedf119b2e714affe7"
PLAN_SHA = "6d76438284ce5395bc4abe484dec13c37c8d2b224189fa2671caab1c5300462c"
REVIEW_IDENTITY = "ed4d17684e349b43c4499c5df6d7f32e62b31907a55c8b5566c9bc07bd291e23"
REVIEW_FINGERPRINT = "ceada64a7c79a953dce32eb44866e36cff16ff97fba583137ebc0199f9d49828"
CASES = (*cq.CASES, "fresh")
TARGET_COUNTS = dict(zip(CASES, (24,24,12,12), strict=True))
MAX_ANCHORS = 4
ANCHOR_BYTES = 1800
BUDGET = {"review_targets":72, "review_requests":144, "review_context":37748736,
          "review_output":442368, "review_wire_bytes":32768,
          "owned_review_sessions":4, "admission_seconds":7200,
          "review_session_seconds":2400, "review_timeout_seconds":120,
          "lease_seconds":30, "cleanup_seconds":90,
          "mt_requests":0, "asr":0, "fallback":0, "retries":0}
APPROVAL = "113-review-v1:144:37748736:442368:7200:2400"
PACK_NAME = "central-refinement-review.tar.gz"
require, read, write, sha, digest = cq.require, cq.read, cq.write, cq.sha, cq.digest

SOURCE_GUIDANCE = (
    "Additional source-grounded interpretation policy: read the complete local clause "
    "across cue boundaries before interpreting a short target. The distant_source_occurrences "
    "field contains verbatim written dialogue with exact shared literals, not translations, "
    "entity labels or inferred identities. It is advisory retrieval only. A shared literal "
    "can denote different things; do not automatically equate referents or import dialogue. "
    "When wording may be a personal name, title, alias or ordinary noun/verb, evaluate "
    "grammatical role and explicit naming or designation evidence in the local and retrieved "
    "source before choosing a sense. A following continuation can establish what a preceding "
    "fragment denotes. Retain uncertainty when evidence cannot distinguish readings. "
    "Track actual events and result states, participant roles, modality, polarity, temporal "
    "ordering, conditional versus completed events, and scope; use natural target English "
    "without adding unsupported facts or changing which source occurrence owns the meaning. "
    "Never treat written source as evidence of speech identity or timing. "
)
COMPARISON_GUIDANCE = (
    "Additional comparative policy: apply the material-meaning standard symmetrically to "
    "both actual candidates. Primary English is an alternative, not source authority. "
    "First identify the decisive source relation in the complete local clause and relevant "
    "verbatim retrieved occurrences. Then compare what each exact English string entails, "
    "including missing information, not just what a reader might charitably infer. "
    "Distinguish initiating an event from completing its result, possibility from actuality, "
    "conditional from accomplished action, and supported designation from literal word sense. "
    "Do not infer an additional participant, event or factual commitment merely from a "
    "grammatical construction unless the actual English entails it in context. "
    "Reasonable linguistic adaptation is not an invented fact. Conversely fluent wording "
    "can still lose a consequential distinction. Choose the proposal only for a concrete "
    "source-supported improvement without a new material error; preserve all existing "
    "material vetoes, joined-passage checks and conservative fallback when evidence is "
    "inconclusive. If the original is retained despite a residual defect, do not describe "
    "it as established correct. In the reason identify the decisive source relation and "
    "what the two actual alternatives preserve or lose. Never choose an imagined third text."
)


def identity(head):
    require(re.fullmatch(r"[a-f0-9]{40}",head) is not None,"invalid_head")
    require(cq.prior.git("rev-parse","HEAD")==head and
            not cq.prior.git("status","--porcelain","--untracked-files=all"),"candidate_identity")
    subprocess.run(["git","-C",str(ROOT),"merge-base","--is-ancestor",BASE,head],check=True)
    expected={".handoff/issue-113/context_qualification.py",
              ".handoff/issue-113/review_refinement.py",
              ".handoff/issue-113/refinement-controls.json",
              ".handoff/issue-113/slice-4.md",
              "tests/test_issue113_review_refinement.py"}
    require(set(cq.prior.git("diff","--name-only",BASE,head).splitlines())==expected,"unexpected_delta")
    require(cq.prior.git("ls-remote","origin","refs/heads/main")==
            cq.prior.MAIN+"\trefs/heads/main","main_drift")
    require(cq.prior.git("ls-remote","origin","refs/heads/issue/106")==
            head+"\trefs/heads/issue/106","branch_drift")
    return {"sha":head,"tree":cq.prior.git("rev-parse","HEAD^{tree}")}


def archive_payloads(archive):
    require(archive.is_file() and archive.stat().st_size==ARCHIVE_BYTES
            and sha(archive)==ARCHIVE_SHA,"prior_archive_identity")
    data={}
    with tarfile.open(archive,"r:gz") as tar:
        members=tar.getmembers()
        require(len(members)==245 and len({m.name for m in members})==245 and
                all(m.isfile() and m.size<=4*1024*1024 for m in members)
                and sum(m.size for m in members)<=32*1024*1024,"prior_archive_members")
        for m in members:
            require(m.name in {"manifest.json","plan.json"} or
                    re.fullmatch(r"[AB]/(requests|native)\.json",m.name) or
                    re.fullmatch(r"C/(retained-family-03|retained-family-29|novel)/(selected|checkpoint|owned-runtime)\.json",m.name) or
                    re.fullmatch(r"C/(retained-family-03|retained-family-29|novel)/request-[0-9]{3}/(wire|response)\.json",m.name),
                    "prior_archive_allowlist")
            data[m.name]=tar.extractfile(m).read()
    h=lambda b:hashlib.sha256(b).hexdigest()
    require(h(data["manifest.json"])==MANIFEST_SHA and h(data["plan.json"])==PLAN_SHA,
            "prior_manifest_or_plan_identity")
    m=json.loads(data["manifest.json"])
    require(m["schema"]=="nemovox-113-context-packet/v1" and m["missing"]==[]
            and len(m["entries"])==244 and
            {x["name"] for x in m["entries"]}==set(data)-{"manifest.json"} and
            all(len(data[x["name"]])==x["bytes"] and h(data[x["name"]])==x["sha256"]
                for x in m["entries"]),"prior_payload_commitments")
    return data


def retained_cases(archive):
    data=archive_payloads(archive)
    p=json.loads(data["plan.json"])
    require(p["source"]=={"sha":PRIOR_SHA,"tree":PRIOR_TREE}
            and p["baseline_archive_sha256"]==cq.BASELINE_ARCHIVE
            and set(p["cases"])==set(cq.CASES),"prior_plan")
    # The novel sequence's A came from the actual admitted direct worker.
    novel=p["cases"]["novel"]["rows"]
    a=json.loads(data["A/native.json"])
    require(p["A"]==[cq.direct(row) for row in novel]==json.loads(data["A/requests.json"])
            and len(a["rows"])==len(novel)==24,"prior_novel_direct_population")
    for row,result in zip(novel,a["rows"],strict=True):
        require(row["id"]==result["id"] and result["state"]=="succeeded"
                and isinstance(result["text"],str) and result["text"].strip(),"prior_novel_direct_row")
        row["english"]=result["text"]
    cases={}
    for case in cq.CASES:
        old=p["cases"][case]
        rows=old["rows"]
        indices=old["c_indices"]
        require(indices==old["b_indices"] and len(indices)==TARGET_COUNTS[case]
                and len(indices)==len(set(indices))
                and all(type(i) is int and 0<=i<len(rows) for i in indices)
                and [k["index"] for k in old["keys"]]==indices
                and all(k["owner_id"]==rows[k["index"]]["id"] for k in old["keys"]),
                "prior_population")
        selected=json.loads(data[f"C/{case}/selected.json"])
        cq.preserved(cq.projection(rows),selected["rows"],{rows[i]["id"] for i in indices})
        require(selected["summary"]["status"]=="completed"
                and selected["summary"]["reviewed"]==len(indices),"prior_review_incomplete")
        # Frozen diagnostic alternatives only. Never passed into a request.
        comparison=[]
        for i in indices:
            r=selected["rows"][i]
            require(isinstance(r.get("translation_reviewed_text"),str)
                    and bool(r["translation_reviewed_text"].strip()),"prior_proposal")
            comparison.append({"index":i,"owner":rows[i]["id"],
                "primary":rows[i]["english"],"proposal":r["translation_reviewed_text"],
                "selected":r["translated_text"],"verdict":r.get("translation_comparative_review"),
                "status":r.get("translation_review_status")})
        cases[case]={"rows":rows,"indices":indices,"keys":old["keys"],
                     "prior_review":comparison,"baseline_kind":"authenticated_native_direct"}
    return cases


def fresh():
    doc=read(HERE/"refinement-controls.json")
    require(doc["schema"]=="nemovox-113-review-refinement-controls/v1"
            and doc["language"]=="zh" and len(doc["rows"])==24,"fresh_control_inventory")
    rows,keys=[],[]
    for i,r in enumerate(doc["rows"]):
        expected={"source","primary"} | ({"key","primary_class"} if i%2 else set())
        require(set(r)==expected and all(isinstance(v,str) and v.strip() for v in r.values()),
                "fresh_control_shape")
        row={"id":f"refinement-control-{i:03}","source":r["source"],"english":r["primary"],
             "start":i*5.0,"end":i*5.0+4.0}
        rows.append(row)
        if i%2:
            keys.append({"index":i,"owner_id":row["id"],"material_key":r["key"],
                         "primary_class":r["primary_class"]})
    require(sum(k["primary_class"]=="adequate" for k in keys)==6
            and sum(k["primary_class"]=="deficient" for k in keys)==6,"fresh_primary_balance")
    return {"rows":rows,"indices":list(range(1,24,2)),"keys":keys,
            "prior_review":[],"baseline_kind":"authored_comparator_alternatives"}


def distant_occurrences(rows, index):
    """No linguistic assertions: exact shared CJK literals and source owners only."""
    source=rows[index]["source"]
    literals={run[i:i+n] for run in re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]+",source)
              for n in range(2,min(8,len(run))+1) for i in range(len(run)-n+1)}
    # Whole-source document frequency provides deterministic tie breaking.
    # Longest shared literal first; rare occurrences before common ones.
    frequency={s:sum(s in row["source"] for row in rows) for s in literals}
    candidates=[]
    for j,row in enumerate(rows):
        if max(0,index-5)<=j<min(len(rows),index+5):
            continue
        hits=[s for s in literals if s in row["source"]]
        if not hits:
            continue
        literal=min(hits,key=lambda s:(-len(s),frequency[s],s))
        item={"owner":row["id"],"index":j,"source":row["source"],"matched_literal":literal}
        candidates.append(((-len(literal),frequency[literal],abs(j-index),j),item))
    chosen=[]
    for _,item in sorted(candidates,key=lambda x:x[0]):
        if len(chosen)>=MAX_ANCHORS:
            break
        trial=sorted(chosen+[item],key=lambda x:x["index"])
        if len(json.dumps(trial,ensure_ascii=False,separators=(",",":")).encode())<=ANCHOR_BYTES:
            chosen=trial
    return chosen


def plan(archive):
    cases=retained_cases(archive)
    cases["fresh"]=fresh()
    all_ids=[]
    for case in CASES:
        c=cases[case]
        require(len(c["indices"])==TARGET_COUNTS[case],"frozen_target_count")
        ids=[r["id"] for r in c["rows"]]
        require(len(set(ids))==len(ids),"duplicate_owner")
        all_ids.extend(ids)
        c["anchors"]={c["rows"][i]["id"]:distant_occurrences(c["rows"],i) for i in c["indices"]}
    require(len(all_ids)==len(set(all_ids)) and sum(len(cases[c]["indices"]) for c in CASES)==72,
            "frozen_population")
    return cases


class RefinementGuard(cq.ReviewGuard):
    """Use the existing request/physical budget admission, then add exact context."""
    def __init__(self, rows, target_ids, root, public, deadline):
        super().__init__(rows,target_ids,root,public,deadline)
        self.anchors={uid:distant_occurrences(rows,self.positions[uid]) for uid in self.target_ids}

    def admit(self, messages, cap, kwargs):
        base=super().admit(messages,cap,kwargs)
        uid,stage=self.active
        payload=json.loads(base[1]["content"])
        require("distant_source_occurrences" not in payload,"duplicate_context_field")
        payload["distant_source_occurrences"]=self.anchors[uid]
        guidance=SOURCE_GUIDANCE + (COMPARISON_GUIDANCE if stage=="comparison" else "")
        return [{"role":"system","content":base[0]["content"]+"\n"+guidance},
                {"role":"user","content":json.dumps(payload,ensure_ascii=False,separators=(",",":"))}]


def prepare(args):
    source=identity(args.head)
    root=args.root
    cq.prior.admit_root(root)
    require(not any(root.iterdir()),"nonfresh_campaign")
    (root/"public").mkdir(mode=0o700)
    (root/"private").mkdir(mode=0o700)
    cases=plan(args.baseline)
    private_plan={"source":source,"prior_archive_sha256":ARCHIVE_SHA,"cases":cases}
    write(root/"private/plan.json",private_plan)
    write(root/"public/freeze.json",{"source":source,"prior_archive_sha256":ARCHIVE_SHA,
          "prior_manifest_sha256":MANIFEST_SHA,"prior_plan_sha256":PLAN_SHA,
          "control_sha256":sha(HERE/"refinement-controls.json"),
          "private_plan_sha256":sha(root/"private/plan.json"),"budget":BUDGET,
          "case_populations":{c:cases[c]["indices"] for c in CASES},
          "source_anchor_commitments":{c:{"sha256":digest(cases[c]["anchors"]),
              "nonempty_targets":sum(bool(v) for v in cases[c]["anchors"].values()),
              "anchors":sum(len(v) for v in cases[c]["anchors"].values())} for c in CASES}})


def execute(args):
    from nvidia_transcribe.model_resources import load_model_resources
    from nvidia_transcribe.resource_lifecycle import ModelLifecycle
    from nvidia_transcribe.qwen4_runtime import Qwen4Snapshot
    source=identity(args.head)
    root=args.root
    cq.prior.admit_root(root)
    require(args.authorize_budget==APPROVAL,"numerical_authorization_required")
    private,public=root/"private",root/"public"
    frozen=read(public/"freeze.json")
    require(frozen["source"]==source and frozen["budget"]==BUDGET
            and frozen["private_plan_sha256"]==sha(private/"plan.json")
            and frozen["control_sha256"]==sha(HERE/"refinement-controls.json"),"freeze_drift")
    cases=plan(args.baseline)
    require(read(private/"plan.json")=={"source":source,"prior_archive_sha256":ARCHIVE_SHA,"cases":cases}
            and frozen["case_populations"]=={c:cases[c]["indices"] for c in CASES}
            and all(frozen["source_anchor_commitments"][c]["sha256"]==digest(cases[c]["anchors"])
                    for c in CASES),"plan_drift")
    review=load_model_resources().resolve("translation_review",require_local_paths=True)
    require(review.adapter=="ninfer_qwen4" and review.fingerprint()==REVIEW_FINGERPRINT,
            "prior_review_resource_drift")
    runtime_identity=Qwen4Snapshot.observe(review).identity
    require(runtime_identity==REVIEW_IDENTITY,"prior_review_runtime_drift")
    # The reused guard owns each physical request and endpoint. Its actual
    # per-call and per-session limits must equal this campaign's declarations.
    require(cq.CAP*BUDGET["review_requests"]==BUDGET["review_output"]
            and BUDGET["review_requests"]*262144==BUDGET["review_context"]
            and 2*sum(TARGET_COUNTS.values())==BUDGET["review_requests"]
            and len(CASES)==BUDGET["owned_review_sessions"]
            and cq.MAX_WIRE_BYTES==BUDGET["review_wire_bytes"]
            and all(cq.BUDGET[k]==BUDGET[k] for k in
                    ("review_session_seconds","review_timeout_seconds","lease_seconds","cleanup_seconds")),
            "budget_guard_equivalence")
    lifecycle=ModelLifecycle()
    require(not lifecycle.selected_journal.exists(),"preexisting_journal")
    write(public/"campaign-intent.json",{"source":source,"approval":APPROVAL,"budget":BUDGET,
          "state":"started","review_fingerprint":review.fingerprint(),
          "review_runtime_identity":runtime_identity,
          "completion_retry_policy":"suppressed_by_qualification_guard"})
    start=time.monotonic()
    deadline=start+BUDGET["admission_seconds"]
    state="FAILED_OR_PARTIAL"
    try:
        (private/"C").mkdir(mode=0o700)
        (public/"C").mkdir(mode=0o700)
        for case in CASES:
            (private/"C"/case).mkdir(mode=0o700)
            (public/"C"/case).mkdir(mode=0o700)
            cq.review_run(cases[case]["rows"],cases[case]["indices"],review,runtime_identity,
                          lifecycle,deadline,private/"C"/case,public/"C"/case,
                          guard_factory=RefinementGuard)
        require(not lifecycle.selected_journal.exists(),"final_release")
        state="CENTRAL_ASSESSMENT_REQUIRED"
    finally:
        write(public/"terminal.json",{"source":source,"state":state,
              "elapsed_s":time.monotonic()-start,
              "selected_journal_absent":not lifecycle.selected_journal.exists(),
              "semantic_status":"CENTRAL_ASSESSMENT_REQUIRED","production_activated":False})
    return 0


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="action",required=True)
    for action in ("prepare","execute"):
        p=sub.add_parser(action)
        p.add_argument("--head",required=True)
        p.add_argument("--root",type=Path,required=True)
        p.add_argument("--baseline",type=Path,required=True)
        if action=="execute":
            p.add_argument("--authorize-budget",required=True)
    p=sub.add_parser("pack")
    p.add_argument("--root",type=Path,required=True)
    args=parser.parse_args()
    if args.action=="prepare":
        prepare(args)
    elif args.action=="execute":
        execute(args)
    else:
        cq.prior.admit_root(args.root)
        cq.pack(args.root,cases=CASES,arms=(),archive_name=PACK_NAME,
                schema="nemovox-113-refinement-packet/v1")


if __name__=="__main__":
    main()

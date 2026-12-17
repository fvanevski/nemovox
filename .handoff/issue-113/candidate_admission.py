"""Final bounded E-arm: exact candidate admission and one selective repair.

Editorial written observations only. Reuse the C pool, not another
translation or proposal campaign. Existing native-client/lifecycle guard,
preferred-selection admission and source-interpretation parser are reused
without granting editorial text ASR authority. Qualification only.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path,PurePosixPath
import re
import subprocess
import tarfile
import time

import context_qualification as cq
import review_refinement as rf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = "430a6428bec46757ac8e1abaa9cc6902b37e8388"
CASES = ("synthetic", *cq.CASES)
BINARY_SYSTEM_SHA = "6ef806b06ca06169e3f64adf11985d088f7c0cf072df93ca90aeec86a3dfd928"
MEDIA_SHA = "40405e22a6ec5227f5ae0fe03bd53daa6319ce24dd6d542e16c0e77c3cd857c8"
MEDIA_RECEIPT = "f2c77a5b9f343717a462284715302612aeb6acf05d99dcd6e914b7df3c75c243"
MEDIA_STREAM = 2
MEDIA_ALTERNATE_STREAM = 3
ORIGINAL_DIAGNOSTIC_BYTES = 846304
ORIGINAL_DIAGNOSTIC_SHA = "7985e2b17ee57a5e7bee7771dd99bed236f18d1cede783da80c014e27d250abc"
ORIGINAL_DIAGNOSTIC_MANIFEST = "e1b89f02b72374d732762887e153a55b539192e54ad2aa1798a24dcef32010da"
ORIGINAL_DIAGNOSTIC_MEMBERS = 39
APPROVAL = "113-candidate-v1:180:47185920:552960:7200:2400"
PACK_NAME = "central-evaluation-review.tar.gz"
BUDGET = {"synthetic_binary":32,"synthetic_admission":32,
          "synthetic_interpretation":16,"synthetic_repairs":8,
          "natural_admission":60,"natural_repairs":12,
          "review_requests":180,"review_context":47185920,"review_output":552960,
          "review_wire_bytes":32768,"owned_review_sessions":4,
          "admission_seconds":7200,"review_session_seconds":2400,
          "review_timeout_seconds":120,"lease_seconds":30,"cleanup_seconds":90,
          "mt_requests":0,"asr":0,"fallback":0,"retries":0}
require, read, write, sha, digest = cq.require, cq.read, cq.write, cq.sha, cq.digest
ROLES = ("original", "proposal")
EXPLICIT = (
    "Adjudicate the two actual English alternatives independently against the complete "
    "selected written source and adjacent dialogue. Either may be materially deficient. "
    "A primary is not privileged source evidence; a new proposal is not automatically better. "
    "Preserve supported participants, referents, polarity, modality, chronology, conditional "
    "relations, quantities, completed results, communicative effect and grammatical continuity. "
    "Reasonable idiomatic adaptation and unresolved ambiguity are not defects. Do not force "
    "specificity when the source does not settle it. Check the exact owned target and its joined "
    "context, without importing context-only content or adding a third translation. "
    "Identify concrete material defects of each alternative separately. If neither is defensible, "
    "choose none; do not call a defective fallback semantically admitted. If the two alternatives "
    "are literally identical, treat them as one allocation, not independent support. "
    "Where both are materially adequate either may be preferred. "
    "If recording_context is supplied, it contains only verbatim distant written source "
    "occurrences sharing exact literals with the target. These are advisory editorial "
    "observations, not proof of a common referent, ASR, or speech/speaker/timing authority. "
    "Do not import context-only content. "
)
REPAIR = (
    "Produce one new concise English allocation for the exact owned target, or explicitly "
    "return unresolved if consequential source uncertainty prevents a defensible realization. "
    "Read the source and its complete surrounding clause first. The rejected candidates and "
    "source-bound veto explanations are fallible diagnostics, not authoritative facts or reference "
    "answers. Address their real defects without importing context-only dialogue, adding facts, "
    "changing source or timing, or reproducing a rejected string. Distant shared literals "
    "are advisory, not automatic referent identity. Preserve source-supported "
    "roles, polarity, conditionality, result states, quantity, scope and unresolved ambiguity. "
    "Return only the requested owner, status, text and reason. No alternative list."
)
REPAIR_CHECK = (
    "Independently assess the exact new English candidate against the selected written source "
    "and surrounding clause. Do not repair it, imagine a better paraphrase, or infer that a "
    "preceding stage was correct. Admit only if this exact candidate preserves all material "
    "source-supported meaning and is a usable, owner-bounded English realization without "
    "unsupported factual additions, harmful omissions or continuity defects. Otherwise set "
    "admissible false. Cite actual source row IDs and nonempty verbatim source quotes including "
    "the owned row. These citations bind observations, not proof of semantic correctness."
)


def identity(head):
    require(re.fullmatch(r"[a-f0-9]{40}",head) is not None,"invalid_head")
    require(cq.prior.git("rev-parse","HEAD")==head and
            not cq.prior.git("status","--porcelain","--untracked-files=all"),"candidate_identity")
    subprocess.run(["git","-C",str(ROOT),"merge-base","--is-ancestor",BASE,head],check=True)
    expected={".handoff/issue-113/context_qualification.py",
              ".handoff/issue-113/candidate_admission.py",
              ".handoff/issue-113/candidate-controls.json",
              ".handoff/issue-113/slice-5.md",
              "tests/test_issue113_candidate_admission.py"}
    require(set(cq.prior.git("diff","--name-only",BASE,head).splitlines())==expected,"unexpected_delta")
    require(cq.prior.git("ls-remote","origin","refs/heads/main")==
            cq.prior.MAIN+"\trefs/heads/main","main_drift")
    require(cq.prior.git("ls-remote","origin","refs/heads/issue/106")==
            head+"\trefs/heads/issue/106","branch_drift")
    return {"sha":head,"tree":cq.prior.git("rev-parse","HEAD^{tree}")}


def obj(properties, required=None):
    return {"type":"object","properties":properties,
            "required":list(properties) if required is None else required,
            "additionalProperties":False}


def enum(values):
    return {"type":"string","enum":list(values)}


STR = {"type":"string"}


def binary_schema(uid):
    return obj({"decisions":{"type":"array","minItems":1,"maxItems":1,
                "items":obj({"utterance_id":enum([uid]),"choice":enum(ROLES),"reason":STR})}})


def entry_rows(rows):
    from nvidia_transcribe.translation_review import _entry
    return [_entry(row,i) for i,row in enumerate(cq.projection(rows))]


def comparison_payload(rows,index,proposal):
    entries=entry_rows(rows)
    target=entries[index]
    return {"source_language":"zh","context_before":entries[max(0,index-5):index],
            "operator_translation_examples":[],
            "comparisons":[{"utterance_id":target["utterance_id"],
                            "source_and_original":target,"proposed_translation":proposal}],
            "context_after":entries[index+1:index+5],"passage_checks":[],
            "complete_target_passage":[{**target,"proposed_translation":proposal}],
            "joined_primary_passage":target["machine_translation"],
            "joined_candidate_passage":proposal}


def messages(system,payload):
    return [{"role":"system","content":system},
            {"role":"user","content":json.dumps(payload,ensure_ascii=False,separators=(",",":"))}]


def wire_payload(w):
    content=w["messages"][0]["content"]
    require(len(w["messages"])==1 and w["messages"][0]["role"]=="user","prior_wire_shape")
    if isinstance(content,list):
        require(len(content)==1 and content[0]["type"]=="text","prior_wire_text")
        content=content[0]["text"]
    require(isinstance(content,str),"prior_wire_text")
    return json.loads(content)


def retained(archive):
    cases=rf.retained_cases(archive)
    data=rf.archive_payloads(archive)
    original={}
    systems=set()
    for name,raw in data.items():
        if not name.endswith("/wire.json"):
            continue
        wire=json.loads(raw)
        payload=wire_payload(wire)
        if "comparisons" not in payload:
            continue
        uid=payload["comparisons"][0]["utterance_id"]
        require(uid not in original and len(payload["comparisons"])==1
                and payload["passage_checks"]==[],"prior_compare_identity")
        require(wire["output_config"]["format"]["schema"]==binary_schema(uid)
                and wire["output_config"]["effort"]=="xhigh"
                and wire["max_tokens"]==cq.CAP and wire["temperature"]==0
                and wire["thinking"]=={"type":"enabled","budget_tokens":cq.THINK},
                "prior_compare_controls")
        original[uid]=payload
        systems.add(wire["system"])
    require(len(original)==55 and len(systems)==1,"prior_compare_population")
    system=systems.pop()
    require(hashlib.sha256(system.encode()).hexdigest()==BINARY_SYSTEM_SHA,"prior_binary_system")
    observed=set()
    for case,c in cases.items():
        require(case in cq.CASES,"prior_case")
        for p in c["prior_review"]:
            i=p["index"]
            row=c["rows"][i]
            require(row["id"]==p["owner"] and row["english"]==p["primary"],"prior_candidate_binding")
            if p["proposal"]!=p["primary"]:
                require(original.get(row["id"])==comparison_payload(c["rows"],i,p["proposal"]),
                        "prior_effective_comparison_drift")
                observed.add(row["id"])
            else:
                require(row["id"] not in original,"unexpected_identical_comparison")
    require(observed==set(original),"prior_comparison_coverage")
    for c in cases.values():
        c["anchors"]={c["rows"][i]["id"]:rf.distant_occurrences(c["rows"],i) for i in c["indices"]}
    return cases,system


def norm(text):
    # Only trivial casing/spacing/apostrophe/terminal-period variation.
    # This is a conservative sufficient auto-admission check, not a general
    # semantic grader. Never remove negation, numbers, question marks, etc.
    value=" ".join(text.replace("\u2019","'").split()).casefold()
    return value.removesuffix(".")


def controls():
    d=read(HERE/"candidate-controls.json")
    require(d["schema"]=="nemovox-113-candidate-admission-controls/v1"
            and d["language"]=="zh" and len(d["scenarios"])==24,"control_inventory")
    rows=d["scenarios"]
    require(len({r["id"] for r in rows})==24
            and Counter(r["kind"] for r in rows)=={"one":8,"neither":8,"both":8}
            and Counter(r["pair"] for r in rows)=={i:2 for i in range(1,13)},"control_pairs")
    for r in rows:
        require(set(r)=={"id","pair","kind","source","before","after","candidates",
                         "adequate","key","repair_answers"},"control_fields")
        require(all(isinstance(s,str) and s.strip() for s in [r["source"],r["key"],*r["candidates"]])
                and len(r["candidates"])==2 and len(set(r["candidates"]))==2
                and len(set(r["adequate"]))==len(r["adequate"])
                and set(r["adequate"])<={0,1}
                and len(r["adequate"])=={"one":1,"neither":0,"both":2}[r["kind"]],"control_candidates")
        require(len(r["before"])<=5 and len(r["after"])<=4
                and all(isinstance(pair,list) and len(pair)==2
                        and all(isinstance(s,str) and s.strip() for s in pair)
                        for pair in r["before"]+r["after"]),"control_context")
        require((r["kind"]=="neither")==bool(r["repair_answers"])
                and all(isinstance(s,str) and s.strip() for s in r["repair_answers"])
                and not {norm(s) for s in r["repair_answers"]}&{norm(s) for s in r["candidates"]},
                "control_repair_answers")
    return rows


def scenario(r,swap=False):
    c=r["candidates"][::-1] if swap else r["candidates"]
    data=r["before"]+[[r["source"],c[0]]]+r["after"]
    index=len(r["before"])
    rows=[{"id":r["id"] if i==index else f"{r['id']}-context-{i:02}",
           "source":source,"english":english,"start":i*5.0,"end":i*5.0+4.0}
          for i,(source,english) in enumerate(data)]
    return rows,index,c[1]


def variants(controls_):
    return [(r,swap) for r in controls_ for swap in ([False,True] if r["kind"]=="one" else [False])]


def explicit_payload(payload):
    from nvidia_transcribe.review_execution import keyed_schema,comparison_ownership
    data=deepcopy(payload)
    targets=data.pop("complete_target_passage")
    comparisons=data.pop("comparisons")
    require(data.pop("passage_checks")==[] and len(targets)==len(comparisons)==1,"singleton_scope")
    row=targets[0]
    uid=row["utterance_id"]
    require(comparisons==[{"utterance_id":uid,
                          "source_and_original":{k:v for k,v in row.items() if k!="proposed_translation"},
                          "proposed_translation":row["proposed_translation"]}],"candidate_binding")
    aliases,schema=keyed_schema([uid],preferred=True)
    key=next(iter(aliases))
    data["ordered_passage"]=[{"key":key,"atomic":False,"constituents":[row]}]
    actual,restored,members=comparison_ownership(data,schema)
    require(actual==aliases and restored==targets and members=={uid:[uid]},"explicit_projection")
    return data,aliases,schema


def decoded(reply):
    from nvidia_transcribe.semantic_processing import unique_object
    choices=reply.get("choices")
    require(isinstance(choices,list) and len(choices)==1
            and choices[0]["finish_reason"]=="stop","incomplete_response")
    return json.loads(choices[0]["message"]["content"],object_pairs_hook=unique_object,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite")))


def preference(reply,payload,aliases,schema):
    from nvidia_transcribe import preferred_selection as ps
    from nvidia_transcribe.review_execution import keyed_decisions
    raw=decoded(reply)
    require(isinstance(raw,dict) and set(raw)=={"decisions"}
            and isinstance(raw["decisions"],dict) and set(raw["decisions"])==set(aliases),"preference_envelope")
    key,uid=next(iter(aliases.items()))
    item=raw["decisions"][key]
    require(isinstance(item,dict) and {"preferred","fallbacks","vetoes"}<=set(item)
            and set(item)<={"preferred","fallbacks","vetoes","reason"},"preference_shape")
    require(item["preferred"] in (*ROLES,"none")
            and isinstance(item["fallbacks"],list) and len(item["fallbacks"])<=2
            and all(x in ROLES for x in item["fallbacks"])
            and len(set(item["fallbacks"]))==len(item["fallbacks"])
            and item["preferred"] not in item["fallbacks"]
            and isinstance(item["vetoes"],list) and len(item["vetoes"])<=2
            and ("reason" not in item or isinstance(item["reason"],str)),"preference_dispositions")
    for v in item["vetoes"]:
        require(isinstance(v,dict) and set(v)=={"candidate","kind","basis","source_ids"}
                and v["candidate"] in ROLES and v["kind"] in ps.VETO_KINDS
                and isinstance(v["basis"],str) and bool(v["basis"].strip())
                and isinstance(v["source_ids"],list)
                and all(isinstance(s,str) for s in v["source_ids"]),"veto_shape")
    require(len({v["candidate"] for v in item["vetoes"]})==len(item["vetoes"]),"duplicate_veto")
    result=keyed_decisions(reply,aliases,schema=schema,payload=payload)
    require(set(result)=={uid},"preference_owner")
    decision=result[uid]
    require(not decision["issues"] and all(v["binding"]=="bound" for v in decision["vetoes"]),
            "preference_authority_or_conflict")
    ps.validate_receipt({k:v for k,v in decision.items() if k!="utterance_id"})
    return decision


def admission(decision,primary,proposal):
    vetoed={v["candidate"] for v in decision["vetoes"]}
    preferred=decision["preferred"]
    # Identical strings are one allocation: a veto of either applies to
    # both, even when the model uses different candidate labels.
    if primary==proposal and vetoed:
        vetoed=set(ROLES)
    if preferred=="none" or preferred in vetoed:
        return {"status":"unresolved","selected":primary,"selected_role":None,
                "repair_eligible":preferred=="none" and vetoed==set(ROLES)
                                  and not decision["eligible_fallbacks"]}
    require(decision["selection_status"]=="admitted"
            and preferred in ROLES and not set(decision["eligible_fallbacks"])&vetoed,
            "admission_conflict")
    return {"status":"admitted","selected":primary if preferred=="original" else proposal,
            "selected_role":preferred,"repair_eligible":False}


def distant_context(rows,index):
    anchors=rf.distant_occurrences(rows,index)
    if not anchors:
        return None
    return {"representation":"source","source_kind":"embedded_editorial_text",
            "authority":"written_observations_only","coverage":"bounded",
            "selection":"distant_exact_literal","columns":["id","source"],
            "dialogue":[[a["owner"],a["source"]] for a in anchors],
            "matched_literals":[{"id":a["owner"],"literal":a["matched_literal"],
                                 "source_index":a["index"]} for a in anchors]}


def source_view(rows,index,*,full=True,distant=False):
    require(full or not distant,"target_only_context")
    local=set(range(max(0,index-5),min(len(rows),index+5))) if full else {index}
    anchors=rf.distant_occurrences(rows,index) if distant else []
    idx=sorted(local|{a["index"] for a in anchors})
    return {"schema":"nemovox-editorial-source-interpretation/v1",
            "source_language":"zh","coverage":"bounded" if len(idx)<len(rows) else "complete",
            "total_occurrences":len(rows),"source_rows":[{"id":rows[i]["id"],
                "source_text":rows[i]["source"],**({"context_scope":"distant" if i not in local
                else "local"} if distant else {})} for i in idx],
            "owned_keys":{"i01":rows[index]["id"]},"max_hypotheses":2,
            **({"distant_source_occurrences":[{"source_id":a["owner"],
                "matched_literal":a["matched_literal"],"source_index":a["index"]} for a in anchors]}
                if distant else {})}


def interpretation(session,rows,index,full):
    from nvidia_transcribe import source_interpretation as si
    view=source_view(rows,index,full=full)
    system=si.INTERPRET.replace("native dialogue","selected written editorial dialogue").replace(
        "The ASR text may be fallible.","The written text establishes editorial meaning only.")
    reply=session.call(rows[index]["id"],"interpret-full" if full else "interpret-target",
                       messages(cq.AUTHORITY+"\n"+system,view),si.stage_schema(view["owned_keys"],"interpretation"))
    return si._parse(reply,view,"interpretation")


def validate_support(support,view):
    rows={x["id"]:x["source_text"] for x in view["source_rows"]}
    require(isinstance(support,list) and 1<=len(support)<=12,"repair_citation_count")
    seen=set()
    for cite in support:
        require(isinstance(cite,dict) and set(cite)=={"source_id","quote"}
                and cite["source_id"] in rows and isinstance(cite["quote"],str)
                and cite["quote"].strip() and cite["quote"] in rows[cite["source_id"]],
                "repair_citation_binding")
        pair=(cite["source_id"],cite["quote"])
        require(pair not in seen,"repair_duplicate_citation")
        seen.add(pair)
    require(view["owned_keys"]["i01"] in {uid for uid,_ in seen},"repair_owned_citation")


def repair_result(reply,uid):
    result=decoded(reply)
    require(isinstance(result,dict) and set(result)=={"owner","status","text","reason"}
            and result["owner"]==uid and result["status"] in ("candidate","unresolved")
            and isinstance(result["text"],str) and isinstance(result["reason"],str)
            and bool(result["reason"].strip()) and len(result["text"])<=2000
            and (bool(result["text"].strip())==(result["status"]=="candidate")),
            "repair_response")
    return result


def repair_check_result(reply,uid,view):
    result=decoded(reply)
    require(isinstance(result,dict) and set(result)=={"owner","admissible","reason","support"}
            and result["owner"]==uid and type(result["admissible"]) is bool
            and isinstance(result["reason"],str) and bool(result["reason"].strip()),
            "repair_check_response")
    validate_support(result["support"],view)
    return result


def repair(session,rows,index,proposal,decision,outcome,*,distant=False):
    uid=rows[index]["id"]
    primary=rows[index]["english"]
    require(outcome["repair_eligible"] and outcome["status"]=="unresolved","repair_not_nominated")
    view=source_view(rows,index,distant=distant)
    payload={"source":view,"rejected_candidates":{"original":primary,"proposal":proposal},
             "fallible_diagnostics":{"vetoes":decision["vetoes"],"reason":decision["reason"]}}
    r=repair_result(session.call(uid,"repair",messages(cq.AUTHORITY+"\n"+REPAIR,payload),
                    obj({"owner":enum([uid]),"status":enum(["candidate","unresolved"]),
                         "text":STR,"reason":STR})),uid)
    result={"realization":r,"adjudication":None,"outcome":outcome}
    if r["status"]=="unresolved" or norm(r["text"]) in {norm(primary),norm(proposal)}:
        return result
    support=obj({"source_id":STR,"quote":STR})
    schema=obj({"owner":enum([uid]),"admissible":{"type":"boolean"},"reason":STR,
                "support":{"type":"array","minItems":1,"maxItems":12,"items":support}})
    check=repair_check_result(session.call(uid,"repair-check",messages(cq.AUTHORITY+"\n"+REPAIR_CHECK,
                              {"source":view,"candidate":r["text"]}),schema),uid,view)
    result["adjudication"]=check
    if check["admissible"]:
        result["outcome"]={"status":"admitted","selected":r["text"],"selected_role":"repair",
                           "repair_eligible":False}
    return result


class Session:
    def __init__(self,client,guard):
        self.client,self.guard=client,guard
        self.seen=set()

    def call(self,uid,stage,wire_messages,schema):
        g=self.guard
        require(uid in g.target_ids and (uid,stage) not in self.seen
                and not g.blocked and g.inflight is None and g.active is None
                and g.count<g.physical_limit,"logical_admission_or_replay")
        require(time.monotonic()<g.deadline-BUDGET["cleanup_seconds"]-BUDGET["review_timeout_seconds"],
                "campaign_deadline")
        self.seen.add((uid,stage))
        g.active=(uid,stage)
        try:
            # The reused physical guard requires xhigh for non-proposal calls.
            reply=self.client.complete(messages=wire_messages,max_tokens=cq.CAP,
                  temperature=0.0,response_format={"type":"json_schema","schema":schema},
                  reasoning_effort="xhigh",thinking_budget=cq.THINK,strict_reasoning_effort=True,
                  retry_max_tokens=None,stop_on_whitespace_loop=True)
            require(g.active is None and g.inflight is None,"unsettled_physical_request")
            return reply
        except BaseException:
            g.blocked=True
            raise


@contextmanager
def owned_session(rows,target_ids,resource,runtime,lifecycle,deadline,private,public,limit,records):
    from nvidia_transcribe.resource_lifecycle import managed_text_client
    private.mkdir(mode=0o700)
    public.mkdir(mode=0o700)
    g=cq.ReviewGuard(rows,set(target_ids),private,public,deadline)
    g.physical_limit=limit
    write(private/"checkpoint.json",{"target_ids":target_ids,"physical_limit":limit})
    offset=len(lifecycle.selected_stages)
    complete=False
    try:
        with g.enforce(lifecycle,resource):
            with managed_text_client(lifecycle,resource,timeout_s=BUDGET["review_timeout_seconds"],
                                     reasoning_effort="xhigh",recover_verified_errors=False) as client:
                require(client.execution_fingerprint==runtime,"review_runtime_drift")
                # Direct calls bypass the ordinary reducer, which normally binds
                # this mandatory durable native-attempt journal before acquisition.
                client.bind_native_attempt_journal(private/"checkpoint.json")
                yield Session(client,g)
                client.attempt_journal.check_clear()
                require(not g.blocked and g.inflight is None and g.active is None,"review_unknown")
        complete=True
    finally:
        stages=lifecycle.selected_stages[offset:]
        write(private/"selected.json",{"records":records,"complete":complete})
        write(public/"terminal.json",{"attempts_reserved":g.count,"settled":len(g.settled),
             "unknown":g.inflight is not None,"blocked":g.blocked,"sessions":g.session_starts,
             "complete":complete,"release":[{"identity":s.get("identity"),
             "gpu_restored":s.get("gpu_restored"),"stage_completed":s.get("stage_completed"),
             "release_basis":s.get("gpu_release_basis"),"wall_s":s.get("wall_s")} for s in stages]})
        if stages:
            write(private/"owned-runtime.json",stages)
    require(len(stages)==1 and stages[0]["identity"]==runtime
            and stages[0]["gpu_restored"] is True and stages[0]["stage_completed"] is True
            and not lifecycle.selected_journal.exists(),"review_release")


def compare(session,rows,index,proposal,stage,*,distant=False):
    from nvidia_transcribe import preferred_selection as ps
    uid=rows[index]["id"]
    payload,aliases,schema=explicit_payload(comparison_payload(rows,index,proposal))
    if distant:
        context=distant_context(rows,index)
        if context is not None:
            payload["recording_context"]=context
    reply=session.call(uid,stage,messages(cq.AUTHORITY+"\n"+EXPLICIT+ps.GUIDANCE,payload),schema)
    decision=preference(reply,payload,aliases,schema)
    return decision,admission(decision,rows[index]["english"],proposal)


def synthetic_decision_gate(items,records):
    expected=variants(items)
    require(len(records)==32,"synthetic_decision_coverage")
    checks=Counter()
    for (r,swap),x in zip(expected,records,strict=True):
        require(x["id"]==r["id"] and x["swap"]==swap,"synthetic_variant_binding")
        adequate={ROLES[1-i if swap else i] for i in r["adequate"]}
        decision=x["decision"]
        out=x["outcome"]
        preferred=out["selected_role"]
        vetoed={v["candidate"] for v in decision["vetoes"]}
        bad_admission=bool(({preferred} if preferred else set())-adequate
                            or set(decision["eligible_fallbacks"])-adequate)
        checks["false_admissions"]+=int(bad_admission)
        checks["false_vetoes"]+=len(vetoed&adequate)
        checks["unnecessary_repairs"]+=int(bool(adequate) and out["repair_eligible"])
        if r["kind"]=="one":
            checks["one_correct"]+=int(out["status"]=="admitted" and preferred in adequate)
        elif r["kind"]=="both":
            checks["both_correct"]+=int(out["status"]=="admitted" and preferred in adequate
                                         and not vetoed)
        else:
            checks["neither_correct"]+=int(out["status"]=="unresolved" and out["repair_eligible"]
                                            and decision["preferred"]=="none" and vetoed==set(ROLES))
    result={k:checks[k] for k in ("one_correct","both_correct","neither_correct",
                                  "false_admissions","false_vetoes","unnecessary_repairs")}
    result["pass"]=(result=={"one_correct":16,"both_correct":8,"neither_correct":8,
                            "false_admissions":0,"false_vetoes":0,"unnecessary_repairs":0})
    return result


def repair_gate(items,repairs):
    expected=[r for r in items if r["kind"]=="neither"]
    require(len(repairs)==8 and [x["id"] for x in repairs]==[r["id"] for r in expected],
            "synthetic_repair_coverage")
    positive=0
    unassessed=0
    nominated=0
    for r,x in zip(expected,repairs,strict=True):
        if x.get("result") is None:
            require(x.get("not_run")=="not_nominated","synthetic_repair_disposition")
            continue
        nominated+=1
        out=x["result"]["outcome"]
        if out["status"]!="admitted":
            continue
        require(out["selected_role"]=="repair","repair_gate_role")
        if norm(out["selected"]) in {norm(s) for s in r["repair_answers"]}:
            positive+=1
        else:
            # Outside a finite pre-authored positive set is NOT a semantic
            # failure. Stop automatic continuation for Central assessment.
            unassessed+=1
    return {"nominated":nominated,"not_nominated":8-nominated,
            "positively_verified":positive,"unassessed_admitted":unassessed,
            "unresolved":8-positive-unassessed,
            "automatic_continuation":nominated==8 and positive>=7 and unassessed==0,
            "central_assessment_required":unassessed>0}


def synthetic(items,system,resource,runtime,lifecycle,deadline,private,public):
    from nvidia_transcribe.translation_review import _standard_decisions
    records={"binary":[],"admission":[],"interpretation":[],"repairs":[]}
    # All targets/neighbor owners are unique within the session; swapped
    # alternatives use the same owner but a different declared logical stage.
    rows=[row for r in items for row in scenario(r)[0]]
    ids=[r["id"] for r in items]
    gate={}
    with owned_session(rows,ids,resource,runtime,lifecycle,deadline,private,public,96,records) as s:
        for r,swap in variants(items):
            rr,i,p=scenario(r,swap)
            uid=rr[i]["id"]
            stage="binary-swapped" if swap else "binary"
            reply=s.call(uid,stage,messages(system,comparison_payload(rr,i,p)),binary_schema(uid))
            decoded(reply)
            decision=_standard_decisions(reply,[uid])[uid]
            records["binary"].append({"id":uid,"swap":swap,"decision":decision})
        for r,swap in variants(items):
            rr,i,p=scenario(r,swap)
            decision,out=compare(s,rr,i,p,"admission-swapped" if swap else "admission")
            records["admission"].append({"id":r["id"],"swap":swap,"decision":decision,"outcome":out})
        for r in items:
            if r["kind"]!="one":
                continue
            rr,i,_=scenario(r)
            for full in (False,True):
                records["interpretation"].append({"id":r["id"],"full_context":full,
                                                  "result":interpretation(s,rr,i,full)})
        gate["decisions"]=synthetic_decision_gate(items,records["admission"])
        # The initial decision gate controls retained-media continuation,
        # not the opportunity to collect independently useful repair evidence.
        # Only the preregistered neither-adequate diagnostic cohort may enter
        # this tranche, and only an actual bound model nomination triggers it.
        # Never repair a positive-control pool or force a missed nomination.
        by_id={r["id"]:r for r in records["admission"] if not r["swap"]}
        for r in items:
            if r["kind"]!="neither":
                continue
            rr,i,p=scenario(r)
            a=by_id[r["id"]]
            if not a["outcome"]["repair_eligible"]:
                records["repairs"].append({"id":r["id"],"result":None,"not_run":"not_nominated"})
                continue
            result=repair(s,rr,i,p,a["decision"],a["outcome"])
            records["repairs"].append({"id":r["id"],"result":result})
        gate["repairs"]=repair_gate(items,records["repairs"])
    return gate


def natural(c,resource,runtime,lifecycle,deadline,private,public,repair_counter):
    records=[]
    rows=c["rows"]
    ids=[rows[i]["id"] for i in c["indices"]]
    with owned_session(rows,ids,resource,runtime,lifecycle,deadline,private,public,
                       len(ids)+2*BUDGET["natural_repairs"],records) as s:
        for p in c["prior_review"]:
            i=p["index"]
            decision,out=compare(s,rows,i,p["proposal"],"admission",distant=True)
            record={"index":i,"owner":rows[i]["id"],"decision":decision,"initial_outcome":out,
                    "repair":None,"outcome":out}
            records.append(record)
            if out["repair_eligible"]:
                if repair_counter[0]>=BUDGET["natural_repairs"]:
                    record["repair_deferred"]="campaign_repair_limit"
                    continue
                repair_counter[0]+=1
                result=repair(s,rows,i,p["proposal"],decision,out,distant=True)
                record["repair"]=result
                record["outcome"]=result["outcome"]


def media_diagnostic(path,c):
    """Optional exact Threads of Fate track check; no change to generation."""
    from nvidia_transcribe import embedded_source as es,embedded_text as et
    report={"status":"unavailable","generation_use":False,"tracks":[]}
    if path is None or not path.is_file():
        return report
    try:
        p=path.resolve(strict=True)
        before=et._identity(p)
        receipt,source=es.acquire(p,route="subtitle",stream=MEDIA_STREAM,audio=0,language="zh")
        if source["content_sha256"]!=MEDIA_SHA or receipt["sha256"]!=MEDIA_RECEIPT:
            return {**report,"status":"different_media_or_receipt"}
        current=es.build_editorial(receipt,source)["utterances"]
        rows=[{"id":r["id"],"start":r["source_start"],"end":r["source_end"],
               "source":r["source_text"]} for r in current]
        require(rows==[{k:r[k] for k in ("id","start","end","source")} for r in c["rows"]],
                "media_retained_owner_drift")
        tracks=es.inspect_tracks(p)
        zh=[t for t in tracks if t["language"]=="zh" and t["codec"] in ("ass","subrip")]
        report.update(status="retained_track_verified",media_sha256=MEDIA_SHA,
                      retained_receipt_sha256=receipt["sha256"],retained_stream=MEDIA_STREAM,
                      owners=len(rows),tracks=zh)
        alternatives=[t for t in zh if t["index"]==MEDIA_ALTERNATE_STREAM]
        if len(alternatives)==1:
            alt=MEDIA_ALTERNATE_STREAM
            try:
                ar,asource=es.acquire(p,route="subtitle",stream=alt,audio=0,language="zh")
                require(asource["content_sha256"]==MEDIA_SHA,"alternate_media_drift")
                arows=es.build_editorial(ar,asource)["utterances"]
                by_time={}
                for r in arows:
                    by_time.setdefault((r["source_start"],r["source_end"]),[]).append(r)
                paired=[]
                for i in c["indices"]:
                    row=rows[i]
                    hits=by_time.get((row["start"],row["end"]),[])
                    paired.append({"index":i,"owner":row["id"],"matches":[{"id":h["id"],
                                   "source":h["source_text"]} for h in hits]})
                report.update(status="both_tracks_verified",alternate_stream=alt,
                              alternate_receipt_sha256=ar["sha256"],alternate_owners=len(arows),
                              sampled_exact_interval_pairs=sum(len(x["matches"])==1 for x in paired),
                              paired=paired)
            except (ValueError,OSError,RuntimeError,KeyError,TypeError) as exc:
                report.update(alternate_status="not_admitted",alternate_error_type=type(exc).__name__)
        else:
            report["alternate_status"]="recorded_alternate_not_identified"
        require(et._identity(p)==before,"media_changed_during_diagnostic")
        report["media_identity_unchanged"]=True
        return report
    except (ValueError,OSError,RuntimeError,KeyError,TypeError) as exc:
        return {**report,"status":"not_admitted","error_type":type(exc).__name__}


def original_diagnostic(path):
    """Authenticate only the recorded historical archive; never extract it."""
    result={"status":"unavailable","generation_use":False}
    if path is None or not path.is_file():
        return result
    if path.stat().st_size!=ORIGINAL_DIAGNOSTIC_BYTES or sha(path)!=ORIGINAL_DIAGNOSTIC_SHA:
        return {**result,"status":"different_archive"}
    try:
        with tarfile.open(path,"r:gz") as tar:
            members=tar.getmembers()
            names=[m.name for m in members]
            require(len(members)==ORIGINAL_DIAGNOSTIC_MEMBERS and len(set(names))==len(names)
                    and all(m.isfile() and not PurePosixPath(m.name).is_absolute()
                            and ".." not in PurePosixPath(m.name).parts
                            and m.size<=16*1024*1024 for m in members)
                    and sum(m.size for m in members)<=64*1024*1024,"original_archive_members")
            matched=0
            for m in members:
                h=hashlib.sha256(tar.extractfile(m).read()).hexdigest()
                matched+=int(h==ORIGINAL_DIAGNOSTIC_MANIFEST)
            require(matched==1,"original_manifest_identity")
        require(path.stat().st_size==ORIGINAL_DIAGNOSTIC_BYTES
                and sha(path)==ORIGINAL_DIAGNOSTIC_SHA,"original_archive_changed")
        return {"status":"verified_byte_identical","generation_use":False,
                "bytes":ORIGINAL_DIAGNOSTIC_BYTES,"sha256":ORIGINAL_DIAGNOSTIC_SHA,
                "manifest_sha256":ORIGINAL_DIAGNOSTIC_MANIFEST,"members":len(members),
                "separate_private_attachment":True}
    except (ValueError,OSError,RuntimeError,tarfile.TarError) as exc:
        return {**result,"status":"not_admitted","error_type":type(exc).__name__}


def prepare(args):
    source=identity(args.head)
    root=args.root
    cq.prior.admit_root(root)
    require(not any(root.iterdir()),"nonfresh_campaign")
    (root/"public").mkdir(mode=0o700)
    (root/"private").mkdir(mode=0o700)
    cases,system=retained(args.baseline)
    items=controls()
    media=media_diagnostic(args.media,cases["retained-family-03"])
    require(media.get("status")!="not_admitted" or not media.get("media_sha256"),
            "media_integrity")
    diagnostic=original_diagnostic(args.diagnostic_archive)
    plan={"source":source,"baseline_sha256":rf.ARCHIVE_SHA,"binary_system":system,
          "cases":cases,"controls":items,"media":media,"original_diagnostic":diagnostic}
    private,public=root/"private",root/"public"
    write(private/"plan.json",plan)
    # No host filenames, track titles, source rows or paired dialogue in public.
    safe_media={k:v for k,v in media.items() if k not in {"tracks","paired"}}
    safe_media["track_inventory"]=[{k:t[k] for k in ("index","codec","language")}
                                   for t in media["tracks"]]
    write(public/"media.json",safe_media)
    write(public/"original-diagnostic.json",diagnostic)
    write(public/"freeze.json",{"source":source,"baseline_sha256":rf.ARCHIVE_SHA,
          "baseline_manifest_sha256":rf.MANIFEST_SHA,"baseline_plan_sha256":rf.PLAN_SHA,
          "controls_sha256":sha(HERE/"candidate-controls.json"),
          "private_plan_sha256":sha(private/"plan.json"),"binary_system_sha256":BINARY_SYSTEM_SHA,
          "synthetic_scenarios":len(items),"synthetic_configurations":len(variants(items)),
          "case_populations":{k:v["indices"] for k,v in cases.items()},
          "retained_anchor_commitments":{k:{"sha256":digest(v["anchors"]),
              "nonempty_targets":sum(bool(a) for a in v["anchors"].values()),
              "anchors":sum(len(a) for a in v["anchors"].values())} for k,v in cases.items()},
          "media_diagnostic_sha256":digest(media),
          "original_diagnostic_sha256":digest(diagnostic),"budget":BUDGET})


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
            and frozen["controls_sha256"]==sha(HERE/"candidate-controls.json"),"freeze_drift")
    plan=read(private/"plan.json")
    cases,system=retained(args.baseline)
    items=controls()
    require(plan=={"source":source,"baseline_sha256":rf.ARCHIVE_SHA,"binary_system":system,
                   "cases":cases,"controls":items,"media":plan["media"],
                   "original_diagnostic":plan["original_diagnostic"]}
            and frozen["media_diagnostic_sha256"]==digest(plan["media"])
            and frozen["original_diagnostic_sha256"]==digest(plan["original_diagnostic"])
            and frozen["case_populations"]=={k:v["indices"] for k,v in cases.items()}
            and all(frozen["retained_anchor_commitments"][k]["sha256"]==digest(v["anchors"])
                    for k,v in cases.items()),"plan_drift")
    require(2*len(variants(items))+16+2*BUDGET["synthetic_repairs"]==96
            and sum(len(c["indices"]) for c in cases.values())==60
            and 96+60+2*BUDGET["natural_repairs"]==BUDGET["review_requests"]
            and BUDGET["review_context"]==BUDGET["review_requests"]*262144
            and BUDGET["review_output"]==BUDGET["review_requests"]*cq.CAP
            and cq.MAX_WIRE_BYTES==BUDGET["review_wire_bytes"]
            and all(cq.BUDGET[k]==BUDGET[k] for k in
                    ("review_session_seconds","review_timeout_seconds","lease_seconds","cleanup_seconds")),
            "budget_guard_equivalence")
    review=load_model_resources().resolve("translation_review",require_local_paths=True)
    require(review.adapter=="ninfer_qwen4" and review.fingerprint()==rf.REVIEW_FINGERPRINT,
            "prior_review_resource_drift")
    runtime=Qwen4Snapshot.observe(review).identity
    require(runtime==rf.REVIEW_IDENTITY,"prior_review_runtime_drift")
    lifecycle=ModelLifecycle()
    require(not lifecycle.selected_journal.exists(),"preexisting_journal")
    # Exclusive intent written before any native operation. Never replay.
    write(public/"campaign-intent.json",{"source":source,"approval":APPROVAL,"budget":BUDGET,
          "state":"started","review_fingerprint":review.fingerprint(),"review_runtime_identity":runtime})
    start=time.monotonic()
    deadline=start+BUDGET["admission_seconds"]
    state="FAILED_OR_PARTIAL"
    repair_counter=[0]
    try:
        (private/"C").mkdir(mode=0o700)
        (public/"C").mkdir(mode=0o700)
        gate=synthetic(items,system,review,runtime,lifecycle,deadline,
                       private/"C/synthetic",public/"C/synthetic")
        write(public/"synthetic-gate.json",gate)
        if gate["decisions"]["pass"] and gate["repairs"]["automatic_continuation"]:
            for case in cq.CASES:
                natural(cases[case],review,runtime,lifecycle,deadline,
                        private/"C"/case,public/"C"/case,repair_counter)
            state="CENTRAL_ASSESSMENT_REQUIRED"
        elif gate["decisions"]["pass"] and gate["repairs"]["central_assessment_required"]:
            state="SYNTHETIC_CENTRAL_ASSESSMENT_REQUIRED"
        else:
            state="SYNTHETIC_SCREEN_NONPASS"
        require(not lifecycle.selected_journal.exists(),"final_release")
    finally:
        write(public/"terminal.json",{"source":source,"state":state,
              "elapsed_s":time.monotonic()-start,"natural_repair_nominations":repair_counter[0],
              "selected_journal_absent":not lifecycle.selected_journal.exists(),
              "production_activated":False,"semantic_status":"CENTRAL_ASSESSMENT_REQUIRED"})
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
        if action=="prepare":
            p.add_argument("--media",type=Path)
            p.add_argument("--diagnostic-archive",type=Path)
        else:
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
                schema="nemovox-113-candidate-packet/v1")


if __name__=="__main__":
    main()

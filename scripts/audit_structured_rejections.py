"""Offline original-response audit for the completed #67 cross-stack campaign.

Run this script using the immutable evaluated source on PYTHONPATH. Never
reconstruct, edit, replay or admit a rejected original response. Export only
fixed codes, authenticated owner IDs, field names, counts and byte digests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from scripts import novel_comparison as novel
from scripts import ninfer_structured_control as ninfer
from nvidia_transcribe import review_execution as review

EVALUATED = "3c84429e945e4ffc213d92c7a695e7c537abf3e0"
EVALUATED_TREE = "ad935e5df12a9db3679da63b4ea0841ddb5f2ef4"
PLAN_SHA = "33942b78dca59996c0f09925a6ea0ab13ee474e6c7c27206962e985821704ff1"
FILES = ("native-terminal.json","normalized-response.json","planned-input.json",
         "request.http.json","response.http.json")
# Exact original file identities from the authenticated private handback.
SPECS = (
    ("basalt",2,"ja","complete",(
        "6a63a62ecb341ead010baf32d45205766ef1a29acbe888379df8463752f4039d",
        "b043f11f7bd1686a873527bb4074682d6e0231d4d3d3a5e46f34c41b8fce776b",
        "ab1062c22c3f7bae69e67e249e663dd6a80c431cdf956a083967ce7e771defaa",
        "10afc3d2308b9b978df7d897fb14688114c2a8147b9e9a17e717bb36ed3461cc",
        "b0ba9caca135fed3edc50504431deecb82e036b547363a73816a7534967d4ddc")),
    ("basalt",3,"zh","invalid_terminal",(
        "d9e56f00ce5e45ffc3aa1333c6ba8d3b1ea8097fd15f991d539cc44e320450f3",
        "6f58105ff8c71b793931e5aa267ff608dd9e8bcfdf937fd4b8a992dc5060ced2",
        "501f001389e0c50496c58d4b521ace3cf9d51da2266a897eff45f730a98ca411",
        "1797757c79d3fca04a639f36b1de3d4d31ae4ec80c616d3de35d7064fdbce51e",
        "f2f74896effc371ffd9462284c64ecdbf0bf1a0700ace9b78eac48e0e66ba8d7")),
    ("ninfer",2,"zh","invalid_terminal",(
        "d50dd1e54064399af800e0f2ad3b2c9fef638bfd20684a3333fe4111edc6a24e",
        "dafb9a86dbfbef996d082f76e7f809585c540984952057e5fbdeadcaf50b890f",
        "b4599b5dc745e762fce7ebf44e799d9bc289fed8836c3bcff89cdd849c861860",
        "f1d4d722084c47497aedaa70a70624262927f51d37569645fe8c834387a50d90",
        "10c55747223bc8c42c426e254caa2d580e751bcb0e95576b13a810b4cf34aa89")),
    ("ninfer",3,"ja","invalid_terminal",(
        "c1d215fb8babf0ff0d112b4e77021e7988713cfc500a5a25a797bf5d3f76bcd7",
        "63768e6ed05fe3025bdd4f5bf089b2b15b51878b4c42a3b217cd9968307ca753",
        "441f1f736db9fa15d66e0f76682720a13b4ef1786c33f2a091c5da00d42a9429",
        "edb85f6b76cba419de03cd0d2fb8b953745377d948b437e0009106e73d0e27b6",
        "642027178f7e3278552fe0e18fc576c3b66c6b74527093f49669c3c8b2bd2e32")),
)
SAFE_ERRORS = {
    "Structured response schema mismatch": "structured_schema_mismatch",
    "Incomplete structured comparison": "incomplete_structured_comparison",
    "Invalid structured envelope": "invalid_structured_envelope",
    "Invalid structured keys": "invalid_structured_keys",
    "Invalid structured decision": "invalid_structured_decision",
    "Invalid structured finding": "invalid_structured_finding",
    "invalid_keyed_comparison_value": "invalid_keyed_comparison_value",
    "invalid_keyed_comparison_findings": "invalid_keyed_comparison_findings",
    "invalid_keyed_comparison_finding": "invalid_keyed_comparison_finding",
    "duplicate_keyed_comparison_criterion": "duplicate_keyed_comparison_criterion",
    "incomplete_keyed_comparison": "incomplete_keyed_comparison",
    "invalid_keyed_comparison_envelope": "invalid_keyed_comparison_envelope",
    "invalid_keyed_comparison_ids": "invalid_keyed_comparison_ids",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_exact(path, expected):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing original regular file")
    data = path.read_bytes()
    if sha(data) != expected:
        raise ValueError("Original artifact digest mismatch")
    return data


def safe_error(exc):
    if isinstance(exc, json.JSONDecodeError):
        return "invalid_json"
    if isinstance(exc, ValueError):
        msg = str(exc)
        if msg.startswith("duplicate_json_key:"):
            return "duplicate_json_key"
        return SAFE_ERRORS.get(msg, "unclassified_value_error")
    return "unclassified_" + type(exc).__name__


def text_errors(value):
    if not isinstance(value, str):
        return ["not_string"]
    result = []
    if not value.strip():
        result.append("blank_text")
    if len(value) > review.MAX_FINDING_TEXT:
        result.append("text_too_long")
    return result


def detail_violations(response, aliases):
    """Explain additional predicates, without replacing the original decoder.

    Only trusted expected owner IDs/field names and numeric locations leave
    this function. Never emit an unexpected generated key or value.
    """
    issues = []
    def add(code, alias=None, index=None, field=None, **counts):
        # The actual frozen D schema has no nonblank/maximum-text,
        # cross-field type/dimension, or normalized-criterion uniqueness rule.
        # Do not imply that every listed schema keyword was enforced natively.
        boundary=("application_only" if code in (
            "blank_text","text_too_long","dimension_type_mismatch",
            "duplicate_keyed_comparison_criterion") else
            "json_parse" if code in ("invalid_json","duplicate_json_key") else
            "terminal" if code=="incomplete_structured_comparison" else
            "wire_schema_or_shape")
        item = {"code":code, "boundary":boundary, **counts}
        if alias in aliases:
            item.update(alias=alias, owner=aliases[alias])
        if index is not None:
            item["finding_index"] = index
        if field is not None:
            item["field"] = field
        issues.append(item)

    choices = response.get("choices")
    if not isinstance(choices,list) or len(choices)!=1 or choices[0].get("finish_reason")!="stop":
        add("incomplete_structured_comparison")
        return issues
    try:
        parsed = novel.read_json(choices[0]["message"]["content"])
    except (ValueError,TypeError,KeyError,IndexError) as exc:
        add(safe_error(exc))
        return issues
    if not isinstance(parsed,dict) or set(parsed)!={"decisions"}:
        add("invalid_structured_envelope")
        return issues
    values = parsed["decisions"]
    if not isinstance(values,dict):
        add("decisions_not_object")
        return issues
    if set(values)!=set(aliases):
        add("invalid_structured_keys",missing_count=len(set(aliases)-set(values)),
            unexpected_count=len(set(values)-set(aliases)))
    fields={"dimension","criterion","source_basis","original","proposal",*novel.EXTRA}
    enums={"dimension":review.FINDING_DIMENSIONS,"criterion_type":novel.KINDS,
           "materiality":novel.MATERIALITY,"original":review.FINDING_STATUSES,
           "proposal":review.FINDING_STATUSES}
    for alias,owner in aliases.items():
        if alias not in values:
            continue
        item=values[alias]
        if not isinstance(item,dict) or set(item)!={"findings","reason"}:
            add("invalid_structured_decision",alias)
            continue
        for err in text_errors(item["reason"]):
            add(err,alias,field="reason")
        fs=item["findings"]
        if not isinstance(fs,list):
            add("findings_not_array",alias)
            continue
        if not 1<=len(fs)<=review.MAX_FINDINGS:
            add("finding_count_out_of_range",alias,count=len(fs))
        seen=set()
        for i,f in enumerate(fs):
            if not isinstance(f,dict):
                add("finding_not_object",alias,i)
                continue
            for field in sorted(fields-set(f)):
                add("missing_field",alias,i,field)
            if set(f)-fields:
                add("unexpected_field",alias,i,count=len(set(f)-fields))
            for field,allowed in enums.items():
                if field in f and f[field] not in allowed:
                    add("invalid_enum",alias,i,field)
            if (f.get("criterion_type") in novel.KINDS and f.get("dimension") in review.FINDING_DIMENSIONS
                    and (f["criterion_type"]=="readability")!=(f["dimension"]=="readability")):
                add("dimension_type_mismatch",alias,i)
            for field in ("criterion","source_basis","original_basis","proposal_basis"):
                if field in f:
                    for err in text_errors(f[field]):
                        add(err,alias,i,field)
            criterion=f.get("criterion")
            if isinstance(criterion,str):
                key=" ".join(criterion.casefold().split())
                if key in seen:
                    add("duplicate_keyed_comparison_criterion",alias,i,"criterion")
                seen.add(key)
    return issues


def inspect_response(response, aliases, schema):
    try:
        novel.decode_structured(response,aliases,schema)
    except (ValueError,TypeError,KeyError,IndexError) as exc:
        state, first = "invalid_terminal", safe_error(exc)
    else:
        state, first = "complete", None
    details=detail_violations(response,aliases)
    if (state=="complete" and details) or (state=="invalid_terminal" and
            (not details or first.startswith("unclassified") or first=="structured_schema_mismatch")):
        coverage="disagreement_or_unclassified"
    else:
        coverage="explained" if details else "positive_control"
    return {"original_decoder_state":state,"first_rejection_code":first,
            "violations":details,"detail_coverage":coverage}


def git(root,*args):
    return subprocess.check_output(["git","-C",str(root),*args],text=True).strip()


def run(root, historical, output):
    historical=Path(historical).resolve(strict=True)
    if git(historical,"rev-parse","HEAD")!=EVALUATED or git(historical,"rev-parse","HEAD^{tree}")!=EVALUATED_TREE:
        raise ValueError("Wrong original evaluated checkout")
    subprocess.run(["git","-C",str(historical),"diff","--quiet","HEAD","--"],check=True)
    for module in (novel,ninfer,review):
        if not Path(module.__file__).resolve().is_relative_to(historical):
            raise ValueError("Wrong original decoder import")
    root=Path(root).resolve(strict=True)
    plan=novel.read_json(read_exact(root/"basalt-preflight"/"execution-plan.json",PLAN_SHA))
    tasks={"basalt":plan["schedule"],"ninfer":ninfer.tasks_from_plan(plan)}
    records=[]
    for stack,seq,lang,expected,identities in SPECS:
        dest=root/stack/f"attempt-{seq:02d}"
        data={f:read_exact(dest/f,identity) for f,identity in zip(FILES,identities,strict=True)}
        task=novel.read_json(data["planned-input.json"])
        if task!=tasks[stack][seq-1] or task["language"]!=lang or task["arm"]!="D":
            raise ValueError("Original planned input mismatch")
        raw=novel.read_json(data["response.http.json"])
        reply=novel.read_json(data["normalized-response.json"])
        att=reply["_client_request_diagnostics"]["completion_attempts"]
        if len(att)!=1 or att[0]["stop_reason"]!="end_turn" or raw["id"]!=att[0]["response_id"]:
            raise ValueError("Original terminal identity mismatch")
        terminal=novel.read_json(data["native-terminal.json"])
        terminal=terminal["receipt"] if stack=="basalt" else terminal
        if terminal["request_sha256"]!=identities[3] or terminal["response_sha256"]!=identities[4] or terminal["response_id"]!=raw["id"]:
            raise ValueError("Original native terminal digest mismatch")
        if raw["stop_reason"]!="end_turn" or reply["choices"][0]["message"]["content"]!="".join(
                b["text"] for b in raw["content"] if b["type"]=="text"):
            raise ValueError("Original response text projection mismatch")
        base=next(t["input"]["schema"] for t in tasks[stack] if t["language"]==lang and t["arm"]=="B")
        if task["input"]["schema"]!=novel.structured_schema(base):
            raise ValueError("Original D schema mismatch")
        aliases,_,members=review.comparison_ownership(novel.read_json(task["input"]["messages"][-1]["content"]),base)
        result=inspect_response(reply,aliases,task["input"]["schema"])
        if result["original_decoder_state"]!=expected:
            raise ValueError("Original decoder disposition did not reproduce")
        records.append({"stack":stack,"sequence":seq,"language":lang,"arm":"D","owner_count":len(members),
                        "original_artifact_sha256":dict(zip(FILES,identities,strict=True)),**result})
    output=Path(output).absolute()
    parent=output.parent.resolve(strict=True)
    if any((p/".git").exists() for p in (parent,*parent.parents)):
        raise ValueError("Private output must be outside Git")
    # Fixed allowlisted report; not a copy of any raw source/response.
    report={"schema":"nemovox-structured-rejection-audit/v1","evaluated_source":EVALUATED,
            "evaluated_tree":EVALUATED_TREE,"plan_sha256":PLAN_SHA,"records":records,
            "model_calls":0,"historical_decisions_changed":False}
    fd=os.open(output,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,"w",encoding="utf-8") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    return 0 if all(r["detail_coverage"]!="disagreement_or_unclassified" for r in records) else 1


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--original-root",required=True)
    p.add_argument("--evaluated-root",required=True)
    p.add_argument("--output",required=True)
    args=p.parse_args()
    raise SystemExit(run(args.original_root,args.evaluated_root,args.output))

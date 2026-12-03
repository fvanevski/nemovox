"""Issue 56: fixed-owner contextual comparison, diagnostic only.

All anchor assessments are Central-authored pre-inference design metadata,
not model-visible scores or production confidence authority.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path

from scripts.evaluate_issue56_inventory import decode, inventory, read_archive, require, sha
from scripts.evaluate_issue56_contrast import (
    ARCHIVE, CONFIG, CONTRAST, call, encoded, git, payload, put, request,
)
from scripts.evaluate_issue56_information import comparison_for, proposal_parser, RESOURCE
from nvidia_transcribe import review_execution as execution
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client

BASE = "9a0c7e4c1fcb5b663af7d89379eec65a2cde52bc"
INFORMATION = "fdb089b959a8fdf4b51351f3c1ad32e24fe9e2154992164cf6775f84f2ffa864"
INFORMATION_PLAN = "5ff02c4e96c659f2c550bf3b0ba060c9c8c4d8ea95cdf8bad18c8304ff47b70b"
# Ordinals are authenticated by exact archive SHA and target member IDs.
# reliable_applicable = source-text-screened reliable for the relevant
# contextual constraint, not verified acoustic truth or calibrated probability.
# Other cues remain fallible fixed primary English. No ratings enter prompts.
# Bounds are inclusive recording occurrence ordinals, not timestamps.
SPECS = (
    {"id":"atomic", "batch":"A-01", "key":"d05", "target":[7,8],
     "bounds":[6,10], "anchors":[6,9], "stratum":"adequate_atomic_control",
     "basis":"explicit preceding evaluation and following acknowledgment support complete allocation"},
    {"id":"crying", "batch":"B-01", "key":"d09", "target":[11],
     "bounds":[8,14], "anchors":[8,13], "shifted":[9,14],
     "stratum":"discourse_referent_misleading_neighbor",
     "basis":"dating context and reaction to apology constrain omitted participant; intervening primary lexical/participant errors"},
    {"id":"trust", "batch":"B-02", "key":"d04", "target":[18],
     "bounds":[16,20], "anchors":[17,20], "stratum":"personal_vs_generic",
     "basis":"advice about trusted people and family-related internal response; following relation is indirect"},
    {"id":"departure", "batch":"B-03", "key":"d04", "target":[27],
     "bounds":[24,30], "anchors":[25,29], "shifted":[24,28],
     "stratum":"pragmatic_departure",
     "basis":"age challenge and defensive reply constrain attempted exit; intervening primary misreads rebuff"},
    {"id":"rebuff", "batch":"B-03", "key":"d05", "target":[28],
     "bounds":[24,30], "anchors":[25,29], "stratum":"pragmatic_rebuff",
     "basis":"age challenge and defensive reply constrain conversational force"},
    {"id":"retort", "batch":"C-03", "key":"d05", "target":[28],
     "bounds":[26,30], "anchors":[26], "stratum":"one_sided_misleading_neighbors",
     "basis":"preceding description constrains retort; adjacent translations are misleading; later reliable transition is not applicable"},
    {"id":"meteor", "batch":"C-03", "key":"d10", "target":[34],
     "bounds":[32,35], "anchors":[32,35], "stratum":"adequate_selection_control",
     "basis":"explicit meteor and visibility context constrain referent; preceding generic celebration less discriminating"},
    {"id":"referent", "batch":"C-04", "key":"d09", "target":[47],
     "bounds":[44,48], "anchors":[45,48], "stratum":"adequate_referent_control",
     "basis":"travel timescale and following explicit female reference; intervening primary humor interpretation misleading",
     "information_arm":"target_isolated"},
    {"id":"uncertain", "batch":"C-02", "key":"d09", "target":[21],
     "bounds":[19,23], "anchors":[], "stratum":"genuine_source_uncertainty",
     "basis":"surrounding dialogue reliable in parts but does not discriminate anomalous target wording"},
)
ARM_ORDER = ("direct", "immediate", "adaptive", "shifted")
GUIDANCE = (
    "The two contextualized passages differ only in the owned target allocation. "
    "Surrounding English is identical, provisional and read-only, not source truth. "
    "Use the aligned source and applicable evidence; do not change a target to "
    "compensate for inaccurate surrounding English. Return only the existing "
    "decision key, choosing its exact original or proposal allocation."
)


def uid(n):
    return f"event-{n:05d}"


def with_payload(req, data):
    result = deepcopy(req)
    result["messages"][1]["content"] = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return result


def select_owner(req, key):
    """Single-owner diagnostic projection of existing keyed comparison.
    
    Keep all source/primary/proposal rows and advisory fields; demote other
    decision blocks to individual context-only rows. No new ownership.
    This is not a replay of the full historical batch.
    """
    data = payload(req)
    aliases, rows, owners = execution.comparison_ownership(data, req["schema"])
    require(key in aliases, "unknown historical owner")
    owner = aliases[key]
    selected_aliases, schema = execution.keyed_schema([owner])
    blocks = []
    for block in data["ordered_passage"]:
        if block.get("context_only"):
            blocks.append(block)
        elif block["key"] == key:
            blocks.append({**block, "key":"d01"})
        else:
            blocks.extend({"context_only":True, "row":r} for r in block["constituents"])
    data["ordered_passage"] = blocks
    out = with_payload(req, data)
    out["schema"] = schema
    actual_aliases, actual_rows, actual_owners = execution.comparison_ownership(data, schema)
    require(actual_aliases == selected_aliases and actual_rows == rows
            and actual_owners == {owner:owners[owner]}, "owner/source projection mismatch")
    return out, owner, owners[owner]


def windows(spec, n):
    target = spec["target"]
    lo, hi = spec["bounds"]
    require(target == list(range(target[0], target[-1]+1))
            and 0 <= lo < target[0] <= target[-1] < hi < n
            and target[0]-lo <= 5 and hi-target[-1] <= 5, "bad bounded target")
    anchors = spec["anchors"]
    require(len(anchors) == len(set(anchors)) and all(
        lo <= x <= hi and x not in target for x in anchors), "bad anchor annotation")
    left = next((i for i in range(target[0]-1, lo-1, -1) if i in anchors), None)
    right = next((i for i in range(target[-1]+1, hi+1) if i in anchors), None)
    immediate = [target[0]-1, target[-1]+1]
    adaptive = [left if left is not None else lo, right if right is not None else hi]
    out = {"immediate":immediate, "adaptive":adaptive,
           "left_anchor":left, "right_anchor":right,
           "anchor_status":"both" if left is not None and right is not None else
                           "one_sided" if left is not None or right is not None else "none"}
    if "shifted" in spec:
        s, e = spec["shifted"]
        require(lo <= s < target[0] <= target[-1] < e <= hi
                and e-s == adaptive[1]-adaptive[0] and [s,e] != adaptive,
                "invalid equal-cue-count shifted control")
        out["shifted"] = [s,e]
    return out


def context_rows(req):
    ctx = payload(req)["recording_context"]
    require(ctx["coverage"] == "complete"
            and ctx["columns"] == ["id","speaker","start","end","source","provisional_english"]
            and len(ctx["dialogue"]) == ctx["total_occurrences"] == ctx["included_occurrences"],
            "need complete frozen bilingual context")
    rows = ctx["dialogue"]
    require(all(len(r)==6 and r[0]==uid(i) and isinstance(r[4],str) and isinstance(r[5],str)
                and r[4].strip() and r[5].strip() for i,r in enumerate(rows)),
            "unexpected context ordering or empty text")
    return rows


def contextualize(req, members, bounds):
    """Duplicate only matched, exact fixed English windows. No new source."""
    data = payload(req)
    aliases, rows, owners = execution.comparison_ownership(data, req["schema"])
    require(len(aliases)==1 and list(owners.values()) == [members], "wrong target owner")
    full = context_rows(req)
    owned = {r["utterance_id"]:r for r in rows if r["utterance_id"] in members}
    lo, hi = bounds
    require(0 <= lo <= hi < len(full) and set(members) <= {r[0] for r in full[lo:hi+1]},
            "window excludes target")
    source, original, proposal = [], [], []
    for ident,speaker,start,end,src,primary in full[lo:hi+1]:
        is_target = ident in owned
        row = owned.get(ident)
        if is_target:
            require(row["source_text"] == src and row["machine_translation"] == primary,
                    "owned source/primary mismatch")
        source.append({"id":ident,"speaker":speaker,"interval":[start,end],"source":src})
        base = {"id":ident,"speaker":speaker,"target":is_target}
        original.append({**base,"english":primary})
        proposal.append({**base,"english":row["proposed_translation"] if is_target else primary})
    require([r["id"] for r in original if r["target"]] == members
            and all(a==b for a,b in zip(original,proposal) if not a["target"]),
            "padding or target ownership changed")
    require("read_only_contextualized_alternatives" not in data, "duplicate projection")
    data["read_only_contextualized_alternatives"] = {
        "usage":GUIDANCE,"decision_key":"d01","target_ids":members,
        "source_passage":source,"original_passage":original,"proposal_passage":proposal,
    }
    out = with_payload(req,data)
    # System text and exact existing schema remain identical. No score,
    # anchor annotation, answer key or externally translated padding.
    return out


def authenticated_receipt(files, name, req, parser):
    rec = decode(files[name])
    marker = decode(files[name.removesuffix(".json")+".started.json"])
    identity = sha(encoded(req))
    require(marker == {"request_sha256":identity,"request":req}
            and rec["request_sha256"]==identity and rec["request"]==req
            and rec["status"]=="decoded"
            and parser(rec["response"])==rec["decoded"], "historical receipt mismatch")
    return rec


def source_batches(a_files):
    result = {}
    for case in "ABC":
        p = f"inventory/{case}/"
        cp = decode(a_files[p+"checkpoint.original.json"])
        contract = decode(a_files[p+"selected.original.json"])
        inventory(contract,cp)
        for i,(base,wrapped) in enumerate(cp["records"].items(),1):
            rec = wrapped["record"]
            require(digest(rec)==wrapped["sha256"],"record digest")
            matches = [(k,r) for k,r in rec["requests"].items() if r["stage"]=="comparison"]
            require(len(matches)==1,"unexpected comparison count")
            ident, raw = matches[0]
            require(digest(raw)==ident,"request digest")
            result[f"{case}-{i:02d}"] = (request(raw), ident)
    return result


def build_plan(a_path, info_path, head):
    af = read_archive(a_path,ARCHIVE)
    inf = read_archive(info_path,INFORMATION)
    require(sha(inf["run/plan.private.json"])==INFORMATION_PLAN,"information plan mismatch")
    ip = decode(inf["run/plan.private.json"])
    old = source_batches(af)
    cases = []
    for spec in SPECS:
        full, historical_id = old[spec["batch"]]
        origin = {"archive":"A","request_sha256":historical_id}
        if "information_arm" in spec:
            batch, = [b for b in ip["batches"] if b["id"]==spec["batch"]]
            require(batch["comparison"]==full and batch["comparison_id"]==historical_id,
                    "information baseline mismatch")
            # Reconstruct exact previously generated alternative from actual
            # retained response and the prior Central-authored projection.
            from scripts.evaluate_issue56_information import natural_arms
            arm = spec["information_arm"]
            p = natural_arms(batch)[arm]
            prefix = "run/"+batch["id"]+"/"+arm
            proposal = authenticated_receipt(inf,prefix+"-proposal.json",p,
                lambda r:proposal_parser(r,batch,p))
            full, aliases = comparison_for(batch,proposal["decoded"],arm)
            rec = authenticated_receipt(inf,prefix+"-comparison.json",full,
                lambda r:execution.keyed_decisions(r,aliases))
            origin = {"archive":"information","request_sha256":rec["request_sha256"],
                      "historical_comparison_sha256":historical_id}
        require(CONTRAST not in full["messages"][0]["content"]
                and execution.CHOICE_BINDING in full["messages"][0]["content"]
                and full["budget"]==1024,"not accepted v24 comparison")
        direct, owner, members = select_owner(full,spec["key"])
        require(members == [uid(i) for i in spec["target"]],"unexpected target identity")
        rows = context_rows(direct)
        w = windows(spec,len(rows))
        immediate = contextualize(direct,members,w["immediate"])
        adaptive = contextualize(direct,members,w["adaptive"])
        arms = {"direct":direct,"immediate":immediate}
        alias = None
        if adaptive == immediate:
            alias = "immediate" # identical request is not independent evidence
        else:
            arms["adaptive"] = adaptive
        if "shifted" in w:
            arms["shifted"] = contextualize(direct,members,w["shifted"])
        # Store all source/padding and annotations privately; only the request
        # projection is sent. Direct/immediate/adaptive share underlying data.
        cases.append({"id":spec["id"],"spec":spec,"origin":origin,
                      "owner":owner,"members":members,"window_policy":w,
                      "adaptive_alias":alias,"arms":arms})
    count = sum(len(c["arms"]) for c in cases)
    require(len(cases)==9 and count==28,"unexpected frozen campaign coverage")
    return {"schema":"issue56-contextual-v1","head":head,"baseline":BASE,
            "archive_a":ARCHIVE,"archive_information":INFORMATION,
            "information_plan":INFORMATION_PLAN,"cases":cases,"call_ceiling":count}


def execute(client,root,plan):
    for i,c in enumerate(plan["cases"]):
        folder=root/c["id"]
        folder.mkdir(exist_ok=True,mode=0o700)
        arms=list(c["arms"].items())
        # Rotate order to avoid always running longest window last.
        offset=i%len(arms)
        arms=arms[offset:]+arms[:offset]
        for arm,req in arms:
            aliases,_,_=execution.comparison_ownership(payload(req),req["schema"])
            call(client,folder,arm,req,lambda r,a=aliases:execution.keyed_decisions(r,a))


def summarize(root,plan,dest):
    results, worksheet, mapping, totals = [], [], {}, {}
    expected=set()
    for case in plan["cases"]:
        direct=case["arms"]["direct"]
        _,rows,_=execution.comparison_ownership(payload(direct),direct["schema"])
        targets=[r for r in rows if r["utterance_id"] in case["members"]]
        variants={"original":[r["machine_translation"] for r in targets],
                  "proposal":[r["proposed_translation"] for r in targets]}
        unique=sorted({tuple(v) for v in variants.values()},
                      key=lambda v:sha(encoded([case["id"],v])))
        options={f"option_{i+1}":list(v) for i,v in enumerate(unique)}
        mapping[case["id"]]={k:next(n for n,v in options.items() if v==texts)
                             for k,texts in variants.items()}
        worksheet.append({"case":case["id"],"members":case["members"],
                          "target_source":[r["source_text"] for r in targets],
                          "context":context_rows(direct),
                          "windows":case["window_policy"],"options":options})
        case_results={}
        for arm in ARM_ORDER:
            path=root/case["id"]/(arm+".json")
            marker=root/case["id"]/(arm+".started.json")
            expected.update((path,marker))
            req=case["arms"].get(arm)
            stat=totals.setdefault(arm,{"statuses":{},"elapsed_s":0.,"attempted":0,
                                       "native_attempts":0,"usage":{},"missing":{}})
            decoded=None
            if req is None:
                require(not path.exists() and not marker.exists(),"unexpected ineligible receipt")
                status=("identical_immediate_alias" if arm=="adaptive" and case["adaptive_alias"]
                        else "not_eligible")
            else:
                identity=sha(encoded(req))
                if marker.exists():
                    require(decode(marker.read_bytes())=={"request_sha256":identity,"request":req},
                            "started marker mismatch")
                    stat["attempted"]+=1
                if path.exists():
                    rec=decode(path.read_bytes())
                    require(marker.exists() and rec["request_sha256"]==identity
                            and rec["request"]==req,"receipt identity mismatch")
                    status=rec["status"]
                    require(status in ("decoded","invalid_response","transport_or_lifecycle_failure"),
                            "unknown receipt status")
                    if status=="decoded":
                        aliases,_,_=execution.comparison_ownership(payload(req),req["schema"])
                        decoded=execution.keyed_decisions(rec["response"],aliases)
                        require(decoded==rec["decoded"],"decoded mismatch")
                    stat["elapsed_s"]+=rec["elapsed_s"]
                    for attempt in rec.get("response",{}).get(
                            "_client_request_diagnostics",{}).get("completion_attempts",[]):
                        stat["native_attempts"]+=1
                        usage=attempt.get("usage") or {}
                        fields={k:usage.get(k) for k in ("input_tokens","cache_read_input_tokens",
                                    "cache_creation_input_tokens","output_tokens")}
                        fields["thinking_tokens"]=(usage.get("output_tokens_details") or {}).get("thinking_tokens")
                        for k,v in fields.items():
                            bucket="usage" if type(v) is int and v>=0 else "missing"
                            stat[bucket][k]=stat[bucket].get(k,0)+(v if bucket=="usage" else 1)
                else:
                    status="ambiguous_started" if marker.exists() else "not_run"
            stat["statuses"][status]=stat["statuses"].get(status,0)+1
            choice=decoded[case["owner"]]["choice"] if decoded is not None else None
            case_results[arm]={"status":status,"decoded":decoded,
                              "allocation":variants[choice] if choice else None,
                              "request_sha256":sha(encoded(req)) if req is not None else None}
        results.append({"case":case["id"],"owner":case["owner"],"members":case["members"],
                        "anchor_status":case["window_policy"]["anchor_status"],
                        "adaptive_alias":case["adaptive_alias"],"arms":case_results})
    actual={p for c in plan["cases"] for p in (root/c["id"]).glob("*.json")}
    require(actual<=expected,"unexpected receipt files")
    dest.mkdir(parents=True,exist_ok=False,mode=0o700)
    put(dest/"counts.json",{"cases":len(results),"call_ceiling":plan["call_ceiling"],
        "by_arm":totals,"attempted_markers":sum(t["attempted"] for t in totals.values()),
        "native_attempts_reported":sum(t["native_attempts"] for t in totals.values()),
        "semantic_disposition":"not_evaluated"})
    put(dest/"worksheet.private.json",worksheet)
    put(dest/"mapping.private.json",mapping)
    put(dest/"decisions.private.json",results)


def main():
    os.umask(0o077)
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=["prepare","run","summarize"])
    for name in ("archive-a","archive-information","output"):
        ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--expected-commit",required=True)
    ap.add_argument("--plan-sha256")
    ap.add_argument("--resources",type=Path)
    ap.add_argument("--summary-output",type=Path)
    args=ap.parse_args()
    root=Path(git("rev-parse","--show-toplevel")).resolve()
    require(git("rev-parse","HEAD")==args.expected_commit
            and not git("status","--porcelain","--untracked-files=no")
            and not args.output.resolve().is_relative_to(root),"wrong checkout/private output")
    plan=build_plan(args.archive_a,args.archive_information,args.expected_commit)
    data=encoded(plan)
    if args.mode=="prepare":
        args.output.mkdir(parents=True,exist_ok=False,mode=0o700)
        put(args.output/"plan.private.json",plan)
        print(json.dumps({"plan_sha256":sha(data),"cases":len(plan["cases"]),
            "call_ceiling":plan["call_ceiling"],
            "windows":{c["id"]:c["window_policy"] for c in plan["cases"]}}))
        return
    require(args.plan_sha256==sha(data) and (args.output/"plan.private.json").read_bytes()==data
            and args.output.is_dir() and not args.output.is_symlink()
            and args.output.stat().st_mode & 0o077==0,"unsealed/nonprivate plan")
    if args.mode=="summarize":
        require(args.summary_output is not None and
                not args.summary_output.resolve().is_relative_to(root),"private summary path")
        summarize(args.output,plan,args.summary_output)
        return
    require(args.resources is not None and sha(args.resources.read_bytes())==CONFIG,
            "resource config changed")
    resource=load_model_resources(args.resources).resolve("translation_review")
    require(resource.fingerprint()==RESOURCE and
            (resource.name,resource.adapter,resource.endpoint,resource.model)==
            ("text_local","openai_chat","http://127.0.0.1:8001/v1","chat"),"resource mismatch")
    manager=ModelLifecycle()
    service=manager.services.get(resource.name)
    require(service is not None and service.unit=="nemovox-text-review.service"
            and service.stop_after_stage and manager.inspect(resource)["state"]=="startable",
            "idle verified owned service required")
    with managed_text_client(manager,resource,timeout_s=180.,reasoning_effort="xhigh",
                             wire_protocol="ninfer_messages") as client:
        execute(client,args.output,plan)


if __name__=="__main__":
    main()

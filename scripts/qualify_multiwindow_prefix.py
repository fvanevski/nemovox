"""#68 final bounded same-stage opportunity/qualification; research, not production.

No acquisition in reconcile or prepare. A fixed natural P,C interleaving is
replayed only after separate authorization of the exact private plan. A is
unchanged; U and M split only the comparison's leading recording_context at
the existing JSON value boundary; M adds an ephemeral marker to that part.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import time

from scripts import qualify_native_prefix as q
from scripts.audit_native_prefix import checkpoint_rows, corroborate, log_index, lcp
from nvidia_transcribe import ninfer_messages_client as native
from nvidia_transcribe.ninfer_native_contract import NInferAttemptJournal
from nvidia_transcribe.ninfer_request_log import parse, project
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.owned_model_unit import listeners
from nvidia_transcribe.qwen4_runtime import Qwen4Snapshot
from nvidia_transcribe.resource_lifecycle import ModelLifecycle
from nvidia_transcribe.review_execution import comparison_ownership
from nvidia_transcribe.translation_review import _NATIVE_PROMPT_VERSION

MAIN = "054831f4610cd2080c4039530d3658fab74537a9"
# Earlier engineering-accepted #67 source is admitted only if the actual review
# producer and full affected implementation are shown equal to MAIN.
EARLIER = "01cbeb03913cb7de3687da97208e5bfe15f0ce20"
S2_ARCHIVE = "22421c30b76023464908cb5d38e605a4dbad2739bcdca9d09d330a2594573a3b"
S2_MANIFEST = "3cdbba79de118093966bb03474e6bf3ba5f3f52dd0fa3f0d746e41b636fc505d"
S2_SOURCE = "602c2cc3752d6855260def3329b3381efeac3d75"
S2_PLAN = "6e197975c5d3d7586f61c7dcc0376e4774702bb827fc93b37c75e7912c675abe"
ORDER = ("A", "U", "M", "M", "U", "A")
MAX_SESSIONS = 6
MAX_WINDOWS = 4
MIN_WINDOWS = 3
MAX_POSTS = 48
MAX_CAP = 393216
ADMISSION_S = 1800
TIMEOUT_S = 120
MIN_PREFIX_BYTES = 8192
# This is an opportunity-screening byte fraction, not a token estimator or
# acceptance threshold. Exclude the first cold comparison.
MIN_REPEAT_BYTE_FRACTION = .20
MAX_INPUT_BYTES = 64 * 1024 * 1024
SOURCE_FILES = (
    "src/serve/anthropic_messages_request.cpp", "src/serve/translate.cpp",
    "src/models/common/frontend/prompt.cpp",
    "src/models/common/qwen/frontend/chat_template.cpp",
    "src/models/common/qwen/frontend/processor.cpp",
    "src/models/common/qwen/frontend/frontend.cpp",
    "tools/chat_templates/qwen4.jinja",
)
need = q.need
sha = q.sha
write = q.write


def read(path, *, limit=MAX_INPUT_BYTES):
    need(path.is_file() and not path.is_symlink() and path.stat().st_size <= limit,
         "missing_unsafe_or_oversize_input")
    return path.read_bytes()


def safe_relative(name):
    p = PurePosixPath(name)
    return not p.is_absolute() and ".." not in p.parts and bool(p.parts)


def archive2(path):
    raw = read(path)
    need(len(raw)==81298 and sha(raw)==S2_ARCHIVE, "slice2_archive_identity")
    with tarfile.open(path,"r:gz") as tf:
        members=tf.getmembers()
        names=[m.name for m in members]
        need(len(names)==len(set(names))==11 and all(m.isfile() and
             safe_relative(m.name) and m.size<MAX_INPUT_BYTES for m in members),
             "slice2_archive_members")
        contents={m.name:tf.extractfile(m).read() for m in members}
    manifest=parse(contents["manifest.json"])
    need(sha(contents["manifest.json"])==S2_MANIFEST and manifest["commit"]==S2_SOURCE
         and manifest["plan_sha256"]==S2_PLAN,"slice2_manifest_identity")
    rows=manifest["members"]
    need(len(rows)==10 and {r["path"] for r in rows}==set(contents)-{"manifest.json"},
         "slice2_manifest_coverage")
    for r in rows:
        raw=contents[r["path"]]
        need(len(raw)==r["bytes"] and sha(raw)==r["sha256"],"slice2_payload_identity")
    return contents


def verified_record_projection(calls, log_path):
    """Exact newline-inclusive hash join, cardinality and native counters.

    Return only digest-bound counter projections; never raw content or tokens.
    Missing phase timing stays null. Hash equality is based on actual raw lines,
    not hashes of reserialized excerpts.
    """
    indexed=log_index(log_path)
    expected={c[k] for c in calls for k in ("native_start_sha256","native_log_sha256")}
    need(len(expected)==2*len(calls) and set(indexed)==expected,
         "native_start_done_complete_hash_join")
    result=[]
    for r in calls:
        need(corroborate(r,indexed)=="native_log_correlated","native_projection_mismatch")
        s=indexed[r["native_start_sha256"]]; d=indexed[r["native_log_sha256"]]
        p=project(s,d,r["response_id"])
        need(s["request"]["request_id"]==r["native_request_id"],"native_request_id")
        # Phase timing is intentionally not guessed from similarly named keys.
        # Source-verified additional timings can be reported as supporting evidence.
        result.append({"native_start_sha256":r["native_start_sha256"],
                       "native_log_sha256":r["native_log_sha256"],
                       "native_request_id":r["native_request_id"],
                       "engine_request_id":r["engine_request_id"],
                       "server_instance_id":r["server_instance_id"],
                       "response_id":r["response_id"],
                       "timestamp_unix_ms_start":s["timestamp_unix_ms"],
                       "timestamp_unix_ms_done":d["timestamp_unix_ms"],
                       "counters":{k:p[k] for k in (
                           "prompt_tokens","prefix_cache_hit_tokens","computed_prefill_tokens",
                           "completion_tokens","model_thinking_tokens","thinking_control_tokens")},
                       "constraint":p["constraint"],
                       "native_finish_reason":p["finish_reason"],
                       "prefix_reuse_path":d.get("result",{}).get("prefix_reuse_path"),
                       "prefill_phase_s":None,"generation_phase_s":None})
    return result


def reconcile(args):
    packet=archive2(args.slice2_archive)
    evidence=parse(packet["physical-receipts.json"])
    logs={r["session_number"]:r for r in evidence["omitted_originals_inventory"]
          if r["kind"]=="native_session_log"}
    need(len(logs)==len(evidence["sessions"])==13,"slice2_native_log_inventory")
    old=[parse(line) for line in packet["native-log-excerpts.jsonl"].splitlines()]
    report={"schema":"nemovox-68-native-log-reconciliation/v1",
            "archive_sha256":S2_ARCHIVE,"source":S2_SOURCE,"plan_sha256":S2_PLAN,
            "sessions":[],"raw_originals_transferred":False}
    for session in evidence["sessions"]:
        n=session["session_number"]; rec=logs[n]; calls=session["calls"]
        rel=rec["relative_scratch_path"]
        need(safe_relative(rel) and rel==f"live/session-{n:02d}/native-requests-private.jsonl",
             "slice2_native_log_path")
        item={"session_number":n,"expected_calls":len(calls)}
        report["sessions"].append(item)
        try:
            path=args.slice2_root/rel
            raw=read(path)
            need(len(raw)==rec["bytes"] and sha(raw)==rec["sha256"],
                 "slice2_original_log_identity")
            rows=verified_record_projection(calls,path)
            item.update(status="CORRELATED_ORIGINALS",log_bytes=len(raw),log_sha256=sha(raw),
                        records=rows)
            original=[line for line in raw.splitlines(keepends=True)
                      if parse(line)["event"] in ("request_start","request_done")]
            exported=[r for r in old if r["session_number"]==n and
                      r["event"] in ("request_start","request_done")]
            item["exported_record_count"]=len(exported)
            item["raw_record_count"]=len(original)
            # Compare actual exported digest field by event/order to the raw
            # producer convention and plausible serialization alternatives.
            conventions={
                "raw_newline_inclusive":lambda b:b,
                "raw_without_final_lf":lambda b:b.removesuffix(b"\n"),
                "json_default":lambda b:json.dumps(parse(b),ensure_ascii=False).encode(),
                "json_compact":lambda b:json.dumps(parse(b),ensure_ascii=False,separators=(",",":")).encode(),
                "json_sorted_compact":lambda b:json.dumps(parse(b),ensure_ascii=False,sort_keys=True,separators=(",",":")).encode(),
            }
            if len(exported)==len(original) and all(x["event"]==parse(b)["event"]
                                                  for x,b in zip(exported,original)):
                item["export_digest_matches_by_convention"]={
                    k:sum(x["line_sha256"]==sha(f(b)) for x,b in zip(exported,original))
                    for k,f in conventions.items()}
            else:
                item["export_digest_matches_by_convention"]=None
        except (OSError,ValueError,KeyError,TypeError) as exc:
            item.update(status="UNRECONCILED",error_type=type(exc).__name__)
            # Safe diagnostic code (no arbitrary path/body exception string).
            if isinstance(exc,ValueError) and len(exc.args)==1 and isinstance(exc.args[0],str):
                if exc.args[0] in ("missing_unsafe_or_oversize_input","slice2_original_log_identity",
                                   "native_start_done_complete_hash_join","native_projection_mismatch",
                                   "native_request_id"):
                    item["error_code"]=exc.args[0]
    report["correlated_calls"]=sum(len(s.get("records",[])) for s in report["sessions"])
    report["disposition"]="RECONCILED_HOST_ORIGINALS" if report["correlated_calls"]==43 else "PARTIAL"
    write(args.output,report)
    print(json.dumps({"disposition":report["disposition"],"correlated_calls":report["correlated_calls"]}))


def split_comparison(body):
    """Preserve the exact original string, system and output schema.

    Do not decode/reencode the JSON or reorder keys. Only an intact leading
    recording_context field is admissible; split after its value, before the
    existing comma. Both parts have non-whitespace boundary edges.
    """
    messages=body["messages"]
    need(len(messages)==1 and messages[0]["role"]=="user"
         and isinstance(messages[0]["content"],str) and isinstance(body.get("system"),str),
         "unsupported_comparison_message_shape")
    text=messages[0]["content"]
    leading='{"recording_context":'
    need(text.startswith(leading),"recording_context_not_leading")
    value,end=json.JSONDecoder().raw_decode(text,len(leading))
    obj=parse(text)
    need(isinstance(value,dict) and value==obj["recording_context"]
         and value.get("coverage") in ("complete","bounded")
         and isinstance(value.get("dialogue"),list) and bool(value["dialogue"])
         and type(value.get("total_occurrences")) is int
         and value.get("included_occurrences")==len(value["dialogue"])<=value["total_occurrences"]
         and (value["coverage"]=="complete")== (len(value["dialogue"])==value["total_occurrences"])
         and text[end:end+1]=="," and text[end-1:end]=="}",
         "invalid_leading_context")
    prefix,tail=text[:end],text[end:]
    need(prefix and tail and prefix+tail==text and not prefix[-1].isspace()
         and not tail[0].isspace(),"invalid_text_boundary")
    # Reuse current comparator's owner/schema validator, never change its rows.
    comparison_ownership(obj,body["output_config"]["format"]["schema"])
    return prefix,tail


def variant(body, stage, arm):
    need(arm in ORDER,"unknown_arm")
    out=deepcopy(body)
    if stage!="comparison" or arm=="A":
        return out
    prefix,tail=split_comparison(body)
    part={"type":"text","text":prefix}
    if arm=="M":
        part["cache_control"]={"type":"ephemeral"}
    out["messages"][0]["content"]=[part,{"type":"text","text":tail}]
    return out


def full_rows(checkpoint):
    doc=parse(checkpoint)
    record_by_ref={}
    for key,wrapped in doc["records"].items():
        for ref in wrapped["record"]["requests"]:
            need(ref not in record_by_ref,"duplicate_logical_ref")
            record_by_ref[ref]=key
    rows=[]
    for r,raw in checkpoint_rows(doc):
        # Keep missing/invalid rows visible; never bridge them by sorting away.
        r=dict(r)
        r["base_record"]=record_by_ref[r["logical_ref"]]
        body=parse(raw) if raw is not None else None
        rows.append((r,body))
    return rows


def opportunity(seq):
    """A prospective byte-geometry screen, not native tokenization.

    No candidate may use observed output quality, wall-time speedup, or
    cache hits as a selection criterion. Only fixed input geometry/identity.
    """
    need(len(seq) in (6,8),"window_cardinality")
    system=None
    prefix=None
    owners=set()
    all_bytes=0
    old_cached=0
    for j in range(0,len(seq),2):
        p,pb=seq[j]; c,cb=seq[j+1]
        need(p["stage"]=="proposal" and c["stage"]=="comparison" and
             p["base_record"]==c["base_record"],"natural_pair_binding")
        need(pb is not None and cb is not None and p["max_tokens"]<=8192 and c["max_tokens"]<=8192,
             "wire_or_cap_unadmitted")
        need(p["constraint_complete"] is True and c["constraint_complete"] is True
             and p["stop_reason"]=="end_turn" and c["stop_reason"]=="end_turn",
             "incomplete_original_terminal")
        for r,b in ((p,pb),(c,cb)):
            need(len(b["messages"])==1 and b["messages"][0]["role"]=="user"
                 and isinstance(b["messages"][0]["content"],str)
                 and isinstance(b.get("system"),str)
                 and native.wire_bytes(q.canonical_body(q.body_kwargs(b)))==native.wire_bytes(b),
                 "noncanonical_or_nontext_original")
            all_bytes+=len(b["system"].encode())+len(b["messages"][0]["content"].encode())
            old_cached+=r["cached_prompt_tokens"]
        pre,_=split_comparison(cb)
        if system is None:
            system=cb["system"];prefix=pre
        need(cb["system"]==system and pre==prefix and
             cb["thinking"]==seq[1][1]["thinking"] and
             cb["output_config"].get("effort")==seq[1][1]["output_config"].get("effort"),
             "comparison_prefix_or_thinking_differs")
        ids,rows,members=comparison_ownership(parse(cb["messages"][0]["content"]),
                                              cb["output_config"]["format"]["schema"])
        current={uid for values in members.values() for uid in values}
        need(bool(current) and not current.intersection(owners),"repeated_or_overlapping_owners")
        owners.update(current)
        # Current native proposal decoder consumes the exact paired primary
        # rows, not generated proposal output from this replay.
        proposed=pb["output_config"]["format"]["schema"]["properties"]["reviews"]["items"]["properties"]["utterance_id"]["enum"]
        need(len(proposed)==len(set(proposed)) and set(proposed)<={r["utterance_id"] for r in rows}
             and current<=set(proposed),"proposal_comparison_owner_binding")
    prefix_bytes=len(prefix.encode())
    repeat_bytes=(len(seq)//2-1)*prefix_bytes
    need(prefix_bytes>=MIN_PREFIX_BYTES and repeat_bytes/all_bytes>=MIN_REPEAT_BYTE_FRACTION,
         "insufficient_repeated_context_byte_opportunity")
    return {"windows":len(seq)//2,"stable_context_prefix_bytes":prefix_bytes,
            "stable_context_sha256":sha(prefix.encode()),"stable_system_sha256":sha(system.encode()),
            "sequence_system_plus_user_bytes":all_bytes,"repeated_context_byte_fraction":repeat_bytes/all_bytes,
            "recording_context_coverage":parse(seq[1][1]["messages"][0]["content"])["recording_context"]["coverage"],
            "historical_cached_tokens":old_cached,"engine_token_lcp":None,
            "historical_prompt_tokens":sum(r["prompt_tokens"] for r,_ in seq),
            "historical_computed_prefill":sum(r["computed_prefill_tokens"] for r,_ in seq)}


def candidates(manifest):
    need(manifest["schema"]=="nemovox-68-multiwindow-inventory/v1"
         and isinstance(manifest["jobs"],list) and len(manifest["jobs"])<=64,
         "job_inventory_schema")
    report=[]; eligible=[]
    seen=set()
    for job in manifest["jobs"]:
        item={"checkpoint_sha256":job["checkpoint_sha256"]}
        report.append(item)
        try:
            path=Path(job["checkpoint"])
            raw=read(path)
            need(sha(raw)==job["checkpoint_sha256"] and sha(raw) not in seen,
                 "checkpoint_identity_or_duplicate")
            seen.add(sha(raw))
            producer=job["producer_commit"]
            need(producer in (MAIN,EARLIER) and job["runtime_identity"]==q.RUNTIME
                 and job["prompt_version"]==_NATIVE_PROMPT_VERSION
                 and job["production_job"] is True,
                 "producer_runtime_or_job_not_admitted")
            # The source/runtime provenance file must be original retained
            # job/contract/receipt evidence, not the agent's inventory itself.
            proof=read(Path(job["provenance_path"]))
            need(sha(proof)==job["provenance_sha256"] and job["provenance_path"]!=job["checkpoint"],
                 "producer_provenance_identity")
            need(job["source_equivalence_proven"] is True,"producer_equivalence_unverified")
            pairs=full_rows(raw)
            item["physical_rows"]=len(pairs)
            if any(r.get("native_request_id") is None for r,_ in pairs):
                item["unknown_physical_rows"]=sum(r.get("native_request_id") is None for r,_ in pairs)
                # Do not infer where a missing physical request belonged.
                raise ValueError("incomplete_physical_inventory")
            groups={}
            for r,b in pairs:
                groups.setdefault((r["session_id"],r["server_instance_id"]),[]).append((r,b))
            found=[]
            exclusions={}
            same_stage=[]
            for ident,group in sorted(groups.items()):
                group.sort(key=lambda x:x[0]["native_request_id"])
                native_ids=[r["native_request_id"] for r,_ in group]
                need(len(native_ids)==len(set(native_ids)),"duplicate_native_request_identity")
                prev={}
                for r,b in group:
                    stage=r["stage"]
                    if stage not in ("proposal","comparison"):
                        continue
                    if stage in prev:
                        old,ob=prev[stage]
                        system_lcp=message_lcp=None
                        if b is not None and ob is not None:
                            system_lcp=lcp(native.wire_bytes(ob.get("system","")),native.wire_bytes(b.get("system","")))
                            message_lcp=lcp(native.wire_bytes(ob["messages"]),native.wire_bytes(b["messages"]))
                        same_stage.append({"stage":stage,"first_native_id":old["native_request_id"],
                                           "second_native_id":r["native_request_id"],
                                           "system_field_lcp_bytes":system_lcp,"messages_field_lcp_bytes":message_lcp,
                                           "second_native_cached_tokens":r["cached_prompt_tokens"],
                                           "engine_token_lcp":None})
                    prev[stage]=(r,b)
                for start in range(len(group)):
                    for count in (MAX_WINDOWS,MIN_WINDOWS):
                        seq=group[start:start+2*count]
                        if len(seq)!=2*count:
                            continue
                        ids=[r["native_request_id"] for r,_ in seq]
                        if ids!=list(range(ids[0],ids[0]+len(ids))):
                            continue
                        try:
                            geo=opportunity(seq)
                        except (ValueError,KeyError,TypeError,IndexError) as exc:
                            code=str(exc) if isinstance(exc,ValueError) else type(exc).__name__
                            # Fixed whitelist; never emit private payloads in exception text.
                            if code not in ("natural_pair_binding","wire_or_cap_unadmitted",
                              "incomplete_original_terminal","noncanonical_or_nontext_original",
                              "unsupported_comparison_message_shape","recording_context_not_leading",
                              "invalid_leading_context","invalid_text_boundary",
                              "comparison_prefix_or_thinking_differs","repeated_or_overlapping_owners",
                              "proposal_comparison_owner_binding","insufficient_repeated_context_byte_opportunity"):
                                code="other_validation_failure"
                            exclusions[code]=exclusions.get(code,0)+1
                            continue
                        geo.update(first_native_request_id=ids[0],last_native_request_id=ids[-1],
                                   original_session_id=ident[0],original_server_instance_id=ident[1])
                        found.append((geo,seq))
            item["eligible_sequences"]=len(found)
            item["sequence_exclusions"]=exclusions
            item["same_stage_geometry"]=same_stage
            item["status"]="ELIGIBLE" if found else "NO_ADMITTED_SEQUENCE"
            for geo,seq in found:
                eligible.append((job,geo,seq))
        except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
            item.update(status="NOT_ADMITTED",error_type=type(exc).__name__)
            if isinstance(exc,ValueError) and len(exc.args)==1 and exc.args[0] in (
                "missing_unsafe_or_oversize_input","checkpoint_identity_or_duplicate",
                "producer_runtime_or_job_not_admitted","producer_provenance_identity",
                "producer_equivalence_unverified","incomplete_physical_inventory",
                "duplicate_native_request_identity"):
                item["error_code"]=exc.args[0]
    # Prefer a four-window sequence, then deterministic input identity and first
    # native ID. No ranking on observed cache or semantic outcome.
    eligible.sort(key=lambda x:(-x[1]["windows"],x[0]["checkpoint_sha256"],
                               x[1]["first_native_request_id"],x[1]["original_server_instance_id"]))
    return report,eligible


def schedule(seq):
    sessions=[]
    for i,arm in enumerate(ORDER):
        calls=[]
        for r,b in seq:
            w=variant(b,r["stage"],arm)
            calls.append({"stage":r["stage"],"control":b,"wire":w,
                          "control_sha256":sha(native.wire_bytes(b)),
                          "wire_sha256":sha(native.wire_bytes(w)),
                          "original_native_request_id":r["native_request_id"],
                          "original_logical_ref":r["logical_ref"]})
        sessions.append({"arm":arm,"rep":1 if i<3 else 2,"calls":calls})
    posts=sum(len(s["calls"]) for s in sessions)
    cap=sum(c["wire"]["max_tokens"] for s in sessions for c in s["calls"])
    need(len(sessions)==MAX_SESSIONS and posts<=MAX_POSTS and cap<=MAX_CAP,"schedule_budget")
    return sessions,posts,cap


def source_review(snapshot,path,prior,prior2):
    raw=read(path)
    obj=parse(raw)
    need(obj["schema"]=="nemovox-68-user-marker-source-review/v1" and all(obj.get(k) is True for k in (
        "user_text_blocks_supported","ephemeral_user_marker_supported",
        "exact_rendered_text_preserved","marker_not_prompt_text",
        "exact_user_part_frontier_supported","no_request_level_marker_required",
        "marked_unmarked_segment_tokenization_equivalent")),
        "user_marker_interface_not_admitted")
    observations=obj["observations"]
    need(isinstance(observations,list) and bool(observations),"source_review_evidence_missing")
    recorded=dict(prior["runtime.json"]["source_file_digests"])
    for row in parse(prior2["source-review.json"])["observations"]:
        previous=recorded.get(row["path"])
        if previous is not None:
            need(previous["sha256"]==row["sha256"] and previous["bytes"]==row["bytes"],
                 "prior_source_inventory_conflict")
        else:
            recorded[row["path"]]={"sha256":row["sha256"],"bytes":row["bytes"]}
    for rel in SOURCE_FILES:
        p=Path(snapshot.cwd)/rel
        b=read(p)
        r=recorded[str(p)]
        need(len(b)==r["bytes"] and sha(b)==r["sha256"],"native_interface_source_drift")
        need(any(x.get("path")==str(p) and x.get("sha256")==sha(b)
                 and x.get("lines") and x.get("excerpt") for x in observations),
             "source_observation_unbound")
    return sha(raw)


def freeze(args, *, preparing):
    root=Path(__file__).resolve().parents[1]
    need(q.git(root,"rev-parse","HEAD")==args.expected_commit,"candidate_commit")
    subprocess.run(["git","-C",str(root),"diff","--quiet","HEAD","--"],check=True)
    prior=q.prior_archive(args.prior_archive)
    prior2=archive2(args.slice2_archive)
    inventory_raw=read(args.inventory)
    inventory=parse(inventory_raw)
    report,eligible=candidates(inventory)
    if preparing:
        write(args.plan.with_name("opportunity.json"),{
            "schema":"nemovox-68-multiwindow-opportunity/v1","jobs":report,
            "inventory_sha256":sha(inventory_raw),"eligible_sequences":len(eligible),
            "minimum_context_bytes":MIN_PREFIX_BYTES,"minimum_repeat_byte_fraction":MIN_REPEAT_BYTE_FRACTION,
            "selection":"four windows first, then checkpoint SHA, first native ID and server identity",
            "selected_geometry":eligible[0][1] if eligible else None,
            "engine_token_lcp":None})
    if not eligible:
        return None,None,None,None
    need(sha(read(args.registry))==q.REGISTRY and sha(read(args.lifecycle))==q.LIFECYCLE,
         "deployed_configuration_drift")
    lock=args.lock.resolve(strict=True)
    need(lock.is_file() and lock.stat().st_uid==os.getuid() and not lock.stat().st_mode&0o077,
         "shared_lock_identity")
    resources=load_model_resources(args.registry,environ={})
    resource=resources.resolve("translation_review",require_local_paths=True)
    vision=resources.resolve("visual_inspection",require_local_paths=True)
    need(resource.adapter=="ninfer_qwen4" and resource.fingerprint()==vision.fingerprint(),
         "selected_resource_binding")
    snapshot=Qwen4Snapshot.observe(resource)
    need(snapshot.identity==q.RUNTIME,"selected_runtime_drift")
    review_sha=source_review(snapshot,args.source_review,prior,prior2)
    job,geometry,seq=eligible[0]
    sessions,posts,cap=schedule(seq)
    plan={"schema":"nemovox-68-frozen-multiwindow/v1","commit":args.expected_commit,
          "tree":q.git(root,"rev-parse","HEAD^{tree}"),"runtime":snapshot.receipt(),
          "registry_sha256":q.REGISTRY,"lifecycle_sha256":q.LIFECYCLE,"shared_lock":str(lock),
          "prior_archive_sha256":q.PRIOR_ARCHIVE,"slice2_archive_sha256":S2_ARCHIVE,
          "source_review_sha256":review_sha,"inventory_sha256":sha(inventory_raw),
          "selected_job":job,"geometry":geometry,"schedule":sessions,"max_posts":posts,
          "max_requested_completion_tokens":cap,"max_sessions":MAX_SESSIONS,
          "admission_s":ADMISSION_S,"call_timeout_s":TIMEOUT_S}
    return plan,resource,snapshot,lock


COST_FIELDS=("prompt_tokens","cached_prompt_tokens","computed_prefill_tokens",
             "output_tokens","model_thinking_tokens","thinking_control_tokens","wall_s")


def cost_projection(plan, summary):
    """Recompute frozen prospective numeric gates, never model quality.

    Only a complete source-bound campaign can produce candidate metrics.
    Preserve per-repetition and per-stage totals; do not double-count the
    session's lifecycle costs when projecting comparison-only observations.
    """
    need(len(summary)==len(plan["schedule"])==MAX_SESSIONS,"cost_session_cardinality")
    grouped={}
    for expected,actual in zip(plan["schedule"],summary,strict=True):
        arm=expected["arm"];rep=expected["rep"]
        rows=actual["rows"];calls=expected["calls"]
        need(actual["arm"]==arm and actual["rep"]==rep and len(rows)==len(calls)
             and (arm,rep) not in grouped,"cost_schedule_binding")
        receipt,=actual["owned_stage_receipts"]
        for row,call in zip(rows,calls,strict=True):
            need(row["stage"]==call["stage"] and
                 row["receipt"]["request_sha256"]==call["wire_sha256"],"cost_wire_binding")
        def totals(selected):
            return {k:sum(r["receipt"][k] for r in selected) for k in COST_FIELDS}
        comparisons=rows[1::2]
        grouped[arm,rep]={"full":totals(rows),"proposal":totals(rows[::2]),
            "comparison":totals(comparisons),"first_comparison":totals(comparisons[:1]),
            "later_comparisons":totals(comparisons[1:]),
            "per_request_prompt_tokens":[r["receipt"]["prompt_tokens"] for r in rows],
            "per_request_cached_tokens":[r["receipt"]["cached_prompt_tokens"] for r in rows],
            "application_integrity":all(r["application_check"]=="PASS_SCOPED"
                and r["receipt"]["constraint_complete"] is True for r in rows),
            "session_wall_s":receipt["wall_s"],"startup_s":receipt["startup_s"],
            "peak_owned_mib":receipt["sampled_owned_peak_mib"],
            "release":receipt["gpu_restored"] is True and receipt["stage_completed"] is True}
    totals={}
    for arm in ("A","U","M"):
        reps=[grouped[arm,n] for n in (1,2)]
        totals[arm]={stage:{k:sum(r[stage][k] for r in reps) for k in COST_FIELDS}
                     for stage in ("full","proposal","comparison","first_comparison","later_comparisons")}
        totals[arm].update(session_wall_s=sum(r["session_wall_s"] for r in reps),
                           peak_owned_mib=max(r["peak_owned_mib"] for r in reps))
    parity=all(grouped["U",n]["per_request_prompt_tokens"]==
               grouped["M",n]["per_request_prompt_tokens"] for n in (1,2))
    integrity=all(r["application_integrity"] and r["release"] for r in grouped.values())

    def compare(candidate,control):
        a=totals[control]; b=totals[candidate]
        ratios={k:b["full"][k]/a["full"][k] if a["full"][k]>0 else None
                for k in ("computed_prefill_tokens","wall_s","output_tokens","model_thinking_tokens")}
        rep_wall=[grouped[candidate,n]["full"]["wall_s"]/grouped[control,n]["full"]["wall_s"]
                  for n in (1,2)]
        session_ratio=b["session_wall_s"]/a["session_wall_s"]
        peak_delta=b["peak_owned_mib"]-a["peak_owned_mib"]
        gates={"prefill_reduction_ge_10pct":ratios["computed_prefill_tokens"] is not None
                    and ratios["computed_prefill_tokens"]<=.9,
               "request_wall_reduction_ge_10pct":ratios["wall_s"] is not None and ratios["wall_s"]<=.9,
               "neither_rep_gt_5pct_wall_regression":all(x<=1.05 for x in rep_wall),
               "session_wall_le_1_05x":session_ratio<=1.05,
               "peak_owned_delta_le_512mib":peak_delta<=512,
               "application_integrity_and_release":integrity}
        return {"full_sequence_ratios":ratios,"per_rep_wall_ratios":rep_wall,
                "session_wall_ratio":session_ratio,"peak_owned_delta_mib":peak_delta,
                "gates":gates,"practical_numeric_gate":all(gates.values())}
    contrasts={c+"_vs_"+a:compare(c,a) for c,a in (("U","A"),("M","U"),("M","A"))}
    later=[grouped["M",n]["later_comparisons"]["cached_prompt_tokens"]-
           grouped["U",n]["later_comparisons"]["cached_prompt_tokens"] for n in (1,2)]
    mechanism=parity and integrity and all(x>0 for x in later) and \
        contrasts["M_vs_U"]["gates"]["prefill_reduction_ge_10pct"]
    return {"schema":"nemovox-68-multiwindow-cost/v1","arm_totals":totals,
            "per_rep":{f"{a}_rep{r}":v for (a,r),v in grouped.items()},
            "U_M_prompt_count_parity":parity,"application_integrity_and_release":integrity,
            "incremental_later_comparison_cached_tokens_per_rep":later,
            "marker_mechanism_gate":mechanism,"contrasts":contrasts,
            "M_numeric_qualification":mechanism and contrasts["M_vs_A"]["practical_numeric_gate"],
            "U_numeric_qualification":contrasts["U_vs_A"]["practical_numeric_gate"],
            "semantic_acceptance":"NOT_ADJUDICATED",
            "limitations":["fixed replay, not integrated whole-job latency",
                           "actual generation lengths may confound wall time",
                           "native phase-specific timing not inferred"]}


def execute(plan,resource,snapshot,lock,args):
    manager=ModelLifecycle(config_path=args.lifecycle,lock_path=lock)
    need(not manager.selected_journal.exists() and not listeners(8001),"existing_owned_state")
    out=args.output
    out.mkdir(mode=0o700)
    write(args.plan.with_name(args.plan.name+".execution-started"),
          {"plan_sha256":args.plan_sha,"commit":args.expected_commit})
    began=time.monotonic(); physical=0; summary=[]; server_ids=set(); owner_ids=set()
    try:
        for n,spec in enumerate(plan["schedule"],1):
            need(time.monotonic()-began<ADMISSION_S,"campaign_admission_deadline")
            snapshot.check(source=True)
            need(not manager.selected_journal.exists() and not listeners(8001),"prior_release_unverified")
            dest=out/f"session-{n:02d}";dest.mkdir(mode=0o700)
            rows=[]; stage={"arm":spec["arm"],"rep":spec["rep"],"session_number":n,"rows":rows}
            summary.append(stage)
            before=len(manager.selected_stages)
            try:
                with manager.endpoint(resource,qwen_snapshot=snapshot) as guard:
                    client=native.NInferMessagesTextClient(base_url=resource.endpoint,model=resource.model,
                        api_key=resource.credential(),timeout_s=TIMEOUT_S,owner_guard=guard,
                        context_limit=snapshot.context_limit,
                        attempt_journal=NInferAttemptJournal(dest/"replay.checkpoint"))
                    try:
                        for i,call in enumerate(spec["calls"]):
                            need(time.monotonic()-began<ADMISSION_S and physical<plan["max_posts"],
                                 "physical_admission_limit")
                            physical+=1
                            pair=spec["calls"][i//2*2:i//2*2+2]
                            rows.append(q.run_one(client,call,pair,dest/f"call-{i+1:02d}"))
                    finally:
                        log=Path(guard.root)/"requests-private.jsonl"
                        if log.is_file() and not log.is_symlink():
                            write(dest/"native-requests-private.jsonl",log.read_bytes())
            finally:
                stage["owned_stage_receipts"]=manager.selected_stages[before:]
                write(dest/"session-summary.json",stage)
            receipts=stage["owned_stage_receipts"]
            need(len(receipts)==1 and receipts[0]["stage_completed"] is True
                 and receipts[0]["gpu_restored"] is True and not manager.selected_journal.exists()
                 and not listeners(8001),"owned_release_unverified")
            actual=[r["receipt"] for r in rows]
            servers={r["server_instance_id"] for r in actual}; owners={r["session_id"] for r in actual}
            need(len(servers)==len(owners)==1 and not servers&server_ids and not owners&owner_ids
                 and actual[0]["cached_prompt_tokens"]==0,"fresh_physical_session_identity")
            server_ids.update(servers);owner_ids.update(owners)
            projection=verified_record_projection(actual,dest/"native-requests-private.jsonl")
            write(dest/"native-projection.json",projection)
            # Keep application-terminal negative outcomes; never retry.
        need(physical==plan["max_posts"] and len(summary)==MAX_SESSIONS,"campaign_cardinality")
        write(out/"cost-projection.json",cost_projection(plan,summary))
    finally:
        write(out/"campaign-summary.json",{"plan_sha256":args.plan_sha,"sessions":summary,
              "attempts_admitted":physical,"wall_s":time.monotonic()-began,
              "release_verified":not manager.selected_journal.exists() and not listeners(8001),
              "production_integration":False,"semantic_acceptance":"NOT_ADJUDICATED"})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    r=sub.add_parser("reconcile")
    for flag in ("slice2-archive","slice2-root","output"):
        r.add_argument("--"+flag,type=Path,required=True)
    for command in ("prepare","execute"):
        s=sub.add_parser(command)
        for flag in ("prior-archive","slice2-archive","inventory","registry","lifecycle","lock","source-review","plan"):
            s.add_argument("--"+flag,type=Path,required=True)
        s.add_argument("--expected-commit",required=True)
        if command=="execute":
            s.add_argument("--plan-sha",required=True)
            s.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    os.umask(0o077)
    if args.command=="reconcile":
        reconcile(args)
        return
    parent=args.plan.absolute().parent.resolve(strict=True)
    need(not parent.stat().st_mode&0o077 and not any((x/".git").exists()
         for x in (parent,*parent.parents)),"private_plan_directory")
    preparing=args.command=="prepare"
    if preparing:
        need(not args.plan.exists(),"prepare_only_new_plan")
    else:
        need(args.output.absolute().parent.resolve(strict=True)==parent and not args.output.exists()
             and not args.plan.with_name(args.plan.name+".execution-started").exists()
             and sha(read(args.plan))==args.plan_sha,"approved_fresh_plan")
    plan,resource,snapshot,lock=freeze(args,preparing=preparing)
    if plan is None:
        need(preparing,"frozen_opportunity_disappeared")
        print(json.dumps({"status":"NO_ADMITTED_OPPORTUNITY","scored_execution":False}))
        return
    raw=q.encode(plan)+b"\n"
    if preparing:
        write(args.plan,raw)
        print(json.dumps({"status":"PREPARED_NO_INFERENCE","plan_sha256":sha(raw),
                         "windows":plan["geometry"]["windows"],"sessions":plan["max_sessions"],
                         "posts":plan["max_posts"],"max_requested_completion_tokens":plan["max_requested_completion_tokens"]}))
    else:
        need(sha(raw)==args.plan_sha and read(args.plan)==raw,"frozen_plan_drift")
        execute(plan,resource,snapshot,lock,args)


if __name__=="__main__":
    main()

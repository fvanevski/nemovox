"""Read-only retained-evidence supplement; no native dispatch or service mutation."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import math
import os
import re
import tarfile

from nvidia_transcribe import connected_units, pressure_conditioning as pc
from nvidia_transcribe.adaptive_admission import requested
from nvidia_transcribe.delivery_validation import render_inventory
from nvidia_transcribe.review_execution import visual_digest
from nvidia_transcribe.studio_review import read_owned, parse_document, selected_snapshot, sha
from nvidia_transcribe.subtitles import SubtitleConfig

ARCHIVE_SHA = "f77d2d5652a583ef55bceead8743ceed686dfebbb01599105896ca0cff953f4c"
IDS = ("session_id","client_request_id","response_id","http_request_id","server_instance_id")
HASHES = ("request_sha256","response_sha256","native_start_sha256","native_log_sha256")
COUNTS = ("native_request_id","engine_request_id","max_tokens","thinking_budget_sent",
          "prompt_tokens","uncached_prompt_tokens","cached_prompt_tokens","output_tokens",
          "computed_prefill_tokens","model_thinking_tokens","thinking_control_tokens","reported_thinking_tokens")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def evidence(path):
    require(file_sha(path)==ARCHIVE_SHA,"wrong prior archive")
    with tarfile.open(path,"r:gz") as t:
        members=t.getmembers()
        require(len(members)==10 and all(x.isfile() for x in members)
                and len({x.name for x in members})==10,"bad prior archive inventory")
        data={x.name:t.extractfile(x).read() for x in members}
    manifest=json.loads(data["manifest.json"])
    require(set(data)=={"manifest.json"}|{x["path"] for x in manifest["members"]},"bad manifest inventory")
    require(all(len(data[x["path"]])==x["size"] and sha(data[x["path"]])==x["sha256"]
                for x in manifest["members"]),"bad manifest commitment")
    return {k:json.loads(data[k]) for k in ("admission.json","activation.json","witness.json","c1/c1-private.json")}


def native_scalar(a):
    require(all(isinstance(a.get(k),str) and re.fullmatch(r"[A-Za-z0-9._:-]{1,160}",a[k]) for k in IDS),"native identity")
    require(all(isinstance(a.get(k),str) and re.fullmatch(r"[0-9a-f]{64}",a[k]) for k in HASHES),"native digest")
    require(all(type(a.get(k)) is int and a[k]>=0 for k in COUNTS),"native counters")
    require(a["prompt_tokens"]==a["cached_prompt_tokens"]+a["uncached_prompt_tokens"],"prompt accounting")
    require(type(a.get("wall_s")) in (float,int) and math.isfinite(a["wall_s"]) and a["wall_s"]>=0,"native duration")
    require(a.get("application_validity_assessed") is False,"transport/application authority")
    require(a.get("stop_reason") in ("end_turn","stop_sequence","max_tokens","model_context_window_exceeded"),"native stop")
    require(a.get("native_finish_reason") in ("stop_token","stop_string","output_limit","context_capacity"),"native finish")
    require(a.get("reasoning_effort_sent") in ("none","low","medium","high","xhigh"),"native effort")
    fields=(*IDS,*HASHES,*COUNTS,"wall_s","stop_reason","native_finish_reason","reasoning_effort_sent","application_validity_assessed")
    result={k:a[k] for k in fields}
    for k in ("constraint_complete","constraint_terminated"):
        if k in a:
            require(type(a[k]) is bool,"constraint status")
            result[k]=a[k]
    return result


def witness(root, prior):
    old=prior["witness.json"]
    require(root.name==old["job_id"],"wrong witness")
    raw,c=selected_snapshot(root)
    require(sha(raw)==old["contract_sha256"],"witness contract identity")
    review=c["translation_review"]
    require(review["native_attempts"]==old["translation_review_scalar"]["native_attempts"],"text attempt identity")
    by_id={connected_units.uid(r):r for r in c["utterances"]}
    records=[]
    all_attempts=[native_scalar(x) for x in review["native_attempts"]]
    for e in review["supplementary_evidence"]:
        uid=e["target_id"]
        require(by_id[uid].get("translation_review_evidence")==e,"evidence owner join")
        status=e["status"]
        rec={"target_id":uid,"status":status,"kind":e.get("request",{}).get("kind"),"receipt_sha256":connected_units.digest(e)}
        model=e.get("model_receipt")
        if status=="observed" and rec["kind"]=="visual":
            require(visual_digest(e)==e["observation_sha256"],"visual observation commitment")
            require(isinstance(model,dict) and isinstance(model.get("completion_attempts"),list),"visual terminal missing")
            attempts=[native_scalar(a) for a in model["completion_attempts"]]
            require(len(attempts)==1 and model.get("input_image_count")==len(e["frames"]),"visual attempt/image count")
            rec.update(observation_sha256=e["observation_sha256"],frame_count=len(e["frames"]),
                       input_image_count=model["input_image_count"],attempts=attempts)
            all_attempts.extend(attempts)
        elif status=="acquisition_failed":
            rec["error_type"]=e.get("error_type")
            rec["native_terminal_retained"]=model is not None
            require(model is None and rec["error_type"]=="CalledProcessError","unexpected failed evidence class")
            rec["pre_inference_failure_supported_by_retained_record"]=True
            rec["owner_preserved_primary"]=by_id[uid]["translated_text"]==by_id[uid]["machine_translated_text"]
            rec["selection_status"]=by_id[uid].get("translation_review_status")
            require(rec["owner_preserved_primary"] and rec["selection_status"]=="review_deferred_evidence_preserved_machine_translation","deferred selection")
        else:
            raise ValueError("unexpected witness acquisition disposition")
        records.append(rec)
    require(len(records)==2,"unexpected evidence inventory")
    all_attempts.sort(key=lambda a:a["native_request_id"])
    require([a["native_request_id"] for a in all_attempts]==[1,2,3,4],"native sequence")
    require([a["engine_request_id"] for a in all_attempts]==[2,3,4,5],"engine sequence")
    require(len({a["session_id"] for a in all_attempts})==1 and len({a["server_instance_id"] for a in all_attempts})==1,"native session identity")
    require(len({a["client_request_id"] for a in all_attempts})==4 and len({a["response_id"] for a in all_attempts})==4,"duplicate attempt")
    require(all(all_attempts[-1][k]==v for k,v in old["ninfer_terminal"]["receipt"].items()),"durable terminal join")
    require(sha(read_owned(root,"output/translated.contract.json"))==sha(raw),"witness changed")
    return {"contract_sha256":sha(raw),"job":root.name,"evidence":records,"attempts":all_attempts,
            "known_prompt_tokens":sum(x["prompt_tokens"] for x in all_attempts),
            "known_output_tokens":sum(x["output_tokens"] for x in all_attempts),
            "known_wall_s":sum(x["wall_s"] for x in all_attempts),
            "scope":"retained application receipts and owner joins, not independent raw engine-log completeness",
            "inference_calls":0}


def env_map(raw):
    result={}
    for entry in raw.split(b"\0"):
        if not entry:
            continue
        k,sep,v=entry.partition(b"=")
        require(sep and k and k not in result,"invalid environment snapshot")
        result[k]=v
    return result


def env_continuity(prior, old_path, new_path):
    activation=prior["activation.json"]
    before=activation["old_service"]["env_sha256"]
    after=activation["new_service"]["proc"]["env_sha256"]
    old_raw=old_path.read_bytes() if old_path else None
    if new_path:
        new_raw=new_path.read_bytes()
        basis="retained_new_environment_snapshot"
    else:
        proc=activation["new_service"]["proc"]
        root=Path("/proc")/str(proc["pid"])
        try:
            # /proc/stat field 22 after the final process-name parenthesis.
            start=int((root/"stat").read_text().rsplit(")",1)[1].split()[19])
            require(start==proc["starttime_ticks"],"different live process")
            new_raw=(root/"environ").read_bytes()
            start2=int((root/"stat").read_text().rsplit(")",1)[1].split()[19])
            require(start2==start,"process changed during observation")
            basis="same_PID_start_identity_environment"
        except (OSError,ValueError,IndexError):
            new_raw=None
            basis="unavailable"
    if old_raw is not None:
        require(sha(old_raw)==before,"old environment snapshot not authenticated")
    if new_raw is not None:
        require(sha(new_raw)==after,"new environment snapshot not authenticated")
    result={"old_sha256":before,"new_sha256":after,"new_basis":basis,"old_snapshot_available":old_raw is not None,
            "new_snapshot_available":new_raw is not None}
    if new_raw is None:
        return {**result,"state":"unverified_no_authenticated_new_snapshot"}
    new=env_map(new_raw)
    # Compare only actual originally recorded selectors. No values disclosed.
    selected=prior["admission.json"]["effective_selectors"]
    checks={k:new.get(k.encode())==v.encode() for k,v in selected.items()}
    result["pre_recorded_selector_matches"]=checks
    if old_raw is None:
        return {**result,"state":"selector_comparison_only_old_environment_unavailable"}
    old=env_map(old_raw)
    # Only classify known per-invocation metadata; do not allowlist configuration changes.
    invocation={b"INVOCATION_ID",b"SYSTEMD_EXEC_PID",b"JOURNAL_STREAM"}
    def key_name(k):
        return k.decode("ascii") if re.fullmatch(rb"[A-Za-z_][A-Za-z0-9_]*",k) else "sha256:"+sha(k)
    changed=[]
    for k in sorted(old.keys()|new.keys()):
        if old.get(k)!=new.get(k):
            changed.append({"key":key_name(k),"old_present":k in old,"new_present":k in new,
                            "known_invocation_metadata":k in invocation})
    result["changed_keys"]=changed
    result["state"]="only_invocation_metadata_changed" if all(x["known_invocation_metadata"] for x in changed) and all(checks.values()) else "material_or_unclassified_difference"
    return result


def pressure_reason(row, groups, rows, cfg, *, permit_clamp=False):
    uid=connected_units.uid(row)
    if not connected_units.native(row):
        return "non_native"
    if row.get("translation_unit_candidate"):
        return "connected_candidate"
    s,a=(groups[fmt].get(uid,[]) for fmt in ("srt","ass"))
    if len(s)!=1 or len(a)!=1:
        return "not_single_event_each_format"
    own=[s[0],a[0]]
    if any(x.get("disposition")!="displayed" or x.get("display_occurrence_ids")!=[uid]
           or x.get("unit_occurrence_ids")!=[uid]
           or x.get("translation_unit_id")!=(row.get("translation_unit") or {}).get("unit_id")
           or x.get("display_interval") is None for x in own):
        return "nonisolated_or_unbound_ownership"
    conflicts={v for x in own for v in x.get("conflicts",[]) if not v.startswith("high_reading_speed:")}
    # This is only a diagnostic alternative eligibility hypothesis; never permit
    # active-picture placement or unrelated conflict annotations here.
    allowed={"display_clamped_before_next_cue"} if permit_clamp else set()
    if conflicts-allowed:
        return "conflict:"+",".join(sorted(conflicts-allowed))
    interval=own[0]["display_interval"]
    if own[1]["display_interval"]!=interval:
        return "format_interval_disagreement"
    start,end=interval
    if not 0<=start<end:
        return "invalid_interval"
    if any(x.get("display_interval") is not None and x["display_interval"][0]<end and start<x["display_interval"][1]
           for f in groups.values() for other,lines in f.items() if other!=uid for x in lines):
        return "other_owner_overlap"
    primary=row.get("machine_translated_text",row.get("translated_text",""))
    text=" ".join(primary.split())
    if not text or any(" ".join(x["text"].split())!=text for x in own):
        return "primary_text_mismatch"
    seconds=(round(end*100)-round(start*100))/100
    if seconds<=0 or len(text)/seconds<=cfg.target_cps+4:
        return "not_material_pressure"
    budget=min(cfg.max_chars*cfg.max_lines,math.floor(seconds*cfg.target_cps))
    if not 12<=budget<len(text):
        return "no_admissible_budget"
    return "eligible"


def c1(root, prior):
    old=prior["c1/c1-private.json"]
    require(root.name==old["job"],"wrong historical job")
    raw,c=selected_snapshot(root)
    require(sha(raw)==old["contract_sha256"],"historical contract changed")
    metadata=read_owned(root,"output/subtitles.metadata.json")
    require(sha(metadata)==old["metadata_sha256"],"historical metadata changed")
    cfg=SubtitleConfig(**old["render_config"])
    obs_raw=read_owned(root,"output/presentation.observations.json") if old["presentation_sha256"] else None
    require((sha(obs_raw) if obs_raw else None)==old["presentation_sha256"],"presentation changed")
    obs=parse_document(obs_raw) if obs_raw else None
    original=pc.render_subtitles
    capture={}
    def observe(contract,**kw):
        result=original(contract,**kw)
        if result.get("no_renderable_dialogue") or result["presentation"].get("status")=="measurement_unavailable":
            capture["preview_state"]="unavailable"
            return result
        rows=contract["utterances"]
        files={fmt:Path(result["outputs"][fmt]).read_bytes() for fmt in ("srt","ass")}
        meta={"files":result["outputs"],"subtitles":result["stats"],
              "srt_cue_lineage":result["srt_cue_lineage"],"cue_lineage":result["cue_lineage"]}
        inv=render_inventory(contract,meta,files)
        require(all(inv["formats"][fmt]["state"]=="physical_events_reconciled" for fmt in files),"primary geometry not reconciled")
        groups={}
        for fmt,key in (("srt","srt_cue_lineage"),("ass","cue_lineage")):
            index=defaultdict(list)
            for line in result[key]:
                index[line["occurrence_id"]].append(line)
            groups[fmt]=index
        reasons={connected_units.uid(row):pressure_reason(row,groups,rows,cfg) for row in rows}
        clamp={connected_units.uid(row):pressure_reason(row,groups,rows,cfg,permit_clamp=True) for row in rows}
        expected=[uid for uid,reason in reasons.items() if reason=="eligible"][:pc.MAX_TARGETS]
        canonical=pc.from_render(rows,result,cfg)
        require(list(canonical)==expected,"diagnostic classifier disagrees with canonical")
        capture.update(preview_state="rendered",primary_physical={fmt:{"event_count":inv["formats"][fmt]["event_count"],"sha256":inv["formats"][fmt]["sha256"]} for fmt in files},
                       canonical_reasons=dict(Counter(reasons.values())),clamp_only_hypothesis_reasons=dict(Counter(clamp.values())),
                       new_clamp_only_owner_ids=[uid for uid,reason in clamp.items() if reason=="eligible" and reasons[uid]!="eligible"],
                       canonical_budget_count=len(canonical),per_owner_reasons=[{"id":uid,"canonical":reason,"clamp_only":clamp[uid]} for uid,reason in reasons.items()])
        return result
    # Interpose a read-only observer around the actual canonical scratch renderer.
    # No production module or output is edited. The original call still executes.
    with patch.object(pc,"render_subtitles",observe):
        budgets=pc.preview(c,c["utterances"],cfg,obs)
    require(budgets==old["primary_preview_budgets"],"primary nomination drift")
    require(sha(read_owned(root,"output/translated.contract.json"))==sha(raw),"historical contract changed")
    require(sha(read_owned(root,"output/subtitles.metadata.json"))==sha(metadata),"historical metadata changed")
    if obs_raw:
        require(sha(read_owned(root,"output/presentation.observations.json"))==sha(obs_raw),"historical presentation changed")
    return {"contract_sha256":sha(raw),"job":root.name,"schedule_requested":requested(cfg.schedule_aware_dwell),
            "canonical_budget_count":len(budgets),"inference_calls":0,
            "diagnostic_only":True,"diagnostic":capture or {"preview_state":"early_bypass"}}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--witness",type=Path,required=True)
    p.add_argument("--historical",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--old-environ",type=Path)
    p.add_argument("--new-environ",type=Path)
    a=p.parse_args()
    prior=evidence(a.archive)
    require(not any(a.output.resolve().is_relative_to(root.resolve()) for root in (a.witness,a.historical)),"output inside original")
    a.output.mkdir(mode=0o700,parents=False,exist_ok=False)
    failed=False
    for name,run in (("native",lambda:witness(a.witness,prior)),
                     ("environment",lambda:env_continuity(prior,a.old_environ,a.new_environ)),
                     ("c1-applicability",lambda:c1(a.historical,prior))):
        try:
            result=run()
        except Exception as exc:
            # Avoid exposing raw provider responses, paths or private text in errors.
            result={"state":"failed","error_type":type(exc).__name__,"error_sha256":sha(str(exc).encode())}
            failed=True
        with (a.output/(name+".json")).open("x") as f:
            json.dump(result,f,sort_keys=True,allow_nan=False)
            f.write("\n")
    return int(failed)


if __name__=="__main__":
    raise SystemExit(main())

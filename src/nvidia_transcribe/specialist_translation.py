"""Occurrence-owned specialist MT, explicit bounded fallback and receipt resume."""
from __future__ import annotations
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import time

from nvidia_transcribe import connected_units, source_captions
from nvidia_transcribe.semantic_context import literal_examples, current_row_context
from nvidia_transcribe.selected_models import MT, PACKAGES, LANGUAGES, digest, file_sha, hexid, require, selected_identity
from nvidia_transcribe.specialist_prompts import native_request
from nvidia_transcribe.specialist_runtime import run_mt

SCHEMA="specialist-translation-cache/v1"
RECEIPT_SCHEMA="specialist-mt-receipt/v1"
FAILED=frozenset({"length","invalid_text","context_overflow"})

def direction(source,target):
    from nvidia_transcribe.contract import normalize_language_code
    s=normalize_language_code(source)
    s={"zh-cn":"zh","zh-hans":"zh"}.get(s,s)
    require(target.strip().lower() in {"en","english"} and s in LANGUAGES,
            "Selected specialist MT is admitted only for French, Japanese and Chinese to English; other directions are not admitted")
    return s+"-en"

def native_source(row):
    return str(row.get("refined_text") or "").strip() or str(row.get("source_text") or "").strip()

def source_binding(row):
    # No source/owner/timing changes from the MT adapter.
    return {**connected_units.observation(row),"mt_source":native_source(row),
            "source_unit_ids":row.get("source_unit_ids"),"occurrence_span_ids":row.get("occurrence_span_ids"),
            "recognized_turn_ids":row.get("recognized_turn_ids"),
            "accepted_context":current_row_context(row),
            **({"source_caption_evidence":source_captions.row_evidence(row)}
               if source_captions.row_evidence(row) is not None else {})}

def make_request(uid,text,lang,examples):
    return {"task":"contextual" if examples else "direct","direction":lang,
            "owners":[{"id":uid,"source":text}],**({"examples":deepcopy(examples)} if examples else {})}

def validate_native_row(adapter,item,row):
    spec=MT[adapter];cap=spec["settings"]["max_tokens"]
    fields={"id","request_sha256","native_request_sha256","prompt_ids_sha256","input_tokens",
            "output_tokens","cache_tokens","finish_reason","stop_reason","text","state"}
    require(isinstance(row,dict) and set(row)==fields and row["id"]==item["id"]
            and row["request_sha256"]==digest(item["request"])
            and row["native_request_sha256"]==digest(native_request(adapter,item["request"],spec["id"],cap))
            and hexid(row["prompt_ids_sha256"]) and type(row["input_tokens"]) is int and row["input_tokens"]>0,
            "specialist_row_identity")
    overflow=row["input_tokens"]+cap>spec["settings"]["max_model_len"]
    if row["state"]=="context_overflow":
        require(overflow and all(row[k] is None for k in ("output_tokens","cache_tokens","finish_reason","stop_reason","text")),
                "specialist_overflow_binding")
        return
    require(not overflow and isinstance(row["text"],str) and type(row["output_tokens"]) is int
            and 0<=row["output_tokens"]<=cap and row["finish_reason"] in {"length","stop"}
            and (row["cache_tokens"] is None or type(row["cache_tokens"]) is int and 0<=row["cache_tokens"]<=row["input_tokens"])
            and (row["stop_reason"] is None or type(row["stop_reason"]) in {str,int}),
            "specialist_native_receipt_shape")
    expected=("length" if row["finish_reason"]=="length" else "invalid_text"
              if not row["text"].strip() or "<|plamo:" in row["text"] or row["output_tokens"]==0 else "succeeded")
    require(row["state"]==expected and (row["finish_reason"]!="length" or row["output_tokens"]==cap),
            "specialist_finish_binding")

def batch_receipt(adapter,batch):
    spec=MT[adapter]
    require(batch["identity"]==selected_identity(adapter) and batch["settings"]==spec["settings"]
            and batch["packages"]==PACKAGES and batch["gpu_restored"] is True
            and batch["device"]=="cuda:0" and batch["compute_capability"]=="12.0"
            and batch["torch_cuda"]=="13.0" and hexid(batch["worker_sha256"]) and hexid(batch["python_sha256"]),
            "specialist_batch_binding")
    return {"identity":batch["identity"],"settings":batch["settings"],"packages":batch["packages"],
            "device":batch["device"],"compute_capability":batch["compute_capability"],"torch_cuda":batch["torch_cuda"],
            "worker_sha256":batch["worker_sha256"],"python_sha256":batch["python_sha256"],
            "quantization_sha256":batch["quantization_sha256"],"gpu_restored":True,
            "batch_sha256":digest(batch)}

def receipt(adapter,item,row,batch):
    validate_native_row(adapter,item,row)
    require(batch["row_sha256_by_id"].get(row["id"])==digest(row),"specialist_batch_row_binding")
    body={"schema":RECEIPT_SCHEMA,"adapter":adapter,"native":deepcopy(row),"runtime":batch_receipt(adapter,batch)}
    return {**body,"sha256":digest(body)}

def validate_receipt(item,value,adapter):
    require(isinstance(value,dict) and set(value)=={"schema","adapter","native","runtime","sha256"}
            and value["schema"]==RECEIPT_SCHEMA and value["adapter"]==adapter
            and value["sha256"]==digest({k:v for k,v in value.items() if k!="sha256"}),"specialist_receipt_digest")
    rt=value["runtime"]
    require(rt["identity"]==selected_identity(adapter) and rt["settings"]==MT[adapter]["settings"]
            and rt["packages"]==PACKAGES and rt["device"]=="cuda:0" and rt["compute_capability"]=="12.0"
            and rt["torch_cuda"]=="13.0" and rt["gpu_restored"] is True and hexid(rt["batch_sha256"])
            and all(hexid(rt[k]) for k in ("worker_sha256","python_sha256","quantization_sha256")),
            "specialist_receipt_runtime")
    validate_native_row(adapter,item,value["native"])

def validate_entry(item,entry):
    require(isinstance(entry,dict) and set(entry)=={"request","binding","attempts"}
            and entry["request"]==item["request"] and entry["binding"]==item["binding"],
            "specialist_checkpoint_request")
    attempts=entry["attempts"]
    require(isinstance(attempts,list) and 1<=len(attempts)<=2,"specialist_attempt_count")
    validate_receipt(item,attempts[0],"hy_mt3_worker")
    if len(attempts)==2:
        require(attempts[0]["native"]["state"] in FAILED,"specialist_fallback_without_failure")
        validate_receipt(item,attempts[1],"plamo_worker")
    return attempts[-1] if attempts[-1]["native"]["state"]=="succeeded" else None

def atomic_private(path,doc):
    if path is None:return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix="."+path.name+".",dir=path.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as f:
            json.dump(doc,f,ensure_ascii=False,allow_nan=False,indent=2)
            f.flush();os.fsync(f.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)

def _code_signature():
    root=Path(__file__).parent
    return {name:file_sha(root/name) for name in ("selected_models.py","specialist_prompts.py",
        "specialist_rope.py","specialist_cache.py","specialist_profiles.py","_specialist_mt_worker.py","owned_model_unit.py","selected_gpu.py",
        "specialist_runtime.py","specialist_translation.py","source_captions.py")}

def translate_specialist(rows,*,source_language,config,glossary,resources,lifecycle,checkpoint_path,resume):
    from nvidia_transcribe.translation import is_english_source_to_english
    out=[dict(u) for u in rows]
    if is_english_source_to_english(source_language,config.target_language):
        for u in out:
            u["translated_text"]=str(u.get("source_text") or "").strip()
            u["translation_status"]="bypassed_same_language"
            u.pop("mt_receipt",None);u.pop("mt_receipt_sha256",None);u.pop("source_caption_mt",None)
        return out,{"backend":"specialist","status":"bypassed_same_language","total_utterances":len(out)}
    lang=direction(source_language,config.target_language)
    require(resources is not None and lifecycle is not None,"specialist_requires_configured_resources_and_lifecycle")
    primary=resources["primary_translation"];fallback=resources["fallback_translation"]
    require(primary.adapter=="hy_mt3_worker" and fallback.adapter=="plamo_worker"
            and (not config.resource_fingerprint or config.resource_fingerprint==primary.fingerprint()),
            "specialist_role_binding")
    signature=digest({"schema":SCHEMA,"code":_code_signature(),"primary":primary.fingerprint(),
        "fallback":fallback.fingerprint(),"language":lang,"glossary":glossary.digest(),
        "connected_hypotheses":config.connected_hypotheses})
    path=Path(checkpoint_path) if checkpoint_path else None
    cache={};batch_records={}
    if resume and path and path.is_file():
        doc=json.loads(path.read_text(encoding="utf-8"))
        if doc.get("schema")==SCHEMA and doc.get("signature")==signature:
            require(isinstance(doc.get("items"),dict),"specialist_checkpoint_shape")
            cache=dict(doc["items"])
            batch_records=dict(doc.get("batches") or {})
    items={};joints={};examples_by_uid={}
    caption_items=source_captions.mt_alternatives(out)
    def add(uid,req,binding,required):
        require(uid not in items,"specialist_duplicate_request")
        item={"id":uid,"request":req,"binding":binding,"required":required}
        item["key"]=digest({"signature":signature,"request":req,"binding":binding})
        items[uid]=item
    for i,u in enumerate(out):
        uid=connected_units.uid(u)
        require(uid and native_source(u),"specialist_empty_source_or_owner")
        u.pop("mt_receipt",None);u.pop("mt_receipt_sha256",None)
        u.pop("source_caption_mt",None)
        examples=literal_examples(u,glossary,out[max(0,i-2):i]+out[i+1:i+3])
        examples_by_uid[uid]=examples
        add(uid,make_request(uid,native_source(u),lang,examples),source_binding(u),True)
    for owner,cid,binding in caption_items:
        add(cid,make_request(cid,binding["literal"],lang,[]),binding,False)
    if config.connected_hypotheses:
        for group in connected_units.nominate(out):
            common={}
            for member in group:
                for ex in examples_by_uid[connected_units.uid(member)]:common.setdefault(ex["id"],ex)
            record=connected_units.request_record(group,list(common.values())[:4])
            cid=record["candidate_id"]
            add(cid,make_request(cid,record["joint_input"],lang,record["context_examples"]),record,False)
            joints[cid]=(group,record)
    entries={}
    for item in items.values():
        if item["key"] in cache:
            entry=cache[item["key"]]
            validate_entry(item,entry)
            for attempt in entry["attempts"]:
                key=attempt["runtime"]["batch_sha256"]
                require(key in batch_records and digest(batch_records[key])==key,"specialist_cached_batch_receipt")
                require(batch_receipt(attempt["adapter"],batch_records[key])==attempt["runtime"]
                        and batch_records[key]["row_sha256_by_id"].get(attempt["native"]["id"])==digest(attempt["native"]),
                        "specialist_cached_batch_row_binding")
            entries[item["id"]]=entry
    cache_hits=len(entries);batches=[];started=time.monotonic()

    def save():
        # Save after each complete owned batch. Failed/length receipts remain
        # evidence; no silent repeat of an attempted terminal fallback.
        for uid,entry in entries.items():cache[items[uid]["key"]]=entry
        atomic_private(path,{"schema":SCHEMA,"signature":signature,"items":cache,"batches":batch_records})

    def execute(resource,selected):
        if not selected:return
        reqs=[{"id":i["id"],"request":i["request"]} for i in selected]
        rows,batch=run_mt(resource,reqs,lifecycle)
        require([r["id"] for r in rows]==[i["id"] for i in selected],"specialist_batch_coverage")
        completed={}
        for item,row in zip(selected,rows,strict=True):
            old=entries.get(item["id"])
            v=receipt(resource.adapter,item,row,batch)
            attempts=([*old["attempts"],v] if old else [v])
            entry={"request":item["request"],"binding":item["binding"],"attempts":attempts}
            validate_entry(item,entry);completed[item["id"]]=entry
        entries.update(completed)
        batch_records[digest(batch)]=batch
        batches.append({"adapter":resource.adapter,"request_count":len(selected),
            "wall_s":batch["wall_s"],"batch_load_s":batch["batch_load_s"],"batch_infer_s":batch["batch_infer_s"],
            "sampled_owned_peak_mib":batch["sampled_owned_peak_mib"],"sample_count":batch["sample_count"],
            "gpu_restored":batch["gpu_restored"],"batch_sha256":digest(batch),
            "input_tokens":sum(r["input_tokens"] for r in rows),
            "output_tokens":sum(r["output_tokens"] or 0 for r in rows)})
        save()

    execute(primary,[i for i in items.values() if i["id"] not in entries])
    failed_primary=[i for i in items.values() if entries[i["id"]]["attempts"][0]["native"]["state"] in FAILED]
    # A failed optional connected hypothesis alone does not justify another
    # expensive model startup. Recover only failed units if a required owner failed.
    if any(i["required"] for i in failed_primary):
        execute(fallback,[i for i in failed_primary if len(entries[i["id"]]["attempts"])==1])
    results={uid:validate_entry(i,entries[uid]) for uid,i in items.items()}
    unresolved=[i for uid,i in items.items() if i["required"] and results[uid] is None]
    if unresolved:
        save()
        raise RuntimeError(f"Specialist MT incomplete for {len(unresolved)} required occurrence(s); retained native receipts; explicit fresh translation required for another attempt")
    for u in out:
        uid=connected_units.uid(u);entry=entries[uid];selected=results[uid]
        text=selected["native"]["text"]
        u["translated_text"]=u["machine_translated_text"]=text
        u["translation_status"]="translated_fallback" if selected["adapter"]=="plamo_worker" else "translated"
        u["mt_receipt"]=deepcopy(entry);u["mt_receipt_sha256"]=digest(entry)
    by_owner={connected_units.uid(r):r for r in out}
    for owner,cid,binding in caption_items:
        entry=entries[cid];selected=results[cid]
        by_owner[owner].setdefault("source_caption_mt",[]).append({**binding,"id":cid,
            "english":selected["native"]["text"] if selected is not None else None,
            "state":entry["attempts"][-1]["native"]["state"],"mt_receipt":deepcopy(entry),
            "mt_receipt_sha256":digest(entry)})
    for cid,(group,record) in joints.items():
        selected=results[cid]
        if selected is not None:
            entry=entries[cid]
            candidate={**record,"joint_mt":selected["native"]["text"],
                "joint_input_tokens":selected["native"]["input_tokens"],"mt_receipt":deepcopy(entry),
                "mt_receipt_sha256":digest(entry)}
            for member in group:member["translation_unit_candidate"]=candidate
    if joints:connected_units.groups(out)
    result={"backend":"specialist","lang_pair":lang,"primary":primary.fingerprint(),"fallback":fallback.fingerprint(),
        "configuration_sha256":signature,"total_utterances":len(out),"cache_hits":cache_hits,
        "source_order":[connected_units.uid(u) for u in out],
        "primary_failures":sum(i["required"] for i in failed_primary),
        "fallback_occurrences":sum(results[uid]["adapter"]=="plamo_worker" for uid,i in items.items() if i["required"]),
        "connected_candidate_count":sum(results[cid] is not None for cid in joints),
        "connected_candidates_unavailable":sum(results[cid] is None for cid in joints),
        "batches":batches,"retained_batch_receipts":{key:batch_records[key] for key in sorted({
            a["runtime"]["batch_sha256"] for entry in entries.values() for a in entry["attempts"]})},
        "elapsed_s":time.monotonic()-started}
    if caption_items:
        result["caption_alternative_count"]=len(caption_items)
        result["caption_alternative_unavailable"]=sum(results[cid] is None for _,cid,_ in caption_items)
    validate_translated_rows(out,result)
    return out,result

def validate_translated_rows(rows,summary,*,allow_viewing_overlay=False):
    """Offline validation of actual MT receipt lineage; no local assets needed."""
    if summary.get("backend")!="specialist" or summary.get("status")=="bypassed_same_language":return
    batch_records=summary["retained_batch_receipts"]
    require(isinstance(batch_records,dict) and all(digest(batch)==key for key,batch in batch_records.items()),
            "specialist_retained_batch_digest")
    def check_batches(entry):
        for attempt in entry["attempts"]:
            rt=attempt["runtime"];batch=batch_records.get(rt["batch_sha256"])
            require(batch is not None and batch_receipt(attempt["adapter"],batch)==rt
                    and batch["row_sha256_by_id"].get(attempt["native"]["id"])==digest(attempt["native"]),
                    "specialist_retained_batch_binding")
    lang=summary["lang_pair"]
    require(lang in {x+"-en" for x in LANGUAGES},"specialist_retained_direction")
    order=summary["source_order"]
    by_id={connected_units.uid(row):row for row in rows}
    require(len(by_id)==len(rows)==len(order) and set(by_id)==set(order),"specialist_retained_order_membership")
    if allow_viewing_overlay:
        historical=[]
        for uid in order:
            row=dict(by_id[uid])
            if (row.get("timestamp_provenance") or {}).get("timing_source")=="viewing_validation_overlay":
                interval=row.get("pre_overlay_mt_interval")
                require(isinstance(interval,list) and len(interval)==2,"specialist_pre_overlay_interval")
                row["source_start"],row["source_end"]=interval
            historical.append(row)
        rows=historical
    else:
        require(list(by_id)==order,"specialist_retained_order")
    seen=set()
    for row in rows:
        uid=connected_units.uid(row)
        require(uid not in seen,"specialist_retained_owner_duplicate");seen.add(uid)
        entry=row["mt_receipt"];req=entry["request"]
        require(row["mt_receipt_sha256"]==digest(entry) and req["direction"]==lang
                and req["owners"]==[{"id":uid,"source":native_source(row)}]
                and req["task"] in {"direct","contextual"},"specialist_retained_request")
        binding=source_binding(row)
        selected=validate_entry({"id":uid,"request":req,"binding":binding},entry)
        check_batches(entry)
        require(selected is not None and row["machine_translated_text"]==selected["native"]["text"],
                "specialist_retained_machine_translation")
    expected=source_captions.mt_alternatives(rows)
    observed=[]
    for row in rows:
        for v in row.get("source_caption_mt",[]):
            observed.append((row["id"],v["id"],{k:v[k] for k in ("schema","owner","source_evidence_sha256","candidate_id","literal")}))
            entry=v["mt_receipt"];cid=v["id"]
            require(v["mt_receipt_sha256"]==digest(entry),"caption_mt_receipt_digest")
            selected=validate_entry({"id":cid,"request":make_request(cid,v["literal"],lang,[]),
                "binding":observed[-1][2]},entry)
            check_batches(entry)
            require(v["state"]==entry["attempts"][-1]["native"]["state"]
                    and v["english"]==(selected["native"]["text"] if selected else None),
                    "caption_mt_selected_literal")
    require(observed==expected and summary.get("caption_alternative_count",0)==len(expected)
            and summary.get("caption_alternative_unavailable",0)==sum(
                v["english"] is None for row in rows for v in row.get("source_caption_mt",[])),
            "caption_mt_inventory")
    for indices in connected_units.groups(rows) if rows else []:
        candidate=rows[indices[0]].get("translation_unit_candidate")
        if candidate is None:continue
        entry=candidate["mt_receipt"];cid=candidate["candidate_id"]
        binding=connected_units.request_record([rows[i] for i in indices],candidate["context_examples"])
        req=make_request(cid,candidate["joint_input"],lang,candidate["context_examples"])
        require(candidate["mt_receipt_sha256"]==digest(entry),"specialist_retained_joint_digest")
        selected=validate_entry({"id":cid,"request":req,"binding":binding},entry)
        check_batches(entry)
        require(selected is not None and candidate["joint_mt"]==selected["native"]["text"]
                and candidate["joint_input_tokens"]==selected["native"]["input_tokens"],"specialist_retained_joint_receipt")

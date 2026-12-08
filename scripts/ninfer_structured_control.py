"""Evaluation-only NInfer control executed under the immutable #60 source.

No active production adapter is restored. Current-source decoding happens
offline, in a separate process, after the owned historical native session.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import tomllib
from unittest.mock import patch

HISTORICAL = "0ce7b9090ab4982a17c530f9eaae772b4bba3be7"
TREE = "d6a614ab571eb31b033b98c34e86e1eddb29cbf8"
NROOT = Path("/workspace/ninfer-qwen4")
CONFIG = NROOT / "qwen4-d7-vl.toml"
ENGINE = NROOT / "build/rtx5090-release/apps/ninfer-serve"
MODEL = Path("/workspace/models/neroued-Qwen4-35B-A3B-NInfer/qwen4_35b_a3b.ninfer")
URL = "http://127.0.0.1:8001/v1/messages"
CONTROLS = {"cap":8192,"thinking_budget":1024,"effort":"xhigh","temperature":0,"retry":False}
BASALT_ORDER = [("ja","B"),("ja","D"),("zh","D"),("zh","B")]
NINFER_ORDER = [("zh","B"),("zh","D"),("ja","D"),("ja","B")]
WIRE = {
    ("ja","B"):"940e70739dd6fbbe87efab715a6bc1f2f6be1dcee0aaad59210110de1bbf12c3",
    ("ja","D"):"10afc3d2308b9b978df7d897fb14688114c2a8147b9e9a17e717bb36ed3461cc",
    ("zh","B"):"451a68fc5418c3a3066c4566e4c9dc86fe907b74e4e9626ce5f4b28816f49087",
    ("zh","D"):"1797757c79d3fca04a639f36b1de3d4d31ae4ec80c616d3de35d7064fdbce51e",
}
# Operator-supplied current installed configuration, not historical tuning.
# Compare parsed TOML values, not whitespace/comments. The native lifecycle's
# only allowed derivative change is logging.request_jsonl.
CURRENT_CONFIG = {
    "model":{"path":str(MODEL),"vision":True},
    "engine":{"device":0,"max_context":262144,"kv_dtype":"int8",
              "linear_state_dtype":"fp32","ple_placement":"disk","context_capacity":"auto",
              "memory_headroom":"3GiB","prefill_chunk":2048,"cuda_graph":True,"max_concurrency":1},
    "context_cache":{"prefix_reuse":True,"checkpoint_interval":16384,"host_capacity":"0B"},
    "speculative":{"backend":"dflash2","draft_tokens":7,"proposal_head":"full","length_policy":"adaptive"},
    "generation":{"max_tokens":32768,"thinking_budget":16384,"thinking":"model","preserve_thinking":"model"},
    "server":{"host":"127.0.0.1","port":8001,"model_id":"chat"},
    "logging":{"level":"info","stats_interval":"5s","request_jsonl":str(NROOT/"qwen4-d7-vl-requests.jsonl")},
}
LIMIT = 4
TIMEOUT_S = 120
ADMISSION_S = 600


def sha(data):
    return hashlib.sha256(data).hexdigest()


def unique(pairs):
    result = {}
    for k,v in pairs:
        if k in result:
            raise ValueError("Duplicate JSON key")
        result[k] = v
    return result


def read(data):
    return json.loads(data,object_pairs_hook=unique)


def dump(value):
    return json.dumps(value,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(",",":")).encode()


def exact_file(path,identity):
    path=Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_mode & 0o077:
        raise ValueError("Expected private regular evidence file")
    data=path.read_bytes()
    if sha(data)!=identity:
        raise ValueError("Frozen file hash mismatch")
    return data


def write(path,value):
    path=Path(path)
    data=value if isinstance(value,bytes) else dump(value)+b"\n"
    fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,"wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    sync_parent(path)


def sync_parent(path):
    fd=os.open(Path(path).parent,os.O_DIRECTORY|os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)


def new_root(path):
    path=Path(path).absolute()
    parent=path.parent.resolve(strict=True)
    if any((p/".git").exists() for p in (parent,*parent.parents)):
        raise ValueError("Evaluation root must be outside Git")
    path=parent/path.name
    path.mkdir(mode=0o700)
    return path


def tasks_from_plan(plan):
    if (plan["schema"]!="nemovox-structured-developmental-diagnostic/v1"
            or plan["controls"]!=CONTROLS or plan["call_limit"]!=LIMIT
            or plan["scope"]!="blinded_model_mediated_text_relative_only"):
        raise ValueError("Wrong current frozen plan")
    rows=plan["schedule"]
    if [(r["language"],r["arm"]) for r in rows]!=BASALT_ORDER:
        raise ValueError("Wrong frozen B/D order")
    indexed={}
    for seq,row in enumerate(rows,1):
        key=(row["language"],row["arm"])
        if (set(row)!={"sequence","language","request_sha256","owners","arm","input","wire_sha256"}
                or row["sequence"]!=seq or row["owners"]!={"ja":12,"zh":11}[key[0]]
                or row["wire_sha256"]!=WIRE[key]
                or set(row["input"])!={"messages","schema"}):
            raise ValueError("Unexpected frozen request identity")
        indexed[key]=row
    return [{**indexed[k],"sequence":i,"basalt_wire_sha256":indexed[k]["wire_sha256"]}
            for i,k in enumerate(NINFER_ORDER,1)]


def admit_current_config(text):
    config=tomllib.loads(text)
    # Exact types as well as values; Python equality alone aliases bool/int.
    if dump(config)!=dump(CURRENT_CONFIG):
        raise ValueError("Nominated current NInfer launch settings differ")
    return config


def expected_body(arm):
    # Exact projection of historical NInferMessagesTextClient.complete for
    # this text-only campaign. Validate actual HTTP bytes before dispatch.
    messages=arm["messages"]
    if (not isinstance(messages,list) or not messages or
            any(set(m)!={"role","content"} or not isinstance(m["content"],str)
                or m["role"] not in ("system","user","assistant") for m in messages)):
        raise ValueError("Expected text-only fixed messages")
    end=0
    while end<len(messages) and messages[end]["role"]=="system": end+=1
    if end==len(messages) or any(m["role"]=="system" for m in messages[end:]):
        raise ValueError("Invalid system prefix")
    body={"model":"chat","max_tokens":8192,"temperature":0.0,"messages":messages[end:]}
    if end: body["system"]="\n\n".join(m["content"] for m in messages[:end])
    body["thinking"]={"type":"enabled","budget_tokens":1024}
    body["output_config"]={"effort":"xhigh","format":{"type":"json_schema","schema":arm["schema"]}}
    return body


def verify_normalized(raw,reply):
    native=read(raw)
    diag=reply["_client_request_diagnostics"]
    attempts=diag["completion_attempts"]
    if (native.get("type")!="message" or native.get("model")!="chat"
            or not isinstance(native.get("id"),str) or not native["id"]
            or native["stop_reason"] not in ("end_turn","max_tokens","stop_sequence","model_context_window_exceeded")
            or diag["protocol"]!="ninfer_anthropic_messages" or len(attempts)!=1):
        raise ValueError("Unverified native terminal")
    att=attempts[0]
    adapter_digest=sha(json.dumps(native,ensure_ascii=False,sort_keys=True).encode())
    if (att["response_sha256"]!=adapter_digest or att["response_id"]!=native["id"] or att["usage"]!=native["usage"]
            or att["stop_reason"]!=native["stop_reason"] or att["max_tokens"]!=8192
            or att["thinking_budget_sent"]!=1024 or att["reasoning_effort_sent"]!="xhigh"
            or att["response_format_sent"] is not True):
        raise ValueError("Native terminal controls/identity mismatch")
    blocks=native["content"]
    if not isinstance(blocks,list) or any(not isinstance(b,dict) or b.get("type") not in ("text","thinking") for b in blocks):
        raise ValueError("Unexpected native response blocks")
    expected_text="".join(b["text"] for b in blocks if b["type"]=="text")
    expected_stop="stop" if native["stop_reason"] in ("end_turn","stop_sequence") else "length"
    choices=reply["choices"]
    if len(choices)!=1 or choices[0]["message"]["content"]!=expected_text or choices[0]["finish_reason"]!=expected_stop:
        raise ValueError("Native text projection mismatch")
    usage=native["usage"]
    for k in ("input_tokens","output_tokens"):
        if type(usage.get(k)) is not int or usage[k]<0:
            raise ValueError("Invalid native usage")
    cached=usage.get("cache_read_input_tokens")
    if cached is not None and (type(cached) is not int or cached<0):
        raise ValueError("Invalid native cached usage")
    if usage["output_tokens"]>8192:
        raise ValueError("Completion cap exceeded")
    return {"response_id":native["id"],"stop_reason":native["stop_reason"],"usage":usage,
            "response_sha256":sha(raw),"adapter_response_sha256":att["response_sha256"],
            "max_tokens":8192,"thinking_budget_sent":1024,"reasoning_effort_sent":"xhigh",
            "response_format_sent":True,"protocol":diag["protocol"]}


def execute_one(client,task,expected_bytes,dest,seen_ids,guard):
    import httpx
    dest.mkdir(mode=0o700)
    write(dest/"planned-input.json",task)
    original_send=httpx.Client.send
    attempted=False
    reply_bytes=None
    elapsed=None
    pending=dest/"native-inflight.json"
    def send(http,request,*args,**kwargs):
        nonlocal attempted,reply_bytes,elapsed
        if attempted or request.method!="POST" or str(request.url)!=URL or request.content!=expected_bytes:
            raise ValueError("Unexpected physical NInfer request")
        guard()
        attempted=True
        write(dest/"request.http.json",request.content)
        write(pending,{"request_sha256":sha(request.content),"sequence":task["sequence"],"state":"uncertain_until_terminal"})
        start=time.monotonic()
        response=original_send(http,request,*args,**kwargs)
        reply_bytes=response.read()
        elapsed=time.monotonic()-start
        write(dest/"response.http.json",reply_bytes)
        write(dest/"http-status.json",{"status":response.status_code,"wall_s":elapsed})
        if response.status_code!=200:
            raise ValueError("Native HTTP failure; no retry")
        return response
    with patch.object(httpx.Client,"send",send):
        reply=client.complete(messages=task["input"]["messages"],max_tokens=8192,
              temperature=0.0,thinking_budget=1024,reasoning_effort="xhigh",
              strict_reasoning_effort=True,response_format={"type":"json_schema","schema":task["input"]["schema"]},
              stop_on_whitespace_loop=True)
    if not attempted or reply_bytes is None:
        raise ValueError("No observed physical request/response")
    guard()
    write(dest/"normalized-response.json",reply)
    att=verify_normalized(reply_bytes,reply)
    if att["response_id"] in seen_ids:
        raise ValueError("Duplicate native response identity")
    seen_ids.add(att["response_id"])
    att.update(sequence=task["sequence"],language=task["language"],arm=task["arm"],
               request_sha256=sha(expected_bytes),basalt_wire_sha256=task["basalt_wire_sha256"],
               wall_s=elapsed,correlation="owned_http_exchange_and_native_response_id")
    write(dest/"native-terminal.json",att)
    pending.unlink()
    sync_parent(pending)
    return att


def git(root,*args):
    return subprocess.check_output(["git","-C",str(root),*args],text=True).strip()


def historical_modules(root):
    # Never import retired modules from the active tree or site-packages.
    from nvidia_transcribe import model_resources, resource_lifecycle, qwen4_runtime, ninfer_messages_client, specialist_runtime, owned_model_unit
    if git(root,"rev-parse","HEAD")!=HISTORICAL or git(root,"rev-parse","HEAD^{tree}")!=TREE:
        raise ValueError("Wrong immutable historical control")
    subprocess.run(["git","-C",str(root),"diff","--quiet","HEAD","--"],check=True)
    for module in (model_resources,resource_lifecycle,qwen4_runtime,ninfer_messages_client,specialist_runtime,owned_model_unit):
        if not Path(module.__file__).resolve().is_relative_to(root/"src/nvidia_transcribe"):
            raise ValueError("Wrong historical module import")
    return model_resources,resource_lifecycle,qwen4_runtime,ninfer_messages_client,owned_model_unit


def preserve_native_logs(manager,output,guard):
    # Old owned lifecycle cleans its successful scratch on release. Copy only
    # the actual journal-bound private derivative/logs while ownership is live.
    guard()
    journal=read(manager.selected_journal.read_bytes())
    cfg=Path(journal["argv"][2]).resolve(strict=True)
    if journal["argv"][1]!="--config" or cfg.name!="selected.toml" or cfg.parent.parent!=Path("/workspace"):
        raise ValueError("Unexpected owned NInfer derivative")
    parsed=tomllib.loads(cfg.read_text())
    original=admit_current_config(CONFIG.read_text())
    original.setdefault("logging",{})["request_jsonl"]=str(cfg.parent/"requests-private.jsonl")
    if dump(parsed)!=dump(original):
        raise ValueError("NInfer config derivative changed more than private log")
    write(output/"effective-config.toml",cfg.read_bytes())
    write(output/"owned-unit.json",journal)
    inventory={}
    for name in ("requests-private.jsonl","worker-private.log"):
        path=cfg.parent/name
        if path.is_file() and not path.is_symlink():
            data=path.read_bytes()
            write(output/name,data)
            inventory[name]={"bytes":len(data),"sha256":sha(data)}
        else:
            inventory[name]={"status":"unavailable"}
    write(output/"native-log-inventory.json",inventory)


def run(args):
    import httpx
    hist=Path(args.historical_root).resolve(strict=True)
    current=Path(__file__).resolve().parents[1]
    plan=read(exact_file(args.plan,args.plan_sha256))
    if git(current,"rev-parse","HEAD")!=plan["execution"]["commit"]:
        raise ValueError("Plan/current source mismatch")
    subprocess.run(["git","-C",str(current),"diff","--quiet","HEAD","--"],check=True)
    tasks=tasks_from_plan(plan)
    mr,life,qr,nc,unit=historical_modules(hist)
    engine=Path(args.engine)
    actual_engine=engine.resolve(strict=True)
    if (not engine.is_absolute() or not actual_engine.is_relative_to(NROOT.resolve(strict=True))
            or not actual_engine.is_file() or not os.access(actual_engine,os.X_OK)):
        raise ValueError("Expected actual installed NInfer executable under nominated checkout")
    resource=mr.ModelResource(name="qwen4_local",adapter="ninfer_qwen4",model="chat",
               endpoint="http://127.0.0.1:8001/v1",engine_path=str(engine),
               runtime_config_path=str(CONFIG),runtime_cwd=str(NROOT),checkpoint_path=str(MODEL))
    snapshot=qr.Qwen4Snapshot.observe(resource)
    # Observe the user's current install, not the historical artifact hash.
    # Reuse only the historical *application* transport and lifecycle.
    admit_current_config(snapshot.config_text)
    lock=Path(args.lock).resolve(strict=True)
    st=lock.stat()
    if not lock.is_file() or st.st_uid!=os.getuid() or st.st_mode&0o077:
        raise ValueError("Wrong cooperative lock")
    manager=life.ModelLifecycle(config_path=args.lifecycle_config,lock_path=lock)
    if manager.selected_journal.exists() or unit.listeners(8001) or unit.listeners(18081):
        raise ValueError("Resource already occupied or unresolved; do not adopt")
    lifecycle_sha=sha(Path(args.lifecycle_config).read_bytes())
    if lifecycle_sha!="801694bacc872457a91688e091a5c2dc001f5e2765a26f2d31d973c0d845392f":
        raise ValueError("Lifecycle config drift")
    expected=[httpx.Request("POST",URL,json=expected_body(t["input"])).content for t in tasks]
    receipt={"schema":"nemovox-ninfer-structured-preflight/v1","historical":HISTORICAL,"tree":TREE,
             "candidate":plan["execution"]["commit"],"plan_sha256":args.plan_sha256,
             "runtime":snapshot.receipt(),"nominated_config_values_sha256":sha(dump(CURRENT_CONFIG)),
             "lock_device_inode":[st.st_dev,st.st_ino],
             "lifecycle_sha256":lifecycle_sha,
             "wire":[{"sequence":t["sequence"],"language":t["language"],"arm":t["arm"],
                      "basalt_wire_sha256":t["basalt_wire_sha256"],"ninfer_wire_sha256":sha(b)}
                     for t,b in zip(tasks,expected,strict=True)]}
    if args.execute:
        if not args.preflight or not args.preflight_sha256:
            raise ValueError("Exact NInfer preflight required")
        if receipt!=read(exact_file(args.preflight,args.preflight_sha256)):
            raise ValueError("NInfer runtime/input drift since preflight")
    output=new_root(args.output)
    write(output/"preflight.json",receipt)
    if not args.execute:return 0
    started=time.monotonic();completed=[];released=False;preserved=False
    try:
        if unit.gpu_free()<27000:
            raise ValueError("Insufficient actual free GPU capacity")
        with manager.endpoint(resource,qwen_snapshot=snapshot) as guard:
            client=nc.NInferMessagesTextClient(base_url=resource.endpoint,model="chat",
                  timeout_s=TIMEOUT_S,reasoning_effort="xhigh",owned_local_model=True,
                  owner_guard=guard,context_limit=snapshot.context_limit)
            seen=set()
            try:
                for task,b in zip(tasks,expected,strict=True):
                    if time.monotonic()-started>=ADMISSION_S:
                        raise TimeoutError("Campaign admission ceiling")
                    att=execute_one(client,task,b,output/f"attempt-{task['sequence']:02d}",seen,guard)
                    completed.append(att)
            finally:
                # Preserve original owned log and derivative even on partial
                # execution. If the guard fails, the historical lifecycle
                # retains its failed private root; do not guess its contents.
                preserve_native_logs(manager,output,guard)
        released=True
        snapshot.check()
        if unit.listeners(8001) or manager.selected_journal.exists():
            raise ValueError("NInfer release not verified")
        final=lock.stat()
        if [final.st_dev,final.st_ino]!=receipt["lock_device_inode"] or sha(Path(args.lifecycle_config).read_bytes())!=lifecycle_sha:
            raise ValueError("Lifecycle identity changed")
        exact_file(args.plan,args.plan_sha256)
        preserved=True
    finally:
        write(output/"execution-summary.json",{"historical":HISTORICAL,"candidate":plan["execution"]["commit"],
              "plan_sha256":args.plan_sha256,"runtime":snapshot.receipt(),"completed":completed,
              "expected_calls":LIMIT,"selected_model_stages":manager.selected_stages,
              "managed_scope_exited_cleanly":released,"frozen_inputs_reverified":preserved,
              "wall_s":time.monotonic()-started,"independent_quality_assessed":False,
              "production_admission":False})
    return 0 if released and preserved and len(completed)==LIMIT else 1


def decode(args):
    # Current source only. Do not import historical runtime modules here.
    from scripts.semantic_evidence import admit_source
    from scripts import comparison_order_diagnostic as transport
    from scripts import novel_comparison as novel
    from nvidia_transcribe.review_execution import comparison_ownership,keyed_decisions
    root=Path(__file__).resolve().parents[1]
    plan=read(exact_file(args.plan,args.plan_sha256))
    execution=admit_source(root,plan["execution"]["commit"])
    tasks=tasks_from_plan(plan)
    source=Path(args.native_output)
    summary=read((source/"execution-summary.json").read_bytes())
    preflight=read((source/"preflight.json").read_bytes())
    if (summary["historical"]!=HISTORICAL or summary["candidate"]!=execution["commit"]
            or summary["plan_sha256"]!=args.plan_sha256 or preflight["plan_sha256"]!=args.plan_sha256
            or summary["runtime"]!=preflight["runtime"]):
        raise ValueError("Wrong NInfer execution receipt")
    out=new_root(args.output)
    records=[]
    for i,att in enumerate(summary["completed"]):
        task=tasks[i]
        dest=source/f"attempt-{i+1:02d}"
        if ((dest/"native-inflight.json").exists() or read((dest/"planned-input.json").read_bytes())!=task
                or read((dest/"native-terminal.json").read_bytes())!=att
                or (att["sequence"],att["language"],att["arm"])!=(task["sequence"],task["language"],task["arm"])):
            raise ValueError("NInfer terminal/plan mismatch")
        req=(dest/"request.http.json").read_bytes()
        raw=(dest/"response.http.json").read_bytes()
        response=read((dest/"normalized-response.json").read_bytes())
        if (read(req)!=expected_body(task["input"]) or sha(req)!=att["request_sha256"]
                or sha(req)!=preflight["wire"][i]["ninfer_wire_sha256"]
                or sha(raw)!=att["response_sha256"]):
            raise ValueError("Actual NInfer wire mismatch")
        checked=verify_normalized(raw,response)
        if any(att[k]!=v for k,v in checked.items()):
            raise ValueError("NInfer terminal mismatch")
        # Derive ownership using the exact frozen B schema for both arms.
        base=next(t["input"]["schema"] for t in tasks if t["language"]==task["language"] and t["arm"]=="B")
        if task["arm"]=="D" and task["input"]["schema"]!=novel.structured_schema(base):
            raise ValueError("Wrong structured schema")
        aliases,_,members=comparison_ownership(read(task["input"]["messages"][-1]["content"]),base)
        error=None;extended={};decisions={}
        try:
            if task["arm"]=="D":
                decisions,extended=novel.decode_structured(response,aliases,task["input"]["schema"])
            else:
                decisions=keyed_decisions(response,aliases)
        except (ValueError,KeyError,TypeError,IndexError) as exc:
            error=type(exc).__name__
        record={"stack":"ninfer","sequence":task["sequence"],"language":task["language"],"arm":task["arm"],
                "aliases":aliases,"members":members,"decoded":decisions,"extended_findings":extended,
                "state":"complete" if error is None else "invalid_terminal","validation_error_type":error,
                "native_attempt":att,"normalized_response_sha256":transport.digest(response["choices"])}
        write(out/f"decision-{i+1:02d}.json",record)
        records.append(record)
    write(out/"decisions.json",{"execution":execution,"records":records,
          "complete":len(records)==LIMIT and all(r["state"]=="complete" for r in records)})
    return 0 if len(records)==LIMIT and all(r["state"]=="complete" for r in records) else 1


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--plan",required=True)
    p.add_argument("--plan-sha256",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--historical-root")
    p.add_argument("--engine",default=str(ENGINE))
    p.add_argument("--lock")
    p.add_argument("--lifecycle-config")
    p.add_argument("--preflight")
    p.add_argument("--preflight-sha256")
    p.add_argument("--execute",action="store_true")
    p.add_argument("--native-output")
    args=p.parse_args()
    if args.native_output:
        if args.execute:p.error("Offline decode cannot execute")
        return decode(args)
    if not all((args.historical_root,args.lock,args.lifecycle_config)):
        p.error("Historical root, actual shared lock and lifecycle config required")
    return run(args)


if __name__=="__main__":
    raise SystemExit(main())

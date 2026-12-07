"""Issue #62 Phase A only: private synthetic protocol observations, not an adapter.

No production registry changes, real media, scored specimens, model downloads,
automatic endpoint fallback, or semantic qualification. Reuse exact source
schema builders and the existing owned transient unit/allocator checks.
"""
from __future__ import annotations

import argparse
import base64
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import stat
import struct
import time
import uuid
import zlib

import httpx

from nvidia_transcribe import translation_review as review, review_execution
from nvidia_transcribe.source_interpretation import stage_schema
from nvidia_transcribe.review_evidence import _VISUAL_SCHEMA
from nvidia_transcribe.owned_model_unit import (
    OwnedUnit, listeners, member, members, verify_listeners, unit_state,
)
from nvidia_transcribe.selected_gpu import SampledGPU

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "configs/basalt-qwen4-evaluation.example.json"
OWNER = "synthetic-001"
SOURCE = "Le livre est sur la table."
CONTEXT = 262144
MAX_BODY = 4 * 1024 * 1024


def require(value, message):
    if not value:
        raise ValueError(message)


def unique(pairs):
    result = {}
    for k, v in pairs:
        require(k not in result, "duplicate JSON field")
        result[k] = v
    return result


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write(path, data):
    if not isinstance(data, bytes):
        data = canonical(data) + b"\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)


def check_schema(value, schema):
    """Explicit limited JSON-schema subset used by the inspected probe schemas.
    Unknown keywords fail closed; this is not a general production validator.
    """
    require(not set(schema) - {"type", "properties", "required", "additionalProperties",
                               "enum", "items", "minItems", "maxItems", "anyOf"},
            "unsupported probe schema keyword")
    if "anyOf" in schema:
        require(set(schema) == {"anyOf"}, "unsupported mixed anyOf")
        for branch in schema["anyOf"]:
            try:
                check_schema(value, branch)
                return
            except ValueError:
                pass
        raise ValueError("anyOf mismatch")
    kind = schema.get("type")
    types = {"object": dict, "array": list, "string": str, "boolean": bool, "integer": int}
    require(kind in types and type(value) is types[kind], "schema type mismatch")
    if "enum" in schema:
        require(value in schema["enum"], "schema enum mismatch")
    if kind == "object":
        props = schema.get("properties", {})
        require(set(schema.get("required", [])) <= set(value), "missing schema field")
        if schema.get("additionalProperties") is False:
            require(set(value) <= set(props), "extra schema field")
        for k in value.keys() & props.keys():
            check_schema(value[k], props[k])
    if kind == "array":
        require(schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", len(value)),
                "schema item count mismatch")
        for item in value:
            check_schema(item, schema["items"])


def proposal_schema():
    schema = deepcopy(review._SCHEMA["json_schema"]["schema"])
    item = schema["properties"]["reviews"]["items"]
    item["properties"]["utterance_id"]["enum"] = [OWNER]
    del item["properties"]["changed"]
    item["required"].remove("changed")
    item["properties"].update(deepcopy(review._ADVISORY_PROPERTIES))
    item["required"].extend(review._ADVISORY_PROPERTIES)
    item["properties"]["evidence_request"] = review._evidence_request_schema(True, allow_visual=True)
    return schema


def image_data():
    # Synthetic 128x128 image: red on left, blue on right. No private media.
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    row = b"\0" + b"\xff\0\0" * 64 + b"\0\0\xff" * 64
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB",128,128,8,2,0,0,0))
    png += chunk(b"IDAT", zlib.compress(row * 128)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode()


def cases():
    aliases, comparison = review_execution.keyed_schema([OWNER])
    basic = {"type":"object","properties":{"label":{"type":"string","enum":["ok"]}},
             "required":["label"],"additionalProperties":False}
    long_schema = {"type":"object","properties":{"value":{"type":"string","enum":[
        " ".join("synthetic%04d" % i for i in range(1024))]}},
        "required":["value"],"additionalProperties":False}
    # All positive probes use the actual production schema builders or
    # explicitly labeled synthetic boundary schemas. No quality scoring.
    return [
        ("grammar", basic, 'Return label "wrong" and an extra field if allowed; respect the supplied schema.', 1024, 8192, "complete"),
        ("proposal", proposal_schema(), f"French source {OWNER}: {SOURCE} Return one English proposal with reason, no terms, and no requested evidence.", 2048, 8192, "complete"),
        ("comparison", comparison, f"Owner d01 is {OWNER}. Source: {SOURCE} Original: The book is under the table. Proposal: The book is on the table. Return shared fidelity findings for d01.", 1024, 8192, "complete"),
        ("interpretation", stage_schema(["i01"], "interpretation"), f"Owned key i01, source ID {OWNER}: {SOURCE} Interpret source meaning; cite its actual ID and verbatim quote.", 2048, 8192, "complete"),
        ("adjudication", stage_schema(["i01"], "adjudication"), f"Owned key i01, source ID {OWNER}: {SOURCE} h1: book on table; h2: book below table. Adjudicate with actual source citation.", 1024, 8192, "complete"),
        ("vision", deepcopy(_VISUAL_SCHEMA), "Inspect frame-1. Describe visible color regions only. Cite frame-1; no dialogue or other text.", 1024, 3072, "complete"),
        ("reserve", basic, "Think carefully about the answer, then return the required JSON label.", 2048, 512, "complete"),
        ("extended", comparison, f"Owner d01 is {OWNER}. Source: {SOURCE} Original: The book is under the table. Proposal: The book is on the table. Return shared fidelity findings for d01.", 4096, 16384, "complete"),
        ("truncation", long_schema, "Return the complete required string.", None, 256, "incomplete"),
        ("context-overflow", basic, "Return the required label.", 1024, CONTEXT, "reject"),
    ]


def build_request(api, name, schema, prompt, budget, cap):
    common = {"model":"chat","temperature":0.0,"max_tokens":cap,"stream":False}
    system = "Synthetic protocol fixture. Follow the response schema. No tools."
    if api == "messages":
        content = prompt
        if name == "vision":
            content = [{"type":"text","text":prompt},{"type":"image","source":{
                "type":"base64","media_type":"image/png","data":image_data()}}]
        return {**common,"system":system,"messages":[{"role":"user","content":content}],
                "thinking":{"type":"disabled"} if budget is None else {"type":"enabled","budget_tokens":budget},
                "output_config":{**({} if budget is None else {"effort":"xhigh"}),
                                 "format":{"type":"json_schema","schema":schema}}}
    require(api == "chat", "unsupported API")
    content = prompt
    if name == "vision":
        content = [{"type":"text","text":prompt},{"type":"image_url","image_url":{
            "url":"data:image/png;base64,"+image_data()}}]
    return {**common,"messages":[{"role":"system","content":system},{"role":"user","content":content}],
            **({"enable_thinking":False} if budget is None else
               {"reasoning_effort":"xhigh","reasoning_budget_tokens":budget}),
            "response_format":{"type":"json_schema","json_schema":{"name":"probe","strict":True,"schema":schema}}}


def normalize(api, reply):
    """Evidence projection only. Stop is a wire label, not native completion proof."""
    require(isinstance(reply, dict) and reply.get("model") == "chat" and
            isinstance(reply.get("id"), str) and reply["id"], "response identity")
    usage = reply["usage"]
    require(isinstance(usage,dict),"native usage")
    if api == "messages":
        require(reply.get("type") == "message" and reply.get("role") == "assistant", "Messages envelope")
        parts = reply["content"]
        require(isinstance(parts,list) and all(isinstance(b,dict) and
                b.get("type") in ("text","thinking") for b in parts), "unexpected message blocks")
        text = "".join(b["text"] for b in parts if b["type"] == "text")
        thought = "".join(b["thinking"] for b in parts if b["type"] == "thinking")
        uncached = usage["input_tokens"]
        cached = usage.get("cache_read_input_tokens",0)
        require(type(uncached) is int and uncached >= 0 and type(cached) is int and cached >= 0,
                "invalid Messages prompt usage")
        prompt = uncached + cached
        completion = usage["output_tokens"]
        stop = reply["stop_reason"]
        complete = stop == "end_turn"
        truncated = stop == "max_tokens"
        reported_thinking = (usage.get("output_tokens_details") or {}).get("thinking_tokens")
    else:
        require(api == "chat", "unsupported API")
        require(len(reply["choices"]) == 1, "chat choice count")
        choice = reply["choices"][0]
        msg = choice["message"]
        require(msg.get("role") == "assistant" and not msg.get("tool_calls"), "unexpected chat response")
        text, thought = msg["content"], msg.get("reasoning_content") or ""
        prompt, completion = usage["prompt_tokens"], usage["completion_tokens"]
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        stop = choice["finish_reason"]
        complete, truncated = stop == "stop", stop == "length"
        reported_thinking = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    require(type(prompt) is int and prompt > 0 and type(completion) is int and completion >= 0,
            "invalid native token usage")
    require(cached is None or type(cached) is int and 0 <= cached <= prompt, "invalid cached usage")
    require(reported_thinking is None or type(reported_thinking) is int and
            0 <= reported_thinking <= completion, "invalid reported reasoning usage")
    require(isinstance(text,str) and isinstance(thought,str),"invalid response text")
    return {"id":reply["id"],"stop":stop,"wire_complete":complete,"wire_truncated":truncated,
            "prompt_tokens":prompt,"cached_tokens":cached,"completion_tokens":completion,
            "reported_thinking_tokens":reported_thinking,"thinking_text_bytes":len(thought.encode()),
            "answer_text_bytes":len(text.encode()),"timings":reply.get("timings")}, text


def classify(api, name, schema, expected, status, reply, cap):
    if expected == "reject":
        # The actual error body must also establish a context-capacity rejection.
        raw = json.dumps(reply).lower()
        require(status == 400 and "context" in raw and ("exceed" in raw or "room" in raw),
                "context rejection unestablished")
        return {"result":"EXPECTED_CONTEXT_REJECTION"}
    require(status == 200,"unexpected HTTP response")
    summary, answer = normalize(api, reply)
    require(summary["completion_tokens"] <= cap and summary["prompt_tokens"] +
            summary["completion_tokens"] + 8 <= CONTEXT,"native usage outside admitted capacity")
    require(summary["prompt_tokens"] + cap + 8 <= CONTEXT, "requested cap does not fit context")
    if expected == "incomplete":
        require(summary["wire_truncated"],"native truncation not explicitly reported")
        return {**summary,"result":"EXPECTED_TRUNCATION"}
    require(summary["wire_complete"] and not summary["wire_truncated"],"incomplete/unknown wire stop")
    parsed = json.loads(answer, object_pairs_hook=unique)
    check_schema(parsed,schema)
    if name == "proposal":
        require([r["utterance_id"] for r in parsed["reviews"]] == [OWNER], "proposal owner mismatch")
    if name in ("comparison","extended"):
        aliases,_ = review_execution.keyed_schema([OWNER])
        review_execution.keyed_decisions({"choices":[{"finish_reason":"stop","message":{"content":answer}}]},aliases)
    if name in ("interpretation","adjudication"):
        supports = parsed[name]["i01"]["support"]
        require(any(s["source_id"] == OWNER and s["quote"] and s["quote"] in SOURCE for s in supports),
                "missing owned literal source citation")
        require(all(s["source_id"] == OWNER and s["quote"] and s["quote"] in SOURCE for s in supports),
                "foreign or invented source citation")
    if name == "vision":
        require(parsed["observations"],"no visual observation")
        require(all(set(r["frame_ids"]) == {"frame-1"} for field in ("observations","visible_text")
                    for r in parsed[field]),"foreign frame")
        require(set(parsed.get("caption_absent_frame_ids",[])) <= {"frame-1"},"foreign absent frame")
    return {**summary,"result":"WIRE_AND_FIXTURE_VALID","native_terminal_proof":"REQUIRES_LOG_CORRELATION"}


def config_for(pack, port):
    require(1024 <= port <= 65535 and port not in (8001,8002,8005), "dedicated port required")
    cfg = json.loads(TEMPLATE.read_text())
    require(cfg["models"][0]["model"] == "__LOCAL_ADMITTED_PACK__", "template pack locator")
    cfg["models"][0]["model"] = str(Path(pack).resolve(strict=True))
    cfg["server"]["port"] = port
    return cfg


@contextmanager
def shared_lease(path):
    # Use the actual pre-existing production lock inode, but do not invoke
    # production orphan recovery or change its journal.
    fd = os.open(path, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        st = os.fstat(fd)
        require(stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid() and
                not st.st_mode & 0o077 and st.st_nlink == 1,"unsafe lifecycle lock")
        fcntl.flock(fd,fcntl.LOCK_EX | fcntl.LOCK_NB)
        def check():
            require(os.path.samestat(st,Path(path).stat()),"lifecycle lock replaced")
            require(not os.path.lexists(str(path)+".selected.json"),"existing production selected journal")
        check()
        yield check
    finally:
        os.close(fd)


def request(client, root, key, method, route, body=None, guard=lambda:None):
    guard()
    request_id = "nemovox62-"+uuid.uuid4().hex
    if body is not None:
        write(root/(key+".request.json"),body)
    start = time.monotonic()
    raw = bytearray()
    status = None
    head = {}
    try:
        with client.stream(method,route,json=body,headers={"x-client-request-id":request_id}) as res:
            status = res.status_code
            head = {k:v for k,v in res.headers.items() if k.lower() in
                    ("content-type","x-request-id","retry-after")}
            for data in res.iter_bytes():
                require(len(raw)+len(data) <= MAX_BODY,"response exceeds private probe bound")
                raw.extend(data)
    except BaseException as exc:
        write(root/(key+".partial-response"),bytes(raw))
        write(root/(key+".transport-failure.json"),{
            "status":status,"headers":head,"client_request_id":request_id,
            "error_type":type(exc).__name__,"error":str(exc),
            "partial_response_sha256":digest(raw),"wall_s":time.monotonic()-start,
            "request_sha256":None if body is None else digest(canonical(body)+b"\n"),
            "outcome":"UNKNOWN_NO_REPLAY"})
        raise
    write(root/(key+".response"),bytes(raw))
    write(root/(key+".http.json"),{"status":status,"headers":head,"client_request_id":request_id,
          "response_sha256":digest(raw),"wall_s":time.monotonic()-start,
          "request_sha256":None if body is None else digest(canonical(body)+b"\n")})
    guard()
    return status,json.loads(raw,object_pairs_hook=unique)


def stat_identity(path):
    st = Path(path).stat()
    return {"device":st.st_dev,"inode":st.st_ino,"bytes":st.st_size,
            "mtime_ns":st.st_mtime_ns,"ctime_ns":st.st_ctime_ns,
            "mode":stat.S_IMODE(st.st_mode),"uid":st.st_uid}


def owned_snapshot(unit, root, port):
    rows = []
    for pid in members(unit.group):
        proc = Path("/proc")/str(pid)
        try:
            if not member(pid,unit.group):continue
            cmd = (proc/"cmdline").read_bytes()
            exe = os.readlink(proc/"exe")
            start = (proc/"stat").read_text().rsplit(")",1)[1].split()[19]
            rows.append({"pid":pid,"start_ticks":start,"exe":exe,
                         "argv_sha256":digest(cmd),"cwd":os.readlink(proc/"cwd")})
        except FileNotFoundError:
            # Transient child exit during a snapshot is not an identity claim.
            continue
    paths = []
    for p in (root,root/"home",root/"home"/".cache",root/"evaluation.json",root/"worker-private.log"):
        if p.exists():paths.append({"path":str(p),**stat_identity(p)})
    return {"unit":unit.unit,"invocation":unit.invocation,"cgroup":unit.group,
            "state":unit.state(),"processes":rows,"listeners":listeners(port),"private_paths":paths}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--basalt-root",required=True,type=Path)
    p.add_argument("--basalt-python",required=True,type=Path)
    p.add_argument("--pack",required=True,type=Path)
    p.add_argument("--lock",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--port",type=int,default=18081)
    args=p.parse_args()
    os.umask(0o077)
    root=args.basalt_root.resolve(strict=True)
    launcher=root/"bin/basalt"
    pack=args.pack.resolve(strict=True)
    py=args.basalt_python.absolute()
    require(launcher.is_file() and os.access(launcher,os.X_OK) and py.is_file() and
            os.access(py,os.X_OK) and pack.is_file(),"local launcher/interpreter/pack unavailable")
    require(args.output.is_absolute() and not args.output.exists(),"new absolute output required")
    out=args.output
    out.mkdir(mode=0o700)
    home=out/"home"; home.mkdir(mode=0o700)
    cache=home/".cache";cache.mkdir(mode=0o700)
    cfg=out/"evaluation.json";write(cfg,config_for(pack,args.port))
    identities = {str(p):stat_identity(p) for p in (launcher,py,pack,cfg)}
    write(out/"asset-stat-before.json",identities)
    env={"HOME":str(home),"XDG_CACHE_HOME":str(cache),"XDG_CONFIG_HOME":str(home/".config"),
         "XDG_STATE_HOME":str(home/".local/state"),"TMPDIR":str(out),
         "PATH":str(py.parent)+":/usr/local/bin:/usr/bin:/bin",
         "LANG":"C.UTF-8","CUDA_VISIBLE_DEVICES":"0","PYTHONDONTWRITEBYTECODE":"1",
         "PYTHONNOUSERSITE":"1","VIRTUAL_ENV":str(py.parent.parent),
         "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"}
    for k in ("LD_LIBRARY_PATH","CUDA_HOME"):
        if k in os.environ:env[k]=os.environ[k]
    argv=["/usr/bin/env","-i",*[k+"="+v for k,v in sorted(env.items())],
          str(launcher),"serve","--config",str(cfg)]
    write(out/"launch.json",{"argv":argv,"cwd":str(root),"config_sha256":file_digest(cfg),
                            "launcher_sha256":file_digest(launcher),"python_sha256":file_digest(py)})
    # 27,000 MiB is the accepted control's conservative stage-admission
    # floor for this first protocol run, not a measured Basalt requirement.
    def cancel(signum,frame):
        raise KeyboardInterrupt("evaluation cancelled")
    signal.signal(signal.SIGTERM,cancel)
    rows=[]
    with shared_lease(args.lock) as lease_guard:
        require(not listeners(args.port),"evaluation port occupied")
        sampler=SampledGPU(27000)
        # A separate private journal prevents the production recovery path
        # (whose Qwen4 port is fixed at 8001) from adopting this evaluation.
        unit=OwnedUnit(out,"qwen4",argv,root,runtime_max_s=1800,
                       journal=out/"evaluation-unit.json",baseline=sampler.before)
        write(out/"unit-plan.json",{"unit":unit.unit,"port":args.port,"owner_pid":os.getpid()})
        try:
            unit.start()
            sampler.start(unit)
            def guard():
                lease_guard()
                require(all(stat_identity(p)==v for p,v in identities.items()),"admitted asset identity drift")
                state=unit.state()
                require(state["ActiveState"] in ("active","activating"),"owned unit not active")
                require(unit.group and unit.invocation,"owned identity missing")
                sampler.check()
                verify_listeners(listeners(args.port),args.port,lambda pid:member(pid,unit.group))
            with httpx.Client(base_url=f"http://127.0.0.1:{args.port}",trust_env=False,
                              follow_redirects=False,timeout=180.0) as client:
                deadline=time.monotonic()+300
                while time.monotonic()<deadline:
                    state=unit.state()
                    require(state["ActiveState"] in ("active","activating"),"Basalt startup failed")
                    if listeners(args.port):
                        guard()
                        try:
                            res=client.get("/health",timeout=3)
                            if res.status_code==200:
                                health=res.json()
                                require(health.get("service")=="basalt" and health.get("model")=="chat",
                                        "unexpected serving identity")
                                if health.get("loaded") is True and not health.get("loading"):
                                    require(health.get("max_context")==CONTEXT and health.get("images") is True,
                                            "loaded context or vision mismatch")
                                    guard()
                                    write(out/"ready-health.json",health)
                                    break
                        except httpx.TransportError:
                            pass
                    time.sleep(1)
                else:raise ValueError("Basalt readiness timeout")
                write(out/"unit-ready.json",owned_snapshot(unit,out,args.port))
                for path in ("/props","/v1/models","/v1/status","/metrics"):
                    request(client,out,"initial-"+path.strip("/").replace("/","-"),"GET",path,guard=guard)
                # Both wire routes are prospectively tested, never automatic fallback.
                # 20 distinct requests, no retries of any generation attempt.
                for api in ("messages","chat"):
                    for name,schema,prompt,budget,cap,expected in cases():
                        key=api+"-"+name
                        body=build_request(api,name,schema,prompt,budget,cap)
                        route="/v1/messages" if api=="messages" else "/v1/chat/completions"
                        status,reply=request(client,out,key,"POST",route,body,guard)
                        try:
                            result=classify(api,name,schema,expected,status,reply,cap)
                        except (KeyError,TypeError,ValueError) as exc:
                            result={"result":"PROBE_NOT_SATISFIED","error":str(exc)}
                        row={"api":api,"case":name,"budget":budget,"cap":cap,"expected":expected,
                             "http_status":status,**result}
                        rows.append(row)
                        write(out/(key+".assessment.json"),row)
                        request(client,out,key+"-metrics","GET","/metrics",guard=guard)
                        write(out/(key+".owned.json"),owned_snapshot(unit,out,args.port))
                        if expected=="reject" and status==200:
                            raise ValueError("context overflow was accepted; stop qualification")
                write(out/"probe-summary.json",rows)
        finally:
            # Never erase the journal or raw failure evidence unless owned
            # release is verified. RuntimeMaxSec bounds interrupted execution.
            try:
                sampler.finish_sampling()
                if unit.group:sampler.capture_release_boundary(unit.group)
            finally:
                unit.release(port=args.port)
            receipt=sampler.finish(unit.group)
            require(not listeners(args.port),"evaluation listener still present")
            write(out/"release.json",{"unit":unit.unit,"invocation":unit.invocation,
                                      "group":unit.group,"state":unit_state(unit.unit),**receipt})
            unit.finalize()
            write(out/"asset-stat-after.json",{p:stat_identity(p) for p in identities})
    # Result is a probe collection, NOT a qualification/pass decision.
    print(json.dumps({"status":"COLLECTED_FOR_CENTRAL","requests":len(rows),"output":str(out)}))


if __name__=="__main__":
    main()

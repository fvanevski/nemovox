"""Research-only Basalt Messages transport and bounded owned acquisition.

Never import from production CLI/Studio. The canonical review loop is the
consumer; native execution receipts, not wire stop labels, grant completion.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import threading
import time
import uuid

import httpx

from scripts import qualify_basalt_protocol as probe
from nvidia_transcribe.ninfer_messages_client import _normalize_messages, runaway_whitespace
from nvidia_transcribe.owned_model_unit import OwnedUnit, listeners, member, members, verify_listeners, unit_state
from nvidia_transcribe.resource_lifecycle import ResourceLifecycleError
from nvidia_transcribe.selected_gpu import SampledGPU

CONTEXT = 262144
SOURCE = "9671259991637107f107d73179b6fa2c7259a604"
TREE = "6483e35bfc58b1674ea445b26fbdeb4d1ded62b1"
ASSET_HASHES = {
    "launcher":"e3e0716bca6df981c42a91ed0d541576fca37c3c147b531c89de8647249e8b72",
    "vision":"6d115dfa635534c5eb5411cec7aabe947fb727b7d2897965f597c0c49f23628b",
    "python":"93a93f4c8af5ae6f127fb0310f923d5fab89eb7257a0b801eec2e44b3f199840",
    "pack":"713ac2fbcf8e6a97d252fa55feba7a2c21fd347e4c315ddcbc547cddcd8f646c",
}
PHASE_A_CONFIG = "ba29d36a562842fa79613fd92fde5a8711a550e8825519352cd4cae76146444f"
MAX_RESPONSE = 4 * 1024 * 1024
def require(ok, reason):
    if not ok:
        raise ResourceLifecycleError("basalt_research_admission", reason)


def private_dir(path):
    path = Path(path)
    st = path.lstat()
    require(stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid() and not st.st_mode & 0o077,
            "private directory required")


def git(root,*args):
    return subprocess.check_output(["git","-C",str(root),*args],text=True,timeout=30).strip()


@dataclass
class Install:
    root: Path
    python: Path
    pack: Path
    port: int
    lock: Path
    files: dict
    receipt: dict

    @classmethod
    def observe(cls,root,python,pack,port,lock):
        root=Path(root).resolve(strict=True)
        python=Path(python).absolute()
        pack=Path(pack).resolve(strict=True)
        lock=Path(lock).absolute()
        require(git(root,"rev-parse","HEAD")==SOURCE and git(root,"rev-parse","HEAD^{tree}")==TREE
                and not git(root,"status","--porcelain","--untracked-files=no"),
                "Basalt tracked source drift")
        paths={"launcher":root/"bin/basalt","vision":root/"bin/basalt-vision",
               "python":python,"pack":pack}
        files={}
        for name,path in paths.items():
            path=path.resolve(strict=True)
            require(path.is_file(),"missing admitted file")
            before=probe.stat_identity(path)
            actual=probe.file_digest(path)
            require(actual==ASSET_HASHES[name] and before==probe.stat_identity(path),
                    "Basalt asset drift: "+name)
            files[name]={"locator":str(paths[name]),"path":str(path),"sha256":actual,"stat":before}
        require(files["pack"]["stat"]["bytes"]==34384262390,"pack byte count")
        cfg=probe.config_for(pack,port)
        # A port change is an operational locator, not a policy change.
        reference=probe.config_for(pack,18081)
        require(probe.digest(probe.canonical(reference)+b"\n")==PHASE_A_CONFIG,
                "Phase A configuration drift")
        # Bind actual shipped/installed expert profiles rather than treating
        # a binary digest as proof of ancillary inputs. No pack conversion.
        profiles=root/"data/profiles"
        require(profiles.is_dir(),"expert profile root unavailable")
        for path in sorted(profiles.glob("*.prof")):
            resolved=path.resolve(strict=True)
            require(resolved.is_relative_to(root) and resolved.is_file(),"unsafe profile locator")
            before=probe.stat_identity(resolved)
            sha=probe.file_digest(resolved)
            require(before==probe.stat_identity(resolved),"profile drift")
            files["profile:"+path.name]={"locator":str(path),"path":str(resolved),"sha256":sha,"stat":before}
        require(any(k.startswith("profile:qwen4") for k in files),"Qwen4 profile inventory")
        packages=json.loads(subprocess.check_output([str(python),"-I","-c",
            "import importlib.metadata as m,json; print(json.dumps({d.metadata['Name']:d.version for d in m.distributions()},sort_keys=True))"],
            text=True,timeout=30))
        expected_packages={"Jinja2":"3.1.6","MarkupSafe":"3.0.3","numpy":"2.5.3","pillow":"12.3.0",
                           "psutil":"7.2.2","regex":"2026.9.10","safetensors":"0.8.0","PyYAML":"6.0.3"}
        lower={k.lower():v for k,v in packages.items()}
        require(all(lower.get(k.lower())==v for k,v in expected_packages.items()),"Basalt dependency drift")
        receipt={"schema":"nemovox-basalt-research-install/v1","packages":packages,"source":SOURCE,"tree":TREE,
                 "files":{n:{"sha256":v["sha256"],"bytes":v["stat"]["bytes"]}
                          for n,v in files.items()},"config":cfg,
                 "python":str(python),"root":str(root),"lock":str(lock),
                 "publisher_binding":"UNVERIFIED","binary_source_binding":"UNVERIFIED"}
        return cls(root,python,pack,port,lock,files,receipt)

    @property
    def identity(self):
        return probe.digest(probe.canonical(self.receipt))

    def check(self,source=False):
        for f in self.files.values():
            require(str(Path(f["locator"]).resolve(strict=True))==f["path"]
                    and probe.stat_identity(f["path"])==f["stat"],"admitted asset drift")
        if source:
            require(git(self.root,"rev-parse","HEAD")==SOURCE and
                    not git(self.root,"status","--porcelain","--untracked-files=no"),
                    "Basalt source drift")
            require({p.name for p in (self.root/"data/profiles").glob("*.prof")}==
                    {k.split(":",1)[1] for k in self.files if k.startswith("profile:")},
                    "expert profile inventory drift")
            packages=json.loads(subprocess.check_output([str(self.python),"-I","-c",
                "import importlib.metadata as m,json; print(json.dumps({d.metadata['Name']:d.version for d in m.distributions()},sort_keys=True))"],
                text=True,timeout=30))
            require(packages==self.receipt["packages"],"Basalt dependency inventory drift")


class Budget:
    """Charge a reservation before each physical POST, including retry."""
    def __init__(self,max_posts,max_reserved,seconds,*,campaign_deadline=None):
        self.max_posts=max_posts
        self.max_reserved=max_reserved
        self.deadline=min(time.monotonic()+seconds,
                          campaign_deadline if campaign_deadline is not None else float("inf"))
        self.posts=0
        self.reserved=0
        self.failed=None

    def check(self):
        require(self.failed is None,"poisoned evaluation: "+str(self.failed))
        require(time.monotonic()<self.deadline,"evaluation deadline")

    def charge(self,cap):
        self.check()
        require(type(cap) is int and 0<cap<=32768,"physical request cap")
        require(self.posts+1<=self.max_posts and self.reserved+cap<=self.max_reserved,
                "evaluation request reservation exhausted")
        self.posts+=1
        self.reserved+=cap

    def poison(self,exc):
        if self.failed is None:self.failed=type(exc).__name__+": "+str(exc)[:300]

    def receipt(self):
        return {"posts":self.posts,"reserved_output_tokens":self.reserved,
                "max_posts":self.max_posts,"max_reserved_output_tokens":self.max_reserved,
                "failed":self.failed,"deadline_exceeded":time.monotonic()>=self.deadline}


def metrics_shape(doc):
    live=doc["live"]; slots=live["slots"]; totals=doc["totals"]
    require(live["state"]=="idle" and live["queued"]==0 and slots["total"]==1
            and slots["active"]==0 and slots["queue_depth"]==0 and live["queue"]==[],
            "endpoint not single-flight idle")
    require(doc["engine"]["model"]=="chat" and doc["engine"]["max_context"]==CONTEXT
            and doc["engine"]["version"]=="0.7.0" and doc["engine"]["spec"]==8
            and doc["engine"]["kv"]=="int8","engine telemetry identity")
    require(all(type(totals[k]) is int and totals[k]>=0 for k in
                ("requests","prompt","reused","written","since")),"native counters invalid")
    require(isinstance(doc["requests"],list),"native history missing")
    if totals["requests"]:
        require(doc["requests"] and doc["requests"][0]["id"]==f"r_{totals['requests']:04d}",
                "native latest counter identity")
    else:require(not doc["requests"],"zero count with history")
    return totals


def correlate(before,after,wire,cap,start,end):
    """Match an exclusive physical request to the new native terminal row."""
    b=metrics_shape(before); a=metrics_shape(after)
    require(a["since"]==b["since"] and a["requests"]==b["requests"]+1,
            "unexpected native request delta")
    row=after["requests"][0]
    if b["requests"]:
        require(len(after["requests"])>=2 and after["requests"][1]==before["requests"][0],
                "native history discontinuity")
    require(row["path"]=="/v1/messages" and row["slot"]==0 and
            isinstance(row["time"],(int,float)) and start-2<=row["time"]<=end+2,
            "native request route/time")
    require("cache_read_input_tokens" in wire["usage"],"explicit cached usage required")
    summary,text=probe.normalize("messages",wire)
    for key,native,wire_count in (
        ("prompt",row["prompt_tokens"],summary["prompt_tokens"]),
        ("reused",row["reused"],summary["cached_tokens"]),
        ("written",row["output_tokens"],summary["completion_tokens"])):
        require(type(native) is int and native>=0 and native==wire_count==a[key]-b[key],
                "native/HTTP token mismatch: "+key)
    require(summary["prompt_tokens"]+cap+8<=CONTEXT and
            summary["completion_tokens"]<=cap,"context or generation capacity exceeded")
    # Both wire APIs may report ordinary stop on cancel/error/disconnect.
    expected={"end_turn":"stop","max_tokens":"length"}.get(summary["stop"])
    require(expected is not None and row["finish"]==expected,
            "native terminal contradicts wire stop")
    return summary,text,row


def log_projection(data,native,cap,budget,*,admission=False):
    text=data.decode("utf-8",errors="strict")
    terminal=re.findall(r"(?m)^\[server\] s\d+ done\s+pp=(\d+)/(\d+)c.*?\btg=(\d+).*?\bend=(\w+)(?:\s+(?:hit|pcie|ssd)=\d+(?:\.\d+)?%)*[ \t]*$",text)
    require(len(terminal)==1 and terminal[0]==(str(native["prompt_tokens"]),str(native["reused"]),
               str(native["output_tokens"]),native["finish"]),"missing/ambiguous native terminal log")
    clamp=re.findall(r"\[server\] thinking budget (\d+) tokens, output cap (\d+) \(answer-room auto\)",text)
    reached=re.findall(r"\[server\] thinking budget reached \((\d+) tokens\), wrapping up",text)
    require(len(clamp)<=1 and len(reached)<=1,"ambiguous native reasoning boundary")
    if clamp:
        require(admission and int(clamp[0][1])==cap and 0<int(clamp[0][0])<budget,
                "unapproved thinking budget clamp")
    effective=int(clamp[0][0]) if clamp else budget
    if budget==0:require(not clamp and not reached,"disabled thinking had active budget event")
    if reached:require(0<int(reached[0])<=effective,"native reasoning budget overflow")
    return {"requested_thinking_budget":budget,
            "effective_thinking_cap":effective,
            "effective_cap_basis":"native_clamp_log" if clamp else "explicit_request_no_clamp_observed",
            "budget_reached_tokens":int(reached[0]) if reached else None,
            "native_thinking_tokens":None}


def wire_body(messages,cap,budget,effort,format_,temperature):
    require(temperature==0.0 and type(cap) is int and 256<=cap<=32768
            and type(budget) is int and budget>=0,"explicit bounded greedy controls")
    require((budget==0 and effort in (None,"none")) or
            (budget>0 and effort in ("low","medium","high","xhigh")),"thinking effort mismatch")
    require(isinstance(format_,dict) and set(format_)=={"type","schema"} and
            format_["type"]=="json_schema" and isinstance(format_["schema"],dict),"schema required")
    norm,images=_normalize_messages(messages)
    end=0
    while end<len(norm) and norm[end]["role"]=="system":end+=1
    require(end<len(norm) and all(m["role"]!="system" for m in norm[end:]),
            "late system message transport not qualified")
    body={"model":"chat","messages":norm[end:],"temperature":0.0,"max_tokens":cap,
          "stream":False,"thinking":{"type":"disabled"} if not budget else
          {"type":"enabled","budget_tokens":budget},
          "output_config":{**({"effort":effort} if budget else {}),
                           "format":{"type":"json_schema","schema":format_["schema"]}}}
    if end:body["system"]="\n\n".join(m["content"] for m in norm[:end])
    return body,images


@contextmanager
def session(install,root,budget):
    budget.check(); install.check(source=True)
    root.mkdir(mode=0o700)
    home=root/"home";home.mkdir(mode=0o700)
    cache=home/".cache";cache.mkdir(mode=0o700)
    cfg=root/"evaluation.json";probe.write(cfg,install.receipt["config"])
    cfg_stat=probe.stat_identity(cfg)
    env={"HOME":str(home),"XDG_CACHE_HOME":str(cache),"XDG_CONFIG_HOME":str(home/".config"),
         "XDG_STATE_HOME":str(home/".local/state"),"TMPDIR":str(root),
         "PATH":str(install.python.parent)+":/usr/local/bin:/usr/bin:/bin",
         "LANG":"C.UTF-8","CUDA_VISIBLE_DEVICES":"0","PYTHONDONTWRITEBYTECODE":"1",
         "PYTHONNOUSERSITE":"1","VIRTUAL_ENV":str(install.python.parent.parent),
         "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"}
    for k in ("CUDA_HOME","LD_LIBRARY_PATH"):
        if k in os.environ:env[k]=os.environ[k]
    argv=["/usr/bin/env","-i",*[k+"="+v for k,v in sorted(env.items())],
          str(install.root/"bin/basalt"),"serve","--config",str(cfg)]
    probe.write(root/"launch.json",{"argv":argv,"cwd":str(install.root),"identity":install.identity,
                                    "config_sha256":probe.file_digest(cfg)})
    start=time.monotonic()
    with probe.shared_lease(install.lock) as lease_guard:
        require(not listeners(install.port),"evaluation port occupied")
        sampler=SampledGPU(27000)
        unit=OwnedUnit(root,"qwen4",argv,install.root,runtime_max_s=1800,
                       journal=root/"evaluation-unit.json",baseline=sampler.before)
        ready=False
        try:
            unit.start();sampler.start(unit)
            def guard():
                budget.check();lease_guard();install.check()
                require(probe.stat_identity(cfg)==cfg_stat,"effective config changed")
                sampler.check()
                u=unit.state()
                require(u["ActiveState"]=="active" and u["SubState"]!="exited",
                        "Basalt unit inactive")
                verify_listeners(listeners(install.port),install.port,lambda p:member(p,unit.group))
                # Listener must be the admitted Python executable and the
                # loaded engine must be the admitted binary in this cgroup.
                require(os.path.samefile(f"/proc/{int(u['MainPID'])}/exe",install.python),
                        "server interpreter identity")
                require(any(_same_exe(pid,install.root/"bin/basalt") for pid in members(unit.group)),
                        "owned engine missing")
            with httpx.Client(base_url=f"http://127.0.0.1:{install.port}",trust_env=False,
                              follow_redirects=False,timeout=600.) as http:
                deadline=min(time.monotonic()+300,budget.deadline)
                while time.monotonic()<deadline:
                    u=unit.state()
                    require(u["ActiveState"] in ("active","activating"),"Basalt startup failure")
                    if listeners(install.port):
                        verify_listeners(listeners(install.port),install.port,lambda p:member(p,unit.group))
                        try:
                            h=http.get("/health",timeout=3)
                            if h.status_code==200:
                                health=h.json()
                                if health.get("loaded") is True and not health.get("loading"):
                                    require(health.get("service")=="basalt" and health.get("model")=="chat"
                                            and health.get("max_context")==CONTEXT and health.get("images") is True,
                                            "loaded health mismatch")
                                    guard();ready=True
                                    probe.write(root/"ready.json",{"health":health,
                                        "startup_s":time.monotonic()-start,
                                        "ownership":probe.owned_snapshot(unit,root,install.port)})
                                    break
                        except httpx.TransportError:pass
                    time.sleep(.5)
                require(ready,"Basalt loaded readiness deadline")
                yield http,guard
        finally:
            try:
                sampler.finish_sampling()
                if unit.group:sampler.capture_release_boundary(unit.group)
            finally:unit.release(port=install.port)
            receipt=sampler.finish(unit.group)
            probe.write(root/"release.json",{"unit":unit.unit,"invocation":unit.invocation,
                        "state":unit_state(unit.unit),"wall_s":time.monotonic()-start,
                        "ready":ready,"stage_completed":ready and budget.failed is None,**receipt})
            unit.finalize()
            install.check(source=True)


def _same_exe(pid,path):
    try:return os.path.samefile(f"/proc/{pid}/exe",path)
    except FileNotFoundError:return False


class BasaltClient:
    """Lazy session: the canonical evidence provider may close before MOSS."""
    def __init__(self,install,output,budget):
        self.install=install; self.output=Path(output); self.budget=budget
        self.output.mkdir(mode=0o700);private_dir(self.output)
        self._scope=None; self._http=None; self._guard=None
        self._root=None;self._last=None;self._serial=0
        self._busy=threading.Lock()
        self.execution_fingerprint=install.identity
        self.execution_receipt={"identity":install.identity,"policy":"basalt-research-messages/v1",
                                "install":install.receipt}

    def check_execution_identity(self):
        self.install.check(source=True)

    def mark_review_failed(self):
        self.budget.poison(RuntimeError("canonical review marked failed"))

    def close(self,*exc):
        if self._scope is not None:
            scope,self._scope=self._scope,None
            self._http=None;self._guard=None;self._last=None
            try:scope.__exit__(*(exc or (None,None,None)))
            except BaseException as e:
                self.budget.poison(e);raise

    def _open(self):
        self.budget.check()
        if self._scope is None:
            self._serial+=1; self._root=self.output/f"session-{self._serial:03d}"
            scope=session(self.install,self._root,self.budget)
            self._http,self._guard=scope.__enter__()
            self._scope=scope
            self._last=self._metrics(self._root/"initial-metrics.json")
            require(metrics_shape(self._last)["requests"]==0,"nonfresh server history")

    def _metrics(self,path):
        self._guard()
        r=self._http.get("/metrics",timeout=10)
        probe.write(path,r.content)
        require(r.status_code==200 and len(r.content)<=MAX_RESPONSE,"native metrics unavailable")
        value=json.loads(r.content,object_pairs_hook=probe.unique)
        metrics_shape(value);self._guard()
        return value

    def _attempt(self,body,*,admission=False):
        self._open();self._guard()
        cap=body["max_tokens"];budget=body["thinking"].get("budget_tokens",0)
        self.budget.charge(cap)
        root=self._root/f"request-{self.budget.posts:04d}";root.mkdir(mode=0o700)
        before=self._metrics(root/"before.json")
        require(metrics_shape(before)==metrics_shape(self._last) and
                before["requests"]==self._last["requests"],"unexpected inter-request activity")
        log=self._root/"worker-private.log"; st=log.stat()
        require(st.st_uid==os.getuid() and not st.st_mode&0o077,"private native log")
        offset=st.st_size
        raw=probe.canonical(body);probe.write(root/"request.json",raw)
        request_id="nemovox62-"+uuid.uuid4().hex
        started=time.time();mono=time.monotonic()
        probe.write(root/"attempt.json",{"client_request_id":request_id,"request_sha256":probe.digest(raw),
                    "started_epoch":started,"cap":cap,"thinking":budget,"session":self._serial})
        data=bytearray();status=None
        try:
            with self._http.stream("POST","/v1/messages",content=raw,
                headers={"Content-Type":"application/json","x-client-request-id":request_id},
                timeout=min(600.,max(.1,self.budget.deadline-time.monotonic()))) as response:
                status=response.status_code
                for chunk in response.iter_bytes():
                    require(len(data)+len(chunk)<=MAX_RESPONSE,"native response bound exceeded")
                    data.extend(chunk)
        except BaseException as exc:
            probe.write(root/"partial-response",bytes(data))
            probe.write(root/"transport-failure.json",{"status":status,"error":type(exc).__name__,
                "outcome":"UNKNOWN_NO_REPLAY","partial_sha256":probe.digest(data)})
            raise
        probe.write(root/"response.json",bytes(data))
        probe.write(root/"http.json",{"status":status,"wall_s":time.monotonic()-mono,
                    "response_sha256":probe.digest(data)})
        self._guard()
        require(status==200,"native request failed")
        wire=json.loads(data,object_pairs_hook=probe.unique)
        after=self._metrics(root/"after.json")
        summary,text,native=correlate(before,after,wire,cap,started,time.time())
        after_stat=log.stat()
        require((st.st_dev,st.st_ino)==(after_stat.st_dev,after_stat.st_ino)
                and offset<=after_stat.st_size<=offset+MAX_RESPONSE,"native log identity/size")
        with log.open("rb") as f:
            f.seek(offset); segment=f.read(after_stat.st_size-offset)
        probe.write(root/"native-log.txt",segment)
        controls=log_projection(segment,native,cap,budget,admission=admission)
        thoughts="".join(b["thinking"] for b in wire["content"] if b["type"]=="thinking")
        if not budget:require(not thoughts,"disabled thinking emitted text")
        result={"max_tokens":cap,"stop_reason":summary["stop"],"response_id":wire["id"],
                "usage":wire["usage"],"native_history":native,"response_sha256":probe.digest(data),
                "request_sha256":probe.digest(raw),"receipt_path":str(root),"controls":controls,
                "thinking_budget_sent":budget,"reasoning_effort_sent":body["output_config"].get("effort","none"),
                "response_format_sent":True,"wall_s":time.monotonic()-mono}
        probe.write(root/"receipt.json",result)
        self._last=after
        return summary,text,thoughts,result

    def complete(self,*,messages,max_tokens=2048,temperature=0.,response_format=None,
                 reasoning_effort=None,thinking_budget=None,strict_reasoning_effort=False,
                 retry_max_tokens=None,stop_on_whitespace_loop=False):
        return self._complete(messages,max_tokens,temperature,response_format,reasoning_effort,
                              thinking_budget,retry_max_tokens,stop_on_whitespace_loop,False)

    def admission_probe(self,*,messages,max_tokens,response_format,thinking_budget):
        return self._complete(messages,max_tokens,0.,response_format,"xhigh",
                              thinking_budget,None,False,True)

    def _complete(self,messages,cap,temp,fmt,effort,budget,retry,whitespace,admission):
        require(self._busy.acquire(blocking=False),"concurrent research request")
        try:
            require(type(budget) is int and (admission or budget==0 or 1024<=budget<=cap-256),
                    "unadmitted thinking envelope")
            require(retry is None or (type(retry) is int and cap<retry<=32768),"unadmitted retry cap")
            attempts=[]
            for limit in ([cap] if retry is None else [cap,retry]):
                body,images=wire_body(messages,limit,budget,effort,fmt,temp)
                summary,text,thoughts,receipt=self._attempt(body,admission=admission)
                attempts.append(receipt)
                if not summary["wire_truncated"]:break
                if whitespace and runaway_whitespace(text):
                    receipt["retry_suppressed_reason"]="runaway_output_whitespace";break
            return {"model":"chat","choices":[{"finish_reason":"stop" if summary["wire_complete"] else "length",
                        "message":{"role":"assistant","content":text,"reasoning_content":thoughts}}],
                    "usage":{"prompt_tokens":summary["prompt_tokens"],
                             "completion_tokens":summary["completion_tokens"],
                             "completion_tokens_details":{"reasoning_tokens":summary["reported_thinking_tokens"]}},
                    "_client_request_diagnostics":{"protocol":"basalt_anthropic_messages",
                        "native_stop_reason":summary["stop"],"completion_attempts":attempts,
                        "input_image_count":len(images),"input_images":images,
                        "reasoning_effort_requested":effort,"reasoning_effort_sent":effort,
                        "reasoning_effort_fallback":False,"thinking_budget_sent":budget,
                        "response_format_sent":True,"json_validation_required":True}}
        except BaseException as exc:
            self.budget.poison(exc)
            if isinstance(exc,(KeyboardInterrupt,SystemExit,ResourceLifecycleError)):raise
            raise ResourceLifecycleError("basalt_research_attempt_unverified",type(exc).__name__) from exc
        finally:self._busy.release()

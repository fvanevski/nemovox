"""Production selected specialist and Qwen4 runtime acquisition.

Actual generation is performed in isolated local worker units; no hidden
endpoint substitution or inference-engine fallback. The lease spans cleanup.
"""
from __future__ import annotations
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import secrets
import tempfile
import time
import subprocess
import urllib.request
import urllib.error

from nvidia_transcribe.selected_models import (MT,QWEN4,PACKAGES,MIN_MT_FREE_MIB,
    file_sha,private_read,digest,require,QWEN4_PORT,QWEN4_ENDPOINT)
from nvidia_transcribe.owned_model_unit import OwnedUnit,listeners
from nvidia_transcribe.selected_gpu import SampledGPU
from nvidia_transcribe._specialist_mt_worker import write_private
from nvidia_transcribe.specialist_profiles import execution_settings, execution_identity

ROOT=Path(__file__).resolve().parents[2]

def scratch(kind):
    path=Path(tempfile.mkdtemp(prefix="nv"+kind+"-",dir="/workspace"))
    require(path.resolve()==path and len(os.fsencode(path))<=32 and not path.stat().st_mode & 0o077,
            "selected_private_scratch")
    require(shutil.disk_usage(path).free>=22*2**30,"selected_workspace_reserve")
    return path

def _cleanup(unit,sampler,root,*,port=None):
    # A failed ownership or release proof is a resource blocker, not a
    # translation-generation failure eligible for fallback.
    from nvidia_transcribe.resource_lifecycle import ResourceLifecycleError
    try:
        try:
            sampler.finish_sampling()
            sampler.capture_release_boundary(unit.group)
        finally:
            unit.release(port=port)
        receipt=sampler.finish(unit.group)
        unit.finalize()
        return receipt
    except Exception as exc:
        raise ResourceLifecycleError("selected_release_unverified",type(exc).__name__) from exc

def cuda_home():
    """The CUDA toolkit the worker compiles with, which its fixed PATH may not reach."""
    named=os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if named:return named
    for folder in os.environ.get("PATH","").split(os.pathsep):
        nvcc=shutil.which("nvcc",path=folder) if folder else None
        # A compiler-cache shim named nvcc resolves to another program.
        if nvcc and Path(nvcc).resolve().name=="nvcc":return str(Path(nvcc).resolve().parents[1])
    return None


def _worker_argv(resource,root):
    home=root/"home";home.mkdir(mode=0o700)
    env={k:os.environ[k] for k in ("LANG","LC_ALL") if k in os.environ}
    # Compiled kernels must not depend on who starts the worker. PATH differs
    # between terminals and Studio, and importing cv2 rewrites LD_LIBRARY_PATH
    # in this process, so neither is passed on.
    cuda=cuda_home()
    if cuda:env.update(CUDA_HOME=cuda,LD_LIBRARY_PATH=os.path.join(cuda,"lib64"))
    env.update(PATH="/usr/local/bin:/usr/bin:/bin",HOME=str(home),HF_HOME=str(home/"hf"),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",PYTHONPATH=str(ROOT/"src"),CUDA_VISIBLE_DEVICES="0",
        VLLM_NO_USAGE_STATS="1",DO_NOT_TRACK="1",TOKENIZERS_PARALLELISM="false",
        XDG_CACHE_HOME=str(home/"cache"),TMPDIR=str(root))
    return ["/usr/bin/env","-i",*[k+"="+v for k,v in sorted(env.items())],
            resource.worker_python,"-B","-m","nvidia_transcribe._specialist_mt_worker",
            "--input",str(root/"input.json"),"--output",str(root/"output.json")]

def run_mt(resource,items,lifecycle,*,diagnostic_graph_mode=None,diagnostic_dir=None):
    if not items:raise ValueError("empty_selected_batch")
    if lifecycle is None:raise ValueError("selected_translation_requires_managed_lifecycle")
    settings=execution_settings(resource.adapter,diagnostic_graph_mode)
    require((diagnostic_dir is None)==(diagnostic_graph_mode is None),"selected_diagnostic_directory")
    if diagnostic_dir is not None:
        diagnostic_dir=Path(diagnostic_dir)
        st=diagnostic_dir.lstat()
        require(diagnostic_dir.is_absolute() and diagnostic_dir.resolve()==diagnostic_dir
                and diagnostic_dir.is_dir() and st.st_uid==os.getuid() and not st.st_mode & 0o077,
                "selected_private_diagnostic_directory")
    root=scratch("mt")
    payload={"adapter":resource.adapter,"identity":execution_identity(resource.adapter,diagnostic_graph_mode),
             "checkpoint_path":resource.checkpoint_path,"metadata_path":resource.manifest_path,
             "worker_python":resource.worker_python,"settings":settings,"items":items}
    if diagnostic_graph_mode is not None:payload["diagnostic_graph_mode"]=diagnostic_graph_mode
    write_private(root/"input.json",payload)
    t=time.monotonic()
    try:
        with lifecycle.worker(resource_name=resource.name,min_free_vram_mb=MIN_MT_FREE_MIB):
            sampler=SampledGPU(MIN_MT_FREE_MIB)
            unit=OwnedUnit(root,"hy" if resource.adapter=="hy_mt3_worker" else "plamo",
                           _worker_argv(resource,root),ROOT,journal=lifecycle.selected_journal,baseline=sampler.before)
            try:
                unit.start()
                sampler.start(unit)
                unit.wait_worker(guard=sampler.check)
                sampler.check()
            finally:
                lifecycle_receipt=_cleanup(unit,sampler,root)
        doc=private_read(root/"output.json")
        require(doc["schema"]=="specialist-worker/v1" and doc["input_sha256"]==digest(payload)
                and doc["identity"]==payload["identity"] and doc["settings"]==settings
                and doc["diagnostic_graph_mode"]==diagnostic_graph_mode
                and doc["packages"]==PACKAGES and doc["device"]=="cuda:0"
                and doc["compute_capability"]=="12.0" and doc["torch_cuda"]=="13.0"
                and doc["python_sha256"]==file_sha(resource.worker_python)
                and doc["worker_sha256"]==file_sha(ROOT/"src/nvidia_transcribe/_specialist_mt_worker.py"),
                "selected_worker_receipt_binding")
        batch={k:v for k,v in doc.items() if k!="rows"}
        batch.update(lifecycle_receipt,wall_s=time.monotonic()-t)
        rows=doc["rows"]
        require([row["id"] for row in rows]==[i["id"] for i in items],"selected_worker_row_order")
        from nvidia_transcribe.specialist_translation import validate_native_row
        for item,row in zip(items,rows,strict=True):validate_native_row(resource.adapter,item,row)
        batch["row_sha256_by_id"]={row["id"]:digest(row) for row in rows}
        if diagnostic_dir is not None:
            expected={"mode":diagnostic_graph_mode,"capture_sizes":settings["compilation_config"]["cudagraph_capture_sizes"]}
            require(doc["effective_graph"]==expected,"selected_diagnostic_graph_receipt")
            # Successful normal jobs still delete job logs. Only the explicit
            # public synthetic comparison retains an owner-private native log.
            fd=os.open(diagnostic_dir/"worker-private.log",os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
            with os.fdopen(fd,"wb") as target, (root/"worker-private.log").open("rb") as source:
                shutil.copyfileobj(source,target)
    except Exception as exc:
        # Keep private diagnostics only on failure, with no text in exception.
        # A native/process-level failure is never passed off as per-unit invalid MT.
        from nvidia_transcribe.resource_lifecycle import ResourceLifecycleError
        if isinstance(exc,ResourceLifecycleError):raise
        raise RuntimeError(f"Selected MT worker failed ({type(exc).__name__}); private diagnostics: {root}") from exc
    shutil.rmtree(root)
    return rows,batch

def private_qwen_config(root,snapshot,*,api_key):
    from nvidia_transcribe.qwen4_runtime import private_config_text
    new=private_config_text(snapshot.config_text,snapshot.checkpoint,root/"requests-private.jsonl",api_key=api_key)
    snapshot.check()
    path=root/"selected.toml"
    fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,"w",encoding="utf-8") as f:f.write(new);f.flush();os.fsync(f.fileno())
    return path

def private_basalt_config(root,snapshot,*,api_key):
    from nvidia_transcribe.basalt_runtime import private_config_text
    text=private_config_text(snapshot.config_text,snapshot.checkpoint.path)
    snapshot.check()
    # The key travels in an owner-only file: never in the argument list, which
    # other local users can read, and never in the configuration.
    for name,value in (("selected.json",text),("session.key",api_key+"\n")):
        fd=os.open(root/name,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,"w",encoding="utf-8") as f:f.write(value);f.flush();os.fsync(f.fileno())
    return root/"selected.json"

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise ValueError("selected_endpoint_redirect")

def _health(api_key):
    op=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    base=QWEN4_ENDPOINT.removesuffix("/v1")
    def request(path, key=None, data=None):
        headers={"Content-Type":"application/json"} if data is not None else {}
        if key is not None:
            headers["Authorization"]="Bearer "+key
        req=urllib.request.Request(base+path, data=data, headers=headers)
        return op.open(req,timeout=3)
    def get(path,key=None):
        with request(path,key) as r:
            require(r.status==200,"selected_endpoint_http")
            raw=r.read(250001)
            require(len(raw)<=250000,"selected_endpoint_response_size")
        try:return json.loads(raw)
        except ValueError:return raw.decode("utf-8").strip()
    h=get("/health")
    healthy=(isinstance(h,str) and h.lower() in {"ok","ready","healthy"}) or (
        isinstance(h,dict) and h.get("ready") is not False
        and h.get("loaded") is not False
        and not any(h.get(k) is True for k in ("loading","model_loading","is_loading"))
        and (h.get("ready") is True or str(h.get("status","")).lower() in {"ok","ready","healthy","running"}))
    if not healthy:return False
    # Observe the installed binary, not just its source. The negative POST
    # bodies are deliberately non-generating invalid requests. An auth gate
    # must reject them before payload validation, without any native starts.
    auth_checks={"health":200,"missing_credentials":{},"wrong_credentials":{}}
    for path, data in (("/v1/models",None),("/v1/messages",b"{}"),
                       ("/v1/chat/completions",b"{}")):
        for key in (None,"invalid-nemovox-session-key"):
            try:
                with request(path,key,data):
                    raise ValueError("selected_endpoint_auth_not_enforced")
            except urllib.error.HTTPError as exc:
                try:
                    require(exc.code==401,"selected_endpoint_auth_not_enforced")
                    auth_checks["missing_credentials" if key is None else "wrong_credentials"][path]=exc.code
                finally:
                    exc.close()
    try:
        m=get("/v1/models",api_key)
    except urllib.error.HTTPError as exc:
        exc.close()
        raise ValueError("selected_endpoint_authenticated_readiness") from None
    require(isinstance(m,dict) and [row.get("id") for row in m.get("data",[]) if isinstance(row,dict)]==["chat"],
            "selected_endpoint_model_identity")
    auth_checks["models_authenticated"]=200
    # Basalt states which efforts this model has; NInfer does not.
    efforts=(m["data"][0].get("reasoning") or {}).get("supported_efforts")
    if isinstance(efforts,list) and all(isinstance(e,str) for e in efforts):
        auth_checks["supported_efforts"]=efforts
    return auth_checks

class _OwnedReviewGuard:
    """Callable ownership check plus a sticky, session-local failure outcome."""

    def __init__(self, check, root, session_id, *, api_key=None, runtime_identity=None):
        self._check = check
        self.failed = False
        self.root = root
        self.session_id = session_id
        self.runtime_identity = runtime_identity
        self.endpoint = QWEN4_ENDPOINT
        self._api_key = api_key
        self.supported_efforts = None
        self._ownership_failed = False

    def __call__(self):
        from nvidia_transcribe.resource_lifecycle import ResourceLifecycleError
        if self._ownership_failed:
            raise ResourceLifecycleError("ninfer_ownership_or_identity_changed",
                                         "Prior ownership check failed")
        try:
            self._check()
        except ResourceLifecycleError:
            self._ownership_failed = True
            self.mark_failed()
            raise
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
            # Deferred-client checks run outside the transport's own exception
            # handler. Never let ownership/telemetry failure become ordinary
            # missing semantic evidence or a recoverable proposal error.
            self._ownership_failed = True
            self.mark_failed()
            raise ResourceLifecycleError("ninfer_ownership_or_identity_changed",
                                         type(exc).__name__) from exc

    def mark_failed(self):
        self.failed = True


@contextmanager
def qwen4_session(resource,lifecycle,snapshot):
    """One owned reasoning server, NInfer or Basalt, on the shared private port."""
    from nvidia_transcribe.model_resources import REASONING_ADAPTERS
    from nvidia_transcribe.resource_lifecycle import ResourceLifecycleError
    basalt=resource.adapter=="basalt"
    require(resource.adapter in REASONING_ADAPTERS and resource.model=="chat"
            and resource.endpoint==QWEN4_ENDPOINT,"selected_qwen4_resource")
    require(snapshot.binding==resource.fingerprint(),"selected_qwen4_snapshot_binding")
    from nvidia_transcribe.selected_models import stat_identity
    snapshot.check(content=True)
    require(not listeners(QWEN4_PORT),"selected_qwen4_port_already_bound")
    api_key=secrets.token_hex(32)
    root=scratch("q4")
    if basalt:
        from nvidia_transcribe.basalt_runtime import MIN_FREE_MIB,RUNTIME_MAX_S
        cfg=private_basalt_config(root,snapshot,api_key=api_key)
        # The listener is the Python server; the engine binary is its child.
        exe=snapshot.python.path
        argv=snapshot.argv(cfg,root/"session.key")
        kind,min_free,runtime_max_s="basalt",MIN_FREE_MIB,RUNTIME_MAX_S
        model=Path(snapshot.checkpoint.path).name
    else:
        cfg=private_qwen_config(root,snapshot,api_key=api_key)
        exe=snapshot.engine.path
        argv=[exe,"--config",str(cfg)]
        kind,min_free,runtime_max_s="qwen4",QWEN4["min_free_mib"],QWEN4["runtime_max_s"]
        model=QWEN4["model"]
    cfg_stat=stat_identity(cfg);cfg_sha=file_sha(cfg)
    before=time.monotonic()
    # The caller holds the cooperative lifecycle lock through this context.
    sampler=SampledGPU(min_free)
    unit=OwnedUnit(root,kind,argv,snapshot.cwd,runtime_max_s=runtime_max_s,
                   journal=lifecycle.selected_journal,baseline=sampler.before,port=QWEN4_PORT)
    ok=False;requests_started=False;release_verified=False;auth_checks=None
    try:
        try:
            snapshot.check(content=True);unit.start();sampler.start(unit)
            deadline=time.monotonic()+300
            while time.monotonic()<deadline:
                u=unit.state();sampler.check()
                require(u["ActiveState"] in {"active","activating"} and u["SubState"]!="exited","selected_qwen4_start_failed")
                if listeners(QWEN4_PORT):
                    unit.assert_listener(QWEN4_PORT,exe)
                    try:
                        auth_checks=_health(api_key)
                        if auth_checks:break
                    except (OSError,urllib.error.URLError):pass
                time.sleep(.5)
            else:raise ValueError("selected_qwen4_start_timeout")
            startup_s=time.monotonic()-before
            def check_owner():
                sampler.check()
                try:
                    snapshot.check()
                    require(stat_identity(cfg)==cfg_stat,"selected_ninfer_private_config_drift")
                except (OSError,ValueError) as exc:
                    raise ResourceLifecycleError("qwen4_installation_changed_during_execution") from exc
                _assert_reasoning_owner(unit,snapshot,QWEN4_PORT,exe)
            guard = _OwnedReviewGuard(check_owner,root,unit.invocation,api_key=api_key,
                                      runtime_identity=snapshot.identity)
            guard.supported_efforts=auth_checks.get("supported_efforts") if isinstance(auth_checks,dict) else None
            guard();requests_started=True
            yield guard
            # The canonical review loop can retain primary MT and return a
            # failed summary instead of raising through this context.
            ok = not guard.failed
        finally:
            receipt=_cleanup(unit,sampler,root,port=QWEN4_PORT)
            try:
                snapshot.check(content=True)
                require(stat_identity(cfg)==cfg_stat and file_sha(cfg)==cfg_sha,
                        "selected_ninfer_private_config_drift")
            except (OSError,ValueError,subprocess.SubprocessError) as exc:
                raise ResourceLifecycleError("qwen4_installation_changed_during_execution") from exc
            receipt.update(identity=snapshot.identity,model=model,
                runtime=snapshot.receipt(),private_config_sha256=cfg_sha,
                startup_s=locals().get("startup_s"),wall_s=time.monotonic()-before,
                ready=requests_started,stage_completed=ok,
                endpoint=QWEN4_ENDPOINT,authentication="session_bearer" if requests_started else "unverified",
                authentication_checks=auth_checks if requests_started else None)
            lifecycle.selected_stages.append(receipt)
            release_verified=True
    except ResourceLifecycleError:raise
    except Exception as exc:
        if requests_started:raise
        raise ResourceLifecycleError("selected_qwen4_start_failed",type(exc).__name__) from exc
    finally:
        # Preserve private evidence and the config for an interrupted body
        # or an unverified cleanup/identity transition.
        if ok and release_verified:shutil.rmtree(root)


def _assert_reasoning_owner(unit,snapshot,port,exe):
    u=unit.assert_listener(port,exe)
    require(u["SubState"]!="exited" and
            str(Path(f"/proc/{int(u['MainPID'])}/cwd").resolve(strict=True))==snapshot.cwd,
            "selected_ninfer_process_cwd")

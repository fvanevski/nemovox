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
import tempfile
import time
import subprocess

from nvidia_transcribe.selected_models import (MT,QWEN4,PACKAGES,MIN_MT_FREE_MIB,
    file_sha,private_read,digest,require)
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

def _worker_argv(resource,root):
    home=root/"home";home.mkdir(mode=0o700)
    env={k:os.environ[k] for k in ("PATH","LANG","LC_ALL","LD_LIBRARY_PATH","CUDA_HOME") if k in os.environ}
    env.update(HOME=str(home),HF_HOME=str(home/"hf"),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",PYTHONPATH=str(ROOT/"src"),CUDA_VISIBLE_DEVICES="0",
        VLLM_NO_USAGE_STATS="1",DO_NOT_TRACK="1",TOKENIZERS_PARALLELISM="false",
        XDG_CACHE_HOME=str(home/"cache"),TMPDIR=str(root))
    return ["/usr/bin/env","-i",*[k+"="+v for k,v in sorted(env.items())],
            resource.worker_python,"-B","-m","nvidia_transcribe._specialist_mt_worker",
            "--input",str(root/"input.json"),"--output",str(root/"output.json")]

def run_mt(resource,items,lifecycle,*,diagnostic_graph_mode=None,diagnostic_dir=None):
    if not items:raise ValueError("empty_selected_batch")
    if lifecycle is None:raise ValueError("selected_translation_requires_managed_lifecycle")
    spec=MT[resource.adapter]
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
        if spec["rope_fix"]:
            proof=doc["rope_proof"];overlay=doc["overlay"]
            require(proof["tiny_hunyuan_frequency_and_output_equal"] is True and proof["overflow_guard"] is True
                    and proof["base_sha256"]==overlay["base_sha256"] and proof["utils_sha256"]==overlay["utils_sha256"],
                    "selected_rope_receipt")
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

def private_qwen_config(root,snapshot):
    from nvidia_transcribe.basalt_runtime import private_config_text
    from nvidia_transcribe.basalt_messages_client import private_write
    path=root/"selected.json"
    private_write(path,private_config_text(snapshot).encode("utf-8"))
    return path


def _health(http,context_limit):
    from nvidia_transcribe.basalt_messages_client import read_response, metrics_shape, engine_projection
    from nvidia_transcribe.semantic_processing import unique_object
    status,raw=read_response(http,"GET","/health",timeout=3.,limit=250000)
    if status!=200:return None
    h=json.loads(raw,object_pairs_hook=unique_object)
    if h.get("loaded") is not True or h.get("loading"):return None
    require(h.get("service")=="basalt" and h.get("model")=="chat" and
            h.get("max_context")==context_limit and h.get("images") is True
            and h.get("api_key") is False,"selected_basalt_loaded_identity")
    status,raw=read_response(http,"GET","/metrics",timeout=10.)
    require(status==200,"selected_basalt_metrics")
    doc=json.loads(raw,object_pairs_hook=unique_object)
    require(metrics_shape(doc,context_limit)["requests"]==0,"selected_basalt_nonfresh_history")
    return engine_projection(doc,context_limit)


def _same_exe(pid,path):
    try:return os.path.samefile(f"/proc/{pid}/exe",path)
    except FileNotFoundError:return False


def _assert_basalt_owner(unit,snapshot,port):
    from nvidia_transcribe.owned_model_unit import member,members,verify_listeners
    u=unit.state();pid=int(u["MainPID"])
    require(u["ActiveState"]=="active" and u["SubState"]!="exited"
            and pid>0 and unit.group and unit.invocation and member(pid,unit.group)
            and _same_exe(pid,snapshot.python.path)
            and str(Path(f"/proc/{pid}/cwd").resolve(strict=True))==snapshot.cwd,
            "selected_basalt_server_identity")
    require(any(_same_exe(p,snapshot.engine.path) for p in members(unit.group)),
            "selected_basalt_engine_missing")
    # The listener is the admitted Python process, not merely any process
    # with a matching model alias. The unit verifies invocation/ExecStart.
    verify_listeners(listeners(port),port,lambda p:p==pid and member(p,unit.group))


class _OwnedReviewGuard:
    """Callable ownership check and sticky session-local failure outcome."""
    def __init__(self,check,root,engine,session_id):
        self._check=check
        self.failed=False
        self.root=root
        self.engine=engine
        self.session_id=session_id

    def __call__(self):
        self._check()

    def mark_failed(self):
        self.failed=True


@contextmanager
def qwen4_session(resource,lifecycle,snapshot):
    from nvidia_transcribe.resource_lifecycle import ResourceLifecycleError
    from nvidia_transcribe.basalt_runtime import PORT,ENDPOINT
    from nvidia_transcribe.selected_models import stat_identity
    from nvidia_transcribe.owned_model_unit import member,verify_listeners
    import httpx
    require(resource.adapter=="basalt_qwen4" and resource.model=="chat"
            and resource.endpoint==ENDPOINT,"selected_basalt_resource")
    require(snapshot.binding==resource.fingerprint(),"selected_basalt_snapshot_binding")
    snapshot.check(source=True)
    root=scratch("q4");cfg=private_qwen_config(root,snapshot)
    cfg_stat=stat_identity(cfg);cfg_sha=file_sha(cfg)
    home=root/"home";home.mkdir(mode=0o700)
    cache=home/".cache";cache.mkdir(mode=0o700)
    python=Path(snapshot.python.locator)
    env={"HOME":str(home),"XDG_CACHE_HOME":str(cache),"XDG_CONFIG_HOME":str(home/".config"),
         "XDG_STATE_HOME":str(home/".local/state"),"TMPDIR":str(root),
         "PATH":str(python.parent)+":/usr/local/bin:/usr/bin:/bin",
         "LANG":"C.UTF-8","CUDA_VISIBLE_DEVICES":"0","PYTHONDONTWRITEBYTECODE":"1",
         "PYTHONNOUSERSITE":"1","VIRTUAL_ENV":str(python.parent.parent),
         "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"}
    for key in ("CUDA_HOME","LD_LIBRARY_PATH"):
        if key in os.environ:env[key]=os.environ[key]
    argv=["/usr/bin/env","-i",*[k+"="+v for k,v in sorted(env.items())],
          snapshot.engine.locator,"serve","--config",str(cfg)]
    before=time.monotonic()
    # The outer ModelLifecycle context holds the real cooperative lease
    # through verified release. No nested lock, endpoint adoption or takeover.
    require(not listeners(PORT),"selected_basalt_port_already_bound")
    sampler=SampledGPU(QWEN4["min_free_mib"])
    unit=OwnedUnit(root,"basalt",argv,snapshot.cwd,runtime_max_s=QWEN4["runtime_max_s"],
                   journal=lifecycle.selected_journal,baseline=sampler.before)
    ok=False;requests_started=False;release_verified=False;engine=None
    try:
        try:
            snapshot.check(source=True);unit.start();sampler.start(unit)
            deadline=time.monotonic()+300
            with httpx.Client(base_url=ENDPOINT.removesuffix("/v1"),trust_env=False,
                              follow_redirects=False,timeout=10.) as http:
                while time.monotonic()<deadline:
                    u=unit.state();sampler.check()
                    require(u["ActiveState"] in {"active","activating"} and u["SubState"]!="exited",
                            "selected_basalt_start_failed")
                    if listeners(PORT):
                        verify_listeners(listeners(PORT),PORT,lambda p:member(p,unit.group))
                        try:engine=_health(http,snapshot.context_limit)
                        except httpx.TransportError:engine=None
                        if engine is not None:
                            _assert_basalt_owner(unit,snapshot,PORT)
                            break
                    time.sleep(.5)
                else:raise ValueError("selected_basalt_start_timeout")
            startup_s=time.monotonic()-before
            def check_owner():
                try:
                    sampler.check();snapshot.check()
                    require(stat_identity(cfg)==cfg_stat,"selected_basalt_private_config_drift")
                    _assert_basalt_owner(unit,snapshot,PORT)
                except (OSError,ValueError,KeyError,TypeError) as exc:
                    raise ResourceLifecycleError("basalt_ownership_or_identity_changed",
                                                 type(exc).__name__) from exc
            guard=_OwnedReviewGuard(check_owner,root,engine,unit.invocation)
            guard();requests_started=True
            yield guard
            ok=not guard.failed
        finally:
            receipt=_cleanup(unit,sampler,root,port=PORT)
            try:
                snapshot.check(source=True)
                require(stat_identity(cfg)==cfg_stat and file_sha(cfg)==cfg_sha,"selected_basalt_private_config_drift")
            except (OSError,ValueError,subprocess.SubprocessError) as exc:
                raise ResourceLifecycleError("basalt_installation_changed_during_execution") from exc
            receipt.update(identity=snapshot.identity,model=QWEN4["model"],runtime=snapshot.receipt(),
                native_engine=engine,private_config_sha256=cfg_sha,
                startup_s=locals().get("startup_s"),wall_s=time.monotonic()-before,
                ready=requests_started,stage_completed=ok)
            lifecycle.selected_stages.append(receipt)
            release_verified=True
    except ResourceLifecycleError:raise
    except Exception as exc:
        if requests_started:raise
        raise ResourceLifecycleError("selected_basalt_start_failed",type(exc).__name__) from exc
    finally:
        if ok and release_verified:shutil.rmtree(root)

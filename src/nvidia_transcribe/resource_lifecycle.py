"""Cooperative, job-scoped acquisition of *owned* model services.

The model registry selects inference identities; this module owns only lifecycle.
Only the journal-bound Qwen4 transient session and local specialist workers
are admitted. External endpoints are neither used nor controlled.
"""
from __future__ import annotations

import fcntl
import json
import math
import os
import signal
import threading
import stat
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from nvidia_transcribe.model_resources import ModelResource, REASONING_ADAPTERS, reasoning_available
from nvidia_transcribe.reasoning_uses import BUILT_IN, VISUAL_USES, ReasoningUses


class ResourceLifecycleError(RuntimeError):
    def __init__(self, status: str, detail: str = "") -> None:
        self.status = status
        super().__init__(detail or status)


def _service_config(path: str | Path | None = None) -> None:
    """Reject obsolete service mappings; native ownership is journal-based."""
    selected = str(path) if path is not None else os.environ.get("NEMOVOX_LIFECYCLE_CONFIG")
    if not selected:
        return
    try:
        doc = json.loads(Path(selected).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ResourceLifecycleError("invalid_lifecycle_config", type(exc).__name__) from exc
    if doc != {"version": 1, "services": {}}:
        raise ResourceLifecycleError("invalid_lifecycle_config", "Remove retired service mappings; native sessions own their units")


def _free_vram_mb() -> int | None:
    try:
        p = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                           text=True, capture_output=True, timeout=5, check=False)
        if p.returncode == 0:
            return int(p.stdout.splitlines()[0].strip())
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        pass
    return None


def _external_clients(port: int | None) -> bool:
    """Unknown or failed inspection is not permission to evict clients."""
    if port is None:
        return True
    try:
        p = subprocess.run(["ss", "-Htn", "state", "established", f"( sport = :{port} )"],
                           text=True, capture_output=True, timeout=5, check=False)
        return p.returncode != 0 or bool(p.stdout.strip())
    except (OSError, subprocess.TimeoutExpired):
        return True


class ModelLifecycle:
    """Serialize local model work and start/release only cooperative resources.

    The flock spans each complete model stage (not GUI lifetime). Every CLI
    process, including those started by Studio, uses the same lock location.
    """

    def __init__(self, *, config_path: str | Path | None = None,
                 lock_path: str | Path | None = None) -> None:
        self.config_path = config_path
        self.selected_stages: list[dict] = []
        default = Path.home() / ".local/state/nemovox/model-lifecycle.lock"
        self.lock_path = Path(lock_path or os.environ.get("NEMOVOX_LIFECYCLE_LOCK", default)).expanduser()

    @property
    def selected_journal(self) -> Path:
        return self.lock_path.with_name(self.lock_path.name+".selected.json")

    def inspect(self, resource: ModelResource) -> dict[str, str | bool]:
        """Read-only status for Studio; never starts/stops or loads any model."""
        if resource.adapter in REASONING_ADAPTERS:
            installed=reasoning_available(resource)
            return {"state": "startable_local_worker" if installed else "worker_unavailable",
                    "ready": False, "managed": True, "startable": installed}
        if resource.adapter == "moss_events":
            installed = (Path(resource.checkpoint_path or "").is_dir()
                         and Path(resource.checkpoint_path or "", "config.json").is_file()
                         and bool(resource.worker_python) and Path(resource.worker_python).is_file())
            # This is availability, not proof of runtime or GPU admission.
            return {"state": "startable_local_worker" if installed else "worker_unavailable",
                    "ready": False, "managed": True, "startable": installed}
        raise ResourceLifecycleError("unsupported_lifecycle_adapter", resource.adapter)

    @contextmanager
    def _lock(self, *, timeout_override_s: float | None = None) -> Iterator[None]:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            fd = os.open(self.lock_path,
                         os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW,
                         0o600)
        except OSError as exc:
            raise ResourceLifecycleError("resource_lock_unavailable", type(exc).__name__) from exc
        with os.fdopen(fd, "a+b") as handle:
            st = os.fstat(handle.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
                raise ResourceLifecycleError("resource_lock_permissions")
            # Bounded cross-CLI admission, never an infinite wait on stale work.
            try:
                timeout = float(os.environ.get("NEMOVOX_LIFECYCLE_LOCK_TIMEOUT_S", "900"))
            except ValueError as exc:
                raise ResourceLifecycleError("invalid_lifecycle_lock_timeout") from exc
            if not 0.1 <= timeout <= 7200:
                raise ResourceLifecycleError("invalid_lifecycle_lock_timeout")
            if timeout_override_s is not None:
                # Zero preserves nonblocking orphan recovery. A worker can
                # shorten, but never extend, the configured shared lease wait.
                if (type(timeout_override_s) not in (int, float)
                        or not math.isfinite(timeout_override_s) or timeout_override_s < 0):
                    raise ResourceLifecycleError("invalid_lifecycle_lock_timeout")
                timeout = min(timeout, timeout_override_s)
            deadline = time.monotonic() + timeout
            while True:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError as exc:
                    if time.monotonic() >= deadline:
                        raise ResourceLifecycleError("resource_lease_timeout") from exc
                    time.sleep(min(0.25, max(0., deadline - time.monotonic())))
            prior_sigterm = None
            restore_signal = threading.current_thread() is threading.main_thread()
            if restore_signal:
                prior_sigterm = signal.getsignal(signal.SIGTERM)

                def _on_sigterm(_signum, _frame):
                    # Studio cancellation sends TERM to the CLI's process
                    # group. Raising in Python unwinds owned-unit cleanup.
                    raise KeyboardInterrupt("Nemovox model-stage cancelled by SIGTERM")

                signal.signal(signal.SIGTERM, _on_sigterm)
            try:
                from nvidia_transcribe.owned_model_unit import recover_selected
                try:
                    recover_selected(self.selected_journal)
                except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError) as exc:
                    raise ResourceLifecycleError("selected_orphan_recovery_unverified",type(exc).__name__) from exc
                yield
            finally:
                try:
                    if restore_signal:
                        signal.signal(signal.SIGTERM, prior_sigterm)
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def reconcile_idle_owned(self) -> dict[str, str]:
        """Recover the journal-bound native unit without preempting live work."""
        try:
            with self._lock(timeout_override_s=0.0):
                _service_config(self.config_path)
                return {"status": "idle_reconciled"}
        except ResourceLifecycleError as exc:
            if exc.status == "resource_lease_timeout":
                return {"status": "active_model_stage"}
            raise

    @contextmanager
    def endpoint(self, resource: ModelResource, *, qwen_snapshot=None) -> Iterator:
        if resource.adapter in REASONING_ADAPTERS:
            from nvidia_transcribe.specialist_runtime import qwen4_session
            _service_config(self.config_path)
            with self._lock():
                snapshot=qwen_snapshot or observe_runtime(resource)
                with qwen4_session(resource,self,snapshot) as guard:
                    yield guard
            return
        raise ResourceLifecycleError("unsupported_lifecycle_adapter", resource.adapter)

    @contextmanager
    def worker(self, *, resource_name: str, min_free_vram_mb: int = 8500,
               lock_timeout_s: float | None = None) -> Iterator[None]:
        """One on-demand CUDA worker, never a persistent service takeover."""
        _service_config(self.config_path)
        with self._lock(timeout_override_s=lock_timeout_s):
            free = _free_vram_mb()
            if free is None:
                raise ResourceLifecycleError("gpu_telemetry_unavailable", resource_name)
            if free < min_free_vram_mb:
                raise ResourceLifecycleError("gpu_capacity_blocked",
                                             f"{resource_name}: insufficient free VRAM for explicitly configured CUDA worker")
            yield



def observe_runtime(resource: ModelResource):
    """The selected installation as it is now, whichever runtime serves it."""
    if resource.adapter == "basalt":
        from nvidia_transcribe.basalt_runtime import BasaltSnapshot
        return BasaltSnapshot.observe(resource)
    from nvidia_transcribe.qwen4_runtime import Qwen4Snapshot
    return Qwen4Snapshot.observe(resource)


class _DeferredTextClient:
    """Acquire a text service at the first uncached inference request.

    A stage can use several reasoning resources. Each has its own client; all of
    them form one group that shares the job's attempt journal and holds at most
    one running session, because the models do not fit on the GPU together.
    """

    def __init__(self, manager: ModelLifecycle, resource: ModelResource, *,
                 timeout_s: float = 180.0, reasoning_effort: str | None = None,
                 wire_protocol: str = "ninfer_messages", recover_verified_errors: bool = False,
                 uses: ReasoningUses = BUILT_IN, group: list | None = None) -> None:
        if wire_protocol != "ninfer_messages" or resource.adapter not in REASONING_ADAPTERS:
            raise ValueError("Unsupported managed text-review wire protocol")
        self.manager = manager
        self.resource = resource
        self.timeout_s = timeout_s
        self.reasoning_effort = reasoning_effort
        self.wire_protocol = wire_protocol
        self._scope = None
        self._client = None
        self._guard = None
        self.attempt_journal = None
        self.verified_errors = []
        self.recover_verified_errors = recover_verified_errors
        self._completion_lock = threading.Lock()
        self.qwen_snapshot = observe_runtime(resource)
        self.reasoning_uses = uses
        self._session_uses: set[str] = set()
        self._group = [] if group is None else group
        self._group.append(self)

    def for_use(self, name: str) -> "_UseClient":
        """This stage's client for one named use, on the resource configured for it."""
        resource = self.reasoning_uses.resource(name)
        target = self._group[0]  # the stage's own resource
        if resource is not None:
            wanted = resource.fingerprint()
            target = next((c for c in self._group if c.resource.fingerprint() == wanted), None)
            if target is None:
                target = _DeferredTextClient(self.manager, resource, timeout_s=self.timeout_s,
                    reasoning_effort=self.reasoning_effort, wire_protocol=self.wire_protocol,
                    recover_verified_errors=self.recover_verified_errors, uses=self.reasoning_uses,
                    group=self._group)
                target.attempt_journal = self.attempt_journal
        if name in VISUAL_USES and not getattr(target.qwen_snapshot, "vision", True):
            raise ResourceLifecycleError("reasoning_resource_without_vision", name)
        return _UseClient(target, name)

    @property
    def execution_fingerprint(self):
        return self.qwen_snapshot.identity if self.qwen_snapshot is not None else self.resource.fingerprint()

    @property
    def execution_receipt(self):
        return self.qwen_snapshot.receipt() if self.qwen_snapshot is not None else None

    def check_execution_identity(self):
        if self.qwen_snapshot is not None:
            try:
                self.qwen_snapshot.check(content=True)
            except (OSError,ValueError,subprocess.SubprocessError) as exc:
                raise ResourceLifecycleError("qwen4_installation_changed_during_execution") from exc

    def bind_native_attempt_journal(self, checkpoint):
        if self.qwen_snapshot is None:
            return
        from nvidia_transcribe.ninfer_native_contract import NInferAttemptJournal
        if checkpoint is None or any(c._scope is not None for c in self._group):
            raise ValueError("Owned canonical review requires a job checkpoint before acquisition")
        journal = NInferAttemptJournal(checkpoint)
        if self.attempt_journal is not None and self.attempt_journal.pending != journal.pending:
            raise ValueError("Cannot rebind the owned review to another job")
        try:
            journal.check_clear()
        except (OSError,ValueError) as exc:
            raise ResourceLifecycleError("ninfer_unresolved_attempt") from exc
        for client in self._group:
            client.attempt_journal = journal

    def complete(self, **kwargs):
        if not self._completion_lock.acquire(blocking=False):
            raise ResourceLifecycleError("ninfer_concurrent_native_request")
        try:
            return self._complete_with_recovery(**kwargs)
        finally:
            self._completion_lock.release()

    def complete_without_recovery(self, **kwargs):
        """Use the same owned/journaled client, without native error redispatch."""
        if not self._completion_lock.acquire(blocking=False):
            raise ResourceLifecycleError("ninfer_concurrent_native_request")
        try:
            return self._complete_with_recovery(allow_verified_error_recovery=False, **kwargs)
        finally:
            self._completion_lock.release()

    def _complete_with_recovery(self, *, allow_verified_error_recovery=True, **kwargs):
        from nvidia_transcribe.ninfer_messages_client import VerifiedNativeError
        try:
            return self._complete_once(**kwargs)
        except VerifiedNativeError as exc:
            observed = {"receipt": exc.receipt, "recovery": "not_attempted"}
            self.verified_errors.append(observed)
            if not allow_verified_error_recovery or not self.recover_verified_errors or not exc.recovery_eligible:
                raise
            try:
                reserved = self.attempt_journal.reserve_error_recovery(exc.receipt)
            except (OSError, ValueError, TypeError, KeyError) as failure:
                raise ResourceLifecycleError("ninfer_error_recovery_reservation_unverified",
                                             type(failure).__name__) from failure
            if not reserved:
                observed["recovery"] = "budget_exhausted"
                raise
            observed["recovery"] = "reserved"
            # The failed native session is poisoned. A new request cannot be
            # dispatched until normal owned cleanup and fresh admission pass.
            try:
                self.close()
                self.check_execution_identity()
                response = self._complete_once(recovery_receipt=exc.receipt, **kwargs)
            except VerifiedNativeError as second:
                observed["recovery"] = "verified_failure"
                self.verified_errors.append({"receipt": second.receipt, "recovery": "not_attempted"})
                raise
            except BaseException:
                observed["recovery"] = "failed_or_unverified"
                raise
            observed["recovery"] = "response_verified"
            response["_client_request_diagnostics"]["verified_error_recovery"] = exc.receipt
            return response

    def _complete_once(self, *, recovery_receipt=None, use=None, **kwargs):
        if self.qwen_snapshot is not None:
            if self.attempt_journal is None:
                raise ResourceLifecycleError("ninfer_job_journal_required")
            try:
                self.attempt_journal.check_clear()
            except (OSError,ValueError) as exc:
                raise ResourceLifecycleError("ninfer_unresolved_attempt") from exc
        if self.qwen_snapshot is not None:
            caps = [kwargs.get("max_tokens", 2048), kwargs.get("retry_max_tokens")]
            if any(type(cap) is not int or cap >= self.qwen_snapshot.context_limit
                   for cap in caps if cap is not None):
                raise ValueError("Declared context capacity admission failed")
        if self._scope is None:
            # Another model may still hold the GPU: release it first.
            for client in self._group:
                client._release()
            self.check_execution_identity()
            scope = self.manager.endpoint(self.resource, **({"qwen_snapshot":self.qwen_snapshot} if self.qwen_snapshot is not None else {}))
            self._guard = scope.__enter__()
            self._scope = scope
            if self.resource.adapter == "basalt":
                from nvidia_transcribe.basalt_messages_client import BasaltMessagesTextClient as TextClient
            else:
                from nvidia_transcribe.ninfer_messages_client import NInferMessagesTextClient as TextClient
            self._client = TextClient(
                base_url=self.resource.endpoint or "",
                model=self.resource.model or "",
                timeout_s=self.timeout_s, reasoning_effort=self.reasoning_effort,
                owned_local_model=True, owner_guard=self._guard,
                context_limit=self.qwen_snapshot.context_limit,
                attempt_journal=self.attempt_journal,
                **({"recovery_receipt": recovery_receipt} if recovery_receipt is not None else {}),
            )
        if self._guard is not None:self._guard()
        if use is not None:
            self._session_uses.add(use)
        response=self._client.complete(**kwargs)
        if self._guard is not None:self._guard()
        return response

    def mark_review_failed(self) -> None:
        """Record a terminal review error caught by the canonical review loop.

        Only the current owned session is affected. No resource acquisition,
        exception injection, or carryover to a subsequent session.
        """
        for client in self._group:
            if client._guard is not None:
                client._guard.mark_failed()

    def close(self, exc_type=None, exc=None, traceback=None) -> None:
        """Release whichever of this stage's sessions is running."""
        for client in self._group:
            client._release(exc_type, exc, traceback)

    def _release(self, exc_type=None, exc=None, traceback=None) -> None:
        if self._scope is not None:
            scope, self._scope = self._scope, None
            self._guard = None
            self._client = None
            # Explicit mid-stage release is a normal exit. A failed/cancelled
            # managed body must deliver its actual exception to the owned scope.
            stages = getattr(self.manager, "selected_stages", [])
            before = len(stages)
            uses, self._session_uses = sorted(self._session_uses), set()
            try:
                scope.__exit__(exc_type, exc, traceback)
            finally:
                # Which calls this session served, so model switches are visible.
                if uses and len(stages) > before:
                    stages[-1]["reasoning_uses"] = uses


class _UseClient:
    """One named use's view of the client that serves it."""

    def __init__(self, target: _DeferredTextClient, name: str) -> None:
        self._target = target
        self._name = name

    def __getattr__(self, key):
        return getattr(self._target, key)

    def complete(self, **kwargs):
        return self._target.complete(use=self._name, **kwargs)

    def complete_without_recovery(self, **kwargs):
        return self._target.complete_without_recovery(use=self._name, **kwargs)


@contextmanager
def managed_text_client(manager: ModelLifecycle, resource: ModelResource, *,
                        timeout_s: float = 180.0,
                        reasoning_effort: str | None = None,
                        wire_protocol: str = "ninfer_messages",
                        recover_verified_errors: bool = False,
                        uses: ReasoningUses = BUILT_IN) -> Iterator[_DeferredTextClient]:
    """Use the owned native Messages lifecycle for bounded reasoning.

    ``resource`` serves every use that ``uses`` does not give its own resource.
    """
    client = _DeferredTextClient(manager, resource, timeout_s=timeout_s,
                                 reasoning_effort=reasoning_effort,
                                 wire_protocol=wire_protocol,
                                 recover_verified_errors=recover_verified_errors, uses=uses)
    exc_info = (None, None, None)
    try:
        yield client
    except BaseException as exc:
        exc_info = (type(exc), exc, exc.__traceback__)
        raise
    finally:
        client.close(*exc_info)
        for member in client._group:
            member.check_execution_identity()

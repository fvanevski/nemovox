# Resource lifecycle

MOSS and selected specialist MT are isolated local GPU workers, admitted under the cooperative model-stage lock and actual free-memory checks. They exit when the stage finishes. Never stop an unrelated service, silently downgrade device or implicitly download weights. The optional FireRed AED observation worker explicitly uses CPU.

NemoVox admits general-purpose reasoning only through the owned Qwen4 transient native session (#76, deployed). Healthy external endpoints and generic service mappings are not adopted. The lifecycle configuration must contain an empty services mapping; recovery uses the selected-unit journal under the cooperative lease. Preserve exact ownership, capacity and release checks; never stop unrelated services.

NInfer Messages uses explicit bounded per-request thinking and JSON Schema. No fallback to unbounded thinking. Offline rerender does not acquire inference resources. Studio status is read-only.

The [#67 NInfer transition](https://github.com/fvanevski/nemovox/issues/67#issuecomment-7523222263) is accepted and deployed within its scoped engineering/strategic disposition; #62 Basalt is historical. Future changed serving or lifecycle behavior requires isolated qualification and separate activation authority. See [configuration](CONFIGURATION.md) and [application architecture](../ARCHITECTURE.md).

## Selected transient stages

Hy-MT3 and PLaMo share the admitted vLLM interpreter but run in separate uniquely owned transient user units, sequentially under the existing cooperative lease. The selected NInfer launcher runs in an independently owned transient unit; dedicated loopback port 18082 must be unbound. Port 8001 is the resident host LLM route, not a NemoVox serving endpoint. Verify cgroup, invocation, executable, cwd and listener. Derive only the private native request-log destination, dedicated port and fresh cryptographically random 256-bit session key in the private 0600 TOML, preserving all other parsed template values. Authenticate model readiness and every native request with that key; reject missing and incorrect credentials on model and both generation routes before native inference. The negative startup probes use non-generating invalid bodies. The fresh native log must still contain no request activity before first dispatch. No alternate endpoint is contacted. Never export the key, private TOML, Authorization headers or unreviewed engine logs. Session authentication guards accidental/unauthorized API callers; it is not a sandbox against processes with access to the same OS user files. Free-memory admission requires 24000 MiB for MT and 27000 MiB for Qwen4. The operator authorizes capacity-based GPU coexistence: resident embeddings, desktop, media playback/transcoding and other unrelated workloads do not independently block admission, and their names, executables or memory allocations do not grant lifecycle authority. Unavailable/invalid required GPU telemetry or insufficient free memory blocks acquisition. A passing capacity observation is not a reservation; ordinary startup/OOM/runtime failures remain visible. During execution the sampler records owned and nonowned usage without requiring a static background process set. On release, require the verified unit/cgroup/port cleanup and absence of observed owned GPU contexts, allowing bounded driver teardown; a positively identified reused PID is not the original context. The receipt field gpu_restored refers to owned release, not restoration of the entire device to its original free-memory number. Record before/after device and nonowned memory separately. Recheck actual available capacity before every subsequent acquisition. A private selected-unit journal adjacent to the existing lease records owner PID/start/boot and invocation identity. New Qwen4 v2 journals additionally bind port 18082; historical v1 Qwen4 journals retain their original 8001 release boundary. Never retarget a historical journal to the current port. Reconcile only under the lease, only after owner death and exact identity proof; unresolved ownership blocks instead of deleting the journal or stopping other services. The journal is cleared only after restoration. Do not manually remove a blocker to continue. Model logs/requests remain owner-local. For selected transient serving units, release permits a three-second natural TCP drain grace (100 ms polling, existing bounded native inspection timeouts). Each retry reauthenticates the owned unit; a persistent established connection, unavailable inspection without a subsequent positive clear observation, or changed ownership blocks stop and retains the journal. This is not a client eviction or inference retry policy. A successful generation is not semantic approval. Preserve original receipts instead of expecting regenerated text to be deterministic. For future isolated qualification preserve deployed service bindings and model assets until authorized activation; never delete user data or external assets as part of application retirement.

### Persistent specialist compiler caches

The isolated selected MT worker retains compilation/JIT/autotune artifacts beneath
`/workspace/.cache/models/vllm/nemovox/<model-id>/<runtime-key>/`.
The worker itself configures VLLM_CACHE_ROOT, TRITON_CACHE_DIR,
TORCHINDUCTOR_CACHE_DIR, FLASHINFER_WORKSPACE_BASE and CUDA_CACHE_PATH before engine imports;
an operator shell export is not sufficient because worker launch clears the
environment. The namespace is derived from the selected model/settings identity,
actual worker interpreter and installed distribution versions, GPU/driver, the
installed vLLM package, and the compilers with the environment they are found
through. The worker always runs with the system `PATH` and takes its CUDA
toolkit from `CUDA_HOME` (else `CUDA_PATH`, else the `nvcc` on the caller's `PATH`), so a new terminal, Studio, or a job that has already
read video selects the same namespace. The kernel version, prompts and worker code
do not select one: they cannot change compiled code. Native library cache keys
still apply. An identity change selects another
namespace, not a destructive cache purge. The compiler cache does not change
generation settings or replace normal model and lease admission. Downloaded
assets, HF_HOME, HOME, XDG_CACHE_HOME, requests, responses, job logs and temporary
files remain in job scratch. FlashInfer 0.7.0.post1 also writes its native JIT
compiler diagnostic log inside the persistent workspace; this is not a request log.
The installed FlashInfer cubin/AOT provider is not
overridden. These caches can contain executable code: use owner-only private
NemoVox namespaces with trusted ancestors and never import unknown caches,
share writable namespaces across users, or auto-delete other model caches.
Cache directory preparation fails closed on unsafe paths. Batch receipts record
the configured namespace and whether cache directories already had entries;
that is not proof of a cache hit. Measure actual cold/warm startup separately.
The original ordinary acceptance results remain bound to their original
execution head; do not edit or regenerate the blinded semantic materials.

### Transient-worker startup refinement (issue #60)

The worker also sets `TORCH_CUDA_ARCH_LIST=12.0`, `CUDA_CACHE_MAXSIZE=4294967296`
and `VLLM_ENABLE_STARTUP_PLAN=1`. These are part of the cache-policy identity,
not arbitrary inherited shell settings. The CUDA cache maximum is a limit, not a
reservation. Startup plans retain native hardware/configuration fingerprints and
free-memory admission; no forced KV-cache allocation or profiling bypass.
Native vLLM may skip profiling only when its plan is applicable. Inspect actual
native save/apply/miss diagnostics, not just directory presence.

Checkpoint bytes are hashed once per installation. The worker records the
device, inode, size, mtime and ctime of every hashed file, owner-only, under
`nemovox/verified/<model-id>.json`, bound to the manifest digest. While all of
them are unchanged, later jobs check the file inventory, types and sizes without
reading the 17 GB again; any difference, or a missing or unreadable record,
hashes everything. Batch receipts say which happened (`checkpoint_bytes`).
Do not manually rewrite native compiler hashes, force AOT loads or pickle
arbitrary functions.

The selected default Hy-MT3 inference settings are unchanged. Earlier graph-mode diagnostics and their results are retained in the exact historical Git commits, not as runtime consumers or fixtures.

References (selected vLLM 0.32.0):
- https://docs.vllm.ai/en/v0.32.0/api/vllm/v1/worker/startup_plan/
- https://docs.vllm.ai/en/v0.32.0/design/cuda_graphs/
- https://docs.vllm.ai/en/v0.32.0/api/vllm/compilation/decorators/
- https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html

### Rolling Qwen4 execution

The configured local installation can advance between jobs without a repository
pin update. Before active review the managed client captures a single installation
snapshot (executable/config content plus checkpoint resolved-path/stat identity,
not checkpoint content) and uses it for all review and same-resource visual calls, including
after release/reacquisition for acoustic evidence. Review progress and visual
provider identities include the actual snapshot. Verify asset and locator
continuity at acquisition, request boundaries and release, including cache-only
continuation. Receipt policy v4 explicitly distinguishes checkpoint installation
identity from content verification; full checkpoint hashing is not on this path.
Current-version cache signatures incorporate the new identity and reject
incompatible old progress. Explicit diagnostic hashing is not runtime admission.
Preserve the same owned endpoint, exclusive lease, bounded native
Messages protocol and positive release proof. A version update is not permission
to switch a live process, bypass identity checks, substitute a different model
family or adopt an external endpoint. A new compatible operator installation is
admitted on the next job; actual runtime qualification remains required for
promotion. See CONFIGURATION.md and SEMANTIC_CONTROLS.md. Declared context is bound to the observed JSON; the conservative text wire-size proxy and reported native usage are recorded for admission. Vision uses native token accounting, not base64 byte length as a token estimate.


An owned Qwen4 stage receipt distinguishes verified release from the managed
caller's exit: `stage_completed` means the managed body returned normally
(or explicitly released the endpoint before another resource stage) without
a terminal review error marked for that session. Required review errors caught
by the canonical review loop mark the active owned session failed before any
later resource switch; the failed translation contract is still published.
The marker is sticky only for that session, not subsequent acquisitions.
Recovered attempts and admitted deferred outcomes do not themselves mark a
terminal review error. The overall semantic result remains in the review
summary. Exceptions and cancellation propagate into the owned session, with
release still required and `stage_completed=false` when release is verified.
Private scratch is removed only after a normal, unmarked body exit and verified
release/installation identity; retain it on terminal review error, interrupted
execution or unverified cleanup for owner-local diagnosis. No request logs are exported.

Every physical NInfer Messages attempt requires fresh schema-v33 native start/done rows, matching response and request identity, full cached plus uncached prompt accounting, effective budget and terminal state. Unknown transport/ownership/terminal outcome poisons the session and retains the durable intent. Only a verified native length stop permits bounded retry. Requested effort is distinct from an independently observed effective effort; the latter is not exposed by the observed log.

Canonical review binds a private durable physical-request intent to its output directory before POST. An independently correlated terminal receipt is durably written before the intent is cleared. An unresolved intent blocks same-directory review after process/session restart, including fresh-translation flags and runtime changes. Preserve it and its owner-local diagnostic directory for adjudication; never manually delete a blocker to continue. A separately authorized new output directory is a new execution, not continuation of the unknown attempt. These hidden metadata files use non-artifact extensions and contain no raw dialogue or provider payloads. Normal complete-job continuation and offline rerender remain inference-free.

### Basalt sessions

A `basalt` resource uses the same lease, transient unit, port 18082, release checks and per-job attempt journal as NInfer. The differences:

- **Process.** The unit runs the checkout's own `.venv/bin/python -m serve.server`, which starts the engine as a child. The listener check is on that Python process; the engine must be in the same unit.
- **Private files.** The session configuration, the random session key (`--api-key-file`, mode 0600) and the usage totals live in the session's private directory. The key is never an argument. Only loopback listens; the operator's port, web, origin and idle-unload settings are dropped, and no conversation cache is written to disk, wherever the operator's file sets one. Basalt still appends counters and timings, without request text, to its own `~/.cache/basalt/<model>/engine.log`.
- **Identity.** The engine, Python, configuration and every `serve/**/*.py` file are bound by content; the model pack by path and filesystem identity. A change during a session stops the job.
- **Admission.** 24000 MiB of free GPU memory.
- **Proof of each request.** The server must be idle before dispatch. Afterwards its request history, running totals and one terminal log line must all show exactly one new request with the reply's token counts and stop reason. Anything else leaves the attempt unresolved: it is kept, blocks the job on every runtime, and is never sent again.
- **Not reported.** Basalt gives no count of thinking tokens, so that figure is null in receipts. `thinking_budget_reached` records whether the limit was hit. The verified-error recovery below is NInfer only.

When uses are on different resources, the running session is released normally before the next is admitted. An explicit release (before acoustic work, for example) frees whichever session is running.

### Verified native errors and bounded recovery

A fresh owned v33 non-streaming Messages `request_start` / `request_error`
pair plus the actual matching HTTP 500 API-error body can establish a failed
execution, not a successful response. NemoVox verifies identity, requested
controls, unique native IDs and exact byte commitments before settling the
intent to an immutable `.ninfer-error-<client-request-id>.json` terminal
beside the checkpoint. The last successful terminal is separate. Failed
response text is not selected; native usage is unavailable, not zero. Raw
request/response and native logs remain in the failed private session.

The canonical subtitle review route permits one additional physical attempt
per bound checkpoint for the specifically verified grammar-rejection error,
only when no earlier physical completion in that logical call was admitted.
A durable exclusive `.ninfer-recovery` reservation precedes release and
fresh owned admission. The retry must have identical wire bytes, cap, runtime
identity and a distinct session; the usual completion-length retry remains
bounded. A second verified error stops, and any unverified outcome stays
blocking. Research callers do not implicitly receive this extra allowance.
The review summary separates `native_verified_errors` from successful
`native_attempts`; successful-token totals exclude unknown failed work and
cannot be treated as total device cost. No historical inflight marker is
reclassified or removed by this implementation.

# Resource lifecycle

MOSS and selected specialist MT are isolated local GPU workers, admitted under the cooperative model-stage lock and actual free-memory checks. They exit when the stage finishes. Never stop an unrelated service, silently downgrade device or implicitly download weights. The optional FireRed AED observation worker explicitly uses CPU.

Text inference may use a healthy unowned endpoint without modifying it, or acquire a verified Nemovox-owned service using the configured unit, model, endpoint and resource markers. Stop only the exact owned invocation when safe; never preempt live external clients or active cooperative leases. Startup/readiness, timeouts, signal handling and idle recovery remain subject to resource_lifecycle.py. The example lifecycle config is empty. Explicit generic text services may be configured for supported generic roles; selected Qwen4 uses the owned transient session.

Basalt Messages enforces the supported thinking contract independently of final response capacity; do not silently fall back to unbounded thinking. Offline rerender does not acquire inference resources. Studio status is read-only; an installed local worker is startable, not an already-running HTTP endpoint.

The selected Basalt integration is deployed (see [final deployed acceptance](https://github.com/fvanevski/nemovox/issues/62#issuecomment-7490223213)). For future migrations, prepare private successor resource/lifecycle config without retired bindings, verify isolated CLI/Studio and leave deployed services/checkpoints untouched until separately authorized deployment. See [configuration](CONFIGURATION.md) and [application architecture](../ARCHITECTURE.md).

## Selected transient stages

Hy-MT3 and PLaMo share the admitted vLLM interpreter but run in separate uniquely owned transient user units, sequentially under the existing cooperative lease. The selected Qwen4/Basalt launcher runs in an independently owned transient unit; port 18081 must be unbound before acquisition, and the exact loopback listener, cgroup, invocation, executable and arguments are checked. The stage uses an exact private JSON configuration copy, isolated HOME/cache/state and a mode-0600 worker log; persistent conversation caches and debug output are forbidden. No alternate endpoint is contacted. Free-memory admission requires 24000 MiB for MT and 27000 MiB for Qwen4. The operator authorizes capacity-based GPU coexistence: resident embeddings, desktop, media playback/transcoding and other unrelated workloads do not independently block admission, and their names, executables or memory allocations do not grant lifecycle authority. Unavailable/invalid required GPU telemetry or insufficient free memory blocks acquisition. A passing capacity observation is not a reservation; ordinary startup/OOM/runtime failures remain visible. During execution the sampler records owned and nonowned usage without requiring a static background process set. On release, require the verified unit/cgroup/port cleanup and absence of observed owned GPU contexts, allowing bounded driver teardown; a positively identified reused PID is not the original context. The receipt field gpu_restored refers to owned release, not restoration of the entire device to its original free-memory number. Record before/after device and nonowned memory separately. Recheck actual available capacity before every subsequent acquisition. A private selected-unit journal adjacent to the existing lease records owner PID/start/boot and invocation identity. Reconcile only under the lease, only after owner death and exact identity proof; unresolved ownership blocks instead of deleting the journal or stopping other services. The journal is cleared only after restoration. Do not manually remove a blocker to continue. Model logs/requests remain owner-local. A successful generation is not semantic approval. Preserve original receipts instead of expecting regenerated text to be deterministic. For future isolated qualification preserve deployed service bindings and model assets until authorized activation; never delete user data or external assets as part of application retirement.

### Persistent specialist compiler caches

The isolated selected MT worker retains compilation/JIT/autotune artifacts beneath
`/workspace/.cache/models/vllm/nemovox/<model-id>/<runtime-key>/`.
The worker itself configures VLLM_CACHE_ROOT, TRITON_CACHE_DIR,
TORCHINDUCTOR_CACHE_DIR, FLASHINFER_WORKSPACE_BASE and CUDA_CACHE_PATH before engine imports;
an operator shell export is not sufficient because worker launch clears the
environment. The namespace is derived from the selected model/settings identity,
actual worker interpreter and installed distribution versions, GPU/driver,
compiler environment, relevant installed vLLM source and worker/backport code.
Native library cache keys still apply. An identity change selects another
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

The exact-preimage Hy-MT3 compatibility overlay is now published atomically
under the owner-private `nemovox/overlays/<content-key>/overlay/vllm/` directory.
The key binds the complete installed package and expected patched bytes.
Every reuse checks actual package content, not only the two patched source files;
the installed package remains unmodified and the existing numerical and overflow
proof is still required. A mismatched overlay is not executed. A compatible
source change receives a new key. The overlay's package size is measured and
retained separately from compiler-cache growth. Do not manually rewrite native
compiler hashes, force AOT loads or pickle arbitrary functions.

The selected default Hy-MT3 inference settings are unchanged. Earlier graph-mode diagnostics and their results are retained in the exact historical Git commits, not as runtime consumers or fixtures.

References (selected vLLM 0.32.0):
- https://docs.vllm.ai/en/v0.32.0/api/vllm/v1/worker/startup_plan/
- https://docs.vllm.ai/en/v0.32.0/design/cuda_graphs/
- https://docs.vllm.ai/en/v0.32.0/api/vllm/compilation/decorators/
- https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html

### Rolling Qwen4 execution

The configured local installation can advance between jobs without a repository
pin update. Before active review the managed client captures a single content
snapshot and uses it for all review and same-resource visual calls, including
after release/reacquisition for acoustic evidence. Review progress and visual
provider identities include the actual snapshot. Verify asset and locator
continuity at acquisition, request boundaries and release, including cache-only
continuation. Preserve the same owned endpoint, exclusive lease, bounded native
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

Every physical Basalt Messages attempt requires a fresh native history row, cumulative-counter agreement, matching terminal-log record, full cached plus uncached prompt accounting and context admission. An unknown transport/ownership/terminal outcome poisons that session; never replay it. A verified native length stop alone permits the bounded retry policy. Request-level diagnostics distinguish requested reasoning budget, observed budget-reached event and separately reported reasoning-token use (unknown when absent).

Canonical review binds a private durable physical-request intent to its output directory before POST. An independently correlated terminal receipt is durably written before the intent is cleared. An unresolved intent blocks same-directory review after process/session restart, including fresh-translation flags and runtime changes. Preserve it and its owner-local diagnostic directory for adjudication; never manually delete a blocker to continue. A separately authorized new output directory is a new execution, not continuation of the unknown attempt. These hidden metadata files use non-artifact extensions and contain no raw dialogue or provider payloads. Normal complete-job continuation and offline rerender remain inference-free.

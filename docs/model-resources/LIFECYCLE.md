# Resource lifecycle

MOSS and explicit legacy Riva are isolated local GPU workers, admitted under the cooperative model-stage lock and actual free-memory checks. They exit when the stage finishes. Never stop an unrelated service, silently downgrade device or implicitly download weights. The optional FireRed AED observation worker explicitly uses CPU.

Text inference may use a healthy unowned endpoint without modifying it, or acquire a verified Nemovox-owned service using the configured unit, model, endpoint and resource markers. Stop only the exact owned invocation when safe; never preempt live external clients or active cooperative leases. Startup/readiness, timeouts, signal handling and idle recovery remain subject to resource_lifecycle.py. The example lifecycle config now contains only the owned text-review unit.

NInfer Messages enforces the supported thinking contract independently of final response capacity; do not silently fall back to unbounded thinking. Offline rerender does not acquire inference resources. Studio status is read-only; an installed local worker is startable, not an already-running HTTP endpoint.

Migration: prepare private resource/lifecycle config without retired ASR service mappings, verify in an isolated Studio instance, and leave live host services/checkpoints untouched until separately authorized deployment.

## Selected transient stages

Hy-MT3 and PLaMo share the admitted vLLM interpreter but run in separate uniquely owned transient user units, sequentially under the existing cooperative lease. The selected Qwen4/NInfer binary runs in an independently owned transient unit; port 8001 must be unbound before acquisition, and the exact loopback listener, cgroup, invocation, executable and arguments are checked. The private config changes only the request-log destination. No alternate endpoint is contacted. Free-memory admission requires 24000 MiB for MT and 27000 MiB for Qwen4; unknown competing compute blocks, except the specifically corroborated existing KWin desktop identity. GPU restoration and group emptiness are required before subsequent acquisition. A private selected-unit journal adjacent to the existing lease records owner PID/start/boot and invocation identity. Reconcile only under the lease, only after owner death and exact identity proof; unresolved ownership blocks instead of deleting the journal or stopping other services. The journal is cleared only after restoration. Do not manually remove a blocker to continue. Model logs/requests remain owner-local. A successful generation is not semantic approval. Preserve original receipts instead of expecting regenerated text to be deterministic. Keep current service bindings and model assets through acceptance; no production unit changes or checkpoint deletion during the isolated campaign.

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

The selected default Hy-MT3 inference settings are unchanged. The explicit
`scripts/issue60_transient_mt.py` diagnostic supports only
FULL_AND_PIECEWISE, FULL_DECODE_ONLY and NONE, with the same native request
construction, model, cap, precision, device, ownership and cleanup. NONE
disables graph capture without setting enforce_eager. The runner changes only
the requested graph mode/capture sizes, records effective engine settings and
retains a private native log for diagnosis. All diagnostic identities are distinct
from production identities, even the control mode. Diagnostic outputs must
never populate production translation checkpoints. Cache namespaces distinguish
effective graph settings. The production default is changed only after Central
adjudication of the matched results. See ISSUE_60_TRANSIENT_MT_HANDOFF.md.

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
promotion. See CONFIGURATION.md and ISSUE_60_REVIEW_REMEDIATION_HANDOFF.md.

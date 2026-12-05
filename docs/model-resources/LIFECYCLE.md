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
TORCHINDUCTOR_CACHE_DIR and FLASHINFER_WORKSPACE_BASE before engine imports;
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

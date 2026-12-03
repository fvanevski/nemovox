# Issue #58 — local handoff A + evaluation preparation

## Authority and scope

Repository fvanevski/nemovox, branch issue/58. Exact staging commit supplied in kickoff; accepted production base 9a0c7e4c1fcb5b663af7d89379eec65a2cde52bc. Read AGENTS.md, this file, FUNCTION_AUTHORITY.md and EVALUATION_CONTRACT.md. Follow issue #58 with both Dec 3 addenda, parent #57 and #59 SM120 screening update. This is one consolidated host evidence campaign: actual installed resource and baseline identity, deterministic collector validation, exposed corpus provenance and independent cohort feasibility. Central owns next runner/adapter design and final grading. No comparative inference, no production model routing, no model loads or service starts/stops, no downloads, installs, engine upgrades, kernel tuning, new PR or issue closure.

LOCAL_AGENT_PRIMARY=build (authorized preparation and test scratch; host read-only except private scratch)
SEMANTIC_REMEDIATION=forbidden
MECHANICAL_REMEDIATION=allowed (canonical formatting/import ordering only, in disposable worktree)
REMOTE_UPDATE=forbidden (return mechanical diff privately; Central owns branch)
INDEPENDENT_PR_REVIEW=forbidden
REPOSITORY_VERIFY_AUTHORITY=local-focused CPU; no final full-suite gate in this slice
LOCAL_HOST_VALIDATION=required
SERVICE_BACKED_VALIDATION=read-only metadata only; no inference
PRODUCTION_MUTATION=forbidden

## 1. Authenticate and prepare

Launch context is normal owner checkout (normally /workspace/nvidia-transcribe). Confirm remote identity and nearest instructions; do not alter owner checkout, existing branch, current service or untracked outputs. Use native Git, not memory. Fetch exact remote branch selector from origin before creating a disposable worktree, e.g. git fetch origin refs/heads/issue/58; git rev-parse FETCH_HEAD; require equality to kickoff exact commit; git cat-file -t <staging commit> must be commit. Check git ls-remote origin refs/heads/issue/58; require same SHA. Check main and #56 accepted identity without changing them. Create a unique owner-only scratch root under /tmp via mkdir -m 700 (collision: choose new unique name, never delete existing); git worktree add --detach <scratch>/candidate <staging commit>. Prove checkout exact SHA and clean git status --short. If harness denies native Git setup, use its documented supported preparation route, never bypass policy. Retain scratch for evidence.

Authenticate owner orchestration .venv/bin/python (and actual worker interpreters) without installing anything. In candidate worktree use PYTHONPATH=src:. and owner interpreter absolute path; prove nvidia_transcribe and scripts.capability_inventory imports resolve to candidate, not owner checkout. Use -B or PYTHONDONTWRITEBYTECODE=1 for metadata. Use actual effective resource config from owner/runtime (NEMOVOX_MODEL_RESOURCES or actual explicit path; local filename only if actually selected), not example file as live authority. Resolve effective environment override differences without dumping secrets. Record config hash privately, not raw config. Separate current live unit binding from registry defaults.

## 2. Deterministic implementation validation

From candidate root (substitute actual owner interpreter):
- PYTHONPATH=src:. /workspace/nvidia-transcribe/.venv/bin/python -m pytest -q -m 'not gpu' tests/test_capability_inventory.py tests/test_model_resources.py
- PYTHONPATH=src:. /workspace/nvidia-transcribe/.venv/bin/python -m scripts.capability_inventory --help
- git diff --check; git status --short.
Capture native exit status, counts, import provenance and bounded failures. No full unrelated GPU/Studio pipeline campaign; source-only diagnostic script does not touch production. Resolve routine path/config/venv binding and safe output permission issues locally; don't redesign collector or tests. If one failure blocks collector, still complete remaining independent host evidence in same campaign by narrow read-only native checks and report discrepancy. Do not fabricate PASS.

## 3. Batched resource inventory (no inference)

Use owner-only evidence directory (mkdir -m 700 <scratch>/evidence); private inventory file exclusive creation. First identify actual owner resource config and current text-review service's model/draft path and runtime identity using read-only unit metadata and process inspection. Never print raw environment, ExecStart with credentials or raw cmdline; parse only allowlisted model/draft path, engine/precision/context/KV/activation/weight, device/kernel, template, decoding, speculation and endpoint fields. Record PID/start/invocation identity only if actually running; inactive unit configured is not executing proof. Do not start it. Inspect local unit and wrapper for selected binary and actual arguments; hash binary and relevant config/template/launcher bytes privately. If no running process, mark configured vs observed separately. Use read-only version/help only where documented not to initialize model or allocate GPU. No probing arbitrary external endpoint.

From candidate root, execute collector once with explicit effective config if applicable and exact text checkpoint/draft asset paths, including additional required tokenizer or adapter directory where separately stored. Command shape (replace placeholders with authenticated actual values; omit --resources only if actual process environment/default is authoritative):
PYTHONPATH=src:. /workspace/nvidia-transcribe/.venv/bin/python -m scripts.capability_inventory --resources <effective-config> --model-root /workspace/models --asset text-control=<exact-checkpoint-path> --asset text-draft=<exact-draft-path> --hash-asset role-riva_translation --hash-asset text-control --hash-asset text-draft --output <scratch>/evidence/inventory.json
Omit draft options if no draft actually configured; add named assets for actual external dependencies; if effective text checkpoint is unknown, omit its asset/hash and classify unknown explicitly. If Riva configured role absent/invalid, classify native error and use bounded native inventory, not substitute another model. For a full content hash already authenticated by an immutable external manifest, verify actual file membership and exact digest provenance, avoid redundant expensive reads only when equivalence proven. The collector hashes explicit controls (large but bounded sequential I/O) and metadata only for other configured assets. Stop hashing if storage load threatens active jobs; record partial. Do not recursively hash all models or follow unrelated links; directory symlinks/partial manifest are explicit limitations. No raw model config or tokenizer content in public output. Use supplemental read-only sha256sum on specifically admitted files when collector cannot handle known symlink snapshot layout; retain manifest and status rather than label partial exact.

Supplement inventory with actual installed candidate directories and formats (NVFP4/FP8, GGUF, BF16, weight/activation/KV exclusions, draft/adapter), checkpoint origin/revision and license evidence (local card/metadata or established prior receipts, no network/download; unknown explicit); actual file manifest including tokenizer/template identity and external dependencies. Distinguish advertised vs installed vs actually verified. Inventory driver/toolkit, worker Python metadata, installed vLLM/FlashInfer/CUTLASS/compressed-tensors/ModelOpt/NInfer/llama.cpp where present; NInfer exact binary/build/runtime flags and supported format/kernel route using local docs/help/previous authenticated runtime logs if available. Actual SM120 support from existing source-bound startup/engine evidence only; no model load, no new inference. Record GPU compute capability/free VRAM/concurrent workloads, RAM/disk free for /workspace/models, actual host service ownership and admission constraints. No eviction or changes. A missing log/counter is unknown, not zero. New artifact policy /workspace/models/<publisher>/<repo>/<full-upstream-revision>/ is prospective; do not reorganize current assets.

## 4. Corpus evidence, batched with inventory

Use #56 final comment https://github.com/fvanevski/nemovox/issues/56#issuecomment-7389314803 as archive identity authority:
A c264f8ec5f1e4f05a100a50f01f4bedb4d51e4a9c86154082723704bd3f7d96b
B 3415be1f84caaaeb05630163922137b535921e15d36a4a4abea1dbd11d69f4e8
C/E 80bf0920848d9eec1ad0283abc6de23c6630b0d05d93ae0d22830e7c7393bc3a
Information fdb089b959a8fdf4b51351f3c1ad32e24fe9e2154992164cf6775f84f2ffa864
Contextual f18ae3eea4ea1953c05c8eab82f6846c8088326b5623a9250d067aa6d2799f6c
Locate only existing project handbacks, using bounded filenames/path search in owner outputs or user-designated private evidence archive; do not search unrelated home/media trees. Verify archive sha256 and inspect member inventory without unsafe extraction (reject traversal, links, duplicate paths, special files). Return private locators, verified member/manifest identity, recording and owner counts/directions, source verification status and exposed split. No raw dialogue, English, token IDs, media or inference payloads in GitHub or conversational output. If archives unavailable, record exactly which; don't recreate inference or reconstruct ground truth from issue summaries.

For independent natural cohort feasibility, inspect existing authorized project recording/contract metadata only. Record opaque parent-recording IDs/digests, actual known spoken languages and source verification method, exposure/overlap status, availability/permission/license and estimated assessable owners. Do not open sealed holdout labels, score translation, select based on outputs, transcribe new recordings, download datasets, or claim linguistic qualification. Unknown/unavailable is valid; do not insist local agent adjudicate semantics. Return candidate-independent metadata for Central to seal/qualify later. Separate prior exposed #56 witnesses, authored controls, potential independent validation and holdout. No new real cohort frozen until Central accepts independence and linguistic authority.

## 5. Evidence matrix and delivery

Produce concise result table with status PASS/PARTIAL/BLOCKED/UNVERIFIED/NOT_EVALUATED for each:
A1 exact source/import/branch identity (native Git receipts)
A2 focused CPU regressions (commands, exit/counts)
A3 registry/actual Riva control checkpoint + worker/template identity
A4 actual Qwen derivative/draft/engine/config identity; running vs configured
A5 other roles, available assets/versions/provenance/licenses, SM120 and resource readiness with unknowns
A6 prior archive authentication and exposed parent/owner inventory
B1 fresh independent cohort feasibility only; no labels or freeze
C1 collector execution, privacy and lifecycle (no resource mutation; before/after service/GPU observations as feasible)
C2 comparative runner, candidate-specific adapters and scored outcomes NOT_EVALUATED; Central next.

Private evidence route: owner-only scratch archive containing only inventory JSON, bounded sanitized command outputs, structured supplemental facts/manifest of selected control bytes (no weights), prior archive digest/member inventory with opaque IDs, cohort feasibility metadata, result table, command friction and relevant failure excerpts. Build file SHA256 manifest and archive SHA256; verify members and permissions. Exclude secrets, tokens, credential-bearing argv/env, full configs, raw media/dialogue/English/native response/token IDs, model weights, private backups and unrelated logs. Inspect archive for sensitive patterns and content categories; never upload private archive to public GitHub. Return archive path and digest directly to operator for private ChatGPT attachment, plus short non-sensitive summary in conversation. No repository evidence commit, no PR. Keep source execution commit and evidence carrier separate. Re-read branch ref and candidate status before handback. If changed, report STALE rather than rewriting. Keep service state unchanged; report external concurrency changes separately.

Tool routing: native Git and native host commands for exact identity and evidence, RTK only for routine verbose output when no loss of evidence; Serena for bounded source-symbol dependency check if genuinely necessary; Probe supplemental only; OpenViking durable context not source or runtime authority. No unrelated tool/harness upgrades or memory writes.

## 6. Handback and stop

Report exact base/staging/executed commit/tree, worktree/import/venv binding, tests and exit status, evidence matrix, archive path+SHA256, actual resource inventory readiness, no-mutation proof/limitations, residual blockers and recommended next inputs. No claims of capability qualification. Routine local binding errors and safe read-only diagnostic alternatives may be resolved without asking; stop only for scope/semantic changes, denied authority, identity mismatch, potential secret exposure, resource admission or consequential source defect. Continue independent evidence tasks when safe despite a partial result; do not repeat successful work. Do not create PR, merge, close #58, or proceed to #59.

Always return COMMAND_SHAPE_FRICTION separately. Empty canonical form:
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"

For each material event use fields:
  scenario=<short key>
  requested_shape=<sanitized bounded command>
  effective_shape=<actual or same-as-requested or unknown>
  rewrite_provenance=<none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown>
  event_kind=<pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other>
  execution_effect=<not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown>
  correction_or_annotation=<decisive bounded text>
  replacement_shape=<successful corrected shape|none>
  recipe_reference=<GHDEV-10 key|none>
  resource_reference=<plugin/repo resource|none>
  contract_conflict=<yes|no|uncertain>
  durable_gap_candidate=<yes|no|uncertain>
Set encountered and omitted_sensitive_values truthfully; COMMANDS_MATCH_HANDOFF reflects actual deviations, not PASS. Preserve recovered failures and actual command rewrites. Do not retry a deterministic denial, disclose secrets, or invent events. Return direct conversational handback.

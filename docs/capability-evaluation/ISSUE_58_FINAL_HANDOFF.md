# Issue #58 — final acceptance-hardening validation

Central owns the implementation. This is a consolidated CPU-only acceptance campaign for the identified benchmark-admission and assessment defects, not a new experimental slice. Read AGENTS.md, FUNCTION_AUTHORITY.md, EVALUATION_CONTRACT.md, EXECUTABLE_FOUNDATION.md and this handoff. Authority: #58 and Dec 3 addenda; #59 depends on accepted #58. No inference, downloads, service starts/stops, acquisition, production mutation, PR, merge, remote writes or issue closure. Prior native adapter smoke (c9a94fcb268ad437da4e044d80368057f62634ca) is accepted component evidence, not exact-new-head CPU evidence.

LOCAL_AGENT_PRIMARY=build
SEMANTIC_REMEDIATION=forbidden
MECHANICAL_REMEDIATION=allowed (format/import-only in private disposable worktree; return diff, do not publish)
REMOTE_UPDATE=forbidden
INDEPENDENT_PR_REVIEW=forbidden
REPOSITORY_VERIFY_AUTHORITY=local CPU
LOCAL_HOST_VALIDATION=required (candidate interpreter/import provenance only)
SERVICE_BACKED_VALIDATION=not_required
PRODUCTION_MUTATION=forbidden

## 1. Exact admission, continuity and protected surfaces

Normal owner checkout /workspace/nvidia-transcribe. Confirm origin and nearest instructions. Fetch before local object proof:
git fetch origin refs/heads/issue/58
git rev-parse FETCH_HEAD
git cat-file -t <kickoff SHA>
git ls-remote origin refs/heads/issue/58 refs/heads/main refs/heads/issue/56
Require exact kickoff SHA/tree/handoff blob, main 9a0c7e4c1fcb5b663af7d89379eec65a2cde52bc and #56 97b4ce9920cb810893b829a297fa81f89ed5b328. Stop on stale identity; do not reset/rebase/clean owner. Use fresh owner-only scratch: umask 077; mktemp -d /tmp/nemovox-issue58-final.XXXXXXXX; chmod 700; git worktree add --detach "$scratch/candidate" <kickoff SHA>; mkdir -m 700 "$scratch/evidence". Keep scratch and previous campaign untouched. Authenticate candidate head/tree and clean status. Read exact diff against c9a94fcb268ad437da4e044d80368057f62634ca, ensure only acceptance-hardening files, confirm unchanged scripts/capability_adapters.py, scripts/capability_preflight.py, src/nvidia_transcribe/ (native workers/transport/lifecycle), and prior source evidence. Record before/after owner HEAD/status and remote ref reread; no need for new model or GPU inventory.

Authenticate retained prior archive at /tmp/nemovox-issue58-bc.01PJhanK/nemovox-issue58-bc-private-evidence.tar.gz by SHA256 a82068e12bd1a017116f11119fede3cbe3746ac0a91e22440ef911f01f9ed19f (if unavailable, record and use Central's accepted evidence identity, no search campaign). Prior focused 60/full 633, 4/4 authored requests, release verified. Do not rerun any live preflight, reproduce raw receipts or claim new-head GPU evidence. No model access needed.

## 2. Deterministic exact-head validation

From candidate root with actual /workspace/nvidia-transcribe/.venv/bin/python (same host orchestration interpreter, no installs), PYTHONPATH=src:. and PYTHONDONTWRITEBYTECODE=1. Verify imports nvidia_transcribe, scripts.capability_eval, scripts.capability_adapters and scripts.capability_preflight resolve to candidate. Check clean git status and exact object identity. Execute:
PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 /workspace/nvidia-transcribe/.venv/bin/python -m pytest -q -m 'not gpu' tests/test_capability_eval.py tests/test_capability_inventory.py tests/test_model_resources.py
PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 /workspace/nvidia-transcribe/.venv/bin/python -m scripts.capability_preflight --help
PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 /workspace/nvidia-transcribe/.venv/bin/python -m pytest -q -m 'not gpu'
git diff --check
Record exact commands, counts, exit codes, collection selection, warnings, logs and import proof. Use actual repo Studio split interpreter only if collection requires it (prior exact host run passed normal suite); no dependency updates or changed skips. Use scoped pytest -k or exact test node for failure localization only, not substitute for required suite. Verify the new regression cases individually by name from collected test source and report matrix:
H1 mixed-phase rejection; separate approval/holdout freeze, exact prospective natural cohort commitments and approval digest mismatch; no journal or adapter call before admission.
H2 actual Git identity/dirty/source-path negative controls using test-created synthetic Git fixture; execution gate runs before calls; no source mutation.
H3 target-bearing context catalog parent split, exact text/direction/authority binding, missing provenance, target reuse.
H4 assessment coverage and receipt rebinding; explicit missing/unrecorded/unknown/failed counts; separate passage/owner/atomic choice; repetitions not independent; option order not extra work.
H5 journal approval-bound continuation and existing interruption/receipt/privacy controls.
H6 full-suite and exact-head/protected-surface verification; prior native control evidence continuity (component-only).
Report PASS/PARTIAL/FAIL/BLOCKED/NOT_EVALUATED and actual evidence. Do not run authored CLI prepare/run or construct a live approval record. Tests use synthetic/mock records; no natural data or real holdout material.

Allowed autonomy: resolve scratch/env/interpreter/permissions, harness command-shape friction, native Git test fixture configuration, test invocation and log collection. If a purely mechanical correction is needed, inspect source/diff and return it privately with separate patched identity; never misrepresent patched test evidence as exact remote head. Substantive defects require bounded reproduction, exact location, expected/actual invariant and diagnostic logs, not implementation. No broad lint/format cleanup, hidden skips, mock substitution for production or redefinition of acceptance.

## 3. #59 readiness carry-forward (metadata only, same handback)

Provide a compact readiness table using the already accepted A/B/C handbacks and current issue #59 scope/addenda, not a new model-discovery campaign. For each zh-en/ja-en/fr-en: previous potential-owner/parent counts where verified, missing natural qualification/independent reviewer/license/exposure provenance, whether the earlier feasibility floors can actually be met (unknown if not established). Keep A/B/C-E exposed and Information/Contextual missing, quarantine unresolved historical exposure; no archive search or label/corpus collection, no opening natural dialogue, no actual phase-plan freeze. List already-admitted Riva and exact Qwen/NInfer control identities by prior digest, preflight component evidence and known telemetry gaps. Note #59 provisional revised shortlist (Hy-MT3-7B-FP8, PLaMo-3-translate-8b-NVFP4, Gemma-4-12B-it-NVFP4, MetricX-24 hybrid large BF16) as research candidates only. No network retrieval, runtime install, rehash, dry-run download, candidate selection, approval or comparative inference. Existing reported disk headroom is historical, not current acquisition authority. Identify what Central must approve/freeze before #59: exact artifact/runtime manifest and disk reserve, candidate-independent phase/registry/selection and policy digests (including prospective validation and holdout specimen commitments), actual bilingual authority, score thresholds and representative workload; explicit separate holdout release after reviewed validation with unchanged config/policy/registry/selection. No separate readiness handoff and no obligation to recover missing archives.

## 4. Return exact evidence once

Return one private owner-only tar.gz with sanitized evidence (exact commit/tree/handoff blob/ref checks, candidate import proof, CPU commands/outputs, named H1-H6 matrix, prior component identity/diff proof, compact #59 readiness note, limitations, friction). SHA256SUMS for every exported member; verify safe relative regular members, no links/duplicates/traversal, no secrets/raw config/plan/journal/native response/media/dialogue/English/token arrays. Mode 0600; report archive bytes/SHA256/path and attach privately to Central; keep scratch. Do not upload to GitHub. No new PR. Final remote ref reread and candidate cleanliness; explicitly distinguish no runtime test at new head from prior component smoke. Command friction ledger always:
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
For any event include scenario, requested_shape, effective_shape, rewrite_provenance, event_kind, execution_effect, correction_or_annotation, replacement_shape, recipe_reference, resource_reference, contract_conflict, durable_gap_candidate; retain actual evidence and redaction markers. No rerun solely to normalize ledger. Serena for targeted semantic navigation/diagnostics; Probe supplemental; RTK routine verbose filtered output only; raw native Git, pytest failures and identity authority; OpenViking only bounded durable context, never mutable authority/raw sensitive evidence. No independent local review campaign. Central adjudicates #58 final acceptance and closure; #59 live execution remains gated.

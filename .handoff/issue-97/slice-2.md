# Issue #97 — Package A, Slice 2: consolidated candidate qualification

Authority: #97 A2–A4, parent #96, AGENTS.md, docs/ISSUE_97_QUALIFICATION.md and the accepted A1/offline A3 evidence at 8d3040d319d5970de086d7d15d4bb0135767f5aa. Central authored the candidate and harness. Do not redesign them. Historical producer provenance remains unverified. The ordinary application candidate is not deployed or empirically accepted.

ASSURANCE=standard (strict ownership, material meaning, provenance, privacy, cost and native attempt gates)
LOCAL_AGENT_PRIMARY=build
SEMANTIC_REMEDIATION=forbidden
MECHANICAL_REMEDIATION=allowed (execution, scratch, environment binding, evidence packaging only; no source/test edits)
SOURCE_REMOTE_UPDATE=forbidden
EVIDENCE_REMOTE_UPDATE=allowed (one evidence-only commit after final receipt)
PR_CREATION/MERGE/DEPLOY/CLOSE=forbidden
NATIVE_INFERENCE=forbidden until explicitly authorized by operator kickoff
ASR/MT/NEW_RECORDING_ACQUISITION/SUPPLEMENTARY_ACQUISITION=forbidden
LOCAL_AGENT_HARNESS=Codex or Antigravity (standing interchangeability)

The operator-supplied kickoff must bind the exact staged head/tree/this instruction blob, launch directory, prior private archive and authorization scope. Do not infer live authority from the presence of --confirm-live. If kickoff authorizes the bounded native campaign, execute it after deterministic and input gates without further routine approvals; otherwise stop at the offline preparation boundary. No global service changes, credentials disclosure, destructive cleanup, or source/fixture/criterion changes. Never replay an ambiguous or failed native attempt. Continue admissible independent work when blocked.

## T1 — exact source and deterministic validation

Launch /workspace/nvidia-transcribe. Set EXPECTED_HEAD to the kickoff value; fetch refs/heads/issue/97 and verify exact remote SHA, commit tree and instruction blob. Create isolated detached worktree with a fresh private scratch root outside owner checkout. Example from owner checkout (bash):
    set -euo pipefail
    umask 077
    OWNER=/workspace/nvidia-transcribe
    PY="$OWNER/.venv/bin/python"
    git -C "$OWNER" fetch --no-tags origin refs/heads/issue/97
    test "$(git -C "$OWNER" rev-parse FETCH_HEAD)" = "$EXPECTED_HEAD"
    SCRATCH=$(mktemp -d /workspace/nemovox-97-a2.XXXXXXXX)
    git -C "$OWNER" worktree add --detach "$SCRATCH/worktree" "$EXPECTED_HEAD"
    cd "$SCRATCH/worktree"
    test "$(git rev-parse HEAD)" = "$EXPECTED_HEAD"
    export PYTHONPATH=src:.
    "$PY" -c 'from pathlib import Path; import nvidia_transcribe, scripts.qualify_issue97 as q; root=Path.cwd(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(root/"src"); assert Path(q.__file__).resolve().is_relative_to(root/"scripts")'
    "$PY" -m compileall -q src scripts tests
    git diff --check 3ad948410d042d87423e310bc44c9b76c47388b5...HEAD
    "$PY" -m pytest -m "not gpu" -ra
Record each exit and actual version/dependency/ffmpeg identity. If a fresh trusted exact-head backend receipt already exists, consume it instead of duplicating that suite. Central exact dispatch was denied by the connected tool target policy; do not bypass it. The local backend suite is a fallback diagnostic, not a GitHub Actions receipt. No web files changed; normal frontend Verify remains due on eventual PR. Do not perform a second redundant suite after success. Test failure: preserve decisive logs and block native execution; mechanical invocation fixes allowed, source/expected-value/test changes forbidden. Return actual candidate failures to Central.

## T2 — authenticate and freeze inputs (no inference)

Use the original accepted Slice 1 archive provided in kickoff, SHA256 8b08bc88473a15655ef8630d283c541c940cf84fafc6cc7b7f9bc3d1d059ba56. Authenticate regular file and exact hash. No original job/media regeneration. Record the current configured registry file: use the actual operator configuration, e.g. NEMOVOX_MODEL_RESOURCES if set; if not, use only an independently verified existing configured registry path. Do not invent a registry, substitute a model, print secrets, start a server manually or change configuration. Bind REGISTRY to its verified absolute path. Bind SLICE1_ARCHIVE to the kickoff path. Record actual registry digest and runtime identity privately. If there is an independently admitted unseen pre-review recording with authenticated source/MT, supply one frozen private NATURAL_SPEC using the fields validated by natural_input in scripts/qualify_issue97.py: exposure_status=unseen_independently_screened, exposure_basis, contract/contract_sha256, media_sha256, mt_checkpoint/mt_checkpoint_sha256, target_ids (two adjacent complete allocations), metadata/metadata_sha256, and bound observations/observations_sha256 when required. Select before candidate inference. No repeat broad inventory; A1 found no available unseen family. If still absent, document not_available and do not acquire new media, ASR or MT. This blocks natural generalization, not all authored/exposed qualification.

From candidate worktree:
    "$PY" -m scripts.qualify_issue97 prepare --root "$PWD" --commit "$EXPECTED_HEAD" --registry "$REGISTRY" --slice1-archive "$SLICE1_ARCHIVE" --output "$SCRATCH/plan"
If a valid pre-admitted natural spec exists append --natural-spec "$NATURAL_SPEC" --natural-spec-sha256 "$(sha256sum "$NATURAL_SPEC" | cut -d' ' -f1)" to that same first prepare command. Never replace a frozen plan after observing outcomes. Verify plan identity, expected 11 matched pairs (22 calls; no A16 native dispatch), exact owner cap, cohorts, arms, native/registry identity, limits and hash. Preserve plan privately.

## T3 — native qualification (only if explicitly authorized in kickoff and T1/T2 green)

One campaign, one owned resource at a time, no resident-service evictions, no new ASR/MT/acquisition. Exact frozen plan and 24 matched + 12 realization physical-call ceilings; 600k known uncached+output tokens, 90 min, 180s request timeout; no hidden retries or budget replenishment. Unknown attempt stops. The harness may stop below caps due conservative pre-dispatch reservation. Preserve every failed/invalid terminal and partial receipt. Do not rerun to obtain favorable evidence.

    PLAN="$SCRATCH/plan/plan.json"
    PLAN_SHA=$(sha256sum "$PLAN" | cut -d' ' -f1)
    "$PY" -m scripts.qualify_issue97 run --root "$PWD" --commit "$EXPECTED_HEAD" --registry "$REGISTRY" --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --output "$SCRATCH/run" --confirm-live

Only one run of that plan. Require actual source/MT/ownership and selected-unit validation, canonical decision replay, exact continuation, receipt/request identity, cost and owned release. No inference from A16, no prose-based selector, no native evidence requests outside the prescribed stages. Fixed-alternative comparison isolates instruction; proposal isolation uses actual input equality proof. Integrated candidate arm is diagnostic, not promotion. Preserve complete original private request/response and both emitted format bytes, snapshots, candidate/control/proposal-only differences, including negative/inconclusive outcomes. Independent grading and acceptance are Central-owned: deliver blind-assessment.json and private-assessment-map.json separately with the private archive, do not label model judgments independent evidence. Do not expose answer keys to model calls. Report actual physical paired results and all veto/protection outcomes. For A3, gain must meet frozen criteria in docs/ISSUE_97_QUALIFICATION.md with independently adequate English and preserved ownership/geometry. A nominal proxy is not emitted CPS. A16 is excluded from the native cohort; do not claim a measured A16 outcome from it.

## T4 — preservation, handback and evidence

Required matrix:
- T1 → exact remote SHA/tree/blob and worktree identity, actual interpreter/tool versions, compile/diff/full non-GPU command+exit/output (or actual exact-head trusted receipt); public-safe aggregate and private logs if needed.
- T2 → prior archive hash and member validation, frozen plan hash, pair ownership/schema/control identity, natural status and exposure proof if available, runtime and registry commitments; private content, public-safe counts/hashes/status only.
- T3 → full plan/campaign/attempt journals and native terminal receipts, actual wire/proposal isolation evidence, selected contracts, replay and zero-call resume, lifecycle and cost, dual-format artifacts/snapshots/pairs, blinded cases and separate map; private bounded archive. Required for actual executed stage, not for a blocked unexecuted stage.
- T4 → original input and owner checkout preservation, exact source drift check, complete manifest, archive/member hashes, explicit per-stage PASS/FAIL/BLOCKED/NOT_RUN and residuals. Never commit private dialogue, subtitles, model requests/responses, media paths, credentials or raw runtime logs. Public-safe packet only in .handoff/issue-97/evidence/slice-2, one evidence-only commit if authorized. Check exact parent, push non-force to issue/97, verify remote commit and packet readback. Retain private archive mode 0600 outside Git; return path, byte size, SHA256, manifest and counts. Include decisive failures with partial work; no fabricated PASS.

Return canonical COMMAND_SHAPE_FRICTION even when empty:
    COMMAND_SHAPE_FRICTION:
      encountered: "no"
      events: []
      omitted_sensitive_values: "no"
    COMMANDS_MATCH_HANDOFF: "yes"
For each material event use complete GHDEV-10 fields: scenario, requested_shape, effective_shape, rewrite_provenance, event_kind, execution_effect, correction_or_annotation, replacement_shape, recipe_reference, resource_reference, contract_conflict, durable_gap_candidate. Use canonical enum values; sanitize sensitive values. Record actual harness, scope and source deviations. Do not conflate substantive validation failure with command friction.

Stop at completed admissible campaign or supported blocker; no deployment/merge/closure or source remediation. Central adjudicates native utility, whether a novel acquisition is still required, and final PR readiness.

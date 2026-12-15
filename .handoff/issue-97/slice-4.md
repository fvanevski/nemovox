# Issue 97 Slice 4 — explicit materiality and actual allocation geometry

Central has authored the implementation, deterministic regression tests, qualification harness and frozen novel authored fixtures. This is one host execution and evidence phase, not delegated development. Prior Slice 3 evidence stays bound to its producing source. Do not promote a candidate because a model produced well-formed output or because an isolated preview improved.

## Authority

Use exact head, tree and instruction blob in kickoff. Launch directory /workspace/nvidia-transcribe. Antigravity or Codex Build-equivalent (standing interchangeability); OpenCode Build if used. Only mechanical scratch, environment, command and evidence recovery is authorized. No source, test, fixture, criterion, registry, model, filesystem or BIOS changes; no model download, diagnostic CoW substitution, repeated checkpoint hashing, unrelated service changes, acquisition, ASR, MT or new natural selection. Preserve the owner checkout, deployed configuration, prior evidence and all terminal/unknown outcomes. No PR/merge/deployment/issue closure. One public-safe evidence-only commit under .handoff/issue-97/evidence/slice-4/ is authorized after private sealing. No raw dialogue, model/media, private registry/paths or secrets in Git.

## T1 — exact-head deterministic verification

Run in native Bash; establish literal identity commands without aliases or RTK wrappers. Use kickoff variables EXPECTED_HEAD, EXPECTED_TREE, INSTRUCTION_BLOB. Record full command outputs/exits, including failures. Preserve the old owner HEAD and tracked status before/after. No owner checkout switch.

```bash
set -euo pipefail
umask 077
OWNER=/workspace/nvidia-transcribe
PY="$OWNER/.venv/bin/python"
git -C "$OWNER" fetch --no-tags origin refs/heads/issue/97
test "$(git -C "$OWNER" rev-parse FETCH_HEAD)" = "$EXPECTED_HEAD"
test "$(git -C "$OWNER" rev-parse "$EXPECTED_HEAD^{tree}")" = "$EXPECTED_TREE"
test "$(git -C "$OWNER" rev-parse "$EXPECTED_HEAD:.handoff/issue-97/slice-4.md")" = "$INSTRUCTION_BLOB"
SCRATCH=$(mktemp -d /workspace/nemovox-97-a4.XXXXXXXX)
mkdir -m 700 "$SCRATCH/tmp"
export TMPDIR="$SCRATCH/tmp"
git -C "$OWNER" worktree add --detach "$SCRATCH/worktree" "$EXPECTED_HEAD"
cd "$SCRATCH/worktree"
export PYTHONPATH="$PWD/src:$PWD"
# Previously qualified fix for recurring broken /usr/local/bin FFmpeg.
export PATH="/usr/bin:$PATH"
test "$(command -v ffmpeg)" = /usr/bin/ffmpeg
test "$(command -v ffprobe)" = /usr/bin/ffprobe
ffmpeg -version
ffprobe -version
"$PY" -c 'from pathlib import Path; import nvidia_transcribe.review_execution as r, nvidia_transcribe.allocation_physics as p, nvidia_transcribe.subtitle_pipeline as s, scripts.qualify_issue97_slice4 as q; assert all(Path(m.__file__).resolve().is_relative_to(Path.cwd()) for m in (r,p,s,q))'
"$PY" -m compileall -q src scripts tests
git diff --check 3ad948410d042d87423e310bc44c9b76c47388b5 HEAD
"$PY" -m pytest -m "not gpu" -ra
```

An authenticated, equivalent trusted exact-head backend Verify receipt may replace the full local test run, not the host import/binary checks. Do not count the previous 1207-test receipt as candidate evidence. All required deterministic checks must pass before native execution. Preserve and stop on actual source or test failures, including new physical-proof, semantic, renderer or qualification tests. No edits or exclusions to obtain green.

## T2 — authenticated inputs, zero-inference plan

```bash
PRIOR=/workspace/nemovox-97-runtime.rmNUynn1/nemovox-97-slice-3-runtime-private-evidence.tar.gz
REGISTRY=${NEMOVOX_MODEL_RESOURCES:-/workspace/nvidia-transcribe/configs/model-resources.local.json}
test "$(sha256sum "$PRIOR" | cut -d' ' -f1)" = b97092311375842a42ddc375b536bacb29e364a55be1aa80705c0da48824bed4
test "$(sha256sum "$REGISTRY" | cut -d' ' -f1)" = 16ed15f793c44070459ba8bd9afa07fd5ca0cfba49115585d8e268b7642eff30
"$PY" -m scripts.qualify_issue97_slice4 prepare --root "$PWD" --commit "$EXPECTED_HEAD" --registry "$REGISTRY" --archive "$PRIOR" --output "$SCRATCH/plan"
PLAN="$SCRATCH/plan/plan.json"
PLAN_SHA=$(sha256sum "$PLAN" | cut -d' ' -f1)
```

If the prior archive has moved, use only the identical archive matching the above SHA; no regeneration. The script authenticates all 138 payloads, manifest and exact producing plan; prepares five exposed regression packs (including the compact-pack), two new authored French/Japanese packs, and measured fixed-alternative physical proof for compact-pack. The candidate wire is compared to the exact retained Slice 3 v5 candidate wire for exposed cases; new authored controls are mechanically reconstructed pre-strengthening wires, not historical results. No answer key in model requests. All pairs preserve exact constituents/ownership/decoding controls; materiality, joined representation and eligible measured evidence are the declared intervention. Candidate physical measurements use actual canonical preview reconciliation, not nominal character estimates. If the fixed physical opportunity or fixture reconstruction fails, preserve failure and stop; no new fixture or weakened proof. Verify actual fresh runtime observation status admitted, two equal observations, no changed components, policy ninfer_qwen4_installation/v4 and checkpoint content_verification=not_performed with no checkpoint sha256. Record all source/registry/archive/plan/fixture/runtime identities.

## T3 — natural status

not_available. No natural acquisition or model source change authorized. Authored examples are not independent natural families. Retained F01/F02 are exposed diagnostic subsets and cannot establish unseen natural performance.

## T4 — one prospective native campaign

Only after T1 and T2 pass and runtime admission is current:

```bash
"$PY" -m scripts.qualify_issue97_slice4 run --root "$PWD" --commit "$EXPECTED_HEAD" --registry "$REGISTRY" --archive "$PRIOR" --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --output "$SCRATCH/run" --confirm-live
```

Seven fixed matched pairs (14 native calls) and two realization arms on the same compact-pack, plain versus measured (nominal four native calls, bounded canonical recovery). No other native campaign. Hard limits inherited: 24 matched and 12 realization physical calls, 600000 known work tokens, 5400 s total, 180 s per request, one owned client at a time. No retry after unknown attempt or runtime drift; stop on release/ownership/authority failure. Preserve every response, even invalid, negative or uncertain. No favorable-case resampling.

Acceptance is Central's independent adjudication. Distinguish (a) protocol-valid explicit materiality and exact replay, (b) linguistically adequate complete allocation and supported consequences, (c) application-origin measured gain with positive meaning coverage and no consequential veto, and (d) actual combined emitted results. Preserve material veto and ordinary source/MT/ownership invariants. Require actual owner-level nonworsening and protected combined delivery plus at least one independently adequate meaningful physical benefit (>=15% peak reduction from >25 CPS or crossing <=25 with >=2 CPS gain). Isolated counterfactuals alone do not pass the whole-delivery gate. Require protection of distinct restrictions, polarity, modality, participant relations and reasonable ambiguity; no introduced material harm for a claimed automatic class. Grade both alternatives on actual source/context, not model explanations or length alone. The measured route must not treat missing adequacy or unsupported proposals as positive authority. Report proposal wire equality and actual comparison equality apart from physical measurements; if generated alternatives differ, do not claim isolated comparator causality from realization. No promotion based on aggregate or isolated success. Keep heldout authored and exposed counts distinct; natural generalization remains unqualified.

## T5 — evidence matrix and handback

- T1: exact head/tree/blob, command/exit logs, import and FFmpeg/FFprobe resolution, complete non-GPU suite or authenticated equivalent, failures/skips and environment.
- T2: original archive/manifest/plan digest and validated member count, fixed-physical.json including actual proof/abstentions, fixture identity, current plan and runtime observations. No new checkpoint content hash. T3 absence explicit.
- T4: full private plan/run directories, all intent and terminal receipts, raw responses, per-arm costs/decisions, selected rows, review checkpoints/reports, replay, actual ASS/SRT, physical snapshots, realization-isolation and physical-pairs diagnostics, lifecycle and zero-call/zero-preview continuation evidence, blinded assessment/map if produced. Include partial outputs on failure. Do not independently grade using private arm map or tune model behavior. Preserve unchanged prior archive, registry and owner checkout; verify GPU release.
- T5: seal private archive as owner-only 0600 tar.gz outside Git, with unique normalized regular member paths and complete manifest of exact member bytes/SHA256, source commit/tree/instruction blob. Verify every member and archive hash after sealing; return archive path, bytes, SHA256, manifest SHA256, member count and stage dispositions in conversation. Include decisive failure details. Private archive may contain necessary source dialogue and responses; exclude secrets, weights, full media, registry contents and unrelated host data. Public evidence commit only privacy-screened aggregate values, commitments, manifest and friction. Verify exact parent, changed-path inventory, committed tree/readback and remote head; no source/test changes. If publication blocked, retain private evidence and report; no alternate unauthorized mutation. No PR or deployment. 

Report actual T1–T5 state (PASS/FAIL/BLOCKED/NOT_AVAILABLE/EXECUTED_PENDING_INDEPENDENT_ASSESSMENT), dispatched/settled/unknown calls, actual known tokens/wall, physical owner/worst/CPS/protection summaries, preview attempt/abstention counts, preservation and remaining blockers. Do not claim acceptance.

Use the canonical COMMAND_SHAPE_FRICTION ledger. For every nonempty event include scenario, requested_shape, effective_shape, rewrite_provenance (none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown), event_kind (pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other), execution_effect (not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown), correction_or_annotation, replacement_shape, recipe_reference, resource_reference, contract_conflict, durable_gap_candidate. Sanitize secrets. Actual divergence sets COMMANDS_MATCH_HANDOFF=no even on eventual success. Planned PATH setup is not itself an incident. Empty template:

```yaml
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
```

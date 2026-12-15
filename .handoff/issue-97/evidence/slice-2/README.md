# Issue #97 — Package A, Slice 2 Consolidated Qualification Evidence Packet

- **Repository**: `fvanevski/nemovox`
- **Issue / Parent**: `#97` / `#96`
- **Branch**: `issue/97`
- **Staged Commit**: `f543036441b02bd2aecb8d70cb8583e3e4b2dfbc` (tree `8412cd9939bba03d2d4787f7a8fe7db1991c3530`)
- **Instruction Blob**: `.handoff/issue-97/slice-2.md` (`0e16c779a818f822dbf3c7bc7e7de062bb94e81c`)
- **Local Harness**: `antigravity` (standing interchangeability with `codex` per `slice-2.md`)
- **Production Source Changes**: `none` | **New ASR / MT / Recording Acquisition**: `none`
- **Semantic Acceptance**: `pending` (Central-owned independent assessment of blinded artifacts)

## Stage Dispositions

| Stage | Scope | Disposition | Evidence |
| --- | --- | --- | --- |
| T1 | Exact remote/tree/blob authentication, detached worktree, import isolation, `compileall`, `git diff --check`, full non-GPU `pytest` fallback | **PASS** (with non-blocking historical doc trailing-whitespace residual in `.handoff/issue-97/slice-1.md`) | `t1-deterministic.json` |
| T2 | Slice 1 archive & registry authentication, frozen plan (`plan.json`), 11 matched pairs (A16 excluded), 1 authored realization cohort, natural status `not_available` | **PASS** | `t2-inputs-plan.json` |
| T3 | Single bounded native campaign (`28` settled calls: `22` matched + `6` realization; `268,958` known work tokens; `0` unknown attempts; all `4` sessions cleanly released) | **PASS (executed; pending independent assessment)** | `t3-native-summary.json` |
| T4 | Input & owner checkout preservation, zero source drift, privacy-screened public packet, mode-`0600` private archive & manifest verification | **PASS** | `preservation.json`, `friction.yaml`, `manifest.json` |

## Key Findings (Public-Safe Summary)

1. **T1 Deterministic Validation**:
   - Import isolation (`nvidia_transcribe` and `scripts.qualify_issue97` bound to detached worktree) and `compileall` exited `0`.
   - `pytest -m "not gpu" -ra` passed (`1193 passed, 1 warning in 11.94s`, exit `0`; local deterministic fallback diagnostic, not a GitHub Actions receipt; no web files changed).
   - `git diff --check 3ad948410d042d87423e310bc44c9b76c47388b5...HEAD` exited `2` solely due to 3 trailing whitespace lines in historical `.handoff/issue-97/slice-1.md` (`59`, `152`, `185`); excluding that file exited `0`.
2. **T2 Inputs & Frozen Plan**:
   - Authenticated Slice 1 archive (`8b08bc88473a15655ef8630d283c541c940cf84fafc6cc7b7f9bc3d1d059ba56`, `866,057` bytes) and operator registry (`16ed15f793c44070459ba8bd9afa07fd5ca0cfba49115585d8e268b7642eff30`, `3,359` bytes).
   - Frozen `plan.json` SHA256: `0283a376ec3f2865e19bf76260ebb832f871410702f70ff398d60d01ff0d1832` (`11` matched pairs, `A16` excluded from native dispatch, `1` authored realization cohort, `native_natural_status=not_available`).
3. **T3 Bounded Native Campaign**:
   - Campaign status: `executed_pending_independent_assessment`. Total settled calls: `28` (`22` matched + `6` realization), `268,958` known work tokens (ceiling `600,000`), `86.49s` native wall, `213.51s` elapsed, `stopped=false`, `unknown_work_attempts=0`.
   - All `4` owned `neroued/Qwen4-35B-A3B-NInfer` sessions authenticated (`session_bearer`), completed, and restored GPU (`before_free_mib=30744`, `after_free_mib=30744`, `sample_errors=0`).
   - **Matched Pairs (`11` pairs, `22` calls)**: All `22` calls decoded cleanly. `10/11` pairs produced identical categorical choices across `control` and `candidate` (all authored negative/veto cases kept `original`; `A08` chose `proposal` in both; `F01`, `F02`, `F06_b` kept `original` in both). `1/11` differed: `F06_a` (`event-00262`) chose `proposal` under `control` vs `original` under `candidate`.
   - **Authored Realization (`A02-1`, `A15-1`, `A15-2`, `A18-1`)**: Proposal isolation verified (`isolated=true`). All 3 arms (`control`, `proposal_only`, `integrated`) completed (`2` API calls each, `1` comparative call each, `0` errors, zero-call resume verified). `control` and `integrated` produced byte-identical ASS (`3f3207381ab0...`) and SRT (`643980093bfe...`); `proposal_only` differed on `A02-1` (`0e88728bf33a...` / `23c43ae66b75...`). Across all groups and whole target set: `physical_gain=false`, `material_worsening=false`, `protected=true` (peak `A18-1` remained `24.34` CPS).
   - **Natural Generalization**: `not_available` (no independently admitted unseen natural family; blocks natural generalization only, per `slice-2.md`).

## Private Archive & Independent Assessment Commitments

All private artifacts (plan, runtime observation, attempt journals, native terminal receipts, rendered subtitles, snapshots, logs, and separate `blind-assessment.json` + `private-assessment-map.json`) are retained outside Git in an owner-only (`0600`) private archive (local path reported only in conversational handback):

- **Private Archive Size**: `690922` bytes
- **Private Archive SHA256**: `5b4f0c629b8bb5d71742d4cd5f6af3f84386b5982a9168f56b2e66b059fdc119`
- **Private Manifest SHA256**: `b035f823498f202da47422935ec636a441c3e7c3c54b02637b7f7d7e4e090894`
- **Members**: `126` regular normalized files (`125` payloads + `manifest.json`)
- **Blind Assessment (`blind-assessment.json`)**: `25` cases, `321805` bytes, SHA256 `4c960727f49a94b030e773bb6839c8ea27899bec360ad9a25714f76a731ceca6`
- **Private Assessment Map (`private-assessment-map.json`)**: `25` entries, `55846` bytes, SHA256 `c22dc34ebeb9248abea7555e2e37ca02d24867437dda26cb28c9ebc491bf082e`

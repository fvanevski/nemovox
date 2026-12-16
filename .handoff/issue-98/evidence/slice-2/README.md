# Issue 98 Slice-2 (B3) Qualification Evidence (Public Sanitized Summary)

- **Producing candidate commit**: `5f71fc7ffced66634e180f8d8ab0460c590f9607`
- **Producing candidate tree**: `b5e2ec50b0b0dc4f443d8dcc6dff93959f885ada`
- **Instruction blob**: `5e4f316e5f201bbcceedfe414ba872ee30f39c1f` (`.handoff/issue-98/slice-2.md`)
- **Accepted baseline `main`**: `37493b3abc88fbe903404e148802a6dc86096f5d`
- **Accepted B1/B2 evidence parent**: `8a2750690770a007f515b75c42ea23252091489e`
- **Frozen plan SHA256**: `c00d09e5aaf4327e244e8da65724f8be1865e168fac72339be7724597573ba11`
- **Execution status**: `PARTIAL_FAIL_CLOSED_HALT`
- **Qualification status**: `BLOCKED_INCOMPLETE_AND_PENDING_INDEPENDENT_ADJUDICATION`
- **Promotion status**: `NOT_AUTHORIZED_NO_PROMOTION`

## Key Findings

1. **Deterministic verification**:
   - Exact-head GitHub Actions Verify: **BLOCKED** (0 runs found; Central dispatch rejected by workflow-target allowlist; no duplicate dispatch issued).
   - Local exact-head verification: **PASS** (import identity assertion, `git diff --check`, `compileall`, focused pytest `207/207`, full non-GPU pytest `1234/1234`, frontend `npm test` `16/16`, `npm run build`).
2. **Cohort and novel-family admission**:
   - Authenticated B12 private archive (`229599` bytes, SHA256 `39510ed17be5edfe523fbc30fbccbf719228c5f3db05bdfc6fd3dc14236a64a5`, manifest SHA256 `f0f1cd59f782e55ccf4d7b964f558b93c933c3b31770d33466142088d304388e`, 12 regular members / 11 verified payloads).
   - Read-only inventory of all 57 retained host jobs found 5 driver-admissible jobs, all belonging to prior exposed families (`0` novel-eligible families).
   - Froze 2 exposed diagnostic cases from the authenticated B12 cohort with pre-outcome source-first keys (model-mediated source-relative, no independent acoustic listening).
3. **Bounded live qualification**:
   - **Case 1 (exposed, `caption_empty`)**:
     - Arm A completed (`4` physical attempts, `69,330` known work tokens, `18.42s` native wall).
     - Arm B activated the B3 gate (`caption_literal_not_observed`), reused A's initial proposal, visual receipt, and comparison (`0` new physical calls), eliminated `1` physical supplementary proposal (`21,399` tokens, `30.87%` reduction in counterfactual known work: `69,330 -> 47,931`), and produced byte-identical selected English and dual-format SRT/ASS deliveries.
     - Arm C (reasoning-only diagnostic) failed with a verified native error (`VerifiedNativeError: grammar_rejected`, HTTP 500, `usage=null`, `unknown_work_attempts=1`, `wall_s=5.09s`). Per contract, the campaign halted fail-closed with no retry/rerun, leaving **Case 2 unexecuted**.
   - **GPU release & preservation**: Verified `gpu_restored=true` (`30445 -> 30445 MiB` free VRAM) for both live native lifecycles (`case-01/A` and `case-01/C`), zero lingering NInfer processes, and all retained inputs, registry, and owner checkout unchanged.
4. **Independent assessment**:
   - Blinded assessment packet and separately sealed mapping are packaged in the private evidence archive for Central independent adjudication. No model self-grading or promotion claim is made.

## Private Evidence Archive Commitment

- Size: `846261` bytes
- Archive SHA256: `9b54820f4a9a7dce8d1aa2df2d9eafbce9e26415318f22dff18580e378ede8fd`
- Manifest SHA256: `5bd984e973c2545ceda62605b4b017e1e33748ce6a1f1cc32b4bb87da1a4b256`
- Members: `52` regular files (`51` payloads + `manifest.json`)
- Raw media and reversible image base64 excluded; redacted visual wire projections and frame hashes included.

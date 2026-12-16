# Issue #97 — Package A, Slice 3 Consolidated Qualification Evidence Packet

- **Repository**: `fvanevski/nemovox`
- **Issue / Parent**: `#97` / `#96`
- **Branch**: `issue/97`
- **Staged Commit**: `fb46ba5f993c4b5d63597a3a0be70594e72372e0` (tree `ece4ece2a209591d3fca3fb57f10f145b125cf28`)
- **Instruction Blob**: `.handoff/issue-97/slice-3.md` (`4c57a195ba30b933ba634c2d3ed804b931e54427`)
- **Local Harness**: `antigravity` (standing interchangeability with `codex` per `slice-3.md`)
- **Production Source Changes**: `none` | **New ASR / MT Executed**: `none` | **Native Calls Dispatched**: `0`
- **Overall Disposition**: **BLOCKED (host large-file SHA256 readback integrity failure across two filesystems; T1/T2 PASS, T3 NOT_AVAILABLE, T4 BLOCKED before first native call)**

## Stage Dispositions

| Stage | Scope | Disposition | Evidence |
| --- | --- | --- | --- |
| T1 | Exact remote/tree/blob authentication, detached worktree, import isolation, `compileall`, full `git diff --check`, full non-GPU `pytest` fallback (`1201 passed`) | **PASS** | `t1-deterministic.json` |
| T2 | Actual physical opportunity preflight (zero inference): Slice 1 & 2 archives, 7 retained commitments, private counterfactuals, dual-format render reconciliation, `physical_gate=true`, `synthetic_admitted=3`, `retained_gains=3`, 68/68 manifest items verified | **PASS** | `t2-preflight-summary.json` |
| T3 | Prospective unseen natural parent screening (`17` prior exposed parents authenticated) and bounded 165s crop; post-crop parent SHA256 drifted on `fuseblk` (`e04d4520...` -> `1aa1a6b9...`) despite unchanged `stat` metadata; zero ASR/MT invoked, unverified clip removed | **BLOCKED / NOT_AVAILABLE** | `t3-natural-summary.json` |
| T4 | Frozen exact plan (`plan.json`, 9 matched pairs, 1 authored cohort `compact-pack`, `native_natural_status=not_available`); `observe_runtime` recorded two different SHA256 digests for the unchanged 34.2 GB Qwen4 checkpoint (`c2bbde13...` vs `7bc003cc...`); `run --confirm-live` failed closed at `require_campaign_runtime` (`Frozen campaign runtime drift`) with `0` reserved calls, `0` tokens, `0` unknown attempts | **BLOCKED** | `t4-native-blocker.json` |
| T5 | Owner checkout, remote ref, input archives, registry, and GPU preservation verified; mode-`0600` private archive and privacy-screened public packet delivered | **PASS** | `preservation.json`, `friction.yaml`, `manifest.json` |

## Key Findings (Public-Safe Summary)

1. **T1 Deterministic Verification (PASS)**:
   - Exact commit `fb46ba5f993c4b5d63597a3a0be70594e72372e0`, tree `ece4ece2a209591d3fca3fb57f10f145b125cf28`, and instruction blob `4c57a195ba30b933ba634c2d3ed804b931e54427` authenticated.
   - Import isolation (`nvidia_transcribe` and `scripts.issue97_preflight` resolved inside detached worktree), `compileall`, and full `git diff --check 3ad948410d042d87423e310bc44c9b76c47388b5...HEAD` all exited `0`.
   - `pytest -m "not gpu" -ra` passed (`1201 passed, 1 warning in 16.07s`, exit `0`; local deterministic fallback diagnostic, not a GitHub Actions receipt).
2. **T2 Physical Opportunity Preflight (PASS)**:
   - `scripts.qualify_issue97 preflight` exited `0` with `physical_gate=true`, `retained_status=authenticated`, `synthetic_admitted=3`, `retained_gains=3`, selected cohort `compact-pack`, and `68/68` preflight manifest files verified (`preflight.json` SHA256 `86b86fa5fb8545251c411736a03a33dacc9b6510aad4d7d10af528ac8ffc1fe6`).
3. **T3 Bounded Natural Acquisition (BLOCKED / NOT_AVAILABLE)**:
   - Complete prior exposure inventory frozen (`17` unique exposed parent SHA256s across A2R/B1/B2/B2R/C2R/Frostwork).
   - Prospectively selected single unseen `zh` parent (`341,648,469` bytes on `fuseblk`, zero subtitle streams, 165s window at 300s).
   - Post-crop parent-preservation check failed: `sha256sum` returned `e04d45203360116eebea8eddced67f0a6bcca4a8a72be7bf14b3d0eb9e407107` before crop (matching prior authenticated B2R digest) and `1aa1a6b9934d77e8dc934b998b25e8d61d3287d8c0f925838ac7e0612deb56fc` after crop despite unchanged `size`/`mtime`/`ctime`. Zero ASR/MT invoked; unverified clip removed; no parent reselection.
4. **T4 Bounded Native Campaign (BLOCKED — Host Readback Integrity Failure)**:
   - `prepare` froze `plan.json` (`e40f516d80001e1ef5081146c099d1ece0f6402ebe8261ef0870879ab6fde39b`, 9 matched pairs, `compact-pack`, `native_natural_status=not_available`).
   - Inside `prepare`, `observe_runtime()` hashed the unchanged `34,205,684,228`-byte Qwen4 checkpoint twice and got two different SHA256s: `c2bbde136536a9886a0adcb20b2b9455417e9151187c3c56d0be413461896d69` vs `7bc003cc38e087cd948caba1e297236577c14c076fbd853503aee3589530c072` (`changed_components: ["identity", "files"]`).
   - `run --confirm-live` failed closed at `require_campaign_runtime` (`ValueError: Frozen campaign runtime drift`) in `19.94s` before dispatching any native call (`reserved={matched: 0, realization: 0}`, `settled=0`, `known_work_tokens=0`, `unknown_work_attempts=0`, `registry_unchanged=true`).
   - Because two unrelated large files on separate filesystems exhibited non-deterministic SHA256 readback, host memory/storage readback integrity is unverified; execution stopped cleanly without retry.

## Private Archive Commitments

All private artifacts (T1 logs, T2 preflight manifest & emitted ASS/SRT bytes, T3 exposure inventory & probe, T4 plan/runtime-observation/campaign failure receipts, T5 preservation logs) are retained outside Git in an owner-only (`0600`) private archive (local path reported only in conversational handback):

- **Private Archive Size**: `2656552` bytes
- **Private Archive SHA256**: `b014a514e61b53052108f15215feda9810e2d79359e5de5fad479ee53e766e8b`
- **Private Manifest SHA256**: `10d4f05b4d4597faf2894a0ebc3fd53f090e630337b9e09cbc27c470fee995b9`
- **Members**: `100` regular normalized files (`99` payloads + `manifest.json`)

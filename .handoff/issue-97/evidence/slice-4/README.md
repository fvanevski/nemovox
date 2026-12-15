# Issue #97 — Slice 4 Exact-Head Deterministic Verification & Bounded Native Qualification Evidence Packet

- **Repository**: `fvanevski/nemovox`
- **Issue**: `#97`
- **Branch**: `issue/97`
- **Staged Commit**: `ade7fdeeb6781eb8f47c04dfe3a9f0881af5f0b3` (tree `329c1a9a241631190b4f7aea55fa1c99283dc7bc`)
- **Instruction Blob**: `.handoff/issue-97/slice-4.md` (`ad9a7504d62bd653754a2dd4eb9793a56c5feb3b`)
- **Control SHA**: `3ad948410d042d87423e310bc44c9b76c47388b5`
- **Prior Evidence Carrier**: `a801d5c3fc0add7942627fbe6f6a583771094ae9`
- **Local Harness**: `antigravity` (Build-equivalent per `slice-4.md`)
- **Production Source Changes**: `none` | **New ASR / MT Executed**: `none` | **New Checkpoint Content Hash**: `none`
- **Overall Disposition**: **EXECUTED_PENDING_INDEPENDENT_ASSESSMENT** (T1 PASS with `.handoff/issue-97/slice-4.md:77` trailing-whitespace friction recorded, T2 PASS, T3 NOT_AVAILABLE, T4 EXECUTED_PENDING_INDEPENDENT_ASSESSMENT with 18/18 calls settled and 0 unknown attempts, T5 PASS; candidate acceptance pending Central independent adjudication)

## Stage Dispositions

| Stage | Scope | Disposition | Evidence |
| --- | --- | --- | --- |
| T1 | Exact head/tree/blob authentication, detached worktree, `/usr/bin/ffmpeg` & `/usr/bin/ffprobe` (`n9.1`), worktree import isolation, `compileall` (exit 0), `git diff --check` non-`.handoff` (exit 0; full diff-check exited 2 solely on `.handoff/issue-97/slice-4.md:77` trailing space), full non-GPU `pytest` (`1215 passed, 1 warning in 16.94s`) | **PASS** | `t1-deterministic.json`, `friction.yaml` |
| T2 | Authenticated prior Slice 3 archive (`b9709231...`, 138 payloads, prior plan `795b2abb...`) and registry (`16ed15f7...`); zero-inference plan (`2999a1fb...`, 7 matched pairs, 1 cohort, `plain`/`measured` arms); `fixed-physical.json` (`owner_attempts=3`, `abstentions={}`, all 3 owners `protected_gain=true`); fresh runtime observation `admitted` under `ninfer_qwen4_installation/v4` (`identity=9e575ac8...`, 2 equal observations, `changed_components=[]`, `content_verification=not_performed`, no checkpoint sha256) | **PASS** | `t2-plan-and-inputs.json` |
| T3 | `native_natural_status=not_available`; no natural acquisition, ASR, or MT executed | **NOT_AVAILABLE** | `t2-plan-and-inputs.json` |
| T4 | Single bounded native campaign (`run_rc=0`): `18` calls reserved/dispatched (`14` matched + `4` realization), `18` settled, `0` unknown attempts, `stopped=false`, `184,964` known work tokens, `70.02s` native wall / `108.51s` elapsed; `gpu_restored=true` across all 3 lifecycle segments; `realization-isolation`: `proposal_wire_equal=true`, `comparison_equal_except_measurements=false`; `physical-pairs`: `every_owner_nonworse=true`, `physical_gate=false` (ASS whole-target `39.17 -> 23.75` CPS, `protected=false` [`new_display_time`]; SRT whole-target `39.17 -> 33.33` CPS, `gain=false`, `protected=true`); `measured` arm `physical_preview_execution`: `owner_attempts_this_invocation=3`, `abstentions_this_invocation={}`; `23` blinded assessment cases emitted | **EXECUTED_PENDING_INDEPENDENT_ASSESSMENT** | `t4-native-summary.json` |
| T5 | Owner checkout (`3ad94841...` on `main`), prior archive, registry, and GPU release verified; mode-`0600` private archive sealed and readback-verified; privacy-screened public evidence packet published | **PASS** | `preservation.json`, `friction.yaml`, `manifest.json` |

## Private Archive Commitments

All private artifacts (T1/T2/T4 logs, preservation check, frozen plan, fixed-physical proof, runtime observations, full matched and realization intent/terminal receipts, raw responses, review checkpoints/reports, replays, rendered ASS/SRT, owner counterfactuals, physical-pairs, blinded assessment, and private assessment map) are sealed outside Git in an owner-only (`0600`) archive (local path delivered privately in conversation):

- **Private Archive Size**: `477706` bytes
- **Private Archive SHA256**: `9654d756abb3f38eb44058a20f41433456d33e5ce64a5553c0d3d5928b5cc70b`
- **Private Manifest SHA256**: `25f244bd453370041533a5b32832565bab029af366a7564b408bf60303e5f1b5`
- **Members**: `99` regular normalized files (`98` payloads + `manifest.json`), independently readback-verified

# Issue #97 — Package A, Slice 1 Offline Diagnostic Evidence Packet

- **Repository**: `fvanevski/nemovox`
- **Issue / Parent**: `#97` / `#96`
- **Branch**: `issue/97`
- **Staged Commit**: `81e2b92b281de3e648d8229dce0c806afb4e1b67` (tree `a9b41252be76ffe859febb226e64d90c5aabf29a`)
- **Instruction Blob**: `.handoff/issue-97/slice-1.md` (`95da251236317d3d26482935edf8622bf014d25a`)
- **Historical Producer Source**: `UNVERIFIED` (current execution is offline compatibility replay only)
- **Production Source Changes**: `none` | **New Inference / ASR / MT / Acquisition**: `none`

## Criterion Dispositions

| Task | Scope | Disposition | Evidence |
| --- | --- | --- | --- |
| T1 | Repo/worktree/import admission & audit archive/input verification | **PASS** | `admission.json` |
| T2 | Canonical comparison & physical replay (`export-foundation` / `verify-foundation`), F01/F02 causal diagnosis, protected controls | **PASS** | `causal-summary.json` |
| T3 | Physical pressure inventory, fixed selected-English schedule contrast (`M13`/`M14`/`M16`), `M15` & primary-preview exclusion analysis | **PASS** | `physical-summary.json` |
| T4 | Synthetic cohort verification (18/18), natural family delta exposure ledger (0 unseen), prospective A2/A3 contract | **PASS** | `cohort.json` |
| T5 | Preservation, command receipts, friction receipt, privacy-screened public packet & bounded private archive | **PASS** | `preservation.json`, `commands.json`, `friction.yaml`, `manifest.json` |

## Key Causal Findings (Sanitized Summary)

1. **Canonical Replay (T2)**: `219/219` decisions match retained selected text (`143` proposal, `76` original, `0` mismatches; `23` original-kept material-veto/regression-rejected cases). `evaluate_findings` shows zero reducer inconsistency.
2. **F01**: Request exposed full surrounding dialogue and source. Proposal repaired missing-person agency and pronoun gender but introduced an unsupported plural-searcher expansion and inflated length (split into two >30 CPS fragments, peak `46.81` CPS). Comparator prose `reason` explicitly noted the unsupported expansion, but structured `findings` omitted a finding for it (**comparator elicitation gap**, not a reducer bug; also a both-deficient trade-off requiring cleaner proposal generation).
3. **F02**: Request exposed full surrounding dialogue. Proposal over-specified a bare elliptical two-character source question with an unsupported third-person subject and ability modality; comparator misclassified that expansion as `supported` and penalized minimal source-compatible primary phrasing as `deficient` without recognizing source ambiguity.
4. **Physical Delivery & Scheduling (T3)**:
   - Original emitted files (`307` events each format, `314` occurrences, ASS `16` / SRT `21` >25 CPS, max `46.81` CPS) match audit anchors and `selected-replay` reproduces both ASS and SRT **byte-for-byte**.
   - `M13` (`schedule_aware_dwell`) counterfactual (`selected-replay` vs `no-dwell`) isolates the exact 2-cue guarded gain on `F07` (`29.51 -> 21.82` CPS, `18.00 -> 21.74` CPS), reducing `>25` CPS events from `17->16` (ASS) and `22->21` (SRT) with zero overflow or new conflicts. `M14` abstained (`0` changes); `M16` preserved (`307` placed, `14` top-lane, `0` overflow).
   - `M15` (`F06`): current primary preview reproduces the exact `2` retained historical budgets; both proposals met soft budgets (`44->27` vs `34`; `27->19` vs `21`) but were rejected because comparator graded all findings `original=supported, proposal=supported`.
   - **Severe (>25 CPS) Preview Exclusion**: `0/21` distinct severe final owners were admitted by current primary preview: `16` are excluded as `connected_group_candidate`, and `13` (including all `5` non-connected singletons, among them `F01`) are excluded by `disallowed_conflicts:placement_active_picture_used`; `6` have `format_interval_mismatch`, `4` had `primary_cps_below_threshold` (`<=22` CPS prior to expansion), and `1` had active sequential overlap.
5. **Cohort & Natural Exposure (T4)**: All `18` synthetic contrast cases and keys verified (`A01..A18`, including `A14..A18`). Chronological delta check confirms `0` unseen independent natural families since the prior Frostwork inventory (`VERIFIED_ABSENT_IN_DELTA`).

## Private Archive Commitment

Sensitive raw evidence (foundation bundle, exact matched checkpoint payloads for F01/F02/F06, per-event physical inventory, replay lineages, no-dwell emitted files, and before/after host commitments) is retained outside Git in an owner-only (`0600`) private archive (local path reported only in conversational handback):

- **Archive Size**: `866057` bytes
- **Archive SHA256**: `8b08bc88473a15655ef8630d283c541c940cf84fafc6cc7b7f9bc3d1d059ba56`
- **Private Manifest SHA256**: `fd4aa5ba4dd24a12b78a03ecf3ffafc7ed758efaae231b49bd96bb34accf19f6`
- **Members**: `27` regular normalized files (`26` committed payloads + `manifest.json`)
- **Omissions**: Original media file, full original contracts/checkpoints/metadata/observations (retained unchanged on host and authenticated by SHA256), and original emitted SRT/ASS (already in prior audit archive `7099cc109c5198e520166c8172aa8a52cfb8e061c0d178bce73eb2d092b56a9c`).

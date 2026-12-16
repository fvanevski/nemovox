# Issue #98 — B1+B2 Offline Diagnostic Evidence Packet (Slice 1)

## Criterion Dispositions

| Criterion | Status | Evidence |
|---|---|---|
| T1 — Exact admission, isolated worktree & private input authentication | **PASS** | `admission.json` |
| T2 (B1) — Retained evidence contribution matrix & physical attempt/cost ledger | **PASS** | `contribution-summary.json`, `cost-summary.json` |
| T3 (B2) — Bounded source-first coverage adjudication | **BLOCKED (scoped residual: unresolved)** | `coverage-summary.json` |
| T4 — Frozen diagnostic opportunity inventory & protected controls for B3 | **PASS** | `cohort.json` |
| T5 — Preservation, privacy screening, private archive & verified publication | **PASS** | `preservation.json`, `commands.json`, `friction.yaml`, `manifest.json` |

## Key Substantive Findings (Privacy-Screened)

- **B1 Cost Ledger Reconciliation (Exact Match)**: 106 unique physical native Qwen4 attempts (105 successful terminals + 1 verified error with unknown work), **2,130,057** known work tokens (lower bound), of which `qwen4_visual` (23 physical attempts, 1 in-memory reuse) + `evidence_proposal` (24 attempts) account for **653,114** known work tokens (**30.662%**). All 4 Qwen4 lifecycles reported `gpu_restored: true`. 18 non-native physical attempts/stages (2 review acoustic MOSS crops, 12 source-recovery MOSS crops, FireRedVAD, independent ASR, overlap, voice embeddings) are recorded separately with explicit `unknown_work: true`.
- **B1 Review Supplementary Contribution (26 atomic owners across 228 disjoint review owners covering 314 utterances)**:
  - `irrelevant_to_material_question`: 14
  - `redundant_information`: 4
  - `plausible_material_contribution`: 3 (not isolated from second-pass/transcript reasoning without B3 controlled contrast)
  - `unsupported_or_unavailable`: 3 (2 `batch_budget_exhausted`, 1 acoustic prosody modality mismatch)
  - `unresolved_material_uncertainty`: 1 (`F03`)
  - `indeterminate`: 1 (same-engine MOSS acoustic repeat)
  - **Caption-only subset**: 9 `visual/caption` requests across 8 atomic owners returned **0 dialogue captions** (only 1 non-dialogue prop character), yet dispatched 8 `evidence_proposal` calls consuming **239,895** known work tokens (**11.262%** of total known work) with 0 `caption_observations_used`.
- **B1 Source Recovery (12 executed windows, 442 nominations, 116 deferred, 0 admitted canonical edits)**:
  - 3 opening-song timing windows, 7 nonverbal/empty gap windows, 1 already-covered dialogue timing window, and 1 unadmitted lexical gap window (`M2-GAP-01`, `unresolved_material_uncertainty`).
  - `F04` (`[389.37, 397.25]`) was present in both the 442 FireRedVAD nominations and the 116 deferred nominations, but was not selected into the 12 executed recovery windows.
- **B2 Bounded Source-First Coverage (Scoped Residual)**:
  - Media SHA256 and audio stream binding (`ordinal=0`, `global_index=1`, `aac`, `chi`, `1423.296s`) verified.
  - Text-only agent harness has no qualified independent Mandarin audio listener; no listening is claimed and no transcripts were fabricated.
  - A blinded source-first question sheet (13 frozen cases: `F03`, `F04`, 5 additional isolated `native` `reference_only` candidates, `F14`, `M2-GAP-01`, plus 4 matched controls covering `speech_present`, `silence_or_music`, `boundary_displacement_or_backchannel`, `overlap`) and a separately sealed reference/context bundle are preserved in the private archive. All 13 dependent acoustic claims remain explicitly `unresolved`.
- **T4 Opportunity Inventory & B3 Prerequisites**:
  - Exposed diagnostic recording and prior A cases are frozen strictly as diagnostic/regression controls, never novel.
  - Independently screened novel family sources are currently absent (`0` screened); 23 unscreened other-recording completed host jobs with `source_quality` and `review` exist in metadata only (outputs not inspected, no answer keys created).
  - Central retains full ownership of B3 numerical budgets, novel cohort screening/selection, candidate implementation, and qualification.

## Private Archive Commitments (Local Path Omitted from Git)

- **Size**: `229599` bytes (`mode 0600`)
- **Archive SHA256**: `39510ed17be5edfe523fbc30fbccbf719228c5f3db05bdfc6fd3dc14236a64a5`
- **Manifest SHA256**: `f0f1cd59f782e55ccf4d7b964f558b93c933c3b31770d33466142088d304388e`
- **Members**: `12` regular normalized members (`11` payloads + `manifest.json`)
- **Omissions**: original media file, full original contracts/checkpoints/logs (authenticated on host by SHA256), model weights, and credential files.

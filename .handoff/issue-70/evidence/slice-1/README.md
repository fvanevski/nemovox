# Issue #70 — Slice 1 Sanitized Evidence Packet

- **Repository**: `fvanevski/nemovox`
- **Branch**: `issue/70`
- **Control commit**: `054831f4610cd2080c4039530d3658fab74537a9` (tree `a6b3167d1a005e085f8a464b84a7d0c89a733604`)
- **Executed staged commit**: `270739b7e422f15c7b2ef92b570baeca223095ce` (tree `73b8fefcb37b2bfa55a79ea81e9c6bf39d41e9ee`)
- **Instruction blob**: `b30df7de893c74dea58f8eefffcdbb0f37fa52fe`
- **Observed at (UTC)**: `2026-12-08T21:52:52Z`
- **Source mutation**: `no` (evidence-only carrier commit)

## Criterion Dispositions

| Criterion | Disposition | Summary |
|---|---|---|
| E1 Exact source & no mutation | **PASS** | Exact control/staging/tree/blob authenticated; isolated detached worktree; owner checkout preserved; Python 3.13.15, FFmpeg libass, DejaVu Sans verified. |
| E2 Frozen cohort & availability | **PASS** | 5 cases frozen (`fr-65`, `ja-65`, `fr-67`, `zh-65`, `zh-long-retained`); 100% media SHA-256 verified; deduplications & `#69` ZH exclusions documented. |
| E3 Selected/physical/atomic | **PASS** | All 5 cases passed `render_inventory` (`physical_events_reconciled`, both SRT/ASS) and `evaluate_display_schedule.py` with 100% byte-identical replay to original SRT/ASS and repeatable digests. |
| E4 Actual delivery geometry | **PARTIAL** | 6 preselected real-video libass frames rendered & measured (0 edge clipping; letterbox safe-area & ultrawide & raised-caption placement documented); Studio loopback read-only API & served HTML verified; live browser playback (JASSUB vs SRT) explicitly **BLOCKED** (no browser runtime in CLI harness). |
| E5 Preservation & no inference | **PASS** | All original input hashes, Studio PID/job count/digest, `web/dist/index.html`, and `configs/model-resources.local.json` unchanged; zero inference/unit acquisitions/POSTs. |
| E6 Packet integrity | **PASS** | Sanitized public files screened & manifested; bounded private archive verified (no symlinks/traversal/duplicates). |

## Files

- `admission.json` — E1 source/runtime/tool admission
- `cohort.json` — E2 frozen cohort inventory, exposure, and exclusions
- `lineage-and-display.json` — E3 `render_inventory`, `evaluate_display_schedule.py` metrics, and native review projection status
- `delivery-geometry.json` — E4 libass frame geometry observations and Studio read-only API baseline
- `preservation.json` — E5 before/after preservation proof
- `friction.yaml` — canonical GHDEV-10 command-shape friction ledger
- `manifest.json` — E6 SHA-256/byte manifest for public files and private archive digest/size

## Private Archive Reference (Host-Only, Not Committed)

- **SHA-256**: `14b58248272aa93ace9c12ad5ed4b8cdf62e7b6c05ebd7d8b34030651d3fd6f3`
- **Bytes**: `11098073`
- **Members**: `14`

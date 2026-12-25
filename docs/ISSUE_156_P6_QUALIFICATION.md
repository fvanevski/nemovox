# Issue #156 P6 — Qualification Report (P1–P5)

Qualification for [#156](https://github.com/fvanevski/nemovox/issues/156) ("P: Review safeguards: untranslated script, uncertain choices and contradicted terms", parent roadmap [#153](https://github.com/fvanevski/nemovox/issues/153)) on branch `issue/156-p` (PR #161).

## 1. Offline Replay Across Retained Reviews
Replayed across `111` retained `translated.contract.json` contracts (`16,450` utterances, `14,489` comparative assessments):
- **P1 (`source_script` guard):** caught the retained reviewed source-script proposal defect (`prop_dirty_orig_clean=1`) with **`0` lost good edits** and `0` silent character stripping.
- **P2 (`placeholder_assessment` guard):** caught **`1`** exact template-placeholder assessment (the S3 audit line) with **`0` false positives** across all `16,450` utterances (preserving `4` valid substantive assessments that had `n/a` on a single secondary basis).
- **P3 (both-uncertain comparisons):** `26` total occurrences (`24` unique) across `14,489` comparisons; on the `12`-case frozen comparison study (`docs/ISSUE_156_P3_UNCERTAIN_CHOICES.md`), gated coherence marked unresolved achieved **`4/6` repaired, `1/6` newly harmed (Net `+3`)** vs. baseline (`0/6`, Net `0`).
- **P5 (narrowed meanings, S5):** `23 / 12,309` (`0.19%`) corrected lines flagged narrowed/specificity findings (`1 / 286 = 0.35%` in baseline audit) — below the `#149` intervention bar; comparison prompts/schemas left unchanged (`docs/ISSUE_156_P5_NARROWED_MEANINGS.md`).

## 2. Live `generate-subtitles` Qualification Runs
Executed with `--source-quality off --series-glossary off --formats srt,ass` against retained first-pass ASR contracts so specialist MT, P1–P4 review safeguards, term consistency, sign translation, and rendering ran live end-to-end with verified GPU release (`port 18082 free`, zero residual compute processes):

| Episode | Captions | Reviewed / Changed | P1 delivered source script (lines / signs) | P2 placeholder assessments | P3 budget-limited groups | Term consistency (harmonized) | Signs reviewed | Total wall s |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Audit episode | Burned-in (zh) | 283 / 252 | **0 / —** | **0** | **0** | completed (0) | — | 1,497.8 |
| Unseen embedded | Embedded (zh) | 162 / 142 | **0 / 0** | **0** | **0** | completed (4) | 13 / 13 | 691.7 |

- **Audit episode S1–S4 check:** All four previously failing audit lines (`event-00156`, `event-00234`, `event-00243`, `event-00220`) rendered cleanly (`status=corrected`), with `0` source-script characters delivered, `0` placeholder assessments, and `0` `budget_limited_groups` (down from `2` in baseline via cross-batch unused evidence rollover).
- **Extra requests / cost:** `0` extra requests on clean/unaffected lines.

## 3. Automated Verification
- `.venv` full non-GPU suite: **`1,957 passed`** (`28.85 s`)
- `.venv-studio` Studio + P4 suite: **`108 passed`** (`8.20 s`)
- `git diff --check main...HEAD`: clean

## Disposition
**QUALIFIED** for PR #161 review/merge readiness (pending explicit operator confirmation for merge, deployment, and closing `#156`).

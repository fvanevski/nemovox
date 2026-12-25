# Issue #157 Q5 — Qualification Report (Q1–Q4)

End-to-end qualification for [#157](https://github.com/fvanevski/nemovox/issues/157) ("Q: Story cards from the picture and steady line height", parent roadmap [#153](https://github.com/fvanevski/nemovox/issues/153)) on branch `issue/157-q` (PR #162).

## 1. Cohort Results (Single Owned Qwen4 Session + libass Sign Placement + Q4 Presentation)

| Episode | Embedded signs | Confirmed cards | Uncertain quarantined | Deduped vs. source track | ASS signs delivered (withheld) | `without_signs` exact roundtrip | Q4 high reservations (vs. main) | Scan wall s |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Audit episode (29m) | None | **20** | 16 | 0 | **20** (0) | **True** | **12** (was 26) | 131.0 (0.06 cached) |
| Unseen series 1 (18m) | Yes (13) | **2** | 7 | 0 | **2** (0) | **True** | **1** | 59.7 |
| Unseen series 2 (21m) | Yes (24) | **2** | 1 | **3** | **2** (0) | **True** | **0** | 86.8 |
| Unseen uncaptioned (20m) | None | **10** | 10 | 0 | **10** (0) | **True** | **8** | 86.7 |

*Note:* In production `subtitle_pipeline.py`, episodes that already have embedded `source-track.signs.json` skip `picture_cards.scan_picture_cards` (`0.0 s` overhead); the Q5 harness ran the scan with `existing_signs` explicitly to verify deduplication (`3` cards deduplicated on unseen series 2).

## 2. Invariant Verification
- **Dialogue immutability:** `sign_delivery.without_signs(...)` restored the dialogue-only ASS byte-for-byte on **4/4 episodes** (`without_signs_roundtrip_exact = True`).
- **Uncertain readings quarantined:** `34` uncertain readings across the 4 episodes were recorded in `picture-cards.json` (`uncertain_cards`) and **not delivered**.
- **Placement & priority:** `0` withheld signs across all `34` delivered picture cards (`time_jump` and `place` prioritized first when space is short).
- **Steady line height (H1 / Q4):** Unnecessary high reservations on the audit episode dropped from **`26` → `12`** (`14` removed), with **`280/280`** real caption lines and the opening ad still `100%` protected (`0` real text newly covered).
- **GPU release:** Verified clean after run (`port 18082 free`, zero residual compute processes).

## 3. Automated Verification
- `.venv` full non-GPU suite: **`1,962 passed`** (`29.30 s`)
- `.venv-studio` Studio + Q2/Q4 suite: **`111 passed`** (`8.03 s`)
- `git diff --check main...HEAD`: clean

## Disposition
**QUALIFIED** for PR #162 review/merge readiness (pending explicit operator confirmation for merge, deployment, and closing `#157`).

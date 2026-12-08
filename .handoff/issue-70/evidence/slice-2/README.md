# Issue #70 — Slice 2 Integrated Host Qualification Packet

- **Repository / Branch / PR**: `fvanevski/nemovox` / `issue/70` / PR `#74`
- **Control (`main`)**: `054831f4610cd2080c4039530d3658fab74537a9`
- **Executed candidate commit**: `c463d1ec902c6e0f298b2c7f33ac2630ac9416a5` (tree `6da05bff77ff0c9d51f37e872f72e02adea7400b`)
- **Instruction blob**: `53e73eeb0d4e010f7ced468261c374f3d0b9f644`
- **Observed at (UTC)**: `2026-12-08T23:09:09Z`
- **Source mutation**: `no` (evidence-only carrier commit)

## Criterion Dispositions (Q1–Q7)

| Criterion | Status | Summary |
|---|---|---|
| **Q1** Source/runtime/build | **PASS** | Exact commit/tree/blob verified; Python 3.13.15 + FastAPI 0.165.0 + Uvicorn 0.54.0 imports bound to candidate worktree; `npm ci && npm run build` succeeded (`11` assets manifested); free loopback port `18766` used (port `8766` was in use). |
| **Q2** Native projection & security | **PASS** | FR paginated `limit=1` (11 pages: 8 decisions + 3 no-ref rows) matched `review_projection.replay_comparisons` 1:1 with zero raw leaks; JA returned explicit `incompatible`; synthetic missing/tampered carriers returned `missing`/`invalid`; all negative/security gates passed (`409` stale/missing receipt & stale contract SHA, `422` malformed bounds & non-presentation options, `404` unknown job / raw checkpoint / traversal / symlink escape, `403` foreign Origin & absent `X-Nemovox-Request`, `400` foreign Host). |
| **Q3** Offline FR rerender | **PASS** | Queued child `1c089f27442444cb8e19ec589468a3dd` completed in 0.52s (`asr/source_quality/translation/review` skipped, `render/export` complete); contract SHA preserved; exports match delivered SRT/ASS byte-for-byte; `render_inventory` reconciled 14/14 events per format; parent FR unchanged; child `/review` matched canonical replay. |
| **Q4** Real Chromium browser playback | **PASS** | Existing Chromium `158.0.8127.107` decoded real 1920×1080 MKV (`readyState=3`, `error=null`), rendered JASSUB ASS canvas (`ASS · libass`) at `t=12.53s`, verified JA `incompatible` review UI, executed SRT-only UI rerender (`1f4f87aa893644a2984cba2833cf879a`, `SRT text cues`, parent unchanged), verified `HTML text fallback` on blocked `*.ass`, and verified FR review UI + receipt-bound `Next allocations` pagination; 0 console/page errors. |
| **Q5** Frozen presentation experiment | **PASS (`NONPROMOTE_DEFER`)** | Combined treatment (`target_cps=16.0`, `min_display_s=1.4`) ran across all 5 cases with exact renderer `dbc25008...`. Pooled `high_simultaneous_pressure_seconds` fell 83.95%, but failed 5 hard per-case gates (`ja-65/ass` pressure `0.32->0.52`, `zh-65/ass` `<1s` `1->2`, `zh-long-retained` placement conflicts `10->15`, `zh-long-retained` SRT/ASS onset shift `1.16s->1.36s`). Disposition: **NONPROMOTE/DEFER** (keep default scheduling). All 4 paired real-frame witnesses had 0 clipping and identical geometry. |
| **Q6** Retention, upload & preservation | **PASS** | Retention reported `automatic_deletion=false`, `deletion_authorized=false` on parent/child/queued carriers; small WAV upload `200`, >1 MiB over-cap `413` (not stored), invalid ext `422` (not stored); production Studio PID `1123399`, 36 jobs, owner checkout, `web/dist/index.html`, registry, and Slice 1 archive unchanged; candidate port `18766` released. |
| **Q7** Evidence integrity | **PASS** | Public files privacy-screened and manifested; private archive verified (`21` members, no symlinks/traversal/duplicates); remote readback verified. |

## Private Archive Reference (Host-Only, Not Committed)
- **SHA-256**: `845c362f16f0e030c00eb867ee8a3b24ce8f73161614e5bc8bee1e1113a01edf`
- **Bytes**: `16783367`
- **Members**: `21`

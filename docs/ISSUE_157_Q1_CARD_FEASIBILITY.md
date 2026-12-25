# Issue #157 Q1 — Story-Card Feasibility Test (Gate for Q2)

Offline feasibility study for [#157 Q1](https://github.com/fvanevski/nemovox/issues/157) (parent roadmap [#153](https://github.com/fvanevski/nemovox/issues/153)) comparing two candidate-finding methods across the audit episode (burned-in cards, no embedded track) and two unseen series with independent ground-truth embedded sign tracks, run in a single owned Qwen4 session (`thinking_budget=0`, verified GPU release, `port 18082 free`).

## Methods Compared
- **Method A (`static_regions`):** Pure OpenCV/NumPy high-contrast text-like regions outside the bottom caption band (`y < 0.78`) that hold still across consecutive 1-fps frames (`2..14 s`), capped at 45 candidates, followed by 2-frame Qwen4 verification.
- **Method B (`bounded_fullframe_scan`):** Bounded Qwen4 scan over `3×3` numbered contact sheets at `0.5 fps` (`step_s=2`), followed by 2-frame Qwen4 verification (`30%` and `70%` of each candidate interval).

## Results

| Episode | Method | Raw cands | Scan reqs (wall s) | Verify reqs (wall s) | Verified cards | GT matched / total | False cards | Exact reading (vertical / brush / horiz) | Median start / end err s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Audit episode (29m) | A (`static_regions`) | 45 | 0 (2.1 s CPU) | 45 (91.0 s) | 7 | — | — | — | — |
| Audit episode (29m) | **B (`fullframe_scan`)** | 41 | 98 (57.6 s) | 41 (73.3 s) | **19** | **18/19** story cards (1 credit) | 1 credit (filterable) | High across brush lettering, vertical names, places & time jumps | — |
| Unseen series 1 (18m, 2D) | A (`static_regions`) | 45 | 0 (1.1 s CPU) | 45 (42.0 s) | 2 | 1/10 | 1 | 1/1 vertical | 0.94 / 1.27 |
| Unseen series 1 (18m, 2D) | **B (`fullframe_scan`)** | 12 | 60 (34.0 s) | 12 (11.4 s) | **5** | **4/10** (all `>=2s` cards; 1 dup mergeable) | 1 dup (0 after dedup) | **3/4 vertical** exact | **0.78 / 0.45** |
| Unseen series 2 (21m, 3D) | A (`static_regions`) | 45 | 0 (1.7 s CPU) | 45 (54.0 s) | 1 | 1/19 | 0 | 0/1 brush | 0.59 / 1.78 |
| Unseen series 2 (21m, 3D) | **B (`fullframe_scan`)** | 7 | 70 (38.4 s) | 7 (8.7 s) | **3** | **3/19** (0 promo footers) | **0** | 1/2 vertical exact, 3/3 full encyclopedia cards exact | 5.52 / 9.29 |

## Key Findings & Outcome: GO for Q2 & Q3 (Method B)
- **Method B (`bounded_fullframe_scan`)** decisively beat Method A (`static_regions`): Method A saturated its 45-candidate cap on static background scenery and missed most story cards (`7` vs `19` on audit, `1/10` vs `4/10` on unseen series 1), whereas Method B found `18` real story cards on the audit episode (time jumps, places, character names, titles — including brush lettering and vertical cards) in ~131 s total (`~45 s` on 18–21 min unseen episodes) with `0` false promotional footers.
- Adding deterministic credit/ad filtering and cross-shot text deduplication eliminates the single credit hit on the audit episode and the duplicate card on unseen series 1.
- **Gate outcome:** **GO for Q2 & Q3** using Method B (`picture_cards.py`) wired into the existing `sign_translation` + `sign_delivery` pipeline when no embedded source-track signs are already present.

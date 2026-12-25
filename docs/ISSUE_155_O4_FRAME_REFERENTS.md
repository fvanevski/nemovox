# Issue #155 O4 — Frame Feasibility Test for Referents (Report Only)

Blinded 3-arm feasibility study for [#155 O4](https://github.com/fvanevski/nemovox/issues/155) (parent roadmap [#153](https://github.com/fvanevski/nemovox/issues/153)), run on branch `issue/155-o` in a single owned Qwen4 session (36 requests, verified GPU release). No production pipeline code was modified.

## Protocol

- **Cases (12 frozen cases from the audit episode):**
  - **3 E4 audit referent errors:** female character introduced as "he" (`e4_wusu_intro`, expected `female`), female character addressed as "Sir" (`e4_madam_addr`, expected `female`), and unborn son referred to as "her" (`e4_unborn_son`, expected `male`).
  - **9 matched controls:** 4 male controls, 3 female controls, and 2 non-gendered/group controls (expected `unknown`).
- **Blinding:** The target line itself (and its disputed wording) was intentionally withheld in all three arms.
- **Arms:**
  1. `dialogue_only`: ±3 neighbouring dialogue lines with speaker IDs (target line omitted).
  2. `frames_only`: 3 video frames sampled across the target event (`15%`, `50%`, `85%`, 960 px JPEG), zero dialogue.
  3. `frames_and_dialogue`: the exact same 3 frames plus the exact same masked neighbouring dialogue.
- **Adoption criterion:** Adopt a bounded use only if frames clearly beat dialogue alone without breaking controls; otherwise record the result and stop.

## Results

| Arm | E4 audit errors exact | Controls exact | Wrong-gender errors on controls | Prompt tokens | Completion tokens | Wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dialogue_only` | 1/3 | 5/9 | 3/9 | 2,543 | 341 | 15.30 |
| `frames_only` | 1/3 | 7/9 | 1/9 | 15,413 | 377 | 7.52 |
| `frames_and_dialogue` | 2/3 | 5/9 | 3/9 | 16,655 | 377 | 7.28 |

### Case-level observations
- **Where frames helped:** `frames_and_dialogue` resolved `e4_madam_addr` (`female`, where `dialogue_only` answered `male`) and improved `ctrl_wusu_preg` and `ctrl_gen_xu`.
- **Where frames broke controls:**
  - `ctrl_wusu_tamed` (referent is female; `dialogue_only` answered `female` correctly): both `frames_only` and `frames_and_dialogue` broke this control by answering `male` (`confidence=high`) because a male character was on screen during the shot.
  - `e4_unborn_son` (referent is an unborn son): both visual arms answered `female` (`confidence=high`), conflating the pregnant woman on screen with the described referent.
  - `ctrl_battle_cry` (expected `unknown`; `dialogue_only` and `frames_only` answered `unknown`): `frames_and_dialogue` hallucinated `male` (`confidence=high`).

## Outcome: Stop (do not adopt)

Frames did **not** clearly beat dialogue alone without breaking controls: `frames_and_dialogue` matched `dialogue_only`'s 3/9 wrong-gender error rate on controls, broke previously correct controls whenever the camera showed the speaker or a third party rather than the referent, and used 6.5× more prompt tokens. Per the O4 gate rule, frame-based referent inference is **not adopted** into the pipeline.

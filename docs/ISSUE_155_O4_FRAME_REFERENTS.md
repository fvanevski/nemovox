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

## Targeted Follow-Up (Addressee-Only Scope + Two-Step Abstention Gate)

Before closing O4, a bounded follow-up tested whether narrowing scope to **direct on-screen addressees only**, adding a two-step visibility gate (`is_direct_addressee_clearly_visible` + `visible_people_gender` before admitting `addressee_gender`), and enabling `thinking_budget=1024` (`max_tokens=3072`) would eliminate the control regressions.

- **Cases (8 frozen cases from the audit episode):**
  - 1 E4 direct-addressee error (`e4_madam_addr`, expected `female`)
  - 3 concrete direct-addressee controls (`ctrl_old_huang`, `ctrl_official`, `ctrl_xu_xiao`, expected `male`)
  - 4 abstention traps (`ctrl_battle_cry`, `ctrl_emp_summon`, `e4_unborn_son`, `ctrl_wusu_tamed`, expected `unknown`)
- **Predeclared pass criterion:** recover `e4_madam_addr` (`female`), 0 wrong-gender errors on addressee controls, and 0 hallucinated admissions on the 4 abstention traps.
- **Session:** single owned Qwen4 session (16 requests, `gpu_restored=true`, `device_free_delta_mib=0`).

| Arm | E4 addressee | Addressee controls exact (wrong) | Abstention traps passed (hallucinated) | Prompt tokens | Completion tokens | Wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dialogue_only` | 0/1 | 0/3 (0 wrong) | 4/4 (0 hallucinated) | 2,241 | 3,171 | 17.79 |
| `frames_and_dialogue` | 1/1 | 0/3 (0 wrong) | 3/4 (1 hallucinated) | 11,649 | 8,706 | 19.06 |

### Follow-Up Findings & Final Disposition
- `frames_and_dialogue` recovered `e4_madam_addr` (`female`) and avoided wrong-gender errors on the 3 addressee controls, **but** abstained on all 3/3 valid male addressee controls (0% control recall, including `ctrl_official` where `visible_people_gender=single_male`) and still fired on 1/4 abstention traps (`e4_unborn_son` admitted `female` because the pregnant woman is visibly addressed on screen even though the pronoun error concerns the unborn child).
- **Final O4 disposition: Stop (do not adopt).** Even with addressee-only scoping, a strict two-step visibility gate, and `thinking_budget=1024`, the mechanism failed its predeclared abstention criterion and produced 0/3 recall on positive addressee controls at ~2,544 tokens/case. Proceed to **O5 — Qualification** without frame-based referent inference.

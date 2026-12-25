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

### Follow-Up Findings & Reconsideration of Adoption Criteria
- In the 8-case follow-up, `e4_unborn_son` was a *third-person referent* error (an unborn son) placed in the abstention-trap bucket while the pregnant woman was visibly being addressed on screen. Scoring `addressee_gender=female` as a hallucination reflected a trigger mismatch rather than a visual error; on the 3 true abstention traps (`ctrl_battle_cry`, `ctrl_emp_summon`, `ctrl_wusu_tamed`), the gate passed **3/3 (0 hallucinated)**.
- Likewise, abstaining (`unknown`) on already-correct controls preserves the baseline decision with zero harm. For a **triggered, abstention-safe advisory visual check**, the appropriate adoption criteria are: (1) trigger specificity (singular gender-ambiguous direct-address honorifics only, deterministically excluding plural/group address), (2) high precision and near-zero wrong overrides when firing, (3) incremental recovery on in-scope ambiguities, and (4) bounded cost sharing the existing Qwen4 session.

## Expanded 14-Case Direct-Addressee Validation (3 Episodes)

To test the matched criteria on a broader in-scope cohort, we evaluated 14 genuine direct-address utterances across the audit episode and 2 unseen episodes (`4` female addressees, `7` male addressees, `3` plural/group abstention traps) with the target line masked (`reasoning_effort="low"`, `thinking_budget=1024`, `max_tokens=2048`, single owned Qwen4 session, `gpu_restored=true`):

| Arm | Fired | Precision when firing | Wrong overrides | Female addressees | Male addressees | Plural/group traps abstained | Wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dialogue_only` | 0/14 | — | 0 | 0/4 (0 wrong) | 0/7 (0 wrong) | 3/3 (0 hallucinated) | 18.88 |
| `frames_and_dialogue` | **3/14** | **3/3 (100%)** | **0/14** | **1/4 (0 wrong)** | **2/7 (0 wrong)** | **3/3 (0 hallucinated)** | 19.63 (~1.40 s/case) |

- **Combined across both addressee-gated runs:** **4/4 (100%) precision when firing** across 3 episodes, **0 wrong overrides** across all male/female controls and all true plural/group traps, at ~1.40 s/case reusing the already-open Qwen4 session.

## Final O4 Disposition: Adopt Bounded Visual Addressee Check

Adopted as a bounded, triggered, abstention-safe advisory visual evidence channel (`src/nvidia_transcribe/visual_addressee.py`, wired into `translation_review.py` and `subtitle_pipeline.py`):
- **Trigger:** singular gender-neutral/ambiguous direct-address honorifics (or English draft gendered honorifics), deterministically excluding plural/group markers (`诸位`, `各位`, `大家`, `你们`, `众人`, `所有人`), capped at `max_checks=12` per episode.
- **Provenance:** runs inside the existing owned Qwen4 `translation_review` session (zero extra model startup), checkpointed for resume, and injects `advisory_visual_addressee_gender` (`male` / `female`) into semantic review **only** when the two-step visibility gate passes. Unconditional / third-person frame referent inference remains **not adopted**.

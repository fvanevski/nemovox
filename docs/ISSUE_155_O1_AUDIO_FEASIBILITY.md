# Issue #155 O1 — Independent Audio Adjudication Feasibility

Offline gate study for [#155 O1](https://github.com/fvanevski/nemovox/issues/155) (parent roadmap [#153](https://github.com/fvanevski/nemovox/issues/153)), run on branch `issue/155-o` off `main` `ffb76e1`. No production pipeline code in `src/` was modified.

## Protocol and frozen cohort

We froze **171 cases** (513 audio crops across three crop shapes: `tight`, `padded` ±0.5 s, and `neighbors` bounded ±5 s) from two independent cohorts before running any recognizer:

- **Exposed audit episode (74 cases):** all 32 meaning-changing recognition errors (split into `same_sound_name`: 3, `same_sound`: 6, `near_sound`: 21, `different_words`: 2), 32 matched `identical` correct controls, and 10 missed utterances.
- **Machine-scored cohort (97 cases across 2 independent Mandarin episodes with embedded source tracks):** 51 disputed lines (`same_sound`: 20, `near_sound`: 26, `different_words`: 5), 30 matched `identical` correct controls, and 16 missed utterances.

Both recognizers ran strictly **unprompted** (zero hotwords or caption hints):
- **Whisper (`source_challenger`, CPU `faster-whisper-large-v3-turbo`):** 1,262.14 s wall time across 4 parallel CPU workers (513 crops; ~2.46 s/crop wall, ~9.8 s/crop single-worker).
- **MOSS crop (`asr`, CUDA BF16 `MOSS-Transcribe-Diarize`):** 402.01 s wall time in one GPU load (0.78 s/crop), with verified GPU release.

## Results by error type, crop shape, and recognizer (pooled across all 171 cases)

### Disputed lines and missed utterances (`supports_caption` / `supports_original` / `neither`)

| Error type (n) | Crop shape | Whisper (CPU, independent) | MOSS crop (unprompted) | Both agree |
| --- | --- | --- | --- | --- |
| `same_sound_name` (3, audit) | `tight` | 0 / 1 / 2 | 0 / 1 / 2 | 0 / 1 / 2 |
| `same_sound_name` (3, audit) | `padded` | 0 / 1 / 2 | 0 / 1 / 2 | 0 / 1 / 2 |
| `same_sound_name` (3, audit) | `neighbors` | 0 / 1 / 2 | 0 / 1 / 2 | 0 / 1 / 2 |
| `same_sound` (26: 6 audit, 20 machine) | `tight` | 5 / 5 / 16 | 2 / 12 / 12 | 2 / 4 / 20 |
| `same_sound` (26: 6 audit, 20 machine) | `padded` | 4 / 4 / 18 | 1 / 14 / 11 | 1 / 3 / 22 |
| `same_sound` (26: 6 audit, 20 machine) | `neighbors` | 3 / 7 / 16 | 3 / 13 / 10 | 2 / 4 / 20 |
| `near_sound` (47: 21 audit, 26 machine) | `tight` | 4 / 11 / 32 | 7 / 20 / 20 | 2 / 6 / 39 |
| `near_sound` (47: 21 audit, 26 machine) | `padded` | 6 / 14 / 27 | 6 / 24 / 17 | 2 / 10 / 35 |
| `near_sound` (47: 21 audit, 26 machine) | `neighbors` | **6 / 21 / 20** | 5 / 30 / 12 | 1 / 15 / 31 |
| `different_words` (7: 2 audit, 5 machine) | `tight` | 0 / 1 / 6 | 0 / 2 / 5 | 0 / 1 / 6 |
| `different_words` (7: 2 audit, 5 machine) | `padded` | 0 / 3 / 4 | 1 / 4 / 2 | 0 / 3 / 4 |
| `different_words` (7: 2 audit, 5 machine) | `neighbors` | **0 / 4 / 3** | 1 / 4 / 2 | 0 / 3 / 4 |
| `missing` (26: 10 audit, 16 machine) | `tight` | 4 / 0 / 22 | 10 / 0 / 16 | 4 / 0 / 22 |
| `missing` (26: 10 audit, 16 machine) | `padded` | **8 / 0 / 18** | **10 / 0 / 16** | **6 / 0 / 20** |
| `missing` (26: 10 audit, 16 machine) | `neighbors` | **8 / 0 / 18** | **10 / 0 / 16** | **6 / 0 / 20** |

### Matched correct controls (`ok` / `overturned` rate)

| Cohort (n) | Crop shape | Whisper (CPU) | MOSS crop | Both agree |
| --- | --- | --- | --- | --- |
| Audit controls (32) | `tight` | 26/32 (18.8% ov) | 32/32 (0.0% ov) | 26/32 (0.0% ov) |
| Audit controls (32) | `padded` | 27/32 (15.6% ov) | 31/32 (3.1% ov) | 27/32 (3.1% ov) |
| Audit controls (32) | `neighbors` | **31/32 (3.1% ov)** | **32/32 (0.0% ov)** | **31/32 (0.0% ov)** |
| Machine controls (30) | `tight` | 27/30 (10.0% ov) | 28/30 (6.7% ov) | 27/30 (6.7% ov) |
| Machine controls (30) | `padded` | 25/30 (16.7% ov) | 28/30 (6.7% ov) | 25/30 (6.7% ov) |
| Machine controls (30) | `neighbors` | **28/30 (6.7% ov)** | **29/30 (3.3% ov)** | **28/30 (3.3% ov)** |
| **All controls (62)** | **`neighbors`** | **59/62 (4.8% ov)** | **61/62 (1.6% ov)** | **59/62 (1.6% ov)** |

## Key findings and O1 gate outcome

1. **Chosen crop shape: `neighbors` (bounded ±5 s) for disputed lines; `padded` (±0.5 s) for isolated missing-dialogue gaps.**
   - `neighbors` cut Whisper's false-overturn rate on correct controls by more than 3× (from 14.5%–16.1% on `tight`/`padded` down to **4.8%** overall, and **3.1%** on the audit episode; `both_agree` dropped to **1.6%**).
   - For missed utterances, `padded` and `neighbors` doubled Whisper's recovery over `tight` (`4/26 → 8/26`; MOSS `10/26`; `both_agree` `6/26`). On the audit episode's 10 short shouts over battle noise, only 1–2/10 were recovered, whereas 7–8/16 (44–50%) of machine-scored missed lines were recovered.
2. **Disagreement types audio is allowed to decide in O2:**
   - **Exclude `same_sound_name` and `same_sound`:** Audio resolved `0/3` same-sound names and almost no non-name homophones (`both_agree` `2/26`). Homophones remain owned by recognition hotwords and the existing same-reading admission rule.
   - **Allow `near_sound` and `different_words`:** Independent Whisper with `neighbors` crops confirmed the caption on 6/47 `near_sound` lines (3/21 audit, 3/26 machine) while actively defending true spoken ASR against paraphrased subtitles (`21/47` `near_sound` and `4/7` `different_words` confirmed `supports_original`).
3. **Independence boundary:** Unprompted MOSS crops repeated MOSS's own first-pass error on `30/47` (63.8%) of `near_sound` disputes, confirming that repeated MOSS is not independent of the first pass. In O2, **independent Whisper (`source_challenger`)** on `neighbors` crops decides the three-way verdict (`supports_caption`, `supports_original`, `undecided`) when arbitrating a material lexical/phonetic disagreement against a caption witness.
4. **Runtime note:** CPU Whisper took ~9.8 s single-worker time per crop (1,262 s across 4 workers for 513 crops), so O2 must enforce a bounded shared window budget ranked by likely meaning impact (and [#159 R3](https://github.com/fvanevski/nemovox/issues/159) tracks evaluating CUDA-accelerated Whisper).

**Outcome: GO for O2** with `neighbors` crops (bounded ±5 s), independent Whisper (`source_challenger`) adjudication, and eligibility restricted to `near_sound` and `different_words` material disagreements (excluding homophones and same-sound names).

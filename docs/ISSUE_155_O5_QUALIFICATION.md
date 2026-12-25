# Issue #155 O5 — End-to-End Qualification Report

End-to-end `generate-subtitles` qualification for [#155](https://github.com/fvanevski/nemovox/issues/155) (slices **O1–O4**, parent roadmap [#153](https://github.com/fvanevski/nemovox/issues/153)) on branch `issue/155-o` (PR #160).

All three episodes were run through the normal `generate-subtitles` CLI with `--series-glossary off`, `--formats srt,ass`, local owned model resources, and retained first-pass ASR recording contracts so source recovery, translation, bounded visual addressee checks, contextual English review, and subtitle rendering were exercised end-to-end with verified GPU release (`device_free_delta_mib=0`, port `18082` free).

## Cohort & Summary Metrics

| Episode | Captions | Utterances | Track nominations | Track admitted (same-reading / audio) | Recovery windows | Outside-story windows | Recovery decisions | Unrecovered captioned lines | Visual addressee (checked / admitted / failed / wall s) | Review (reviewed / changed) | Total wall s |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| Audit episode | Burned-in (zh) | 283 | 112 | **23** (20 / 3) | 108 | **0** | 1 (`uncovered_speech`) | 17 | 12 / 1 / 0 / 59.3 s | 284 / 259 | 2,865.7 |
| Unseen captioned | Embedded (zh) | 162 | 16 | **9** (7 / 2) | 18 | **0** | 0 | 5 | 7 / 1 / 0 / 30.1 s | 162 / 143 | 1,260.8 |
| Unseen uncaptioned | None | 81 | — | — | 12 | **0** | 2 (1 split, 1 withheld) | 0 | 0 / 0 / 0 / 0.0 s (`skipped_no_candidates`) | 81 / 69 | 577.0 |

## Slice-by-Slice Verification

### O1 & O2 — Independent Audio Adjudication
- **Audit episode:** `23` source-track corrections admitted (`20` `same_reading_orthography` + `3` `independent_acoustic_agreement`, up from `10` in N5), including recovering a 6-character missed clause via independent acoustic agreement.
- **Unseen captioned:** `9/16` nominations admitted (`7` `same_reading_orthography` + `2` `independent_acoustic_agreement`), `0` wrong admissions.
- **Unseen uncaptioned:** zero track overhead (`source_track=None`).
- **Budget & runtime observation:** On both captioned episodes, the existing `track` recovery windows already filled `len(windows) >= policy.MAX_WINDOWS (12)` (108 windows on the audit episode, 18 on the unseen captioned episode), so `remaining_budget = max(0, policy.MAX_WINDOWS - len(windows))` evaluated to `0` and independent Whisper verdicts came through the existing `track` windows rather than the overflow `audio_adjudication` pass. Running CPU Whisper + MOSS across 108 windows also accounted for most of the audit episode's `2,865.7 s` wall time (GPU-accelerated Whisper and runtime optimization are tracked in [#159](https://github.com/fvanevski/nemovox/issues/159)).

### O3 — Recovery Windows for Missing Dialogue
- **Outside-story demotion:** `0` recovery windows spent on ads or credits across all three episodes.
- **Unrecovered captioned lines:** explicitly tracked in `source_recovery.unrecovered_captioned_lines` (`17` on audit episode, `5` on unseen captioned episode, `0` on unseen uncaptioned episode) without fabricating acoustic evidence.
- **Uncaptioned baseline preserved:** `12` recovery windows (`1` overlap, `9` gap, `4` timing) and `2` recovery decisions (`1` split, `1` unsupported native event withheld) on the unseen uncaptioned episode.

### O4 — Bounded Visual Addressee Check
- **Triggered, abstention-safe behavior confirmed live:**
  - Audit episode: `12` candidates checked in `59.3 s` (reusing the open Qwen4 review session), `1` admitted (`female`), `11` safely abstained, `0` failures, `0` wrong overrides. Previously failing E4 referent/addressee lines rendered accurately.
  - Unseen captioned episode: `7` candidates checked in `30.1 s`, `1` admitted (`female`, exact), `6` safely abstained, `0` failures, `0` wrong overrides.
  - Unseen uncaptioned episode: `skipped_no_candidates` (`0.0 s`, `0` tokens).

## Verification & Test Suites
- `.venv` full non-GPU suite: `1,943 passed`
- `.venv-studio` Studio + O4 suite: `110 passed`
- `git diff --check main...HEAD`: clean
- GPU release verified after every live run (`port 18082 free`, zero residual compute processes).

## Qualification Disposition
**QUALIFIED** for PR #160 review/merge readiness (pending explicit operator confirmation for merge, deployment, and closing #155).

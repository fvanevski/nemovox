# Issue #188 A3 — Qualification results

[Issue #188](https://github.com/fvanevski/nemovox/issues/188) · [A1 decision table and fixtures](ISSUE_188_A1_BURNED_CAPTION_ADMISSION.md)

**Local engineering checks passed. Retained-episode recovery was partial.** The prompt and guarded admission added three delivered same-reading corrections in the retained comparison. The 4.2-second cue reached acoustic investigation and remained unresolved. The candidate is local. Independent review, hosted CI, and deployment are pending.

## Frozen controls and identity

- Baseline `ef514b0254e572d8f9e6abc25dd83c8c3767dcbc`. The tested local source and test patch has SHA-256 `42521b37cf375bbd5b7951c4201c4ef089c185c394a7fa7e0d3b91424b4b2fed`. Both interpreters resolved package and `scripts.*` imports in an isolated checkout with that patch applied.
- The live visual comparison fixed four contact sheets, row IDs and order within each sheet, languages, schema, token bounds, decoding settings and the owned Qwen4 native Messages resource. Eight physical calls compared the baseline and refined prompts. The frozen protocol SHA-256 is `6253201a480a7d098f041ef4a003526361fdff2b2a29c083ac8a34455ab383e5`. The novel synthetic reference SHA-256 is `eae9ecb045b61c7c9174a63846bf3fed0a31f45d44bbf3577fd967875840a8be`.
- The retained comparison fixed the original 21 exposed VLM readings, the authenticated adopted recording and activity, and the existing source-recovery model roles and resource limits. Both arms used the exact retained native recording and reused bound activity. The intervention changed deterministic caption admission. The spliced native contract was reconstructed from the authenticated canonical ledger and verified against both the recognition plan and baseline alignment digests. The retained protocol SHA-256 is `2495a9e5d3690b447cf2d6b77356cb229eb830787cf631a7b44cc6497a927106`.

## Prompt and negative controls

| Measurement on 16 separately authored synthetic rows | Control | Candidate |
| --- | ---: | ---: |
| Spoken captions admitted | 5/8 | 8/8 |
| Exact literals on spoken captions | 8/8 | 8/8 |
| False promotions on explicit credit, URL, platform and lyric rows | 0/8 | 0/8 |

One editing credit classified as `other` initially entered the acoustic-candidate queue. Added explicit editing and recording attribution labels with regression coverage for both model labels, then replayed the same terminal candidate responses through the revised exclusion. All eight synthetic negatives were excluded. The prompt and its request inputs stayed fixed for this deterministic refinement.

On the exposed retained sheets, the control returned 12 of 21 rows and the candidate returned 21 of 21. The returned rows included 11 and 16 `dialogue` labels respectively. The second control sheet omitted nine rows despite returning a terminal response. The missing decisions cannot establish a paired classification improvement. The exposed observations do not establish natural-corpus accuracy.

Eight visual attempts completed with one verified physical request each. Total session time was 18.28 seconds, including start and release. The owned worker reported successful release and restored GPU capacity. The final local Studio health check returned HTTP 200 with the same service PID, and the dedicated model port and selected-unit journal were clear.

## Retained native recovery and source delivery

| Measurement | Control | Candidate |
| --- | ---: | ---: |
| Source-recovery wall time | 97.95 s | 93.00 s |
| Acoustic windows, total | 39 | 47 |
| Shared windows | 1/12 | 9/12 |
| Fresh follow-up adjudications | 10 | 8 |
| Adjudications deferred specifically by budget | 0 | 2 |
| Source-track text corrections | 24 | 27 |
| Selected events after normal withholding | 275 | 275 |
| Render conflict entries | 16 | 16 |

The candidate produced three additional same-reading orthography decisions and carried them through source-language SRT and ASS rendering. The selected event inventory, speaker labels and effective event bounds matched the control. The candidate excluded 15 previously reader-admitted whole-card rows. The control's alignment already excluded those rows as cards. The retained render verifies source delivery. English translation and review were outside this comparison.

Nine pending-caption investigations were scheduled and three were screened out by absent speech support or ambiguous native ownership. Zero investigated candidates gained sufficient acoustic evidence for promotion. The 4.2-second cue had 3.33 seconds of bound speech activity and received a crop. The two in-span MOSS segments and one independent segment each disagreed with the visible literal, even after joining the MOSS segments. The cue remained unresolved and no source cue appeared at that interval. This localizes the remaining gap to lexical evidence, rather than the original visual veto or a scheduling failure. A retry or a lower word-match standard lacks support from these observations.

The extra shared windows reduced the available follow-up allocation. Of the two displaced baseline verdicts, one supported recognition and one was undecided. Neither had produced a changed source line in the control. Wall time from one run per arm, with different mixtures of crop work and follow-up calls, does not estimate a general speedup.

## Disposition

- **PASS — local engineering.** 2,117 CPU tests and 113 Studio tests passed from the isolated candidate, including reader and probe controls, wrong geometry/language/timing, repeat conflicts, unresolved-attempt resume, song and owner ambiguity, acoustic gap recovery and source delivery. `git diff --check` passed. The CPU suite emitted an existing Starlette deprecation warning.
- **Supported in scope — refined prompt, explicit non-dialogue filtering and early corroboration.** The novel synthetic controls showed zero false promotions and additional dialogue admissions. The exposed episode demonstrated additional delivered same-reading corrections. The evidence covers the tested forms and bounds.
- **PARTIAL — late acoustic promotion and default-quality qualification.** The live route reached the chant and enforced positive acoustic support. It produced no late promotions on this episode and displaced two baseline follow-up adjudications. Broader natural-media false-promotion and cost qualification remain open. Preserve the deployed control pending stronger evidence for the late-investigation routing and the separate shipment gates.

Private protocol inputs, model receipts, comparison scripts and source previews are retained under `outputs/eval/issue188-a3.DxjCtHNP/`. The sanitized retained-score JSON has SHA-256 `3fc2b74832b78a9a4e01920314fec86a3b8dfa78fd089358e446553fb5b61cd4`.

## Follow-up proposal for the acoustic budget

**Use existing acoustic observations for late caption checks in the broader qualification candidate.** Schedule ordinary recovery and follow-up adjudication first. Reuse a terminal crop that already covers the candidate interval and the required native owner. Apply the existing evidence requirements for each route. A divergent owned reading requires cue-specific independent lexical support. A missed line still needs the applicable paired acoustic evidence and timing and ownership checks. Record the cue ID, evidence or deferral reason, and crop binding. No suitable crop means the cue remains unresolved. This proposal leaves prompt refinement and early corroborated admission in place.

The existing shared cap is 12 windows and 180 seconds of cropped PCM. Follow-up adjudication gets the greater of eight or the remaining shared window count. The candidate moved shared use from 1 to 9, cutting the follow-up allowance from 11 to 8. Nine pending checks yielded zero late admissions. Two ordinary follow-ups were deferred. One had supported the native recognition and one was undecided in the control. Neither changed a retained subtitle. This shows budget contention on the exposed episode. It establishes neither net semantic harm nor the marginal benefit of new pending-caption crops. The measured wall times came from different workloads and cannot justify a higher allowance.

A replay of the saved window bounds found that one of the nine scheduled candidate checks fit an ordinary control crop. None matched both the owner and coverage of a control follow-up crop. This estimates reuse opportunity on the exposed episode. The single eligible interval still needs positive lexical evidence.

Freeze an early-admission-only control against the existing-crop treatment on independently annotated natural media. Hold ordinary windows, follow-up eligibility and ordering, source/caption inputs, and resource identities fixed. Compare correctly delivered gains, false promotions, consequential losses, abstentions, additional model calls, and wall time. Require zero new ordinary deferrals attributable to late caption checks and zero false promotions on the frozen negative controls. A placement change or a model response without a delivered improvement is insufficient evidence of benefit.

A separate research arm can ask whether *new* targeted crops help when there is measured capacity. Run it after ordinary follow-up allocation is fixed. Propose a maximum of two new crops per recording and spend only `max(0, 12 − ordinary shared windows − ordinary fresh follow-ups)` count slots, subject to the existing shared PCM and owned-resource limits. Count slots are an admission bound. Also measure both acoustic workers' wall time, model loads and resources against the matched control because the work per crop differs. This would have admitted at most one new crop by count on the retained episode before applying any other limit. The cap is a prospective experimental control, with no change to the ordinary dedicated floor. Keep this arm out of default operation until it demonstrates additional material recovery over reuse alone within the protected limits.

## Follow-up on the job handoff

The [CLI regression](../tests/test_source_recovery_telemetry.py) starts at the post-ASR native recording used by Studio's local-media route. It runs the actual caption admission, acoustic recovery, source-track projection, specialist translation, review and renderer. Model transport and media sampling use deterministic fixtures. The test checks that an independently corroborated caption reaches proposal and comparison with the effective alignment digest and cue ID, while an investigated but unsupported caption stays out of review and preserves the native line. It checks the selected English in both SRT and ASS. Resume reuses both acoustic crop caches, does no additional caption, MT or review generation, and delivers byte-identical subtitles. Offline rerender also delivers the same bytes without generation. The post-follow-up suites passed 2,118 CPU and 113 Studio tests. This is engineering verification of the shared job path. Live natural-media English quality remains a separate measurement.

## Reuse-only late checks, broader natural-media qualification, and independent review

- **Candidate identity:** Base `ef514b0254e572d8f9e6abc25dd83c8c3767dcbc` (`main`). Final source/test patch `outputs/eval/issue188-natural.HZsb3RmW/review-v4.patch`, SHA-256 `fd3f4c943640cb031e4da7c16584f196a97414d29f84d53affd6c83cd3beaf02` (12 files, `+1073/-60`; `audio_adjudication.py` unchanged vs `main`).
- **Reuse-only budget implementation:** Late pending burned-caption checks (`burned_caption_check`) attach strictly to already-scheduled ordinary recovery crops in `source_recovery.windows()`. They add zero new crops, never mutate ordinary window bounds or follow-up adjudication budgets, block duplicate challenger/interval allocation and singing support, preserve ordinary partially-admitted `review_advisories()` via `ordinary_alignment_sha256`, and only publish late gap cues that actually yield a recovered occurrence.
- **Natural-media visual qualification (`outputs/eval/issue188-natural.HZsb3RmW/`):**
  - Initial candidate prompt (`review-v3.patch`) confirmed `unseen-2d-outlined` (`42` admitted, `33/44` exact timed positives, `0` negative promotions), `bilingual-mixed` (`43` admitted, `29/38` exact timed positives, `0/1` negative promotions), and `neg-wrong-lang` (`absent`, `wrong_language_captions`, `0` admissions), but failed band confirmation on `unseen-letterbox` (`1/4` dialogue votes vs `2` required, `0/50` admitted).
  - Paired single-sheet baseline prompt control (`letterbox_control.py`) proved a prompt regression: on the exact same 4-crop `unseen-letterbox` probe sheet, the baseline prompt returned `4/4` `dialogue` votes vs `1/4` for the initial candidate prompt (which had replaced `"formatted and worded like a dialogue subtitle"` and added `"or song lyrics"` to the `other` clause).
  - Refining `SHEET_PROMPT` to preserve `"text formatted and worded like a dialogue subtitle (including subtitle-formatted move names, introductions, slogans, and chants)"` with explicit non-dialogue examples (`credits, URLs, platform banners, or signs`, relying on deterministic `non_dialogue_literal()` for `♪`/`♫` and bound singing activity for unmarked lyrics) restored `unseen-letterbox` probe confirmation to **`4/4` dialogue votes** and end-to-end visual qualification (`unseen-letterbox-v2/`) to **`47` admitted cues (`40/50` exact timed positives, `0` negative promotions, `57/57` readings admitted)**, while holding **`6/8` spoken admissions and `0/8` negative false promotions** on the frozen 16-row synthetic prompt control (`revised-prompt-verify-v2/`).
- **Paired natural-media audio qualification (`qualify_audio.py`, `early` vs `reuse` arms):**
  - `unseen-2d-outlined`: identical ordinary windows (`22` track, `0` shared), identical adjudication allocation (`5` fresh follow-ups, `0` deferred), identical `35` decisions, and byte-identical `.ass`/`.srt` outputs; `reuse` produced `0` late promotions (`43` deferred: `19` ambiguous owner, `15` song boundary, `9` no covering crop).
  - `unseen-letterbox`: identical ordinary windows (`71` track, `8` shared), identical adjudication allocation (`8` fresh follow-ups, `32` deferred), identical `16` decisions, and byte-identical `.ass`/`.srt` outputs; `reuse` produced `0` late promotions (`23` deferred, `1` unresolved `c00145`).
  - Zero extra physical crops and zero new ordinary deferrals were attributable to pending caption checks.
- **Verification and independent review:**
  - **Independent code review (`review-v4.patch`):** **`PASS`** (all 4 findings from `review-v3.patch` verified resolved, 0 Critical/Important/Minor defects remaining).
  - **Full suites (`review-v4.patch`):** `.venv` CPU **`2,125 passed`** (1 existing Starlette deprecation warning), `.venv-studio` **`113 passed`**, `git diff --check` clean.
  - **Shipment status:** Ready for branch/PR creation, hosted CI, and host deployment upon operator authorization.

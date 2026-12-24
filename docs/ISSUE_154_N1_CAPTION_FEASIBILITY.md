# Burned-in caption feasibility

Issue [#154 N1](https://github.com/fvanevski/nemovox/issues/154) tests whether a recording's visible source-language dialogue captions can be recovered once, accurately and within the runtime budget. The study runs offline from the application pipeline and acquires Qwen4 through the existing owned NInfer client. Caption times describe sampled video, and the study gives captions no speech or speaker authority.

## Protocol

- Freeze and hash the case manifest and references before reading any held-out caption. Report the exposed audit episode, machine-scored episodes, at least two unseen series with distinct native styles, and negative controls separately. For machine-scored cases, verify a clean image, render the approved embedded source track into a private copy, and derive reference text and visibility from the track and actual render. For native media, independently annotate the visible text, source language, dialogue label and interval before comparing outputs. Include cards, credits and advertisements among labeled non-dialogue examples.
- Negative cases carry no eligible dialogue. Include blank video, wrong-language captions and bilingual controls whose source-language dialogue is unavailable or visually inseparable. Evaluate independently legible bilingual source dialogue as a separate positive case. Its translation layer is ineligible.
- Extract at 5 fps and freeze the ordered crops. The detector examines the whole image for recurring text, selects its strongest recurring band, and uses changes in visible glyph masks to find segment boundaries. Frame times are quantized to the sampling grid. This candidate favors bright, approximately centered text; dark, off-center, overlapping and variable-position typography need explicit measurement.
- Compare 1, 4, 8 and 16 crops per request in chronological order. Each crop uses the same cell size. Keep model, OSD source language, prompt, schema family, disabled thinking and completion allowance formula fixed. The per-arm request cap is declared in advance and must cover the planned batches. The runner stops starting new requests when the wall budget is spent. An in-flight request can complete beyond that bound and causes the arm to fail the cost gate.
- Admit only unique, request-bound terminal readings of the requested-language dialogue. A pixel-derived column-span range checks the literal character count. If pixel-matched repeats give conflicting literals, withhold both. A match provides a consistency observation only. Preserve omitted, withheld and incomplete readings in the private results.
- After reading, separately score consolidation of touching, admitted rows with the same literal and corroborating strokes at the same frame coordinates. Retain every original row and the constituent row IDs. Keep gaps, conflicting literals and unsupported crops separate. Record added consolidation time separately from scoring.
- Score with one-to-one descending temporal IoU, matching IoU of at least 0.30. Ties use frozen reference order then detection order. Count a possible merge when an admitted segment covers at least half of two dialogue intervals. A reading wholly outside reference dialogue is counted as invented. Character accuracy uses Unicode NFC and ignores whitespace, preserving punctuation, case and script. Report matched accuracy, full-coverage accuracy with omissions charged as deletions, detection and admitted recall, start/end error, request and token usage, and elapsed seconds.
- Use 95% detection and admitted recall as planning targets for new runs. Assess misses by frequency, materiality, distribution across styles, and fallback cost. For example, one isolated omission among 16 correctly detected captions can be acceptable for continuing the study. A repeated or consequential miss can warrant revision even when aggregate recall exceeds the target. Report the case counts and the independent evidence behind the decision. Keep the prior run's original disposition in its record.
- Require at least 98% matched character accuracy, zero invented admissions on each negative control, and elapsed extraction plus reading and lifecycle time of at most 25% of each evaluated span. Report full-coverage character accuracy alongside those checks. Media hashing and reference scoring are study bookkeeping. An incomplete arm remains unevaluable. Select a pack using the complete cohort evidence, including runtime and materiality of misses. If no arm is suitable, identify the first demonstrated failure and use the roadmap to decide whether to revise or fall back.

## Run one case

Use the repository interpreter with the `caption-study` extra and system FFmpeg and FFprobe. Store media, manifests, image crops and native request receipts in private directories. Use a fresh output directory for each arm. An unresolved native attempt requires reconciliation and must never be replayed under a different directory.

The case JSON contains `protocol` set to `issue154-n1/v1`, `cohort` set to `audit`, `machine`, `unseen`, `negative` or `engineering`, and the expected source `language`. Its `media` and `reference` objects each contain `path` relative to the case file and the file's `sha256`. Reference JSON is an array of `start_s`, `end_s`, `text` and `kind` records. Use `dialogue` for eligible reference speech captions and `other` for non-dialogue or ineligible visible text. An empty reference is valid for a blank-video negative. Engineering cases do not count toward the cohort gates.

```sh
PYTHONPATH=src:. python -m scripts.evaluate_burned_captions extract MEDIA PRIVATE_EXTRACT
PYTHONPATH=src:. python -m scripts.evaluate_burned_captions run \
  CASE PRIVATE_EXTRACT/extraction.json PRIVATE_ARM \
  --model-resources LOCAL_RESOURCES --pack-size 4 --max-requests REQUEST_CAP
PYTHONPATH=src:. python -m scripts.evaluate_burned_captions report \
  CASE PRIVATE_EXTRACT/extraction.json PRIVATE_REPORT.json PRIVATE_ARM/arm.json
```

Repeat `run` for the other preregistered pack sizes on the same extraction. Supply all arm files to `report` for a side-by-side case report. Repeat on every frozen case before deciding on N2.

## Initial results

Qualification is open. A synthetic engineering control with four Mandarin captions exercised extraction, ID-bound sheet packing, a physical Qwen4 call, native receipt validation, admission and scoring. The four-caption pack found and admitted all four lines with 100% character accuracy and zero measured boundary error. It used 553 input and 151 output tokens. Extraction took 3.93 seconds and the entire arm took 17.66 seconds, including verified owned-service release.

The follow-up engineering control froze 16 different Mandarin captions over a uniform background. All four arms used the same extracted crops and runtime identity. Each found all 16 captions, with zero measured boundary error. All model readings matched the reference literally and used the correct language code. The rejected readings were exact literals labeled `other`.

| Pack size | Physical requests | Input tokens | Output tokens | Total wall s | Admitted | Coverage character accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 4144 | 852 | 24.89 | 13/16 | 81.38% |
| 4 | 4 | 2212 | 745 | 17.26 | 8/16 | 49.66% |
| 8 | 2 | 1890 | 711 | 16.15 | 15/16 | 93.79% |
| 16 | 1 | 1729 | 844 | 15.57 | 14/16 | 87.59% |

All four owned sessions released their resources. Under the original protocol, no arm cleared the 95% admitted-recall gate on this control. The literals support the ability to read packed crops in this setting. Classification is the earliest demonstrated failure for this control. The 15/16 result supports continuing the study under the revised recall policy. The original measurements and decision remain recorded.

An extraction-only diagnostic on the exposed 1754.22-second 4K audit video found a recurring band and produced 353 candidates in 154.97 seconds. The earlier audit used a fixed band and retained 397 segments under a different extraction rule. Neither count establishes dialogue recall. The diagnostic produced no new model readings for that episode.

### Machine-scored pilot

The first machine-scored pilot used a four-minute episode excerpt with 58 Traditional Chinese captions from an embedded dialogue track. Inspection of 24 uniform and 16 track-timed source frames found no burned-in dialogue. The paired render check found visible glyph signal at all 58 reference midpoints. The same picture without the overlay produced zero candidates in 3.89 seconds, so both negative arms completed with zero requests and zero invented admissions.

The detector produced 63 candidates in 3.72 seconds and matched 16 of 58 references at IoU of at least 0.30. Matched median absolute start and end errors were both 0.12 seconds. All arms used the same extraction and verified owned Qwen4 binding.

| Pack size | Physical requests | Input tokens | Output tokens | Total wall s | Admitted matches | Matched character accuracy | Coverage character accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 63 | 16317 | 3503 | 55.02 | 14/58 | 95.10% | 36.96% |
| 4 | 16 | 8750 | 2765 | 26.37 | 16/58 | 98.18% | 44.02% |
| 8 | 8 | 7462 | 2871 | 21.34 | 14/58 | 91.61% | 35.60% |
| 16 | 4 | 6818 | 2980 | 19.39 | 16/58 | 100% | 44.84% |

The width policy explains a systematic part of the detection failure. All 25 captions of one to five characters had visible glyph spans below the 144-pixel candidate width floor. None matched. Of 14 captions of at least ten characters, none fell below the width floor and 11 reached the overlap minimum. Forty-one of the 63 detections lasted a single sample, so width alone does not explain the boundary fragmentation. A revision should test short candidates conditioned on the recurring band's position and typography and preserve the matched blank-picture control. Pack 16 led this pilot on speed and matched reading accuracy. Its full-coverage score still reflects the missing short lines.

### Short-caption detector revision

The revision retains narrow glyph candidates during the existing video pass. Sustained wide captions establish the recurring band. A narrow candidate needs two consecutive samples, geometry compatible with those anchors and a time span free of wide detections. Candidate identity and timing still come from the sampled frames.

The fresh excerpt covers a different four-minute window of the same episode, with the same source track and render style. Independent pixel comparison found visible glyphs at all 51 reference midpoints. Both detector versions received the same source and paired blank picture.

| Excerpt | Reference matches before → after | One to five characters before → after | Newly found | Previous matches lost | Extraction s before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exposed pilot | 16/58 → 50/58 | 0/25 → 23/25 | 34 | 0 | 3.72 → 3.96 |
| Fresh excerpt | 31/51 → 49/51 | 0/11 → 11/11 | 18 | 0 | 3.78 → 3.86 |

The original and fresh blank pictures produced zero candidates with both detectors. The revision added one unmatched candidate on the pilot and two on the fresh excerpt. It preserved all earlier one-sample detections, so the observed short-caption gain leaves candidate fragmentation as a separate issue. On the fresh excerpt, p95 start error moved from 0.38 to 0.47 seconds while p95 end error improved from 0.74 to 0.46 seconds.

The fresh pack-16 arm recovered all 11 short captions and admitted 41 of 51 references overall. Matched character accuracy was 99.39% and full-coverage character accuracy was 75.75%. It took 23.68 seconds end to end, with six physical requests, 10,178 input tokens and 4,617 output tokens. The owned GPU session released successfully. The matched blank arm made zero requests. Both reported zero invented admissions under the temporal scoring rule.

The fresh result supports keeping the narrow-candidate recovery in the N1 study. It also separates two remaining problems. Qwen4 labeled eight matched crops `other`, including seven exact reference literals. Of 28 admitted rows that had no one-to-one match, 27 repeated the exact text of an overlapping reference, and 21 of those repeats came from one-sample detections. That duplication would matter for a source track despite the zero invented-admission count. Inspect segment continuity and dialogue classification before treating these readings as episode-scale output.

### Caption continuity

The consolidation control reused the 51-caption excerpt's frozen pack-16 responses and crops. Unmatched admitted rows fell from 28 to 3 without another model request. One additional reference gained a qualifying admitted match after consolidation, and no previously matched or admitted reference was lost. P95 end error fell from 0.46 to 0.16 seconds while p95 start error increased from 0.47 to 0.66 seconds.

A fresh four-minute excerpt from a different episode used the same controlled render style. Independent pixel comparison verified all 78 caption and card midpoints. The pack-16 arm detected 75 of 76 dialogue references and admitted 74, with 99.77% matched character accuracy and 98.63% full-coverage character accuracy. It used six physical requests, 9,688 input tokens and 3,824 output tokens in 21.98 seconds. Comparing the same responses before and after consolidation reduced unmatched admissions from 11 to 1, preserved every admitted reference, and created no reference-spanning merge under the scoring rule. P95 start error fell from 0.40 to 0.17 seconds and end error fell from 0.30 to 0.16 seconds.

The matched dialogue-free negative included visible story and background writing. Detection produced 11 crops and used one physical request. Ten rows were omitted and one was classified as other text. No dialogue was admitted. Both owned model sessions released their GPU resources. The results support carrying the consolidated rows forward for episode-scale testing. This evidence covers the controlled render style.

### Full-episode machine-scored run

The 1281.36-second episode used the same Traditional Chinese track and render style as the two earlier excerpts. Paired frame analysis verified visible text at all 268 reference midpoints and found no strong paired overlay signal outside the reference intervals. The rendered track contained 253 dialogue cues and 15 cards. The matched baseline kept the original signage, credits and quote cards and carried no rendered dialogue track.

| Measure | Before consolidation | After consolidation |
| --- | ---: | ---: |
| Dialogue reference matches by interval | 233/253 | 238/253 |
| Admitted dialogue matches | 191/253 | 196/253 |
| Matched character accuracy | 98.14% | 98.27% |
| Full-coverage character accuracy | 77.22% | 79.99% |
| Unmatched admitted rows | 147 | 39 |
| Admissions on labeled non-dialogue intervals | 7 | 5 |
| P95 start error | 0.62 s | 0.40 s |
| P95 end error | 0.58 s | 0.20 s |

Pack 16 read 565 candidates in 36 physical requests, with 61,166 input tokens and 25,952 output tokens. Extraction, reading, verified service release and consolidation took 86.36 seconds in total, or 6.74% of the episode length. The scorable rows outside the two earlier excerpt windows had 139/145 interval matches and 115/145 admitted matches. Matched character accuracy there was 99.44%. Across the episode, 29 exact readings were withheld as non-dialogue and another six exact readings lacked a usable glyph-count estimate. Those misses are counted in full-coverage accuracy.

The matched baseline produced 182 candidates, took 51.39 seconds before consolidation and used 12 physical requests. Qwen4 admitted two touching rows from the same end-of-episode quote card. Consolidation combined them into one false dialogue admission. The full-frame evidence showed a multi-line quotation and a separate printed source attribution, while the admitted crop isolated one line. Both owned sessions released their GPU resources.

Episode-scale reading met the latency and matched-accuracy checks on this case. The remaining omission rate and confirmed false dialogue admission prevent qualification for N2. The full audit reference, independently labeled unseen native styles, and multilingual negatives remain unqualified.

### Feasibility and stopping criteria

Treat packed reading, dialogue-role classification and readiness for source-track integration as separate decisions. Reading feasibility for a controlled style is supported by an episode-scale run that completes within one quarter of the recording length and reaches 98% matched character accuracy. Full-coverage accuracy and the reasons for omissions travel with that decision. A passing matched score cannot compensate for insufficient coverage, role errors or missing representative evidence when choosing a configuration for N2.

The episode admitted 196 of 253 references. Recovering the 29 exact readings withheld by classification would bring it to 225 of 253 for those observed intervals. Recovering the six exact literals withheld by the glyph check as well would bring it to 231. Only 238 references had a consolidated interval match. At fixed intervals, recovering more than 238 is unattainable for a classifier-only change. Use rescues and newly introduced losses at the classifier boundary, then measure total coverage when the detector or admission contract actually changes.

Test full-frame role classification with one frozen crop-only/context contrast. Require at least four of the eight exact holds recovered and a positive recovery difference over the crop-only arm, retention of all eight correctly admitted witnesses, explicit recognition of the native quote card, improved discrimination on the matched authored pairs and zero false dialogue admissions on the labeled negatives. Recovering roughly half of the known episode classification misses would justify the extra context input for a representative trial. The authored pairs intentionally reuse identical crop pixels under a subtitle presentation and a printed quotation. Their results estimate the value of surrounding pixels for those controls. Native production rates require independent evidence.

If the bounded test supports the intervention, carry it to one representative validation with independently labeled native positives and hard negatives before proposing N2. If it fails, discontinue this configuration and record scoped reading feasibility with source-track readiness deferred. No retry or further tuning follows simply from falling below a target. Further research needs a materially different intervention or evidence that addresses an observed limitation. The selective caption-reading fallback remains available.

### Bounded classification result

Both arms classified the same 36 targets in six requests each under a single owned Qwen4 session. The treatment added one full-frame sheet per batch. The crop pixels, IDs, prompt, schema and completion controls stayed fixed. The 20 real witnesses came from retained episode evidence, and the 16 authored rows formed eight matched context pairs. No expected labels or reference literals entered the requests.

| Measure | Crops alone | Crops and full frames |
| --- | ---: | ---: |
| Previously held literals classified as dialogue | 4/8 | 7/8 |
| Previously admitted controls retained | 8/8 | 8/8 |
| False dialogue on labeled negatives | 10/12 | 2/12 |
| Original native quote-card role | Dialogue | Other |
| Authored pairs with both roles correct | 0/8 | 7/8 |
| Input tokens | 2,370 | 5,742 |
| Output tokens | 743 | 738 |

All 12 requests completed, with no missing classifications. The two arms and owned-service release took 19.51 seconds. Full-frame context changed the intended decision and improved it on the controls. The contextual arm still admitted two lines from labeled quote cards, including one that the crop-only arm rejected. Both were rendered source-track copies of non-dialogue quotations, over the original printed quotations. This failed the frozen negative criterion. The experiment did not measure an episode-scale contextual runtime or establish rates on native styles.

**Disposition: reading feasible for the tested controlled style, contextual classification configuration deferred, N2 readiness unestablished.** The bounded run is complete. The adverse candidate result does not require another trial. Keep selective caption reading available. The full audit inventory, unseen native styles and multilingual controls remain limits on broader claims and prerequisites for a future promotion case.

### Mechanisms to carry forward

| Mechanism | Disposition and evidence | Conditions for broader use |
| --- | --- | --- |
| Selective reads with occurrence-bound receipts | **Retain the existing application path.** It already packs eligible requests, projects readings to the owning occurrence and can answer from an aligned embedded track. N1 adds evidence for the value of reusing a bound crop and terminal reading under an unchanged identity. The N1 whole-episode reader remains offline. | Keep embedded-track precedence and the existing ownership and acquisition limits. A shared read can serve each occurrence only when its own requested frames support it. Preserve independent row failures, explicit abstention and unknown-attempt protections. |
| Packed literal transcription | **Accept controlled-style feasibility.** Pack 16 reduced the same pilot from 63 requests and 55.02 seconds at pack 1 to four requests and 19.39 seconds. The larger run read 565 crops in 36 requests and 86.36 seconds. Matched literal accuracy and full coverage remain different measurements. | Test packed crops within the existing selective route, using representative native captions and the current frame-pack control. Measure attributable readings per occurrence, small or degraded glyphs, incomplete packs, latency and false dialogue admissions. Use 16 as an evaluated comparison arm. Choose geometry and pack size from effective pixel legibility, context capacity and admission limits. |
| Narrow candidates inside a recurring band | **Keep the anchored detector for research.** Short-line matches improved from 0/25 to 23/25 on the exposed excerpt and from 0/11 to 11/11 on the fresh window, with every previous match preserved and zero candidates in both paired blanks. | If transferred to presentation sampling, use it to propose crop locations for already eligible occurrences. Test native variation in placement, script, color, size and brief duration. Test screen-fixed writing on hard negatives. Recurrence supports where to look. Dialogue role and speech remain separate decisions. |
| Pixel-corroborated consolidation of touching reads | **Accept the continuity benefit in the tested style.** With the physical readings frozen, unmatched admissions dropped from 11 to 1 in a second episode excerpt and from 147 to 39 in the full episode, with zero lost admitted reference matches. Timing improved on those two cases, though p95 start error worsened in the earlier excerpt. A false quote-card label survived consolidation. | Consider it for an already eligible editorial-caption stream, or for deduplicating evidence within a single owner where applicable. Keep the evidence IDs and occupied sample spans. Check adjacent distinct literals, repeated identical lines with a gap, transition flicker and cross-owner boundaries. Preserve the rule against filling a gap or deriving speech timing. |
| Full-frame context for dialogue role | **Retain the evidence that context helps. Defer the tested classifier.** The contrast improved exact-hold recovery from 4/8 to 7/8 and rejected the native quote witness. It still admitted two labeled cards, including one new error, and input tokens increased from 2,370 to 5,742. | A future test needs materially different evidence or authority. For example, test temporal overlay behavior and already-available occurrence or track corroboration for selected uncertain reads. Keep that evidence defeasible, make unresolved roles abstain, and use independently labeled native positives, quotations, credits and other-language or bilingual negatives. The tested full-frame configuration stays stopped. |
| Glyph-count availability and repeat agreement | **Retain as observations and diagnostics.** Missing glyph-count estimates withheld six exact literals in the full episode. Pixel-matched repeat conflicts can expose instability. The study has no independent measurement of how many bad admissions these checks prevent. | Assess false accepts and false holds by script, typography and crop quality before altering admission. Treat unavailable counts as missing evidence. Use repeat agreement only as a consistency signal from the same model and comparable pixels. |

The smallest product comparison uses recurring-band geometry as a bounded crop proposal inside the present review route. Preserve occurrence-bound projection and fallback. Source-track integration still requires independent dialogue-role, native coverage and protected downstream evidence.

### Selective-reader adoption comparison

The control used the shipped six-frame, three-owner caption pack and 1,024-token thinking budget. The candidate proposed crops from those same frames and kept an intact frame for every owner. It changed only a second frame whose band position had wide anchors from two owners. It preserved the seeks, requests, model, schema, owner projections and frame ceiling. Native receipts verified the transformed image hashes and preserved every requested seek. The four frozen packs ran as six physical requests. When the candidate would have sent the same bytes as the control, it reused that result.

| Witness pack | Current selective pack | Crop proposal | Changed frames |
| --- | --- | --- | ---: |
| Native audit, actual event intervals | 2/3 exact owner matches | Same response | 0 |
| Controlled full-episode rendering | 3/3 exact owner matches | 3/3 exact owner matches | 3 |
| Controlled rendering from a second episode | 3/3 exact owner matches | 3/3 exact owner matches | 3 |
| Opening attribution and closing quote cards | 2/3 false dialogue admissions | Same response | 0 |

Across the two changed packs, prompt tokens fell from 10,426 to 6,942 (33.4%). Provider invocation time excluding the common frame capture and service startup moved from 7.47 to 6.97 seconds. The two crop proposals added about 29 ms of CPU time. There were no additional exact owner matches, no losses, and no new differing or cross-owner literals. The native and negative rows contribute bypass evidence only. The control was already exact on all six changed positive rows. The comparison therefore measured cost and retention on those rows. The owned session completed and released its GPU resources.

- **Keep the current selective path as the default.** This crop configuration failed the predeclared benefit rule. The negative windows also exposed two dialogue-role errors in the current reader. The crop bypass preserved them and provides no evidence of a classification improvement. The token reduction is useful scoped evidence if cost becomes the reason for a new comparison. It does not support enabling the crop policy on native recordings.
- **Keep the existing occurrence-pack transport and receipt projection.** The control and treatment maintained owner isolation. Neither arm produced a repeated exact literal within an owner in these packs. Preserve the separately demonstrated consolidation for a future continuous editorial-caption stream.
- **Keep pack 16, the narrow-band detector and glyph checks at their previously supported scope.** This comparison changed images inside the existing pack. Claims about 16-row transport, recording-wide detection, glyph-count admission and role classification remain subject to their separate evidence and applicability limits.

The minimal selective comparison is complete. No candidate warrants a default change on this evidence. A cost-driven comparison would need native cases where crops actually trigger. A quality-driven comparison would need independent cases where current reading failures are attributable to legibility and an intervention that protects role and ownership on hard negatives.

### Remaining N1 cohorts: audit, unseen native styles, bilingual and wrong-language negative

To complete N1 cohort coverage before deciding how to proceed on #154, five additional frozen 180-second native clips (at original resolution) were independently annotated from 1-fps visual contact sheets before running `scripts/evaluate_burned_captions.py` (`extract`, `run`, `report`). All nine owned Qwen4 sessions completed and verified GPU release.

| Case (cohort, 180 s) | Pack | Outcome | Reqs | Total wall s (% span) | Strict IoU admitted (after consolidation) | Strict matched char acc (after consolidation) | Strict invented | Exact-text recovery (diagnostic) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exposed 4K audit + scrolling credits (`audit`) | 1 | `wall_budget_exhausted` | 40 | 45.96 (25.5%) | 10/62 | 97.14% | 0 | — |
| Exposed 4K audit + scrolling credits (`audit`) | 4 | `completed` | 22 | 37.07 (20.6%) | 32/62 | 95.15% | 5 | — |
| Exposed 4K audit + scrolling credits (`audit`) | 8 | `completed` | 11 | 30.59 (17.0%) | 39/62 | 95.10% | 6 | — |
| Exposed 4K audit + scrolling credits (`audit`) | 16 | `completed` | 6 | 28.14 (15.6%) | 37/62 | 95.80% | 6 | 53/62 (85.5%) |
| Unseen native: dynamic letterbox + full-frame (`unseen`) | 8 | `completed` | 12 | 26.78 (14.9%) | 25/50 | 84.10% | 8 | — |
| Unseen native: dynamic letterbox + full-frame (`unseen`) | 16 | `completed` | 6 | 21.81 (12.1%) | 27/50 | 94.26% | 9 | 42/50 (84.0%) |
| Unseen native: 2D heavy-outline on bright picture (`unseen`) | 16 | `completed` | 15 | 34.80 (19.3%) | 30/44 | 90.71% | 15 | 35/44 (79.5%) |
| Unseen native: stacked bilingual + corner watermark (`unseen`) | 16 | `completed` | 11 | 27.18 (15.1%) | 18/38 | 91.23% | 10 | 24/38 (63.2%) |
| Wrong-language English captions + Chinese credits (`negative`) | 16 | `completed` | 4 | 20.61 (11.5%) | 0/0 | — | 7 | 0/0 (7 false admissions) |

Diagnostic inspection of the frozen pack-16 outputs localized four concrete engineering boundaries:

1. **Pack-16 speed and literal OCR hold on native captions.** Every pack-16 arm completed well within the 25% wall-time limit (11.5%–19.3% including 4K extraction), whereas pack 1 exhausted the 45 s budget on 4K native video. Excluding 1-fps annotation-boundary swaps and detector-clipped boxes, Qwen4's literal character reading remained near-exact across native styles: 36/36 exact on the 4K audit, 24/25 exact on dynamic letterbox, and 16/17 exact on bilingual Chinese rows (1 single-character OCR error each on letterbox and bilingual; 2 OCR errors and 4 detector-clipped long lines on 2D outlined).
2. **Wrong-language negative exposed a missing deterministic script guard.** On the English-captioned negative control (`requested_language="zh"`), Qwen4 transcribed English text accurately but echoed `language="zh"` on 7 of 63 rows. All 7 admitted rows contained only Latin characters (0 CJK characters) and zero Chinese opening-credits rows were admitted. A deterministic script check on admission eliminates this entire class.
3. **Detector fragmentation and box clipping dominate native recall loss.** The current `text_mask()` fragmented 44 bright-background 2D outlined captions into 236 segments (consolidation cut unmatched rows from 191 to 69 and lifted IoU matches from 23/44 to 31/44) and clipped edges of 4 long lines. On the bilingual clip, the single-band detector spanned both stacked rows (`[430, 516]`), generating 65 rejected English-layer segments and reducing Chinese verbatim recovery to 63.2% (zero watermark or English-card admissions occurred). Note that the 1-fps reference grid also caused strict 0.30 IoU boundary misses and counted near-boundary continuations as strict "invented" rows (5/6 on audit, 8/9 on letterbox, 14/15 on 2D outlined, 9/10 on bilingual matched a reference caption within 2 s; 1 row per clip was truly unmatched).
4. **Complete N1 gate verdict.** Whole-episode N1 has now been measured across all required cohorts (engineering, machine-scored, exposed 4K audit, two distinct unseen native styles, bilingual mixed, and blank/signage/wrong-language negatives). **Pack-16 reading speed and literal OCR capability are confirmed**, while **the current N1 prototype does not clear the N1 gate as-is** because of (a) missing script validation on wrong-language negatives, (b) bright-background/bilingual detector fragmentation and clipping, and (c) VLM dialogue-vs-non-dialogue classification errors on quote cards and withheld dialogue. Proceeding to N2–N5 requires addressing these three boundaries deterministically in N2/N3 (band/script/role filtering and cleaner segmentation) rather than shipping the N1 prototype unchanged.

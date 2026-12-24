# Burned-in caption feasibility

Issue [#154 N1](https://github.com/fvanevski/nemovox/issues/154) tests whether a recording's visible source-language dialogue captions can be recovered once, accurately and within the runtime budget. The study runs offline from the application pipeline and acquires Qwen4 through the existing owned NInfer client. Caption times describe sampled video, and the study gives captions no speech or speaker authority.

## Protocol

- Freeze and hash the case manifest and references before reading any held-out caption. Report the exposed audit episode, machine-scored episodes, at least two unseen series with distinct native styles, and negative controls separately. For machine-scored cases, verify a clean image, render the approved embedded source track into a private copy, and derive reference text and visibility from the track and actual render. For native media, independently annotate the visible text, source language, dialogue label and interval before comparing outputs. Include cards, credits and advertisements among labeled non-dialogue examples.
- Negative cases carry no eligible dialogue. Include blank video, wrong-language captions and bilingual controls whose source-language dialogue is unavailable or visually inseparable. Evaluate independently legible bilingual source dialogue as a separate positive case. Its translation layer is ineligible.
- Extract at 5 fps and freeze the ordered crops. The detector examines the whole image for recurring text, selects its strongest recurring band, and uses changes in visible glyph masks to find segment boundaries. Frame times are quantized to the sampling grid. This candidate favors bright, approximately centered text; dark, off-center, overlapping and variable-position typography need explicit measurement.
- Compare 1, 4, 8 and 16 crops per request in chronological order. Each crop uses the same cell size. Keep model, OSD source language, prompt, schema family, disabled thinking and completion allowance formula fixed. The per-arm request cap is declared in advance and must cover the planned batches. The runner stops starting new requests when the wall budget is spent. An in-flight request can complete beyond that bound and causes the arm to fail the cost gate.
- Admit only unique, request-bound terminal readings of the requested-language dialogue. A pixel-derived column-span range checks the literal character count. If pixel-matched repeats give conflicting literals, withhold both. A match provides a consistency observation only. Preserve omitted, withheld and incomplete readings in the private results.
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

All four owned sessions released their resources. No arm cleared the 95% admitted-recall gate on this control. The literals support the ability to read packed crops in this setting. Classification is the earliest demonstrated failure. A candidate revision would give classification the surrounding visual context and recurrence observations that the crop discarded, while retaining positive caption identity and negative controls. Test that intervention on new, independently labeled cases. This result establishes neither a representative pack-speed ranking nor negative-control performance.

An extraction-only diagnostic on the exposed 1754.22-second 4K audit video found a recurring band and produced 353 candidates in 154.97 seconds. The earlier audit used a fixed band and retained 397 segments under a different extraction rule. Neither count establishes dialogue recall. The diagnostic produced no new model readings for that episode.

The audit reference is incomplete for whole-recording scoring. The machine-scored episodes, two independently labeled unseen styles, and representative negative cases also require a frozen manifest. No pack size has qualified for N2.

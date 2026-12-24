# Issue #154 N5 Qualification — Burned-in Captions as a Source Track

Qualification ran on candidate branch `issue/154-n1` (HEAD `c96fb1a`, baseline `main` `3961524`) using the ordinary `generate-subtitles` workflow with `--series-glossary off` and the owned Qwen4 / MOSS / specialist-MT lifecycle. All four episodes completed with zero review errors, zero CJK leaks in delivered English, and verified GPU release.

## Full-episode cohort summary

| Episode (duration) | N2 detection (probes) | N3 reader (reqs / admitted) | Source-track tier (agreement) | Hotwords spliced (events) | Review `track_literal` / visual | Source transcript `⟦track:⟧` alts | Review wall s | Total wall s |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |
| Audit 4K baseline (`3961524`, 29.2 min) | — | — | `absent` | 0 | 0 / 26 | 0 | 1,266.2 | 1,657.6 |
| Audit 4K candidate (29.2 min) | `present` (1) | `completed` (31 / 377) | `admitted` (0.6835) | 4 (24) | 10 / 18 | 84 | **975.2 (−23.0%)** | 2,769.4 |
| Unseen 1: dynamic letterbox + full-frame (27.9 min) | `present` (1) | `completed` (31 / 391) | `admitted` (0.7306) | 2 (5) | 18 / 25 | 107 | 1,174.8 | 3,301.5 |
| Unseen 2: 2D heavy-outline bright picture (18.4 min) | `present` (1) | `completed` (22 / 216) | `not_admitted` (0.5775) | 0 | 0 / 6 | 0 | 723.7 | 1,315.1 |
| Negative: wrong-language captions + source credits (34.9 min) | `absent` (`wrong_language_captions`, 1) | skipped (0 / 0) | `absent` | 0 | 0 / 26 | 0 | 1,019.6 | 1,556.5 |

## Audit episode comparison against retained baseline

Using the retained baseline's first-pass recording contract for an apples-to-apples comparison on the 29.2-minute 4K audit episode:

- **Source transcript accuracy (V2, V3):**
  - Four recurring proper-name substitutions were automatically discovered from burned-in captions and spliced across 24 events. Wrong-character counts in the source transcript dropped sharply across all four names (15→0, 2→0, 6→1, 4→1).
  - Alignment covered 228 events (118 identical, 15 format variant, 12 same-reading differences admitted, 84 lexical differences, 54 no track text). All 84 lexical disagreements remain visible as `⟦track: ...⟧` unresolved alternatives in `refined_source_transcript.txt` (0 in baseline).
  - Across the 32 baseline recognition-error lines, 11 were directly corrected in the source transcript and 21 carried explicit `⟦track: ...⟧` alternatives.
- **Delivered English (V1):**
  - Four of the eight baseline severe defects were resolved (including eliminating the CJK character leak in delivered English: `1 → 0`), along with six moderate defects on the 32 audited lines.
  - Four baseline severe lines remained in English despite three of them being aligned and surfaced as unresolved alternatives in the source transcript; resolving review reluctance to adopt contradictory editorial evidence is tracked separately in #155 (O1 independent audio) and #156 (P review safeguards).
- **Review speed and total time:**
  - `track_literal` answered 10 caption requests from the burned-in alignment record, reducing physical visual requests from 26 to 18 and cutting review wall time by **291.0 s (−23.0%: 1,266.2 s → 975.2 s)**.
  - Total wall time increased from 1,657.6 s to 2,769.4 s because of 4K 5-fps extraction, 31 packed reader requests, the hinted ASR pass, and source recovery.

## Unseen series and negative control findings

- **Unseen 1 (dynamic letterbox + full-frame):** N2 confirmed the recurring band in 1 probe, N3 read 391 cues cleanly across 31 batches (`0` failed, `0` unknown), N4 admitted the track (`agreement: 0.7306`, `aligned_events: 304`), spliced 2 recurring hotwords across 5 events, answered 18 review caption questions via `track_literal`, and surfaced 107 unresolved alternatives in the exported source transcript.
- **Unseen 2 (2D heavy-outline on bright picture):** N2 confirmed the band in 1 probe and N3 read 216 cues cleanly across 22 batches (`0` failed, `0` unknown). Because bright-background 2D text reduced cue coverage relative to 377 utterances, recording-wide agreement was `0.5775` — just below the existing `0.60` admission threshold. The admission gate safely rejected the incomplete track (`not_admitted`) and completed cleanly on the baseline path without altering output.
- **Negative control (wrong-language burned-in captions + source-language opening credits):** N2 detected the recurring black-bar band, spent 1 bounded probe request, deterministically rejected it as `wrong_language_captions` via the script check, skipped N3 entirely (`0` extraction/reading requests), and completed the 34.9-minute episode cleanly in 1,556.5 s (0.74x real time).

## Qualification disposition

All five slices (N1–N5) of #154 are implemented and verified:
- Embedded source tracks retain strict precedence; negative controls incur only bounded N2 detection cost (`0` N3 requests) and leave output unchanged.
- On 4K native and dynamic-letterbox native episodes, burned-in captions are admitted through the canonical source-track path, improving proper-name accuracy, surfacing unresolved alternatives in the source transcript, reducing physical review visual reads, and cutting review time by 23% on the audit episode.
- Bright-background 2D outlined captions remain safely guarded by the existing `0.60` agreement gate (`not_admitted` when coverage is incomplete).

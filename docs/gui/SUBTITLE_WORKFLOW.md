# Subtitle task configuration: behavior and host boundaries

## Processing sequence

1. MOSS records native dialogue events with observed segment boundaries and anonymous speaker labels. Select actual spoken language for new media.
2. Geometry assessment reports covered and uncovered intervals, untimed events and speaker-label distribution. Uncovered time is not proof of missing speech. Ordinary auto source quality also performs bounded recovery when original media and complete configured acoustic roles are available; otherwise geometry-only. Separate CLI assess-source activity mode remains non-destructive.
3. Hy-MT3 receives preserved source dialogue; one bounded PLaMo batch recovers eligible failed generation. Missing or invalid required worker results fail visibly.
4. Balanced contextual English review compares primary translations against source and nearby context, retaining original MT and consequential meaning. Owned NInfer native Messages enforces bounded thinking, native terminal accounting and durable unresolved-attempt protection. The #67 NInfer route is accepted and deployed within its scoped [engineering/strategic disposition](https://github.com/fvanevski/nemovox/issues/67#issuecomment-7523222263).
5. Render SRT/ASS with automatic measured ASS placement by default; no additional condensation pass.

No routine full-recording re-recognition, forced lexical alignment, or speaker stitching. Bounded conditional source recovery and adaptive review crops are distinct mechanisms. Independent speaker, timing or lexical evidence may be investigated for material defects without automatically modifying source events. Existing contracts are a downstream translation/render input; fresh recognition uses the new worker.

## Audio streams

The media picker does not invent four stream slots. For an authorized local
file or uploaded media, `POST /api/media/inspect` reads the actual streams
with FFprobe, returns **audio-only ordinal indices** and optional codec,
language, title, channels and sample-rate metadata, and the GUI offers only
these tracks. The backend revalidates the submitted audio index. A host
cannot inspect a remote URL source before it downloads; it uses the first
audio stream in that case and does not present guessed metadata. An already
transcribed `recording.contract.json` requires no audio-track choice.

No inspection endpoint can read arbitrary host files outside authorized media
roots. This is still a **local single-user** tool, not a public/LAN service.

## Glossaries

Two example files are packaged for known series:
`configs/glossaries/mcog_fr.yaml` (French) and
`configs/glossaries/a_will_eternal_zh.yaml` (Mandarin). These include
character names, canonical terminology, source-language variants and
background notes. They are optional **prompt hints**, not a new ASR model,
automatic identification of a selected episode, deterministic replacement
dictionary, or evidence that every possible homophone should be changed.

**No glossary** is the default for unrelated media. Selecting one previews
the full relevant entries and notes. The glossary provides optional contextual hints to the **English translation reviewer** and participates in its cache identity.

## Host requirements and limits

Configure MOSS and selected specialist local checkpoints and isolated worker interpreters as described in [model resources](../model-resources/CONFIGURATION.md). The default device is explicit cuda:0. The owned Qwen4 native Messages session supports contextual English review. Studio readiness is not proof of load success or quality. No implicit downloads, unrelated service eviction or automatic device downgrade. See [lifecycle](../model-resources/LIFECYCLE.md).

## English-to-English

Explicit English media or imported English recordings bypass MT and English translation review, preserving source text, IDs, speakers and timing. No MT or contextual review worker is required for that route. Optional glossaries remain independently discoverable; malformed entries do not disable valid entries.

## Automatic ASS presentation

Native libass measures rendered text, wrapping, outline and shadow at the presentation coordinate scale. Bounded grayscale samples from the explicitly supplied, admitted non-attached video stream estimate stable picture bars and bright-stroke caption candidates. Candidate regions are not confirmed captions, language identification or evidence of absence. A band counts as a candidate only when its bright pixels form short, text-like strokes (at most half of them in horizontal runs longer than 1/60 of the frame width), so filled drawings, highlights and long edges are not candidates. On a dark frame (lower frame median at most 24) dim strokes of at least 96 beside a near-black neighbour also count, so grey end cards and quotes are found; over a mid-tone picture they do not. Each targeted sample also observes the frame at the cue's onset, since a card can fade before the cue's midpoint. A candidate displaces cues only when it is confirmed (a caption read saw a caption within 1 s of the sample) held (seen in the onset frame and in that window's earliest frame at least 0.25 s before) or persistent (a matching band in another sample within 12 s, or in at least three uniform samples spread over more than two sampling intervals); a band seen once moves nothing. A dark or unsampled frame does not prove absence. A stable bar is preferred when the full measured block fits; otherwise available vertical space is used with a conservative lower reserve for unknown captions. Overlapping events retain fixed chronological positions; discretionary padding may be curtailed to fit, while real concurrency and selected English remain distinct from presentation constraints. Overflow and conflicts are reported. Only positively known scene boundaries can constrain scene padding. They are exactly the shot changes observed in the cue-onset windows (`known_scene_boundaries_s`, each with its window as provenance; admission rejects any other list), and one set feeds continuation grouping, connected redistribution, scene padding, schedule-aware dwell and lead-in. Padding stops at an observed cut; speech-timed spans and reading holds do not. `standard` and `raised_main` are explicit fixed overrides. Missing native libass is reported with a fixed raised fallback, not a successful measurement.

`presentation.observations.json` binds to source fingerprint, full content digest where available, and duration. It preserves sampled observations, requested seek times (not exact PTS), candidate regions and optional independently supported interval-bound caption-region evidence and scene boundaries. Managed review shares this inspection and may attach actual source-caption frame observations with receipt/frame digests. Positive or conflicting frame evidence defeats a contradictory absence interval, but isolated frame absence never frees the reserve or implies interval absence. The latter fields are intended for admitted evidence producers; this sampler does not manufacture confirmation. Offline `--re-render` reuses the retained document without opening media if none is supplied, and never rewrites selected English. Exact output reproducibility assumes the same font and libass environment. ASS positions and measured bounds are present in cue lineage. SRT remains independently scheduled.

Retained positively known scene boundaries constrain scheduling for SRT and manual ASS as well as automatic ASS. Only acquisition of new picture samples is specific to automatic ASS. Per-format lineage and counts refer to emitted formats; a hypothetical unrequested track is not an output.

For the complete supported control inventory, opt-in dependencies and fixed policies see [application architecture](../ARCHITECTURE.md). Accepted `main` includes [#67 NInfer](https://github.com/fvanevski/nemovox/issues/67#issuecomment-7523222263), [#70 Studio/delivery](https://github.com/fvanevski/nemovox/issues/70#issuecomment-7537042677) (retaining 18 CPS / 1.2 s defaults), [#73 default-off narrative/smoothing opt-ins](https://github.com/fvanevski/nemovox/issues/73#issuecomment-7573226888), [#76 resource consolidation](https://github.com/fvanevski/nemovox/issues/76#issuecomment-7593056821), [#78 practical opt-in](https://github.com/fvanevski/nemovox/issues/78#issuecomment-7599785244), [#86 automatic guarded presentation](https://github.com/fvanevski/nemovox/issues/86#issuecomment-7665039781), [#88 verified-error recovery](https://github.com/fvanevski/nemovox/issues/88#issuecomment-7677197161), [#93 adaptive semantic assistance](https://github.com/fvanevski/nemovox/issues/93#issuecomment-7718552448), [#97 measured physical authority](https://github.com/fvanevski/nemovox/issues/97#issuecomment-7755705300), and [#99 execution provenance](https://github.com/fvanevski/nemovox/issues/99#issuecomment-7779744713); advanced semantic JSON controls use the schema documented in [semantic controls](../model-resources/SEMANTIC_CONTROLS.md). The #114 candidate on PR #115 adds receipt-bound literal carryover and automatic bounded corrective realization (`v6`).

### Delivery controls

Studio exposes existing source-quality, adaptive evidence and review context controls and bounded render settings (line width/count, dwell, target CPS, raised margin and opaque box). Defaults remain unchanged. CLI --target-cps selects the same renderer parameter. Alternate presentation settings are not proof of improved readability; compare on frozen selected contracts. Offline rerender bypasses model registry and lifecycle resolution while retaining the canonical rendering pipeline.

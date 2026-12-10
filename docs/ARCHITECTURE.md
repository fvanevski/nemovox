# NemoVox application architecture and development controls

**Accepted deployed baseline:** [#67 final NInfer acceptance](https://github.com/fvanevski/nemovox/issues/67#issuecomment-7523222263) at 054831f4610cd2080c4039530d3658fab74537a9, followed by [#70 Studio/delivery acceptance](https://github.com/fvanevski/nemovox/issues/70#issuecomment-7537042677) at a82103d8b38616b556eb6049073f96ccbf55c69c (2026-12-08). #62 Basalt is historical. This guide maps the accepted source and explicitly identified research candidates to design decisions; it is not a fresh execution receipt. Current code, validated configuration and [AGENTS.md](../AGENTS.md) govern implementation. Prospective research does not change deployed defaults or confer execution/activation authority.

## 1. Design objectives and authority

NemoVox is a local, single-user application for fluent English subtitles from native timed, speaker-attributed multilingual dialogue. Its objective is the best defensible, comprehensible, coherent and cogent rendering of the story supported by imperfect evidence, preserving recoverable material meaning, coarse timing, meaningful speaker distinctions and readable presentation. Exhaustive or uniquely correct fidelity is not attainable; natural restructuring, condensation and reasonable contextual inference are intended functionality. Coherence legitimately helps resolve ambiguity but is not independent proof of correctness, and cannot by itself override reliable contradictory source evidence. Preserve immutable native observations and the separate evidence requirements for source correction. Exact word timing, automatic character identification and exhaustive low-value background recovery are not objectives.

One ordinary CLI/Studio pipeline uses MOSS native recording events, conditional source recovery, specialist MT (Hy-MT3 FP8 with objective failure-only PLaMo NVFP4 recovery), owned NInfer Qwen4 contextual English review, and CPU SRT/ASS composition. Models acquire and release sequentially under cooperative ownership on the single-GPU host; the application does not require every model to remain resident.

| Authority | Governing record | Not established by it |
|---|---|---|
| Native observation | Original recording contract, raw MOSS generation, input/decoded audio and worker identity | Independent acoustic truth, named speaker identity, lexical timings |
| Canonical source | Immutable native ledger and separately admitted interpretation decisions | A new native ASR observation or invented speech |
| Primary MT | Exact row and batch receipts, connected candidate receipts | Correctness of all meaning or source rewrite authority |
| Selected English | Actual owned primary/proposal allocation, admitted observations, deterministic comparative selection | Independent translation truth or a third alternative |
| Display | Effective source intervals, selected text, format-specific lineage, explicit admitted operator overlay | Word alignment, new model evidence or a source correction |

The production selection supports French, Japanese and Chinese to English; English-to-English bypasses specialist MT and review. Explicit generic translation and imported-contract refinement are distinct roles, not silent fallback paths. Separate engineering qualification, capability, measured semantic benefit and default promotion. The original #62 strict empirical replacement gate did not pass; the strategic Basalt allocation was historically accepted and later superseded by the operator-accepted #67 NInfer transition. Neither establishes general semantic superiority.

## 2. Dataflow and stage dependencies

```mermaid
flowchart TD
    UI[CLI or Studio child CLI] --> I[Explicit media or original recording contract]
    I --> M[MOSS native recording or retained native observation]
    M --> Q[Source geometry assessment if enabled]
    Q --> R{Complete recovery roles and original media?}
    R -->|Yes if enabled| E[Bounded CPU evidence and MOSS crops]
    E --> C[Admitted canonical source and immutable native ledger]
    R -->|No| C
    C --> F[Source preservation; explicit legacy imported refinement only]
    F --> T{Translation route}
    T -->|Specialist| H[Hy-MT3 independent rows and eligible joint hypotheses]
    H -->|Objective generation failure| P[PLaMo bounded recovery]
    H --> B[Primary MT receipts]
    P --> B
    T -->|Generic or bypass| B
    B --> V{Active specialist English review?}
    V -->|Yes| O[Optional source interpretation and adjudication]
    O --> G[Source-first complete-unit proposal]
    G --> N{Material supplementary evidence?}
    N -->|Admitted and useful| X[Bounded visual or acoustic observation]
    X --> Y[Evidence-informed complete-unit proposal]
    Y --> K[Shared-fidelity comparator]
    N -->|No| K
    K --> S[Deterministic selection and mandatory guards]
    V -->|No| S
    S --> L[Translated contract and selected English]
    L --> D[CPU display scheduling and presentation]
    D --> A[SRT ASS metadata and render manifest]
    L --> RR[Offline rerender]
    RR --> D
```

The diagram is a dependency map, not a mandatory call count. Retained native input skips recognition; source_quality=off skips new assessment; review off skips review and connected hypotheses; same-language bypass avoids MT/review. Optional semantic source interpretation is distinct from acoustic source recovery. Required failures cannot be treated as complete successful delivery.

## 3. Module map

Python implementation lives in [src/nvidia_transcribe](../src/nvidia_transcribe); the [web](../web) layer delegates actual execution to the CLI.

| Layer | Components | Design responsibility |
|---|---|---|
| Entry/orchestration | cli.py, subtitle_pipeline.py | Resolve options, configure and execute the shared pipeline, manage stage publication |
| Media/contracts | media.py, contract.py, utterances.py, metrics.py | Input identity, selected streams, decode, native contract and metrics |
| Native recognition | moss_recording.py, _moss_worker.py | Recording-level MOSS, grammar/accounting, native events and checkpoints |
| Source assessment | source_assessment.py, speech_activity.py, _speech_activity_worker.py | Geometry, optional independent CPU activity |
| Source recovery | source_recovery.py, source_recovery_runtime.py, source_interpretation.py, _source_evidence_worker.py | Bounded crop scheduling, CPU evidence, managed MOSS re-observations, conservative source interpretation |
| Separation research | _source_separation_worker.py, scripts/qualify_source_separation.py | Explicit research utility; no automatic production trigger |
| Primary translation | refinement.py, translation.py, specialist_translation.py, specialist_prompts.py, connected_units.py | Optional explicit generic routes, selected specialist requests and fallback, joint alternatives and lineage |
| Specialist runtime | selected_models.py, specialist_runtime.py, _specialist_mt_worker.py, specialist_cache.py, specialist_rope.py, specialist_profiles.py | Exact selected model/runtime settings, private compiler caches, compatibility overlay and diagnostic graph profiles |
| Review orchestration | translation_review.py, semantic_processing.py, recording_context.py, semantic_context.py, review_uncertainty.py, review_authority.py | Context, proposals, optional interpretation/conditioning, uncertainty and ownership |
| Review execution | review_execution.py | Keyed schemas, deterministic shared-fidelity comparison, actual progress and selected allocations |
| Adaptive evidence | review_evidence.py, caption_context.py | Occurrence-bound visual/acoustic nomination, caption/frame association and admissible evidence reuse |
| NInfer | qwen4_runtime.py, ninfer_messages_client.py, ninfer_request_log.py, ninfer_native_contract.py | Rolling identity, explicit native controls, physical attempt, native start/done correlation and durable intent |
| Resource ownership | model_resources.py, resource_lifecycle.py, owned_model_unit.py, selected_gpu.py | Registry distinct from ownership, lease, capacity checks, transient units, verified release |
| Rendering | subtitles.py, presentation.py, render_receipt.py | Text fit, temporal partitions, overlap, libass geometry, delivery manifest |
| Studio | studio_api.py, studio_exports.py, web/src/App.tsx, web/src/api.ts, UI helpers | Local media/task admission, one CLI subprocess queue, preview/history/logs/exports |

[Tests](../tests) cover implementation contracts. [Scripts](../scripts) contain evaluation utilities, not extra ordinary pipeline stages.

## 4. Recognition, source quality and recovery

### 4.1 Native recording

Select actual spoken language for fresh media and audio-only ordinal, not global container stream index. FFmpeg/ffprobe inspect and decode the selected input. MOSS generates one native recording request with observed segment intervals and anonymous recording-local speaker labels. Native schema `nemovox-native-dialogue/v1` binds media, decoded audio, generation, worker/model identity and event inventory. No ordinary chunk reconciliation, forced alignment, arbitrary ASR substitution or automatic smaller-window retry. Primary capacity exhaustion fails acquisition. Worker max input length is 131072; output capacity is `min(65536, max(4096, ceil(duration_seconds * 30)))`, with sampling off. These are code-level policies, not public flags.

Geometry union/complement, untimed/clamped events and speaker distribution diagnose coverage; uncovered time is not evidence that speech was missed. Native source observations remain immutable even when an interpreted occurrence is admitted.

### 4.2 Source quality and conditional acoustic recovery

| Setting | Effect |
|---|---|
| --source-quality auto (default) | Complete configured source-recovery roles and original media -> bounded recovery; otherwise native geometry |
| --source-quality on | Requires original media and speech_activity role; full recovery when complete roles present, otherwise activity assessment |
| --source-quality off | Skip new source assessment/acquisition |
| assess-source with optional --activity | Separate non-destructive diagnostic; does not translate or admit source corrections |

Recovery uses `asr`, CPU `speech_activity` (FireRed AED), `source_overlap` (raw pyannote powerset segmentation) and `source_challenger` (local CTranslate2 Whisper). `source_voice` (WeSpeaker) is optional. CPU roles have no default binding; auto does not imply every installation performs recovery. See [source recovery](source-reconstruction/SOURCE_RECOVERY.md) for bindings and exact evidence rules.

Scheduler limits: 12 windows, 180 seconds total, 24 seconds/crop; small uncovered gaps up to 1.5 s compete in their own round-robin bucket. Retain unresolved candidates. A crop requires actual parent PCM identity and sample offset. Lexical and temporal corroboration from distinct recognizer observations and relevant activity govern admission. Overlap/activity alone cannot add words. Secondary additions require overlap and concurrent-primary corroboration. Distinctive exact-phrase secondary insertion has bounded skew allowances; it is not proof of exact boundaries. Timing and repeated-occurrence decisions need corroborating segments. Never fabricate named or recording-wide speaker identity from crop-local labels.

Optional voice evidence: up to 96 events, three per native label; advisory event duration 1.5–18 s, >=70% speech, <=15% combined singing/overlap. Provisional reassignment needs stricter 4 s/music and supporting/contradicting anchor conditions. These are uncalibrated source-policy limits, not registry tuning parameters. See the source guide for full rules. Source separation remains research-only, not a configurable ordinary stage.

`source_interpretation` binds original native rows, selected-source digest, decisions and evidence references. `source-recovery/` acquisition receipts bind worker/asset/input identities and crop bytes. Exhausted supplementary generations are retained as rejected capacity, not silence. Matching corrupt receipts fail visibly. Use original native input for continuation; interpreted canonical/translated documents are downstream products. Keep admitted output path for path-bound crop continuation; preserve independent backup before resuming. No relocation workaround by relabeling hashes.

### 4.3 Source preservation and legacy text refinement

Native text-only source rewrite is unsupported. Ordinary refinement off copies source into refined_text without inference. Explicit nonnative imported-contract CLI refinement uses generic openai_chat with conservative/balanced/expressive profiles. Studio rejects non-off refinement. This operation does not create native source evidence. Glossaries are optional contextual hints (characters, terms, notes, examples), not evidence or unconditional substitutions.

## 5. Primary MT and connected alternatives

Specialist translation uses Hy-MT3 independent per-occurrence English. One bounded PLaMo batch recovers collected objectively failed required generations. It does not replace a successful primary because another answer sounds better; no confidence routing, process-failure fallback or silent device/model substitution. Missing required results fail visibly. English-to-English bypasses specialist inference and review. Explicit openai_chat or none require review off and are separate routes.

Actual direction, source geometry, ownership, native row response, request and batch receipt identities are retained. `validate_translated_rows` revalidates actual primary and connected receipt bindings offline.

| Selected setting (code-level, not public knobs) | Hy-MT3 FP8 | PLaMo NVFP4 |
|---|---|---|
| Model | tencent/Hy-MT3-7B-FP8 | pfnet/plamo-3-translate-8b-NVFP4 |
| Revision | 890a023b5ab94a5be510892d68ea2de81865fffd | ed1f11e7d18e99df250edf95efbb1b69a35fdec0 |
| Temperature / output cap | 0 / 128 | 0 / 256 |
| Model length / max sequences | 2048 / 4 | 2048 / 4 |
| GPU utilization / CPU offload | 0.45 / 0 GiB | 0.65 / 0 GiB |
| Enforce eager | false | false |
| Other | max batched tokens 2048; FULL_AND_PIECEWISE graphs, capture [1,2,4]; exact-preimage RoPE overlay | publisher code; no Hy overlay |

Selected worker packages: torch 2.13.0, transformers 5.18.0, vLLM 0.32.0, compressed-tensors 0.17.0, flashinfer-python 0.7.0.post1. See selected_models.py and the exact authenticated private manifest; these do not specify the entire Studio environment. The implementation isolates compiler caches and Hy compatibility overlay without modifying installed vLLM. Changes to selected MT identities/settings need new qualification. Hy diagnostic graph modes FULL_DECODE_ONLY and NONE are development profiles, not ordinary CLI settings.

Connected hypotheses are generated only for managed native specialist review, not review-off or same-language bypass. The deterministic nomination policy permits at most three consecutive native events, same speaker, timed/nonempty, no disallowed evidence bindings or repeated text, prior terminal punctuation or intervening overlap, gap 0–0.35 s, whole span <=12 s and joined source <=240 characters. A joint specialist result is an alternative translation hypothesis, not merged native source. The exact ordered connected allocation remains atomic through proposal/comparison and display lineage. These bounds are source constants in connected_units.py, not hidden user options.

## 6. Semantic review and adaptive observations

Ordinary selected reviewer: balanced, natural, bilingual context, 160000 UTF-8 bytes for global recording projection, batch target 12, detailed context 5 preceding/4 following. Bounded projection is not an exact tokenizer count; connected ownership constrains batching. The source-first proposal withholds detailed primary English while retaining fallible provisional English in the global table. Exact primary is restored for comparison.

1. Build actual source/MT owner groups and current context, with optional source-owned semantic interpretation and adjudication.
2. Generate structured complete-unit English proposal, explicit evidence need and structured discourse nominations. Only existing occurrence IDs and admissible evidence references are accepted. Defined keyed recovery/subdivision addresses rejected structure, not unfavorable semantics.
3. Obtain bounded nominated visual/acoustic observations where admitted; reconsider only the complete owned unit. Successful observation and accepted translation remain separate.
4. Compare exact existing primary and proposal. Accepted #70 uses strict shared criteria. Slice 9 candidate distinguishes consequential from minor findings and optionally admits preferred allocations and eligible fallbacks; model reason is diagnostic in shared-findings mode. Source and allocation identities remain unchanged. See [semantic controls](model-resources/SEMANTIC_CONTROLS.md).
5. On accepted #70 main, shared findings require a supported improvement without a changed deficient/uncertain criterion, with the existing lexical guards. The #73 candidate instead distinguishes consequential from minor findings; lexical polarity and unresolved-primary lexical-change heuristics are diagnostic after native semantic adjudication. Consequential contradictions, explicit vetoes, actual evidence limitations and atomic-allocation guards remain protected. With preferred selection, only positively admitted alternatives are eligible; a final guard may preserve unassessed or vetoed primary only with an explicit unresolved disposition. Equal deficient/uncertain assessments can permit unrelated improvements: criterion collapsing is a known residual, not proof of equivalence.
6. Preserve selected allocation and actual decision lineage; required failures block success, admitted deferred outcomes retain complete primary and explicit limitation.

Accepted #70 native prompt `mt_postedit_native_chronological_review_v2`; #73 candidate `mt_postedit_native_material_narrative_review_v3`. Progress schema `native-review-progress/v6`, media evidence policy `adaptive-media-observations/v5`. Exact context, source, controls, runtime and request/response identity bind checkpoints. No migration by editing receipt hashes.

### 6.1 Evidence channels and limits

| Channel | Design and limit |
|---|---|
| Recording context | Compact bilingual/English recording-wide dialogue and localized source; context-only rows read-only |
| Visual | Exact same owned NInfer resource, usable non-attached video stream, bounded frames; focus scene/speech activity/interaction/text/caption; observed description distinct from interpretation |
| Acoustic | Targeted same-MOSS crop, exact original media/audio stream; alternative observation rather than independent recognizer truth |
| Captions | Dedicated exact caption question, literal frame-linked source-language text with occurrence ownership; no timing, source or speaker rewrite |
| Discourse / scene ledger | Scoped source-cited terms, referents and actual nearby frame evidence; not global substitutions or proof of continuity/identity |

Default evidence auto, 3 new requests per batch, 6 visual frames, 1024 visual thinking tokens. Budget 0 or off disables supplementary acquisition, not text review. Ranges: evidence count 0–12, frames 3–8, visual thinking 1024–4096. Visual cap = thinking budget + 2048, xhigh, greedy. Confirmed no-video excludes visual nominations; probe or extraction failure is not evidence of absence. Permanent evidence limitations remain explicit; transient non-inference acquisition failures can be reconsidered. Caption-only sampling and bounded CPU picture inspection can be shared with rendering. Candidate bright strokes/isolated absent frames are not interval or recording-level caption absence.

Budget-limited policy: a changed complete allocation whose nominations were all skipped solely for exhausted batch budget can proceed to initial comparison with explicit limitation, no new evidence/term propagation. Mixed/failed acquisition and other ineligible cases remain deferred according to existing policy. `budget_limited_groups`, `translation_review_budget_limited` and exhausted-target receipts remain visible. A completed limited disposition is terminal for that identity, not repeatedly refreshed on continuation. Native request uncertainty is never replayed.

### 6.2 All version-1 semantic JSON controls

CLI `--semantic-config PATH` or Studio `options.semantic_processing`. Versioned declarative configuration, 64 KiB file cap, unknown/duplicate fields rejected. Optional stages off by default. Requires specialist, active non-bypass review, native or retained canonical source authority and owned NInfer Messages. Offline rerender does not activate new semantic controls.

| Field | Default/effective ordinary value | Admitted alternative / dependency |
|---|---|---|
| version | 1 | 1 only |
| interpretation | off | source |
| hypotheses | 1 | 1–2; two needs interpretation |
| adjudication | off | source_supported; needs interpretation |
| realization_use_interpretation | false | boolean; condition proposal independently, needs interpretation |
| comparison_use_interpretation | false | boolean; condition comparator independently, needs interpretation |
| uncertainty_policy | advisory | preserve_primary_on_unresolved; needs adjudication, whole guarded allocation |
| proposal_source_projection | standard | mask_targets, source_only |
| meaning_policy | standard | meaning_contrast |
| context_mode | null -> bilingual | english, bilingual; interpretation/source_only/narrative source require bilingual |
| narrative_context (Slice 9 candidate) | off | global, progressive; explicit source-only situation intervals |
| narrative_reconcile | false | true requires progressive |
| staged_selection | false | preferred and admitted fallbacks over primary/proposal |
| comparison_context | recording | local or source; catalog requires nonlocal context |
| continuity_smoothing | false | true requires staged_selection; existing eligible fallback only |
| context_max_bytes | null -> 160000 | 1024–180000 integer |
| context_before | null -> 5 | 0–64 integer |
| context_after | null -> 4 | 0–64 integer |
| batch_size | null -> 12 | 1–64 integer |
| proposal | null | StageInference |
| comparison | null | StageInference |
| interpretation_inference | null | StageInference, needs interpretation |
| adjudication_inference | null | StageInference, needs adjudication |

Null uses existing default. Non-null context/batch settings override base review config. Interpretations are advisory source-owned hypotheses; optional supported adjudication can produce unresolved state. The two conditioning flags are independent interventions. Hard primary preservation is not a general safety gate; prior empirical evidence is mixed/negative. One defined quotation recovery can reconsider a positively completed structural error with exact inputs, not replay an ambiguous request. Projection masking and meaning contrast change elicitation, not source or mandatory guards.

| Inference stage | Effort | Thinking | Completion cap | Recovery |
|---|---|---:|---:|---|
| Ordinary proposal | xhigh | 2048 | 8192 | known length, 16384 bounded retry; defined keyed recovery separate |
| Ordinary comparison | xhigh | 1024 | 8192 | bounded keyed/decision batch recovery, no blanket 16384 retry |
| Enabled interpretation | low | 2048 | 8192 | defined owned-source quotation recovery |
| Enabled adjudication | low | 1024 | 8192 | defined owned-source quotation recovery |
| Visual evidence | xhigh | 1024 | 3072 | actual stage budget and focus |

StageInference: effort = none/low/medium/high/xhigh, thinking_budget, max_tokens, optional retry_max_tokens. Base cap integer 256–262144, thinking zero requires none; enabled thinking >=1024, <=cap-256, and <=cap-min(max(512,floor(cap/4)),floor(cap/2))-16. Retry cap exceeds base and <=32768; actual stage contract controls use. The text wire byte count +8192 overhead is a conservative admission proxy, not exact tokenization; native prompt plus completion capacity and actual usage must reconcile. Known native length is the only automatic cap-retry condition. Defined structural recovery of positively terminated responses is different. Unknown native outcomes fail closed.

Example isolated projection intervention (not a qualified better default):

```json
{"version":1,"proposal_source_projection":"mask_targets"}
```

Example explicit multi-stage composition:

```json
{
  "version":1,
  "interpretation":"source",
  "hypotheses":2,
  "adjudication":"source_supported",
  "realization_use_interpretation":true,
  "comparison_use_interpretation":false,
  "uncertainty_policy":"advisory",
  "proposal":{"effort":"low","thinking_budget":2048,"max_tokens":8192}
}
```

See [semantic controls](model-resources/SEMANTIC_CONTROLS.md) for detailed schema and comparative/overlay policy. Engineering-qualified optional capability is not independently established default-quality benefit.

### 6.3 Narrative situation-model research direction (not production)

The operator-approved #73 design (2026-12-09) is a prospective research
direction, not a shipped extension or fixed optimal implementation. See
[issue #73](https://github.com/fvanevski/nemovox/issues/73) for current scope,
[roadmap #64](https://github.com/fvanevski/nemovox/issues/64) for coordination,
and [AGENTS.md](../AGENTS.md) for governing functional requirements. The
accepted production comparator described in §6 remains unchanged. The earlier
flat-catalog integration candidate on issue/73 is not the intended final route.

**Post-Slice-8 operational target:** [default-off opt-in integration](ISSUE_73_OPT_IN_INTEGRATION.md) is now the remaining #73 objective, not research-only closure. Retain global/progressive construction, broader contextual exposure, optional N2 reconciliation, independent continuity smoothing and staged selection in the canonical review workflow. Single applicable-unit exposure is not a sufficient relevance boundary. Keep the separate model-assisted lookup as an evaluation comparator, not a required stage. No new mechanism is yet deployed; earlier design rationale below remains historical, not a mandatory application design. Preserve failed quality/cost findings.

- Construct natural-language descriptions of unfolding narrative situations
  from source-language dialogue alone. Infer relevant participants,
  relationships, intentions, obstacles, stakes, chronology and developments
  where plausible. These are story-level contextual interpretations, not
  extensive claim/quotation dossiers, raw-dialogue restatements or reconstructed
  physical scene boundaries. Description richness and segmentation should be
  chosen for downstream utility, not arbitrary compression or arc counts.
- Discover adaptable coherent intervals whose shared description aids
  interpretation; distinguish narrative membership from supporting source
  evidence. Earlier and later dialogue may inform any unit. Connected
  allocations remain indivisible. Keep explicit advisory status and source
  ledger identity; derive membership, intervals and exact span references
  deterministically when possible. Attribution validates identity, not
  entailment. Audit necessary versus incidental admission requirements; do
  not assign ambiguous membership or silently promote unsupported evidence.
- Competing hypotheses: N1 joint global segmentation/description; N2
  global-aware progressive construction with earlier descriptions explicitly
  available; N3 bounded retrospective reconciliation of the exact N2 catalog.
  Neither earlier nor later inference has chronological priority. Permit
  nomination of earlier units for reconsideration; compare explanations against
  source support, explanatory adequacy, whole-story coherence, perspectives,
  chronology, unsupported assumptions and remaining ambiguity. Coherence can
  justify choosing among plausible source-compatible accounts. Selectively
  reconsider dependent units, preserve unaffected units, and do not force
  conformity to an inherited inference. The tested three-batch schedule and
  one retrospective pass are experimental implementations, not established
  optimal design. Alternative segmentation, shared-boundary controls,
  revision during construction and other architectures remain hypotheses.
- Generate independent plausible corrected subtitle candidates from suitable
  dialogue context, including the exact primary allocation; no artificial
  paraphrase quota. Freeze candidate pools before discrimination. Compare
  local-only versus the one applicable narrative description using matched
  decision inputs; no whole-catalog or destination-reference leakage into
  candidate generation. Where useful, apply a subsequent contextual smoother
  to the frozen provisional track; it may veto a clear introduced mismatch
  and select an existing admissible fallback, not invent text. Reasonable
  interpretive differences are not automatic vetoes.
- Prioritize functional contract design and narrow response admission per
  AGENTS.md over model bookkeeping. An exhaustive partition of all candidates
  across rankings and vetoes is not inherently needed to select a valid
  candidate; omitted candidates are unassessed, not automatic fallbacks.
  Evaluate unambiguous deterministic normalization, independent-owner partial
  admission and sufficient explicit admissible fallbacks. Preserve actual
  material vetoes, ownership/atomicity, source/evidence identity, original
  response/terminal receipt and honest incomplete status. Audit narrative
  boundary, attribution and revision constraints for collateral rejection.
  These are prospective corrections, not permission to bypass current checks.
- Test actual interventions. In Slice 4, two N2 units changed in N3, but none
  contained the frozen evaluation owners; all six corresponding C2/C3
  native request hashes were identical. Their observed decision variation is
  repeatability evidence, not reconciliation benefit. Reuse a qualified
  identical request/decision with explicit binding in a prospective diagnostic
  design; for a revision effect evaluate genuinely changed applicable
  descriptions, with separate prospectively defined revision-exposed cases.
  Hold pools/source/ownership and relevant selector controls fixed. Distinguish
  bundled segmentation/generation effects from isolated reconciliation.
- Evaluate narrative quality intrinsically (coherence, boundaries, long-range
  relationships, calibrated inference, relevance) and extrinsically (defensible
  cue selection, recoverable meaning, readable natural English, material
  contradictions and introduced continuity defects). Use independent competent
  blinded assessment and held-out evaluation for representative quality
  claims. Neither model self-report, selection flips nor internally coherent
  descriptions establish correctness. Keep the professional-reference QC
  channel private, evaluation-only and after output freeze.
- Completion ceilings are capacity envelopes, not response-length targets.
  Avoid truncating legitimate work with unnecessarily conservative caps.
  Slice 4 tested 32768 narrative/reconciliation and 16384 other new stage
  completions, with bounded thinking; these are not production defaults.
  Diagnose actual context/terminal/structural failures and runaway whitespace
  instead of reflexively increasing caps. The current native post-completion
  whitespace detector only suppresses a retry; it is not active cancellation.
  Any new termination mechanism requires verified native terminal/ownership
  semantics, not an abandoned transport.

Historical experiment definitions and original acceptance criteria remain
at [initial catalog protocol](https://github.com/fvanevski/nemovox/blob/ecb62ee95bf5594c7e3ef396d4f33510bbb4c00a/docs/ISSUE_73_NARRATIVE_CONTEXT.md),
[Slice 3 protocol](https://github.com/fvanevski/nemovox/blob/ecb62ee95bf5594c7e3ef396d4f33510bbb4c00a/docs/ISSUE_73_STAGED_NARRATIVE.md),
and [Slice 4 protocol](https://github.com/fvanevski/nemovox/blob/327550293972190646a5f64fba69b6bd748666c1/docs/ISSUE_73_NARRATIVE_SITUATIONS.md).
They are not current authorization or immutable future requirements. Retain
negative outcomes and original source-bound evidence. Replace superseded
mechanisms and consumers rather than ship parallel pathways; preserve the
last accepted production behavior until separately qualified and authorized.

## 7. Resource and serving architecture

### 7.1 Registry and lifecycle

Version-1 registry: defaults -> selected JSON -> scoped environment -> supported explicit CLI overrides. `--model-resources` wins over `NEMOVOX_MODEL_RESOURCES`. TEXT_BASE_URL/TEXT_MODEL govern only built-in text_local; named other resources remain independent. The registry validates fields per adapter. Local model presence is not successful inference or lifecycle ownership.

| Role | Adapter | Additional supported fields |
|---|---|---|
| asr | moss_events | checkpoint_path, worker_python, device (cuda:0) |
| primary_translation | hy_mt3_worker | checkpoint_path, worker_python, device, manifest_path |
| fallback_translation | plamo_worker | same |
| translation_review | ninfer_qwen4 | endpoint, engine_path, runtime_config_path, runtime_cwd, checkpoint_path |
| visual_inspection | ninfer_qwen4 | same; must share review fingerprint |
| speech_activity | firered_aed | checkpoint_path, worker_python, device (cpu) |
| source_overlap | pyannote_powerset | same CPU fields |
| source_challenger | whisper_challenger | same CPU fields |
| source_voice | wespeaker_embedding | same CPU fields |
| source_refinement | openai_chat | endpoint, api_key_env |
| text_translation | openai_chat | endpoint, api_key_env |

Every resource also has adapter/model and a named registry key. Selected specialist role rejects generic URL/model or named review/vision overrides on active review. Generic 8001 endpoint is not the selected reviewer. ASR/SWIFTU env and retired condensation/review bindings are not supported.

Lifecycle config v1 services mapping defaults empty; generic owned service fields unit (nemovox-*.service), startup_timeout_s (240; 10–900), stop_after_stage (true), min_free_vram_mb (0; 0–120000). Exact resource/model/endpoint/unit ownership markers required. Healthy unowned generic endpoint can be used without takeover. Selected MT/NInfer use separate transient contracts. Cooperative lock `NEMOVOX_LIFECYCLE_LOCK` defaults to ~/.local/state/nemovox/model-lifecycle.lock, with selected journal adjacent. Never replace lease authority to bypass active work. Measured free VRAM gates: 24000 MiB MT, 27000 MiB NInfer. Capacity is not permission to evict nonowned workloads. Every acquisition and release verifies ownership, resource identity and actual owned contexts.

### 7.2 Selected NInfer TOML

Operator-managed NInfer D7-VL: Neroued Qwen4-35B-A3B pack, DFlash2 full/adaptive draft 7, INT8 KV, FP32 linear state, disk PLE, context 262144, vision enabled, one active request, 3 GiB memory headroom, prefix reuse with checkpoint interval 16384 and no host cache. Use the actual installed TOML; see `configs/qwen4-d7-vl.example.toml`. Explicit bounded greedy Messages controls override server generation defaults. The application preserves its conservative answer reserve and never silently falls back.

### 7.3 Runtime and physical attempt contract

The rolling snapshot binds the actual executable, config and pack bytes and observed source checkout identity (not binary/source attestation). Under the cooperative lease the owned transient unit must establish exact executable, invocation, cgroup, cwd and loopback listener ownership. Only the request-log destination changes in the private derived TOML.

The current native log contract is schema 33. Require a fresh server instance, startup/config events and one new matching request_start/request_done pair per physical POST. HTTP response ID, server request IDs, effective budget, usage and terminal controls must correlate. Requested effort is not independently observed effective effort. Cached input is additive to uncached input. Model and control thinking tokens are distinct. Grammar validity is not application admission.

Persist exclusive native intent before dispatch and durable terminal receipt before clearing it. A surviving NInfer or retired Basalt intent blocks replay even after runtime or checkpoint changes. Only verified native length permits bounded retry. Unknown terminal/ownership failures preserve private evidence and poison the session. Release requires verified owned contexts, unit and listener cleanup. Never delete a blocker to recover.

## 8. Rendering, deliverables and continuation

### 8.1 Display policy

Deterministic phrase-aware line wrapping, text fragment and coarse-event temporal partitioning, dwell constraints and overlap scheduling retain selected text and actual source/connected ownership. Long coarse events can split into meaningful fragments to satisfy max dwell; approximate display allocation is not acoustic word timing. If feasible partitions cannot fit, preserve text and record unresolved temporal fit/clamping rather than invent text or repeat it. Padding can yield to overlap/known scene boundaries; true concurrent speakers remain distinct.

Auto ASS shares bounded CPU picture sampling with review (observe_media max_samples=24). Actual native libass measures rendered block geometry. Stable bars and candidate caption regions inform placement; unknown captions receive conservative reserve. Missing libass is explicitly reported fallback, not measured success. Manual standard/raised_main overrides remain. Candidate bright strokes and isolated absence are not proof of caption presence/absence across an interval. SRT schedules independently from ASS; browser ASS preview uses emitted ASS intervals, not SRT timing. See [subtitle workflow](gui/SUBTITLE_WORKFLOW.md).

### 8.2 Rendering controls

| CLI option | Default | Meaning |
|---|---|---|
| --max-chars | 42 | Line fit |
| --max-lines | 2 | Line count |
| --min-display | 1.2 s | Minimum reading dwell |
| --max-display | 6.5 s | Per-cue dwell cap |
| --overlap-threshold | 0.4 s | Overlap scheduling threshold |
| --ass-layout | auto | auto / standard / raised_main |
| --ass-margin-v | 150 | Raised main margin pixels |
| --ass-opaque-box | false | ASS background box |
| --ass-max-lanes | 3 | 2 or 3 |
| --formats | srt,ass | Requested formats only |
| --episode-stem | derived | Output basename |
| --sidecar-dir | unset | Optional external destination |
| --overwrite-sidecar | false | Explicit overwrite permission |
| --validation-overlay | unset | Explicit admitted viewing timing/polish overlay |

Python-only SubtitleConfig fields in addition: target_cps=18.0, play_res=(1920,1080), font_name=DejaVu Sans, font_size=52, margin_h=54, margin_v=42, outline=2.5, shadow=1.2, speaker_prefixes_in_srt_overlap=false. These are development controls usable in deterministic rendering evaluation, not new CLI/Studio options. Exact delivery bytes depend on actual font/libass environment.

### 8.3 Artifacts and resume authority

| Artifact | Role |
|---|---|
| asr/recording.contract.json (root for process-media), raw generation/transcript | Native observation, source/audio identity |
| source-quality.json, source-recovery/, canonical-source.contract.json | Conditional source evidence and interpreted source |
| refined.contract.json, refinement.checkpoint.json when applicable | Preserved or explicit refined source |
| translation.checkpoint.json | Exact primary/connected request and row/batch receipts |
| translation-review.checkpoint.json | Actual native context, proposals, observations and comparative selections |
| translated.contract.json | Selected source, primary and selected English plus retained receipts |
| translation.incomplete.json | Blocks offline stale delivery after incomplete specialist attempt |
| presentation.observations.json | Source-bound picture/caption geometry, observations, uncertainty |
| *.srt, *.ass, subtitles.metadata.json | Current emitted outputs and format-specific lineage/manifest |
| Studio job.json, execution.log, exports.json | Actual task state, logs, selected copy receipts |

Artifacts are conditional; existence alone is not success. Current render manifest identifies actual declared basenames; no substitution of an older output for an absent current track. Source fields `source_text`, `source_start`, `source_end`, `speaker_id`; primary `machine_translated_text`, `mt_receipt`, `mt_receipt_sha256`; comparison `translation_comparative_review`; final `translated_text`. Use actual original dictionaries and validate schema. A projection with null guessed fields is not evidence of absent actual fields. Keep raw private originals, distinguish redacted projections and actual rehashable bytes.

Ordinary continuation reuses compatible admitted work; changes to source/MT/context/control/runtime invalidate dependent evidence only. `--fresh` disables ordinary reuse, `--fresh-refinement` refinement, `--fresh-translation` MT and review. None overrides unresolved native intent. `--recording-contract` skips new recognition but may perform recovery and downstream model work. `--re-render` uses admitted translated contract, retained observations and explicit display config; no model calls, no new semantic options. Media-free rerender does not follow embedded source paths. Complete matching continuation can be inference-free; changed identities or incomplete work are not automatically reusable. Keep original working path for path-bound source recovery.

Explicit viewing-validation overlay is operator display authority only. Validate underlying historical source/MT/review and allocation; retire affected complete display grouping if changed geometry breaks it. Do not infer model acceptance from operator wording. Evidence-bound interpreted source disallows viewing overlays. See [semantic controls](model-resources/SEMANTIC_CONTROLS.md).

## 9. Complete public control inventory

### 9.1 CLI

All three subcommands have required --output-dir and optional --model-resources. process-media takes positional media, required --source-language, --audio-stream=0, --asr-resource and --fresh. assess-source takes optional original media, required --recording-contract, --activity and --fresh. generate-subtitles rendering flags are in section 8.2; remaining flags:

| Group | Flag | Default / alternatives |
|---|---|---|
| Input | media, --recording-contract | New media or retained original contract |
| Language | --source-language, --target-language | explicit source or contract, en target |
| Stream | --audio-stream, --asr-resource | 0, registry role |
| Source | --source-quality | auto/on/off |
| Refinement | --refinement | off; conservative/balanced/expressive legacy nonnative CLI |
| Primary | --translator | specialist/openai_chat/none |
| Style | --style | natural/literal/expressive |
| Review | --translation-review | balanced for specialist, off otherwise; conservative/expressive/off |
| Hints | --glossary | none; YAML/JSON path or comma-separated terms |
| Generic resource | --text-url, --text-model | unset; blocked with active selected review |
| Named generic | --refinement-resource, --translation-resource | unset; role resolution |
| Unsupported selected substitution | --translation-review-resource, --visual-inspection-resource | parser names exist, active selected review rejects them |
| Semantic | --semantic-config | unset; versioned JSON |
| Context | --review-context, --review-context-bytes | bilingual / 160000, english alternative |
| Evidence | --review-evidence, --review-evidence-per-batch | auto/3; off or 0 disables acquisition; 0–12 |
| Vision | --visual-max-frames, --visual-thinking-budget | 6/1024; 3–8 and 1024–4096 |
| Resume | --fresh, --fresh-refinement, --fresh-translation | false |
| Offline | --re-render | false; no inference |

### 9.2 Studio request surface

React/Vite -> local FastAPI -> one CLI-owned task execution. Source kinds path/upload/url/contract; tasks transcription/translation/subtitles. Local paths restricted to approved roots, upload cap 4 GiB. Public HTTP(S) URL checks are not a hardened public-service/SSRF guarantee. Source language placeholder auto is not a promise of automatic language ID; new media requires actual spoken language. Audio ordinal range 0–15, also validated against actual streams. Original contracts are archived as exact admitted bytes.

Options: source_language, target_language=en, audio_stream=0, refinement=off (non-off rejected), translator=specialist, translation_review=balanced for specialist else off, semantic_processing=null, style=natural, glossary=null, ass_layout=auto, ass_max_lanes=3 (2 or 3), formats=[srt,ass]. Translation task uses internal SRT; exports independently selected. ExportPlan fields destination, artifacts, save_remote_media=false. Artifact kinds source_transcript, recording_contract, refined_contract, translated_contract, raw_source_transcript, refined_source_transcript, final_english, subtitle_metadata, presentation_observations, srt, ass. Not all CLI or host settings are browser options. Source/evidence ordinary defaults inherited from child CLI.

One Uvicorn worker, ThreadPoolExecutor(max_workers=1), atomic file-backed state, subprocess progress, bounded logs and cancellable process group. Availability status is not inference or quality proof. Exports are collision-safe/idempotent copies with independent per-artifact receipts; preserve internal results if export fails. See [Studio architecture](gui/ARCHITECTURE.md), [outputs](gui/STUDIO_OUTPUTS.md) and [frontend](../web/README.md).

### 9.3 Environment and host files

| Setting | Scope |
|---|---|
| NEMOVOX_MODEL_RESOURCES | Version-1 registry path, explicit CLI file wins |
| TEXT_BASE_URL, TEXT_MODEL | Generic built-in text_local only |
| api_key_env | Named credential environment variable for generic resource |
| NEMOVOX_LIFECYCLE_CONFIG | Version-1 generic service settings |
| NEMOVOX_LIFECYCLE_LOCK | Existing common stage lease |
| NEMOVOX_CLI_PYTHON | Actual child CLI interpreter; project .venv if present else server interpreter |
| NEMOVOX_STUDIO_JOBS | Default project outputs/studio/jobs |
| NEMOVOX_STUDIO_UPLOADS | Default project outputs/studio/uploads |
| NEMOVOX_MEDIA_ROOTS | Additional existing allowed roots, os.pathsep-separated |
| NEMOVOX_EXPORT_ROOTS | Allowed export roots, default outputs/exports |
| PYTHONPATH | Actual source import binding, not model selection |

Actual installed assets and interpreter/package compatibility remain operator-managed. Worker-private compiler-cache and telemetry settings are set inside worker launch, not arbitrary inherited shell overrides.

### 9.4 Python-level controls versus fixed design policy

These raw dataclass defaults are for implementation planning, not additional public switches or necessarily effective selected defaults.

| Class | Fields / raw defaults |
|---|---|
| SubtitlePipelineConfig | Source/target/audio, refinement/translation/review/subtitles, formats/stem/sidecar/overwrite, resume and per-stage resume, re_render_only, validation_overlay_path, source_quality, review_evidence, visual_max_frames, visual_thinking_budget |
| TranslationReviewConfig | profile=off, natural, en, context 5/4, batch 12, generic endpoint/model/fingerprint/api_key, timeout 180, cap 4096, schema true, temperature 0, low effort, openai_chat wire, thinking_budget=None, bilingual/160000, evidence budget 3, semantic_processing. Managed selected route overrides wire to ninfer_messages, effort xhigh, budget 2048, minimum cap 8192 and timeout 600. |
| TranslationConfig | generic openai_chat/natural/en, context 6/4, batch 6, allow_adjacent_regrouping=true, connected_hypotheses=false, generic endpoint/model/fingerprint/credential, timeout 180, cap 8192, temperature 0, schema true, low effort. Ordinary selected pipeline chooses specialist and conditional joint hypotheses; generic fields do not override selected worker settings. |
| RefinementConfig | generic balanced, context 6/4, batch 6, audio_verification=false, endpoint/model/fingerprint/credential, timeout 180, cap 8192, temperature 0, schema true, low effort. Ordinary pipeline off; a field does not authorize unsupported native rewriting. |
| GlossaryConfig | characters, terms, notes, translation_examples |
| SubtitleConfig | Section 8.2 |
| ModelResource, OwnedService, StudioConfig | Sections 7 and 9.3 |

Code-level design surfaces include MOSS capacity and grammar, source-recovery thresholds, connected nomination, context/advisory projection, proposal/comparator findings and evidence admission, native ownership and capacity, deterministic display partition/overlap. They require source/test changes where no admitted public setting exists. Do not treat invariant checks as optimization knobs.

## 10. Failure and measurement boundaries

The table describes the accepted implementation and nonnegotiable safety boundaries. For future model-facing response-contract changes, apply [functional requirements and proportionate admission](../AGENTS.md#development-contract-functional-requirements-and-proportionate-admission): distinguish required work, independently admissible results, unambiguous normalization, optional diagnostics and genuinely unsafe or unresolved outcomes. Do not interpret current whole-response rejection or historical recovery rules as permanent design objectives. A changed admission policy must be prospectively specified and qualified; do not bypass the existing implementation.

| Failure / observation | Current required response |
|---|---|
| Invalid native grammar or capacity | Reject required source; supplementary rejected observation remains diagnostic |
| Insufficient GPU / uncertain ownership | Block, no eviction/substitution |
| Objective required MT failure | Defined bounded recovery; fail if incomplete |
| Unknown native POST | Durable unresolved intent, stop same-job replay |
| Known length / defined invalid structured response | Only bounded applicable recovery, count every attempt |
| Evidence unavailable or budget limited | Explicit limitation, deferred primary or exact budget-limited exception |
| Valid but wrong translation | Independent source-relative review; locate proposal, comparison or selection failure |
| Incomplete render | No stale successful output substitution |
| Changed identities | Invalidate/requalify affected evidence, not unrelated work |

Metrics must distinguish physical attempts, accepted responses, selected allocations, delivered cues, resource release, total wall time and independent semantic outcome. Native budget reached does not equal total thinking usage; unreported is unknown. Preserve exact model/config/source/receipt identities, actual controls and costs. Keep raw private source, logs and reasoning local; schema-check portable projections and record omissions. Do not use another inference call solely to obtain a better result or repair an evidence exporter.

## 11. Qualification and planning

The current accepted operational route is the #67 NInfer transition at 054831f4610cd2080c4039530d3658fab74537a9, with #70 delivery/Studio subsequently accepted at a82103d8b38616b556eb6049073f96ccbf55c69c. See [#67 final acceptance](https://github.com/fvanevski/nemovox/issues/67#issuecomment-7523222263) and [#70 final acceptance](https://github.com/fvanevski/nemovox/issues/70#issuecomment-7537042677). The transition was engineering-qualified and strategically accepted with explicit empirical residuals; independent multilingual superiority/noninferiority and binary-to-source build provenance remain unestablished. The original structured D failure is preserved. [#68](https://github.com/fvanevski/nemovox/issues/68#issuecomment-7526581374) and [#69](https://github.com/fvanevski/nemovox/issues/69#issuecomment-7531113976) completed scoped research with nonpromotion/deferred residuals; cache and ordinary review budgets remain unchanged. Historical #62 Basalt results (including the failed strict replacement screen and zero natural cache reuse in 38 requests) are dated evidence, not the active baseline. Refresh actual runtime and configuration for future qualification.

| Mechanism | Disposition |
|---|---|
| MOSS, specialist MT, owned NInfer text/visual review | Accepted operational route; scope-limited engineering and strategic acceptance, not independent quality superiority |
| Conditional acoustic recovery / optional voice | Operational bounded mechanism when configured; not universal source truth |
| Semantic interpretation, adjudication, conditioning, projection, meaning contrast, explicit envelopes and preservation | Engineering-qualified opt-in; marginal benefit and default promotion not established |
| Budget-limited comparison | Current bounded policy; positive incremental benefit unestablished |
| Separation | Research-only |
| Generic text/refinement | Explicit independent roles, never review fallback |
| Hy graph diagnostic and NInfer parameter alternatives | Development controls, not other qualified defaults |
| Auto ASS / deterministic display / offline rerender | #70 accepted deployed controls; combined 16 CPS / 1.4 s treatment nonpromoted, 18 CPS / 1.2 s retained |
| Narrative situation models and staged candidate discrimination (#73) | Scoped integration-qualified candidate: ordinary native policy revised, optional stages default off; pending independent PR review and operational acceptance. No representative quality or default-superiority claim; historical cost failures retained. See §6.3 and the current issue. |

For future plans identify earliest demonstrated failure: missed evidence, primary MT, proposal elicitation, comparative discrimination, selection, context binding, protocol or display. Freeze case/owner and settings, matched alternatives and source observations as applicable; predefine material criteria, cost/stop bounds and novel independent validation. Preserve negative results. Distinguish capability, elicitation, integration and default-quality promotion.

Current planning follows the live roadmap and active issue, not a stale list of preliminary tasks. #65 foundation, #67 strategic NInfer integration, #68 cache research, #69 budget research and #70 Studio/delivery are completed within their accepted scopes. Do not reopen them to repeat qualification. #73 investigates narrative situation models and candidate discrimination (§6.3). Later conditional selection-policy/readability and upstream residual work should localize actual material failures and guardrail collateral costs; require prospective controls and appropriate independent assessment, not automatic follow-on issues. Revisit deferred cache, budget or evidence hypotheses only on discriminating new observations. Keep accepted baseline and negative results; avoid witness-specific patches and unknown-replay workarounds. Documentation of current behavior must remain distinct from prospective design.

## 12. Operating and historical documentation

[README](../README.md) is current entry point; [AGENTS](../AGENTS.md) governs development. Detailed current guides: [model resources](model-resources/CONFIGURATION.md), [lifecycle](model-resources/LIFECYCLE.md), [semantic controls](model-resources/SEMANTIC_CONTROLS.md), [native dialogue](source-reconstruction/NATIVE_DIALOGUE.md), [source recovery](source-reconstruction/SOURCE_RECOVERY.md), [Studio architecture](gui/ARCHITECTURE.md), [workflow](gui/SUBTITLE_WORKFLOW.md), [outputs](gui/STUDIO_OUTPUTS.md). Historical issue handoffs, validation/evaluation and continuation records are dated evidence; their old backend names, exact source, commands and task authority must not be applied to current main.

Development: exact source/import identity, compile and diff checks, `PYTHONPATH=src:. python -m pytest -m "not gpu" -ra` in actual project interpreter, separate Studio interpreter and locked frontend tests/build if affected. Live model qualification is separate. Documentation-only changes do not constitute a new deployed runtime or justify gratuitous model inference.

# NemoVox application architecture and development controls

**Current accepted production design:** issue #62, merged [PR #63](https://github.com/fvanevski/nemovox/pull/63), 2026-12-07. Implementation baseline [0cf08c862b368b6804918fda2300f6d0239f03e4](https://github.com/fvanevski/nemovox/commit/0cf08c862b368b6804918fda2300f6d0239f03e4). This guide maps the current source to design decisions and development controls; it is not a new execution receipt. Current code, validated configuration and [AGENTS.md](../AGENTS.md) govern implementation. See [final deployed acceptance](https://github.com/fvanevski/nemovox/issues/62#issuecomment-7490223213) for actual deployment scope.

## 1. Design objectives and authority

NemoVox is a local, single-user application for fluent English subtitles from native timed, speaker-attributed multilingual dialogue. It aims to preserve intended material meaning, useful coarse timing, speaker distinctions, narrative continuity and readable presentation. It does not aim to reproduce every source word, infer exact word timings, identify characters automatically, or recover every low-value background sound.

One ordinary CLI/Studio pipeline uses MOSS native recording events, conditional source recovery, specialist MT (Hy-MT3 FP8 with objective failure-only PLaMo NVFP4 recovery), owned Basalt Qwen4 contextual English review, and CPU SRT/ASS composition. Models acquire and release sequentially under cooperative ownership on the single-GPU host; the application does not require every model to remain resident.

| Authority | Governing record | Not established by it |
|---|---|---|
| Native observation | Original recording contract, raw MOSS generation, input/decoded audio and worker identity | Independent acoustic truth, named speaker identity, lexical timings |
| Canonical source | Immutable native ledger and separately admitted interpretation decisions | A new native ASR observation or invented speech |
| Primary MT | Exact row and batch receipts, connected candidate receipts | Correctness of all meaning or source rewrite authority |
| Selected English | Actual owned primary/proposal allocation, admitted observations, deterministic comparative selection | Independent translation truth or a third alternative |
| Display | Effective source intervals, selected text, format-specific lineage, explicit admitted operator overlay | Word alignment, new model evidence or a source correction |

The production selection supports French, Japanese and Chinese to English; English-to-English bypasses specialist MT and review. Explicit generic translation and imported-contract refinement are distinct roles, not silent fallback paths. Separate engineering qualification, capability, measured semantic benefit and default promotion. The original #62 strict empirical replacement gate did not pass; strategic Basalt B0 selection and bounded residuals were explicitly accepted.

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
| Basalt | basalt_runtime.py, basalt_messages_client.py | Rolling identity, admitted engine settings, native Messages, physical attempts, terminal correlation and durable intent |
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
4. Compare exact existing primary and proposal. Native shared-fidelity findings independently assess the two candidates against up to twelve meaning/readability criteria and source basis. Model reason is diagnostic, not a second verdict or model-owned categorical choice.
5. Application derives proposal selection only when a changed criterion becomes supported and no changed criterion ends deficient/uncertain, subject to mandatory source, ownership, caption, polarity, uncertainty and atomic-allocation guards. Ties/conflicting or newly unresolved assessments preserve primary. Equal deficient/uncertain assessments can permit unrelated improvements: criterion collapsing is a known residual, not proof of equivalence.
6. Preserve selected allocation and actual decision lineage; required failures block success, admitted deferred outcomes retain complete primary and explicit limitation.

Current native prompt `mt_postedit_native_budget_limited_review_v1`, progress schema `native-review-progress/v5`, media evidence policy `adaptive-media-observations/v5`. Exact context, source, controls, runtime and request/response identity bind checkpoints. No migration by editing receipt hashes.

### 6.1 Evidence channels and limits

| Channel | Design and limit |
|---|---|
| Recording context | Compact bilingual/English recording-wide dialogue and localized source; context-only rows read-only |
| Visual | Exact same owned Basalt resource, usable non-attached video stream, bounded frames; focus scene/speech activity/interaction/text/caption; observed description distinct from interpretation |
| Acoustic | Targeted same-MOSS crop, exact original media/audio stream; alternative observation rather than independent recognizer truth |
| Captions | Dedicated exact caption question, literal frame-linked source-language text with occurrence ownership; no timing, source or speaker rewrite |
| Discourse / scene ledger | Scoped source-cited terms, referents and actual nearby frame evidence; not global substitutions or proof of continuity/identity |

Default evidence auto, 3 new requests per batch, 6 visual frames, 1024 visual thinking tokens. Budget 0 or off disables supplementary acquisition, not text review. Ranges: evidence count 0–12, frames 3–8, visual thinking 1024–4096. Visual cap = thinking budget + 2048, xhigh, greedy. Confirmed no-video excludes visual nominations; probe or extraction failure is not evidence of absence. Permanent evidence limitations remain explicit; transient non-inference acquisition failures can be reconsidered. Caption-only sampling and bounded CPU picture inspection can be shared with rendering. Candidate bright strokes/isolated absent frames are not interval or recording-level caption absence.

Budget-limited policy: a changed complete allocation whose nominations were all skipped solely for exhausted batch budget can proceed to initial comparison with explicit limitation, no new evidence/term propagation. Mixed/failed acquisition and other ineligible cases remain deferred according to existing policy. `budget_limited_groups`, `translation_review_budget_limited` and exhausted-target receipts remain visible. A completed limited disposition is terminal for that identity, not repeatedly refreshed on continuation. Native request uncertainty is never replayed.

### 6.2 All version-1 semantic JSON controls

CLI `--semantic-config PATH` or Studio `options.semantic_processing`. Versioned declarative configuration, 64 KiB file cap, unknown/duplicate fields rejected. Optional stages off by default. Requires specialist, active non-bypass review, native or retained canonical source authority and owned Basalt Messages. Offline rerender does not activate new semantic controls.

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
| context_mode | null -> bilingual | english, bilingual; interpretation/source_only require bilingual |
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

## 7. Resource and serving architecture

### 7.1 Registry and lifecycle

Version-1 registry: defaults -> selected JSON -> scoped environment -> supported explicit CLI overrides. `--model-resources` wins over `NEMOVOX_MODEL_RESOURCES`. TEXT_BASE_URL/TEXT_MODEL govern only built-in text_local; named other resources remain independent. The registry validates fields per adapter. Local model presence is not successful inference or lifecycle ownership.

| Role | Adapter | Additional supported fields |
|---|---|---|
| asr | moss_events | checkpoint_path, worker_python, device (cuda:0) |
| primary_translation | hy_mt3_worker | checkpoint_path, worker_python, device, manifest_path |
| fallback_translation | plamo_worker | same |
| translation_review | basalt_qwen4 | endpoint, engine_path, worker_python, runtime_config_path, runtime_cwd, checkpoint_path |
| visual_inspection | basalt_qwen4 | same; must share review fingerprint |
| speech_activity | firered_aed | checkpoint_path, worker_python, device (cpu) |
| source_overlap | pyannote_powerset | same CPU fields |
| source_challenger | whisper_challenger | same CPU fields |
| source_voice | wespeaker_embedding | same CPU fields |
| source_refinement | openai_chat | endpoint, api_key_env |
| text_translation | openai_chat | endpoint, api_key_env |

Every resource also has adapter/model and a named registry key. Selected specialist role rejects generic URL/model or named review/vision overrides on active review. Generic 8001 endpoint is not the selected reviewer. ASR/SWIFTU env and retired condensation/review bindings are not supported.

Lifecycle config v1 services mapping defaults empty; generic owned service fields unit (nemovox-*.service), startup_timeout_s (240; 10–900), stop_after_stage (true), min_free_vram_mb (0; 0–120000). Exact resource/model/endpoint/unit ownership markers required. Healthy unowned generic endpoint can be used without takeover. Selected MT/Basalt use separate transient contracts. Cooperative lock `NEMOVOX_LIFECYCLE_LOCK` defaults to ~/.local/state/nemovox/model-lifecycle.lock, with selected journal adjacent. Never replace lease authority to bypass active work. Measured free VRAM gates: 24000 MiB MT, 27000 MiB Basalt. Capacity is not permission to evict nonowned workloads. Every acquisition and release verifies ownership, resource identity and actual owned contexts.

### 7.2 Basalt JSON: fixed profile versus actual knobs

The complete [B0 template](../configs/qwen4-basalt.example.json) is version 2. Only eight engine keys are admitted adjustable within current source bounds. Set them between jobs, qualify the changed configuration, preserve actual runtime identity; ranges are not optimal combinations.

| Engine key | Default | Inclusive range |
|---|---:|---:|
| prompt-cache | 4 | 0–4 |
| prompt-cache-every | 16384 | 2048–65536 |
| prompt-cache-root | 2048 | 1024–16384 |
| checkpoint-pool-mib | 1024 | 256–2048 |
| vram-reserve-mib | 3072 | 3072–8192 |
| ram-reserve-mib | 4096 | 4096–8192 |
| ple-row-cache | 1048576 | 65536–1048576 |
| ple-inflight | 256 | 16–256 |

Other values enforced by basalt_runtime.py:

| Group | Fixed selected values |
|---|---|
| Engine | resident-experts=true, drafter=dflash2, spec=8, prefill=auto, ple-io=direct, conversation-cache-mib=0, conversation-cache-disk-mib=0, conversation-cache-min-free-mib=4096 |
| Model | exactly one alias=chat, gpu="0", kv=int8, max-context=262144, max-running=1, vision=dynamic, video-max-tokens=4096 |
| Decoding/defaults | reasoning-budget-tokens=2048, reasoning-effort=xhigh, answer-room=auto, fit-max-tokens=false, thinking-loop-tokens=256, temperature=0, top-p=1, top-k=0, grammar=true |
| Server | host=127.0.0.1, port=18081, debug=false, totals-file=off |

The model locator must resolve to the registered pack. Per-request reasoning controls are governed by the semantic/evidence stage, not merely the server defaults. Alternate PLE residency, draft length/backend, context/precision, parallel requests, persistent caches or remote endpoint require separately designed source change and qualification. Upstream features are not automatically admitted settings.

### 7.3 Runtime and physical attempt contract

One rolling snapshot captures actual engine, interpreter, vision companion, config, pack, ancillary server source/profile bytes, checkout commit/tree and installed dependency versions. `basalt_qwen4_rolling/v1` is an observed execution identity distinct from a configured registry fingerprint. Actual host bytes, not a permanent repository build pin. Identity continuity across review requests, acquisition/release and acoustic switches is mandatory. Hashes do not establish publisher authenticity or reproducible build.

Owned transient systemd unit starts only under shared lease, admitted free port, exact invocation/cgroup/process/listener, private config/home/log. Native POST requires positive request history/counter/log/owner correlation, full cached+uncached prompt and completion accounting, known native terminal and capacity. Wire end_turn alone is insufficient. Native length alone admits bounded automatic cap retry; HTTP errors, interrupted or otherwise unknown outcomes fail required review and poison the session.

Before dispatch canonical review persists `.<checkpoint>.basalt-inflight`. Durable positively verified `.<checkpoint>.basalt-terminal` is written before clearing intent. Surviving intent blocks same-directory review after process restart, runtime update or fresh flags. Preserve it and diagnostic evidence. This is not exactly-once logical checkpoint publication: a known native termination may precede logical progress persistence. Separate authorized fresh output is a new execution. Selected-unit journal recovery likewise requires proven dead owner and exact identity under lease, not deleting a blocker.

Owned release and review outcome are separate. gpu_restored verifies absence of owned contexts and release, not exact restoration of device-wide free memory. stage_completed concerns managed-body normal unfailed exit. Failed/unverified stages preserve private diagnostics. Native complete reasoning-token usage can be unknown; budget-reached events are not token counts. Native speculation and prefix reuse are actual measurements, not assumptions from flags. See [lifecycle](model-resources/LIFECYCLE.md) and [configuration](model-resources/CONFIGURATION.md).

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
| TranslationReviewConfig | profile=off, natural, en, context 5/4, batch 12, generic endpoint/model/fingerprint/api_key, timeout 180, cap 4096, schema true, temperature 0, low effort, openai_chat wire, thinking_budget=None, bilingual/160000, evidence budget 3, semantic_processing. Managed selected route overrides wire to basalt_messages, effort xhigh, budget 2048, minimum cap 8192 and timeout 600. |
| TranslationConfig | generic openai_chat/natural/en, context 6/4, batch 6, allow_adjacent_regrouping=true, connected_hypotheses=false, generic endpoint/model/fingerprint/credential, timeout 180, cap 8192, temperature 0, schema true, low effort. Ordinary selected pipeline chooses specialist and conditional joint hypotheses; generic fields do not override selected worker settings. |
| RefinementConfig | generic balanced, context 6/4, batch 6, audio_verification=false, endpoint/model/fingerprint/credential, timeout 180, cap 8192, temperature 0, schema true, low effort. Ordinary pipeline off; a field does not authorize unsupported native rewriting. |
| GlossaryConfig | characters, terms, notes, translation_examples |
| SubtitleConfig | Section 8.2 |
| ModelResource, OwnedService, StudioConfig | Sections 7 and 9.3 |

Code-level design surfaces include MOSS capacity and grammar, source-recovery thresholds, connected nomination, context/advisory projection, proposal/comparator findings and evidence admission, native ownership and capacity, deterministic display partition/overlap. They require source/test changes where no admitted public setting exists. Do not treat invariant checks as optimization knobs.

## 10. Failure and measurement boundaries

| Failure / observation | Required response |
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

Current Basalt B0 route deployed at #62 after independent Central/Codex review and merged-main host verification (764 non-GPU, 64 separate Studio tests) and actual French CLI/Japanese deployed Studio witnesses. Original four-arm screening failed strict replacement: B0 three paired material regressions versus N0, no new critical regression, 1.0148x integrated cost, lower sampled owned VRAM. Extended budgets did not establish integrated superiority. Strategic selection and residuals accepted by operator. This is not general semantic noninferiority. Deployment observed 38 successful native requests, speculative acceptance 34850/45944, zero natural cache reuse. Earlier synthetic cache reuse was demonstrated. These are dated evidence at actual identities, not guaranteed performance or current process status. See [final deployed acceptance](https://github.com/fvanevski/nemovox/issues/62#issuecomment-7490223213).

| Mechanism | Disposition |
|---|---|
| MOSS, specialist MT, owned Basalt text/visual review | Selected operational route; semantic limitations remain |
| Conditional acoustic recovery / optional voice | Operational bounded mechanism when configured; not universal source truth |
| Semantic interpretation, adjudication, conditioning, projection, meaning contrast, explicit envelopes and preservation | Engineering-qualified opt-in; marginal benefit and default promotion not established |
| Budget-limited comparison | Current bounded policy; positive incremental benefit unestablished |
| Separation | Research-only |
| Generic text/refinement | Explicit independent roles, never review fallback |
| Hy graph diagnostic and Basalt parameter alternatives | Development controls, not other qualified defaults |
| Auto ASS / deterministic display / offline rerender | Selected delivery mechanisms; actual readability/geometry limitations remain |

For future plans identify earliest demonstrated failure: missed evidence, primary MT, proposal elicitation, comparative discrimination, selection, context binding, protocol or display. Freeze case/owner and settings, matched alternatives and source observations as applicable; predefine material criteria, cost/stop bounds and novel independent validation. Preserve negative results. Distinguish capability, elicitation, integration and default-quality promotion.

Promising hypotheses (not approved new tasks): diagnose zero natural prefix reuse against actual prefix/session geometry before cache tuning; investigate criterion collapsing and why adequate proposals are rejected; evaluate explicit stage budgets and evidence allocation on marginal delivered benefit and whole-stage cost; investigate source recovery with independent acoustic controls; evaluate rendering with fixed selected English and actual pixel/lineage evidence. Retain accepted baseline, avoid witness-specific patches and unknown-replay workarounds. Provide reusable schema-verified evidence export in future applicable development instead of guessed fields.

## 12. Operating and historical documentation

[README](../README.md) is current entry point; [AGENTS](../AGENTS.md) governs development. Detailed current guides: [model resources](model-resources/CONFIGURATION.md), [lifecycle](model-resources/LIFECYCLE.md), [semantic controls](model-resources/SEMANTIC_CONTROLS.md), [native dialogue](source-reconstruction/NATIVE_DIALOGUE.md), [source recovery](source-reconstruction/SOURCE_RECOVERY.md), [Studio architecture](gui/ARCHITECTURE.md), [workflow](gui/SUBTITLE_WORKFLOW.md), [outputs](gui/STUDIO_OUTPUTS.md). Historical issue handoffs, validation/evaluation and continuation records are dated evidence; their old backend names, exact source, commands and task authority must not be applied to current main.

Development: exact source/import identity, compile and diff checks, `PYTHONPATH=src:. python -m pytest -m "not gpu" -ra` in actual project interpreter, separate Studio interpreter and locked frontend tests/build if affected. Live model qualification is separate. Documentation-only changes do not constitute a new deployed runtime or justify gratuitous model inference.

# NemoVox

Local recording-level multilingual dialogue recognition and English subtitle generation. NemoVox preserves native timed speaker-attributed events, translates with dedicated local models, optionally reviews English in recording context with targeted audiovisual evidence, and renders SRT/ASS without another condensation model pass.

**Accepted operational route:** MOSS → configured selective source recovery → Hy-MT3 FP8 → objective failure-only PLaMo NVFP4 → owned NInfer native Messages review → deterministic SRT/ASS. [#67 NInfer transition accepted](https://github.com/fvanevski/nemovox/issues/67#issuecomment-7523222263); [#70 Studio/delivery accepted](https://github.com/fvanevski/nemovox/issues/70#issuecomment-7537042677). The strategic transition does not establish independent semantic superiority. Basalt #62 is historical. No dual execution path.

**Development and design reference:** [Application architecture, stage contracts and comprehensive control inventory](docs/ARCHITECTURE.md). It distinguishes supported job/host knobs, opt-in mechanisms, Python-level settings and fixed implementation policies.

## Capabilities

| Function | Current design |
|---|---|
| Recognition | MOSS native recording events, observed segment intervals, anonymous recording-local speakers; no routine chunk stitching or forced word alignment |
| Source quality | Geometry assessment; conditional CPU/acoustic source recovery with complete configured roles and original media; immutable native ledger and separately admitted interpreted source |
| Translation | fr/ja/zh to English via Hy-MT3, one bounded PLaMo recovery batch for objectively failed required generation; English-to-English bypass |
| Review | Balanced contextual English review by default for specialist MT; source-first proposals, exact shared-fidelity comparator, deterministic selection and ownership guards |
| Evidence | Bounded visual scenes/captions and targeted same-MOSS acoustic observations, source-cited advisory context |
| Connected units | Bounded adjacent-event translation alternatives, whole ordered allocation and preserved source ownership |
| Delivery | Phrase-aware SRT/ASS, measured auto ASS positioning, separate source/display timing and per-format lineage |
| Studio | Local media browsing/upload/public URL, contract import, transcription/translation/subtitle tasks, preview, history, logs and selective host exports |
| Continuation | Exact compatible checkpoints, inference-free offline rerender, fail-closed unknown-native-attempt protection |

The application is local and single-user, targeting the best defensible, comprehensible, coherent and cogent English rendering of the story supported by imperfect dialogue. Natural contextual reconstruction, condensation and adaptation are legitimate; exhaustive source fidelity, exact word timing and named speaker identification are not objectives. Preserve native source evidence, recoverable material meaning, useful speaker distinctions and readable display. The #76 consolidation retires generic text translation and imported-contract source rewriting; the canonical reasoning path is owned Qwen4 native review/vision. Specialist FR/JA/ZH-to-English translation and English passthrough remain supported. CLI source-only bypass remains explicit and requires review off. Optional semantic mechanisms are off by default; source separation remains research-only.

## Requirements and configuration

Use actual installed local assets and compatible interpreters. Example paths are provisioning targets, not evidence of installation.

- Python >=3.12 for the application; base dependencies OpenAI client, HTTPX, PyYAML. Isolated model-compatible workers, separate Studio FastAPI/Uvicorn environment and Node/npm frontend.
- FFmpeg/ffprobe, native libass and fonts for measured ASS placement.
- Local MOSS checkpoint/worker, selected Hy-MT3/PLaMo runtime and authenticated private specialist manifest, local NInfer executable, configuration and model pack.
- Linux user systemd session, common cooperative lifecycle lease and measured GPU capacity. Selected MT requires 24000 MiB free, NInfer 27000 MiB. Single RTX 5090 32 GiB is the qualified host, not a hardware guarantee.
- Optional CPU source-evidence roles/checkpoints only when configured. No implicit model downloads, CPU downgrade or unrelated workload eviction.

Configure [model resources](docs/model-resources/CONFIGURATION.md) and [lifecycle](docs/model-resources/LIFECYCLE.md) using [registry example](configs/model-resources.example.json), [NInfer TOML example](configs/qwen4-d7-vl.example.toml), and [lifecycle example](configs/model-lifecycle.example.json). Select actual absolute paths in ignored private local configs (0600); use credential indirection, not committed credentials. The selected specialist manifest has an exact admitted digest; do not synthesize an admission record.

From repository root in the already provisioned project interpreter:

```bash
export NEMOVOX_MODEL_RESOURCES="$PWD/configs/model-resources.local.json"
export NEMOVOX_LIFECYCLE_CONFIG="$PWD/configs/model-lifecycle.local.json"
export PYTHONPATH=src:.
python -m nvidia_transcribe.cli --help
python -m nvidia_transcribe.cli generate-subtitles --help
```

Explicit `--model-resources PATH` wins over registry environment selection. These commands do not start models or qualify their availability.

### NInfer selected profile

The canonical translation_review and visual_inspection roles share exact ninfer_qwen4 identity at owned loopback `http://127.0.0.1:18082/v1`, alias chat. Operator-managed NInfer D7-VL: Neroued Qwen4-35B-A3B pack, DFlash2 full/adaptive draft 7, INT8 KV, FP32 linear state, disk PLE, context 262144, vision enabled, one active request, 3 GiB memory headroom, prefix reuse with checkpoint interval 16384 and no host cache. Use the actual installed TOML as a template; see `configs/qwen4-d7-vl.example.toml`. Each owned session derives a private configuration with its own authentication key and dedicated port, never the resident host LLM route on 8001. Explicit bounded greedy Messages controls override server generation defaults. The application preserves its conservative answer reserve and never silently falls back.

## CLI workflows

Use actual spoken language and audio-only ordinal for fresh media. Commands below assume the configured environment above.

```bash
# Full ordinary subtitle job
python -m nvidia_transcribe.cli generate-subtitles episode.mkv \
  --source-language ja --audio-stream 0 --output-dir outputs/episode

# Recognition only
python -m nvidia_transcribe.cli process-media episode.mkv \
  --source-language ja --audio-stream 0 --output-dir outputs/recording

# Retained native recording, with original media for adaptive evidence
python -m nvidia_transcribe.cli generate-subtitles episode.mkv \
  --recording-contract outputs/recording/recording.contract.json \
  --output-dir outputs/subtitles

# Non-destructive native geometry assessment
python -m nvidia_transcribe.cli assess-source \
  --recording-contract outputs/recording/recording.contract.json \
  --output-dir outputs/assessment

# Explicit CPU acoustic activity assessment (requires configured role)
python -m nvidia_transcribe.cli assess-source episode.mkv \
  --recording-contract outputs/recording/recording.contract.json \
  --activity --output-dir outputs/activity

# Primary-only translation
python -m nvidia_transcribe.cli generate-subtitles episode.mkv \
  --source-language ja --translation-review off --output-dir outputs/primary-only

# Text-only English review, without new supplementary media observations
python -m nvidia_transcribe.cli generate-subtitles episode.mkv \
  --source-language ja --review-evidence off --output-dir outputs/text-review

# Offline render from admitted translated output
python -m nvidia_transcribe.cli generate-subtitles \
  --re-render --output-dir outputs/episode --ass-layout raised_main
```

Original media must be explicitly supplied for adaptive evidence; contract-only imports do not follow arbitrary embedded source paths. Native source recovery continuation may bind the original working output location; preserve a separate backup instead of relocating path-bound crop state. Use a separate output root for independent experiments.

Compatible completed work is reused by default. `--fresh` and `--fresh-translation` request respective recomputation; they do not bypass a surviving native-attempt intent (including retired Basalt uncertainty). Unknown HTTP/transport/native outcomes fail closed and preserve private unresolved metadata. Only known native length allows bounded completion-cap retry; defined completed-response structural recovery is separate. Offline rerender uses admitted translated contract/observations, not newly supplied semantic controls. Incomplete current specialist translation blocks stale offline delivery.

## Browser Studio

React/Vite frontend, local FastAPI API, one-job CLI-owned queue. No GPU workers loaded into the web process. Use the same configured resource registry and separate Studio interpreter. Build from web/ with npm ci, npm test, npm run build when provisioning or changing frontend inputs.

From repository root, after provisioning the actual interpreters and frontend:

```bash
export NEMOVOX_CLI_PYTHON="$PWD/.venv/bin/python"
export PYTHONPATH="$PWD/src"
.venv-studio/bin/python -m uvicorn nvidia_transcribe.studio_api:app \
  --host 127.0.0.1 --port 8765
```

Open http://127.0.0.1:8765. Use the existing deployed user service instead of starting a competing copy. Configure NEMOVOX_MEDIA_ROOTS, NEMOVOX_EXPORT_ROOTS, NEMOVOX_STUDIO_JOBS and NEMOVOX_STUDIO_UPLOADS as needed. Local root-restricted media and export paths; internal job artifacts remain separate from selected host exports. Keep one Uvicorn worker and loopback-only operation. This is not a hardened authenticated LAN/public service. Status/startability is not completed inference proof. See [Studio](web/README.md), [architecture](docs/gui/ARCHITECTURE.md), [workflow](docs/gui/SUBTITLE_WORKFLOW.md) and [outputs](docs/gui/STUDIO_OUTPUTS.md).

## Controls and optional mechanisms

| Setting | Ordinary default | Alternatives |
|---|---|---|
| Source quality | auto | on/off; full recovery requires configured roles and original media |
| Translator | specialist | none explicitly (CLI source-preserving bypass, review off) |
| Source preservation | deterministic | no independent source-rewrite model |
| Style | natural | literal, expressive |
| English review | balanced | conservative, expressive, off |
| Context | bilingual, 160000 UTF-8 bytes | english, context budget, advanced before/after and batch controls |
| Evidence | auto, 3 requests per batch | off or 0–12; visual frames 3–8 (6), visual thinking 1024–4096 (1024) |
| Glossary | none | YAML/JSON or comma-separated terms, advisory |
| ASS | auto, 3 lanes | standard/raised_main, 2 or 3 lanes, opaque box |
| Display | 42 chars, 2 lines, 1.2–6.5 s | CLI limits and Python-level rendering settings |
| Output | srt,ass | requested formats, stem, sidecar directory and explicit overwrite |

Ordinary managed proposal xhigh/2048 thinking/8192 output, bounded length retry 16384; comparison xhigh/1024/8192. Request-level budgets must leave the application answer reserve plus closure allowance. Native attempts, full usage and terminal state reconcile before acceptance. Exact complete thinking count may be unreported.

[Semantic controls](docs/model-resources/SEMANTIC_CONTROLS.md): `--semantic-config PATH` or Studio advanced semantic JSON. Version 1 supports optional source interpretation, one/two hypotheses, source-supported adjudication, separate proposal/comparison conditioning, primary preservation on unresolved adjudication, provisional English masking, meaning contrast, context/batch overrides and per-stage envelopes. Default/empty config introduces no optional stage. Slice 9 candidate adds global/progressive catalog, reconciliation, preferred selection, source/local comparison exposure and bounded smoothing; the ordinary native material-narrative policy is revised independently. See the semantic controls for exact fields; candidate status is not deployment. These engineering-qualified knobs do not establish superior quality. See [full control inventory](docs/ARCHITECTURE.md#9-complete-public-control-inventory) for dependencies, public versus internal options, engine settings and research-only mechanisms.

The reviewer assesses explicit occurrence-owned evidence need and source-cited discourse terms. Visual literal captions and scene observations are distinct; same-MOSS acoustic crops are alternative observations. None rewrites canonical source. Exact shared-fidelity findings compare the primary and proposed English; application-derived selection is guarded. A changed complete group with all nominations skipped solely by batch budget can complete limited comparison with explicit missing-evidence receipt. Mixed/failed evidence follows existing deferred policy. No repeated budget resets on continuation.

## Outputs and provenance

Native recording contract, raw generation and source transcript remain separate from interpreted source and English. Full jobs may retain source-quality.json, canonical-source.contract.json, refined.contract.json, translation.checkpoint.json, translation-review.checkpoint.json, translated.contract.json, presentation.observations.json, requested SRT/ASS and subtitles.metadata.json. Artifact existence is not job success.

Primary MT and selected English are distinct from source text. Native/effective source geometry, connected allocation and display intervals retain separate lineage. Auto ASS measures actual blocks through libass and uses bounded picture/caption candidates; unknown geometry/captions, overflow and timing uncertainty are diagnosed. SRT is independently scheduled. Explicit operator viewing overlay is separate display authority, cannot rewrite evidence-bound interpreted source. Current render manifest governs requested emitted basenames; old files cannot silently substitute for missing current formats.

Studio retains internal artifacts and optional exports with separate copy receipts. Preserve raw private evidence and never commit natural dialogue, reasoning, private media, weights or secrets.

## Development and quality

Follow [AGENTS.md](AGENTS.md) and [application architecture](docs/ARCHITECTURE.md). Run `PYTHONPATH=src:. python -m pytest -m "not gpu" -ra` in actual project interpreter, separate Studio tests in Studio interpreter, compilation/diff checks and locked frontend tests/build when affected. Bind actual code/import/model identities; live worker qualification is separate.

The accepted #67 NInfer deployment and #70 Studio/delivery update are documented in [#67 final acceptance](https://github.com/fvanevski/nemovox/issues/67#issuecomment-7523222263) and [#70 final acceptance](https://github.com/fvanevski/nemovox/issues/70#issuecomment-7537042677); earlier #62 results remain historical. #68 cache research and #69 budget research closed with tested treatments nonpromoted and specific hypotheses deferred; no automatic cache/budget changes. Semantic review remains fallible even with valid transport/selection. [Functional requirements and proportionate admission](AGENTS.md#development-contract-functional-requirements-and-proportionate-admission) governs future constraint design: protect meaningful invariants, avoid unnecessary model bookkeeping and narrow rejection of independently valid output. This is prospective development policy, not a claim that existing runtime validators changed. No quality or current-process guarantee about an uninspected host.

## Documentation map

- [Application architecture and all control surfaces](docs/ARCHITECTURE.md)
- [Model resources](docs/model-resources/CONFIGURATION.md), [lifecycle](docs/model-resources/LIFECYCLE.md), [semantic controls](docs/model-resources/SEMANTIC_CONTROLS.md)
- [Native dialogue](docs/source-reconstruction/NATIVE_DIALOGUE.md), [source recovery](docs/source-reconstruction/SOURCE_RECOVERY.md)
- [Studio](web/README.md), [Studio architecture](docs/gui/ARCHITECTURE.md), [workflow](docs/gui/SUBTITLE_WORKFLOW.md), [outputs](docs/gui/STUDIO_OUTPUTS.md)
- [Development contract](AGENTS.md)

Historical issue handoffs and qualification/evaluation/continuation records preserve the evidence and authority of their original campaigns. Their earlier model choices, source heads, commands and test counts are not current operating instructions or authorization to execute. Use current architecture and exact source for new plans.

Studio retained jobs now support read-only native comparison inspection (current compatible checkpoint), explicit missing/incompatible states, and separate inference-free offline delivery jobs. Use the existing CLI --re-render route for offline generation; --target-cps exposes the existing scheduler target without changing its default. See docs/gui/STUDIO_OUTPUTS.md for preservation and retention boundaries.

[Issue #73](https://github.com/fvanevski/nemovox/issues/73#issuecomment-7573226888) completed scoped deployment of narrative situation descriptions, global/progressive construction, optional retrospective reconciliation, staged selection and continuity smoothing; optional mechanisms remain off by default. See [architecture](docs/ARCHITECTURE.md#63-narrative-situation-model-research-direction-not-production) and [semantic controls](docs/model-resources/SEMANTIC_CONTROLS.md). Historical quality/cost failures remain failures, and further optimization is deferred. Private reference QC is evaluation-only; the historical Qwen3.8 assessor has no live entrypoints. [Issue #76](https://github.com/fvanevski/nemovox/issues/76) consolidates remaining generic application routes. Qualification and activation are separate; see the configuration migration instructions before deploying this source.

For the #78 practical source-grounded candidate, use the existing semantic configuration JSON with `{"version":1,"staged_selection":true,"comparison_context":"practical"}`. See [semantic controls](docs/model-resources/SEMANTIC_CONTROLS.md#78-practical-source-grounded-comparison-opt-in-candidate). This is opt-in candidate functionality, not a default switch or a qualified natural-media result.

### Automatic guarded subtitle dwell

The #86 candidate evaluates schedule-aware dwell automatically in
`generate-subtitles`, including offline rerender. Both SRT and ASS must be
requested. Advanced overrides `--no-schedule-aware-dwell` (off) and
`--schedule-aware-dwell` (request when admissible) never bypass the guards.
Studio and its API use the same policy: omitted/null is automatic, false is
off, true is request when admissible. The compositor may redistribute
centiseconds within an isolated coarse-text partition only when both ordinary
physical schedules agree and peak reading pressure improves by at least 1 CPS
without creating a new warning crossing. It preserves selected words, original
owner/source timing, first onset, final horizon, lanes and region policy. Initial
estimated allocation bounds remain provenance, not revised acoustic timing.
Joint, overlapping, ambiguous, infeasible, capped or unmeasured automatic
placement cases keep the ordinary schedule. No extra model calls are made.
The schedule_aware_dwell metadata records examined owners, work bounds and decisions; adaptive_admission summarizes actual applications and bypasses.

### Automatic protected English SRT line constituents

The English SRT formatter automatically avoids selected title/name,
auxiliary/negation and numeric/unit line breaks when a guarded alternative
exists. Advanced overrides `--no-constituent-srt-lines` and
`--constituent-srt-lines` (API false/true; omitted/null automatic) remain
available for deliberate comparison or troubleshooting. The renderer changes only an already feasible
two-line SRT cue when a feasible alternative exists, preserving words,
cue times, line count, ownership and ASS delivery. If no eligible
alternative exists, retain ordinary wrapping. This option is independent
of schedule-aware dwell and supports offline re-rendering without model
acquisition. New rerenders default to the current automatic policy rather
than copying historical mechanism switches. The retained English is unchanged. This is a constrained line-break
preference, not a player-specific pixel measurement or general parser.

### Optional caption-gap diagnostics and primary display budgets (#80)

Both use the existing CLI `--semantic-config` JSON or Studio advanced
semantic-processing controls. In the #86 candidate, caption advisory is
automatic (omitted/null), while pressure conditioning is still explicit
default-off.

- Caption advisory reports at most 16 qualifying uncovered
  caption frame seeks from already acquired, row-bound visual observations.
  It does not request additional vision/acoustic inference, scan the recording,
  claim missing speech, or change source, timing, ownership or English. Speech
  is explicitly unverified; a caption may persist after speech. Inspect the
  report's `advisory_gap_candidates` or the first page of Studio's review
  inspector. Empty results mean no eligible point in existing observations,
  not complete speech coverage. Compatible review checkpoints can be reused
  when toggling this report-only option. Native positive coverage frequency
  is unknown; deterministic fixture qualification is distinct from actual
  acquisition. Automatic mode abstains without observed visual receipts;
  false opts out; true requests evaluation on an admissible native review
  route. No additional request or checkpoint identity change. Empty findings
  do not occupy the ordinary inspector; the report records admission status.
- `"primary_pressure_conditioning": true` requires active bilingual native
  specialist review with `"staged_selection": true`,
  `"comparison_context": "practical"`, source interpretation and continuity
  smoothing off, schedule-aware dwell enabled, and both SRT and ASS.
  A bounded temporary primary render supplies an optional character budget
  for at most eight isolated single-event owners in at most 2,000 rows when
  both formats have the same physical interval and residual pressure is
  material. Connected or otherwise ineligible owners bypass. This conditions
  the existing proposal; it is not a new rewrite stage or hard semantic cap.
  Preserve material meaning and existing selection/veto/receipt authority.
  Actual delivery may improve, stay unchanged, or occasionally worsen:
  the frozen test had two clear meaning-preserving gains, one qualified
  physical gain, two eligible no-change cases and one protected-case
  increase from 28.89 to 30.56 CPS, with no established material meaning
  loss in that adverse case. The original protected-case gate failed.
  This reversible opt-in offers situational utility, not guaranteed reading
  speed or general semantic superiority. Disable it to return to ordinary
  review. No default activation, new automatic acquisition, or material
  semantic risk waiver is implied.


### Adaptive semantic assistance (#93 candidate)

Ordinary native bilingual review can use application-managed semantic
opportunities without an advanced JSON file. Use
`--adaptive-semantics off` for the ordinary baseline, or select **Ordinary
baseline** in Studio. Explicit advanced semantic controls take precedence.
See [canonical semantic controls](docs/model-resources/SEMANTIC_CONTROLS.md)
for the measured pressure, source-context and bounded interpretation rules,
protected authority and remaining limitations. Issue #97 adds automatic
measured allocation relief within balanced/expressive nonliteral English
review, with both formats and schedule-aware dwell admitted. Positive typed
adequacy and actual protected geometry are required; no extra model stage.
The final reconciliation preserves independent semantic repairs and withdraws
unprotected physical-only preferences. Explicit offline changed-context
rendering keeps selected English but does not renew physical qualification.
See [the integration ledger](docs/ISSUE_97_INTEGRATION.md) for scoped evidence,
bypasses, costs and unresolved semantic/generalization limitations. This is a
qualified mechanism candidate, not a claim of universal or deployed superiority.

### Execution attribution

Ordinary CLI and Studio output records compact execution provenance alongside existing semantic receipts. See [job-bound execution provenance](docs/gui/EXECUTION_PROVENANCE.md) for attribution scope, continuation, privacy and historical limitations.


### Explicit embedded source routes (experimental)

Audio-first remains the default. For admitted local Matroska/WebM media, the
`generate-subtitles` command and Studio expose two explicit alternatives:

- `--source-route supplement --subtitle-stream N`: MOSS remains the native
  source; the selected written track contributes bounded, complete-owner
  advisory context to English review. Review must be enabled.
- `--source-route subtitle --subtitle-stream N`: translate the selected
  editorial cues directly, without acquiring ASR. Speaker attribution,
  spoken dialogue completeness, edition equivalence and speech synchronization
  are unknown; packet-derived cue times are not measured speech times.

`N` is the global container stream index, not the subtitle ordinal; use
`--audio-stream` for the audio-only ordinal and specify `--source-language`
as zh, ja or fr. Select an actual matching-language ASS or SubRip stream.
The initial operating class requires zero stream origins and rejects
unsupported role metadata; subtitle-led rejects unnormalized, overlapping,
multilayer or role-hinted cues rather than silently dropping them. Supply a new
output directory for each source route/track. Exact same-route continuation
and offline rerender are supported by retained source receipts; use the media
and explicit route for new translation, not an editorial contract as native
recording input. No automatic fallback or track selection.

These routes use the existing specialist MT, review and subtitle renderer.
Advanced semantic processing is not admitted in the initial embedded-route
class; automatic native semantic augmentation remains on the audio-first
route. The experimental routes are not evidence of improved speech
reconstruction or complete coverage. Live semantic qualification is separate.

# AGENTS.md — Nemovox local development and evaluation

## Development Contract: Clean Forward Development

Nemovox is a pre-release personal-use application. The operator's development
objective is one clean, efficient, usable current application, not a collection
of historically compatible incarnations. This section governs future design,
implementation, test selection and evaluation; it supersedes earlier
compatibility/fixture-retention instructions in development handoffs and
historical evidence documents.

- No historical implementation, schema, fixture, output, model choice, CLI alias,
  configuration option, intermediate revision format, or previous run has a
  mandatory retain status merely because it previously existed or passed tests.
  When a design is superseded, remove the obsolete implementation and all
  consumers, tests, fixtures, flags, documentation and configuration that exist
  only to support it. Do not retain a compatibility shim, legacy mode, duplicate
  pathway or migration system unless it has a concrete current use or the
  operator explicitly chooses it. Existing tests for valid current behavior
  remain requirements; replace obsolete tests with coverage of the successor's
  actual invariants, never weaken tests to conceal a regression.
- Optimize for fluent, concise, readable target-language subtitles preserving
  intended meaning, consequential polarity, facts, narrative chronology and
  meaningful speaker distinctions. Verbatim source-word fidelity, exact
  word-level timing and complete recovery of immaterial background speech are
  not objectives. Natural restructuring and condensation are legitimate.
- Converge on one normal CLI/Studio workflow: ASR with source/timing evidence,
  cheap detection of material uncertainty, bounded contextual reasoning and
  selective independently supported acoustic (and when useful audiovisual)
  adjudication, canonical source events, dedicated translation, lightweight
  contextual English review, and rendering. Ordinary use must not require
  hand-authored episode-specific review dossiers or historical revision trees.
  This is the target architecture, not a claim that it is already integrated.
  This single workflow may contain explicitly configurable, composable general
  mechanisms with shared stage implementations and validated dependencies;
  disabled mechanisms must preserve baseline behavior and avoid unnecessary
  resource acquisition. Do not fabricate acoustic evidence, speaker identity,
  source speech, timing, or model receipts. Keep unresolved consequential
  uncertainty explicit.
- Keep original model observations, current-run input identity and selected
  source/MT/review evidence only to the extent needed for current correctness,
  reproducibility, useful diagnostics and honest quality assessment. These are
  current-run invariants, not requirements to retain outputs of superseded
  experiments forever. Current-version resume/rerender can remain useful;
  cross-version job/checkpoint compatibility is not required. Incompatible
  cached state must be invalidated or regenerated, not silently reused.
- Qualify the actual current code/config/model state from fresh inputs in a
  clean workspace after substantive consolidation. Historical runs may explain
  failure mechanisms, but are not current acceptance evidence, mandatory
  golden output, or a basis for continued design without fresh confirmation.
  Remove superseded development evidence from the active working tree and
  evaluation corpus; no requirement to maintain a parallel historical archive.
  Do not rewrite shared Git history. Scope physical deletion to identified
  disposable project-generated development artifacts; never infer permission
  to delete original media, models, user library outputs, user configuration,
  unrelated repositories, active jobs, or unrelated services.
- Implement broadly applicable mechanisms, not episode-specific patches.
  Maintain one canonical implementation of each function, shared by CLI/Studio
  and applicable configurations. Domain-specific competence or applicability
  limits are legitimate, but use general contracts and admission constraints,
  not witness-specific rules, special-case bypasses, duplicate pipeline paths,
  or historical experiment bundles. Expose meaningful stage, policy, context,
  resource and inference controls rather than historical variant names. A
  failing example is not dispositive against a useful evidence channel;
  evaluate cross-scenario benefit, regression risk and cost. Use complete
  preceding and following dialogue at adaptable scene scale, variable audio
  crop geometry, independent acoustic hypotheses and visually observed
  source-language captions where useful. Preserve the distinction between
  lexical meaning, occurrence, timing and speaker evidence. Configurable
  bounds are resource controls, not assumed universally optimal chunk sizes.
- Consolidate substantive work in appropriately sized changes on the existing
  branch/PR. Central owns architectural decisions and implementation; local agents
  perform host integration and bounded mechanical cleanup from an explicit
  reviewed inventory. No serial historical replay campaign, artificial
  exact-output preservation gate, or test-count target.

## Development Contract: Evidence-Driven Experimental Refinement

This contract applies to all empirical mechanism and model-quality development
across ASR, source/evidence interpretation, translation, comparative review,
terminology, selection and delivery. It complements Clean Forward Development
and governs future handoffs, including those whose older stop language might
otherwise imply automatic mechanism rejection.

- Distinguish capability (can the model/system perform the operation?),
  elicitation (does the mechanism reliably obtain the useful result?), and
  integration (does the application faithfully validate, select and exploit it?).
  Localize the earliest demonstrated failure. An engineering-failed
  implementation must not be integrated; lack of default-quality benefit does
  not itself disprove its underlying mechanism. Retain separately demonstrated
  component benefits and uncertainty.
- Before execution, Central predeclares the testable hypothesis, changed
  causal boundary, exact controls and candidate, frozen representative
  positive/negative/ambiguous cases, appropriate novel/independent validation,
  material acceptance and cost bounds. Preserve source, evidence, actual
  alternatives, model/runtime settings and decision ownership except for the
  declared intervention. Distinguish exposed specimens from independent
  controls, repeated observations from independent support, and reference
  witnesses from source truth. Freeze generation outputs before reference
  assessment; never feed destination references or case-specific answer keys
  into generation.
- For each owned decision or complete atomic allocation, retain enough
  original request/schema/response, provider-reported reasoning when available,
  decoded response, exact inputs, observation/ownership and receipt identities
  to independently reconstruct the outcome. In the private evaluation record,
  assess source meaning and alternatives separately before inspecting model
  explanations where practical. Record explicit intended choice if established,
  final categorical decision and rationale, agreement/disagreement/unknown,
  mapped and selected output, veto/rollback, terminology or other derived
  admissions, actual delivered output and lineage where exercised, materiality,
  first demonstrated failure boundary, competing explanations and uncertainty.
  Distinguish missing evidence from negative evidence. Provider reasoning is
  not independent source evidence or privileged knowledge of internal
  computation; do not infer intention from ambiguous text or edit observations
  to fit an explanation. The diagnostic record is separate from production
  decisions; no required extra checker call, universal schema expansion or
  unbounded logging/retention simply to fill a report.
- For a negative, mixed or inconclusive result, preserve original failures and
  useful unaffected evidence, distinguish demonstrated facts from hypotheses,
  and evaluate concrete attributable interventions with expected benefit,
  discriminating tests, incremental cost and risks. Central may authorize
  further bounded refinement, including model-facing representation, response
  vocabulary/structure, evidence projection or inference settings when
  justified. Isolate changes and protect positive controls; use appropriate
  novel validation and requalify invalidated evidence. No serial tuning to known
  reveals, retries for favorable stochastic outcomes, unrelated campaigns,
  weakened gates or retrospective acceptance changes. Local agents must stop
  unauthorized semantic remediation and return diagnostic evidence; that stop
  does not prohibit subsequent Central-directed research.
- Mechanisms with a defensible functional purpose and reasonable potential
  utility should be retained as configurable, opt-in capabilities once
  engineering-qualified. Empirical evaluation determines appropriate
  conditions of use, default activation and further refinement, rather than
  serving solely as a binary inclusion/exclusion gate. This operator-approved
  principle (2026-12-05, roadmap #57 and issue #60) governs prospectively.
  Separate engineering qualification (mandatory), functional plausibility,
  and default-operation qualification. Record implementation disposition
  (default-qualified, opt-in operational, research-only/revise, or rejected/
  deferred), scoped mechanism evidence (supported/promising/inconclusive/
  unsupported), and research direction (continue/defer/discontinue) separately.
  Lack of aggregate improvement in a tested configuration alone is not grounds
  to discard a general mechanism. Distinguish the last accepted deployed
  control from the operator-authorized target default allocation. Preserve
  the deployed control until representative semantic/cost qualification and
  separate activation authorization support change; do not revoke a selected
  target allocation solely because subsequent optional treatments fail.
- Opt-in features require explicit activation, documented supported
  applicability and dependencies, reversible configuration, bounded resources,
  independently assessed semantic risks and ordinary operational/integrity
  qualification. Do not imply empirical superiority or confer canonical source
  or unqualified model decision authority by opt-in status. No invalid
  combinations, silent substitution, weakened invariants or bypassed gates.
  Retain effective settings and sufficient private current-run stage/decision
  receipts to make live-use failures reproducible for bounded future evaluation;
  live observations generate hypotheses, not independent source truth or
  automatic qualification. Avoid unbounded logs and public private evidence.
- Continue refinement only where a supported, testable and proportionate
  intervention remains within scope; seek operator approval for material
  architecture, scope, budget or acceptance changes. End on qualified
  acceptance or reasoned deferral/discontinuation, not an arbitrary attempt
  limit. Privacy, lifecycle, exact-head, security, source/ownership and
  deployment gates remain mandatory. Preserve durable findings even if an
  experiment is not merged. Integrate justified engineering-qualified features
  through the canonical workflow, without retaining obsolete implementations
  or every historical artifact. Reject or defer unsound, unsafe, unjustified
  or engineering-unqualified mechanisms; no obligatory shipping PR for them.

## Workspace Boundaries
- This repository (normally `/workspace/nvidia-transcribe`, but isolated worktrees are supported) is the Nemovox development workspace. Recording recognition uses the local MOSS native-event worker, configured by role.
- **Do not modify `/workspace/pyannote`** or install dependencies into `/workspace/pyannote/.venv`. Treat `/workspace/pyannote` and its outputs as read-only reference material.

## Local GPU & Runtime Boundaries
- Host GPU: single NVIDIA RTX 5090 (32 GB VRAM, Blackwell sm_120).
- Do not stop, restart, or unload external GPU services automatically. Check `nvidia-smi` before GPU runs.
- Use the repository's dedicated interpreter for orchestration and isolated workers for MOSS, selected specialist MT and optional CPU acoustic assessment. Admit the exact model assets, code, runtime and device; never download implicitly or substitute CPU for CUDA.
- MOSS performs a recording-level request; explicit spoken language is required. Do not invent lexical timestamps or speaker identities. No automatic smaller-window retry.

## Provenance & Evaluation Rules
- Preserve source-language transcription and original Unicode text verbatim alongside any English translation; never overwrite source transcripts with translations.
- Bind current-source quality decisions to the exact recording ledger and separate acoustic observations. Canonical source may differ from ASR only with positive observation support; preserve prior hypotheses and expose unresolved ambiguity. Do not equate same-model repeat observations with independent-model or human confirmation.
- Convert excerpt-relative timestamps to absolute media timestamps using recorded crop offsets (`source_offset_s`).
- Never fabricate missing timestamps, confidence scores, or speaker mappings.
- Keep CPU-only unit tests strictly separated from live GPU inference tests (`-m "not gpu"`).
- For bounded meaning-first QC use the selected owned Basalt native Messages client (`wire_protocol="basalt_messages"`), explicit JSON Schema, disabled thinking or a bounded positive budget with automatic answer reserve. Correlate each physical request with native terminal history, counters and private log evidence. Never silently fall back to a generic endpoint, unbounded thinking or replay of an ambiguous request.
- For isolated-worktree CPU and Studio tests, run from the candidate root with `PYTHONPATH=src:.` and the intended interpreter via `python -m pytest` (including the separate `.venv-studio` interpreter). Verify package and root-level `scripts.*` imports resolve to the candidate worktree rather than the main checkout. A green test using main's source is not candidate validation.
- Inspect all required local model assets before invoking workers; offline environment variables are not proof against every loader's implicit downloads.
- Exclude model weights, full-length media, `.venv`, large audio/logs, and secrets from Git commits and evidence archives.
- Treat `configs/model-resources.example.json` as the public template and `configs/model-resources.local.json` (or `NEMOVOX_MODEL_RESOURCES`) as host-specific configuration. Preserve role/adapter compatibility, deterministic override precedence and credential indirection (`api_key_env`); never silently substitute other model endpoints or CPU devices.
- Resource selection alone is not lifecycle authority. The CLI/Studio job pipeline MUST automatically acquire and release **explicitly Nemovox-owned** model services under verified unit/resource/endpoint/model identity and cooperative locks. GPU admission for selected models is based on measured available VRAM against the admitted stage minimum, not an allowlist of unrelated GPU processes. Resident embeddings, media playback/transcoding and other workloads may coexist when capacity is sufficient. Preserve verified owned-unit release and fresh capacity admission for each acquisition; record device-wide memory changes separately from owned-resource restoration. Never stop/evict unrelated GPU services, bypass ownership admission, downgrade device, or download checkpoints. See `docs/model-resources/LIFECYCLE.md`.
- Keep `README.md`, `web/README.md` and `docs/model-resources/CONFIGURATION.md` consistent with final tested CLI and Studio behavior. Remove superseded aliases and paths when their current use is no longer justified.

## Native dialogue and source assessment

MOSS is the normal recording backend. Assess event coverage, including both recording boundaries, without equating uncovered time with omitted speech. Optional CPU speech activity is investigative evidence, not a correction or speaker authority. Preserve coherent native events; acquire additional acoustic evidence only when justified by material uncertainty. Configured source recovery retains immutable native observations and separately admits conservative interpreted occurrences before translation. See docs/source-reconstruction/SOURCE_RECOVERY.md; separation remains experimental until independently qualified.

### Selected translation architecture

The accepted deployed #62 architecture uses Hy-MT3 FP8 for fr/ja/zh -> en, one batched PLaMo NVFP4 fallback only for objectively failed required generation, and owned Basalt B0 Qwen4 review. The former #60 NInfer route is the historical control. [Operator selection](https://github.com/fvanevski/nemovox/issues/62#issuecomment-7471590911) and [final deployed acceptance](https://github.com/fvanevski/nemovox/issues/62#issuecomment-7490223213) establish the deployed successor; the original empirical replacement gate did not pass. The measured and additional bounded semantic residuals are accepted only at that scope. The current application uses one owned Basalt native Messages route, preserving primary MT and ordinary semantic controls, source, occurrence, speaker, timing, modality and receipt authority. Bind actual engine, configuration, interpreter, pack and server ancillary bytes per execution; distinguish observed identity from publisher/build provenance. Compatible operator updates can be admitted between jobs, not mid-job. See [application architecture](docs/ARCHITECTURE.md), [configuration](docs/model-resources/CONFIGURATION.md) and [lifecycle](docs/model-resources/LIFECYCLE.md). Do not retain a selectable retired Qwen4 serving backend or silent substitution. Historical experiments remain bound to immutable commits; use the pinned control separately if needed. Preserve independently justified current functions and shared infrastructure. No model acquisition, confidence routing, or semantic tuning campaign is authorized by this transition. Preserve source and actual MT batch receipts on continuation and offline rerender; invalidate incompatible review progress. Engineering and independent material semantic assessment remain required, with only the explicitly accepted measured residuals exempted from re-litigation.

Keep accepted main and deployed configuration untouched through candidate qualification. Merge, deployment, fresh-process acceptance and issue closure are separate gates. At authorized activation reconcile only verified application-owned settings and paths. Do not remove external shared models, environments, unrelated services, original media, user outputs or history.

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
- Optimize for the best defensible, comprehensible, coherent and cogent
  rendering of the story that incomplete and imperfect source evidence
  reasonably supports. Fluent, concise, readable target-language subtitles,
  recoverable material meaning, consequential polarity, events, narrative
  chronology and meaningful speaker distinctions are joint quality objectives.
  Exhaustive or uniquely correct source fidelity is not attainable within
  this project's scope. Reasonable inference, contextual reconstruction,
  natural linguistic adaptation and condensation are integral, not exceptional
  concessions. Do not reject a plausible rendering merely because it differs
  from another plausible rendering or loses immaterial detail. Avoid material
  contradictions with reliable source evidence, unjustified specificity and
  introduced continuity defects. A transcript or prior model interpretation
  is not infallible source truth. Preserve native observations, actual timing,
  ownership and the distinct positive-evidence requirement for canonical source
  changes; pragmatic English reconstruction does not authorize rewriting ASR,
  inventing acoustic evidence or changing speaker/time identity. Exact word
  timing and complete recovery of immaterial background speech are not goals.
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
- Qualify the actual current code/config/model state in a clean workspace
  after substantive consolidation. Reuse original criterion-valid evidence
  only after authenticating its identity, scope, completeness and equivalence
  for the unaffected boundary; requalify invalidated behavior and any gate
  that requires fresh exact-head execution. Historical results are not
  evidence that changed behavior passes, mandatory golden output or a
  substitute for a required independent/novel assessment. Avoid repeated
  inference merely to regenerate valid unchanged observations.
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
  branch/PR. Carry out design, implementation, qualification and authorized
  host integration in the local workspace with the agent harness selected
  by the operator. Work may continue across local harnesses without a
  required split between web and local agents.
  Preserve any required independent review
  and separate publication, merge, deployment and activation authority.
  No serial historical replay campaign, artificial
  exact-output preservation gate, or test-count target.

## Development Contract: Functional Requirements and Proportionate Admission

Operator-approved prospective clarification, 2026-12-09. This complements
Clean Forward Development and applies across ASR, translation, semantic review,
narrative construction, evidence acquisition, response recovery and delivery.
It governs requirement design, not an immediate change to existing runtime
behavior or permission to disregard a current validator.

- Justify model-facing constraints, validators, tests and resource limits by
  the functional invariant or meaningful risk they protect. Historical use
  or a green test does not establish that its requirement remains appropriate.
  Identify the consequence of violation, whether the application can enforce
  or derive the property deterministically, the legitimate output lost to
  rejection and the cost of inference, repair, latency and maintenance.
  Prefer simple general contracts over redundant model bookkeeping, needless
  exhaustive rankings, mandatory explanatory fields or formatting burdens.
  A schema-valid response is neither necessarily useful nor semantically correct.
- Classify essential integrity/security/authority invariants, consequential
  semantic safeguards, recoverable structural defects, diagnostic metadata and
  incidental implementation restrictions separately. Retain strict source,
  owner/atomic allocation, valid references, actual timing, privacy, security,
  resource ownership, execution/receipt/checkpoint identity and unknown-attempt
  protections. Preserve actual material vetoes and explicit unresolved states.
  A fallible interpretation or imperfect ASR alone is not reliable contrary
  evidence.
- Prospectively revise or retire restrictions whose functional value does not
  justify their cost or collateral failure propagation. Preserve
  the actual invariant, update all affected consumers and replace superseded
  tests with coverage of intended behavior, positive and negative boundaries,
  and regression risk. Never disable safety, bypass an active gate, modify
  an empirical threshold after observing results, or loosen a test merely to
  obtain a pass. Requirement revision requires prospective design and
  operator authorization for material changes to the governing contract.
- Favor deterministic normalization of unambiguously recoverable structure
  without inventing semantic choices. Admit independently valid parts of a
  positively identified, terminal response when owner binding and semantics
  can be established independently; reject only the affected decision or
  inseparable dependency. Never split an atomic allocation, guess ambiguous
  membership, manufacture missing decisions, label missing evidence acquired
  or mark incomplete required work complete. Distinguish admitted, normalized,
  partial, unavailable, rejected and explicit fallback outcomes. A malformed
  or truncated response needs a separately qualified recovery method; unknown
  transport/native/ownership outcome remains fail-closed, never replayed.
- A selected candidate must be an actual eligible allocation, and an explicit
  material veto must remain binding. Exhaustive ranking or separate complete
  veto accounting is not an inherent functional requirement. A design may
  use a preferred candidate and enough explicitly admissible fallbacks to
  support continuity assessment. Omitted/unassessed candidates are not
  implicitly admissible, vetoed or selectable; contradictory candidate
  dispositions must not authorize promotion. If retaining primary because no
  valid choice survives, record the fallback and residual defect/uncertainty,
  not evidence that primary was judged adequate. Diagnostic omissions should
  not by themselves block an otherwise valid decision; they cannot support a
  claim or veto that requires the missing evidence.
- Separate structural provenance from semantic entailment. Narrative and
  contextual descriptions are defeasible advisory interpretations, not source
  observations or independent evidence. Reference identity and exact spans
  must be checked when claimed; invalid/unavailable support must not be
  fabricated or used to establish a material veto, source correction or
  evidence-dependent qualification. An optional advisory design may preserve
  independently valid units while explicitly withholding unsupported
  membership, attribution or revision. Coherence may resolve underdetermined
  source-compatible interpretations without proving factual correctness.
- Size stage-specific completion allowances for legitimate expected output
  under actual prompt/context/backend/resource admission, including bounded
  thinking and answer reserve. Avoid arbitrary conservative caps that truncate
  useful generation when capacity is available. A budget reach alone does not
  establish inadequate reasoning, and a larger cap does not fix invalid
  structure or degenerate output. Measure actual tokens, wall time, failures
  and resource use; bound request count and recovery. Distinguish legitimate
  long completion from runaway whitespace and investigate actual backend
  generation control. A post-completion whitespace detector is not active
  cancellation. No implicit default budget increase, retry, new inference or
  lifecycle/receipt bypass follows from this principle.

## Development Contract: One General-Purpose Reasoning Resource

Operator clarification, 2026-12-09; prospective architectural requirement.
The promoted Qwen4-35B-A3B NInfer setup is the single general-purpose
text-generation reasoning resource for Nemovox, not merely the review
model. Use one canonical configured resource identity and owned native
client/lifecycle implementation for general-purpose reasoning wherever
needed, including active production, optional mechanisms and new research
tools. Functional roles and stage-specific prompts, schemas, thinking
budgets, completion bounds and modality controls may differ without
creating a separate model setup. Vision shares the same admitted resource
when needed. No hidden fallback, legacy endpoint/model overrides, parallel
generic client or silent model substitution. Retire unsupported routes
and their consumers or migrate genuinely useful functions to the shared
resource; do not simply alias an endpoint while retaining a distinct
unowned adapter/lifecycle.

Specialist ASR, dedicated primary/failure-only MT, acoustic/embedding
and deterministic processing retain their independently justified roles.
This does not authorize replacing a specialist with a general reasoner.
Do not remove user-owned model files or unrelated services. The #76 consumer audit selects clean-forward retirement of generic
source refinement and text translation: neither belongs to the qualified
specialist English workflow. Retain source-only CLI bypass, specialist
translation and historical offline delivery; do not assume historical
host use or silently migrate a previously unsupported language direction.
Preserve functional invariants and validate all affected consumers. Record actual runtime
binding, not an assumed model based on endpoint or alias. No production
change, deployment or reopening of accepted #67/#70 solely from this
architectural requirement.

Evaluation independence is an evidence property, not a default second
application model. Prefer authored frozen acceptable-answer sets and
deterministic scoring when the semantic answer is known. Reference-only
external assessment, if a separate model is genuinely required for
independent evidence, is a separately authorized research instrument,
not another application inference role. Explicitly explain necessity,
identity, isolation, cost and authority before use; do not substitute
same-model self-grading for independent evidence. The completed #73
Qwen3.8-27B blinded reference-assessment experiment is historical,
accepted within its scope, not authority to retain an active legacy
assessor or provision it for future runs. Its immutable evidence and
producer source may be used for offline reconstruction; no live replay
or migration of its grades to Qwen4. The next synthetic mechanism study
uses only the promoted owned Qwen4 resource for inference and exact
frozen answer keys for scoring.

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
- Before execution, predeclare the testable hypothesis, changed causal boundary,
  exact controls and candidate, frozen representative
  positive/negative/ambiguous cases, appropriate novel/independent validation,
  material acceptance and cost bounds. Preserve source, evidence, actual
  alternatives, model/runtime settings and decision ownership except for the
  declared intervention. Distinguish exposed specimens from independent
  controls, repeated observations from independent support, and reference
  witnesses from source truth. Compare actual interventions, not merely arm
  names: prove that the effective decision input differs where claiming a
  treatment effect. Identical complete request semantics can support an
  explicitly bound diagnostic reuse; separate historical observations of
  identical requests remain repeatability evidence, not treatment effects.
  Do not impute a decision from an unavailable treatment. Freeze general
  evaluation cohorts before outcomes; any prospectively defined targeted
  exposure cohort is reported separately, not a substitute for held-out
  qualification. Freeze generation outputs before reference assessment; never
  feed destination references or case-specific answer keys into generation.
- For each owned decision or complete atomic allocation, retain enough
  original request/schema/response, provider-reported reasoning when available,
  decoded response, exact inputs, observation/ownership and receipt identities
  to independently reconstruct the outcome. In the private evaluation record,
  assess source meaning and alternatives separately before inspecting model
  explanations where practical. Record explicit intended choice if established,
  final categorical decision and available rationale, agreement/disagreement/
  unknown, mapped and selected output, veto/rollback, terminology or other
  derived admissions, actual delivered output and lineage where exercised,
  materiality, first demonstrated failure boundary, competing explanations
  and uncertainty. Mark unavailable diagnostic fields explicitly; do not
  require redundant model-facing explanations or invent missing semantics
  solely to populate the evaluation record. Missing evidence still blocks
  a claim or required criterion that actually depends on it. Distinguish
  missing evidence from negative evidence. Provider reasoning is
  not independent source evidence or privileged knowledge of internal
  computation; do not infer intention from ambiguous text or edit observations
  to fit an explanation. The diagnostic record is separate from production
  decisions; no required extra checker call, universal schema expansion or
  unbounded logging/retention simply to fill a report.
- For a negative, mixed or inconclusive result, preserve original failures and
  useful unaffected evidence, distinguish demonstrated facts from hypotheses,
  and evaluate concrete attributable interventions with expected benefit,
  discriminating tests, incremental cost and risks. Within scope, perform
  bounded refinement, including model-facing representation, response
  vocabulary/structure, evidence projection or inference settings when
  justified. Isolate changes and protect positive controls; use appropriate
  novel validation and requalify invalidated evidence. No serial tuning to known
  reveals, retries for favorable stochastic outcomes, unrelated campaigns,
  weakened gates or retrospective acceptance changes. If semantic remediation
  would exceed the authorized scope, return diagnostic evidence and seek an
  operator decision before further research.
- Mechanisms with a defensible functional purpose and reasonable potential
  utility should be integrated through the ordinary application-managed
  route once engineering-qualified and supported within a defensible applicability class. Empirical evaluation determines appropriate
  conditions of use, default activation and further refinement, rather than
  serving solely as a binary inclusion/exclusion gate. This operator-approved
  principle (2026-12-05, roadmap #57 and issue #60) governs prospectively.
  Separate engineering qualification (mandatory), functional plausibility,
  and default-operation qualification. Record implementation disposition
  (always-on qualified, guarded-auto qualified, research-only/revise, or rejected/
  deferred), scoped mechanism evidence (supported/promising/inconclusive/
  unsupported), and research direction (continue/defer/discontinue) separately.
  Lack of aggregate improvement in a tested configuration alone is not grounds
  to discard a general mechanism. Distinguish the last accepted deployed
  control from the operator-authorized target default allocation. Preserve
  the deployed control until representative semantic/cost qualification and
  separate activation authorization support change; do not revoke a selected
  target allocation solely because subsequent optional treatments fail.
- For mixed/negative empirical results, explicitly disposition supported
  constituent changes, integration defects and candidate activation
  classes, not merely the original experimental package. Prefer realization of
  defensible utility through the smallest engineering-qualified production
  composition: always-on where supported globally, guarded-auto where an
  observable pre-decision context supports benefit, and baseline behavior
  elsewhere. Prospectively assess material gains and losses (severity and
  attribution), protected outcomes, false activation/misses/abstentions,
  coverage, latency, resource and maintenance costs, and uncertainty against
  the accepted baseline and relevant controls. Model-mediated regressions are
  not categorical promotion vetoes; consequential harms are severity-weighted
  and bounded by prospectively declared risk limits. Hard integrity, privacy,
  provenance, source/delivery and lifecycle gates remain mandatory. Preserve
  prior failed results; don't retroactively pass them. Report what can be
  incorporated, under what conditions, and what warrants revision or deferral.
  Operator clarification 2026-12-19, applied prospectively to issue #116.
- Promoted mechanisms require documented applicability and dependencies,
  reasonable stage-local automatic admission, bounded resources, independently
  assessed semantic risks and ordinary operational/integrity qualification.
  Do not imply empirical superiority or confer canonical source or unqualified
  model decision authority merely from integration. Internal experimental
  arm controls and justified troubleshooting overrides are not user activation
  requirements. No invalid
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

The [#73 opt-in operational integration](docs/ISSUE_73_OPT_IN_INTEGRATION.md) is completed and deployed: qualified construction, reconciliation and smoothing are retained as reversible explicit options, historical failed gates and protected ordinary invariants remain preserved, and the ordinary native material-narrative review policy governs. Default-off optional mechanisms must introduce no additional requests or checkpoint changes relative to the ordinary path. Replace superseded production candidates clean-forward.

## Development Contract: Adaptive Mechanism Selection

Operator-approved prospective architectural principle, 2026-12-12
([#86](https://github.com/fvanevski/nemovox/issues/86)). This extends Clean
Forward Development, Functional Requirements and Proportionate Admission,
and Evidence-Driven Experimental Refinement.

> Operator clarification, 2026-12-17 (supersedes older opt-in language): promoted mechanisms must be application-managed in ordinary operation, either always-on when generally useful or conditionally activated when stage-local observations indicate reasonable potential utility. An operator must not have to predict latent case applicability. Engineering-qualified mechanisms not yet ready for defensible automatic routing remain candidates for bounded integration/qualification, not a manually enabled operational delivery target. Internal experimental controls and justified diagnostic overrides remain permissible.

- Distinguish engineering availability, observed applicability, expected
  marginal utility and admission under the effective resource/risk budget.
  Evaluate these at the relevant canonical pipeline boundary, when the
  useful information is available. Eligibility alone is not proof of benefit,
  but proof or certainty of benefit is not required for invocation. Admit a
  reasonable prospect of marginal utility under bounded cost and risk. Prefer shared deterministic predicates,
  compatible receipt reuse and bounded stage-local decisions over another
  global reasoning controller or redundant inference.
- Integrate qualified mechanisms as always-on infrastructure or guarded automatic
  use within defensible applicability classes. Qualify the routing
  decision, dependencies, interaction, bypass/abstention, actual delivered
  output and incremental cost; preserve material semantic vetoes, native
  source/ownership/timing authority, resource/lifecycle, privacy/security,
  receipt/checkpoint identity and unknown-attempt no-replay. Do not silently
  enable a broader semantic prerequisite or weaken an invariant to activate
  a mechanism. Defer or revise unsound routing; do not use manual opt-in as a
  substitute for application-managed admission. Universal efficacy is not required.
- Ordinary CLI/Studio controls should express outcomes, meaningful
  preferences and resource tradeoffs. Keep advanced overrides only where
  justified by a current use; automatic, force-off or request-when-admissible
  policies cannot bypass protected admission. Retire superseded switches and
  consumers clean-forward. Share policy and implementations across public
  routes, preserve explicit inference-off and offline delivery, and make
  actual interventions, bypasses, limitations and costs inspectable through
  proportionate receipt-bound diagnostics without routine UI clutter.
- Bind effective policy and material decision inputs to current-run identity;
  preserve compatible continuation and distinguish a requested/eligible
  mechanism from executed or beneficial output. Report-only choices should
  not invalidate unchanged inference. Reuse criterion-valid mechanism evidence
  and qualify changed routing boundaries without repeating unrelated campaigns.

This is a prospective design and qualification requirement, not immediate
authorization to alter deployed defaults, enable every optional mechanism,
change existing budgets, or bypass existing merge/deployment/activation
gates. Deployed automatic routes (#86 guarded presentation/caption advisory,
#93 adaptive semantic assistance, #97 measured physical authority) and
remaining default-off advanced options (such as #80 M15 pressure conditioning
and #73 narrative/smoothing) remain in force with their original empirical
outcomes until separately qualified and authorized changes.

## Development Contract: Task-scoped inference authority

Operator clarification, 2026-12-17. A user's task instruction authorizes
reasonable necessary in-scope inference and execution. Define prospective
empirical controls, resource ceilings and stopping conditions
as technical execution constraints, not separate permission gates. Do not
require a separate numerical spend grant, authorization token, repeated
approval after CI, or an operator handback merely to perform the already
requested native qualification. Escalate only material changes to the
governing objective, commitments, scope or risk/resource envelope, or a
genuinely separate authority boundary. Preserve exact identity, actual
resource admission, no unknown-attempt replay, frozen evaluation and
cost accounting. A planning-only request remains planning; do not infer
unrequested execution. Historical authorization receipts remain evidence,
not current requirements. This supersedes conflicting earlier language
in issue bodies, handoffs and research artifacts prospectively.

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
- For bounded meaning-first QC use the selected owned NInfer native Messages client (`wire_protocol="ninfer_messages"`), explicit JSON Schema, disabled thinking or a bounded positive budget with application answer reserve. Correlate each physical request with actual fresh native start/done log rows, response identity, usage and controls. No generic fallback, unbounded thinking or replay of an ambiguous attempt.
- For isolated-worktree CPU and Studio tests, run from the candidate root with `PYTHONPATH=src:.` and the intended interpreter via `python -m pytest` (including the separate `.venv-studio` interpreter). Verify package and root-level `scripts.*` imports resolve to the candidate worktree rather than the main checkout. A green test using main's source is not candidate validation.
- Inspect all required local model assets before invoking workers; offline environment variables are not proof against every loader's implicit downloads.
- Exclude model weights, full-length media, `.venv`, large audio/logs, and secrets from Git commits and evidence archives.
- Treat `configs/model-resources.example.json` as the public template and `configs/model-resources.local.json` (or `NEMOVOX_MODEL_RESOURCES`) as host-specific configuration. Preserve role/adapter compatibility, deterministic configuration precedence; reject retired generic credentials and endpoint overrides; never silently substitute other model endpoints or CPU devices.
- Resource selection alone is not lifecycle authority. The CLI/Studio job pipeline MUST automatically acquire and release **explicitly Nemovox-owned** model services under verified unit/resource/endpoint/model identity and cooperative locks. GPU admission for selected models is based on measured available VRAM against the admitted stage minimum, not an allowlist of unrelated GPU processes. Resident embeddings, media playback/transcoding and other workloads may coexist when capacity is sufficient. Preserve verified owned-unit release and fresh capacity admission for each acquisition; record device-wide memory changes separately from owned-resource restoration. Never stop/evict unrelated GPU services, bypass ownership admission, downgrade device, or download checkpoints. Temporary NemoVox GPU reassignment MUST NOT expose the resident host LLM endpoint: Qwen4 serves only on its dedicated loopback port 18082 with per-session private authentication and positively checked readiness. Keep the resident LLM, Hindsight and LiteLLM configuration outside this lifecycle. Bind historical journal release to the original owned port; preserve unknown-attempt no-replay and credential containment. See `docs/model-resources/LIFECYCLE.md`.
- Keep `README.md`, `web/README.md` and `docs/model-resources/CONFIGURATION.md` consistent with final tested CLI and Studio behavior. Remove superseded aliases and paths when their current use is no longer justified.

## Native dialogue and source assessment

MOSS is the normal recording backend. Assess event coverage, including both recording boundaries, without equating uncovered time with omitted speech. Optional CPU speech activity is investigative evidence, not a correction or speaker authority. Preserve coherent native events; acquire additional acoustic evidence only when justified by material uncertainty. Configured source recovery retains immutable native observations and separately admits conservative interpreted occurrences before translation. See docs/source-reconstruction/SOURCE_RECOVERY.md; separation remains experimental until independently qualified.

### Selected translation architecture

The #67 operator-selected architecture retains Hy-MT3 FP8 for fr/ja/zh -> en, one batched PLaMo NVFP4 fallback only for objectively failed required generation, and one owned NInfer D7-VL native Messages route. The NInfer transition was engineering-qualified, deployed and operator-accepted at 054831f4610cd2080c4039530d3658fab74537a9 ([#67 final acceptance](https://github.com/fvanevski/nemovox/issues/67#issuecomment-7523222263)); #70 subsequently accepted the Studio/delivery update at a82103d8b38616b556eb6049073f96ccbf55c69c ([#70 final acceptance](https://github.com/fvanevski/nemovox/issues/70#issuecomment-7537042677)). #62 Basalt B0 is historical, not the current serving baseline. No independent multilingual superiority/noninferiority established; original structured D failure remains, corrected D research-only. Ordinary strict selection and chronological owner binding describe the accepted production implementation, not a permanent restriction on prospectively authorized selection-policy research. #68 and #69 closed as completed research with nonpromoted/deferred treatments; preserve operational cache/control/budget settings. Bind actual executable and configuration content, model-pack installation continuity (resolved path and filesystem identity), owned session, exact request/response and native log identity. Full checkpoint hashing is an explicit diagnostic, not ordinary Qwen4 or matched-campaign admission; do not claim cryptographically verified weight contents or loaded-model integrity from installation observations. Keep unresolved native intents blocking across backend change. Preserve source/MT authority and reject incompatible review checkpoints. No production data or external installations are retirement targets.

Completed and deployed milestones on accepted `main` (`40b305b51c8b5fbac7102e677ebcb83995ee3bd1`): [roadmap #64](https://github.com/fvanevski/nemovox/issues/64#issuecomment-7593129469), [#73 narrative opt-ins](https://github.com/fvanevski/nemovox/issues/73#issuecomment-7573226888), [#76 resource consolidation](https://github.com/fvanevski/nemovox/issues/76#issuecomment-7593056821), [#78 practical opt-in](https://github.com/fvanevski/nemovox/issues/78#issuecomment-7599785244), [#80](https://github.com/fvanevski/nemovox/issues/80#issuecomment-7661529285), [#86 adaptive presentation/port-18082 migration](https://github.com/fvanevski/nemovox/issues/86#issuecomment-7665039781), [#88 verified-error recovery](https://github.com/fvanevski/nemovox/issues/88#issuecomment-7677197161), [roadmap #90](https://github.com/fvanevski/nemovox/issues/90#issuecomment-7718566899) ([#92](https://github.com/fvanevski/nemovox/issues/92#issuecomment-7706800870), [#93](https://github.com/fvanevski/nemovox/issues/93#issuecomment-7718552448)), and [roadmap #96](https://github.com/fvanevski/nemovox/issues/96#issuecomment-7779872340) ([#97 measured physical authority](https://github.com/fvanevski/nemovox/issues/97#issuecomment-7755705300), [#99 job-bound execution provenance](https://github.com/fvanevski/nemovox/issues/99#issuecomment-7779744713)). Completed nonpromoted/deferred research tracks (#91, #98, #101, #104–#109, #113) are preserved as immutable historical records. Active roadmap [#112](https://github.com/fvanevski/nemovox/issues/112) / implementation [#114](https://github.com/fvanevski/nemovox/issues/114) targets receipt-bound literal carryover and bounded corrective realization on the canonical audio-first route. Earlier frozen protocols, test contracts and handoffs are evidence of their original experiments, not authorization to repeat them or reinstate superseded objectives. Refresh exact live source and issue authority before consequential work.

Keep accepted main and deployed configuration untouched through candidate qualification. Merge, deployment, fresh-process acceptance and issue closure are separate gates. At authorized activation reconcile only verified application-owned settings and paths. Do not remove external shared models, environments, unrelated services, original media, user outputs or history.

# Issue #60: hypothesis-driven subtitle review evaluation design

Status: DESIGN_ONLY / PRIOR LIVE HANDOFF SUSPENDED
This document supersedes the execution authorization in ISSUE_60_REVIEW_REMEDIATION_HANDOFF.md.
Do not execute E1–E5 from that document, run the review replay script, start model
services, or modify production prompts, context builders, pipeline code, or tests
during this design pass. Preserve the existing staged implementation; it is an
unqualified experimental candidate, not an accepted production semantic policy.
The rolling Qwen4 resource policy and accepted MT/startup work remain separate.

## Authority and frozen baselines

Accepted main: 9a0c7e4c1fcb5b663af7d89379eec65a2cde52bc.
Original ordinary execution: eec17cba91290d09864c28ed056ae62c111c8dad.
Pre-remediation semantic baseline: 9690ccf9859236b0e502d1eb70fa406c70e5cc82.
Staged composite v25 candidate: 3039b7b35541503527db46019f47afa5784ec96a.
The original ordinary head and pre-remediation head have identical blobs for:
translation_review.py ed939209c4d4cb5a1a0428825286a29dd418be2b;
recording_context.py e5cd6c868f13f626bd0d067ef47ede7bdf33622f;
review_execution.py 80bc2618bc775b924cf57c5a8e8b30cb59c2e5d3;
review_uncertainty.py a1e7ef9de35039b65851170c8d3253261a0b2fd5;
ninfer_messages_client.py eb5dc1de27d7f451e0bf2b0b3f5e75fe8cece0d3.

B0 = actual v24 semantic request construction and unchanged v24 decision
contract, evaluated on the same currently installed Qwen4 engine/artifact/config
as every experimental arm. The historical runtime is NOT required; historical
results are diagnostic, not a concurrent matched control. Central will author
any isolated experimental adapter after this design pass. Use the rolling
runtime snapshot and ordinary owned lifecycle, with the original semantic
request bytes/fields and native schema restored in the experimental harness.
No permanent production compatibility mode. Do not treat v25 as B0 or
compare v24-old-engine against v25-new-engine to infer prompt causality.
All candidate outputs must bind actual source, immutable primary MT, exact
alternatives, model bytes, config, wire request, schema, decision owner and
selection mapping. Keep actual local runtime identity fixed within a matched
campaign. Compatible operator updates between campaigns remain authorized.

## 1. Baseline audit and failure taxonomy

Central reauthenticated prior blinded ZIP (58529 bytes SHA256
061e25555405e813e70e7f4f667e02c3af4a024ea11559a0617be6fbf7b744e8,
9/9 member checksums), sealed judgment SHA256
6ef1d9a841f83336a514f79985c6c453f3fbde32f608f4c891f3b9a243447ce9,
unblinding SHA256 dee6ff25db09289856e6c1b93e791718cff133838532ac53ee64e840fea64377
and ordinary archive SHA256 5e499c8e379f22974bfb731c284995fd14c13939d440fb9c1ed5df46ba7d12fe.
Original Central AI linguistic judgments are independent of evaluated models,
not verified acoustic truth or human bilingual assessment. Preserve them
unchanged. A=acceptable, N=minor concern, M=material error, U=consequential
source uncertainty. Candidate transitions over 63 occurrences:
38 A/A; 5 N/N; 3 N/A; 1 M/A; 1 M/N; 2 M/M; 12 U/U; 1 U/M.
This yields 2 material repairs out of 4 initially material errors (one
retains minor concern), 2 missed material repairs, 1 new material error
on an initially uncertain occurrence, 3 minor improvements. No A->M in this
small sample; do not infer a population regression rate or treat U as clean.
A/A does not prove byte-identical output. The earlier candidate had 17 changed
occurrences across the three cases. Ordinary engineering/lineage passed;
no observed structural/contract regression in that cohort. All 63 units
were single-occurrence, so connected-block safety is not qualified by it.

Observed defects vs causal hypotheses:
- TP: supported contextual disambiguation and idiomatic repair; preserve
  these, including legitimate nonliteral adaptations. A material repair is
  a TP only where the original judged material problem is resolved and no
  new material error appears.
- FP1: unsupported specificity/severity or assertion of uncertain meaning
  (U->M observed); possible proposal invention, comparator acceptance,
  overinterpretation of scene evidence, or reasoning rationalization.
- FP2: unnecessary edits, worsened fluency/readability, context bleed and
  loss of register. Distinguish actual degradation from neutral edits and
  genuine stylistic improvements. No established count of unnecessary edits.
- FN1: plausible contextual correction never proposed, including omitted
  argument, idiom, polysemy or cross-turn action; anchoring/noisy context
  plausible. FN2: correct proposal rejected, inadequate alternative chosen
  or valid model decision vetoed downstream. Actual stage attribution needs
  local retained records; final English alone cannot distinguish these.
- U: unresolved source ambiguity is a separate stratum. No acoustic truth
  claim and no reward for confident unsupported guessing.
- S: malformed or incomplete schema, wrong owner/alias/choice, non-atomic
  selection, timing/speaker/source drift, continuation/evidence admission
  failure; distinguish model raw failure from final recovered delivery.

Exact source facts:
- v24 translation_review.py source_only strips machine_translation from
  detailed proposal rows but retains target primary English in
  recording_context.dialogue; joint MT is also present when nominated.
- recording_context.py includes detailed speaker/timing and compact global
  bilingual context (or English mode), capped by bytes, not actual tokens;
  nearest whole rows selected under truncation, separate before/after windows.
- v24 prompts already request source meaning, idiom, uncertainty, evidence
  hierarchy and choose-original on ties. The shared native semantic policy
  overlaps specific proposal/comparator wording. v25 adds SOURCE_FIRST and
  COMPARISON guidance and masks target primary in global context; these
  changes are confounded if tested only as a bundle.
- review_execution.py comparator has ordered_passage, exact constituent
  rows, context_only markers, strict CHOICE_BINDING original=machine_translation
  and proposal=proposed_translation. It already strips transport/provider
  metadata from supplementary observations; do not claim absent target
  ownership or unfiltered raw logs.
- Native proposal normally requests 2048 thinking tokens, comparator 1024,
  both xhigh, temperature 0; actual archived calls are authority. Comparator
  budget is passed separately/hard-coded in native comparison call. The
  Messages client supports zero/disabled thinking with effort none, or
  >=1024 thinking tokens with positive effort and >=256 completion headroom.
  Do not silently assume temperature 0 makes inference deterministic.
- Only text-different proposals normally reach comparison; final selection
  also uses polarity/uncertainty/passage/atomic checks. Preserve all these
  deterministic gates; observe each stage separately.

## 2. Prioritized falsifiable hypotheses

The following ten candidates constitute the catalog, not ten obligatory live
campaigns. Local trace can rule a hypothesis in/out or mark it unexercised,
but cannot rewrite its semantic criteria. Each factor is compared to B0
with all other inputs, exact candidate text (comparator track), owner
geometry, context (except changed field), evidence, schema, native runtime,
decoding (except named parameter), and mapping held constant.
Common prospective screen/confirmation criteria G below apply to every
hypothesis. A variant with any hard-gate failure is killed, regardless of
the predicted benefit. Inadequate applicable cases = NOT_ASSESSED.

### H-A1: Explicit evidence threshold for overturning an acceptable primary
- ID & Name: H-A1, evidence-proportionate keep-primary decision (priority 1).
- Target Failure Mode: FP1/FP2; false keep FN2 is counter-risk.
- Isolated Change (Independent Variable): comparator selection instruction
  only. Replace the final v24 selection/tie paragraph with:
  "Keep the primary if it is already an acceptable rendering and the
  alternative offers no supported material or readability benefit. Select
  an alternative that corrects a source-supported error or genuinely
  improves readable, natural English without material loss. If evidence
  cannot distinguish the meanings, prefer the rendering that preserves
  uncertainty without introducing unsupported specificity; when equivalent,
  keep the primary. Keeping an acceptable primary is a successful decision."
  Keep CHOICE_BINDING, two exact hypotheses, schema, and all other text.
- Causal Mechanism: remove implicit pressure to edit while not treating
  primary as source truth or demanding literal equivalence.
- Predicted Effect: fewer bad/neutral edits, stable or better TP.
- Success & Kill Criteria: G; at least one fewer false/neutral edit in screen,
  confirm at least 5 percentage-point lower unnecessary-edit rate or one
  fewer actual degradation, no loss of true material repairs. Kill for
  missed supported repair relative to B0 or hard failure.
- Risk / Side Effect: excessive conservatism; distinguish legitimate
  localization gains from neutral edits.

### H-A2: Subtract redundant comparison instructions
- ID & Name: H-A2, comparator semantic redundancy removal (priority 2).
- Target Failure Mode: FP1, FN2, verbosity/exhaustion S.
- Isolated Change (Independent Variable): remove only two duplicated
  v24 comparator clauses, "do not reject a condition, role or polarity
  merely because the grammatical form differs." and "Preserve supported
  terminology for the same sense/referent while allowing legitimate
  variation and competing senses; never match another fallible translation
  merely for consistency." Their corresponding principles remain in
  _NATIVE_SEMANTIC_POLICY. Preserve all evidence/ownership/choice/schema
  rules. Assert exact single matches and exact diff; no freehand rewrite.
- Causal Mechanism: reduce competing redundant demands while retaining
  substantive semantic authority.
- Predicted Effect: same or better TP, stable/lower FP, fewer prompt tokens.
- Success & Kill Criteria: G; no loss of paired material repairs; fewer
  input tokens or lower completion/latency with stable quality. Confirm
  measurable request-token reduction (or exact byte reduction if usage
  unavailable; not claim token savings), no increased terminal/recovery
  failures. Kill if substantive omission or any hard failure.
- Risk / Side Effect: seemingly duplicate instruction may supply useful
  salience, especially idiom/terminology.

### H-A3: Explicit comparative meaning contrast
- ID & Name: H-A3, semantic delta reasoning instruction (priority 3).
- Target Failure Mode: FP1/FN2.
- Isolated Change (Independent Variable): replace only v24 comparator
  reason instruction "Give a concise specific reason for each decision."
  with "In the concise reason, identify the decisive native speech act or
  contextual relation and what each exact English alternative preserves,
  adds, loses, contradicts, or changes in certainty, severity or register.
  Distinguish legitimate nonliteral localization from changed communicated
  meaning." No new fields, no change to selection threshold or other text.
- Causal Mechanism: forces contrastive evaluation of actual alternatives
  rather than fluent narrative rationalization.
- Predicted Effect: more supported repairs, fewer material inventions.
- Success & Kill Criteria: G; screen >=1 additional correct material
  decision; confirmation >=10 pp resolution gain (>=3/30) or one fewer
  supported material error with no lost repair. Kill if rationale length
  causes terminal contract failures or new adverse meaning.
- Risk / Side Effect: more deliberation without better choices; reasons
  are not independent truth.

### H-A4: Professional localization framing in proposal only
- ID & Name: H-A4, source-first meaning rather than lexical repair (priority 6).
- Target Failure Mode: FN1; FP1 from over-specific proposals.
- Isolated Change (Independent Variable): replace only v24 proposal sentence
  "Prefer a conservative rendering of uncertain source; do not invent
  meaning." with "Translate the speech act and material meaning in concise,
  idiomatic English. Restructure or localize when it preserves meaning,
  pragmatic intent and register; resolve implicit arguments from evidence,
  and preserve genuine uncertainty without adding facts or specificity."
  Keep actual source-first context (including baseline MT exposure) and
  all comparator instructions fixed. Do not use full v25 SOURCE_FIRST
  because it asserts a context mask and bundles additional levers.
- Causal Mechanism: produce useful alternative meanings without literalism.
- Predicted Effect: increased valid alternative coverage, stable/lower FP.
- Success & Kill Criteria: G; >=1 extra correct proposal on screen;
  confirmation >=10 pp coverage gain with no lost correct final repair,
  no increase in material incorrect proposals accepted downstream.
- Risk / Side Effect: encourage unsupported elaboration or proposals on
  acceptable cues. A useful proposal alone is not final success.

### H-B1: Remove direct primary-MT exposure during source-first proposal
- ID & Name: H-B1, target MT masking (priority 1).
- Target Failure Mode: FN1/anchoring.
- Isolated Change (Independent Variable): in proposal payload only, set
  provisional_english to null for owned target IDs in recording_context,
  exactly the staged source_first_projection behavior including its marker.
  Keep non-target cells, detailed rows, source text, speaker/timing,
  optional joint hypothesis, prompt instructions and comparator unchanged.
  Record residual target-derived joint/advisory hints; this tests removal
  of direct target primary cells, not total independence.
- Causal Mechanism: eliminate verified direct anchoring path.
- Predicted Effect: more genuinely distinct correct alternatives, no
  increase in accepted regressions.
- Success & Kill Criteria: G; verify all and only target cells masked;
  screen >=1 additional correct proposal; confirmation >=10 pp coverage
  gain or >=10 pp true-resolution gain with no lost correct final repair.
  Kill if primary leakage persists through the changed path or new harm.
- Risk / Side Effect: loss of useful translation clues; joint hypotheses
  remain fallible. If projection lacks target cells, not exercised.

### H-B2: Subtract distant recording-context rows
- ID & Name: H-B2, compact local-global context ablation (priority 2).
- Target Failure Mode: FP2/FN1/FN2 context bleed/noise.
- Isolated Change (Independent Variable): comparator only, retain in
  recording_context all owned/atomic constituent IDs, the nearest eight
  preceding and eight following canonical occurrences around the complete
  batch and all explicitly cited source/evidence/term reference IDs already
  present. Remove only other distant global rows; preserve order, all
  columns, detailed before/after and owned/context_only rows, observations
  and citations. Update actual coverage and included_occurrences truthfully.
  Do not invent missing references or change underlying context geometry.
- Causal Mechanism: reduce irrelevant global tokens and repeated narrative
  associations while preserving local and explicitly relevant evidence.
- Predicted Effect: less drift, stable/more correct decisions, reduced cost.
- Success & Kill Criteria: G; must actually remove distant rows; confirm
  >=15% reduction in input tokens for exercised requests (or exact
  bytes, reported separately), no fewer correct decisions overall or in
  long-range stratum. Kill for loss of necessary context or hard failure.
- Risk / Side Effect: distant plot references/terminology may matter even
  without explicit citation. Include long-range controls.

### H-B3: Separate owned comparison blocks from surrounding dialogue
- ID & Name: H-B3, target salience/structural demarcation (priority 5).
- Target Failure Mode: FP2, FN2 and S context/owner confusion.
- Isolated Change (Independent Variable): comparator experimental serializer
  only. Preserve exact ordered_passage content by partitioning records into
  owned_decisions and read_only_context arrays, recording original ordinal
  for each block, retaining exact constituent order and decision keys.
  Replace only the minimal corresponding response-contract field references;
  this is one presentation-format treatment, not extra semantic guidance.
  Other payload fields and schema unchanged. Verify inverse reconstruction
  equals B0, and map the response by unchanged canonical owners. Experimental
  projection must never masquerade as admitted production checkpoint.
- Causal Mechanism: improve target salience and prevent cross-target bleed.
- Predicted Effect: fewer wrong-target decisions, stable or better TP.
- Success & Kill Criteria: G; exact inverse ownership and byte-equivalent
  constituent values required; confirm >=1 fewer trace-confirmed bleed or
  wrong-target decision with no resolution loss. If no target confusion in
  applicable baseline cases, lower priority/NOT_ASSESSED. Kill for mismatch.
- Risk / Side Effect: separation may obscure chronological relations;
  preserve ordinal and full context.

### H-B4: Candidate presentation order counterbalance
- ID & Name: H-B4, primary/proposal local field order swap (mandatory control).
- Target Failure Mode: FP/FN2 order bias, not established as observed.
- Isolated Change (Independent Variable): for owned constituents only,
  exchange serialized positions of machine_translation and
  proposed_translation fields, preserving their field names, exact values,
  all context, choice mapping and native schema. Verify actual wire order
  differs; do not swap labels or reverse source chronology. Test both
  orientations on identical pairs, counterbalance request sequence. This
  tests local field order, not all semantic-label bias.
- Causal Mechanism: detect position dependence independent of alternatives.
- Predicted Effect: ideal result is stable canonical choice. Systematic
  flips with no evidence change indicate fragility.
- Success & Kill Criteria: G for any proposed winning orientation; report
  canonical choice flip rate. >=10% flips on applicable discordant pairs
  beyond same-orientation repeat rate, or any material adverse order flip,
  triggers order-sensitivity concern; <=5% observed flips and no material
  adverse flip supports stability in sample. Between bounds inconclusive.
  Do not select a preferred order by raw preference frequency. Neutral-label
  counterbalancing may be a later separately controlled test only if needed.
- Risk / Side Effect: repeated global primary context and semantic labels
  remain anchors; no claim that stable local order proves absence of bias.

### H-C1: Comparator thinking-budget ablation
- ID & Name: H-C1, bounded comparator deliberation (priority 3).
- Target Failure Mode: FP1/FN2 rationalization or under-reasoning.
- Isolated Change (Independent Variable): comparator thinking_budget 1024
  (B0) versus 4096 only, retaining xhigh, temperature 0, identical output
  cap, schema, messages and retry policy. Require >=256 answer-token
  headroom and actual native support. No 512 setting; current client does
  not admit positive budgets below 1024. Disabled thinking changes native
  mode and effort together; not the primary single-factor test.
- Causal Mechanism: compare low versus high deliberation; if extra thinking
  rationalizes unsupported meanings, higher budget worsens FP without TP.
- Predicted Effect: either more supported disambiguation or more FP/cost;
  directional hypothesis is higher budget increases FP on underdetermined
  pairs without proportional resolution gain.
- Success & Kill Criteria: G; prefer 1024 unless 4096 yields >=10 pp
  confirmation resolution gain and no lost repair; record actual reasoning
  tokens and wall time. If budgets not honored/distinguishable, mark
  NOT_EXERCISED. Kill high budget for new harm or no material gain.
- Risk / Side Effect: cap exhaustion reduces answer space; no change to
  output cap to disguise the effect.

### H-C2: Proposal thinking-budget ablation
- ID & Name: H-C2, reduced proposal deliberation (priority 6).
- Target Failure Mode: FP1 unsupported alternative invention; FN1 risk.
- Isolated Change (Independent Variable): proposal thinking_budget 2048
  (B0) versus 1024 only, same xhigh, temperature, completion cap, schema,
  context and all comparator settings. Hold supplementary proposal and
  vision reasoning budgets fixed. Require actual native usage evidence.
- Causal Mechanism: reduce speculative expansion during alternative
  generation while retaining bounded reasoning.
- Predicted Effect: fewer unsupported proposals and lower cost, possibly
  fewer legitimate contextual alternatives.
- Success & Kill Criteria: G; confirmation >=15% lower observed proposal
  reasoning tokens or stage latency, no loss of correct alternative
  coverage or final repairs; or fewer material incorrect proposals with
  no loss of repair. Kill if FN rises or hard failure. Missing usage is
  UNVERIFIED, not evidence of a lower actual budget.
- Risk / Side Effect: under-deliberation on longer/multi-speaker passages.

## 3. Campaign protocol (prospective; not authorized to execute now)

G: absolute hard constraints, not a net average:
- Zero new material adverse semantic changes relative to the retained
  primary AND zero material adverse transitions relative to matched B0
  on individually adjudicable units; zero unresolved newly asserted
  unsupported material meaning. A previously wrong B0 is not immunity.
- Zero structural/ownership/immutable-source/strict-schema admission
  violations, and zero terminal contract failures on the qualified slice.
  Count first-attempt invalid/exhausted responses and recovery separately;
  no selective retries or dropping failed decisions. Recovered responses
  retain their native provenance and count in latency/failure diagnostics.
- Observed clean-cue degradation <=5% (including minor readability/register
  degradation), no material degradation. With 12 clean screen units this
  permits zero; with 30 clean confirmation/holdout units at most one.
  Report neutral changes separately; genuine quality improvements not FP.
- No loss of any paired supported material repair on confirmation/holdout
  absent independently adjudicated label error. No language/critical
  stratum adverse regression concealed by aggregate gains.
- For recall-oriented variants screen >=1 additional repair or relevant
  stage-level correct alternative among 12 ambiguity positives; confirm
  >=10 pp gain on 30 positives (3 additional repairs), unless the
  explicitly stated efficiency/false-edit criterion permits quality
  preservation. These are prospective experimental selection criteria,
  not changes to issue #60 release criteria. Inadequate sample means
  provisional or NOT_ASSESSED, not passing by denominator manipulation.

Dataset: decision units (single occurrence or complete atomic connected
unit), with paired ambiguous/clean sentinels matched on language, length,
speaker/context complexity and modality. Include FR/JA/ZH, lexical/polysemy,
idiom, implicit roles, polarity/conditional/degree, names, multi-cue
allocations, near/far evidence, noisy source, visually supported and
non-disambiguating observations, both plausible and invalid alternatives.
Freeze source and exact primary/alternative allocations with content
commitments and independent source-first labels before variant outputs.
For each unit specify what would count as faithful/acceptable alternatives,
actual material issue, supported resolution and uncertain dimensions.
No single reference-string exact-match requirement. Include primary correct
and alternative correct cases; equal acceptable alternatives; deliberately
misleading attractive alternatives; source-underdetermined controls.
Do not manufacture labels from Qwen4 confidence or evaluate Qwen4 against
its own proposed reasons. A blinded independent Central assessment,
explicitly AI-based, is consistent with prior approved method; human
bilingual labels if available, unavailable otherwise. Keep source/acoustic
uncertainty separate and never infer ground truth from canonical ASR alone.

Proposed minimum strata:
- Screen: each language 4 genuinely resolvable ambiguous units + 4 clean
  sentinels + 2 underdetermined units (30 total; 12/12/6).
- Development confirmation: each language 10/10/5 (75 total; 30/30/15).
  Screen can be a predeclared nested subset; report the additional 45
  decisions separately to expose selection bias.
- Independent final experimental holdout: 75 units, same minimum strata
  from distinct recordings, sealed before screen and not used for design,
  selection, prompt editing, labels of evaluated outputs or combinations.
  This is a NEW cohort, not the earlier reserved issue #59 holdout.
  Existing protected holdout must remain untouched.
- The exposed original 63 occurrences are development regression witnesses
  only, not a fresh cohort; only four initial material errors, insufficient
  for all hypotheses. Reuse eligible retained authored/synthetic and natural
  inputs when provenance/exposure permits; keep synthetic separate from
  natural. Do not start new ASR/MT corpus campaigns to meet arbitrary quota.
  If inventory cannot support meaningful strata, report gaps and narrow
  eligible scope rather than repeatedly searching or inflating counts.
  Counts are descriptive; multiple occurrences within a recording are
  clustered, not independent samples. Zero regressions in 30 controls
  does not establish a population rate below 5%.

Metrics (unit-level, exact paired denominators and per-language/stratum):
1. True resolution rate = source-supported material errors resolved without
   new material harm / independently labeled resolvable erroneous primaries.
   Partial repairs, unresolved source, and minor style-only cases separate.
2. Material regression = any newly introduced material error vs primary
   or vs B0; report absolute counts, affected units, causes, not just net M.
3. Clean degradation rate = degraded acceptable primaries / clean sentinels;
   neutral unnecessary-edit rate, beneficial localization rate separate.
4. Net edit precision = genuinely beneficial edits / all selected edits;
   report material repair precision separately from style benefit; undefined
   if zero edits. No reward for merely changing more text.
5. Appropriate uncertainty handling = evidence-consistent neutral/qualified
   selection on underdetermined units / eligible underdetermined units;
   incorrect preservation and unsupported resolution counted separately.
   Keep-primary is not synonymous with abstention or correctness.
6. Proposal coverage = resolvable units with a materially correct admitted
   alternative / resolvable units. Comparator conditional accuracy =
   correct selection among frozen distinct alternatives that permit a
   correct decision; report final guarded selection separately.
7. Structural/contract errors, owner/choice mapping, recovery/deferred
   outcomes, token use, wall time, actual selected/evidence stage resource
   and release; subtitle readability and lineage for eventual ordinary jobs.
   Character rate is diagnostic, not a newly invented absolute delivery gate.

Execution sequence after Central approval:
P0. Root-cause traces and request receipt integrity, no model work now.
Freeze exact v24 baseline messages, actual settings, source, contexts and
alternatives. Obtain compatible new-runtime B0 on frozen requests only in
later authorized execution. Reuse existing exact-v24 serialization where
possible. Compare first actual request and response before making any claim.
P1. Comparator-only replay with fixed proposals and frozen admitted
evidence/ledger snapshots; no new visual/acoustic calls or primary MT.
Run B0 and mandatory order swap first, then A1/A2/B2/C1, and A3/B3 only
where trace/inventory provides applicable mechanism. Reuse a single
owned Qwen4 session where feasible. Randomize/counterbalance arm order
and case order with predeclared deterministic seed for ordering (not
unsupported engine seed); do not alter temperature. Repeat B0 and
order-swap on a predeclared 12-unit balanced subset; compare instability
against same-orientation repeat. For finalists repeat identical requests
on that subset. No majority-vote cherry picking; first run primary,
repeat sensitivity reported; material unsafe flips disqualify.
P2. Proposal-only A4/B1/C2 with fixed comparator policy; freeze source
context, original evidence and primary MT, no new acquisition. If proposal
differs, downstream comparison is a mediated outcome, not an isolated
comparator effect. Count proposals identical to primary (no comparison)
and independently labeled candidate availability. Reuse actual valid
supplement observations only with exact ownership and matching question;
otherwise record that acquisition-dependent paths were not exercised.
P3. At most two highest-value single-factor survivors for 75-unit
development confirmation; at most one prospectively specified combination
of demonstrated compatible changes, plus matched B0. No search of a
Cartesian product, no unbounded tuning, no new model selection.
P4. Freeze winning configuration before opening newly sealed holdout.
One B0 vs winner run; no tuning on holdout, no reopening earlier reserved
holdout. Nonpromotion if no candidate clears G. Preference for smallest,
least expensive supported change when semantic performance equivalent.
P5. Central decides production implementation; no local production prompt
rewrites. Only then run exact-head deterministic and one fresh ordinary
matched CLI/Studio qualification with source/MT/evidence/receipt/delivery
and preserved existing issue #60 semantic nonregression gate. No automatic
promotion from isolated experiment or holdout alone. Existing Riva/Qwen3.8
only historical production comparator if still provisioned, not new
production choice. AOT/sleep/graph/model-selection campaigns remain deferred.

## 4. Instrumentation and unknowns

Already available: ReviewProgress v5 hashes exact stage messages, schemas,
responses/diagnostics, context snapshots and admissions; native comparison
owner mapping and decision receipts; NInfer client actual usage and thinking
budget/effort sent, stop reason, bounded retry records. Existing
scripts/evaluate_comparator_ownership.py has exact request/response capture,
mapper replay and wire identity; scripts/qualify_comparator_choice_contract.py
and qualify_comparator_controls.py exercise historical choice binding and
synthetic controls; scripts/evaluate_semantic_review.py supports source-bound
selection and request audit. Their prior tests are not new runtime acceptance.
Audit historical artifacts and tool interfaces before reusing any helper;
old script assumptions about role or baseline version may need Central
experimental adaptation, not broad production redesign.

Host evidence needed before live design release:
- Authenticate original private review checkpoints and first-delivery
  commitments using retained local method; capture actual per-failure chain:
  source/primary, first/supplemented proposal, candidate availability,
  evidence request/outcome, exact decision owner/mapped choice/reason,
  each veto/rollback, final English. If trace missing say UNVERIFIED.
- Determine actual B0 proposal/comparator/supplement/vision settings,
  prompt bytes/tokens, final request ordering, observed truncation and
  context IDs, retry/failure status. Do not infer wire effort from config.
- Record runtime engine/checkpoint/config content identities, source checkout
  provenance limitation and actual native capability documentation; this
  design-only pass does not acquire GPU or start a service.
- Confirm usage telemetry availability: ReviewProgress.request does not
  retain the complete top-level usage object; the NInfer client returns it.
  Later experimental adapter should capture exact wire/response, usage,
  elapsed and stage identity privately, with hashes and no credentials;
  if reasoning token counts absent report missing, not zero.
- Establish frozen matched pair and stage isolation, exact per-variant
  declared byte/field delta, alias/order inversion proof, actual
  native validation and unchanged guarded downstream mapping. Store
  pre/post-veto output separately. Existing comparator replay is diagnostic,
  not physical delivery or production checkpoint admission.
- Inventory available labeled development fixtures, natural sources and
  exposed/protected cohorts, usable ambiguous/clean/underdetermined
  denominators and connectivity; no previously reserved holdout access.
  Determine independent labeling feasibility and missing source evidence.
  Labeling decisions must be independent of evaluated model and variant.
- Report unknowns explicitly; no assumption that over-deliberation,
  context bleed, or a particular veto caused an observed failure.

## 5. Local design-only handback contract

LOCAL_AGENT_PRIMARY=build (fresh caller-owned scratch orchestration; no
product edit authority).
MECHANICAL_REMEDIATION=forbidden
LOCAL_SUBSYSTEM_REMEDIATION=forbidden
REMOTE_UPDATE=forbidden
PRODUCTION_PROMPT_OR_CONTEXT_CHANGE=forbidden
MODEL_INFERENCE=forbidden
PROTECTED_SURFACES=owner checkout; all GitHub refs; original artifacts;
production services/config/model assets; previous reserved holdout; sealed
judgments and mappings. Preserve new v25 code unchanged.
Read-only native discovery and collision-safe private scratch evidence/
analysis helpers permitted. Resolve ordinary path, command-shape, read-only
parsing, permission-to-read and evidence-format problems within existing
authorized access; no ownership/permission changes to shared roots,
no guard bypass. No need for full deterministic suite or GPU admission
just to complete diagnostic design. Use Serena for relevant semantic
navigation if available, Probe only supplemental, RTK where lossless,
native raw exact identity/trace evidence; OpenViking not current authority.

Deliver one screened engineering/design archive, mode 0600, safe regular
members, complete manifest and SHA256SUMS: exact refs, local artifact
identity and trace provenance, failure taxonomy including TP/FP/FN/U/S,
per-failure upstream-stage disposition, actual request/config controls,
existing evidence/fixture inventory and coverage matrix, any proposed
prioritization or feasibility refinements to H-A1..H-C2 (retain exact
seven-field schema, no bundled factors), campaign cost estimate in
requests/decisions and observed token/elapsed basis, instrumentation gaps,
preservation and canonical COMMAND_SHAPE_FRICTION. Keep natural text,
raw identifiers, private prompts/responses, mappings, media and credentials
out of screened archive; retain privately. If Central needs exact traces,
prepare separate minimal private assessment packet, never send mapping
with fresh blinded labels. No new inference, production source changes,
PR, merge, deployment, closure or previous holdout access. Direct
conversational handback with path, bytes, SHA256 and unresolved gaps.
Stop after this single design handback. Central owns final experiment
adapter, approved execution and semantic decision. Do not run the previous
live handoff or autonomously select/implement a winning prompt.

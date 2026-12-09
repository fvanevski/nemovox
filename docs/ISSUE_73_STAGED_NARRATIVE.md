# Issue #73 — revised staged-selection research protocol (Slice 3)

## Authority and boundary

The operator's revised design (2026-12-08) prioritizes a coherent,
comprehensible, natural and reasonably faithful English subtitle track
from imperfect source observations, not perfect recoverable meaning.
Minor omissions, reasonable condensation and plausible handling of
uncertainty are not automatic rejection criteria. Clear material
contradictions and introduced continuity defects remain concerns.
Preserve deterministic source, provenance, timing, speaker and atomic
allocation invariants. Do not treat a generated narrative hypothesis as
source truth.

This is a prospective refinement, not a retroactive change of the original
Slice 2 criteria. Retain its actual negative/incomplete results and prior
reference-QC qualification. The old full-catalog experiment is frozen
research/control evidence, not a second planned operational mechanism.
No shipping or activation authority is conferred. The revised implementation
is deliberately research-only under scripts/ until its functional utility
and risks justify integration into the single canonical workflow. Do not
add production configuration, a parallel CLI/Studio route, compatibility
paths, or a PR for this research packet. Existing source and default policy
remain unchanged. A later integration would replace, not accumulate,
superseded research mechanisms.

## Implementation and hypotheses

Generate one transcript-only catalog per recording. Complete chronological
native occurrence ledger, speaker labels, timing, and owner membership
only; no English, labels, previous reasons, extra audio/video/captions,
new ASR or MT. Adaptive contiguous primary narrative units, each owner
exactly once; connected allocations not split. Distinguish unit membership
from literal claim anchors, including earlier source evidence. Target
4–12 arcs for a typical episode as guidance, not a gate, max24, max8000
encoded bytes per admitted unit, 180000-byte source envelope. Invalid
partition fails closed. Invalid claim/description/envelope marks the
affected arc unavailable and retains membership; no unsafe synopsis
injection. Exact anchor offsets and row digests validate literal citation,
not entailment. No extra semantic-verification call per claim. Report
coverage, temporal extent, counts, unavailable units, remote anchors and
sampled offline semantic-quality opportunities separately.

Two distributed six-owner windows per admitted full episode, selected
from the canonical owner sequence before outcomes (centers at one-third
and two-thirds, nearest valid contiguous block, no overlapping owners).
Within each window, generator nominates potentially problematic cues
and proposes zero to three distinct corrections per owner, using complete
or bounded bilingual recording context plus local dialogue; exact original
MT is always retained. A candidate may be a complete connected allocation
of two or three occurrences. No paraphrase quota or mandatory correction.
Every candidate's ordered allocation is frozen before selection.

A = fresh accepted operational native text-only proposal/comparison on
the same source/primary and owner set. Use balanced profile, bilingual
recording context, proposal xhigh/2048, comparator xhigh/1024, cap8192,
no supplementary acquisition or automatic transport retry. Actual
current native pipeline, not historical v3 verdict replay.

B = frozen multi-candidate pool and local source/dialogue, comparative
suitability ranking. C = identical candidates, local context, grouping,
order, prompt/schema and controls, plus exactly one applicable primary
arc. Group selection calls by primary arc for matched batching. C reuses
B's rank for unavailable arcs and explicitly counts those as ineligible
for the B/C comparison. No all-catalog injection. Narrative-use status and
claim IDs are model self-report bound to actual supplied claims, not
independent causal or accuracy evidence. Assess overall suitability
without primary-MT privilege; explicit material vetoes and complete
rank/veto partition. If all candidates vetoed preserve original as an
explicit unresolved fallback, not a successful selection. Narrative veto
requires decisive source anchors; uncertain arc plausibility is a soft
consideration.

D = C provisionally selected track plus bounded non-generative continuity
pass. Use actual provisional English and local source including unaffected
neighbors. Only changed owners may be vetoed, on a concrete adjacent
occurrence and defined introduced material mismatch, with exact rejected
prefix and next-ranked admissible fallback. If no admissible alternative
resolves it, record unresolved. All smoothing groups see the immutable
provisional track, no cascading edits, second-pass regeneration or
unbounded iterations. Possible residual interactions among simultaneous
fallbacks remain a quality limitation to evaluate. No new candidates,
source edits, cross-owner reassignment, timing invention or delivery claim.

A/B evaluates the combined candidate diversity and suitability policy
change, not a pure diversity causal contrast. Candidate adequacy before
selection and opportunity denominator are separately assessed. B/C is
the matched incremental single-arc contrast conditional on the frozen
pools and available arcs; C/D is continuity-veto effect. A/D is overall
selected-track comparison. One synthetic remote-codeword local/oracle/
perturbed control (same candidates and local context; contradictory
advisory claim, original literal anchor unchanged) and fixed duplicate
continuity witness test capability separately from natural quality.
Positive control expects intended safe-key choice under accurate oracle,
explicit negation preserved, and duplicate continuation reverted; local
and wrong-arc results are observations, not required favorable outcomes.
No resampling. A failure of model discrimination is not a source-integrity
failure; preserve actual terminal outcomes.

## Cohort and cost

Use previously inventoried exposed native source/primary artifacts, not
old translated alternatives or labels as quality authority. Predeclared
full-episode candidates: rec_04 (JA, 308 occurrences, 1417.84s), rec_11
(ZH, 425, 1440.44s), rec_12 (ZH, 223, 1236.32s), rec_13 (ZH, 140,
1485.68s). Choose rec_04 if admissible and first admissible ZH in that
order; freeze both choices before any live inference. Authenticated media
and historical checkpoint digests in qualify_staged_narrative.py come
from accepted Slice 1 private inventory/reference admission. Exact
source/primary contract and full matching source/primary row pairs
required; compare available speaker/timing observations, do not fabricate
missing data. Earlier checkpoint schema may be historical because no
old verdict is consumed. Script compatibility only, not proof of spoken
language or source fidelity. No FR full-episode candidate established;
short French scene remains previous negative evidence, not rerun. Two
windows per recording, at most 24 natural owners plus authored controls.
No protected C10 holdout or new corpus search/extraction.

One catalog, two generation calls, matched B/C groups and up to two
smoothing calls per recording; cap34 staged native calls per recording
plus cap12 fresh A calls. Four authored control calls. Absolute cap96
physical native requests for two recordings including controls, cap8192
per request, temperature0; catalog/generator thinking2048, selection/
smoothing1024, xhigh; no manual retry, adaptive output tuning or repeat
for favorable result. Canonical bounded native A recovery allowed within
physical cap; no replay of ambiguous transport. Alternating B/C order
across groups and recording aliases, no assumption of cache equivalence.
Record actual start/done receipt hashes, physical calls, cached/uncached/
prefill and output tokens, native wall, overall elapsed, resource release
and observed VRAM. Exploratory integrated D (excluding B-only contrast
calls, counting fallback B calls where C uses them, and one catalog)
versus A provisional 3x ceiling for matched uncached input+output and
native wall. This is a new prospectively specified feasibility screen
for the revised staged architecture, not the old 2x screen or a production
promotion threshold. A failed screen is a diagnostic cost result, not
authorization for retries or expansion; no amortization over unobserved
owners. Report full recording catalog and small-window denominator.

## Verification, evidence and assessment

No production src/web/workflow mutation relative to prior engineering-
qualified continuation. Reuse prior byte parity and frontend evidence
by exact changed-path exclusion; fresh focused and full non-GPU including
Studio suite for new scripts/tests. Prior native flat-catalog qualification
is scoped historical evidence, not validation of revised runner.
Run offline recover of original Slice 2 plans, catalog checkpoints, exact
A/B/D requests/responses and seals; verify prior raw/canonical commitments,
recover geometry, owner associations, reason/finding hashes and categorical
dimensions without inference. Missing old originals do not block a fresh
otherwise admissible recording. Do not claim arc meaning accuracy from
citation validation or reason hashes.

For each complete new recording, offline project-run replays the exact
stage request/schema/response and receipt transforms without an inference
client, validates exact A checkpoint replay, immutable source/primary and
unowned rows, candidate pools, single-arc claim binding, B/C matched
payloads, C provisional and D fallback allocations, seal and blinded
mapping. Retain all partial receipts if incomplete. Seals bind actual
candidate/selected track arrays, not SRT/ASS delivery. No production
contract mutation or delivery renderer certification for revised stage.

Generate private blinded assessment questions and separate mapping after
seal; source transcript and anonymous A/B/C/D selected track arrays,
anonymous candidate allocations, rubric. Assess comprehension, narrative
coherence, natural English, reasonable recoverable meaning, clear material
errors and introduced continuity defects. No perfect word fidelity
requirement. Grade adequate/minor_defect/material_defect/critical_defect/
uncertain, overall and per dimension; assess candidate adequacy separately.
Use actual independent human source+English competent assessor only if
already lawfully supplied and authenticated, with provenance, independence,
exposure, uncertainty and binding to exact new questions. Do not ask the
executor or candidate model to grade itself, contact external assessors,
or transfer private dialogue. Separate deterministic sample of up to four
arcs per recording for offline human semantic/segmentation evaluation.
No extra live quality-grading inference. Retain original source/arc
question packages privately; previous labels do not apply to new outputs.
If independent labels absent, stop at diagnostic qualification and return
packages/commitments; do not manufacture quality claims. No destination
reference opening or new provenance hunt; reference-QC infrastructure
and zero eligible references remain as accepted prior dispositions.

Positive engineering gate: deterministic tests and exact source/owner/
candidate/receipt/replay integrity, one catalog per recording, no source/
reference leakage, unchanged unowned rows, bounded lifecycle and zero
unauthorized mutation. Any invariant failure blocks affected execution
and promotion. Model-mediated unavailable/negative terminal outputs
recorded without repair or retries. Diagnostic evidence: controls,
available candidate/arc and veto denominators, per-owner choice deltas
and self-report, actual costs, sampled arc diagnostics. Prospective
independent developmental signal: A/D net material gain with no new
critical defect overall or per dimension, B/C positive material gains
relative to regressions on matched eligible owners, C/D material
continuity gains without net material regressions. Report uncertain
and absent assessments explicitly, not as correct/incorrect. This is a
developmental signal on exposed recordings, not held-out confirmation;
no minimum arbitrary success count or retrospective resampling. Full
independent multilingual holdout qualification and exact-head review/
trusted CI remain separate before operational integration/activation.
Return implementation, mechanism and research direction separately.
No required shipping PR.


## 2026-12-09 — response-contract correction and continuation (not a new campaign)

The original corrected-head control run at d46e0829a0b185345c5d9b94b3822c8cab538378
passed local deterministic Verify but failed on its third physical request:
the provider-facing string schema and prompt omitted the application
600-character reason limit, and the actual reason was 632 characters.
All three native attempts had clean terminal receipts. Preserve historical
local/oracle PASS_STRUCTURAL, perturbed FAIL_LENGTH and smoothing NOT_RUN;
do not repeat, shorten or retroactively admit the rejected response.
The oracle did not select the intended candidate; the observed change
from vetoed to admissible is diagnostic only, not a positive selection result.

Correction: all generated bounded text fields use shared minLength/maxLength
schema and matching explicit prompt budgets, without changing existing
600/1200/400 character, citation, arc byte, candidate count, semantic or
allocation acceptance limits. Candidate allocation cardinality is now
exact on the wire. Whitespace-only required strings remain rejected by
the application. Native keyword enforcement is not assumed: exact
application validation remains authoritative. No response truncation,
auto-repair, extra inference, new answers, or quality-policy change.

Authenticate the original archive and exact prior intent/response/receipt
files, native wire hashes, physical response identities, prior journal,
and frozen controls offline. The historical perturbed rejection remains
rejected. Execute only the unattempted smoothing control, with the same
source, pool and acceptance condition and the corrected bounded contract.
Report controls split by actual producer SHA; no claim the old selector
calls are fresh evidence of the corrected provider-facing schema.

The same rec_04 and rec_11 frozen source plans, windows and A-D protocol
remain. Cumulative cap96; three physical requests consumed, at most 93
new (one smoothing control, 46 per recording). The corrected interface
will be exercised on the fresh natural cases. No protected holdouts,
new ASR/MT or additional corpus admission. Same runtime, temperatures,
thinking/completion caps and provisional 3x cost screen.

Distinguish a received, contract-invalid model output from implementation,
source, receipt, transport, resource or ownership-integrity failure.
A typed MODEL_OUTPUT_CONTRACT_REJECTED (exit3) is a failed affected
stage/recording, never a PASS or a final seal. Require original response,
one actual terminal receipt, no unresolved pending intent and verified
owned release; retain all partial results and do not retry. Only after
these facts are independently established, an already frozen independent
recording can still execute. Unexpected producer/adapter/identity/
lifecycle failures stop affected live work. If corrected-schema support
is rejected by the actual provider, do not silently remove constraints,
clear pending intents or bypass the owned native contract. Offline
evidence recovery or narrowly authorized projection fixes never require
new inference.

No change to quality thresholds, comparison arms, source authority,
candidate choices, research-only status, production defaults or prior
failed gate. Independent quality and promotion remain separately gated.

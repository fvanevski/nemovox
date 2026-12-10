# Issue #73 — Slice 4: narrative situation models and downstream utility

Status: prospective research protocol, not production authorization.
This protocol supersedes only the generation/selection research design of
Slice 3 for the next campaign. It does not retroactively change the previous
failures, #73 production promotion gate or accepted main/defaults.

## Governing objective (operator-approved design refinement)

Nemovox reconstructs the best defensible, comprehensible, coherent and cogent
rendering of the story from incomplete and imperfect source evidence. Exhaustive
or exact fidelity is not achievable within the project's scope. Reasonable
inference, natural linguistic adaptation and contextual reconstruction are
integral, not exceptional concessions. Coherence is legitimate evidence for
preferring one source-compatible interpretation over another, but is not
independent proof of correctness. Reliable contradictory evidence, consequential
source polarity, events, ownership and timing must not be overridden to make a
story fit. Source transcription itself may be incomplete or unreliable.

The semantic product is a natural-language description of the unfolding
situation, not a dossier of enumerated propositions. Segment at changes in
the situation relevant to interpreting dialogue (objectives, participants,
relationships, conflict, causal direction, developments), not presumed physical
scene cuts or fixed length. Relevant preceding and subsequent dialogue may
inform any unit. Distinguish character beliefs, chronology and changed
circumstances from contradictions. Earlier and later narratives are defeasible
interpretations; chronological priority and repetition confer no authority.

## Competing hypotheses and interventions

- N1: a single global transcript-only joint adaptive segmentation and prose
  generation request.
- N2: exactly three sequential global-aware batches with explicit admitted
  preceding descriptions and revision nominations. Each request retains the
  complete source transcript. Each batch chooses actual end boundaries; loose
  first/second end bands around one-third/two-thirds (plus/minus floor(n/8),
  leaving owners for subsequent batches) bound request cost, not arc length.
  Final batch covers the remaining owner ledger. This is a bounded progressive
  variant, not unconstrained optimal segmentation.
- N3: one retrospective reconciliation of the exact admitted N2 partition.
  The reconciler sees the full source, all initial descriptions and nominations.
  It must address all nominated units, can identify other materially affected
  units, and may retain, qualify, revise or preserve ambiguity. No recency
  priority; consider source support, explanatory adequacy, coherence, competing
  interpretations, perspective, chronology, unsupported assumptions and residual
  uncertainty. Unlisted units byte/object-identical; no boundary/source changes
  or recursive rounds. Revisions are simultaneous, never cascaded automatically.

N1/N2 differs in both segmentation and elicitation/serial construction; no
claim to identify the independent segmentation effect. N2/N3 isolates a
bounded reconciliation intervention on identical initial narratives and
membership. A fixed-segmentation comparison or live in-construction revision
may be a subsequent hypothesis only if results warrant; not this campaign.

Representation: complete recording source-only ordinal ledger with exact
source text, speaker/time and atomic-owner mapping. Each model unit gives
inclusive end owner, natural English narrative, and 1–24 distinct supporting
occurrence ordinals. The application derives start/member assignment, times,
canonical IDs, full literal source spans and source-row digests. This replaces
generated claim-by-claim quotes with dereferenced exact source spans; a
supported reference is not semantic entailment, nor is the inference itself
source truth. Invalid per-unit description/support is unavailable, never
injected. Noncontiguous/incomplete membership rejects the affected catalog.
Maximum 48 units and 8000 characters per description are broad operational
bounds, not targets for desired number or verbosity; no prescribed word
count. No destination English, previous decisions or model reasons in
catalog requests. No external plot knowledge, media or additional ASR/MT.

## Frozen natural cohort and downstream arms

Use only rec_04 (JA, 308 source occurrences/308 owners) and rec_11 (ZH,
425 occurrences/302 owners), same exact prior contracts, retained input
checkpoints, provenance, plans, two six-owner windows and model runtime.
These are exposed development cases, not independent holdouts. Baseline A
was completed at 65b58c5e211575a4d6b1e3cd86e169197260523c (4 physical requests
each); reuse only after authenticating raw checkpoint/report/selected output,
source/primary/geometry/owner scope, prior plan and actual native receipts,
then offline replay of final bound comparisons. Authenticate the two failed
catalog receipts and retain their FAIL_LENGTH status; do not run A or them again.

Generate fixed pools once per recording (one request per frozen six-owner
window, maximum three distinct corrections plus original, exact allocation).
Generation never consumes catalog or prior reviewed English. Catalog generation
and candidate generation are logically independent; known terminal output
failure or deterministic pre-request capacity rejection of one does not
preclude independent work. No stochastic retry or favorable resampling.

B = local dialogue selector. C1/C2/C3 = same selector with N1/N2/N3's one
applicable narrative per decision. All four share exact prompt, schema,
candidate pool/order, local dialogue, grouping and inference controls; only
the per-owner narrative slot changes. Fixed pairs within each six-owner
window (six groups per recording); omit owners with no distinct candidates
identically across arms. Explicit per-owner arc binding; multi-owner requests
can see another owner's applicable narrative, so isolation of internal
attention is not established. Rotate arm order by group and recording.
If any active owner lacks a valid narrative in a group, that treated group
is unavailable, not silently replaced with B or a synthetic narrative.
Retain no-candidate original decisions separately from actual comparisons.
Track only complete arms; partial individual decisions remain diagnostic.

D1/D2/D3 = same non-generative continuity smoother applied separately to
each complete provisional C1/C2/C3 track. Both window calls see the same
frozen provisional track; reject a prefix of admitted rankings for clear
introduced continuity defect, next admissible candidate or explicit unresolved
retention. No new text, changed source or recursive optimization. Preserve
every owner, occurrence, order and primary alternative. Compare B vs Cj
at matched candidate-opportunity denominator, C1 vs C2 combined strategy,
C2 vs C3 reconciliation, Cj vs Dj smoothing, and A vs Dj integrated result.
A vs B changes candidate diversity and selector policy together; not an
isolated causal estimate. No mandatory original selection where another
source-compatible alternative is more defensible and usable.

## Authored reconciliation controls and stopping rules

Four fresh synthetic French controls with fixed initial narratives and source
(no expected answer labels sent): wrong early sole punishment inference
vs protective later statement; correct earlier medicine evidence vs later
deliberate deceptive jewels inference; initially safe bridge later collapsed
(temporally compatible); ambiguous noise/guard/sailor without enough
evidence. Expected qualitative capabilities respectively: reconsider early
unsupported motive while preserving distinction between character belief and
events; resist rewriting well-supported early account to match deception and
reconsider late error; preserve valid time-dependent descriptions; qualify
unjustified certainty rather than favor chronology. Any coherent defensible
alternative supported by the actual fixture is acceptable; report actual
dispositions and prose, not arbitrary exact-string expected outputs. Do not
resample controls to obtain desired behavior. These test reconciliation
capability, not natural quality or independent labels.

Historical 14 physical requests consumed (3 historical selector controls,
1 smoothing control, 8 A, 2 failed catalogs). Maximum new:
4 fresh reconciliation controls + 2 x (N1 1 + N2 3 + N3 1 + generation 2 +
6 pairs x 4 selectors 24 + smoothing 6)=78; cumulative maximum 92 <=96.
Remaining four requests are not an allowance for retries, extra cases or
tuning. Only each predeclared fresh control/episode/stage once.
Narrative and reconciliation cap32768, candidate/selector/smoother16384,
thinking2048 for narrative/generation,1024 selector/smoother; xhigh, greedy
temperature0, no retry. The preserved A is unchanged at historical cap8192.
Completion ceilings are admission envelopes, not desired length/cost.
Fresh Qwen4Snapshot must match prior runtime/config and actual context
capacity. Canonical native wire-byte proxy plus completion cap must fit;
never lower caps or evade native ownership/admission to force execution.
A pure pre-request capacity rejection or terminal model response rejection
is a failed affected stage; preserve and continue independent work if
integrity/ownership remain intact. Unresolved native attempts, unexpected
adapter/source/receipt/ownership defects or unsafe capacity stop affected
live work. No new model, download, eviction or config changes.

## Evidence and interpretation

Exact source/tree/runtime, actual requests/schema/response, complete receipts
including terminal/pending and producer exits, original failed results,
raw source and selected outputs host-only. Offline exact reconstruction of
every completed/partial observation with the same request semantics; preserve
producer identity separately from offline exporter if mechanically corrected.
Screened transport includes source/owner and arc membership/geometry,
support ordinals and source-span commitments, description hashes/lengths,
nomination/revision dispositions and reason commitments, candidate allocation
hashes, matched decision/choice/rank/veto/use/smoothing and receipt metrics,
unavailable cells, boundary comparisons, per-arm native cost. Full synthetic
control prose may be shared after screening; no actual media/dialogue,
reference text, raw prompt/reason/thought, host-private paths or secrets.
No inferred semantic accuracy from exact occurrence binding.

Primary intrinsic evaluation: internal coherence, boundary appropriateness,
long-range context, inferential calibration, decision relevance, unsupported
inference. Compare N2/N3 per same unit; N1/N2 boundary and description
comparisons are not identical units. Primary extrinsic evaluation:
comprehensibility, narrative coherence, natural English, reasonable recoverable
meaning, material errors, introduced continuity defects. A defensible
interpretation is not defective merely because an alternate is plausible.
Freeze separate blinded human catalog/track/candidate packages and mappings;
no self-grading. Independent source-relative grades require assessor
competence/independence, blinding, exact package digest and complete
denominator, report uncertainty and new critical regressions. No independent
labels presently admitted; absence BLOCKED, not quality failure. No new
reference access or protected holdouts. Existing reference-QC isolation
evidence reused unchanged; no production render attempted.

Compute native uncached-input plus output and native-wall ratios per completed
Dj: appropriate N1 or N2 or N2+N3, shared candidate generation, corresponding
Cj and Dj, vs authenticated actual A. Exclude other experimental arms, disclose
their actual total campaign cost and all historical failures separately.
Provisional 3x exploratory screen unchanged; incomplete arms NOT_COMPUTABLE,
no assumed future whole-episode amortization. Measure actual lifetime/VRAM
separately, not infer theoretical throughput from cap. Do not reinterpret
old2x screen or old3x failures.

Engineering acceptance: deterministic exact-source focused/full non-GPU/
Studio, unchanged frontend/disabled parity by exclusion; source/owner/
citation/selection/receipt/lifecycle integrity, exact offline reconstruction
of every terminal observation, no privacy leakage. Model-mediated negative
results or unavailable treatments remain legitimate observations, not engineering
PASS of affected mechanisms. Exposed cohort and synthetic controls can
support scoped mechanism plausibility only; compare observed material
gains/regressions against separately admitted independent labels if available.
Do not promote on flips, coherence alone, self-grades, or missing required
independent/held-out evidence. Production #73 acceptance and activation
remain separate; no PR required for a negative research result. Central
adjudicates engineering, capability, elicitation, natural integration,
independent quality, cost and research direction separately, then stops or
proposes only supported further refinement. No automatic further campaign.

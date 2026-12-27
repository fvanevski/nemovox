# Canonical semantic controls (version 1)

The accepted ordinary architecture is Hy-MT3 with bounded failure-only PLaMo recovery, plus balanced contextual review through owned NInfer native Messages ([#67 final deployment acceptance](https://github.com/fvanevski/nemovox/issues/67#issuecomment-7523222263)), with subsequent deployed Studio/delivery (#70), opt-in narrative (#73), resource consolidation (#76), practical opt-in (#78), guarded automatic presentation/caption advisory (#86), verified-error recovery (#88), adaptive semantic assistance (#93), measured physical authority (#97), and execution provenance (#99). Optional advanced semantic stages remain disabled by default; report-only caption advisory and adaptive semantic assistance are automatic on the ordinary native route. No model download, alternate reviewer, source rewrite or experimental mode is implied by configuration.

CLI: `generate-subtitles --semantic-config PATH ...`. Studio: advanced semantic JSON, passed through the same validated configuration to its child CLI. Both use the same dependency validation. Offline rerender uses the admitted translated contract, not newly supplied semantic controls.

| Field | Default | Admitted alternatives |
|---|---|---|
| version | 1 | 1 |
| advisory_gap_nomination | null (automatic) | false (off), true (request on admissible native review); report-only |
| primary_pressure_conditioning | false | true with practical bilingual staged selection, both formats and dwell not disabled |
| corrective_realization_limit | null (automatic, ceiling 32) | 0 (disabled control), 1–32 (explicit owner cap); requires ordinary native bilingual English review (#114 candidate) |
| narrative_context / narrative_reconcile | off / false | global, progressive; reconciliation requires progressive |
| staged_selection / comparison_context | false / recording | staged selection; recording, local, source, practical (requires staged selection; alternative to narrative catalog) |
| continuity_smoothing | false | true with staged selection |
| interpretation | off | source |
| hypotheses | 1 | 1 or 2, with optional second materially distinct reading |
| adjudication | off | source_supported, requires interpretation |
| realization_use_interpretation / comparison_use_interpretation | false / false | independent booleans, require interpretation |
| uncertainty_policy | advisory | preserve_primary_on_unresolved (requires adjudication; whole guarded connected allocation) |
| proposal_source_projection | standard | mask_targets, source_only (remove provisional MT and joint hypotheses from the proposal's detailed/global projections; explicit glossary/observed/advisory context remains) |
| meaning_policy | standard | meaning_contrast |
| context_mode | null (bilingual) | english, bilingual; source interpretation and source-only projection require bilingual |
| context_max_bytes | null (160000) | 1024..180000 |
| context_before / context_after | null (5 / 4) | 0..64 |
| batch_size | null (12) | 1..64 |
| proposal / comparison / interpretation_inference / adjudication_inference | null | StageInference object below |

Interpretation consumes a positive allowlist of native source rows with exact occurrence IDs and source quotations. Its readings are advisory, not new source observations or established identity. Without adjudication, unresolved interpretation is not automatically a selection veto. Conditioned proposal and comparator requests preserve exact owner mapping. The comparator still chooses only between the two actual English allocations; mandatory ownership and evidence guards remain in force. Hard preservation has prior mixed/negative evidence and is not the default or a safety authority. See [architecture and prior evidence](ISSUE_60_CANONICAL_MECHANISM_ARCHITECTURE.md).

StageInference: `{"effort":"low","thinking_budget":2048,"max_tokens":8192}`. Effort none/low/medium/high/xhigh; none requires zero budget; enabled thinking requires at least 1024 tokens and 256 tokens of final-output headroom and must fit the application answer reserve plus 16 closure tokens (see below). The integer base max_tokens range is 256..262144, further constrained by context admission. Optional retry_max_tokens exceeds max_tokens and is at most 32768. Explicit stage controls use native Messages, not an implicit effort fallback. Compact non-native-occurrence comparison recovery preserves the chosen effort, thinking budget and base completion cap, but cannot expand its completion cap again; it is already the bounded alternate response-format recovery. The ordinary selected proposal, batched evidence proposal and comparison use high/16384/24576; proposal stages allow a bounded 32768 retry and native comparison recovery uses bounded decision batches. One call owns up to 12 lines, so thinking is sized for the batch and the answer keeps a separate 8192 tokens. Qwen4 distinguishes only low, high and xhigh; NInfer renders medium as high. A comparison `reason` that is blank or filler is derived from the row's two substantive meaning bases and marked `normalized` in the outcome diagnostic; without both bases the row is still rejected. When enabled, interpretation and adjudication default to low/2048/8192 and low/1024/8192 respectively. Programmatic base completion limits can be larger. These defaults are not newly proven optimal. The complete text wire byte count plus 8192 overhead is a conservative proxy admitted against the declared context and completion allowance; it is not an exact token count. Images retain native usage checks and actual capacity/closure observations. Runtime identity and native usage/attempt receipts must be verified in qualification.

Example (explicit opt-in):
```json
{"version":1,"interpretation":"source","hypotheses":2,"adjudication":"source_supported","realization_use_interpretation":true,"comparison_use_interpretation":true,"proposal":{"effort":"low","thinking_budget":2048,"max_tokens":8192},"comparison":{"effort":"low","thinking_budget":1024,"max_tokens":8192}}
```

Do not infer a semantic improvement from accepted JSON, valid receipts or successful model execution. Required semantic failures preserve actual primary MT and block successful ordinary delivery. Incomplete interpretation attempts cannot silently become valid advisories. Known incompatible progress may require explicit fresh translation; an unknown native POST preserves a durable unresolved intent blocking same-directory execution, including fresh flags. Incompatible semantic or observed runtime identity invalidates dependent review state, not compatible independent primary MT. The current integration has completed #67 scoped operational qualification; #62 is historical. Future changed controls and mechanisms require appropriately scoped deterministic and fresh operational/semantic qualification. The revised material comparison below was deployed and accepted in #73; qualification follows [AGENTS.md](../../AGENTS.md#development-contract-functional-requirements-and-proportionate-admission), preserving actual integrity and meaningful semantic safeguards.

## Native material-narrative comparison

The accepted #73 ordinary policy assesses the exact existing primary and proposal against shared consequential meaning/readability criteria. Historical findings with omitted materiality are interpreted conservatively as consequential. The accepted #97 non-staged route requires explicit materiality (`consequential` or `minor`) and exact joined English for atomic owners; measured batches use typed adequacy and binding physical authority as described below. Accepted #114 extends ordinary native review; #116 advances validation identity to `mt_postedit_native_material_narrative_review_v9` (#120: `_v10`) while preserving receipt-bound visible literal carryover (`native-visible-literal-context/v3`) and automatic bounded corrective realization (`bounded-corrective-realization/v8`). A supported consequential improvement may survive a minor difference, but not an introduced consequential deficiency or newly unresolved consequential criterion. Natural condensation and supported implicit meaning are legitimate. Lexical polarity and unresolved-primary lexical-change heuristics are recorded as diagnostics after native adjudication, not automatic independent vetoes. Source observations, primary MT, occurrence ownership, material contradictions, actual evidence limitations and atomic allocations remain protected. Non-native legacy routes are not granted new authority. The changed native request policy invalidates dependent old progress, not independently compatible MT. All model assessments remain fallible; no default-quality superiority claim follows from this implementation.

Source interpretation/adjudication now permits exactly one same-batch recovery for an otherwise valid completed response missing its mandatory owned-source quotation. Both attempts retain exact request/response identities, the same source and schema, no extra completion expansion. Only a fully revalidated response may condition downstream review. No citation repair by application, partial adoption, unknown transport replay or repeated semantic sampling. Completed rejected attempts are included in actual execution accounting. Any unresolved required stage still fails closed. This recovery is not an improvement claim; changed recovery policy requires qualification.

## Budget-limited review (Issue #60 Route B)

A batch-budget skip is not an acquired observation. When every nominated acquisition in a complete owned allocation was skipped solely because the existing batch budget was exhausted, and the original proposal actually changes text, the initial allocation may proceed to the existing native structured comparator. No extra generation, acquisition, budget increase, source rewrite, inferred evidence, or change to mandatory selection guards. The comparison receives the exact budget-exhausted nomination status and explicit evidence limitation guidance. Actual acquisition failures, mixed acquired/unacquired groups, incomplete or malformed required responses, and unchanged proposals continue through the existing deferred behavior. No term/discourse propagation from a budget-limited allocation. If no supported improvement survives the ordinary guards, preserve primary. The limited selection disposition is terminal for this exact current-version review configuration; ordinary continuation reuses it, retaining the explicit unresolved acquisition status. Explicit fresh translation/review is needed to reconsider the allocation with new evidence. This avoids repeated budget resets through continuation. The receipt is not source truth, and `budget_limited_groups` plus per-row `translation_review_budget_limited` and the original `batch_budget_exhausted` records remain visible even when all required comparison work completed. Offline rerender checks the limited allocation/receipt and preserves the summary. Changed native review identity invalidates earlier review progress only. Incremental semantic and cost benefit remains a prospective evaluation question.

## Release disposition and explicit viewing overlays

The historical [#60 disposition](https://github.com/fvanevski/nemovox/issues/60#issuecomment-7466515320) and [PR #61](https://github.com/fvanevski/nemovox/pull/61) establish the inherited semantic policy. #62's Basalt B0 transition is historical; the [#67 NInfer route](https://github.com/fvanevski/nemovox/issues/67#issuecomment-7523222263) is accepted. Original strict empirical gates did not pass; independent multilingual quality remains unestablished. The canonical default and engineering-qualified opt-ins remain available. [#69](https://github.com/fvanevski/nemovox/issues/69#issuecomment-7531113976) accepted nonpromotion of tested budget alternatives; ordinary budgets remain fixed until separately qualified change. Further semantic optimization is a prospective objective.

A permitted explicit viewing-validation overlay remains separate operator display authority. For an overlaid specialist contract, validate the original source/MT order and retained historical selected allocation, including budget-limited and deferred review receipts, before rendering the operator's effective rows. Do not reinterpret the overlay wording or timing as an admitted model decision or newly acquired evidence. Validate again before publishing an overlay; subsequent offline rerender retains the original limitation and historical allocation. Evidence-bound source interpretation still prohibits viewing overlays.

### NInfer serving envelope

The accepted NInfer route retains the canonical stage defaults. Explicit positive reasoning budgets must leave the application answer reserve (`min(max(512, cap // 4), cap // 2)`) plus 16 closure tokens. Invalid envelopes fail without a request, not by implicit budget reduction. This is an application policy, not an asserted native automatic clamp. Correlated native model-thinking and thinking-control token counts are separate from requested budget and requested effort. See CONFIGURATION.md for bounded engine settings; changing them is not semantic qualification.

## Accepted #73 optional narrative stages

Use the existing version-1 JSON via CLI `--semantic-config PATH` or Studio advanced semantic JSON. Explicit configuration, not a separate pipeline:

```json
{"version":1,"narrative_context":"progressive","narrative_reconcile":true,
 "staged_selection":true,"comparison_context":"source","continuity_smoothing":true}
```

| Field | Default | Supported values/dependency |
|---|---|---|
| narrative_context | off | off, global, progressive; active specialist native bilingual review and exact media SHA-256, durable checkpoint |
| narrative_reconcile | false | true requires progressive |
| staged_selection | false | true uses preferred plus explicitly eligible fallbacks and material vetoes for the existing primary/proposal allocations |
| comparison_context | recording | recording, local, source; source uses bounded bilingual recording source projection without provisional English columns; local omits the recording table, not all existing advisory context; catalog excludes local |
| continuity_smoothing | false | true requires staged_selection and durable checkpoint; may run without catalog |

Default/explicit off serializes identically under the revised ordinary policy, not the prior strict-policy request bytes. All enabled stages use the same owned reasoning resource unless the [reasoning section](CONFIGURATION.md#reasoning-uses) gives one its own. Global/progressive catalog uses explicit owner intervals and bound occurrence IDs, source only, xhigh/2048/16384, at most 180000 UTF-8 source bytes; progressive uses up to three adaptive consecutive groups, reconciliation one optional exact-partition pass. Known invalid intervals are unavailable; independent useful units and actual attributed source are retained. Full admitted catalog/anchors reach comparison, not proposal. Catalog and native capacity failures are visible; no silent truncation or new retry. Reconciliation preserves original descriptions and lineage, including no-op. Preferred selection admits valid independently bound decisions; only missing owners may undergo existing bounded recovery. An unresolved choice preserves primary with explicit unresolved status, not confirmed quality. If an active final guard rejects an admitted proposal and primary was vetoed or unassessed, retain primary with unresolved status and the guard-specific rejection reason, not an invented eligible fallback. No third candidate is generated. Smoothing consumes the frozen selected allocation and previously admitted original fallback; bounded contextual batches, xhigh/1024/8192, no new text, neighbor-dependent rollback conflicts remain unresolved. No eligible fallback means no smoothing request. Durable stage receipts and offline replay bind actual inputs, outputs and selected allocations. Unknown native intents remain blocking.

The former flat-catalog `narrative_context=source` is retired. Its original evidence and historical execution code remain bound to their immutable Git commits. Use the producing historical worktree for exact historical replay, not current material-policy validators. Full-index retrieval remains evaluation-only; no new generic inference model or reference/answer-key input. See [integration target](../ISSUE_73_OPT_IN_INTEGRATION.md). No claim of representative improvement; prior natural cost failure and T screens remain failed.


## #78 practical source-grounded comparison (opt-in candidate)

Use the existing typed semantic JSON control (CLI --semantic-config; Studio
semantic-processing JSON / API options.semantic_processing):
```json
{"version":1,"staged_selection":true,"comparison_context":"practical"}
```
The existing proposal, supplementary evidence, preferred-selector and native
ownership/receipt mechanisms remain canonical. No mandatory catalog, no
extra generated candidate and no alternate model. Practical mode requires
active native specialist review, bilingual context, staged selection and
narrative_context=off (use existing source/recording mode with a catalog).
Smoothing remains separately configurable. Defaults and ordinary disabled
request/checkpoint identities are unchanged.

Local detail already covers the whole source: no redundant recording table.
Complete raw source fits the admitted UTF-8 table budget: expose it directly
once, independently of the larger bilingual proposal table. Otherwise compare
with detailed local dialogue first. Only explicit unresolved preference
(preferred none, no veto, no fallback or admission issue) nominates one
bounded batch expansion; this is not proof that wider text is relevant.
Use nearest additional whole raw-source rows, excluding already detailed
local rows; if none fit, abstain. An admitted original/proposal or any veto
is not reconsidered by this policy. Never regenerate a candidate or lift a
prior material veto. No recursive expansion or recovery of an invalid
expanded response. Preserve initial unresolved decisions for missing/invalid
expanded owners. Existing initial comparison-format recovery is unchanged.
Actual native capacity admission remains binding.

Persist an expansion reservation before execution and terminal request
lineage with final selected owner receipts in the same checkpoint write.
An unresolved reservation blocks replay. Continuation and read-only review
reconstruct exact exposure and initial/final allocation binding. The
practical_context wire metadata is actual coverage (local plus supplied raw
rows), not truth or guaranteed sufficient evidence. Proposal context is still
the ordinary source-first projection; do not characterize the entire pipeline
as local-only or infer token savings solely from comparison context.
#78 qualification is scoped practical operation, not default promotion.

### Optional caption-gap diagnostics and primary display budgets (#80)

Both use the existing CLI `--semantic-config` JSON or Studio advanced
semantic-processing controls. Caption advisory is automatic (omitted/null,
deployed in #86), while pressure conditioning remains explicit default-off.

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

## #92 source-side mechanism disposition and rejected-acquisition accounting

The bounded #92 investigation completed B1, B2 and the final B2R synthetic-first qualification. See the [Central final adjudication](https://github.com/fvanevski/nemovox/issues/92#issuecomment-7686406334), the [frozen B2R contract](https://github.com/fvanevski/nemovox/blob/84b7f80f22820e3a41b5521528d35ad8165a938e/.handoff/issue-92/b2r-contract.md) and the [screened evidence at the exact historical research head](https://github.com/fvanevski/nemovox/tree/b5b2ba22cc7c00c00e33d4c6692b9e8b5bcfc66b/.handoff/issue-92/evidence). The original negative/mixed observations and qualification source remain recoverable at those ancestral commits. They are not an alternate production pipeline or default selector.

### Automatic and advanced controls

| Mechanism | Disposition |
|---|---|
| M1/M2/M4 selective existing evidence acquisition | Retain existing automatic behavior, including no-media/no-use abstention and actual observed-evidence requirements. |
| M6 exact compatible observation reuse | Retain; failed or rejected acquisitions are not observations and are not reusable evidence. |
| M7 caption-gap advisory and source-quality automatic reporting | Retain existing report-only/automatic behavior; no new acquisition or source truth implied. |
| M3/M5 additional acquisition | Deferred, no demonstrated need for broad additional acquisition. |
| Source interpretation (P2), one/two hypotheses, source-supported adjudication | Existing explicit advanced controls; automatic class not established. |
| Interpretation-conditioned realization/comparison | Existing explicit advanced controls only; promising scoped source-relative mechanism evidence, no new default. |
| Uncertainty policy | Advisory remains default; hard preserve-primary-on-unresolved advanced only. |
| Proposal source projection | Standard remains default; mask_targets and source_only are advanced alternatives. |
| Meaning policy | Standard remains default; meaning_contrast advanced only. |
| Stage inference numeric controls | Retain existing explicit advanced settings; no automatic numeric tuning qualified. |
| B2R nomination and supplemental incumbent-relative realization | Research-only, nonpromoted; not shipped as an automatic policy or a parallel production path. |
| M15 pressure conditioning | Existing compatibility contract unchanged; #93 owns its separate qualification. |

B1's independent CPU challenger evidence was model-only; the source hypotheses and dialogue-reference gaps remain unresolved where competent independent acoustic confirmation is unavailable. No canonical source correction, independent spoken-truth, ASR recall or population-quality claim follows. B2 forced P2 showed two source-relative selected repairs in 34 natural owners, but the prospective trigger admitted none and the frozen screen failed. B2R used authored proposition requirements and two novel natural families (77 owners). Its unchanged ordinary A0 and nomination-enabled A both graded 74 adequate; both optional diagnostic routes graded 75. The supplemental repair under frozen grades restores a correct ordinary A0 allocation lost in A; A's independent idiom repair precedes optional inference. No natural selected repair and no incremental C benefit over B on the frozen grades. The matched-class and combined gates failed; removing the matched-class restriction alone would not establish incremental treatment utility over A0. Preserve the frozen scores, including the noted independently reviewed homophonous-name grading limitation. No new empirical campaign or automatic semantic activation follows. The previous #91 selection residual is not resolved by this package.

### Returned but rejected visual terminal

The visual provider retains a bounded allowlisted native terminal receipt when a physical response returns but fails visual application admission. A rejected receipt has schema nemovox-rejected-visual-terminal/v1, application_validity rejected, and accounting_status native_terminal_retained when the scalar native commitment/cost fields are present and valid; otherwise accounting_status unavailable with no claimed completion attempt. Unavailable is not zero cost. No raw response, reasoning, frame/image data, arbitrary diagnostics or credentials are copied. The receipt is stored in the existing failed acquisition record, checkpoint and output review summary. It is excluded from semantic comparison/refinement prompt accounting metadata. The failure remains acquisition_failed, no observation hash, no observation-cache admission, no downstream assertion of seen content, and no changed selection or evidence authority. Unknown native transport/ownership outcomes remain governed by the existing fail-closed/no-replay contract. Historical absent receipts cannot be manufactured by rerender, continuation or this correction; previously retained evidence remains unchanged. No inference, acquisition or UI control is added by this change. The existing ordinary CLI/Studio review-off, no-media, export and offline rerender paths remain unchanged.


## Adaptive semantic integration (#93, deployed)

Ordinary CLI/Studio review evaluates application-owned opportunities (CLI
`--adaptive-semantics auto|off`, Studio **Adaptive semantic assistance**).
Explicit advanced semantic mechanisms take precedence; `off` suppresses only
the new automatic semantic routing, not ordinary review, existing evidence
acquisition, caption advisory, dwell or SRT wrapping. Same-language,
non-native, review-off and offline routes remain unchanged.

- Practical source exposure: if ordinary bilingual coverage actually omits
  source rows and complete raw source fits the existing byte budget, use it
  in the existing ordinary comparison alongside detailed local English.
  When complete source cannot fit, a bounded raw projection must strictly
  extend actual exposed source coverage and add an actual relevant source
  reference from bound uncertainty or admitted cited discourse.
  No preferred reducer substitution or optional expansion call.
- Pressure: canonical primary preview, actual isolated dual-format single
  event, source coverage, guarded clamp/padding, bounded existing nomination,
  nonliteral balanced/expressive review. Supply soft guidance to the
  existing proposal and contextual adequacy guidance to comparison.
  Ordinary selection remains authoritative; no unconditional shortest
  selection, semantic tie override, separate rewrite or hard length cap.
- Interpretation: at most one initial packed batch (<=12 owners) nominated
  by a current source-bound relational/entity question with a distinct
  literal anchor in admitted source context. Existing advisory interpretation
  is source-relative; conditional adjudication only for actual competing
  readings with material uncertainty. Known returned application rejection
  preserves ordinary review, while transport/identity/pending errors retain
  the existing fail-closed boundary. No acoustic correction or forced
  primary preservation. Explicit legacy modes retain their contracts.
- Narrative/continuity: targeted direct-source context uses actual cited
  relationships where an additional source reference is exposed. A supported
  prior cited term recurring in the current literal source with different
  provisional English nominates continuity assessment inside the existing
  proposal/comparison, never forced name matching or global replacement.
  Do not create whole-recording narrative catalogs or a rollback pass
  automatically without evidence of incremental need or an admitted fallback.
  The existing advanced stages are not silently enabled merely because another
  mechanism is eligible.

Actual affected batch plans and automatic interpretation stages are retained
in review progress and final review summary; ordinary no-op batch identities
are unchanged. The historical C2/C2R/CSU negative screens remain negative.
Deployed and accepted in [#93](https://github.com/fvanevski/nemovox/issues/93#issuecomment-7718552448) within the scoped defensible-integration contract; universal quality superiority is not claimed.


### Measured allocation contrast and binding physical authority (#97, deployed)

For ordinary automatic balanced/expressive nonliteral English with both
formats and schedule-aware dwell enabled, review can measure a bounded
isolated primary-versus-proposal physical contrast. It keeps exact semantic
ownership, requires explicit consequential positive meaning assessment of
both alternatives before introducing an application-origin reading-burden
finding, and preserves existing material vetoes. Measurement is a
counterfactual preview, not final emitted delivery or independent evidence
of meaning. Unavailable/uncertain/no-gain cases do not receive that
preference. No additional model request or public mechanism switch is
introduced. Non-staged native comparisons require explicit materiality and
mechanically joined English for atomic owners; historical optional
classifications retain conservative interpretation. See
[Issue #97 qualification](../ISSUE_97_QUALIFICATION.md) and
[Issue #97 integration](../ISSUE_97_INTEGRATION.md) for deployed scope and
empirical limits.

The measured route requires typed complete-allocation adequacy and uses actual
protected physical gain as the only positive reading-pressure authority.
Independent meaning repairs and all consequential regression vetoes remain.
Model-origin readability findings are diagnostic or protective for measured
owners, not an independent positive preference; unmeasured ordinary decisions
retain their existing authority. A bounded final reconciliation against the
combined canonical render withdraws unprotected physical-only choices before
sealing English. Completed continuation reuses the exact reconciliation.
Ordinary same-context emitted geometry is checked before measured sidecar
export. Offline changed-layout rendering keeps selected English immutable
and does not claim renewed physical qualification.

### Receipt-bound literal context and bounded corrective realization (#114; #116 hygiene)

Ordinary CLI/Studio native bilingual English review (`mt_postedit_native_material_narrative_review_v12`) integrates two stage-local mechanisms automatically under the existing automatic semantic route, with no feature activation switch required:

Each review batch sends at most one evidence request. It covers every connected group that acquired evidence or has relevant nearby writing, listed in `decision_groups`, with citation choices limited per occurrence. A group is admitted only if all its rows are valid. A failed group gets one separate retry and does not affect the others. Evidence requests use the proposal reasoning controls. A malformed or over-long `discourse_terms` entry is dropped and recorded under `withdrawn` in `discourse_assessments`; it does not reject the translation.

A first proposal's `evidence_request` is optional in the same sense (#186 C5). The application corrects it only when the request itself settles what was meant: the reserved caption question under another visual focus becomes a caption read, caption focus always uses the reserved question, `acoustic` with focus `speech_activity` becomes focus `none`, and an over-long reason is shortened. Any other faulty request (unknown reference, mixed question, incompatible modality, unavailable video, acquisition disabled) is withdrawn and becomes `none`; nothing is acquired or reported as acquired. Both outcomes are listed in `evidence_request_admissions` with the reason and the submitted request. A missing or unrecognizable request is a defect of the row.

A row with missing or invalid text, or without its required decisions, is asked again once, together with its joined passage; the other rows keep their proposals. If that retry fails, the whole batch gets the one keyed recovery it had before. Unknown, duplicate or missing utterance IDs, duplicate keys and a malformed envelope still reject the whole answer. Resume, replay and corrective repair decode the same stored requests and must reproduce the same result.

1. **Receipt-bound visible literal context (`native-visible-literal-context/v3`):** exact, stream- and receipt-validated prior-batch and same-batch acquired visible writing (bounded to 6 complete observations, 8,192 UTF-8 JSON bytes, <=12 native owner positions, <=30 s interval gap) is projected read-only into initial proposal batches, supplementary generation (after all nominated same-batch acquisitions settle), and comparison. Extra text-only supplementary generation is bounded to non-caption (`other_text`) writing within the existing per-batch acquisition budget. Context-only writing does not expand `admissible_caption_ids`, authorize direct caption citation, assert spoken wording, or transfer neighboring propositions across owners. Connected groups whose remaining nominated acquisitions exceed the remaining per-batch evidence budget are skipped atomically as budget-limited rather than partially acquired; `validate_deferred_review` validates their exact `meaning_dispositions` / `allocation_adequacy` receipts.
2. **Bounded corrective realization (`bounded-corrective-realization/v8`):** automatic admission resolves a ceiling of 32 complete nominated owners per job. The advanced semantic-processing `corrective_realization_limit` resource/diagnostic override accepts 0–32 (zero is the matched disabled control); an omitted/null limit delegates to automatic admission. This is not an ordinary activation control. Requires active specialist native bilingual English review, durable checkpoint, and ordinary findings selection (not staged selection, continuity smoothing, or `preserve_primary_on_unresolved`). No separate model or acquisition. Existing ordinary source-context and physical authority are retained.

Policy `bounded-corrective-realization/v8` makes the complete owned material-meaning judgment (`owned_meaning`, stored as `allocation_adequacy`) independently actionable: a coherent `supported` whole judgment replacing a `deficient` or `uncertain` allocation need not be restated in a separate consequential finding. `supported` means defensible complete material meaning expressed as a coherent spoken subtitle realization (including faithful neutral ambiguity); `deficient` means a material error, loss, or broken communicative form that alters or obscures the speech act (such as title-case heading/label fragments for spoken dialogue, unjoined clauses that break a conditional/correlative/purpose link, or dropped/reversed actor or addressee). Harmless adjacent-cue punctuation stays minor when the speech act remains clear, and idiomatic vastness/hyperbole equivalents preserving meaning and reading speed are not marked deficient for nonliteral unit wording. Distinct local findings remain relevant for new consequential harm, linguistic defects, and explicitly shared residuals. A specific supported gain with accounted shared defects can be useful without full adequacy; its residual disposition is retained. A contradictory positive whole judgment is `conflicted`, not genuine source ambiguity or positive adequacy, and cannot erase a definite defect or consequential regression. Unaccounted deficiency does not establish safe partial improvement. Measured physical-only preference and combined reconciliation remain exclusive application authority.

At most half of the owner allowance (`limit // 2`) may be spent examining adequate incumbents; unresolved material owners have priority within each batch. No generation merely to rewrite an adequate incumbent or settle pure ambiguity. An adequate primary incumbent with a measured severe cue (`>25 CPS`) whose initial proposal lacked protected physical gain may receive one bounded `physical_repair` nomination with actual measured `reading_burden`, verified against a fresh isolated physical measurement (`corrective=True`) and final combined reconciliation. Assess an actual displaced earlier allocation before generating where applicable. A definite material defect anywhere in the actual assessed pair, without an adequate selected allocation, can justify one complete-owner repair; both alternatives need not explicitly declare deficiency. A settled nonadmitted earlier assessment cannot cancel the independently supported base opportunity. Pure uncertainty alone does not justify repair. Compare each earlier or repair candidate once against the exact incumbent, retaining immutable primary MT as reference rather than a redundant second admission gate. Exact role pair, candidate, and receipt are retained and replayed. Structured assessment, not diagnostic prose, governs selection.

The repair generation response contract uses a single discriminated envelope: `result` is either `null` (explicit abstention) or a candidate object with complete `allocation` keys, application-bound owned native source spans, and finite eligible `writing_refs` aliases (no source recopy or free-form IDs). No invented speech or caption association. Unknown refs, incomplete ownership, contradictory generation branches, and bracketed source-script annotations remain rejected without rewriting native output. At most three extra calls per enrolled owner (`earlier`, `generation`, `repair`), 12,288 generation (`high`/8192 thinking) / 12,288 assessment (`xhigh`/8192 thinking) output tokens, no new-stage verified-error redispatch, 196,608-byte input cap. Durable reservations, owner-local settled invalidity, and unknown-attempt no-replay remain mandatory. Retain the actual incumbent with explicit residual if no defensible improvement is admitted. Earlier corrective policies (`v1`–`v7`, including the nonpromoted #116 experiment) are not rebound to `v8`. The native review validation identity is `v9` and the non-native Messages identity is `v3`; incompatible review progress is not reused. Independently compatible primary MT is unchanged.

A changed proposal that is only a bracketed note (for example `[non-dialogue: …]` describing non-dialogue audio, #120) or that contains a #116 uncertainty tag (#137 G4) is withdrawn for that row alone: the row keeps primary MT as a fallback, `withdrawn_proposal` records the text and the reason (`annotation_only` or `non_diegetic_tag`), and the batch's other proposals stay admissible. A contiguous passage that includes the withdrawn row is still compared as a whole against primary. A corrective repair allocation containing either form remains invalid, because an atomic allocation is not split (validation identity `_v11`).

Base comparisons carry `selection_policy="adequate-proposal-consistent-incumbent-less-deficient/v2"`, bound in each request payload and the review signature (#120). Under it, when both complete allocations are positively adequate and no finding of any materiality is worse for the proposal, the reviewed proposal is selected (`selection_authority="adequate_proposal"`) rather than primary MT; corrective assessment pairs and measured physical scope keep their own rules. A base-adequate incumbent is final: no earlier or repair challenge is dispatched for it, because a later assessment could only displace it by contradicting the base disposition. The measured `physical_repair` nomination remains, but its admission is withheld (`blocked: contradicts_base_incumbent_disposition`) when the pair assessment's own meaning or readability judgment of the incumbent contradicts the base disposition; the application reading-burden measurement is not such a contradiction. When the review judges primary MT deficient and its own proposal only uncertain, with at least one consequential finding where primary is deficient and no finding of any materiality where the proposal is worse, the less deficient proposal is selected (`selection_authority="less_deficient_proposal"`); its residual uncertainty remains explicit in `meaning_dispositions`, and the incumbent stays eligible for corrective repair because it is not adequate. Requests marked `adequate-proposal-consistent-incumbent/v1` replay with the adequate tie and final adequate incumbent but without this rule. Requests produced without the marker replay under the rules they were produced with, including the earlier adequate-incumbent lane and its `limit // 2` reservation.

Every typed comparison is then checked for internal consistency (`comparative-decision-consistency/v1`, #137 G5). Only structured fields are compared, and the free-text reason is never authority. A judgment is contradictory when a role is declared adequate while a consequential meaning finding rates it below supported, or when the typed adequacy order is the reverse of every consequential finding that separates the two alternatives. A contradictory judgment is unresolved: it is never a promotion, primary MT is kept as a fallback (not as evidence that primary was judged adequate), and `decision_consistency` records the conflicts and whether a promotion was withheld. The review summary counts these as `comparative_unresolved_count`. A contradicted incumbent is not treated as adequate by corrective realization. No model field is added.

Within-episode term consistency (`episode-term-consistency/v1`, #137 G6) runs after review and smoothing and before physical reconciliation, unless the review had errors or was blocked (deferred rows keep primary and are simply not editable), when the reviewed track has at least 24 editable lines with a source term recurring across them. One bounded Qwen4 request per window of up to 600 lines (high effort, 16,384-token thinking budget, 24,576-token completion) nominates groups of lines that render the same recurring source term, in the same sense, differently, with a preferred rendering and revised lines. The model only nominates; the application admits a revision when the term occurs in that line's source, the preferred rendering already renders the term in another unrevised line of the episode (so the track converges on a rendering it already uses, never a new one), and the revision changes one local region of at most 6 content words in which every inserted content word belongs to the preferred rendering, is a capitalized neighbour that changed sides ("Sea of X" / "Y Sea"), or is the "of" that joins the rendering to its noun (articles and possessives may change with it; punctuation may not; a rendering that would repeat an adjacent word is rejected). The new rendering may be shorter than the old one ("State Preceptor" / "Guoshi") only when every lexical word in the replaced region is capitalized, the old rendering has no more words than the term has meaning-bearing Han characters, and no negation goes unless the term itself holds one (#149 M2). This keeps verbs and negations beside the term; a capitalized noun next to a name is not always protected. Terms without Han characters may not get a shorter rendering. Recoverable formatting is normalized: a source_term listing alternatives ("A / B") matches a line containing any of them, and an explanatory aside in parentheses is dropped from the preferred rendering. A revision is vetoed when the line already spells a Han source term as its pinyin reading and the revision would not (harmonizing toward a majority must not replace a correct romanization). Matching ignores capitalization. Members of an atomic joint passage are editable: the passage's review receipt keeps binding the reviewed text, which the edit records, and allocation validation checks the receipt against it. Digit fractions the source states (in digits or with 分之) are written in words, in the episode's majority style, when the episode already writes fractions in words. Editable lines are those the review finally selected as corrected, unchanged or comparatively rejected, excluding budget-limited and measured-physical selections. Each edit records the replaced text in `translation_term_consistency`; the review summary reports `term_consistency` (requests, admitted and rejected revisions, term and fraction edits), the request is retained in the review checkpoint (an unknown attempt is never replayed), and comparator replay validates and peels the layer before checking review bindings (a later physical withdrawal of a measured-physical row, which the pass could not edit, is compared against the English the pass saw). An unusable response changes nothing. Name families (#145 K4): the application lists up to 8 Han strings of 2-4 characters that at least one line spells as pinyin (whole words, broken only between syllables) and at least one editable line renders otherwise, leaving out lines where the string straddles another spelled name. If any exist, one further request with the same controls asks which strings are a proper name shared by related terms or a full title and its short form. It shows every line that contains a listed string, including lines that render it some third way (`other`), with four lines of dialogue on each side of the first six translated lines and one line on each side of the rest (#149 M2). Each string gets exactly one answer: `shared_name`, `title_and_short_form` or `unrelated`; an unrelated answer changes nothing. A bare title is taken to mean the holder of the full title unless the lines give a reason against it. The added dialogue is evidence only and is never edited. Where a line has only the short title, a revision written with the full title is shortened to the short form. A family needs at least two distinct member terms from the episode's source that contain the listed name; its shared rendering is reduced to the words that spell the name; a revision must be in a listed translated line that holds a member (a short title that ends the full one may stand anywhere in a sentence; any other name alone only as the whole utterance), must spell the name, must not touch a line the ordinary request edited, and passes the same local-edit and anchor rules. Convergence is therefore always toward the spelled name, never toward the translation. Families are reported under `families` and `family_edits`, not under `harmonized`, so they do not enter the series glossary. Without such names the pass is unchanged. A line that already spells a Han term as its pinyin reading keeps it. The one exception (#149 M1) is a term made of a name and a title or form of address (the Mandarin list used for recognition hints, or a leading 老/小): its title may be translated when the preferred rendering still writes the whole name in capitalized pinyin words and at least two unrevised lines already use that rendering. The other (#149 M5) is a string that most lines translate and a few spell. When over half of its lines share a translation word and an editable line spells it, a third request shows the same kind of evidence and asks what the string is: `person`, `group` (a family, clan, tribe or people, also when the same word stands for their land), `place`, `object_or_technique`, `rank_or_title` or `undecided`. Only a place, an object or technique, and a rank or title take the translation, only in lines that spell the string, only when over half of its lines and at least two already use exactly that translation, and only as a local edit. Any other answer keeps the spelling, and a string the second request brought to its spelling is not turned around. Such edits are reported with the families. A line that spells every occurrence of the term, and still does after the revision, is refused as `term_already_rendered`: there the translation would have replaced other words. A finished pass keeps every edit it delivered and replays every rejection it recorded, so it never gains an edit when these rules change. It stays valid when this question is worded differently later or shows other lines of the same track, because its receipts bind what it was asked.

The #116 hygiene extraction retains the #114 selection/ownership rules and existing inference limits. Diagnostic comparison reasons must be nonblank and at most 4,000 characters, while criterion, source basis and typed adequacy basis remain bounded to 1,000 characters. Newly changed proposals containing bracketed uncertainty meta-tags ([unintelligible], [inaudible], [unclear], [indistinct], [garbled], or question marks) are withdrawn for that row (since #137 G4), and generated repairs containing them are rejected; neither is rewritten. Unchanged primary text remains admissible. Existing settled-invalid or bounded proposal recovery behavior governs rejection; no extra inference budget or acoustic challenge is added. The independent acoustic experiment was not promoted ([#116](https://github.com/fvanevski/nemovox/issues/116#issuecomment-7874858278)).

This extraction is not a universal quality guarantee. Historical #114 qualification across `slice-6`, `refinement-v2` (unseen 24-owner natural cohort), and `refinement-v3` (`v6` complete exposed cohort) is recorded on PR #115; prior nonpasses and documented semantic/physical residuals remain preserved. Ownership, source/evidence integrity, consequential-harm protection, lifecycle, protected physical authority, and separate review/merge/deploy/activation gates remain mandatory.

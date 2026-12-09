# Canonical semantic controls (version 1)

The accepted ordinary architecture is Hy-MT3 with bounded failure-only PLaMo recovery, plus balanced contextual review through owned NInfer native Messages ([#67 final deployment acceptance](https://github.com/fvanevski/nemovox/issues/67#issuecomment-7523222263)). #70 accepted subsequent Studio/delivery changes. Optional semantic stages are disabled by default. No model download, alternate reviewer, source rewrite or experimental mode is implied by configuration.

CLI: `generate-subtitles --semantic-config PATH ...`. Studio: advanced semantic JSON, passed through the same validated configuration to its child CLI. Both use the same dependency validation. Offline rerender uses the admitted translated contract, not newly supplied semantic controls.

| Field | Default | Admitted alternatives |
|---|---|---|
| version | 1 | 1 |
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

StageInference: `{"effort":"low","thinking_budget":2048,"max_tokens":8192}`. Effort none/low/medium/high/xhigh; none requires zero budget; enabled thinking requires at least 1024 tokens and 256 tokens of final-output headroom and must fit the application answer reserve plus 16 closure tokens (see below). The integer base max_tokens range is 256..262144, further constrained by context admission. Optional retry_max_tokens exceeds max_tokens and is at most 32768. Explicit stage controls use native Messages, not an implicit effort fallback. Compact non-native-occurrence comparison recovery preserves the chosen effort, thinking budget and base completion cap, but cannot expand its completion cap again; it is already the bounded alternate response-format recovery. The ordinary selected proposal uses xhigh/2048/8192 with bounded 16384 retry; comparison xhigh/1024/8192 (native recovery uses bounded decision batches). When enabled, interpretation and adjudication default to low/2048/8192 and low/1024/8192 respectively. Programmatic base completion limits can be larger. These defaults are not newly proven optimal. The complete text wire byte count plus 8192 overhead is a conservative proxy admitted against the declared context and completion allowance; it is not an exact token count. Images retain native usage checks and actual capacity/closure observations. Runtime identity and native usage/attempt receipts must be verified in qualification.

Example (explicit opt-in):
```json
{"version":1,"interpretation":"source","hypotheses":2,"adjudication":"source_supported","realization_use_interpretation":true,"comparison_use_interpretation":true,"proposal":{"effort":"low","thinking_budget":2048,"max_tokens":8192},"comparison":{"effort":"low","thinking_budget":1024,"max_tokens":8192}}
```

Do not infer a semantic improvement from accepted JSON, valid receipts or successful model execution. Required semantic failures preserve actual primary MT and block successful ordinary delivery. Incomplete interpretation attempts cannot silently become valid advisories. Known incompatible progress may require explicit fresh translation; an unknown native POST preserves a durable unresolved intent blocking same-directory execution, including fresh flags. Incompatible semantic or observed runtime identity invalidates dependent review state, not compatible independent primary MT. The current integration has completed #67 scoped operational qualification; #62 is historical. Future changed controls and mechanisms require appropriately scoped deterministic and fresh operational/semantic qualification. The existing strict comparison contract below describes current behavior. It is not an immutable requirement for future mechanisms; prospectively revised requirements must follow [AGENTS.md](../../AGENTS.md#development-contract-functional-requirements-and-proportionate-admission), preserving actual integrity and meaningful semantic safeguards.

## Native shared-fidelity comparison

The native selected review path no longer accepts a model-supplied categorical choice. For each exact existing decision owner (including atomic passage allocations), the response supplies up to twelve shared criteria, each with dimension (meaning/readability), distinct criterion, source_basis and independently assessed original/ proposal status (supported/deficient/uncertain), plus a concise diagnostic reason. The application selects the existing proposal only if at least one criterion changes to supported and no changed criterion ends deficient or uncertain. Equal shared deficiencies/uncertainties do not veto a separate supported improvement. Ties and conflicting or newly unresolved assessments preserve the original. No third candidate or score aggregation. Existing ownership, polarity, caption, uncertainty, connected-allocation and optional preservation guards remain mandatory. The assessments are fallible: completeness, source-basis accuracy and semantic correspondence remain independently evaluated. A diagnostic reason is not a second verdict; no keyword inversion. The native review version changes, invalidating dependent prior progress without invalidating independent MT receipts. Generic nonnative response contracts are unchanged.

Source interpretation/adjudication now permits exactly one same-batch recovery for an otherwise valid completed response missing its mandatory owned-source quotation. Both attempts retain exact request/response identities, the same source and schema, no extra completion expansion. Only a fully revalidated response may condition downstream review. No citation repair by application, partial adoption, unknown transport replay or repeated semantic sampling. Completed rejected attempts are included in actual execution accounting. Any unresolved required stage still fails closed. This recovery is not an improvement claim; changed recovery policy requires qualification.

## Budget-limited review (Issue #60 Route B)

A batch-budget skip is not an acquired observation. When every nominated acquisition in a complete owned allocation was skipped solely because the existing batch budget was exhausted, and the original proposal actually changes text, the initial allocation may proceed to the existing native structured comparator. No extra generation, acquisition, budget increase, source rewrite, inferred evidence, or change to mandatory selection guards. The comparison receives the exact budget-exhausted nomination status and explicit evidence limitation guidance. Actual acquisition failures, mixed acquired/unacquired groups, incomplete or malformed required responses, and unchanged proposals continue through the existing deferred behavior. No term/discourse propagation from a budget-limited allocation. If no supported improvement survives the ordinary guards, preserve primary. The limited selection disposition is terminal for this exact current-version review configuration; ordinary continuation reuses it, retaining the explicit unresolved acquisition status. Explicit fresh translation/review is needed to reconsider the allocation with new evidence. This avoids repeated budget resets through continuation. The receipt is not source truth, and `budget_limited_groups` plus per-row `translation_review_budget_limited` and the original `batch_budget_exhausted` records remain visible even when all required comparison work completed. Offline rerender checks the limited allocation/receipt and preserves the summary. Changed native review identity invalidates earlier review progress only. Incremental semantic and cost benefit remains a prospective evaluation question.

## Release disposition and explicit viewing overlays

The historical [#60 disposition](https://github.com/fvanevski/nemovox/issues/60#issuecomment-7466515320) and [PR #61](https://github.com/fvanevski/nemovox/pull/61) establish the inherited semantic policy. #62's Basalt B0 transition is historical; the [#67 NInfer route](https://github.com/fvanevski/nemovox/issues/67#issuecomment-7523222263) is accepted. Original strict empirical gates did not pass; independent multilingual quality remains unestablished. The canonical default and engineering-qualified opt-ins remain available. [#69](https://github.com/fvanevski/nemovox/issues/69#issuecomment-7531113976) accepted nonpromotion of tested budget alternatives; ordinary budgets remain fixed until separately qualified change. Further semantic optimization is a prospective objective.

A permitted explicit viewing-validation overlay remains separate operator display authority. For an overlaid specialist contract, validate the original source/MT order and retained historical selected allocation, including budget-limited and deferred review receipts, before rendering the operator's effective rows. Do not reinterpret the overlay wording or timing as an admitted model decision or newly acquired evidence. Validate again before publishing an overlay; subsequent offline rerender retains the original limitation and historical allocation. Evidence-bound source interpretation still prohibits viewing overlays.

### NInfer serving envelope

The accepted NInfer route retains the canonical stage defaults. Explicit positive reasoning budgets must leave the application answer reserve (`min(max(512, cap // 4), cap // 2)`) plus 16 closure tokens. Invalid envelopes fail without a request, not by implicit budget reduction. This is an application policy, not an asserted native automatic clamp. Correlated native model-thinking and thinking-control token counts are separate from requested budget and requested effort. See CONFIGURATION.md for bounded engine settings; changing them is not semantic qualification.

## Earlier optional source-only narrative context (issue/73 branch candidate)

This subsection documents the earlier flat-catalog implementation on the
research branch only, not an available deployed main feature or the current
research objective. Do not activate it as a substitute for the prospective
narrative situation-model design.

Set `"narrative_context":"source"` in the same version-1 semantic configuration
to request a recording-level source-cited advisory catalog before native
review. Default/off is omitted from serialized controls, preserving existing
request and checkpoint identities. Requires active specialist/native NInfer
Messages review, bilingual context, an exact media SHA-256 and durable review
checkpoint. The bounded source projection excludes primary English, proposals,
destination references, labels and comparison reasons. The native catalog
uses xhigh/1024/8192, one attempt, at most 24 arcs/24 citations each and a
180,000-byte source envelope; accepted catalog is capped at 32,000 UTF-8 bytes.
No truncation of source input or implicit fallback: unavailable capacity or
unresolved attempts fail visibly; invalid individual arcs are unavailable.
Literal citations do not establish the truth of the inferred arc. Catalog
and exact receipt identity bind native progress; strict comparator findings,
source uncertainty, owner/atomic selection and all downstream vetoes remain
unchanged. The same catalog projects only to keyed comparison, including
recovery subsets, never to proposal requests. This is the historical
candidate contract, not a default change or semantic superiority claim. See
[initial protocol at its preserved identity](https://github.com/fvanevski/nemovox/blob/ecb62ee95bf5594c7e3ef396d4f33510bbb4c00a/docs/ISSUE_73_NARRATIVE_CONTEXT.md).

### Current #73 opt-in operational target (not yet a configuration option)

The operator directs engineering qualification of the best-supported mechanisms as independently configurable default-off stages. See [opt-in integration target](../ISSUE_73_OPT_IN_INTEGRATION.md). No new configuration keys or values are implied until implementation and qualification; do not substitute the superseded flat-catalog candidate.

The subsequent work uses narrative prose, adaptive scene-like situation
units, global-aware progressive context and nonmonotonic retrospective
reconsideration, independently generated fixed candidate pools and
matched selection with bounded continuity veto/fallback. See the current
[architecture §6.3](../ARCHITECTURE.md#63-narrative-situation-model-research-direction-not-production)
and [issue #73](https://github.com/fvanevski/nemovox/issues/73).
The staged research runner's 32768 narrative and 16384 other-stage
completion ceilings are experimental allowances, not production settings.
Future response contracts should prefer deterministic bookkeeping and
independent valid decisions over unnecessary whole-batch rejection;
unassessed alternatives are not automatically selectable. Preserve
material vetoes, source/owner/atomicity and exact native evidence. No
implicit activation, validator bypass or new experiment authorization.

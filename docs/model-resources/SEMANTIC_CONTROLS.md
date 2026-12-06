# Canonical semantic controls (version 1)

The selected default is Hy-MT3 with bounded failure-only PLaMo recovery, plus balanced contextual Qwen4 review. New optional semantic stages are disabled by default. No model download, alternate reviewer, source rewrite or historical experimental mode is implied by a configuration.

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

StageInference: `{"effort":"low","thinking_budget":2048,"max_tokens":8192}`. Effort none/low/medium/high/xhigh; none requires zero budget; enabled thinking requires at least 1024 tokens and 256 tokens of final-output headroom. Optional retry_max_tokens exceeds max_tokens and is at most 32768. Explicit stage controls use native Messages, not an implicit effort fallback. Compact non-native-occurrence comparison recovery preserves the chosen effort, thinking budget and base completion cap, but cannot expand its completion cap again; it is already the bounded alternate response-format recovery. The ordinary selected proposal uses xhigh/2048/8192 with bounded 16384 retry; comparison xhigh/1024/8192 (native recovery uses bounded decision batches). When enabled, interpretation and adjudication default to low/2048/8192 and low/1024/8192 respectively. Programmatic base completion limits can be larger. These defaults are not newly proven optimal. The complete text wire byte count plus 8192 overhead is a conservative proxy admitted against the declared context and completion allowance; it is not an exact token count. Images retain native usage checks and actual capacity/closure observations. Runtime identity and native usage/attempt receipts must be verified in qualification.

Example (explicit opt-in):
```json
{"version":1,"interpretation":"source","hypotheses":2,"adjudication":"source_supported","realization_use_interpretation":true,"comparison_use_interpretation":true,"proposal":{"effort":"low","thinking_budget":2048,"max_tokens":8192},"comparison":{"effort":"low","thinking_budget":1024,"max_tokens":8192}}
```

Do not infer a semantic improvement from accepted JSON, valid receipts or successful model execution. Required semantic failures preserve actual primary MT and block successful ordinary delivery. Incomplete/unknown interpretation attempts cannot silently become valid advisories; explicit fresh translation may be required. Incompatible semantic or observed runtime identity invalidates dependent review state, not compatible independent primary MT. The current integration remains subject to deterministic and fresh ordinary operational/semantic qualification.

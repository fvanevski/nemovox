# Issue #156 P3 — Choosing Between Two Uncertain Candidates (S2)

Empirical comparison on `12` frozen retained both-uncertain comparisons (`original == "uncertain"` and `proposal == "uncertain"`) collected across `111` retained `translated.contract.json` contracts (`26` total occurrences across `14,489` comparisons; `24` unique cases).

## Frozen Cohort
- **6 repair targets:** incoherent / literal-nonsense original MT where the proposal is coherent in its scene without inventing unsupported facts.
- **6 protect targets (opposite case):** plain original is safer/right and the proposal invents unsupported titles, pronouns, or narrative detail.

## Alternatives Tested (Single Owned Qwen4 Session, `thinking_budget=1024`, `max_tokens=3072`)

| Strategy | Repaired | Newly harmed (protect broken) | Net | Wall s |
| --- | ---: | ---: | ---: | ---: |
| Baseline (original always wins) | 0/6 | 0/6 | 0 | — |
| Alt 1 (`scene_coherence_choice`: pick more coherent candidate) | 4/6 | 2/6 | +2 | 34.16 |
| **Alt 2 (`gated_coherent`: `original_incoherent` ∧ `proposal_coherent` ∧ `¬proposal_invents_detail`, marked unresolved)** | **4/6** | **1/6** | **+3** | 32.21 |

## Adopted Changes
1. **Uncertain-coherence selection with explicit unresolved marking:** In `corrective_realization.reduce_candidate_assessment`, when both `original` and `proposal` are `uncertain`, no consequential veto is present, and a consequential readability/coherence gain favors `proposal`, select `proposal` with `selection_authority="uncertain_coherent_proposal"` and `selection_status="unresolved_coherent_proposal"` (zero extra requests on lines that are not affected; binding vetoes remain untouched).
2. **Cross-batch unused evidence allowance rollover:** In `translation_review.py`, unused per-batch evidence slots carry forward (capped at `2 × max_evidence_requests_per_batch`, per-batch ceiling `3 × max_evidence_requests_per_batch`) so a burst batch spends unused allowance from earlier batches before marking lines `batch_budget_exhausted`. Batch 0 behavior is unchanged.

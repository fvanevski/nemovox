# Issue #189 B1 — Batched `evidence_proposal` contract and checkpoint cost

[Issue #189](https://github.com/fvanevski/nemovox/issues/189) · [Issue #186 C2](https://github.com/fvanevski/nemovox/issues/186) · [Roadmap #190](https://github.com/fvanevski/nemovox/issues/190)

Audited baseline `1d5a056`. This defines one PR covering B2 and C2. The contract section was updated to match the B2 implementation.

## Evidence

All figures come from one retained 20-minute Mandarin job (24 review batches), the same job #189 cites. They describe that job, not reviews in general.

### Calls

| Measure | Value |
| --- | --- |
| `evidence_proposal` calls / recoveries | 57 / 6, 323.0 s |
| Batches issuing them | 18 of 24; 1–7 groups each, 6 with a single group |
| Groups with own observation / context only | 33 / 24 |
| Calls reaching the 2,048-token thinking budget | 42 of 57 |
| Distinct system prompts | 1 |
| Largest summed visible output in one batch | 3,373 tokens |
| Largest single prompt | 30,834 tokens |

A linear fit over the review requests (R² 0.91) gives about 0.8 s fixed cost per call, 38,000 prefill tokens/s and 580 output tokens/s. Output dominates, and most output is thinking. Fewer calls save time mainly by spending less thinking per group.

### Every failure had one cause

All 7 rejected responses (6 first attempts, 1 recovery) had a `discourse_terms` entry whose `interpretation.sense` was 122–172 characters, over the 120 limit in `structured_term_shape()`. Nothing else in those terms was invalid. The limit appears in neither the wire schema nor the evidence prompt. One of these failures persisted and deferred its group.

`supported_terms()` already skips malformed terms before using them, so rejecting the response protects nothing further.

### Checkpoint writes

The real `ReviewProgress.save` was driven through a save sequence reconstructed from the retained records, on the same filesystem.

| Save reason | Saves | Seconds |
| --- | ---: | ---: |
| Group completion | 198 | 19.8 |
| Evidence request | 63 | 6.3 |
| Acquisition | 37 | 3.9 |
| Proposal, context freeze, comparison | 72 | 7.3 |
| Corrective, final layers (12 assumed) | 18 | 2.7 |
| **Total** | **388** | **40.0** |

The largest save took 0.20 s. The review stage took 961 s: 739 s of recorded model calls, 98 s acquiring visual and acoustic evidence, and about 125 s of everything else. Writes are therefore about 4% of the review. The 188–229 s in #189 most likely includes acquisition, which persistence changes cannot reduce. About 85 s remains unattributed.

## Contract

### Request

1. One call per review batch covers every eligible group. A single eligible group uses the same path. Eligibility, acquisition limits and the context-only group cap are unchanged.
2. The response is an object keyed by `response_keys` from the first attempt. Each key's `caption_evidence_ids` enum contains only that occurrence's admissible captions. The current array form would expose the union of all targets' captions.
3. A `decision_groups` list gives the ordered target IDs of each connected allocation. The prompt requires each group to be decided on its own evidence.
4. `batch_literal_contexts` replaces `batch_literal_observations`, using the deduplicated per-group form that comparison requests already use. Each group still excludes its own acquisitions.
5. `supplementary_observations` keep their `target_id`. `initial_affected_proposals` covers requested targets; `read_only_other_proposals` covers the rest.
6. The system prompt stays constant within a session, and the static user prefix keeps its position, so #179 prefix reuse is preserved.

Groups in one call can now see each other's direct observations. That is a real change in exposure. Citation stays per-occurrence, and B4 must check for cross-group borrowing.

### Admission and recovery

1. Reject the whole response for transport failure, non-`stop` finish, invalid JSON, duplicate keys or a wrong key set.
2. Otherwise decode each row independently. Admit a group only if all its members are valid; never split an allocation.
3. Retry only the failed groups, one keyed call each, at most once. A malformed envelope or genuine output exhaustion retries every requested group this way. Any other non-`stop` finish is not retried.
4. Transport failure is not retried in-process, as today. It now defers every group in the call; resume picks them up.
5. A group that still fails keeps `supplement_error` and primary MT, and does not affect its neighbours.

### `discourse_terms` (C2)

1. Drop only malformed entries, and record the count and reason on the item. The filter is deterministic, so replay reproduces it from the stored response.
2. A non-list collection becomes empty; entries past the fourth are dropped. Both are recorded.
3. Apply this in `_native_proposals()` and `_advisory_decision()`, so initial proposals no longer recover or subdivide for this reason.
4. Raise the `sense` limit from 120 to 300, matching `basis`, and state the limits in the prompt. The longest observed value was 172.
5. Text, reason, identity, evidence-request and citation checks stay fail-closed.

### Reasoning controls

Proposal, batched evidence and comparison calls share one envelope: effort `high`, 16,384 thinking tokens and 24,576 total, which leaves 8,192 for the answer. This replaces the earlier rule that doubled a 2,048-token budget for multi-group calls.

Qwen4 receives effort as one prompt line and distinguishes only `low`, `high` (its default) and `xhigh`; NInfer renders `medium` as `high`.

**Why the old limits changed.** Across 26 retained jobs, 423 of 423 comparisons reached the 1,024 limit and 422 of 428 proposals reached 2,048. One call owns up to 12 lines, and most were answered after the reasoning had been cut off.

Frozen replays from the baseline job (8 comparison and 4 proposal calls per setting):

| Setting | Comparison: decisions reached / cut off / mean time | Proposal: lines reached / cut off / mean time |
| --- | --- | --- |
| xhigh, 1,024 / 2,048 (previous) | 13 of 65 / 8 of 8 / 7 s | 30 of 48 / 4 of 4 / 11 s |
| xhigh, 16,384 | 59 of 65 / 3 of 8 / 26 s | 47 of 48 / 4 of 4 / 38 s |
| **high, 16,384** | 65 of 65 / 2 of 8 / 28 s | 48 of 48 / 2 of 4 / 35 s |
| low, 16,384 | 57 of 65 / 0 of 8 / 11 s | 42 of 48 / 0 of 4 / 18 s |

"Reached" is estimated from line labels in the reasoning text.

All 18 batched evidence calls (57 groups, 83 lines), rebuilt from the frozen initial proposals:

| Setting | Cut off | Total time | Rejected groups | Material errors, blind |
| --- | ---: | ---: | ---: | ---: |
| xhigh, 4,096 (earlier B2 rule) | 15 | 176 s | 0 | 1 |
| high, 8,192 | 7 | 246 s | 0 | 0 |
| **high, 16,384** | 2 | 315 s | 0 | 2 |

The initial proposals had 8 material errors on the same lines. The previous per-group calls took 323 s including recoveries. No line cited a caption outside its own admissible set.

**Limits of this evidence.** One episode, one assessor, and repeated identical requests do not give identical answers. The blind assessment found no measurable accuracy difference between comparison settings (16 to 18 of 22 agreements at 1,024 and 16,384), and the evidence settings are also too close to separate. The envelope is chosen for complete coverage, not proven accuracy.

### Comparison `reason`

At `high` or `xhigh` with 16,384 or more thinking tokens, 3 of 20 comparison calls returned complete statuses and bases but a blank or placeholder `reason`, which rejected every row. The reason only summarizes those bases, so a hollow one is now derived from them and marked `normalized` in the outcome diagnostic. A row without two substantive bases is still rejected.

### Persistence (B3)

Keep the single atomic checkpoint file, which Studio and execution provenance read. Save once after all groups in a batch are decided instead of once per group, plus once before any retry so admitted groups survive a crash. B2 already includes this. Persist every response before decoding it. Keep a save after each physical acquisition.

With batching, this should bring writes to about 15–20 s without a new format. **A journal or per-batch files are not justified by this evidence.** What remains of B3 is measuring the result and attributing the remaining 85 s.

## Code that must change together

| Location | Current assumption |
| --- | --- |
| `translation_review._supplemented_proposals` | One request per group |
| `translation_review._native_proposals` | Any bad row rejects the response |
| `translation_review._validate_progress_entries` | Re-decodes the whole response for one row |
| `review_literal_context.validate_batch` | Request targets equal one group |
| `corrective_realization` (line 395) | Request targets equal the plan's members |
| `scripts/evaluate_semantic_review.py replay-supplement` | Array-form evidence request; retired with that form |
| `scripts/semantic_evidence.py` | Read `batch_literal_contexts` as a list, although it has been an object since #179 |
| `review_projection`, and other `native_semantic_policy` lists | Enumerate accepted policy versions |

For the two ownership checks, the new rule is that the group appears exactly in `decision_groups` and its rows decode validly. A subset test alone is too weak.

Bump the checkpoint schema to `v7` and the prompt policy to `v12`. Older checkpoints are regenerated on resume, and Studio reports their review detail as `incompatible`; rerendering old jobs still works.

## Required tests

- Several groups in one call; one call per batch; a single-group batch.
- One invalid group: neighbours admitted, only that group retried.
- A caption belonging to another target is rejected.
- A multi-member group with one bad row is rejected whole.
- Truncated output, duplicate keys and missing keys reject the response.
- Transport failure, then resume without repeating admitted groups or acquisitions.
- Malformed terms dropped at both proposal stages, with the diagnostic replayed.
- Resume rejects altered `decision_groups`, group contexts and dropped-term records; replay rejects the first two.
- Corrective realization over a batched request.
- System prompt and static prefix unchanged across batches.

## B4 acceptance

- Evidence calls, including recoveries, fall by at least 50% (63 to 31 or fewer on the baseline job).
- No deferral caused by an optional advisory.
- No cross-group citation or borrowed meaning in the assessed decisions.
- Changed selections are assessed individually against source evidence.

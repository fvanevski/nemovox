# Issue 56 B: consolidated frozen-request experiment

## Central decision and boundaries

Slice A accepted; current baseline main 9a0c7e4c1fcb5b663af7d89379eec65a2cde52bc.
Slice A parent 52acdb89a01b1e9bfa759cfff05bf7b6ea580a53. This packet is experimental only.
No src changes, PR, promotion, ASR/MT rerun, new evidence acquisition, extra model,
reference ingestion, new media, or deployment. One existing branch. All A/B/C
development exposed. Central retains semantic assessment and implementation decisions.

Hypotheses: (1) an optional distinct complete alternate allocation in the existing
proposal call improves adequate candidate availability versus ordinary regeneration;
(2) a contrast-focused reason in the existing comparator improves fixed exact
choices versus contemporaneous direct replay; (3) direct choice on expanded sets
can exploit extra candidates without unsupported additions. Contrast on the same
expanded set is a conditional interaction test, not a new mandatory inference stage.

Use all 14 original batches (5 A, 4 B, 5 C), 148 occurrences, 137 owners, 109
original comparator decisions, 10 atomic owners. No hand-selected prompts, no
answer keys. Frozen initial proposal and comparison messages/schema from the
authenticated Slice A archive. One B supplementary target is a separate stratum:
initial proposal adequacy is assessable; generated-set comparison excludes that
owner, while fixed original comparator includes it. No reacquisition or supplemental
replay. New set comparison uses initial proposal context, frozen primary, full
allocations, no stale candidate reasons/citations; does not replicate production
admission or integrated delivery. Ordinary and diverse generated sets both get
the same simple direct comparison policy; optional contrast on the diverse set
only when at least one extra option is present. All 136 eligible owners included
even if ordinary/primary strings agree. The group list in diverse prompt is
derived from accepted ownership and is part of the treatment, not source truth.
Distinct text is not proof of distinct meaning. No new automatic guard.

Prospective analysis: score source-supported material distinctions before model
reasons; distinguish adequate primary/ordinary/extra, redundant vs useful extra,
unsupported changes, actual exact selection, atomic coherence, ambiguity/unknown,
new losses, conditional success and costs. Compare regenerated ordinary vs diverse
FIRST and union, and original historical fixed choices vs current direct and
contrast (historical is not contemporaneous control). Compare new direct choices
on ordinary and diverse sets; compare same expanded set direct/contrast when
available. Count missing/invalid outputs in denominators, not as semantic wins.
Separate exposure, evidence-conditioned row, fixed binary vs new-set experimental
selection. Central will assess the 137 owners and all affected control cases,
including source ambiguity. No external destination reference before output seal.

Qualification target (not promotion): multiple natural adequate-candidate gains
over contemporaneous ordinary, material net selection gains without offsetting
new material losses, proportionate incremental cost (initial ~20% aggregate
token/client elapsed target for corresponding single policy arms, not total
research budget; not a hard threshold). If first candidate degrades, report it.
One stochastic observation per arm, no generalization claims. Fresh independent
natural and ordinary integrated CLI/Studio qualification belong to next
consolidation if warranted, not an additional campaign now.

## Local Build / host execution

Use a fresh Codex Build or OpenCode build session. Native git/systemd/GPU checks
authoritative. Serena for focused interface inspection only if an integration
failure warrants it; RTK only for routine verbose output, raw exact identity,
failures and lifecycle evidence. No external assessor, OpenViking ingestion or
duplicate local semantic review. Mechanical integration only, no source or
prompt/schema/validation edits; no remote updates. If a substantive experiment
defect emerges, retain unaffected results and return the exact failure; do not
tune the treatment. Local authority includes resolving path/interpreter/env
admission, private directory permissions, resource contention by waiting for
normal release, bounded service diagnosis and safe recovery through existing
lifecycle, and independent batch continuation after transport recovery with
existing receipts. Never modify unit/config/model or evict another service.

1. Fetch refs/heads/issue/56 from origin; compare FETCH_HEAD with the exact
   Central kickoff SHA/tree, remote main with accepted baseline. Detached
   worktree from exact commit, clean owner checkout unchanged. Verify complete
   diff from baseline (only A/B diagnostics/docs/tests), candidate imports for
   scripts and package; use owner .venv/bin/python, PYTHONPATH=src:.
   Run python -m pytest -q tests/test_issue56_inventory.py
   tests/test_issue56_contrast.py; compileall both scripts/tests and git diff
   --check BASE HEAD. Record actual results, do not waive failing gates.
2. Locate original private A handback by SHA256
   c264f8ec5f1e4f05a100a50f01f4bedb4d51e4a9c86154082723704bd3f7d96b;
   verify manifest/checksums again; no extraction into repository. Use a new
   owner-only output root under owner outputs (outside candidate worktree),
   umask 077. From candidate root:
   ```sh
   export PYTHONPATH=src:.
   PY=/workspace/nvidia-transcribe/.venv/bin/python
   "$PY" -m scripts.evaluate_issue56_contrast prepare --archive "$ARCHIVE" \
      --output "$RUN" --expected-commit "$HEAD_SHA"
   ```
   RUN must not already exist. Freeze plan SHA from output; read plan privately
   and verify 14 batches/137 owners/148 occurrences/one excluded supplemental
   target, all exact roles and settings. No prompt alterations. Preserve the
   plan SHA and prepare receipt before any inference.
3. Read-only runtime admission: confirm current model config hash matches A,
   actual reviewer checkpoint, NInfer binary/version/unit/arguments/model
   identity match accepted #51, resolve role and owned lifecycle config/lock
   (no override to alternative endpoint or lock); Studio healthy, no active
   production job, free VRAM sufficient for configured model, no competing GPU
   workload preemption. Verify #51 privacy-remediated unit (A recorded SHA
   9d1f64afe145df077a12f48b9f1557644aec32a8a3ac1a1067ff10c5d2453d38),
   no --request-log-jsonl or equivalent global payload logging. No raw prior
   trace reads. Service must be idle/inactive before runner; actual native
   endpoint/loaded model admission via normal owned lifecycle. No manual
   lifecycle bypass. Capture sanitized before/after state, actual resource
   config identity, model version/checkpoint, GPU and service identities.
4. Execute once (private logs only):
   ```sh
   "$PY" -m scripts.evaluate_issue56_contrast run --archive "$ARCHIVE" \
      --output "$RUN" --expected-commit "$HEAD_SHA" --plan-sha256 "$PLAN_SHA" \
      --resources /workspace/nvidia-transcribe/configs/model-resources.local.json
   ```
   Budget: 14 paired fixed comparisons + 14 paired proposals + up to 28
   new-set direct comparisons + up to 14 conditional expanded-set contrasts
   = max 98 calls, one native attempt per request, 8192 max tokens, 2048
   proposal/1024 comparison thinking, xhigh, temperature zero. No repeat
   sampling, retries for favorable outcomes or expanded thinking. Alternating
   pair order; capture cache/order caveats. The budget is a research ceiling,
   not the proposed production call count. Each receipt stores actual input,
   constrained schema, provider facade response/diagnostics, elapsed and exact
   decoded choice/candidate. On transport/lifecycle failure runner aborts and
   releases its owned lease; after safe diagnosis and normal readiness, rerun
   identical command to continue other pending arms. Existing receipts and
   ambiguous started markers are never resubmitted. Invalid model responses
   are outcomes, not reason to repair prompts. Do not delete marker or receipt.
   Stop only for protected boundary, resource/lifecycle/privacy breach, exact
   identity mismatch or deterministic implementation defect; preserve partial.
   If one arm fails, unaffected independent arms can complete. No acquired
   observations or proposed terminology applied to production.
5. Generate the deterministic offline receipt reconciliation and blinded worksheet:
   ```sh
   "$PY" -m scripts.evaluate_issue56_contrast summarize --archive "$ARCHIVE" \
      --output "$RUN" --expected-commit "$HEAD_SHA" --plan-sha256 "$PLAN_SHA" \
      --summary-output "$SUMMARY"
   ```
   SUMMARY is a new private directory outside the worktree. Use a new directory
   for a subsequent partial/final summary, retaining the earlier summary. The
   script rechecks each request, marker and decoded mapping; outputs counts.json,
   worksheet.private.json and separate arm_mapping.private.json. Independently
   spot-check all arms and reconstruct counts by case/arm,
   attempted/complete/invalid/ambiguous/not-run, alternatives nominated,
   complete owners and conditional comparisons, compare request hashes and
   exact inputs (including the two fixed pair schemas and user payloads).
   Sum actual provider usage (input/cache-read/cache-creation/output/thinking
   separately; do not assume additive cache semantics), client elapsed and
   overall lifecycle/wall time; record missing native/server timing as unknown.
   No semantics inferred from reason or candidate count. Preserve the generated
   separate blinded candidate worksheet and arm mapping, plus raw receipts for Central. Optional
   factual notes only, no local promotion verdict. Do not run further model
   calls to grade results. Record normal release, no production changes,
   owner checkout, service and Studio health, model calls and any blockers.
6. Private owner-only archive (tar.gz, 0600, parent 0700): frozen plan, raw
   request/response receipts and started markers, worksheet/mapping, counts,
   actual tests/logs, sanitized runtime/lifecycle evidence, exact source
   identities, failure receipts, evidence index and COMMAND_SHAPE_FRICTION.
   No original full media, audio, weights, tokens/credentials, raw global
   server traces or reference text. Include MANIFEST.json listing each
   payload hash/size and SHA256SUMS for payloads+manifest (exclude itself).
   Independently reopen/verify all hashes, member counts, safety and secrets
   exclusions; private upload to Central, never GitHub. Do not include
   duplicate A archive unless explicitly needed; authenticated SHA reference.
   Return READY_FOR_CENTRAL_ADJUDICATION / PARTIAL / BLOCKED / STALE,
   exact head/tree, plan hash, counts, timings, model identity, archive path,
   SHA/size/manifest hash, limitations and COMMAND_SHAPE_FRICTION count.
   No PR or remote write. Central handles semantic qualification, next code
   and decision whether independent fresh qualification is warranted.

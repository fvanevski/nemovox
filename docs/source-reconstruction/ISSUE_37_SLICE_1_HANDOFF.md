# Issue #37 — Slice 1: matched selective lexical-evidence evaluation

Status: Central-authored **experimental candidate**, not approved production policy. This contract is the controlling local Build handoff. Use the exact stage commit in the kickoff, not the tip of a branch discovered later.

## 1. Goal and authority

- Repository: fvanevski/nemovox; existing working branch issue/37; issue #37 (parent #36), coordinated with #38. No new PR, issue, branch publication, merge, deployment or closure during this handoff. Central decides promotion/rejection after evidence.
- Baseline commit: bf6180707395de36aeaa921c86c1c9900911e257; baseline tree: bf0b73477b734cbd88ce7acf87db663141e0e2b4. Authentic prior private diagnostic archive SHA-256: 29190776f0ab63fc03f6fe8b88a4f5c55e809d520dd2cbbcb2798557c5a56a31. These are actual issue authority, not new acceptance results.
- Read AGENTS.md, issue #37 and the targeted source delta. Apply the clean-forward policy. The candidate strengthens existing native review nomination for consequential alternate lexical readings (including plausible/fluent ASR), distinguishes literal observations from inferred scene plausibility, projects all eligible acquired literal counterevidence to the comparative decision even if the proposer omitted a citation, retains the evidence through keyed subset/recovery, and checks surviving requested seeks against actual target intervals at consumption. Native prompt version v17 separates prior review cache keys. No new stage, model, source reconstruction mechanism, or budget increase. The ordinary primary-only path remains available.
- The hypothesis is **review-stage selective acquisition/adjudication suffices to improve a meaningful subset of lexical errors**. This candidate can select a better supported English interpretation; it does NOT modify canonical source, admit new speech, or bypass existing uncertainty vetoes. Report those limitations. If a material positive requires changing selected source/coverage, identify the exact earlier nomination/admission dependency and preserve unresolved evidence for Central. Do not make an English-only workaround masquerade as corrected canonical source.
- Explicitly out of scope: changes to source recovery scheduling or reconciliation, global OCR, separate source pipeline, speaker reconstruction, terminology/semantic-role overhaul (#38), renderer redesign (#39), extra mandatory passes, full-episode inference repeats, new models/dependencies, GUI redesign. Do not optimize or rewrite prompts locally. No case-specific production rule. Source-caption agreement is not proof of spoken words, identity, or timing.

Role: Build (ordinary caller-owned candidate integration, private evidence production; not a typed gateway or independent review). SEMANTIC_REMEDIATION=forbidden. MECHANICAL_REMEDIATION=allowed for canonical formatting/safe lint and value-preserving corrections only, limited to staged changed files. REMOTE_UPDATE=allowed solely for one consolidated qualifying mechanical remediation commit if necessary, on issue/37, after current guard-required publication checks and non-force exact-ref preflight; otherwise leave the candidate unchanged. Independent PR review is Central-owned. Host-bound setup, safe config references/copies, ordinary documented command corrections, scratch/evidence organization, retryable transient failures, and rerunning affected checks are permitted. Do not edit assertions, alter runtime policy, change dependencies, masks, skips, validation authority, source/MT admission, or acceptance criteria. If a genuine source defect prevents progress, collect exact repro, source pointer and proposed diagnosis for Central; continue unaffected tasks when safe. Do not convert this into a broad host repair campaign.

## 2. Materialize exact source and preflight

Use the existing owner checkout (normally /workspace/nvidia-transcribe). Do not change its branch, tracked files or dirty user changes. Use native Git/gh for exact refs, SHA/tree, full deltas and status; RTK only for routine verbose output when lossless for the question. Use Serena for scoped semantic navigation and reference checks, Probe only for supplemental search, GitNexus read-only if already fresh and relevant; none is authority for mutable state. OpenViking is bounded context only. No use of historical V1 guard authority or denial bypass.

From owner checkout (ordinary Build preparation; use the actual origin only after verifying it identifies fvanevski/nemovox):

```sh
git remote get-url origin
git status --short
git ls-remote --refs origin refs/heads/issue/37 refs/heads/main
git fetch origin refs/heads/issue/37
git rev-parse FETCH_HEAD
```

Require FETCH_HEAD exactly equals the kickoff STAGE_COMMIT; then prove commit and its tree and read this contract from that exact object. Stop STALE on unexpected branch movement, do not reset/rebase. Use a private fresh root under the owner checkout's ignored outputs/ (verify owner, non-symlink parent and git ignore; never delete a collision). For example, allocate with `mktemp -d "$OWNER/outputs/issue37.XXXXXXXX"` and assign ROOT to actual path. Do not precreate worktree leaves. Worktree setup after fetch proof:

```sh
git cat-file -t "$STAGE_COMMIT"
git worktree add --detach "$ROOT/candidate" "$STAGE_COMMIT"
git fetch origin refs/heads/main
git rev-parse FETCH_HEAD
git cat-file -t bf6180707395de36aeaa921c86c1c9900911e257
git worktree add --detach "$ROOT/baseline" bf6180707395de36aeaa921c86c1c9900911e257
```

If main advanced, report observed ref; baseline remains the exact frozen comparator, not a claim of current main. Establish CANDIDATE and BASELINE directories and exact HEAD/tree in each. Save complete name-status and full diff from baseline to stage, verify expected changed source/tests/driver/this contract only. Use source file hashes and git blob identities for untouched source_recovery.py, source_recovery_runtime.py, primary translation and renderer. Verify no unrelated runtime delta. Read private config only via necessary non-secret fields; do not dump environments or credentials. Use actual owner interpreters `$OWNER/.venv/bin/python` and `$OWNER/.venv-studio/bin/python` (documented paths); if unavailable, identify existing repository-owned equivalent without installation or substitution. Run from each worktree, with candidate imports and scripts from candidate; validate import paths for nvidia_transcribe and scripts, version, resource fingerprints, Python identity. Check nvidia-smi before live runs; normal ModelLifecycle ownership/locks govern service start/stop. No eviction of unrelated GPU work, download, device downgrade, replacement endpoints or global changes. If the agent's own inference/lease conflicts, use a permitted independent non-conflicting harness or return a prepared minimal post-exit command for only the blocked live step; never bypass a lease.

## 3. Deterministic qualification (before expensive work)

From candidate worktree using actual documented interpreters:
```sh
PYTHONPATH=src:. "$PY" -m pytest -m "not gpu" tests/test_recording_review.py tests/test_translation_review.py tests/test_semantic_evaluation.py
PYTHONPATH=src:. "$PY" -m pytest -m "not gpu" --ignore=tests/test_studio_api.py --ignore=tests/test_studio_export_api.py
PYTHONPATH=src:. "$STUDIO_PY" -m pytest -m "not gpu" tests/test_studio_api.py tests/test_studio_export_api.py
git diff --check
git status --short
```

Capture native stdout/stderr, exit codes, test counts and skip reasons in private evidence; don't rely on a piped tee exit. Focused then full CPU once, no repeated broad campaigns for harmless diagnostics. Existing tests plus new integration regression cover the proposal/supplement/keyed-comparison/resume path; evidence association, invalid language/logo/unbound/absence, connected allocations, primary preservation, no citation manufacture, zero-budget text-only, compatible continuation and exact same-head replay. Confirm old v16 versus v17 signature differs and cached native review entries cannot be selected under new signature; no source/MT cache semantics changed. Do not regenerate ASR or MT to demonstrate a review cache miss. If a test fails, diagnose and preserve actual failing output. Safe mechanical repairs only; if published, re-admit exact new head, prove parent and complete delta, rerun applicable gates at new head. Do not push tests weakened to make green. Existing source schedule control remains unchanged; establish identical Git blobs for the scheduler, recovery runtime and relevant unchanged inputs, plus prior diagnostic replay described below.

## 4. Freeze case inventory and original failure, then run matched experiment

Locate the prior #36 diagnostic archive and retained ordinary completed AWE/HOB jobs using bounded project-local outputs/handbacks and job receipts, not broad home/system searches. Authenticate archive SHA-256 and manifest/payload checksums before consumption; inspect safe regular archive members without blind extraction (reject traversal, links, duplicates). Retained job contracts, original media and presentation documents must match their recorded identities. No destination-language subtitle or reference stream may be used. If the prior archive is not locally available or fails identity, report that exact missing criterion; use authenticated accessible inputs to complete unaffected deterministic/host checks and any defensible matched controls.

Create a private case inventory BEFORE executing either arm. Select a cohesive bounded sample from the archived 38 windows, with connected unit expansion: aim roughly 12–20 materially relevant connected groups across the admitted recordings, plus captionless/unavailable-caption controls (prefer a non-Mandarin recording where authenticated existing input is available). This is a planning range, not a hard stop or sample-size claim; select enough to cover the general classes, minimize redundant windows, and record exact selected counts, source interval, role and reason. Include:
- development-exposed lexical positives where direct source-language captions disagree on consequential wording and known actual prior nomination/adjudication failure;
- already-correct source/English, plausible alternatives, ambiguous/homophone or acoustic-vs-visual conflict; delayed/blank/misattributed captions, logos/unrelated text and unavailable-caption media; overlap and music/mixed-dialogue examples when present in the frozen cohort;
- honest independent/unexposed or reserved controls chosen without seeing candidate outputs; prior known cases are NOT blind. No media-specific production strings, IDs, thresholds, or fixture-conditioned prompts. Missing classes are reported as such; don't substitute imagined ground truth.
- For the two suspected gaps and the original source scheduler, reproduce/check the retained baseline exact schedule (12 selected, 58.18s, 66 gap / 37 timing deferred as recorded in #37); if retained exact inputs exist, call existing source_recovery.windows with those inputs on the immutable baseline and compare exact selected/deferred identity on candidate, without new model calls. If replay inputs are incomplete, return prior authenticated replay evidence plus unchanged code identity and classify fresh replay as not performed. The alternative caption-priority experiment (58.34s and two displaced gaps) is diagnostic only; no scheduler modification, no new acoustic gap campaign, no obligation to turn either suspicion into dialogue. Record remaining possible missed speech and limits.

For each recording, freeze one plan with the candidate's staged evaluation driver. Use actual baseline translation contract (ordinary completed), authenticated presentation file, original media hash, glossary and exact old resource fingerprints. Choose controls from baseline review/resource receipts; hold context, evidence budget, max frames and thinking budget constant. Use `--explicit-only` with each frozen development ID via repeatable `--include`, and reserved time ranges via repeatable `--reserved-window START END`; this expands complete connected groups but not unrelated prior acquisition/terminology targets. Preserve the case classification separately; selection reasons aren't evidence of correctness. Exact executable shape from candidate root (populate variables from authenticated host receipts, not guesses):
```sh
PYTHONPATH=src:. "$PY" scripts/evaluate_semantic_review.py freeze \
  --baseline "$CONTRACT" --baseline-sha256 "$CONTRACT_SHA" \
  --media-sha256 "$MEDIA_SHA" --presentation "$PRESENTATION" --plan "$PLAN" \
  --context-max-bytes "$CONTEXT_BYTES" --evidence-budget "$EVIDENCE_BUDGET" \
  --visual-max-frames "$MAX_FRAMES" --visual-thinking-budget "$VISUAL_BUDGET" \
  --explicit-only --include "$DEVELOPMENT_ID" --reserved-window "$START" "$END"
```
Supply all chosen include/window flags, or only the applicable kind for a recording; don't use literal placeholders or fabricate IDs. Compute exact PLAN_SHA after freeze. Preserve plan bytes; never regenerate the plan in response to candidate outcomes. For each arm use the SAME driver file at the candidate commit, same plan, source observations (recording/primary MT), media and runtime/controls. Run baseline with policy matched-baseline (the old reference option is for v1 and is not this baseline). From the respective worktree root:
```sh
PYTHONPATH=src:. "$PY" "$CANDIDATE/scripts/evaluate_semantic_review.py" run \
  --baseline "$CONTRACT" --presentation "$PRESENTATION" --plan "$PLAN" \
  --plan-sha256 "$PLAN_SHA" --media "$MEDIA" --source-root "$ARM_ROOT" \
  --expected-commit "$ARM_SHA" --model-resources "$RESOURCES" \
  --output-dir "$ARM_OUT" --policy "$ARM_POLICY"
```
Set ARM_ROOT to actual baseline or candidate worktree, ARM_SHA to its full exact commit, ARM_POLICY to matched-baseline or candidate. Include `--glossary "$GLOSSARY"`, `--review-resource "$REVIEW_RESOURCE"`, `--visual-resource "$VISUAL_RESOURCE"`, `--asr-resource "$ASR_RESOURCE"` only when actual authenticated baseline selections require them. A clean output directory per recording/arm; resume only matching immutable manifest, no rerun of completed arm to chase preferred model output. Both arms use the same presentation-enabled provider route and v3 progress envelope; actual requests and observations can differ because nomination is part of the candidate. Distinguish paired immutable source/primary inputs, matched budget, genuinely identical retained observations, and newly acquired different evidence. Never equate a new sample with exact replay. Capture actual provider attempt counts/cost/timing, selection/deferment/reuse and candidate decisions; inspect stored progress request projections and response receipts for the known failure mechanisms. Do not substitute the staged driver for baseline application imports. If an arm returns deferred/error status, preserve native result, diagnose and continue unaffected arms; only retry ordinary bounded transient transport failures under existing lifecycle, no lowering validation/skip or changing prompts.

## 5. Assess meaningful outcomes and scoped public workflow

Use one paired case table, not generic model pass counts. For each nominated/selected source span compare original native wording, primary MT, baseline selected English, candidate selected English, exact evidence references and provenance (source frame actual hash, requested seek not measured PTS, crop offset and hash if used, relevant literal alternatives and association, competing acoustic readings), original/changed decision and whether a material error was fixed, retained, introduced, or unresolved. Record direct source-grounded review separately from model hypotheses and independent acoustic/human evidence. Same-model crop or visual model output is not human confirmation. Do not infer exact speech solely from a caption, force names, or invent a verdict if association or meaning is uncertain. On unchanged cases measure correct preservation; quantify false replacements/insertions, possible missed/recovered speech (not verified unless positively supported), ambiguous cases, actual acquisition and deferred counts, changed/displaced investigations, budget usage, provider cost/calls and elapsed time. Report baseline/candidate per case and aggregate counts with denominators, partition (exposed vs independent/reserved), reason and uncertainty. Do not count changed text, number of captions, or added calls as gain. Do not count model abstention as a resolved correction.

Where a promising candidate and an existing authenticated short recording/media pair are available, run ONE bounded ordinary public CLI smoke with managed Riva + NInfer review, original media + recording contract and both formats. Select a short source-language case (not whole AWE/HOB); if possible captionless/no-video with explicit primary-only/no-acquisition control. Use actual settings from current source and host config; the known public shape from candidate root is:
```sh
PYTHONPATH=src:. "$PY" -m nvidia_transcribe.cli generate-subtitles "$SHORT_MEDIA" \
  --recording-contract "$SHORT_RECORDING" --output-dir "$SMOKE_OUT" \
  --model-resources "$RESOURCES" --source-quality auto \
  --source-language "$SOURCE_LANGUAGE" --target-language en --translator riva \
  --translation-review balanced --review-evidence auto --formats srt,ass
```
Use actual authorized named resources/glossary where required. A review-evidence off smoke may be used for the primary-only control if no genuine captionless input exists; label that distinction. Capture complete terminal outcome, review and source/MT provenance, produced contract and SRT/ASS file hashes/coverage, no source/primary mutation by review, and lifecycle cleanup. No synthetic shortened contract pretending to match the original recording. If paired evaluation rejects the candidate or resource constraints make this redundant/unavailable, report it not performed and why; do not turn this experiment into deployment or final #37 acceptance. CPU Studio tests are deterministic evidence, not live Studio proof. Exact merged deployment/public Studio acceptance remains Central's subsequent gate only if intervention is promoted.

## 6. Delivery and stop rule

Use private operator attachment ONLY (public repo; no raw media, captions, dialogue, prompts, paths/credentials or private job data in GitHub). Prepare one portable review-ready archive under owner outputs/handbacks named issue37-slice1-<UTC-run-id>.tar.gz. Keep raw full evidence separately on host; private archive includes only bounded relevant excerpts/observations sufficient for Central adjudication, not original full media, weights, environments, full recordings, private config, credentials or unbounded raw traces. Sanitize paths/secrets and scan every included file; if sensitive material cannot be safely included, explicitly record omission and effect on acceptance. Use a fresh rooted shareable staging tree and write archive outside it, verify regular-file inventory, no symlink/traversal/duplicates, tar readability, manifest/member equality and each SHA-256/byte size; external archive SHA-256. Do not claim evidence archive exists before verifying it.

Required evidence matrix (all host-attested unless Central later independently inspects):
| Criterion | Required private artifact | Evidence and identity |
|---|---|---|
| Exact candidate/base and scope | identity.json; delta.txt; unchanged-inputs.json | full refs/commit/tree, status, complete delta, interpreter/import paths, scheduler/MT/renderer blob identity, final freshness |
| Deterministic invariants | verify.json; bounded native test logs | literal commands/workdirs, exits, counts, skips, regression results, actual import/guard binding |
| Frozen original problem and schedule | inventory.json; schedule.json; plans/ | prior archive digest and selected source/job/presentation identity; exact frozen plans/hashes, original replay or limitation, selection/deferment counts |
| Matched empirical utility | paired-cases.json or CSV; arm-summaries/; bounded receipts/ | same plan/source/primary/resource identities, exact arm SHAs, review summaries and decisive keyed request/response excerpts, observations/association/decision and verified versus hypothesized distinctions |
| Cost and non-regression | metrics.json; controls.json | denominators, selected/deferred/acquisition costs, preservation/errors/abstentions, negative and captionless controls, model/lifecycle identities |
| Public capability if promising | smoke.json plus bounded terminal/output lineage evidence | exact public CLI command/status, selected contract and actual exported hashes; otherwise explicit omission |
| Cleanup and friction | cleanup.json; friction.yaml | owned resources released, unrelated services/config untouched, worktree status and current branch ref; full friction ledger |
| Integrity and limitations | manifest.json; SHA256SUMS; report.md | every payload path/bytes/SHA-256, criterion, executed identity, privacy/provenance, missing evidence and actual limits; no circular self-hash |

Return direct conversational handback with RESULT=PASS_EVALUATION / CANDIDATE_NOT_PROMISING / PARTIAL / BLOCKED / STALE (PASS_EVALUATION means campaign evidence complete, not issue accepted); baseline/candidate full SHA/tree, test and paired outcome summaries, recommendation PROMOTE_FOR_CENTRAL_REVIEW / REJECT / INCONCLUSIVE, remaining source/coverage problems, any edits/publication and actual remote ref. No new PR. Central will inspect the private archive, decide whether to retain or reject the candidate and whether #37 needs an earlier acquisition/admission slice. Do not independently expand scope.

EVIDENCE_PACKET_REQUIRED=yes
GITHUB_EVIDENCE_ROOT=none
GITHUB_EVIDENCE_COMMIT=none (private evidence; separate mechanical source commit if any)
TESTED_SOURCE_SHA=<actual>
EVIDENCE_REQUIRED_ARTIFACTS=<matrix above>
EVIDENCE_INCLUDED_ARTIFACTS=<actual>
EVIDENCE_MISSING_ARTIFACTS=<items/reasons or none>
EVIDENCE_PRIVACY_CHECK=<PASS/FAIL>
EVIDENCE_INTEGRITY_CHECK=<PASS/FAIL>
EVIDENCE_ARCHIVE_REQUIRED=yes
PRIVATE_ARCHIVE_ADDS_REQUIRED_EVIDENCE=yes
PRIVATE_ARCHIVE_UPLOAD_REQUIRED=yes
CENTRAL_REVIEW_ATTACHMENT_REQUIRED=yes
EVIDENCE_ARCHIVE_STATUS=<READY/BLOCKED>
EVIDENCE_ARCHIVE_PATH=<verified absolute path or none>
EVIDENCE_ARCHIVE_SHA256=<full digest or none>
EVIDENCE_ARCHIVE_BYTES=<actual>
EVIDENCE_MANIFEST=<relative path>

Required canonical friction report (include in conversation and archive):
```yaml
COMMAND_SHAPE_FRICTION:
  encountered: "<yes|no>"
  events:
    - scenario: "<short repository/task scenario key>"
      requested_shape: "<bounded sanitized requested invocation>"
      effective_shape: "<bounded effective command|same-as-requested|unknown>"
      rewrite_provenance: "<none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown>"
      event_kind: "<pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other>"
      execution_effect: "<not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown>"
      correction_or_annotation: "<bounded decisive error/correction/annotation>"
      replacement_shape: "<successful corrected requested/effective shape|none>"
      recipe_reference: "<GHDEV-10 recipe key|none>"
      resource_reference: "<plugin/repository resource|none>"
      contract_conflict: "<yes|no|uncertain>"
      durable_gap_candidate: "<yes|no|uncertain>"
  omitted_sensitive_values: "<yes|no>"
COMMANDS_MATCH_HANDOFF: "<yes|no>"
```
Zero-event form:
```yaml
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
```
Preserve recovered events and guard annotations. Reconcile actual task status and todos before handback; do not continue merely to clear a ledger. No merge, deployment, issue closure, unrelated service or GitHub mutation.

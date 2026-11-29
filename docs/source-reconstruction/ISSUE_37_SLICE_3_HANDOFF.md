# Issue #37 Slice 3 — contextual source feedback qualification

Central has staged the substantive implementation. This is the third and
consolidated evidence campaign, not permission to design another source
pipeline, loosen admission, re-run rejected mechanisms, or implement #38/#39.
Use the exact candidate commit/tree, handoff blob and driver blob from the
operator kickoff. All example variables stand for authenticated local paths.
No private material belongs in the public GitHub repo.

## 1. Objective and authority

Repo fvanevski/nemovox, issue #37 (parent #36); owner
/workspace/nvidia-transcribe. Baseline main bf6180707395de36aeaa921c86c1c9900911e257.
Rejected Slice 2 head 040d4cbd60dd94c924f1039fa827fb1268c5900a is historical,
not a third inference arm. Evidence packet SHA-256
944ce8feee2444cfc993506bb2ef391b0b7d706f3d35ab1af7980059697dcdee.
Slice 1 SHA-256 83ecea77dc2c2701b782b488064571cc3557f8fb9f1d950ce97a4a7418f00fc8.
The old near-variant nomination and whole-occurrence gate are superseded.
The caption-seek improvement and interpreted-input evaluator fix are retained.
The existing acoustic recovery scheduler is unchanged. Actual contextual
review acquisitions can nominate an isolated native occurrence for a
localized independent challenge: up to four exact parent-PCM crops and
48 seconds per recording, shared by actual nominations, no additional
early vision request. Speech activity, singing/overlap and exact
occurrence association constrain eligibility; music alone is not a
categorical exclusion. Localized unique anchors and exact independent
alternative agreement are required; genuine homophones/conflicts may
remain unresolved. This is an experimental policy, not calibrated truth.
If and only if admission occurs, selected source enters normal Riva
translation using valid unaffected cache entries, and normal contextual
review is repeated once on the new recording context. The final review
does not recursively feed back. Actual cost of this extra round must earn
its complexity. No claim that every error is recoverable.

LOCAL_AGENT_PRIMARY=build; caller-owned implementation validation,
LOCAL_HOST_VALIDATION=required; MECHANICAL_REMEDIATION=allowed;
REMOTE_UPDATE=bounded_mechanical_only. No new PR, issue, merge, deployment,
closure or unrelated changes. Central retains semantic/architecture and
promotion authority. Read AGENTS.md and current repository lifecycle docs.
Serena for targeted navigation and diagnostics before any edit; Probe only
for added coverage; RTK for routine output and unfiltered rtk proxy where
required by live hook. Native Git/host exits, actual runtime and exact
GitHub refs are authoritative; OpenViking is bounded durable context only,
not current source or runtime authority; do not store secrets, full diffs,
raw logs or private evidence there. Do not assume historical V1 guard
commands or circumvent live denial.

## 2. Exact setup and deterministic gates

Verify owner origin, remote main and branch, actual fetched object and
handoff/driver blob before any local materialization. Use separate
commands, not shell constructs rejected by live harness. Example:

    rtk proxy git remote get-url origin
    rtk proxy git ls-remote origin refs/heads/main refs/heads/issue/37
    rtk proxy git fetch --no-tags --refmap= origin refs/heads/issue/37
    rtk proxy git rev-parse FETCH_HEAD
    rtk proxy git cat-file -t <CANDIDATE_SHA>
    rtk proxy git rev-parse <CANDIDATE_SHA>^{tree}
    rtk proxy git rev-parse <CANDIDATE_SHA>:docs/source-reconstruction/ISSUE_37_SLICE_3_HANDOFF.md
    rtk proxy git rev-parse <CANDIDATE_SHA>:scripts/evaluate_semantic_review.py
    rtk proxy git show <CANDIDATE_SHA>:docs/source-reconstruction/ISSUE_37_SLICE_3_HANDOFF.md
    rtk proxy git fetch --no-tags --refmap= origin refs/heads/main
    rtk proxy git rev-parse FETCH_HEAD

Compare against kickoff, return STALE on mismatch; no silent merge/rebase.
Owner checkout remains untouched. Use a new unique ignored scratch root:

    OWNER=/workspace/nvidia-transcribe
    ROOT=$(mktemp -d "$OWNER/outputs/issue37-slice3.XXXXXXXX")
    BASE="$ROOT/base"
    CAND="$ROOT/candidate"
    PY="$OWNER/.venv/bin/python"
    STUDIO_PY="$OWNER/.venv-studio/bin/python"

Use actual admitted interpreter paths; run shell variables and commands in
same shell or use resolved paths. Use rtk proxy mktemp if required. No
preemptive deletion. Make detached clean worktrees:

    rtk proxy git worktree add --detach "$BASE" bf6180707395de36aeaa921c86c1c9900911e257
    rtk proxy git worktree add --detach "$CAND" <CANDIDATE_SHA>
    rtk proxy git -C "$BASE" rev-parse HEAD
    rtk proxy git -C "$CAND" rev-parse HEAD
    rtk proxy git -C "$CAND" status --porcelain
    rtk proxy git -C "$CAND" diff --check bf6180707395de36aeaa921c86c1c9900911e257 HEAD
    rtk proxy git -C "$CAND" diff --name-status bf6180707395de36aeaa921c86c1c9900911e257 HEAD

Verify exact blob equality against main for source_recovery.py,
translation_review.py, review_execution.py, translation.py and renderer.
Source recovery runtime changes validator, not ordinary acquisition policy;
inspect actual diff. Confirm rejected lexical scheduler, early visual
gate and rejected tests no longer exist in production code. Check exact
import roots (nvidia_transcribe plus scripts) from each arm using
PYTHONPATH=src:. Verify no local edits/owner mutations. Check trusted
exact-head Actions receipt if configured; do not duplicate genuinely
equivalent authority. Otherwise from candidate root:

    PYTHONPATH=src:. "$PY" -m pytest -m "not gpu" tests/test_source_feedback.py tests/test_source_recovery.py tests/test_source_recovery_evaluation.py tests/test_recording_review.py tests/test_semantic_evaluation.py tests/test_connected_units.py tests/test_translation.py tests/test_offline_rerender.py
    PYTHONPATH=src:. "$PY" -m pytest -m "not gpu" --ignore=tests/test_studio_api.py --ignore=tests/test_studio_export_api.py
    PYTHONPATH=src:. "$STUDIO_PY" -m pytest -m "not gpu" tests/test_studio_api.py tests/test_studio_export_api.py

Compile changed Python; native diff --check. Preserve tests/actual exits,
no count target. Verify the actual feedback positive, fragmented evidence,
ambiguous repeats, wrong association, absence conflict, weak acoustic,
music/singing, no caption, worker/ledger identity, selective MT cache,
one-round and no-admission pipeline cases and offline rerender. If a
semantic regression fails, return exact minimal reproduction and continue
unaffected diagnostics. Do not change behavior or tests to get green.
Only canonical safe whitespace/format/import static repair if needed;
inspect complete diff and run invalidated gates, at most one non-force
mechanical commit against exact current branch only if authorized by
live guard. Re-admit exact new SHA; stale evidence cannot be promoted.
No production config change, new downloads, host-global upgrades,
unrelated GPU service eviction, changes to /workspace/pyannote or its
venv, or checkpoint alteration.

## 3. Freeze the current evaluation inputs; requalify current vision runtime

Authenticate actual AWE and HOB media/stream/native ledgers, baseline
completed selected English, canonical source, matching presentation
observations, prior source-recovery job root including
source-recovery/speech-activity.raw.json and exact original run
inputs.json at source-recovery/<binding_sha256[:32]>/inputs.json.
The source ledger's binding_sha256 must equal canonical digest of that
marker; its activity_identity binds normalized detector observations,
source_identity binds native recording, and resources.source_challenger
binds independent worker. Reuse authenticated main recovery artifacts,
not rejected Slice 2 lexical selection. HOB 425 selected rows with 422
native events is valid only with authenticated three prior recovery
decisions; validate interpreted projection and native rows separately.
Do not feed interpreted translated contract into native ASR input.

Bounded search for original #36 archive SHA-256
29190776f0ab63fc03f6fe8b88a4f5c55e809d520dd2cbbcb2798557c5a56a31.
If absent, record historical schedule replay unavailable and preserve
Slice 2 authenticated main schedule evidence; unchanged scheduler blob
and current receipt replay suffice for this slice's scheduler invariance.
Do not recreate a full historical corpus. If necessary, reconstruct a
current canonical main-equivalent source using retained native input and
normal recovery once with exact receipts; no new full-recording ASR.
If matching independent worker identity has materially changed, re-admit
current resources and regenerate only required current recovery artifacts;
do not forge binding metadata. Keep old job dirs read-only.

Freeze roughly 14–20 connected groups total across both development
recordings, including directive/address/title/rank, previous evidence
routing failures, affirmative/negative and role/terminology controls
(#38 observations only), correct preserved lines, ambiguous/adjacent/
promotional/absent caption cases, overlap/singing and several reserved
groups selected before results. Include the two suspected coverage-gap
intervals as unresolved coverage controls, not forced lexical targets or
obligatory admissions. Reuse independent 24s audio-only EP166 control
from Slice 2 (media SHA-256
211ad8bbb9ffbe0cd7d2adf4641595f0c1d5e9b35961f01925707194a764446e,
native recording SHA-256
4b8ae6c285095428dc9c7bbbaca257a06421544a0d8af480a2d4d7a5f6ed46cf)
if actual files authenticate; this is independent recording, not
globally unexposed. A current native captionless/non-Mandarin control
is desirable if already available, not a separate acquisition campaign.
If 24s control lacks completed review contract, use ordinary CLI on
both arms with retained native contract as section 5 control. No destination
subtitles or private oracle in runtime prompts, source correction, or
evaluation selection after candidate results. Human observed literal,
acoustic evidence, model hypotheses and inferred meaning separate.

Important runtime issue: NInfer executable changed after Slice 2's
matched vision arms. Resolve actual owned service executable identity
(content SHA-256, version, process invocation, configured model and
resource, nonsecret config hashes) before and after current arms. Do not
reuse historical review/vision checkpoints to establish current-executable
acquisition. Fresh private outputs for matched review; only exact
same-runtime interrupted continuation. Requalify with a compact equal
frame budget caption diagnostic (e.g. two exposed informative occurrences
and two correct/absent controls total), using existing
scripts/evaluate_lexical_recovery.py captions from candidate path under
each arm root. Freeze selection JSON with recording/media digests and
occurrence_ids, same actual visual resource/frame/thinking settings.
Run using:

    PYTHONPATH=src:. "$PY" "$CAND/scripts/evaluate_lexical_recovery.py" captions --source-root "$ARM_ROOT" --expected-commit "$ARM_SHA" --recording "$REC" --recording-sha256 "$REC_SHA" --media "$MEDIA" --model-resources "$RES" --selection "$SELECTION" --selection-sha256 "$SELECTION_SHA" --visual-max-frames 6 --visual-thinking-budget 1024 --output-dir "$CAPTION_OUT"

If actual fresh matched contextual arms already acquire sufficient
comparable same-reference frames, use that evidence rather than duplicate
diagnostic calls. Forced diagnostic caption observation is not production
nomination; no injection into production feedback. Distinguish visible
source fragments, requested seek not PTS, adjacent pickup, correct
negative and uncertain frames. If executable changes during paired
comparison, invalidate affected pair and repeat bounded pair once if
safe; otherwise PARTIAL. Preserve actual identity and timing. Do not
install old or new executable for this test.

## 4. Matched contextual review and source feedback

Use the candidate's staged evaluate_semantic_review.py for both arm roots;
baseline code imported from BASE, candidate from CAND. Freeze each plan
once with identical source-bound selected rows, same connected groups,
presentation, current common review settings and target inventory. Example:

    PYTHONPATH=src:. "$PY" "$CAND/scripts/evaluate_semantic_review.py" freeze --baseline "$TRANSLATED" --baseline-sha256 "$TRANSLATED_SHA" --media-sha256 "$MEDIA_SHA" --presentation "$PRESENTATION" --plan "$PLAN" --context-max-bytes 160000 --evidence-budget 3 --visual-max-frames 6 --visual-thinking-budget 1024 --explicit-only --include "$ID1" --include "$ID2" --reserved-window "$LO" "$HI"

Use actual admitted matching configuration, all frozen include/window
arguments, exact glossary if applicable. Preserve plan hash. Run baseline
from BASE with:

    PYTHONPATH=src:. "$PY" "$CAND/scripts/evaluate_semantic_review.py" run --baseline "$TRANSLATED" --presentation "$PRESENTATION" --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --media "$MEDIA" --source-root "$BASE" --expected-commit bf6180707395de36aeaa921c86c1c9900911e257 --model-resources "$RES" --output-dir "$BASE_OUT" --policy matched-baseline

Candidate from CAND:

    PYTHONPATH=src:. "$PY" "$CAND/scripts/evaluate_semantic_review.py" run --baseline "$TRANSLATED" --presentation "$PRESENTATION" --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --media "$MEDIA" --source-root "$CAND" --expected-commit <CANDIDATE_SHA> --model-resources "$RES" --output-dir "$CAND_OUT" --policy candidate --feedback-canonical "$CANONICAL" --feedback-canonical-sha256 "$CANONICAL_SHA" --feedback-recovery-dir "$RECOVERY_JOB"

Optionally add --feedback-mt-checkpoint "$MT_CHECKPOINT"
--feedback-mt-checkpoint-sha256 "$MT_CHECKPOINT_SHA" using exact original
compatible Riva cache; staged driver copies it into private candidate
output, never edits original. Use actual --glossary / --review-resource /
--visual-resource / --asr-resource if needed. Do not handcraft corrections,
forced production nominations, or modify driver/thresholds. Candidate
driver performs actual selective initial review, calls production
recover_feedback with those receipts only, and if it admits a change
invokes dedicated Riva using clean corrected canonical source and actual
same resource/config, then final selective contextual review with expanded
connected members. The driver is diagnostic, not a full public workflow;
unselected English is not a final episode result. Record changed primary
MT, connected retirement, context identity and all receipts/abstentions.
If initial review incomplete, don't count a missing feedback-result as no
nomination; distinguish errors/deferred outcomes, exact reason and
resume supported same arm. If both arms have zero semantic benefit and
no meaningful production nomination, report negative evidence rather than
run more ad hoc combinations. Reuse actual matched results.

Account per group: existing review evidence request and reference,
observed/failed/deferred; useful literal alternatives acquired; unique
localized alignment vs ambiguous or unassociated; selected/deferred
feedback crops and audio duration, independent segments incl weak or
conflicting, admitted localized edits and preserved native text,
actual selected English, source-grounded improvement/equivalence/
regression/unresolved, true coverage vs unverified gaps, false admissions,
unwanted neighboring/role changes. Include every admitted edit and
every meaningful control, not only successful examples. Inspect decisive
bounded audio/source-language frames independently where feasible; if
no listening authority, say so and don't infer speech truth from model
agreement. For missed directive record actual reason: review request
not issued, observation absent, association/lexical alignment fail,
speech/overlap gate, budget deferred, independent disagreement or
no downstream gain. Distinguish exact caption acquisition improvement
from correction of canonical spoken source. No requirement to force
particular spelling or repair suspected historical gaps.

Record actual complete provider/worker request counts, compute vs cache,
crop duration, model identity, provider time and GPU/lifecycle.
The added independent CPU budget is bounded and separate from unchanged
12-window/180s original schedule; count both, do not portray extra
calls as free. Final review reuses no stale source-dependent context;
record actual extra review round cost where invoked. Re-run original
schedule from same detector receipts using existing schedule command if
available; baseline scheduler source blob and unchanged selected source
for non-feedback arm are stronger than re-running whole rejected
campaigns. No duplicate full recording source inference unless needed
to admit actual inputs.

## 5. Ordinary workflow, continuation and cleanup

Always exercise short actual native audio-only control using normal
public CLI both arms if not already qualified with current version.
Candidate ordinary review-enabled public workflow is required for positive
promotion. Prefer an authenticated bounded source-only clip that contains
actual relevant nomination; use existing 81s fixture if appropriate.
If matched selective evaluation admits useful changes but no bounded
fixture carries one, use one promising retained native full recording
in ordinary candidate CLI, baseline completed artifact or one matched
baseline run only where needed. This is an authorized completion path,
not a demand for every episode to be re-reviewed. If feedback negative,
run bounded no-admission/primary-only control and avoid a full review
campaign solely to demonstrate a rejected path.

From actual arm root:
    PYTHONPATH=src:. "$PY" -m nvidia_transcribe.cli generate-subtitles "$MEDIA" --recording-contract "$REC" --output-dir "$PUBLIC_OUT" --model-resources "$RES" --source-quality auto --source-language "$LANG" --target-language en --translator riva --translation-review balanced --review-evidence auto --formats srt,ass --audio-stream "$STREAM"

Use actual matching CLI/glossary config. Original native contract only.
Run with existing owned service lifecycle, not manually start/stop
unrelated services. For primary-only verify review off/evidence off
and no feedback; existing source recovery remains. Compatible replay
on one candidate actual output using same input/settings; demonstrate
actual inference/request cache dispositions and no repeated extra feedback
after final selection beyond one per invocation. A changed-source result
must have exact original native ledger, localized admission evidence,
new selected source fed to real Riva, changed source/context keys,
appropriate connected allocation retirement, new review context, correct
speaker/timing and SRT/ASS lineage. Verify final post-feedback review
not provisional English. Report live positive if any, otherwise explicit
unqualified. Offline rerender without models using full admitted artifact
set: translated.contract.json AND authenticated presentation.observations.json
for automatic ASS placement, same config and output settings. Prove
byte-identical exports where applicable, no model calls. Studio CPU tests
required; isolated candidate Studio public smoke optional if private
roots/port and owner service untouched. No deployment/restart of live
Studio. Verify owner checkout, jobs, configuration, owned service status,
actual processes, cooperative lock, GPU pre/post. If an interruption
occurs, use persistent controller with exact argv/cwd/log/exit or
same-arm resume; no duplicate untracked process. Ordinary host fixes
authorized: path/config selection, import bindings, safe scratch,
managed service admission, transient retry, receipt reuse, selecting
bounded independent source-only controls, command-shape and archive
sanitation. No substantive code/threshold/test/acceptance modifications.
Continue unaffected work after a genuine blocker.

## 6. Terminal disposition and evidence

Report independently: caption sampling retention; contextual nomination;
localized independent admission; cost/quality; downstream behavior;
independent control. PASS_EVALUATION requires deterministic exact-head
gates, actual useful improvement on meaningful positives and controls,
no unsupported source admission or material regression, proportionate
cost and ordinary workflow qualification. CANDIDATE_NOT_PROMISING for
completed negative result; PARTIAL for material missing evidence,
BLOCKED for inability to safely execute required verification; STALE
for changed identity. Component recommendation promote/reject/inconclusive.
A positive experiment does not authorize PR, deployment or closure.
If caption acquisition independently works but feedback does not, say
so; do not automatically tune or redesign. Central decides retention.

Package a single private tar.gz in
$OWNER/outputs/handbacks/issue37-slice3-<UTC-run-id>.tar.gz.
No public GitHub evidence publication (repo public). Attach actual
private archive through operator; local path is not a download URL.
Regular relative members, manifest and SHA256SUMS, verified payload
bytes/digests/membership, archive SHA-256/size/member count. Exclude
secrets, credentials, private absolute paths, full original media,
parent PCM, models, private full configuration, huge logs/caches.
Bounded decisive source-only audio/frames and excerpts where useful;
retain native raw logs on host with digests, sanitized actual errors in
archive. No deletion of original assets or unrelated scratch. Include:

- identity.json, delta.txt, unchanged-inputs.json: exact refs, trees, blob
  proofs, worktree state, runtime executable/model/config hash identities.
- verify.json and test-logs/: exact command shapes, imports, exit codes,
  selection, compilation, failures and reproductions.
- inventory.json, plans/, schedule.json: native/selected/media/resource
  identity, original archive availability, frozen groups/partitions,
  unchanged scheduler proof, gap uncertainty and controls.
- caption-comparison.json, paired-cases.json, receipts/, bounded frames:
  actual current-runtime matched acquisition, review requests/receipts,
  localized plan/independent observations/worker provenance, all
  admissions/abstentions, initial vs final MT/review and case judgments.
- metrics.json, controls.json: matched and continuation costs, original
  and feedback acquisition budgets, actual model calls, controls, actual
  improvements/regressions and independent component recommendations.
- smoke.json, downstream/: ordinary CLI results, lineage, public workflow
  and candidate positive or explicit omission, resume, full ASS artifact
  rerender, owner Studio checks.
- cleanup.json, report.md, friction.yaml, manifest.json, SHA256SUMS:
  service/process/lock/owner/config evidence, limitations, disposition
  and canonical command friction. GitHub evidence root/commit=none.

Canonical friction format (for no material events):
    COMMAND_SHAPE_FRICTION:
      encountered: "no"
      events: []
      omitted_sensitive_values: "no"
    COMMANDS_MATCH_HANDOFF: "yes"

For material events:
    COMMAND_SHAPE_FRICTION:
      encountered: "yes"
      events:
        - scenario: "<scenario>"
          requested_shape: "<submitted command>"
          effective_shape: "<actual|same-as-requested|none|unknown>"
          rewrite_provenance: "<none|rtk_opencode_hook|other_harness_hook|unknown>"
          event_kind: "<pre_execution_rejection|execution_failure|successful_recovery|interface_discovery|guard_annotation|harness_rewrite>"
          execution_effect: "<not_executed|executed_succeeded|executed_failed|recovered_after_retry|unknown>"
          correction_or_annotation: "<specific cause/evidence/outcome>"
          replacement_shape: "<working replacement|none>"
          recipe_reference: "<recipe|none>"
          resource_reference: "<resource|none>"
          contract_conflict: "<yes|no|uncertain>"
          durable_gap_candidate: "<yes|no>"
      omitted_sensitive_values: "<yes|no>"
    COMMANDS_MATCH_HANDOFF: "<yes|no>"

Preserve native exits and relevant evidence digests. Do not invent
failure cause, local tool state or audio truth. Return terminal handback
with tested and final remote SHA/tree, exact artifact digest and delivery
status, all blockers and decisions. Stop for Central independent
adjudication; no new implementation/PR/merge/deploy/closure.

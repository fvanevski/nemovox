# Issue #37 Slice 4 — final consolidation and bounded acceptance

This is the final consolidation slice, not a fourth exploratory mechanism.
Central has restored all substantive source recovery, translation, review
and pipeline code to main except the demonstrated caption sampling/provider
identity change. Central also restored baseline connected-unit tests,
removed the feedback driver options and added current policy regressions.
The remaining five exact deletions are a predetermined Central implementation
inventory, not local design or semantic remediation. The connected exact-head
content commit tool cannot delete files. Apply the specified removals once
with native Git on an isolated worktree and qualify the resulting exact head.
The public branch will contain only the current intervention and useful
diagnostic tools; earlier experiments remain in immutable Git history.

## 1. Authority, scope and explicit stop

Repo fvanevski/nemovox; issue #37, parent #36. Owner workspace
/workspace/nvidia-transcribe. Main control:
bf6180707395de36aeaa921c86c1c9900911e257, tree bf0b73477b734cbd88ce7acf87db663141e0e2b4.
Starting candidate SHA/tree and this handoff blob come from kickoff.
Read AGENTS.md and repository lifecycle instructions.

LOCAL_AGENT_PRIMARY=build
LOCAL_HOST_VALIDATION=required
PREDETERMINED_IMPLEMENTATION=allowed_exact_deletions_only
MECHANICAL_REMEDIATION=allowed
SEMANTIC_REMEDIATION=forbidden
REMOTE_UPDATE=allowed_exact_consolidation_commit
PR_CREATION=forbidden
MERGE=forbidden
DEPLOYMENT=forbidden
ISSUE_CLOSURE=forbidden

Central owns design and selection of removals. Local Build executes that
exact inventory, ordinary host qualification and optional safe static
fixes. No further lexical feedback, ranking, model changes, prompt design,
threshold tuning, separate acquisition campaign, #38/#39 implementation,
test weakening, or source rewrite. Do not repair or complete interrupted
Slice 3 feedback. The valid current source-admission operations remain
untouched. No full-recording inference unless the user separately approves
a genuinely necessary exception; this final slice is bounded.

## 2. Materialize exact revisions and apply the Central deletion inventory

Use actual live harness permissions. Previous PreToolUse requires RTK even
for reads: use rtk proxy for unfiltered exact Git, checksums, command exits,
full diffs and errors, RTK summaries only where lossless for the task.
Serena for targeted semantic navigation/diagnostics; Probe supplemental;
OpenViking only bounded durable context, not mutable source/runtime or raw
private evidence. Do not work around a live denial or assume legacy V1
guard interfaces. Native Git and authenticated remote refs are authoritative.

From owner workspace separately execute:

    rtk proxy git remote get-url origin
    rtk proxy git ls-remote origin refs/heads/main refs/heads/issue/37
    rtk proxy git fetch --no-tags --refmap= origin refs/heads/issue/37
    rtk proxy git rev-parse FETCH_HEAD
    rtk proxy git cat-file -t <START_SHA>
    rtk proxy git rev-parse <START_SHA>^{tree}
    rtk proxy git rev-parse <START_SHA>:docs/source-reconstruction/ISSUE_37_SLICE_4_HANDOFF.md
    rtk proxy git show <START_SHA>:docs/source-reconstruction/ISSUE_37_SLICE_4_HANDOFF.md
    rtk proxy git fetch --no-tags --refmap= origin refs/heads/main
    rtk proxy git rev-parse FETCH_HEAD

Match kickoff; stale -> STALE. Do not switch/reset/pull/clean/stash the
owner checkout. New ignored scratch, never preemptively delete:

    OWNER=/workspace/nvidia-transcribe
    ROOT=$(mktemp -d "$OWNER/outputs/issue37-slice4.XXXXXXXX")
    BASE="$ROOT/base"
    CAND="$ROOT/candidate"
    PY="$OWNER/.venv/bin/python"
    STUDIO_PY="$OWNER/.venv-studio/bin/python"
    rtk proxy git worktree add --detach "$BASE" bf6180707395de36aeaa921c86c1c9900911e257
    rtk proxy git worktree add --detach "$CAND" <START_SHA>
    rtk proxy git -C "$CAND" status --porcelain
    rtk proxy git -C "$CAND" diff --name-status bf6180707395de36aeaa921c86c1c9900911e257 HEAD

Resolve actual interpreter paths; use same shell or literal resolved paths
for variables, rtk proxy mktemp if required. Verify clean exact worktrees.
Authenticate the following five entries with
git -C "$CAND" ls-tree HEAD -- <all five paths>, mode 100644 blob and
the exact SHA for each. No other deletions permitted.

    a3873a3f3c84a439f0539c9062f60c5efcc70069  src/nvidia_transcribe/source_feedback.py
    d553dfa210a2c32630a5f9f0b1847ac8f1743a0e  tests/test_source_feedback.py
    fdf4312f1d7fcce46ad4559fae91f1a73aaf8f7e  docs/source-reconstruction/ISSUE_37_SLICE_1_HANDOFF.md
    aa34010a1727004f9d14373c0f14c7b549f45546  docs/source-reconstruction/ISSUE_37_SLICE_2_HANDOFF.md
    c48fcaa6a5a7c40eecc7bfb7da5aa0b72f89cef6  docs/source-reconstruction/ISSUE_37_SLICE_3_HANDOFF.md

Rationale: source_feedback.py is the rejected optional feedback implementation;
its sole experiment test module has no successor behavior to certify. Its
runtime consumers (subtitle_pipeline.py, source_recovery_runtime.py) are
restored to baseline; its evaluator and MT test consumers have been removed
or restored. Previous three handoff documents contain superseded execution
instructions and are not active product docs. Historical commit identities
and private evidence are retained, not rewritten. Verify references,
including dynamic imports/entrypoints, scripts, tests, docs, and any actual
remaining consumer of these paths; current handoff references and historical
record are not runtime consumers. Stop on an unexpected surviving active
consumer, not on a historical reference. No speculative extra removal.
Inspect complete staged diff and baseline compare. From CAND:

    rtk proxy git rm -- src/nvidia_transcribe/source_feedback.py tests/test_source_feedback.py docs/source-reconstruction/ISSUE_37_SLICE_1_HANDOFF.md docs/source-reconstruction/ISSUE_37_SLICE_2_HANDOFF.md docs/source-reconstruction/ISSUE_37_SLICE_3_HANDOFF.md
    rtk proxy git diff --cached --name-status
    rtk proxy git diff --cached --check
    rtk proxy git write-tree

Record predicted tree before commit; staged diff must be exactly these
five D entries. The expected final main-to-candidate file inventory is
exactly seven paths:

    docs/source-reconstruction/ISSUE_37_SLICE_4_HANDOFF.md
    docs/source-reconstruction/SOURCE_RECOVERY.md
    scripts/evaluate_lexical_recovery.py
    scripts/evaluate_semantic_review.py
    src/nvidia_transcribe/review_evidence.py
    tests/test_recording_review.py
    tests/test_semantic_evaluation.py

Verify source recovery scheduler, runtime, source assessment, native ASR,
primary MT, contextual reviewer, review execution, connected units,
presentation, subtitle pipeline, CLI/Studio and renderer unchanged from
main. In particular source_recovery_runtime.py blob
09b5e1236ee6132d24dadbf1ef1fcea7a9686d74, subtitle_pipeline.py blob
7d776b2263661d26bea48b1e63bfd533d8e3b97b, review_evidence.py retained
Slice 2/3 blob 08c3879036c6c75be518eef66de55349264d702b.
Inspect exact delta, not merely counts; no active feedback calls, lexical
scheduler, extra review loop or old driver flags. Confirm tracked
production delta only review_evidence.py. Other focus geometry unchanged.

Commit once from isolated CAND with message
"Issue #37: remove superseded source feedback experiments".
If live guard requires specific Build publication children, follow its
actual applicable Fresh-review/Verify route; no unauthorized bypass.
Bind local exact parent/tree/HEAD and clean state. Run deterministic gates
on that commit. Optional static remediation only canonical safe
formatter/import order/whitespace preserving semantics; complete diff
audit, rerun invalidated gates, publish only final exact tested commit
with full lineage. No new semantic repair or changed assertion. If such
repair genuinely necessary, provide exact diagnostics and continue
unaffected qualification; don't weaken tests. One non-force remote push
to existing branch after deterministic/guard gates and fresh exact
remote main/start branch check:

    rtk proxy git ls-remote origin refs/heads/main refs/heads/issue/37
    rtk proxy git push origin HEAD:refs/heads/issue/37
    rtk proxy git ls-remote origin refs/heads/main refs/heads/issue/37

Expected old head must match kickoff; any changed head/nonfastforward
returns STALE; ambiguous failure requires readback, not blind retry.
No force, branch deletion, owner checkout change, PR or merge. Verify
new remote equals tested clean HEAD and exact tree/parent ancestry. If
publication unavailable, return local exact commit/tree/patch and reason,
not a fabricated remote PASS. This explicit five-file removal is
predetermined implementation, not the mechanical-remediation exception.

## 3. Exact-head deterministic Verify

Actual candidate root/interpreter with PYTHONPATH=src:. for both package
and scripts; verify imports point to CAND, not owner. Check trusted
Actions evidence if configured, otherwise (none found in prior campaign):

    rtk proxy env PYTHONPATH=src:. "$PY" -m pytest -m "not gpu" tests/test_recording_review.py tests/test_semantic_evaluation.py tests/test_connected_units.py tests/test_source_recovery.py tests/test_source_recovery_evaluation.py tests/test_translation.py tests/test_offline_rerender.py
    rtk proxy env PYTHONPATH=src:. "$PY" -m pytest -m "not gpu" --ignore=tests/test_studio_api.py --ignore=tests/test_studio_export_api.py
    rtk proxy env PYTHONPATH=src:. "$STUDIO_PY" -m pytest -m "not gpu" tests/test_studio_api.py tests/test_studio_export_api.py
    rtk proxy env PYTHONPATH=src:. "$PY" -m py_compile src/nvidia_transcribe/review_evidence.py scripts/evaluate_semantic_review.py scripts/evaluate_lexical_recovery.py tests/test_recording_review.py tests/test_semantic_evaluation.py
    rtk proxy git diff --check bf6180707395de36aeaa921c86c1c9900911e257 HEAD

Do not target previous test counts; removed experiment tests are no
longer valid product requirements. New tests specifically exercise
3..8 frame budgets, recording boundary clipping, v4->v5 identity miss,
v5->v5 compatible zero-inference replay, and source/MT preservation.
Existing evidence association, budget, retry, absence, conflict, no-video,
renderer, interpretation, connected ownership and interpreted native
count admission coverage remains. Report actual tests/exits and no
resource use during CPU suite. If test fails, report actual traceback,
not a permissive policy change.

## 4. Reuse evidence by explicit criterion, not by head relabeling

Authenticate retained archives and receipts if accessible:

* Slice 1 archive SHA256 83ecea77dc2c2701b782b488064571cc3557f8fb9f1d950ce97a4a7418f00fc8.
* Slice 2 SHA256 944ce8feee2444cfc993506bb2ef391b0b7d706f3d35ab1af7980059697dcdee.
* Slice 3 SHA256 ebb412970c243ad730b720724545d8c27d8dd9408e952fcba70c087427cc7159.
* #36 SHA256 29190776f0ab63fc03f6fe8b88a4f5c55e809d520dd2cbbcb2798557c5a56a31.

Slice 2 matched caption sampling, Slice 3 current-runtime AWE initial
contextual review, prior schedule replay and source preservation are
evidence for retained mechanisms when exact code, settings, media,
resources and relevant upstream identities are equivalent. Do not claim
the old entire integrated candidate passed or rebind old execution to
new HEAD. Source/recovery code restored to main, original 12-window/
180-second controls unchanged; #36 archive authenticated in Slice 3,
both historical gaps unresolved, no new recovery experiment or repeat
full-episode schedule/crop inference. Use previous schedule receipts
and exact unchanged blobs; if missing, cheap replay on authenticated
retained detector receipts only. Distinguish actual prior timing and
current timing.

Check NInfer owned executable SHA256/build ID/actual invocation, configured
model file identity, unit and configuration before/after. Prior Slice 3
binary SHA256 3ab032ff5881091634f234f2400ed95708410d06484ebf67984693f63ad2b4ce.
No --version interface on prior executable; use hash/readelf -n and
actual /proc identity instead. Do not install/restore another binary.
If same current runtime and model/resources/inputs, retain relevant
prior caption comparison; if changed, requalify bounded matched
positive and negative caption sampling on current actual runtime (see
section 5). No reuse of stale model receipts as new observations.

Worker identity preflight: Slice 3 found isolated source imports changed
discoverability of the existing nvidia-transcribe distribution metadata.
Use PYTHONPATH=src:. first, verify actual worker/adapter and package
identity; if exact package inventory differs solely because owner
distribution metadata is missing, create a private metadata-only search
directory from the existing verified installed distribution metadata
(.dist-info or equivalent), no .py source, no editable .pth or path hook,
and append to PYTHONPATH=src:.:<metadata-only-dir>. Verify code imports
still resolve to respective detached arm, compare full worker identities
and report original/corrected hashes, not a changed validation contract.
Do not edit installed packages, symlink owner source or fake package
metadata. If actual model/worker/dependency identity changed, use fresh
bounded recovery instead of falsifying compatibility. No modification of
/workspace/pyannote, weights, private config, live Studio or external
GPU services. Use managed resource lifecycle and normal native receipts.

## 5. Small final matched empirical delta

Freeze a compact private evaluation inventory before new inference.
Use admitted AWE and HOB retained source and prior #36/Slice 2/3 evidence.
Relevant unresolved case: AWE 199 lost explicit named political entity
and open declaration in Slice 3 initial review after a different
modality choice; unchanged review source means stochastic routing
cannot be attributed solely to caption sampling. Do not ignore this
material regression or automatically label it deterministic.
Use the demonstrated directive positive, faction/routing regression,
address or adjacent-caption control, and 1–3 ordinary/negative HOB
or reserved groups; roughly 4–6 complete connected groups total across
both recordings (expand modestly only for actual complete connected
allocations). Reuse frozen actual native/selected ledgers and matching
presentation. A prior selected group within exposed recording is not
a new independent recording. No destination subtitle/reference input.
Do not run the stopped Slice 3 plan, do not repeat 17 groups by default.

Where prior matched acquisition evidence is equivalent, use it for
caption geometry/utility rather than repeat diagnostic. If runtime differs
or specific controls are missing, run compact same-reference caption
diagnostics on actual baseline and candidate with same resource, 6 frames,
1024 thinking budget and frozen selection JSON containing exact
recording_sha256, media_sha256, occurrence_ids. Use actual native contract
and authenticated stream. From each arm root:

    rtk proxy env PYTHONPATH=src:. "$PY" "$CAND/scripts/evaluate_lexical_recovery.py" captions --source-root "$ARM_ROOT" --expected-commit "$ARM_SHA" --recording "$REC" --recording-sha256 "$REC_SHA" --media "$MEDIA" --model-resources "$RES" --selection "$SELECTION" --selection-sha256 "$SELECTION_SHA" --visual-max-frames 6 --visual-thinking-budget 1024 --output-dir "$CAPTION_OUT"

Inspect literal target/adjacent/absent/delayed/unrelated frames and receipt
association, not frame count alone. Requested seeks are not measured PTS.
No forced observation injected into production review. Capture bounded
decisive frames only where needed. No new source-acoustic challenge
campaign, no claim spoken truth from caption alone.

Run matched selective ordinary review for the compact frozen groups where
meaning-level evidence needs requalification, particularly directive and
faction/role risk plus correct and HOB controls. Do not compare new
candidate to an old baseline with different target/context selection.
Use retained equivalent arm only when exact plan, provider/runtime,
source/primary MT, complete selection and review configuration match.
Otherwise fresh matched short arms, candidate driver path in BOTH roots:

    rtk proxy env PYTHONPATH=src:. "$PY" "$CAND/scripts/evaluate_semantic_review.py" freeze --baseline "$TRANSLATED" --baseline-sha256 "$TRANSLATED_SHA" --media-sha256 "$MEDIA_SHA" --presentation "$PRESENTATION" --plan "$PLAN" --context-max-bytes 160000 --evidence-budget 3 --visual-max-frames 6 --visual-thinking-budget 1024 --explicit-only --include "$ID1" --include "$ID2"

Use actual matching settings and all selected include/reserved-window
arguments, no expected English in prompt. HOB selected count may exceed
native count if valid authenticated interpretation; use admit_baseline_contract
and reconstructed native ledger. Use same exact plan/hash in both arms:

    rtk proxy env PYTHONPATH=src:. "$PY" "$CAND/scripts/evaluate_semantic_review.py" run --baseline "$TRANSLATED" --presentation "$PRESENTATION" --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --media "$MEDIA" --source-root "$ARM_ROOT" --expected-commit "$ARM_SHA" --model-resources "$RES" --output-dir "$ARM_OUT" --policy "$ARM_POLICY"

ARM_POLICY=matched-baseline for main, candidate for consolidated head.
Actual --glossary and resource overrides when required. No --feedback-*
or --lexical-visual. Compare actual literal observations, source/MT
immutability, meaning-level better/equivalent/worse/unresolved, complete
connected allocations, actual review/vision calls/provider time, failures
and abstentions. Distinguish modality differences and stochastic
variation from sampling-specific errors. Report any material regression
rather than cherry-pick; one bounded retry only for genuine transient
failure or ambiguous pair (retain both, not best-of-N). If unrelated
semantic/routing regression remains, document for Central and #38; do
not change the reviewer in this slice. PASS requires meaningful
acquisition utility, no demonstrated material regression attributable
to changed acquisition, and no concealed observed English regression.
Central independently adjudicates mixed quality, not automatic promotion.

## 6. Exact-head public workflow and continuation

Use short current native media fixtures with known source-only inputs.
The Slice 3 inventory authenticated an 81.9-second video fixture
(media da83ca52041f4a31dc6fba5047d19152aae8eb5bfcfadde0f4a8e1e83f8a1edf,
native 985c9e217fa426bd08760bb68869f07d9330b9e23f842855694186ce59398b6a)
and a 24-second independent audio-only control (media
211ad8bbb9ffbe0cd7d2adf4641595f0c1d5e9b35961f01925707194a764446e,
native 4b8ae6c285095428dc9c7bbbaca257a06421544a0d8af480a2d4d7a5f6ed46cf,
10 native events). Use actual hashes, same streams/language, original
native contract not selected translated input. The audio control is
independent of AWE/HOB, not globally unexposed. An available already
authenticated non-Mandarin control can substitute/add only if comparably
bounded and relevant; no new corpus or downloads. If fixture absent,
choose another bounded admitted equivalent and record why. Authenticate
actual media/contract and source resources; no forced positive output.

Run one video candidate public balanced review with evidence auto;
qualify paired captionless public workflow baseline and candidate.
Use same original native recording input, config, primary/selected
source authority and isolated output roots. Reuse actual compatible
source-recovery and Riva receipts only from matching keys (copy,
do not mutate prior jobs). No full ASR rerun. A fresh bounded native
contract only if no authenticated fixture exists and feasible. Commands
from actual arm root, exact admitted resources/settings:

    rtk proxy env PYTHONPATH=src:. "$PY" -m nvidia_transcribe.cli generate-subtitles "$MEDIA" --recording-contract "$REC" --output-dir "$PUBLIC_OUT" --model-resources "$RES" --source-quality auto --source-language "$LANG" --target-language en --translator riva --translation-review balanced --review-evidence auto --formats srt,ass --audio-stream "$STREAM"

If metadata preflight needed, substitute the authenticated metadata-only
PYTHONPATH. Record actual --episode-stem, --glossary and layout/settings
if used. Exercise primary-only review off/evidence off once on bounded
candidate input (reuse matching acquisition and per-occurrence MT cache
where valid, distinct output/setting binding). No new review inference
expected on primary-only route. Ensure public ordinary path works with
no captions, no forced visual requests, source immutability, valid
native/selected lineage and normal SRT/ASS. Optional video acquisition
not necessarily nominated in the 81s fixture; actual matched evidence
from section 5 qualifies changed provider, do not expand indefinitely.
No requirement to regenerate HOB/AWE full recordings.

Repeat one completed candidate public invocation with same current
settings/checkpoints in its isolated job. Record actual compatible cache
hits, no new model inference for completed compatible work; if deferred
or retryable, distinguish legitimately resumed work and quantify it.
Use actual process trace (e.g. if installed strace -f -e trace=execve
with private log) and native request/worker receipts to distinguish
identity/decode/probe from actual model execution. No claims of zero work
from elapsed time. If first-run presentation caption receipts legitimately
change the review context key, record the actual miss, compare resulting
stable compatible input identity and exercise one bounded stable replay
if needed; don't falsify a same-binding hit. Existing compatible
continuation contract remains required. No live service restart to prove
a negative.

For offline rerender create separate private output directory and copy
authenticated translated.contract.json AND presentation.observations.json
when original used automatic ASS placement. Keep exact original
episode stem/layout/formats/target and other render settings. Verify
input hashes, then ordinary no-media CLI --re-render. Use the following
verification-only fail-closed launcher to prove no external subprocess
or network calls; it executes the real public CLI with the supplied argv,
does not synthesize success or replace any application behavior:

    rtk proxy env PYTHONPATH=src:. "$PY" -c 'import sys; from nvidia_transcribe.cli import main; exec("def deny(event, args):\n    if event in (\"subprocess.Popen\", \"os.system\", \"os.posix_spawn\", \"os.exec\", \"socket.connect\", \"socket.getaddrinfo\"):\n        raise RuntimeError(\"offline external operation forbidden: \" + event)"); sys.addaudithook(deny); raise SystemExit(main(sys.argv[1:]))' generate-subtitles --re-render --output-dir "$RERENDER_OUT" --model-resources "$RES" --source-language "$LANG" --target-language en --translator riva --translation-review balanced --formats srt,ass --episode-stem "$STEM"

Use actual original render flags. Audit launcher must refuse attempts,
not simulate valid receipts; if forbidden operation attempted, preserve
actual event/error, diagnose and return. If live harness rejects inline
code shape, write exactly that launcher as private scratch script with
same audit semantics and run via interpreter (no repo source edit).
Compare input unchanged hashes and byte-identical exports and semantic
cue lineage for fixed compatible input set. No blanket exact English
identity across stochastic arms, but selected source and dedicated MT
identity when settings/inputs match are invariants. Studio CPU checks
required; isolated candidate Studio smoke optional only if supported
with private roots/port and no live service alteration; live merged-main
activation remains separate. Clean up only owned temporary resources.
Check owner checkout, existing job receipts, config, same live Studio
invocation/health, GPU state, owned text service and cooperative lock.
No destructive cleanup of other assets.

## 7. Completion, autonomy and private evidence

Resolve routine host-only path/config/metadata binding, isolation,
compatible receipt reuse, bounded resource acquisition, transient retry,
command corrections and sanitation autonomously. Use prior observed
persistent controller pattern when needed (actual argv/cwd/native
exit/stdout/stderr; no duplicate untracked processes). Do not do new
substantive work in response to a failure. Continue unaffected gates
where safe and return minimal reproduction for Central. No incremental
sub-slice handback merely to seek approval for these bounded tasks.

RESULT=PASS_FOR_CENTRAL_REVIEW | CANDIDATE_NOT_PROMISING |
PARTIAL_QUALIFICATION | BLOCKED | STALE.
PASS requires published exact consolidated commit, all deterministic
gates, prior scope-equivalence proofs plus current bounded positive/
negative acquisition, source/MT/lineage preservation, completed public
review and independent audio-only control, primary-only path, compatible
continuation, offline rerender, proportionate actual cost and cleanup.
Observed stochastic/material semantic regression is explicitly reported
for Central disposition. No unsupported source changes or concealment
of residual uncertainty. No claim of resolved suspected gaps, perfect
lexical fidelity, or final roadmap completion. Do not tune endlessly.
No PR creation; Central independently reviews and opens the one issue
PR when qualified. Merge/deployment/closure are separate boundaries.

Return one private archive:
$OWNER/outputs/handbacks/issue37-slice4-<UTC-run-id>.tar.gz.
Regular safe relative paths, manifest/checksums, verify sizes/digests,
membership, byte count and archive SHA256. Public repo: no private
media, prompts, job data, path secrets or evidence publication; actual
archive via private operator attachment. Exclude full original media,
parent PCM, model weights, credentials, backup configs, huge logs/
caches; include bounded decisive source-only frames/excerpts if needed.
Private logs on host, sanitized errors and actual log digests in archive.
No need to rearchive all historical packets; reference original hash
and precise member/criterion evidence plus bounded derivative as needed.

Evidence matrix:
- identity.json, delta.txt, deletion-inventory.json, unchanged-inputs.json:
  starting/final refs/trees, five preimages, staged exact delete list,
  predicted/actual tree, parent and push/readback, complete net diff and
  unaffected blob comparisons, live resource/import identity.
- verify.json, test-logs/: exact final-head checks, commands/exits,
  test selection, compile, any failure or static remediation.
- prior-evidence.json, inventory.json, plans/, schedule.json:
  criterion-to-retained evidence map with original execution SHAs,
  hashes and actual source/runtime equivalence; historical gap residuals,
  frozen controls and selection, unchanged schedule proof.
- caption-comparison.json, paired-cases.json, receipts/, bounded frames:
  actual retained/current observations, source/MT immutability,
  association, literal vs inferred meaning, all observed regressions/
  abstentions including faction routing, actual resource/time costs.
- smoke.json, controls.json, metrics.json, downstream/:
  video public CLI, paired audio-only CLI, primary-only, compatible
  continuation, actual calls and cache results, offline audit guard
  and byte/lineage checks, Studio qualification and omissions.
- cleanup.json, report.md, friction.yaml, manifest.json, SHA256SUMS:
  cleanup evidence, component verdicts, residuals and limits.
  GitHub evidence root/commit=none; actual archive delivery status.

Canonical GHDEV friction (no material events):
    COMMAND_SHAPE_FRICTION:
      encountered: "no"
      events: []
      omitted_sensitive_values: "no"
    COMMANDS_MATCH_HANDOFF: "yes"

If material events:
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

Return one terminal handback, actual archive, exact tested and final
remote SHA/tree, verification, component recommendations, limitations and
mutation evidence. Stop for Central review, no PR/merge/deploy/closure.

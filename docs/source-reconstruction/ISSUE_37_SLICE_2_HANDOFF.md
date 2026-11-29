# Issue #37 Slice 2 — local qualification contract

Central authored the production changes, regressions and evaluation driver. This
is one bounded candidate campaign, not an authorization to redesign the
scheduler, thresholds, prompts, evidence admission, test policy or lifecycle.
The exact candidate commit/tree and this file's blob are supplied by the
operator kickoff; authenticate them before execution. This file is public and
contains no private media, captions, raw job data or host-specific credentials.

## Scope and authority

- Repository: fvanevski/nemovox; owner workspace /workspace/nvidia-transcribe.
- Control main: bf6180707395de36aeaa921c86c1c9900911e257.
- Rejected experiment: 662d843ccb35faa3d2c06fbbb64b5d50811b17dd; historical
  only, not a third arm. Slice 1 packet SHA-256
  83ecea77dc2c2701b782b488064571cc3557f8fb9f1d950ce97a4a7418f00fc8.
- Issue #37, parent #36; issue #38 owns downstream grammatical subject,
  participant roles and interpretation/terminology issues. Do not implement
  #38/#39 in this campaign. No new issue, PR, merge, deployment or closure.
- LOCAL_AGENT_PRIMARY=build; caller-owned implementation qualification,
  LOCAL_HOST_VALIDATION=required; MECHANICAL_REMEDIATION=allowed;
  REMOTE_UPDATE=allowed only for a genuinely necessary bounded mechanical
  static fix. Central owns all substantive edits, thresholds, evaluation
  design, admission semantics, evidence policy, and promotion decisions.
- Read AGENTS.md. Use Serena for targeted navigation and diagnostics before
  any edit; Probe only for additional coverage; RTK for routine output. Host
  hook previously required RTK; use unfiltered rtk proxy for native Git,
  exact hashes, full diffs, evidence and test failure outputs. Record actual
  requested/effective shapes and native exits. OpenViking for bounded durable
  context only, never authority for mutable state; never store private
  evidence/logs/credentials there. Native Git, exact authenticated GitHub
  refs, current code and host runtime are authorities.

## A. Admit exact revisions and safe workspace

From owner workspace verify origin and no interfering active job. Do not
switch/reset/pull/clean/stash or otherwise alter owner checkout. Use separate
serial commands, respecting live harness admission; if unfiltered native
commands are accepted, equivalent native commands are fine:

    rtk proxy git remote get-url origin
    rtk proxy git ls-remote origin refs/heads/main refs/heads/issue/37
    rtk proxy git fetch --no-tags --refmap= origin refs/heads/issue/37
    rtk proxy git rev-parse FETCH_HEAD
    rtk proxy git cat-file -t <CANDIDATE_SHA>
    rtk proxy git rev-parse <CANDIDATE_SHA>^{tree}
    rtk proxy git rev-parse <CANDIDATE_SHA>:docs/source-reconstruction/ISSUE_37_SLICE_2_HANDOFF.md
    rtk proxy git show <CANDIDATE_SHA>:docs/source-reconstruction/ISSUE_37_SLICE_2_HANDOFF.md
    rtk proxy git fetch --no-tags --refmap= origin refs/heads/main
    rtk proxy git rev-parse FETCH_HEAD

Compare exact remote refs, object and blob identities with kickoff.
Return STALE on mismatch; do not silently rebase or merge. Use a fresh
unique ignored outputs scratch directory, not pre-emptive deletion:

    OWNER=/workspace/nvidia-transcribe
    ROOT=$(mktemp -d "$OWNER/outputs/issue37-slice2.XXXXXXXX")
    BASE="$ROOT/base"
    CAND="$ROOT/candidate"
    PY="$OWNER/.venv/bin/python"
    STUDIO_PY="$OWNER/.venv-studio/bin/python"

Run shell variable setup and native git worktree commands in a shell that
preserves the variable bindings, or use the literal resolved paths.
If harness requires RTK for mktemp, use rtk proxy mktemp with same operands.
Record actual paths in private evidence, not the public repo.

    rtk proxy git worktree add --detach "$BASE" bf6180707395de36aeaa921c86c1c9900911e257
    rtk proxy git worktree add --detach "$CAND" <CANDIDATE_SHA>
    rtk proxy git -C "$BASE" rev-parse HEAD
    rtk proxy git -C "$CAND" rev-parse HEAD
    rtk proxy git -C "$CAND" status --porcelain
    rtk proxy git -C "$CAND" diff --check bf6180707395de36aeaa921c86c1c9900911e257 HEAD
    rtk proxy git -C "$CAND" diff --name-status bf6180707395de36aeaa921c86c1c9900911e257 HEAD

Establish actual dedicated Python and Studio Python; import checks from
each worktree with PYTHONPATH=src:. for nvidia_transcribe, scripts and
the exact changed modules. Use native code proof: translation_review.py
and review_execution.py must match main, as must primary MT and renderer.
No production config modification, no model download, no external GPU
service eviction, no changes to /workspace/pyannote or its venv, no
checkpoint modification, no unrelated host work. Use current installed
assets and managed service roles only. No embedded destination subtitles,
English reference, private oracle or episode-specific expected words in
runtime requests.

## B. Deterministic verification first

From candidate worktree, with verified source imports:

    PYTHONPATH=src:. "$PY" -m pytest -m "not gpu" tests/test_source_recovery.py tests/test_source_recovery_evaluation.py tests/test_source_assessment.py tests/test_moss_recording.py tests/test_recording_review.py tests/test_semantic_evaluation.py tests/test_connected_units.py tests/test_translation.py tests/test_offline_rerender.py
    PYTHONPATH=src:. "$PY" -m pytest -m "not gpu" --ignore=tests/test_studio_api.py --ignore=tests/test_studio_export_api.py
    PYTHONPATH=src:. "$STUDIO_PY" -m pytest -m "not gpu" tests/test_studio_api.py tests/test_studio_export_api.py

Compile changed Python files using admitted interpreter; verify import root
and git diff --check. Do not prescribe test count or weaken existing tests.
Check for any exact-head trusted Actions evidence before redundant identical
gates; absent equivalent verified evidence, perform these host gates.
Deterministic checks cover new scheduling budget/dedup, acoustic and visual
correspondence, positive and adverse controls, interpretation ledger replay,
tampered selected wording, interpreted/native count distinction, selected
source downstream, old MT cache invalidation, connected allocation retirement,
review invalidation and offline rerender. Report any actual failures,
including malformed receipt, import mismatch or test fixture failure. If
semantic failure, do not edit; return minimal reproduction and continue
unaffected read-only diagnostics. Ordinary format/whitespace fixes only if
canonical safe repository tools require them, inspect complete diff, rerun
all invalidated gates and publish at most one non-force mechanical commit
against exact expected issue ref if current live guard allows. Check remote
ref immediately before push, no force, no retry on ambiguous outcome. Re-admit
new head and rebind all evidence; otherwise keep tested original SHA. No
source logic, test semantic or acceptance threshold changes.

## C. Freeze input and controls before inference

Locate original #36 packet (SHA-256
29190776f0ab63fc03f6fe8b88a4f5c55e809d520dd2cbbcb2798557c5a56a31)
in bounded owner handback/staging paths and any operator-provided location.
Reuse prior Slice 1 admitted media identities, native recording ledgers,
case inventory and decisive bounded receipts. Require original native MOSS
recording.contract.json, not canonical or translated contract, for recovery.
Check media SHA-256, source-language, selected audio stream, decoded parent
PCM digest, native generation, existing local resource identities. For
historical interpreted translated jobs validate native ledger and selected
projection separately using staged admit_baseline_contract; do not bypass
native event-count validation. Investigate the former 425/422 mismatch by
checking actual selected lineage; classify invalid job versus valid
interpreted projection. If original packet is absent after bounded search,
record explicitly; use independently authenticated current cohort, not
invented historical schedule.

Freeze one compact inventory before new inference: AWE and HOB retained
recordings, known directive/address/rank/title and suspected-gap cases,
preserved/correct controls, overlap, music/lyric and unrelated/absent/delayed
caption controls. Include all actually changed/displaced scheduler windows
in later outcome accounting (not a post hoc oracle for acquisition).
Reserve several not-development-exposed windows; include a truly independent
native-MOSS captionless recording if available, or one bounded newly acquired
native control from existing approved source-only local media if necessary
and feasible. One short control is sufficient; do not launch a French
migration or recreate a full corpus. Record exact source hashes and reserved
partition before looking at candidate results. Distinguish same-recording
reserved windows from independent recordings. If not available, mark
generalization PARTIAL rather than fabricate a control. Explicitly record
source-language judgments, direct acoustic/visual support and model-only
hypotheses separately. No use of destination subtitles.

## D. Schedule replay and matched caption acquisition

Use the staged driver from candidate path on BOTH source worktrees, executed
from each arm root with PYTHONPATH=src:. and verified import identities.
Bind paths/hash variables to actual host files. For each recording,
REC is the original native contract and REC_SHA its SHA-256; MEDIA is the
exact authenticated original; RES is the actual admitted private model-resource
configuration. ARM_ROOT / ARM_SHA identify baseline or candidate.
ACTIVITY is the source-recovery/speech-activity.raw.json receipt; OVERLAP
is the associated run's overlap.json receipt. Hash both before comparison.

    PYTHONPATH=src:. "$PY" "$CAND/scripts/evaluate_lexical_recovery.py" schedule --source-root "$ARM_ROOT" --expected-commit "$ARM_SHA" --recording "$REC" --recording-sha256 "$REC_SHA" --activity "$ACTIVITY" --activity-sha256 "$ACTIVITY_SHA" --overlap "$OVERLAP" --overlap-sha256 "$OVERLAP_SHA" --output "$SCHEDULE_JSON"

Use SAME retained detector receipts in both arms. If absent, derive once
through normal baseline recovery (section E), then replay both on those
receipts. Do not manually rewrite detector artifacts. Compare selected and
deferred reason inventories, window IDs and sample offsets, actual duration,
added/displaced windows. Check original schedule against pinned #36 packet
if obtained; if it differs, report both with identities. Count changed-window
actual utility, not rank movements alone. The 12/180 limits and at most
three newly allocated lexical-specific windows are shared, not additive.

Independently assess caption sampling at matched 6 frames / 1024 thinking
budget (or exact recorded common qualified settings), 6–10 selected IDs
across both development positives and reserved/correct/absent controls;
up to 12 per recording if necessary, keep the comparison proportional.
Create selection JSON privately, before acquisition:
{"recording_sha256":REC_SHA,"media_sha256":MEDIA_SHA,"occurrence_ids":[...]}.
The selection is diagnostic, not a production nomination mechanism.
Both policies use same file/digest, same actual visual model/resource and
same media; no expected caption text in request. Run serially from each arm:

    PYTHONPATH=src:. "$PY" "$CAND/scripts/evaluate_lexical_recovery.py" captions --source-root "$ARM_ROOT" --expected-commit "$ARM_SHA" --recording "$REC" --recording-sha256 "$REC_SHA" --media "$MEDIA" --model-resources "$RES" --selection "$SELECTION" --selection-sha256 "$SELECTION_SHA" --visual-max-frames 6 --visual-thinking-budget 1024 --output-dir "$CAPTION_OUT"

Record frame SHA, actual requested seeks, visible literals, uncertainty,
false association, missing openings/endings, caption absence vs unknown,
resource/model request counts and provider time. Inspect decisive bounded
source-only frames independently from model claims. The known directive
opening is a diagnostic positive, not a requirement for canonical replacement.
Do not claim exact PTS from requested seeks. Compare acquired *distinct
informative* observations, not frame count or recognition agreement alone.

## E. Matched source recovery and downstream qualification

Run baseline and candidate once per authenticated AWE/HOB recording plus
bounded independent control if available. Use existing exact matching
checkpoint receipts by copying only necessary source-recovery artifacts
into private arm root; never mutate retained job dirs. Bind copy origin
and digests, no manufactured success or cache injection. Use a new arm
directory for each commit/recording, or exact same binding for interrupted
resume. Same role/model/language/stream/control settings. If cache status
differs report real compute cost separately from replay; do not assert
controlled latency. Baseline command from BASE, candidate command from CAND:

    PYTHONPATH=src:. "$PY" "$CAND/scripts/evaluate_lexical_recovery.py" run --source-root "$ARM_ROOT" --expected-commit "$ARM_SHA" --recording "$REC" --recording-sha256 "$REC_SHA" --media "$MEDIA" --model-resources "$RES" --output-dir "$ARM_OUT"

For candidate append --lexical-visual --visual-max-frames 6 --visual-thinking-budget 1024
when an admitted Messages-capable visual role is configured. Baseline has
no early vision. If unavailable, run acoustic candidate and mark optional
vision unqualified, not a production blocker by itself. Do not use
--lexical-visual on baseline. If long command session may terminate, use
harness-supported persistent/attached session or owned detached controller
with exact argv/cwd, real stdout/stderr/exit and bound marker. Resume same
arm on ordinary retryable interruption; don't create duplicate untracked
processes. Wait for real terminal receipt; record interrupted cost and
actual session lifecycle.

Compare every lexical alternative/decision (all, not just favorable),
new/retired insertions and timing changes, and meaningful displaced cases.
Read lexical_inputs audit, case receipts, source interpretation decision
list, scheduler and report. Evaluate alternate source wording against
independent audio and source-language visible evidence, not model
agreement alone. Report supported improvements, false replacements,
false insertions, correct-source preservation, actual recovered/missed
dialogue where independently supported, association errors, ambiguous
cases, abstentions, acquired/deferred reasons, model request counts,
provider/worker time, peak GPU where measured. Do not force gap or lexical
correction. No model-only "gold" reference. Report candidate nomination
coverage separately from conditional admission; forced caption diagnostic
must not be counted as production coverage. For cost, include pre-MT vision
and later ordinary review cost, do not hide extra calls.

For relevant positives and changed/displaced cases, run the normal public
CLI with retained original native contract, same resources and source
quality auto. Use an arm's existing output directory to reuse authenticated
recovery observations when bindings coincide. For acoustic-only full-episode
primary MT comparison, use review off and review-evidence off in both
arms; candidate recovery may legitimately differ from the vision-enabled
evaluation arm. Record distinct identities and do not call them identical
if actual selected source differs.

    PYTHONPATH=src:. "$PY" -m nvidia_transcribe.cli generate-subtitles "$MEDIA" --recording-contract "$REC" --output-dir "$PUBLIC_OUT" --model-resources "$RES" --source-quality auto --source-language "$LANG" --target-language en --translator riva --translation-review off --review-evidence off --formats srt,ass --audio-stream "$STREAM"

Use a separate bounded authenticated clip (prefer actual promising
changed-source case if available; otherwise the existing 81-second fixture)
with ordinary balanced review/evidence auto, Riva, SRT/ASS, same installed
roles and actual source audio selection. If the candidate shows no
incremental utility and no admitted changes requiring end-to-end evaluation,
do not spend GPU time on a full review smoke merely to qualify a rejected
mechanism. If lexical-vision actually admits a change, exercise the
ordinary review-enabled public route on a bounded case carrying that
operation if available; if not available, document unverified live
end-to-end vision admission. No hand-authored selected contract passed as
native. Compare raw native transcript, canonical, refined, primary MT,
selected English, renderer lineage, unchanged speaker/timing, correct
retirement of connected hypotheses and cache keys. One compatible same-arm
resume with authenticated checkpoints, offline rerender, no new inference
on rerender, demonstrate stale changed-source MT/review keys miss (CPU
regressions plus real receipt where feasible). Use repository-supported
no-model rerender checks and log process/worker calls; no fabricated
negative-execution proof. One short candidate public workflow is enough;
Studio CPU tests required, optional isolated candidate Studio public
smoke if it can use private roots/port without touching owner service.
No live deployment or Studio restart. Check service/process/lock/GPU
state and source/resource/config identities before/after.

## F. Disposition and local autonomy

Local agent can resolve ordinary host-only problems: actual private path
discovery, role/config selection already specified by owner, compatible
interpreter imports via explicit PYTHONPATH, controlled temporary scratch,
safe serial service acquisition via ModelLifecycle, transient retry,
compatible checkpoint reuse, bounded selection of independent source-only
control, ordinary command-shape repair and evidence sanitization. No
production edits except narrow mechanical static repair stated above.
Return concrete semantic failing invariant and minimal reproducer for
Central if needed; continue unaffected arm/CPU/read-only evidence. Do not
redesign code or relax tests to manufacture passing results. No siderail
campaign, model replacement, broad budget increase, threshold tuning, new
PR or ref rewrite. A component may be promising while another is not.
Report acquisition-only and admission-only dispositions separately; Central
will decide clean-forward retention, reject or adjust.

RESULT=PASS_EVALUATION only if deterministic gates and exact-head
evidence complete, matched arms and appropriate controls support useful
improvement, no unsupported admission/material regression, proportionate
cost. CANDIDATE_NOT_PROMISING if fully executed but observed negative
utility; PARTIAL when material input/qualification missing; BLOCKED when
required verification cannot safely execute; STALE on changed identity.
Use RECOMMENDATION=promote/reject/inconclusive per component, never claim
issue completion. A successful experiment is not promotion authorization.

## G. Private evidence and handback

Do not publish evidence to this public GitHub repo. Return an attached,
self-contained sanitized private tar.gz via operator (not a host-local path
presented as a downloadable URL). Place it under
$OWNER/outputs/handbacks/issue37-slice2-<UTC-run-id>.tar.gz; manifest and
SHA256SUMS, digest, size and member count, regular relative paths only,
no traversal/symlinks/duplicates. Exclude full original media, model
weights, parent PCM, credentials, private absolute paths, environment
secrets, full job caches or giant logs. Include bounded decisive source
excerpts/frames/audio only where necessary and privately appropriate.
Do not archive host-private backup configs. Retain raw private logs on
host with digest; sanitize packaged logs without hiding errors. Seal,
verify all payload sizes/digests/member inventory, archive SHA-256. If
operator attachment pending say so, not "published"; attach actual file
for Central independent review. Return RESULT, recommendations,
baseline/candidate/final remote exact SHA and tree, tested source
identities, mutation results (or none), summary metrics, blockers and
evidence matrix. Include:

- identity.json, delta.txt, unchanged-inputs.json — exact refs/trees,
  blob checks, clean worktrees, frozen source/resource and selection hashes.
- verify.json, test-logs/ — native commands, test selections/exits, compile,
  import/guard evidence, failures with reproduction.
- inventory.json, schedule.json, plans/ — authenticated cohort, original
  archive availability, reserved partitions, original/current schedule,
  selected/deferred/changed/displaced windows and costs.
- caption-comparison.json, paired-cases.json, receipts/, bounded frames —
  per-case baseline/candidate actual literal/acoustic support and judgments,
  all admissions, uncertainties and false/missed cases, actual visual seeks
  and provider receipts; no unsupported ground-truth claims.
- metrics.json, controls.json — per-arm worker/request/time/compute/cache
  dispositions, acoustic-only/vision-assisted, reserved and captionless
  coverage, cost vs gains and component-specific recommendation.
- smoke.json, downstream/ — public CLI/Studio actual outcomes, selected
  source/MT/render provenance, cache and offline rerender evidence or
  explicit reason/limit for omitted run.
- cleanup.json — owned services/lock and unchanged owner/Studio/config,
  no deletion of unrelated assets.
- report.md, friction.yaml, manifest.json, SHA256SUMS — durable evidence
  matrix and limits. Private archive SHA256, bytes, member count, delivery
  status; GitHub evidence root/commit=none.

Use the following canonical GHDEV command-friction schema. Record material
requested/effective deviations, pre-execution rejection, interface
discovery, guard annotation, failures and successful recovery. Preserve
native exit and output digest when relevant. For no material event:

    COMMAND_SHAPE_FRICTION:
      encountered: "no"
      events: []
      omitted_sensitive_values: "no"
    COMMANDS_MATCH_HANDOFF: "yes"

For encountered events instantiate:

    COMMAND_SHAPE_FRICTION:
      encountered: "yes"
      events:
        - scenario: "<scenario>"
          requested_shape: "<requested/submitted command>"
          effective_shape: "<actual effective command|same-as-requested|none|unknown>"
          rewrite_provenance: "<none|rtk_opencode_hook|other_harness_hook|unknown>"
          event_kind: "<pre_execution_rejection|execution_failure|successful_recovery|interface_discovery|guard_annotation|harness_rewrite>"
          execution_effect: "<not_executed|executed_succeeded|executed_failed|recovered_after_retry|unknown>"
          correction_or_annotation: "<specific evidence and outcome>"
          replacement_shape: "<working replacement|none>"
          recipe_reference: "<recipe|none>"
          resource_reference: "<resource|none>"
          contract_conflict: "<yes|no|uncertain>"
          durable_gap_candidate: "<yes|no>"
      omitted_sensitive_values: "<yes|no>"
    COMMANDS_MATCH_HANDOFF: "<yes|no>"

No mandatory deletion of scratch after handback; leave evidence available.
End with a precise handback and stop for Central disposition.

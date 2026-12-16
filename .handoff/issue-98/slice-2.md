# Issue 98 B3 candidate verification and bounded qualification

Authority: operator-authorized Central-authored source, not deployment. Read
AGENTS.md, this file, docs/issue-98-b3-qualification.md, scripts/qualify_issue98.py.
Ordinary Build-role equivalent; Antigravity, Codex CLI, Claude Code interchangeable.
Do not require a particular harness. Verify actual launch repo and tool permissions.
No semantic remediation or edits to candidate source, tests, validation contracts,
or thresholds. Mechanical host setup/command corrections allowed; stop at actual
source defect and return evidence; do not manufacture success. One evidence-only
branch commit authorized after actual remote exact-head recheck. No PR, merge,
deployment, service/config mutation outside repo-owned managed qualification
lifecycle, branch reset, external inference, new model, full-recording inference
or destructive action.

## T1 identity, Verify and execution admission

From launch /workspace/nvidia-transcribe (current owner checkout untouched):
  git remote get-url origin
  git fetch origin refs/heads/issue/98
  git rev-parse FETCH_HEAD
  git rev-parse FETCH_HEAD^{tree}
Compare full commit/tree against kickoff; check instructions blob via
  git rev-parse FETCH_HEAD:.handoff/issue-98/slice-2.md
Check main against accepted baseline in protocol. No switch/reset of owner.
  umask 077
  SCRATCH=$(mktemp -d /workspace/nemovox-98-b3.XXXXXXXX)
  git worktree add --detach "$SCRATCH/candidate" "$STAGED_SHA"
  cd "$SCRATCH/candidate"
  PY=/workspace/nvidia-transcribe/.venv/bin/python
  export PYTHONPATH=src:.
  "$PY" -c 'from pathlib import Path; import nvidia_transcribe, scripts.qualify_issue98 as q; r=Path.cwd(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(r/"src"); assert Path(q.__file__).resolve().is_relative_to(r/"scripts")'
  git diff --exit-code HEAD --
  git diff --check 8a2750690770a007f515b75c42ea23252091489e..HEAD
  "$PY" -m compileall -q src scripts tests
  "$PY" -m pytest -q tests/test_evidence_proportionality.py tests/test_recording_review.py
Use actual trusted deterministic verification workflow exact staged SHA (backend
and frontend jobs), not prior green or another head. Inspect run logs and test
coverage. Central attempted exact workflow dispatch; connected workflow-target allowlist
rejected it before execution. If no exact run exists and host
gh authenticated, do not dispatch duplicate; return missing CI, run local
non-GPU suite using same PY and PYTHONPATH as admissible host evidence:
  "$PY" -m pytest -m "not gpu" -ra
No source/test fix. If deterministic tests fail, preserve actual failing evidence,
do not execute candidate native inference. Continue independent admission and
evidence capture. No need repeat passing exact trusted checks. Native execution
requires focused tests plus broader deterministic verification actually passed;
if CI pending local broader verification may satisfy execution gate, Central
still independently adjudicates trusted exact-head Verify before promotion.

## T2 actual frozen input and independent pre-outcome cohort

Authenticate B12 private archive (operator kickoff path); SHA256 fixed in
protocol, manifest 12 regular members including manifest, no traversal,
11 payloads all size/SHA. Reuse historical accepted inputs, no repeated B1/B2.
Find retained contract, MT checkpoint, media, metadata, presentation and glossary
from authenticated job/export commitments. Read-only current host inventory
from B12 frozen cohort and already-completed jobs. Verify actual registry
path from owner configuration without printing secrets. Freeze pre-outcome
selection per protocol, including two first chronological
no_caption_observed_scene_only complete review owners from B12 and at most
two novel distinct families. If artifact path/contract unavailable record exact
nonadmission; no replacement after candidate exposure. Do not read prior
English outputs for novel screening. Make independent source-first keys before
candidate output, separate and committed, no acoustic truth without capable
independent listener. Use source-relative model-mediated key only if actual
distinct assessor capability established; document limitations. No external
service calls or model acquisitions. Missing novel or acoustic-dependent
labels do not block admissible exposed diagnostic work. Never fabricate keys.

Build private spec.json in SCRATCH according to exact documented driver schema.
Use real observed values, SHA256 each artifact. Verify current owner config
registry file path and actual local runtime resource installation. Before and
after record input size/digest, owner HEAD and git tracked changes, actual
resource states. Do not expose private paths or raw logs to Git. No host
installation or service restart except owned managed_text_client lifecycle.
Do not open media through a remote provider or transmit it externally.

## T3 bounded execution

Only after T1 deterministic admission and T2 frozen spec, execute:
  SPEC="$SCRATCH/spec.json"
  SPEC_SHA=$(sha256sum "$SPEC" | cut -d' ' -f1)
  "$PY" -m scripts.qualify_issue98 prepare --root "$PWD" --commit "$STAGED_SHA" --registry "$REGISTRY" --spec "$SPEC" --spec-sha256 "$SPEC_SHA" --b12 "$B12_ARCHIVE" --output "$SCRATCH/plan"
  PLAN="$SCRATCH/plan/plan.json"
  PLAN_SHA=$(sha256sum "$PLAN" | cut -d' ' -f1)
  "$PY" -m scripts.qualify_issue98 run --root "$PWD" --commit "$STAGED_SHA" --registry "$REGISTRY" --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --output "$SCRATCH/campaign" --confirm-live
Use actual exact retained source, no new ASR/MT, no new audio crop. Do not call
native endpoint manually. No implicit retry, no rerun after any native attempt
on a failed/incomplete run; preserve all intents, errors, receipts and actual
cleanup. A known pre-dispatch path/CLI error may be mechanically corrected
before any inference with exact unchanged plan, fresh output if required and
full friction record. If source defect, return failure without editing.
Do not invent assessment or aggregate savings. Separate actual physical
calls from shared counterfactual calls, C proposal-only from selected arms,
and D from matched causal effect. Actual acoustic nomination not admitted
to crop inference; preserve and stop per protocol. Report all missing cases.

## T4 blind assessment and evidence

Make private blinded assessment view from actual complete owner source/context
and exact A/B selected English, plus A initial/A supplement/C proposal where
actual. Stable labels order by SHA256(plan_sha256 + case index + arm) or equivalent
deterministic mapping; separately sealed mapping, no arm labels, reasons,
cost or output preference in assessor view. Keep source-first keys separate.
Ask no outside service; if independent assessor not available return blind
packet for Central and mark quality pending. Record independent actual
assessor identity/capability and source-relative vs acoustic limitation;
never let model's own reason certify it. Keep original outputs, selected
allocation, selection/replay, actual dual-format delivery, checks and known
failures. Map each criterion in protocol to PASS/FAIL/BLOCKED/STALE, exact
evidence identity and limitations. No new qualified source-triage claim.

T5 package review-ready archive: private owner-only .tar.gz with normalized
regular members, manifest.json {items:{name:{size,sha256}}} all payloads,
safe modes, actual run artifacts and proof, original private spec/plan/keys,
blind cases and sealed mapping, cost/failure/lifecycle receipts, native
request/response commitments, source/MT preservation, original commands
and friction, focused/full verification logs, read-only inventory. Do not
include raw media or reversible image base64 from native visual wires in
handback archive; preserve exact full wires privately on host, include
original wire digest, physical receipt, redacted structural projection and
frame hashes instead. Exclude weights/secrets/credentials. Do not publish
private content in Git. Return archive size SHA256, manifest SHA256 and
member/payload counts, exact private location. If live execution blocked,
return all available independent evidence, precise blocker and untouched state.

Public only .handoff/issue-98/evidence/slice-2/:
  README.md, admission.json, cohort.json, qualification-summary.json,
  verification.json, preservation.json, commands.json, friction.yaml,
  manifest.json.
Manifest binds every other payload by byte size and SHA256. Sanitize
private paths, dialogue, owner IDs, source family names, credentials, raw
logs, frame images/base64. Include producing candidate full SHA/tree and
instruction blob, all statuses, aggregate budgets/attempts/unknown, actual
paired results and independent assessment availability, not unqualified
promotion. No raw source/MT. Recheck origin issue/98 exact staged head,
git add only listed nine evidence files, git diff --cached --check,
git commit -m "Record issue 98 B3 qualification evidence", non-force push
HEAD:refs/heads/issue/98 only after exact-head precondition. Read back
ref, commit, parent, tree and complete changed-path inventory. No PR.
If remote ref changed, STALE; keep private evidence and do not overwrite.
Conversation handback includes all identities, artifact digest and exact
status, failures, independent assessment limitations, verified resource
release, preservation and scope, full friction ledger. Explicitly distinguish
completed execution vs qualified vs accepted. No service deploy or merge.

COMMAND_SHAPE_FRICTION:
  encountered=<yes|no>
  events:
    - scenario=<...>
      requested_shape=<...>
      effective_shape=<...|same-as-requested|unknown>
      rewrite_provenance=<none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown>
      event_kind=<pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other>
      execution_effect=<not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown>
      correction_or_annotation=<...>
      replacement_shape=<...|none>
      recipe_reference=<...|none>
      resource_reference=<...|none>
      contract_conflict=<yes|no|uncertain>
      durable_gap_candidate=<yes|no|uncertain>
  omitted_sensitive_values=<yes|no>
COMMANDS_MATCH_HANDOFF=<yes|no>

If none:
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"

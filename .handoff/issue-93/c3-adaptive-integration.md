# C3 consolidated adaptive semantic integration

Authority: #90/#93, AGENTS.md and operator clarification 2026-12-14.
Historical A/B/C2/C2R/CSU records remain immutable. The prior CSU route
did not qualify; its generation/interpretation ablations were confounded.
Do not repeat them, reinterpret failed screens, or claim superiority.
Objective: application-managed, defensible use of existing capabilities
in the ordinary CLI/Studio route, not maximal invocation or absolute
quality satisfaction. This candidate has not yet passed exact-head Verify.

## Integrated policy

One stage-local package, no new controller, no new model or extra universal
judge. Ordinary selection and source/MT/ownership/timing/evidence authority
remain unchanged. Complete-source practical projection uses an actual
coverage opportunity in ordinary comparison; bounded raw projection must
strictly add coverage and a bound relevant reference. No preferred reducer
or new comparison request. Pressure uses bounded canonical primary preview
and scoped soft guidance, never a hard cap or automatic semantic-tie override.
One initial batch per job can receive existing source interpretation
when a bound entity/relationship nomination has an additional visible literal
anchor; competing material readings alone admit source-supported adjudication.
Interpretation is advisory only. Known settled application rejection
falls back to ordinary review; unknown/pending/identity violations do not.
No automatic whole-recording catalog or broad smoothing pass; use actual
cited term/scene evidence, targeted raw-source exposure and nominated
continuity assessment in the existing comparison. A differing rendering
of a recurring supported cited term is an opportunity, not a defect.
This is a causal narrowing of useful functions, not validation of every
historical experimental bundle. Full catalogs/smoothing and preferred
fallbacks are explicit residuals if no defensible additional role is found.

Advanced explicit semantic policy overrides the new default opportunity
routing. Force-off, review-off, nonnative, same-language, no opportunity,
offline rerender and unavailable presentation bypass appropriately.
Existing M1/M2/M4/M6/M7/M13/M14/M16 and previously accepted #92 accounting
stay intact. Do not resurrect retired paths, alter resource config or
weaken gates. User controls the desired outcome/tradeoff, not per-cue flags.

## Verification and decision

1. Exact head/tree; full controlling source readback, focused tests for
   actual ordinary source context, no-op/resume, primary preview, pressure
   guards, bound interpretation, conditional adjudication, returned rejection,
   existing manual paths, CPU and Studio/frontend consumers. Verify actual
   interpretation activation/absence and replay with fake native responses;
   absence of new native work on no-op/force-off. Existing immutable
   research-only tests remain historical tests, not promotion claims.
2. Trusted unchanged .github/workflows/verify.yml exact-head deterministic
   backend+Studio and frontend gates. If exact dispatch denied, use the
   unchanged workflow's commands in isolated candidate with appropriate
   existing interpreters and locked frontend dependencies; record actual
   exits, warnings, imports, command identity, full test inventory. No
   candidate source/fixture/gate modifications by host.
3. Central review of changed routing, source/MT, atomic ownership, selected
   contracts, checkpoint/resume/unknown attempt, replay, public options,
   preview/export and offline render. Reuse existing criterion-valid #86/#92
   evidence for unchanged routes. Determine whether one bounded prospective
   ordinary witness is necessary for changed native application behavior.
   No live inference authorized by this file; Central freezes actual
   witness/inputs, budget, material safeguards and independent assessment
   before any owned native calls. A failed gate remains failed; do not
   manufacture success, repeat campaigns, or force global optional activation.
4. Finish C3 with application-managed strategy and explicit residuals.
   Material source/semantic/ownership/timing/lifecycle defects block.
   A lack of universal benefit, perfect model output or every historical
   mechanism being invoked is not itself a reason to expand the campaign.
   One integration PR only if candidate accepted; no merge/deploy/closure
   authority in this contract.

Evidence: exact command exits/imports, actual route/plan/wire/receipt
coverage, deterministic replay and no-op proof, scope and limitations,
screened private evidence archive with manifest/hash readback and canonical
GHDEV-10 friction. No private text, host paths, raw logs, credentials, model
weights or full checkpoints in public evidence. No remote write by local
agent without a separate bounded evidence authorization.

## One consolidated host Verify handback

Launch from the existing owner repository /workspace/nvidia-transcribe in
a fresh remote-reasoning Build-equivalent harness (Antigravity or Codex CLI).
The agent is authorized to prepare a new detached disposable worktree and
private evidence root under /workspace, but not to modify the owner's
checkout, configuration, environments, model services, previous worktrees
or historical evidence. The exact final head/tree and this instruction
blob are supplied in the authenticated kickoff. Native Git commands for
identity; no force, reset, clean, rebase, or ambiguous mutation retries.

Use the following Bash execution shapes (not an operator preparation task).
Keep the allocated scratch root across all steps; record it in the handback.
Expected main/base for the delta check:
86d2630d5ef33d274d8dd1451e18e20add1bbe6a.
Confirm actual owner repository root, origin identity and branch tip first.
Fetch the authorized ref once and check exact kickoff identity before
materializing. Do not substitute an older candidate or a moving branch.

```bash
OWNER=/workspace/nvidia-transcribe
git -C "$OWNER" remote get-url origin
git -C "$OWNER" status --short
git -C "$OWNER" fetch origin refs/heads/issue/93
test "$(git -C "$OWNER" rev-parse FETCH_HEAD)" = "$EXPECTED_HEAD"
test "$(git -C "$OWNER" rev-parse "$EXPECTED_HEAD^{tree}")" = "$EXPECTED_TREE"
umask 077
RUN=$(mktemp -d /workspace/nemovox-93-c3-verify.XXXXXX)
TARGET="$RUN/candidate"
EVIDENCE="$RUN/evidence"
mkdir "$EVIDENCE"
git -C "$OWNER" worktree add --detach "$TARGET" "$EXPECTED_HEAD"
cd "$TARGET"
test "$(git rev-parse HEAD)" = "$EXPECTED_HEAD"
test "$(git rev-parse HEAD^{tree})" = "$EXPECTED_TREE"
test "$(git rev-parse HEAD:.handoff/issue-93/c3-adaptive-integration.md)" = "$EXPECTED_INSTRUCTION_BLOB"
test -z "$(git status --porcelain)"
```

Fail closed at any source precondition; check exit explicitly before each
dependent step. Use existing owner studio Python for combined backend and
Studio tests, no installs in owner environment. Verify actual resolved
imports and dependencies; if that interpreter cannot perform the suite,
report the missing dependency and use an already-qualified compatible
owner interpreter only when it has the actual dependencies. No dependency
or test modifications to make a result pass. The unchanged workflow is
the control: .github/workflows/verify.yml, blob
ad4761914b95b86127642a09afe70cf16cc4b16a. Record Python, Node, npm,
ffmpeg versions and each exact command, exit, stdout/stderr to private
logs. A command runner can capture individual statuses without exiting
the entire campaign on a test failure; preserve failures, continue
independent safe checks.

```bash
cd "$TARGET"
export PYTHONPATH="$TARGET/src:$TARGET"
PY="$OWNER/.venv-studio/bin/python"
"$PY" --version
ffmpeg -version
"$PY" -c 'from pathlib import Path; import nvidia_transcribe, scripts.evaluate_semantic_review as e; root=Path.cwd(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(root/"src"); assert Path(e.__file__).resolve().is_relative_to(root/"scripts"); print(nvidia_transcribe.__file__, e.__file__)'
"$PY" -m compileall -q src scripts tests
git diff --check
git diff --check 86d2630d5ef33d274d8dd1451e18e20add1bbe6a...HEAD
"$PY" -m pytest -m "not gpu" -ra
cd "$TARGET/web"
node --version
npm --version
npm ci
npm test
npm run build
cd "$TARGET"
git status --porcelain
git rev-parse HEAD
git rev-parse HEAD^{tree}
```

The full backend run includes tests/test_adaptive_semantic_integration.py;
do not duplicate it on PASS. Record exact node IDs, test outcomes,
warnings/skips, and any missing expected tests. On failure recover only
routine command/environment faults and run the relevant affected check
after correction; retain every original result. No substantive source or
test edits by host. A locked npm install in the isolated candidate only
is permitted; never touch owner node_modules or service assets. Do not
run a test that invokes a live model or remote external service: if a
selected test does so unexpectedly, stop that affected operation and
report scope. No real model acquisition, fresh translation, service
restart, deployment, PR, remote write, closure, or historical research
rerun in this phase. Preserve previous accepted evidence and do not
make a new host integrity campaign a prerequisite.

Required evidence: exact source/parent/tree/blob identities, clean
tracked source before/after, dependency versions and actual import
origins; per-command actual exits/log hashes; backend and frontend
counts and failed/skipped identities; actual affected C3 route-test
coverage (automatic/no-op, off and advanced precedence, advisory
activation/conditional adjudication/rejection/replay, practical context,
pressure bounds, continuity, and public controls); proof of no live
model work; friction ledger; terminal PASS/FAIL/BLOCKED with clear
limitations. Distinguish test assertions from actual live evidence.
Raw local logs stay private. Return bounded screened projections and
a private attachable tar.gz of evidence, excluding secrets, private
dialogue/media, full checkpoints, raw model output, environment dumps,
weights and dependency trees. Record member SHA-256 manifest and archive
digest/size, verify archive readback before delivery. Attach original
screened evidence or provide its exact host path and digest, not merely
a PASS summary. Never publish private logs to GitHub.

Canonical friction template (GHDEV-10):
```text
COMMAND_SHAPE_FRICTION:
  encountered=<yes|no>
  events:
    - scenario=<short repository/task scenario key>
      requested_shape=<bounded sanitized requested command>
      effective_shape=<bounded post-hook/runtime command|same-as-requested|unknown>
      rewrite_provenance=<none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown>
      event_kind=<pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other>
      execution_effect=<not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown>
      correction_or_annotation=<bounded correction code, decisive error, or guard annotation text>
      replacement_shape=<successful corrected requested/effective shape|none>
      recipe_reference=<GHDEV-10 recipe key used|none>
      resource_reference=<plugin/repository resource used to recover|none>
      contract_conflict=<yes|no|uncertain>
      durable_gap_candidate=<yes|no|uncertain>
  omitted_sensitive_values=<yes|no>
```
Empty ledger:
```yaml
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
```
Preserve deviations and actual requested/effective command shapes even
after recovery; do not label a product failure as a harness fault.
Return all evidence in one terminal handback; no progress-only handbacks
unless a genuine authority or safety blocker requires adjudication.

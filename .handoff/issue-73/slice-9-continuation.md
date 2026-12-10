# Issue #73 — Slice 9 continuation after S2

## Authority and admission

Central authenticated the original S2 blocked handback and private archive
(3622 bytes, SHA256 15cc8260f18e4a033f32b088babe2944a97b67357a8d2a3507eaea4af3a3e5bb).
Original producer 1462acd12222f14d600be100b26475605f572c67,
tree 31a317516af517684dceb715d00dcad2550e5468; evidence carrier
6e7ca177479f69faf941494da9caf26e4abf31aa, tree de6ac61bb49b93f9f023c02232d52975773ca743.
Original CPU suite 990 passed/1 failed remains FAIL; zero native calls.
Exact two-path retirement independently verified, do not repeat it.
Central correction replaces obsolete native lexical-veto fixture with
successor semantic and atomicity regressions; no production code changes.
No change to ordinary revised policy, non-native guard, required gates,
model settings, native smoke budget or historical cost/quality results.
Antigravity CLI Build-equivalent, same task intent as original S9.
Read AGENTS.md, #64/#73, docs/ISSUE_73_OPT_IN_INTEGRATION.md and
docs/model-resources/SEMANTIC_CONTROLS.md. Read original
.handoff/issue-73/slice-9.md in full. Its S2–S6 govern except for the
explicit continuation substitutions below. Do not repeat its S1 retirement.
No PR, merge, deployment, activation, closure, new research, model download,
new dependency, unrelated service mutation or media acquisition.

## C1 authenticate and prepare

Bash in local agent. Use fresh private scratch, leave the original blocked
worktree, logs, archive and evidence commit untouched. The kickoff supplies
HEAD_SHA, EXPECTED_TREE, INSTRUCTION_BLOB and TEST_BLOB. Abort on identity
mismatch or unexplained changes. Do not modify the owner checkout.

    umask 077
    OWNER=/workspace/nvidia-transcribe
    MAIN=a82103d8b38616b556eb6049073f96ccbf55c69c
    PRIOR=6e7ca177479f69faf941494da9caf26e4abf31aa
    RUN=$(mktemp -d /workspace/nemovox-73-s9c.XXXXXXXX)
    CAND="$RUN/candidate"
    PY="$OWNER/.venv/bin/python"
    STUDIO_PY="$OWNER/.venv-studio/bin/python"
    RES="$OWNER/configs/model-resources.local.json"
    mkdir "$RUN/host-private" "$RUN/evidence-private" "$RUN/public" "$RUN/logs"
    git -C "$OWNER" remote get-url origin
    git -C "$OWNER" fetch origin refs/heads/issue/73:refs/remotes/origin/issue/73 refs/heads/main:refs/remotes/origin/main
    test "$(git -C "$OWNER" rev-parse refs/remotes/origin/issue/73)" = "$HEAD_SHA"
    test "$(git -C "$OWNER" rev-parse refs/remotes/origin/main)" = "$MAIN"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA^{tree}")" = "$EXPECTED_TREE"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA^")" = "$PRIOR"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA:.handoff/issue-73/slice-9-continuation.md")" = "$INSTRUCTION_BLOB"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA:tests/test_connected_units.py")" = "$TEST_BLOB"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA:.handoff/issue-73/slice-9.md")" = d2161284c8185c9e635853ca988f63370b66d658
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA:scripts/qualify_opt_in_review.py")" = a3dd9b84103fff1309e00f0a210f6d6f5596c7f4
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA:docs/ISSUE_73_OPT_IN_INTEGRATION.md")" = 368a980a1f949dc82b090306d7d488c959602724
    git -C "$OWNER" diff --name-status "$PRIOR" "$HEAD_SHA"
    git -C "$OWNER" worktree add --detach "$CAND" "$HEAD_SHA"
    cd "$CAND"
    export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
    test ! -e scripts/qualify_narrative_context.py
    test ! -e tests/test_narrative_experiment.py
    test -z "$(git status --porcelain)"

Require exactly M tests/test_connected_units.py and A this continuation
contract in the Central delta. Read and verify complete test diff.
Original failed receipt retains its original identity. No evidence edits.

## C2 exact-head deterministic qualification, then live without handback

Run the original S2 diff/import/compile/cleanliness gates, with the
following expanded focused suite. Execute each command from CAND,
record actual producer exit before printing log; do not hide failures.

    "$PY" -m pytest -q tests/test_connected_units.py tests/test_translation_review.py tests/test_narrative_context.py tests/test_recording_review.py tests/test_narrative_situation.py tests/test_staged_narrative_review.py tests/test_proportionate_narrative.py tests/test_context_exposure.py tests/test_synthetic_narrative.py tests/test_assess_frozen_reference.py tests/test_reference_qc.py
    "$PY" -m pytest -m "not gpu" -ra
    "$STUDIO_PY" -m pytest -m "not gpu" -ra tests/*studio*

Required exact-head full CPU and host Studio gates are not waived.
No separate duplicate CI dispatch for the local host campaign; original
unchanged workflow remains for later PR validation. Retain frontend
exclusion only after verifying changed paths and interfaces. Verify
successor positive/negative semantic polarity, exact joint receipts,
active final guard whole-allocation rollback and independent unrelated
cue preservation, source/primary/timing/speaker/lineage integrity.
Existing non-native polarity guard remains covered. Report the actual
results, not a required test-count target. S6 mechanical lane is unchanged;
do not alter semantic fixtures/assertions, active guards or model behavior.
Any actual semantic or unknown failure blocks native admission. Continue
safe independent evidence collection. Preserve original and any new failure.

If all required gates pass, proceed immediately to original S3 and S4
with no intermediate operator/Central handback. Before S3 confirm fresh
remote exact effective head and main; confirm actual clean candidate,
configuration, native resource identity, context capacity, lifecycle
and actual host admission. The single unchanged runner invocation is:

    EFFECTIVE_SHA=$(git rev-parse HEAD)
    MODEL_RUN="$RUN/host-private/model-run"
    "$PY" -m scripts.qualify_opt_in_review --source-root "$CAND" --expected-commit "$EFFECTIVE_SHA" --model-resources "$RES" --output-dir "$MODEL_RUN" --confirm-live

Original S3/S4 controls and stopping rules apply unchanged: 24 reserved
physical attempts total, 900 native seconds or 200000 uncached+output
tokens before next admission. Three original frozen authored modes only,
zero prior physical reservations, no new settings, no replay of prior
research, no repeated smoke or resampling. Runtime fingerprint must be
proven live, not inferred from prior config hash. No model_id attribute
guess: ModelResource.model is the inspected attribute. Observe actual
native terminal, release and pending/unknown state, actual stage outputs
and exact replay/render. If continuity lacks a live eligible opportunity,
record NOT_EXERCISED, no forced opportunity. Distinguish actual admitted
outputs and failed/partial/unavailable outcomes. No changes to native
smoke producer or acceptance semantics.

## C3 evidence preservation and handback

Use original S5 E1–E7 artifact/criterion matrix, privacy screen, receipts,
archive commitments, SHA256 manifests, completeness and delivery rules,
with these substitutions:
- public root .handoff/issue-73/evidence/slice-9-continuation
  (five named public files, no overwrite of slice-9);
- private archive RUN/nemovox-73-slice9-continuation-evidence.tar.gz,
  mode 0600, exact original seven artifact names where available;
- original producer/evidence/failed gate and archive digest above retained
  as historical evidence, not relabeled. E1/E2/E3 require fresh receipts;
  E4/E5 only actual S3/S4; E6 fresh actual lifecycle plus preservation;
  E7 fresh evidence and explicit missingness. Existing retired path proof
  reused without another deletion. Record any new mechanical edit parent,
  actual producer and exporter exact SHAs/trees. Preserve prior packet.
- publish one evidence-only non-force child of the exact tested branch
  head with read-before-write, complete five-path delta and readback.
  Do not publish raw logs, private paths, credentials, media, source
  dialogue from natural recordings, reference text or raw model reasoning.
  Public packet retains aggregate receipts and digest commitments;
  private screened synthetic stage/decision texts and actual render
  required for Central adjudication. If blocked, return actual missing
  artifacts and reasons; do not fabricate empty success receipts.

Return original S5/S6 handback fields, E1–E7 actual dispositions and
COMMAND_SHAPE_FRICTION (including corrections, effects and guard
annotations) in direct conversation. Operator attaches private archive.
SLICE9=COMPLETE_FOR_CENTRAL_ADJUDICATION|PARTIAL|FAIL|BLOCKED|STALE.
Stop at Central adjudication; do not independently approve, create PR,
merge, deploy, activate, close or expand inference.

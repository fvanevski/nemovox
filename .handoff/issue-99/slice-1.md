# Issue #99 slice 1 — consolidated pre-merge qualification

Repository fvanevski/nemovox; issue #99 under #96. Branch issue/99. Main
baseline 37493b3abc88fbe903404e148802a6dc86096f5d. The kickoff pins the
exact candidate commit, tree and this instruction blob; do not substitute
the baseline or a moved branch. This is C1+C2 and pre-merge C3. Standard
assurance with strict provenance/privacy. No new inference, promotion,
merge, closure, GPU service changes or historical reconstruction.

LOCAL_AGENT_PRIMARY=build
LOCAL_AGENT_HARNESS=codex
SEMANTIC_REMEDIATION=forbidden
MECHANICAL_REMEDIATION=allowed
SOURCE_REMOTE_UPDATE=allowed
EVIDENCE_REMOTE_UPDATE=allowed
EVIDENCE_ROOT=.handoff/issue-99/evidence/slice-1/
EVIDENCE_PACKET_REQUIRED=yes

Delivery of the kickoff authorizes declared preparation, tests, bounded
mechanical/integration fixes, and publication; do not ask for repeat
approval. Codex CLI and Antigravity are interchangeable ordinary remote
harnesses. Record the actual harness, live permissions and RTK route;
native Git/pytest for exact evidence, use rtk proxy only if live route
requires and preserves evidence; do not route around denials. Use
Serena/GitNexus only for distinct semantic/dependency queries and
confirm current source, Probe only supplemental search; no side campaign.

T1 — Authenticate and isolate. From /workspace/nvidia-transcribe verify
origin resolves to fvanevski/nemovox and inspect owner status without
mutating the checkout. Use a persistent Bash shell or equivalent
explicit per-command environment. Instantiate EXPECTED_HEAD and
EXPECTED_TREE from the kickoff (not guessed) and execute:

    OWNER=/workspace/nvidia-transcribe
    BRANCH=issue/99
    PY="$OWNER/.venv/bin/python"
    STUDIO_PY="$OWNER/.venv-studio/bin/python"
    test -x "$PY"
    test -x "$STUDIO_PY"
    git -C "$OWNER" fetch origin refs/heads/issue/99
    git -C "$OWNER" rev-parse FETCH_HEAD
    git -C "$OWNER" cat-file -t "$EXPECTED_HEAD"
    git -C "$OWNER" rev-parse "$EXPECTED_HEAD^{tree}"
    git -C "$OWNER" rev-parse "$EXPECTED_HEAD:.handoff/issue-99/slice-1.md"
    git -C "$OWNER" ls-remote --exit-code origin refs/heads/issue/99
    umask 077
    SCRATCH=$(mktemp -d /workspace/nemovox-99.XXXXXXXX)
    mkdir "$SCRATCH/evidence" "$SCRATCH/tmp"
    git -C "$OWNER" worktree add --detach "$SCRATCH/worktree" "$EXPECTED_HEAD"
    cd "$SCRATCH/worktree"
    git rev-parse HEAD
    git status --short
    export PYTHONPATH="$PWD/src:$PWD"
    export TMPDIR="$SCRATCH/tmp"
    export NEMOVOX_99_CLI_PYTHON="$PY"
    export NEMOVOX_MODEL_RESOURCES="$PWD/configs/model-resources.example.json"
    export NEMOVOX_LIFECYCLE_LOCK="$SCRATCH/unused-model.lock"
    "$PY" -c 'from pathlib import Path; import nvidia_transcribe, scripts.evaluate_semantic_review as a; r=Path.cwd(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(r/"src"); assert Path(a.__file__).resolve().is_relative_to(r/"scripts")'
    "$STUDIO_PY" -c 'from pathlib import Path; import nvidia_transcribe.studio_api as a; assert Path(a.__file__).resolve().is_relative_to(Path.cwd()/"src")'

Proof must equal kickoff identities; if head moves return STALE. If the
canonical venv is missing, resolve only actual owner-local supported
interpreter; do not install into unrelated env. No .env source required;
do not load private config. Keep separate private logs in scratch. This
agent may choose a fresh collision-safe scratch root on collision, never
pre-clean an unknown directory.

T2 — Host deterministic qualification. Central has supplied production
implementation and regression tests. From candidate root (same environment
as T1), record versions, exact commands, exits and original logs:

    "$PY" -m compileall -q src scripts tests
    git diff --check
    if "$STUDIO_PY" -m pytest -q -s tests/test_execution_provenance.py tests/test_studio_api.py::test_issue99_actual_child_ordinary_offline_export_attribution tests/test_studio_api.py::test_issue99_actual_child_import_mismatch >"$SCRATCH/evidence/qualification.log" 2>&1; then rc=0; else rc=$?; fi
    printf 'QUALIFICATION_EXIT=%s\n' "$rc"
    test "$rc" -eq 0

The new test runs actual Studio-managed CLI children from the candidate
using a synthetic imported English source, translator/review/acquisition
off, an offline child and export; test fixture explicitly prevents Studio
host service reconciliation and binds the public resource example. It
uses the owner CLI venv via NEMOVOX_99_CLI_PYTHON and Studio venv for test
execution, not installed main source. No live model invocation or GPU
capacity admission needed. Preserve ISSUE99_COST and ISSUE99_JOB_COST
records and actual test counts; no extra native requests, no owner
lifecycle lock or production service mutation. Source identity, launch
binding, parent and selected-contract preservation, distinct renderer,
export joins, safe projection and privacy assertions must all pass.
Measure capture/bind per artifact and total per two jobs; do not infer
unmeasured counterfactual speedup. On a failing test preserve log and
classify. If the unchanged trusted Verify run already covers repository
deterministic full suite, do not rerun it locally; Central owns exact-head
workflow dispatch/readback and independent PR review. Focused host
qualification uses real owner interpreter pair; not duplicate full CI.

T3 — Consolidated integration repair and evidence. Only routine
shell/path/config/env/permission and mechanically safe fixes to staged
surfaces are authorized, plus repairs following unambiguously from the
staged design and tests without changing intended semantics, interfaces,
expected test outcomes or evidence authority. No test weakening,
dependency lock changes, schema/design choices or new components.
For a source edit, record complete diff, re-run focused checks, commit
at most one consolidated source commit with exact original parent.
Immediately before ordinary non-force push verify remote ref equals
admitted head. Use git push origin HEAD:refs/heads/issue/99 only from the
admitted worktree. Read remote ref back and restart qualification on
actual new commit. If the remote moved, stop STALE rather than reconcile,
force-push, rebase or reset. No PR operations. Independently safe work
continues if another criterion is blocked. Escalate semantic/API/schema
changes, uncertain test failures, security or evidence changes, scope
expansion, unsafe/destructive mutation or secret exposure to Central.
Do not remedy unrelated issues. Do not modify owner checkout or deployed
runtime, external workloads, registry or user files.

T4 — Seal the public-safe evidence packet under
.handoff/issue-99/evidence/slice-1/ only. Capture:
- required identity.json: source/head/tree/instruction blob, actual
  harness, actual interpreter/version and candidate import identities
  (screen host paths as role-relative), observed remote ref, final
  cleanliness and environment contract; exact command/exit receipts.
- required qualification.log: complete sanitized focused test log or a
  bounded sanitized projection with original local log hash, explicit
  omissions and counts. No raw private media, dialogue, host paths,
  env, secrets, checkpoints, provider reasoning, or user outputs.
- required criteria.json: per-criterion PASS/FAIL/BLOCKED, actual
  ordinary and offline CLI invocation counts, launch/source binding,
  selected/parent preservation, export joins, mismatch/absence/no-op
  tests, no model lock, and measured ISSUE99_COST/JOB_COST. Include
  original producer/consumer identities or typed test assertions and
  exact regression node names, not invented execution records.
- required friction.yaml: full canonical block below, with actual
  command matches status.
- required manifest.json: exact tested SHA/tree, original evidence
  identity, relative inventory, SHA256 and byte length of every payload,
  actual terminal status, omitted data and privacy screening disposition.
  Supporting: complete diff/reason for any allowed repair, exact
  changed paths, raw log hashes, retained scratch and cleanup outcome.

Every required artifact is public-safe after screening. Keep original
private logs in scratch; use private archive only when necessary to
review material omitted evidence (hash, member inventory and actual
delivery route in handback). Do not commit private data. Stage only the
evidence root, verify complete staged delta, commit once with checked
exact parent, non-force push/readback. Evidence-only commit does not
retroactively change tested SHA; record original source SHA/tree and
evidence commit separately. Verify only evidence root changed. No
source/PR promotion or closure. If unsafe data cannot be screened,
deliver only safe material and report BLOCKED/partial.

Evidence matrix (required unless marked supporting):
- C1 identity/dirty/absent Git/loaded mismatch: tests in
  test_execution_provenance.py plus identity.json and qualification.log;
  exact candidate source, synthetic Git fixtures, public-safe. Actual
  different-package CLI launch test must separately report matched launch
  binding and mismatched observed package.
- C2 actual ordinary/child invocation and request joins: real two-child
  integration test, qualification.log, criteria.json; exact candidate
  and explicit owner CLI/Studio interpreters; public-safe.
- C2 retained original/checkpoint continuation/missing/mismatch and
  privacy: focused tests and criteria, original preimage/child and
  actual artifact equality; public-safe.
- C2 export and renderer: integration test, exact original/child/copy
  content hashes or passing assertions, criteria; public-safe.
- C2 overhead/no inference: measured cost records, actual job count,
  bytes/time, no lifecycle lock, source/decision invariants; public-safe.
- C3 deterministic Verify: Central-owned exact-head Actions, not a
  delegated claim; local focused host receipt required, full CI log
  supporting when already available. Post-merge C3 explicitly outside
  this campaign.

Stop PASS only when all slice host criteria are evidenced and packet
readback matches. Otherwise return FAIL/BLOCKED/STALE with exact
affected criterion and remaining independent evidence. Conversational
handback must include actual role/harness, repo/branch/issue/gate,
starting and final source SHA/tree, instruction blob, each check result
and exit, all deviations/diffs/reasons, source and evidence commit
parent/readback, packet manifest hashes and delivery, privacy/cleanup,
residuals and full friction block. Central independently adjudicates
source, evidence, CI and review; do not request merge.

COMMAND_SHAPE_FRICTION:
  encountered=<yes|no>
  events:
    - scenario=<short repository/task scenario key>
      requested_shape=<bounded command/invocation shape submitted by the agent/tool call, sanitized of secrets>
      effective_shape=<bounded post-hook/runtime command actually executed or rejected|same-as-requested|unknown>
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

For an unredacted campaign with no material events:
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"

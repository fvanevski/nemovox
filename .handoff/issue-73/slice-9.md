# Issue #73 — Slice 9 operational qualification

## S0 authority and scope

Read AGENTS.md, #64/#73, docs/ISSUE_73_OPT_IN_INTEGRATION.md and
docs/model-resources/SEMANTIC_CONTROLS.md. Central-authored candidate:
revised ordinary material-narrative review, optional N1/N2/N3, preferred
selection and continuity fallback. No semantic redesign, new inference
campaign, generic resource migration, PR, merge, deployment, activation
or closure. Historical natural and synthetic campaigns stopped and accepted
within their scoped findings; do not replay or waive failed cost screens.
Antigravity CLI Build-equivalent; host verification, exact retirement
transport and bounded native smoke. No owner checkout mutation, new
dependencies, model downloads, config changes, unrelated eviction or media
access. Central adjudicates semantic risks and release.

## S1 authenticate and integrate exact staged source

Bash, private scratch, preserve actual exits. Kickoff provides HEAD_SHA,
EXPECTED_TREE, INSTRUCTION_BLOB, SMOKE_BLOB and CONTRACT_BLOB.

    umask 077
    OWNER=/workspace/nvidia-transcribe
    MAIN=a82103d8b38616b556eb6049073f96ccbf55c69c
    PRIOR=15058b70c2b92a49b828a589ad0447aff47b313d
    RUN=$(mktemp -d /workspace/nemovox-73-s9.XXXXXXXX)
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
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA:.handoff/issue-73/slice-9.md")" = "$INSTRUCTION_BLOB"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA:scripts/qualify_opt_in_review.py")" = "$SMOKE_BLOB"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA:docs/ISSUE_73_OPT_IN_INTEGRATION.md")" = "$CONTRACT_BLOB"
    git -C "$OWNER" diff --name-status "$PRIOR" "$HEAD_SHA"
    git -C "$OWNER" worktree add --detach "$CAND" "$HEAD_SHA"
    cd "$CAND"
    export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1

Central exact retirement manifest: content-commit connector cannot delete.
Only the following two superseded flat-catalog paths are authorized for
mechanical git rm, not discretionary cleanup. Reusable native cost helper
and actual consumers already changed. Historical executable and test
remain in immutable PRIOR and their original producer commits, not in
live current-source paths. Retired recover subcommand/fixture exclusively
validated the old flat-catalog route; historical replay uses old producer.
Confirm no additional active consumer; if discovered, report Central
rather than redesign or expand retirement scope.

    test "$(git rev-parse HEAD:scripts/qualify_narrative_context.py)" = 00b3f258e445781c8a665660474a4751325ccc8a
    test "$(git rev-parse HEAD:tests/test_narrative_experiment.py)" = 418dc86e896aa0f510f4f83c7b9402d2d1123e9e
    test -z "$(git status --porcelain)"
    git rm -- scripts/qualify_narrative_context.py tests/test_narrative_experiment.py
    git diff --cached --name-status
    git diff --cached --check
    git commit -m "Retire superseded flat-catalog executable and exclusive fixture"
    EFFECTIVE_SHA=$(git rev-parse HEAD)
    test "$(git rev-parse HEAD^)" = "$HEAD_SHA"
    git diff --name-status "$HEAD_SHA" HEAD
    test "$(git ls-remote origin refs/heads/issue/73 | cut -f1)" = "$HEAD_SHA"
    git push origin HEAD:refs/heads/issue/73
    test "$(git ls-remote origin refs/heads/issue/73 | cut -f1)" = "$EFFECTIVE_SHA"

Require exactly two D paths in retirement commit; verify parent, tree,
remote and absence. Stop on ambiguous or stale publication; do not force
or blindly retry. Read-before-write exact-head check for all later commits.
Record remote head, tree, paths and original retired blob identities.
Verify no executable references to the retired entrypoint in src/scripts/tests
(git grep -n qualify_narrative_context -- src scripts tests, exit1 is no
matches; capture actual output). No deletion of data or historical artifacts.

## S2 deterministic qualification

    git diff --check "$MAIN" HEAD
    "$PY" -c 'from pathlib import Path; from nvidia_transcribe import translation_review, narrative_context, preferred_selection, continuity_smoothing; from scripts import qualify_opt_in_review; root=Path.cwd(); assert all(Path(m.__file__).resolve().is_relative_to(root) for m in (translation_review,narrative_context,preferred_selection,continuity_smoothing,qualify_opt_in_review))'
    "$STUDIO_PY" -c 'from pathlib import Path; from nvidia_transcribe import translation_review, semantic_processing; root=Path.cwd(); assert all(Path(m.__file__).resolve().is_relative_to(root/"src") for m in (translation_review,semantic_processing))'
    "$PY" -m compileall -q src scripts tests
    "$PY" -m pytest -q tests/test_narrative_context.py tests/test_recording_review.py tests/test_narrative_situation.py tests/test_staged_narrative_review.py tests/test_proportionate_narrative.py tests/test_context_exposure.py tests/test_synthetic_narrative.py tests/test_assess_frozen_reference.py tests/test_reference_qc.py
    "$PY" -m pytest -m "not gpu" -ra
    "$STUDIO_PY" -m pytest -m "not gpu" -ra tests/*studio*
    git status --porcelain

Use exact actual producer exits before log display; e.g.
if command > "$LOG" 2>&1; then rc=0; else rc=$?; fi.
Trusted exact-head equivalent CI receipts can substitute for duplicate
gates; if dispatch unavailable use repository-native local fallback.
Frontend sources unchanged in Slice 9; reuse only frontend gates by
exact changed-path and interface exclusion; run affected API/Studio
backend tests above. Existing advanced semantic JSON passes same
validated config, no new UI form or web change. Do not reuse old
disabled parity or backend tests. Revised ordinary default vs explicit
all-off request and checkpoint equality required; previous deployed
strict-policy bytes intentionally change. No changes to protected
source, primary MT, timing, ownership, lifecycle and rendering contracts.

Focused evidence includes consequential-vs-minor findings, lexical
negation/uncertainty false rejection, actual material negative,
source-only interval catalog, support and overlap, global/progressive/
reconcile/replay, stale/unknown, preferred partial/fallback/veto,
actual canonical integration and continuity rollback/replay/dependency.
Full suite and current consumer tests must pass. No weakening tests,
failure suppression, old fixture relabeling, bypassing required checks
or new semantics to force green. Preserve failures and all producer
logs. A semantic/architecture defect is a Central blocker; bounded
mechanical remediation only S6. No live if any required gate fails.

## S3 one bounded canonical native smoke

Preflight actual canonical resource:
configuration SHA256 edf5889ded5090015e9d7024b8a77179a707f5e204e47786d2718936dc75ef8d;
runtime fingerprint 0c2e2a7914b1e45594362f0356e1cd7107857f5fb94896449876b79bf3c36598.
Require same owned NInfer Qwen4 resource and actual context capacity.
No legacy model, proxy, alternate backend or runtime/config edit.
Capture owner checkout, GPU/services before, active at 3-second
cadence and after, native pending/journal, actual acquisition/release.
Do not manually launch or stop unrelated services.

    EFFECTIVE_SHA=$(git rev-parse HEAD)
    MODEL_RUN="$RUN/host-private/model-run"
    "$PY" -m scripts.qualify_opt_in_review --source-root "$CAND" --expected-commit "$EFFECTIVE_SHA" --model-resources "$RES" --output-dir "$MODEL_RUN" --confirm-live

Exactly one invocation, absent MODEL_RUN. Three modes in staged runner:
revised ordinary, global plus preferred/raw, progressive plus
reconciliation/preferred/raw/continuity. Six authored French rows
with synthetic media artifact hash, not acquired ASR. Ordinary
production proposal and comparator, actual stage outputs, no reference
or answer-key prompt, text-only; no natural media/ASR/MT run.
24 reserved physical attempts total (including possible existing
bounded native retry), stop before next admission on 900 native seconds
or 200000 uncached+output tokens. Record reservation, actual terminal
count, any last-request overshoot. No retry/re-invocation after known
invalid or unknown outcome, except canonical existing bounded recovery
within the single run. No additional case or model settings changes.
Preserve partial receipts if execution stops. Known missing catalog
coverage, reconciliation no-op or unavailable, no eligible smoothing
fallback are distinct, not hidden successes. If actual model produces
no eligible fallback, record live smoothing NOT_EXERCISED; rely on
deterministic enabled-path controls for exercised rollback, never
force/retry native output. Report actual native catalog modes, admitted
unit coverage, revision lineage, comparison dispositions, eligible
fallbacks, smoothing attempted and actual changes. Central independently
assesses source-grounded material risk and informative vs neutral
rendering from exact synthetic selected rows and stage texts. The
scope is integration smoke, not representative performance,
independent superiority or full ASR pipeline qualification.

## S4 offline replay/delivery

Runner validates selected source/primary identities, actual connected
units, exact final-bound comparison and catalog/smoothing replay, then
offline continuation with zero model calls, identical rows and checkpoint
bytes, actual SRT and ASS rendering. Preserve admission, synthetic
fixture commitment, screened projection, cost and original private
journal. Report actual full completed modes and exact missing/failed
mode if any. No exporter retry that repeats inference. Do not promote
positive diagnostic outputs to general semantic claims. No waiver of
failed natural 3x wall screen or T screen. Reuse historical risk
findings by their exact evidence, not requalification by rerun.
Fresh-process deployment, representative quality, resource consolidation
and review/merge authorization remain separate.

## S5 evidence and publication

E1 source -> verify-receipts.json + public checks: original head/tree,
retirement child/paths/blobs, effective producer SHA/tree, actual
focused/backend/Studio/import/compile/diff exits, frontend exclusion.
E2 revised policy/off -> verify-receipts.json: actual protected
invariants and successor positive/negative guards, revised ordinary vs
explicit off parity, no obsolete strict default wire requirement.
E3 optional mechanism integrity -> verify-receipts.json plus
smoke-projection.json: actual enabled/disabled config, global/progressive/
reconcile, scope, partial/no-op/unknown, preferred and eligible
fallback, no new text; actual deterministic test coverage.
E4 native smoke/risk -> admission.json, smoke-projection.json and
native-cost.json: actual modes, exact synthetic rows/catalog/choices/
rendered text, request/receipt hashes, actual terminal costs and limits.
Include screened synthetic request preimages and assistant content
from durable checkpoints if needed for Central adjudication, not raw
thought or private paths; preserve originals host-only.
E5 replay/render -> smoke-projection.json plus replay-receipt.json:
actual zero-call continuation, equality, real SRT/ASS output hashes
and text; no inference for export.
E6 preservation -> runtime-lifecycle.json + public preservation:
actual resource/fingerprint, asset identities, GPU samples, owner
checkout and services, native pending/unknown and task-owned restoration.
E7 evidence manifest/friction: exact SHA/size and verified readback.

Public .handoff/issue-73/evidence/slice-9:
summary.json, checks.json, preservation.json, friction.yaml, manifest.json.
Private screened archive RUN/nemovox-73-slice9-evidence.tar.gz (0600):
verify-receipts.json, admission.json, smoke-projection.json,
native-cost.json, replay-receipt.json, runtime-lifecycle.json,
manifest.json. Include actual available artifacts and explicit missing
reasons if blocked. Only synthetic source/translation/request/response
content after actual screening; no private natural media/source/refs,
credentials, runtime config, private paths, raw model reasoning or logs.
Manifest name/criterion/bytes/SHA256/producer+exporter/privacy/limitations
per member; no self-hash. Regular relative unique archive members,
no symlink/traversal/duplicates; verify all hashes/bytes and archive
SHA256, manifest SHA256. Public manifest binds four other public files
and archive commitments. Publish one evidence-only nonforce child of
exact effective head; verify parent/tree/five paths/blob readback.
No blind retries or publication on stale head. If blocked, return
screened archive and actual blocker. Operator attaches archive.
No PR, merge, deployment, activation or closure.

## S6 bounded mechanical remediation

Only demonstrated nonsemantic command/path/import/serialization/adapter
or evidence packaging defects, including clear test fixture shape errors
whose assertion meaning is unchanged. Preserve original failure, exact
diff and successor verification. No semantic policy, guard authority,
source ownership, prompt, schema, scoring, budget, materiality threshold,
stage selection, fallback eligibility or acceptance change. Do not
weaken assertions or delete tests other than exact retirement manifest.
A genuine semantic/provider/source contract failure returns Central
with precise source/observed evidence; continue independent work.
Before live update effective identity after authorized mechanical fix.
After live exporter-only correction with unchanged actual producer and
no new inference. All edits via exact-parent nonforce/readback.

Return SLICE9=COMPLETE_FOR_CENTRAL_ADJUDICATION|PARTIAL|FAIL|BLOCKED|STALE.
Complete means reviewable evidence, not automatic approval. Return E1-E7
actual dispositions/exits, original/effective/producer/exporter SHA/tree,
retirement, exact gate receipts, mode/coverage/selection/smoothing
and semantic risk evidence, actual physical reservations/terminal/cost,
lifecycle/pending and missingness. Include EVIDENCE_PACKET_REQUIRED,
GITHUB_EVIDENCE_ROOT/COMMIT/TREE/PARENT, TESTED_SOURCE_SHA,
EVIDENCE_REQUIRED_ARTIFACTS/INCLUDED_ARTIFACTS/MISSING_ARTIFACTS,
EVIDENCE_PRIVACY_CHECK, EVIDENCE_INTEGRITY_CHECK, EVIDENCE_ARCHIVE_REQUIRED,
PRIVATE_ARCHIVE_ADDS_REQUIRED_EVIDENCE, PRIVATE_ARCHIVE_UPLOAD_REQUIRED,
CENTRAL_REVIEW_ATTACHMENT_REQUIRED, EVIDENCE_ARCHIVE_STATUS/PATH/BYTES/SHA256,
EVIDENCE_MANIFEST, PRIVATE_MANIFEST_SHA256, PUBLIC_MANIFEST_SHA256.
Stop at Central adjudication. No review publication, PR/merge/deployment
or additional inference.

COMMAND_SHAPE_FRICTION:
  encountered=<yes|no>
  events:
    - scenario=<short repository/task scenario key>
      requested_shape=<bounded sanitized requested command>
      effective_shape=<bounded actual command|same-as-requested|unknown>
      rewrite_provenance=<none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown>
      event_kind=<pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other>
      execution_effect=<not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown>
      correction_or_annotation=<bounded correction, decisive error or guard annotation>
      replacement_shape=<successful corrected command|none>
      recipe_reference=<GHDEV-10 recipe key|none>
      resource_reference=<plugin/repository resource|none>
      contract_conflict=<yes|no|uncertain>
      durable_gap_candidate=<yes|no|uncertain>
  omitted_sensitive_values=<yes|no>
COMMANDS_MATCH_HANDOFF=<yes|no>

Zero-event form:
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"

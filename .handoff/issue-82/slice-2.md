# Issue 82 / consolidated slice 2 — local execution contract

## Authority and stopping boundary

Execute the Central-authored implementation and qualification producer at the exact commit/tree/instruction blob in the kickoff. Base main: 70e8387c740d637087a8520e2104c2af38210986. Branch issue/82. Governing AGENTS.md and issue #82 / parent #80 apply. Role: Codex CLI build, host execution and screened evidence publication; no substantive design or source editing. The prospective implementation and plan are frozen: routine shell/path/environment remediation is authorized, including recovery from harmless command-shape errors. Source defects, semantic decisions, or changed criteria go to Central, with independent admissible work continued. Do not change tests, source, configuration, model parameters, plan, provider, corpus or gate. Do not modify the primary checkout, deploy, start unrelated services, acquire new media, create PRs, merge, close issues or force-push. Do not rerun prior archive preparation or historical inference. No new natural-control search in this slice: prior inventory found no eligible independent controls. All six historical archives admitted; retain previous evidence without repeating it.

## T1. Admit source, isolate execution and preserve receipts

Use explicit RTK proxy from first applicable call (prior hook required it), Bash child commands with set -euo pipefail, or equivalent verified direct invocation if actual harness does not require RTK. Record actual harness/version, Python executable/version, repository identity, command, cwd, exit, output paths and time. Preserve raw evidence, not filtered test summaries. Never run a command whose resolved identity differs from kickoff. Substitute kickoff values for EXPECTED, EXPECTED_TREE, INSTRUCTION_BLOB. Resolve PLAN_SOURCE from kickoff path (ordinary relocation of the identical file permitted). Use absolute paths; do not assume login shell state. Save variables to a private session file or maintain one shell session. Example setup (run in Bash, not a fish shell; define kickoff values first):

~~~bash
set -euo pipefail
umask 077
OWNER=/workspace/nvidia-transcribe
BASE=70e8387c740d637087a8520e2104c2af38210986
cd "$OWNER"
test "$(git rev-parse --show-toplevel)" = "$OWNER"
git remote get-url origin
# Verify origin is fvanevski/nemovox before proceeding.
git fetch origin refs/heads/issue/82
test "$(git rev-parse FETCH_HEAD)" = "$EXPECTED"
test "$(git rev-parse "$EXPECTED^{tree}")" = "$EXPECTED_TREE"
test "$(git rev-parse "$EXPECTED:.handoff/issue-82/slice-2.md")" = "$INSTRUCTION_BLOB"
SCRATCH=$(mktemp -d /tmp/nemovox-82-s2.XXXXXXXX)
EVIDENCE="$SCRATCH/evidence"
V="$EVIDENCE/verify"
WT="$SCRATCH/worktree"
mkdir -p "$V"
git status --porcelain=v1 --untracked-files=normal > "$V/owner-before.txt"
git worktree add --detach "$WT" "$EXPECTED"
EXEC=$(git -C "$WT" rev-parse HEAD)
test "$EXEC" = "$EXPECTED"
PY="$OWNER/.venv/bin/python"
STUDIO_PY="$OWNER/.venv-studio/bin/python"
PLAN="$EVIDENCE/frozen-inputs.json"
cp -- "$PLAN_SOURCE" "$PLAN"
printf '%s  %s\n' bcc0f759b5c44e3161725c75207940e6b7eef2eda350eb7a3dd189b764dc3a0a "$PLAN" | sha256sum -c -
test "$(wc -c < "$PLAN")" -eq 537664
cd "$WT"
export PYTHONPATH="$WT/src:$WT"
export PYTHONDONTWRITEBYTECODE=1
git diff --name-status "$BASE"...HEAD > "$V/candidate-paths.txt"
git diff --binary "$BASE"...HEAD > "$V/candidate.patch"
git status --porcelain=v1 > "$V/worktree-before.txt"
test ! -s "$V/worktree-before.txt"
~~~

Verify plan contains inputs only, never put it in the Git tree. Do not request the Central-only rubric or expose answer keys. No private registry/config copies in evidence. Verify executable identities using actual imports and interpreter versions; record all in private evidence. If any identity mismatch, stop dependent work and report STALE or PARTIAL_BLOCKED.

## T2. Deterministic exact-head qualification

Prior trusted Actions dispatch was policy-denied, no authorized exact-head run was observed at the implementation head. Use repository-native local fallback unless complete exact-head trusted Verify evidence is supplied and independently checked for the affected criteria. Reuse prior unchanged frontend evidence; no frontend source/build-contract change. Use this helper in the admitted Bash session to retain actual exit and output without masking failure:

~~~bash
runcheck() {
  local name="$1" rc=0
  shift
  printf '%q ' "$@" > "$V/$name.command"
  printf '\n' >> "$V/$name.command"
  if "$@" > "$V/$name.log" 2>&1; then rc=0; else rc=$?; fi
  printf '%s\n' "$rc" > "$V/$name.exit"
  printf '%s: %s\n' "$name" "$rc"
  return "$rc"
}
runcheck primary-import "$PY" -c 'import sys,pathlib,nvidia_transcribe.grounded_realization as g,nvidia_transcribe.realization_investigation as r,scripts.qualify_grounded_realization as q; print(sys.executable,sys.version); print(g.__file__,r.__file__,q.__file__); assert all(pathlib.Path(m.__file__).resolve().is_relative_to(pathlib.Path.cwd().resolve()) for m in (g,r,q))' || :
runcheck studio-import "$STUDIO_PY" -c 'import sys,pathlib,nvidia_transcribe.grounded_realization as g,nvidia_transcribe.realization_investigation as r,scripts.qualify_grounded_realization as q; print(sys.executable,sys.version); print(g.__file__,r.__file__,q.__file__); assert all(pathlib.Path(m.__file__).resolve().is_relative_to(pathlib.Path.cwd().resolve()) for m in (g,r,q))' || :
runcheck whitespace git diff --check "$BASE"...HEAD || :
runcheck compile "$PY" -m compileall -q src scripts tests || :
runcheck primary-focused "$PY" -m pytest -ra tests/test_grounded_realization.py tests/test_recording_review.py tests/test_translation_review.py tests/test_semantic_processing.py tests/test_prepare_realization_evidence.py || :
runcheck studio-focused "$STUDIO_PY" -m pytest -ra tests/test_studio_api.py tests/test_studio_export_api.py tests/test_offline_rerender.py || :
runcheck primary-full "$PY" -m pytest -m 'not gpu' -ra || :
runcheck studio-full "$STUDIO_PY" -m pytest -m 'not gpu' -ra || :
runcheck plan-check "$PY" -m scripts.qualify_grounded_realization check --root "$WT" --commit "$EXEC" --plan "$PLAN" || :
~~~

The || : is solely to continue independent checks, not to waive a failing exit. Inspect every .exit and full failure/skip evidence. Import or source identity failure blocks affected tests. All required exits must be zero and coverage meaningful before live dispatch. Report actual counts/skips and reasons. Do not manufacture clean output. The check action validates the frozen plan without native dispatch. In case of a Central defect, retain traceback and smallest reproducible evidence, no source/test edits or live run. Continue independent evidence. Ordinary environment problems may be resolved without changing candidate or model semantics.

## T3. One prospectively frozen diagnostic campaign

This is the final bounded empirical investigation for the present admitted inputs; not production promotion, a new acquisition experiment, or an assertion of independent natural qualification. Eleven cases: eight exposed authenticated retained #81 allocations and three authored controlled text cases. Derived single-owner comparison payloads preserve source, owned allocation, prior evidence and context while withholding historical outcome/candidate terms and foreign candidate English. Arms:
- Existing source-first and grounded generation with same generation controls, then same comparison for both (44 maximum).
- Fixed-candidate selection comparisons on five cases (10 maximum).
- Early typed evidence available vs withheld during generation on two cases; same full evaluation later (4 maximum).
- At most three repairs in frozen case order, requiring distinct candidates and actual explicit dual bound material vetoes, source reference and no eligibility conflicts; one new complete allocation and one separate comparator evaluation (6 maximum). No recursive or implicit repair; rejected/invalid/duplicate/unknown/deferred repair cannot lift prior vetoes. Research diagnostic admission only, no production writes.

Freeze identity/criteria before dispatch. Physical request ceiling 64; max output allowance 8192, thinking 2048 xhigh, per-attempt timeout 180 s; uncached work tokens <= 1,000,000, native wall <= 1500 s, campaign elapsed <= 2100 s. Measured cost/time gates checked before each new dispatch and at end; a final in-flight call can cross a measured ceiling, report nonpass, do not retry. No timeout wrapper that kills a pending attempt. No favorable resampling, extra inference, guessed terminal, replay of unknown. Retain failed/partial/unknown receipts. Current runtime/registry identity is admitted and checked throughout; use only the existing owner-bound model manager. Check GPU availability and existing local registry without changing it. Resolve NEMOVOX_MODEL_RESOURCES if set, otherwise /workspace/nvidia-transcribe/configs/model-resources.local.json. Resolve relative environment paths against OWNER, not WT; honor existing NEMOVOX_LIFECYCLE_CONFIG. Never export secrets to logs. If unavailable, mark blocked rather than use another model. Record selected device and safe telemetry before/after.

Only after T1/T2 pass, run once:

~~~bash
cd "$WT"
export PYTHONPATH="$WT/src:$WT"
runcheck live "$PY" -m scripts.qualify_grounded_realization run --root "$WT" --commit "$EXEC" --plan "$PLAN" --registry "$REGISTRY" --output "$EVIDENCE/run" --confirm-live || :
~~~

If exit zero and summary DIAGNOSTIC_COMPLETE, authenticate all existing run-file digests before and after the following (only replay.json may be added), including hidden files:

~~~bash
runcheck replay "$PY" -m scripts.qualify_grounded_realization replay --root "$WT" --commit "$EXEC" --plan "$PLAN" --output "$EVIDENCE/run" || :
~~~

No full replay on a partial campaign; preserve actual receipts instead. Never delete or bypass native in-flight journal or terminal records. Confirm resource release only from actual lifecycle receipt and telemetry. A failed/unknown dispatch is not authority to launch another campaign. No independent language grading by local agent. Central will assess actual English against source and actual supplied evidence, before reading rationales; material gain required, zero new material regressions, ambiguity explicit; synthetic and exposed results remain diagnostic. Measure cost on all complete matched generation/evaluation pairs (grounded/control uncached work, native wall, dispatch wall); prospective diagnostic utility screen work ratio <=1.5 and each wall ratio <=2, report repair/early/fixed costs separately. Missing pair means incomplete comparison, not zero. No production acceptance from ratios, self-reported preference, or mock tests. No exact receipt-reuse benefit claim from availability contrast.

## T4. Evidence, disposition and publication

Preserve private original inputs, verification logs/exit/commands, candidate patch, source/runtime admission, run directory including all native intent/terminal journals (hidden files), receipts, results, summary, cost, lifecycle, replay, telemetry, command-shape friction and any terminal error. Do not copy entire model server logs or secrets, media, weights, venv, unrelated directories, registry or lifecycle configuration. Confirm plan unchanged, exact executing HEAD/tree, source files unmodified and owner status unchanged; record git status and compare owner-before. Do not clean user state. Keep scratch until Central accepts. A local source defect is not delegated substantive development.

Before publication, write private friction.yaml using the canonical schema below. Seal the curated EVIDENCE root into a new private tar.gz under SCRATCH, with a manifest listing every payload relative path, byte count and SHA256; no absolute paths, symlinks, special files, duplicate paths or path escape. Include manifest separately (not self-hashed). Mode 0600. Reopen archive, verify actual members, bytes and hashes against manifest and archive SHA; include count/size. Use ordinary Python standard library tarfile/hashlib/json or equivalent, no new dependencies. Inspect inventory and privacy before sealing. Only four screened JSON/YAML files may be published on issue/82 under .handoff/issue-82/evidence/slice-2/: summary.json, checks.json, friction.yaml, manifest.json (manifest of other three). Screened summary: executed SHA/tree, plan SHA, criterion states, test counts/exits, counts of completed cases, native attempts/cost, replay/resource release status, actual aggregate matched cost ratios if admissible, repair trigger/attempt/diagnostic admission counts, natural controls zero, private archive digest/manifest digest/size/count, unresolved work. No text candidates, source/dialogue, raw model replies, case/owner IDs, paths to private files, host secrets, registry contents or rubric in public files. checks.json binds actual log hashes and exit codes and source identity. Friction public projection omits sensitive values. Do not assert Central semantic acceptance.

Publish evidence-only commit on the same branch using exact-parent guard. Verify before any mutation and no unexpected changed paths. In isolated WT, after sealing (ensure generated caches are not staged):
~~~bash
cd "$WT"
test "$(git rev-parse HEAD)" = "$EXEC"
test "$EXEC" = "$EXPECTED"
test "$(git ls-remote --refs origin refs/heads/issue/82 | awk '{print $1}')" = "$EXEC"
git add -- .handoff/issue-82/evidence/slice-2/summary.json .handoff/issue-82/evidence/slice-2/checks.json .handoff/issue-82/evidence/slice-2/friction.yaml .handoff/issue-82/evidence/slice-2/manifest.json
git diff --cached --name-only
# Verify exactly four approved paths and screened contents before commit.
git commit -m 'Record issue 82 slice 2 qualification evidence'
CARRIER=$(git rev-parse HEAD)
test "$(git rev-parse "$CARRIER^")" = "$EXEC"
git push origin "$CARRIER:refs/heads/issue/82"
~~~
If uncertain push, inspect remote first, never blindly retry. Authoritative readback via ls-remote/fetch exact ref, verify carrier SHA/tree/parent and exact four-file inventory and file hashes. If ref advanced unexpectedly, no overwrite/rebase; return STALE with private evidence. Record publication friction after seal in handback, not by repeating campaign.

Terminal states: PARTIAL_BLOCKED_NATURAL when deterministic and diagnostic execution/replay complete but natural-control qualification and Central assessment remain; PARTIAL_BLOCKED for missing prerequisite/incomplete receipt; FAIL for deterministic/qualification failure; STALE for source/ref identity mismatch. No overall PASS or promotion. Return criterion matrix: A1 affected source/ownership/default tests; A2 controlled representation, early availability, actual outputs; A3 fixed selector and material assessment (Central pending); A4 repair eligibility/atomicity/terminal/replay; A5 exact-head verification; A6 measured costs; A7 provenance, source preservation and lifecycle; A8 independent natural controls (blocked). Bind each to actual artifact, observed command/receipt, execution identity and privacy. Preserve original failed results. Return executing SHA/tree, actual harness, test counts/exits, plan digest, run/receipt counts and costs, terminal state, blockers, archive path/hash/manifest hash/size/count and carrier URL/readback. Ask operator to upload the private archive to Central; do not publish private payloads. Do not launch follow-on slice.

## COMMAND_SHAPE_FRICTION (required, including recovered events)

~~~yaml
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
~~~

If events occurred set encountered yes; for each event supply scenario, requested_shape, effective_shape (or same-as-requested/unknown), rewrite_provenance (none/rtk_opencode_hook/shell_or_alias/other_harness_hook/unknown), event_kind (pre_execution_rejection/execution_failure/successful_recovery/guard_annotation/harness_rewrite/runtime_misbinding/interface_discovery/other), execution_effect (not_executed/executed_failed/executed_succeeded/recovered_after_retry/unknown), correction_or_annotation, replacement_shape (or none), recipe_reference (or none), resource_reference (or none), contract_conflict (yes/no/uncertain), durable_gap_candidate (yes/no/uncertain). Record corrected commands and guard annotations, actual recovery, and post-seal events in handback. Set COMMANDS_MATCH_HANDOFF accurately; harmless correction does not itself invalidate execution evidence. Redact sensitive values and mark omission.

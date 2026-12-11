# Issue #82 — slice 3 execution contract (controlled evidence diagnostics)

## Authority and bounded objective

Repository fvanevski/nemovox; branch issue/82; accepted main 70e8387c740d637087a8520e2104c2af38210986; prior adjudicated research head d284aed5937ec079706a71051e9c112c993ed46f. The kickoff supplies the final exact executing SHA, tree and this instruction blob. Treat those as authoritative, not the latest arbitrary branch content. AGENTS.md and issues #80/#82 govern. This is the final planned, mechanism-targeted research campaign: controlled evidence exploitation, independent candidate adequacy, incremental repair utility. The slice-2 negative results, authenticated evidence, and independent natural-control gap remain intact. Neither the previous nor current experimental mechanisms are approved for production promotion. No source acquisition, media inference, new model, service replacement, production configuration, natural-corpus search or broad acquisition experiment. Do not reproduce prior campaigns.

LOCAL_AGENT_PRIMARY=build (Codex CLI host execution and bounded evidence-carrier publication).
MECHANICAL_REMEDIATION=forbidden for candidate source, tests, fixtures and rubric.
REMOTE_UPDATE=allowed solely for the four explicitly authorized evidence-carrier files after exact-head admission.
No substantive repository development is delegated. Resolve ordinary shell/path/permissions/tool/environment invocation errors within existing authorized environment; do not change dependency versions, install substitute environments, edit the candidate, alter model or lifecycle settings, suppress tests, override gates, or change criteria. Escalate genuine code defects, unavailable prerequisites, authority conflicts or runtime identity drift; finish independent admissible evidence. No PR, merge, deployment, activation, issue closure or new research phase.

## Frozen identity and design

Download/input location is supplied in kickoff. Input filename nemovox-issue82-slice3-frozen-inputs.json; size 27086 bytes; SHA-256 77125e1a94fc96cc7495e67a8f53b4343af969a70568412bc4deb9771b0598ae. Central-only scoring rubric SHA-256 7080c32c8c780d825033578d7109880e40218fad9e7612dfa7634eb7cc2027f8. The rubric is deliberately not supplied to the agent or inference process; never seek, construct, import, or include it. Neither frozen file belongs on GitHub.

12 newly authored allocations, six controlled pairs spanning FR/ZH/JA. Synthetic injected observation provenance binds fixtures, not actual captured frames, acquired audio, specialist inference or independent natural data. Pair manipulations: independent acoustic reading; derived English; partial literal; frame identity; connected allocation literal; ambiguity-resolving literal. A = existing diagnostic generation with raw evidence, B = compact replacement representation only, C = B plus explicit authority guidance. A/B and B/C isolate their intended changed dimensions; four prospectively selected C/mask comparisons remove the target primary English only. Six fixed candidate pairs compare existing preferred contract and explicit per-candidate absolute adequacy on the same evidence/candidates. New adequacy contract distinguishes defensible, materially defective, evidence unresolved, and gates preference on actual eligible alternatives. Actual valid both-materially-defective dispositions with bound semantic defects and distinct prior allocations nominate up to three repair comparisons, in frozen case order. Targeted and fresh arms use same primary-masked evidence; targeted receives the actual prior failed alternatives and bound assessment; fresh does not. Both use same independent-of-prior-alternatives one-candidate evaluator contract. No oracle nomination; do not force repair, resample, add calls or evaluate malformed/duplicate replacements. A predeclared fresh control can match an earlier generation request; it is an experimental control, never a retry after an unknown attempt. Same-model evaluation is a diagnostic signal, not independent source truth.

52 mandatory dispatches (36+4+12), up to 12 conditional dispatches, absolute ceiling 64; max 3 repair cases, 8192 output cap, thinking 2048, xhigh, temperature 0, timeout 180s, work 1000000 uncached prompt + output tokens, native wall 1500s, campaign elapsed 2100s including release. Producer checks ceilings before dispatch and on settlement; a settled overrun is a failed ceiling, not permission to trim history. No retries or another campaign. Runtime must match previously admitted 0c2e2a7914b1e45594362f0356e1cd7107857f5fb94896449876b79bf3c36598; engine binary-to-source identity remains UNVERIFIED. Do not claim independently verified binary build lineage.

Central will score actual English before rationale where practical using frozen source-relative material relations and permissible uncertainty, independently of model selections. For A/B and B/C (each 12 allocations), mask/C (4 allocations), at least one material gain and zero new material regressions in that contrast; six pair sensitivities and protected controls reported separately. Fixed adequacy: compare actual per-candidate classifications, unassessed control candidates remain unassessed, actual selection and repair nomination separate; at least one improved adverse pair and zero new material regressions, false admissions, false vetoes on defensible alternatives, or repair on adequate tie or unresolved-only pair. Repair: targeted vs fresh on actual eligible complete pairs, independently defensible new allocation and at least one material gain with zero new harms; no eligible opportunity = inconclusive, ties = no demonstrated incremental benefit. Report missing/invalid outputs, no favorable resampling. Cost per matched contrast: work ratio <=1.5, native and dispatch wall ratios <=2.0; this is a separate diagnostic screen, not semantic proof. No independent natural controls in this campaign. Original natural and production gates stay unchanged, even if all synthetic results succeed.

## T1 — exact admission and isolated execution

Use existing Codex CLI/RTK invocation route (rtk proxy bash -ec for raw commands where applicable); if harness is changed use authenticated current equivalent. Preserve full command outputs, exit codes, and guard annotations. Use bash. Verify actual launch directory /workspace/nvidia-transcribe and origin identifies fvanevski/nemovox. In commands below EXEC, TREE, INSTR_BLOB and PLAN_SOURCE are literal values from authenticated kickoff, not values to discover or substitute from another branch. Record harness/RTK versions and actual command shape; failure in optional version observation does not establish a source failure.

```bash
set -euo pipefail
umask 077
OWNER=/workspace/nvidia-transcribe
BASE=70e8387c740d637087a8520e2104c2af38210986
PRIOR=d284aed5937ec079706a71051e9c112c993ed46f
cd "$OWNER"
git remote get-url origin
git fetch origin refs/heads/issue/82
test "$(git rev-parse FETCH_HEAD)" = "$EXEC"
test "$(git cat-file -t "$EXEC")" = commit
test "$(git rev-parse "$EXEC^{tree}")" = "$TREE"
test "$(git rev-parse "$EXEC:.handoff/issue-82/slice-3.md")" = "$INSTR_BLOB"
SCRATCH=$(mktemp -d /tmp/nemovox-82-s3.XXXXXXXX)
chmod 700 "$SCRATCH"
EVIDENCE="$SCRATCH/evidence"
WT="$SCRATCH/worktree"
mkdir -p "$EVIDENCE"
git status --porcelain=v1 --untracked-files=all > "$EVIDENCE/owner-before.status"
git worktree add --detach "$WT" "$EXEC"
git -C "$WT" rev-parse HEAD
git -C "$WT" rev-parse HEAD^{tree}
test "$(git -C "$WT" rev-parse HEAD)" = "$EXEC"
test "$(git -C "$WT" rev-parse HEAD^{tree})" = "$TREE"
test -z "$(git -C "$WT" status --porcelain=v1 --untracked-files=all)"
git -C "$WT" diff --name-status "$PRIOR" "$EXEC" > "$EVIDENCE/slice3-paths.txt"
git -C "$WT" diff --binary "$PRIOR" "$EXEC" > "$EVIDENCE/slice3.patch"
PLAN="$EVIDENCE/nemovox-issue82-slice3-frozen-inputs.json"
cp -- "$PLAN_SOURCE" "$PLAN"
test "$(wc -c < "$PLAN")" -eq 27086
printf '%s  %s\n' 77125e1a94fc96cc7495e67a8f53b4343af969a70568412bc4deb9771b0598ae "$PLAN" | sha256sum -c -
PY="$OWNER/.venv/bin/python"
STUDIO_PY="$OWNER/.venv-studio/bin/python"
test -x "$PY" && test -x "$STUDIO_PY"
REGISTRY="${NEMOVOX_MODEL_RESOURCES:-$OWNER/configs/model-resources.local.json}"
REGISTRY=$(realpath -e -- "$REGISTRY")
cd "$WT"
export PYTHONPATH="$WT/src:$WT"
export PYTHONDONTWRITEBYTECODE=1
export NEMOVOX_MODEL_RESOURCES="$REGISTRY"
```

If actual input is relocated, identify it by exact size and digest, not filename alone; no substitute fixtures. Resolve existing relative registry/lifecycle paths against OWNER before entering WT; preserve effective settings, no service intervention. Do not publish host configuration or credentials. Keep all session variables in actual command context or record/reuse private resolved paths; shell state does not persist across arbitrary tool calls.

## T2 — deterministic qualification

Reuse slice-2 accepted 302 primary/97 Studio focused, 1073 each full CPU and unchanged frontend base Verify for unchanged behavior, but run new exact-head CPU qualification before live inference. Current slice-3 source delta adds only three diagnostic files; confirm exact changed paths plus this handoff. Verify trusted workflow/profile unchanged relative to accepted base; prior dispatch was policy-denied, do not bypass; local full Verify fallback is admitted for unchanged trusted CPU authority, not a candidate script self-certifying semantic utility.

Run from WT under the above environment; preserve separate logs/exits/command records in EVIDENCE; continue independent deterministic checks after a failure. Example log helper (does not turn failures into success):

```bash
runcheck() {
  local name="$1" rc
  shift
  printf '%q ' "$@" > "$EVIDENCE/$name.command"
  printf '\n' >> "$EVIDENCE/$name.command"
  if "$@" > "$EVIDENCE/$name.log" 2>&1; then rc=0; else rc=$?; fi
  printf '%s\n' "$rc" > "$EVIDENCE/$name.exit"
  return "$rc"
}
runcheck primary-version "$PY" --version || :
runcheck studio-version "$STUDIO_PY" --version || :
runcheck import-primary "$PY" -c 'import nvidia_transcribe.controlled_realization as m; print(m.__file__)' || :
runcheck import-studio "$STUDIO_PY" -c 'import nvidia_transcribe.controlled_realization as m; print(m.__file__)' || :
runcheck whitespace git diff --check "$BASE"...HEAD || :
runcheck compile "$PY" -m compileall -q src scripts tests || :
runcheck focused "$PY" -m pytest -q tests/test_controlled_realization.py tests/test_grounded_realization.py tests/test_recording_review.py tests/test_translation_review.py tests/test_semantic_processing.py tests/test_prepare_realization_evidence.py || :
runcheck primary-full "$PY" -m pytest -q || :
runcheck studio-full "$STUDIO_PY" -m pytest -q || :
runcheck frozen-plan "$PY" scripts/qualify_controlled_realization.py check --root "$WT" --commit "$EXEC" --plan "$PLAN" || :
```

Inspect actual logs and exit receipts, confirm both imports resolve inside WT, tests collected and ran, no unexplained skips/deselection. Verify all required zero exits, no source/tree change, no unsupported test discovery, and frozen-plan admission before live. Use actual repository-native command profile if previous qualified full-suite command differs only in equivalent options; record correction. Do not weaken gates to obtain pass. No GPU test inference during CPU checks.

## T3 — one native campaign and zero-call replay

Only after T1/T2 pass, collect pre-run GPU telemetry using same read-only host query as prior accepted slice-2; preserve device memory/status before/after, no unrelated GPU process intervention. Inspect resource admission without dumping registry contents. Use one fresh output root, never precreate run/ or reuse previous run directory. Execute once:

```bash
runcheck gpu-before nvidia-smi --query-gpu=index,memory.free,memory.used --format=csv,noheader,nounits || :
test ! -e "$EVIDENCE/run"
runcheck campaign "$PY" scripts/qualify_controlled_realization.py run --root "$WT" --commit "$EXEC" --plan "$PLAN" --registry "$REGISTRY" --output "$EVIDENCE/run" --confirm-live
```

A nonzero campaign exit is not permission to retry. Preserve partial and hidden journal files, original output and any failure; read actual resource release state, collect post-telemetry and complete handback even if blocked. Unknown dispatched attempt is terminal for live campaign. Do not remove/replay unknown intent or claim nonexistent responses. Runtime drift/identity failure before dispatch means no execution; report mismatch and actual evidence, not a configuration edit. For successful campaign only, verify no in-flight attempt remains, record pre-replay file hashes for every run file (including hidden files), run offline replay once and compare original file hashes/inventory; only replay.json may be added:

```bash
runcheck gpu-after nvidia-smi --query-gpu=index,memory.free,memory.used --format=csv,noheader,nounits || :
(cd "$EVIDENCE/run" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$EVIDENCE/run-before-replay.sha256"
runcheck replay "$PY" scripts/qualify_controlled_realization.py replay --root "$WT" --commit "$EXEC" --plan "$PLAN" --output "$EVIDENCE/run"
(cd "$EVIDENCE/run" && sha256sum -c "$EVIDENCE/run-before-replay.sha256") > "$EVIDENCE/replay-integrity.log"
(cd "$EVIDENCE/run" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$EVIDENCE/run-after-replay.sha256"
```

Compare inventories (only replay.json extra), source identities and producer replay receipt (zero calls, result and plan digests, actual costs, physical attempt identities, complete/missing pairs and matched_costs). A structurally invalid terminal is retained as a failed/invalid diagnostic, not rerun or omitted. Cost completeness is not linguistic validity. Record actual arm statuses, fixed preference and adequacy counts, unassessed vs abstention, eligible/attempted repairs, target/fresh results/admissions/invalids and conditional calls skipped. Do not grade semantic success locally or imply natural-control qualification. Independently reconcile cost ledger, physical call inventory and lifecycle receipts. Record source/tree, owner status before/after, clean candidate source before any evidence staging, and explicit owned resource release. Handle blocked case via T4 with all available evidence. No exact-head source mutation.

## T4 — evidence, delivery and terminal state

Criterion-evidence matrix (record actual paths, hashes, execution identity and criterion disposition):
- A1 source, ownership and prior unchanged behavior: exact head/tree, import paths, changed paths, raw test/compile/whitespace/plan logs and exits; private raw evidence; public-safe counts.
- A2 controlled generation: frozen plan, actual A/B/C and mask request/terminal pairs, six controlled pairs, all 12 case results, invalid/missing outputs, producer/replay contrast identity. Private; only aggregate completeness public. Central source-relative scoring pending.
- A3 independent adequacy: actual six fixed candidate comparisons, selection/eligibility/veto/abstention states, source/evidence invariance, actual valid/invalid states. Private raw; aggregate statuses only public.
- A4 repair: eligible trigger, attempted case order and bound defects, actual two generation/evaluator arms, explicit fallback, identical evaluator contract, omitted/invalid calls, durable intent/terminal receipts and zero-call replay. Private raw; aggregate outcomes only public.
- A5 Verify: exact-head native full CPU suites both interpreters and focused regressions, unchanged workflow/consumer evidence reuse, raw logs/exits and hashes. Public-safe counts only.
- A6 cost: per-arm actual request count, uncached prompt/output work, native/dispatch and total elapsed, matched pair cost screen, missing pair counts, ceilings and actual native identities. Private raw; aggregate measurements public.
- A7 provenance/lifecycle: actual runtime/registry digests, owned release and telemetry, clean source/worktree and owner unchanged, archive and publication identity. Private runtime details; screened summary only.
- A8 natural controls: zero, BLOCKED_NATURAL; no synthetic substitution or production admission.

Before seal, retain corrected command diagnostics, private tool/harness metadata, raw logs and command/exit records, plan and patch, actual native admission, all receipts including hidden journals, results, cost, replay, lifecycle, summary and integrity receipts. No model weights, media, private rubric, unrelated logs, registry contents, secrets, venv/cache, symlink/special files. No full host environment dump. Keep candidate source out of archive except exact relevant diff. Create manifest covering every payload relative path/size/SHA256 (manifest itself excluded). Use stdlib tarfile/hashlib or equivalent established slice-2 packaging procedure, only safe regular files, relative normalized unique paths, no traversal or symlink following; tar.gz mode 0600 at "$SCRATCH/nemovox-issue82-slice3-private.tar.gz". Read archive back and verify every payload/member exactly against manifest and actual bytes; record archive size/SHA, manifest SHA, payload count, verification outcome. Preserve archive on host; operator delivers via Central chat upload. Do not publish raw dialogue, fixture input, request/response or reasoning on GitHub.

Publish only .handoff/issue-82/evidence/slice-3/{summary.json,checks.json,friction.yaml,manifest.json}. summary = screened execution identity, criterion states, counts/costs, limitations, private archive identity; checks = actual command/test dispositions with referenced evidence digests and no private paths/text; friction = screened canonical block; manifest = size/hash of three public payload files. Do not stage any other file. Verify exact expected parent, status and staged names/content, then one evidence-only commit with ordinary non-force push to issue/82. Before push verify live ref still equals EXEC (git ls-remote --refs origin refs/heads/issue/82, check command success then exact value); if mismatched stop STALE, return archive without push. Commit from detached WT, no primary checkout change. After push fetch/read live ref and verify remote exact carrier, direct parent EXEC, tree, four-path delta, each blob/hash. If push ambiguous inspect durable remote before any retry; no blind replay, force-push, rebase or reset. Do not alter already sealed original evidence to capture later publication; return post-seal publication receipt separately with carrier identity and archive digest. If publication blocked still return private archive and exact blocker.

Terminal states: PARTIAL_BLOCKED_NATURAL if diagnostic run and deterministic/replay/integrity/required delivery complete, with Central semantic assessment pending and natural evidence absent; BLOCKED/STALE/FAIL with precise boundary otherwise. No implementation acceptance or semantic PASS inferred from diagnostic completion. Never launch another live experiment. Return actual harness, execution/candidate/parent/carrier SHA/tree, tests, runtime/plan identities, criteria matrix, actual call/cost/lifecycle data, repair statuses, archive path/SHA/manifest SHA/size/count, and canonical friction. Include exact remaining blocker and whether new inference dispatched.

COMMAND_SHAPE_FRICTION (report actual values; empty events when none):
```yaml
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
```
For each event include scenario, requested_shape, effective_shape, rewrite_provenance, event_kind, execution_effect, correction_or_annotation, replacement_shape, recipe_reference, resource_reference, contract_conflict, durable_gap_candidate. Include recovered and post-seal events; redact sensitive values only. Use actual values, not placeholders. Preserve the substantive execution outcome separately from friction. Stop after evidence handback.

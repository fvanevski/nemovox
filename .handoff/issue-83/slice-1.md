# Issue #83 slice 1 — matched frozen delivery qualification

Repository fvanevski/nemovox; branch issue/83; governed by #80 and #83. Base/control 70e8387c740d637087a8520e2104c2af38210986, tree 658e2397d9a61be8e60013967402288d30fcbd41. #81/#82 closed as nonpromotion; do not merge or replay them. The authenticated kickoff supplies EXEC, TREE, INSTR_BLOB. This file and current AGENTS.md govern. Primary build (Codex CLI remote inference; Antigravity interchangeable). Handing this contract to the agent is operator authorization for all declared steps and mutations. No repeat approval. No PR, merge, deploy/promotion, close, service restart, model download, upstream inference, production output mutation, new global settings or unrelated remediation.

SEMANTIC_REMEDIATION=forbidden
MECHANICAL_REMEDIATION=allowed
REMOTE_UPDATE=allowed
SOURCE_REMOTE_UPDATE=allowed
EVIDENCE_REMOTE_UPDATE=allowed
EVIDENCE_ROOT=.handoff/issue-83/evidence/slice-1
EVIDENCE_PACKET_REQUIRED=yes
EVIDENCE_ARCHIVE_REQUIRED=yes
PRIVATE_ARCHIVE_UPLOAD_REQUIRED=yes
INDEPENDENT_PR_REVIEW=central-owned

## T1 — Exact identity and isolated execution

DONE: branch/base/source/instruction, runtime and scratch identities match. Use Bash and current first-command RTK route (Codex: rtk proxy bash -ec for raw commands if required by actual live route; otherwise native Bash; no permission bypass). Native Git/source first; Serena targeted symbols, GitNexus freshness-checked dependency questions only, Probe supplementary; no unrelated index or memory operations. Persist bindings across invocations or repeat them. EXEC/TREE/INSTR_BLOB are exact kickoff values, not inferred from another head. Confirm origin identifies fvanevski/nemovox (do not print credentials). Execute in authorized host shell, fail on identity mismatch:

    OWNER=/workspace/nvidia-transcribe
    BASE=70e8387c740d637087a8520e2104c2af38210986
    BASE_TREE=658e2397d9a61be8e60013967402288d30fcbd41
    PY="$OWNER/.venv/bin/python"
    STUDIO_PY="$OWNER/.venv-studio/bin/python"
    test "$(git -C "$OWNER" rev-parse --show-toplevel)" = "$OWNER"
    git -C "$OWNER" fetch origin refs/heads/issue/83
    test "$(git -C "$OWNER" rev-parse FETCH_HEAD)" = "$EXEC"
    test "$(git -C "$OWNER" cat-file -t "$EXEC")" = commit
    test "$(git -C "$OWNER" rev-parse "$EXEC^{tree}")" = "$TREE"
    test "$(git -C "$OWNER" rev-parse "$EXEC:.handoff/issue-83/slice-1.md")" = "$INSTR_BLOB"
    git -C "$OWNER" show "$EXEC:.handoff/issue-83/slice-1.md"
    git -C "$OWNER" fetch origin refs/heads/main
    test "$(git -C "$OWNER" rev-parse FETCH_HEAD)" = "$BASE"
    test "$(git -C "$OWNER" rev-parse "$BASE^{tree}")" = "$BASE_TREE"
    umask 077
    SCRATCH=$(mktemp -d /tmp/nemovox-issue83-s1-XXXXXXXX)
    WT="$SCRATCH/candidate"
    CONTROL="$SCRATCH/control"
    mkdir "$SCRATCH/private" "$SCRATCH/private/renders" "$SCRATCH/public"
    git -C "$OWNER" worktree add --detach "$WT" "$EXEC"
    git -C "$OWNER" worktree add --detach "$CONTROL" "$BASE"
    test "$(git -C "$WT" rev-parse HEAD)" = "$EXEC"
    test "$(git -C "$CONTROL" rev-parse HEAD)" = "$BASE"
    git -C "$WT" status --porcelain
    git -C "$CONTROL" status --porcelain
    test -x "$PY" && test -x "$STUDIO_PY"

No owner checkout changes, source env, config, services or outputs. No .env sourcing for CPU-only frozen render; if an authenticated test dependency requires environment source, reassert scratch/worktree/PYTHONPATH afterwards without printing secrets. A ref mismatch is STALE, preserve evidence. Fresh scratch via mktemp; no recursive cleanup. Record actual harness, interpreter, ffmpeg, libass and font identity. No GPU work.

## T2 — Deterministic validation and integration repair

DONE: new focused and affected consumer tests pass, and exact-head repository Verify satisfied via Central Actions or admissible fallback. Run from candidate root with explicit import identity. Capture commands/cwd/exit/output separately; no fabricated PASS. Central owns workflow dispatch and readback. If kickoff reports available pending/green equivalent CI, run focused local host libass/receipt/offline tests below and skip duplicate full CPU suite; if Central reports CI unavailable or failed for infrastructure, use both interpreters for fallback unless an equivalent authenticated receipt materializes. A candidate source failure is not an infrastructure waiver.

    cd "$WT"
    PYTHONPATH=src:. "$PY" -c 'from pathlib import Path; import nvidia_transcribe, scripts.evaluate_display_schedule as e; root=Path.cwd(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(root/"src"); assert Path(e.__file__).resolve().is_relative_to(root/"scripts")'
    PYTHONPATH=src:. "$STUDIO_PY" -c 'from pathlib import Path; import nvidia_transcribe, scripts.evaluate_display_schedule as e; root=Path.cwd(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(root/"src"); assert Path(e.__file__).resolve().is_relative_to(root/"scripts")'
    PYTHONPATH=src:. "$PY" -m compileall -q src scripts tests
    git diff --check "$BASE"...HEAD
    PYTHONPATH=src:. "$PY" -m pytest -q tests/test_issue83_readability.py tests/test_subtitles.py tests/test_adaptive_presentation.py tests/test_connected_units.py tests/test_offline_rerender.py tests/test_viewing_quality_regressions.py tests/test_viewing_validation_regressions.py
    PYTHONPATH=src:. "$STUDIO_PY" -m pytest -q tests/test_studio_api.py tests/test_studio_export_api.py tests/test_studio_exports.py

Local deterministic fallback only:

    cd "$WT"
    PYTHONPATH=src:. "$PY" -m pytest -m "not gpu" -ra
    PYTHONPATH=src:. "$STUDIO_PY" -m pytest -m "not gpu" -ra

Frontend unchanged; reuse earlier accepted frontend only with exact unchanged web, package and workflow input proof and Central adjudication, otherwise mark outstanding. No owner venv modification, pyannote changes, dependency/version changes, test weakening, skip/suppression or validation-authority change. Repair routine shell/path/permissions/environment errors within scratch; mechanical formatter/linter or directly determined in-scope integration fixes only to the staged production/diagnostic/test files, no new behavior/API/schema/expected results. Uncertain semantics -> BLOCKED, original repro, continue safe independent work. All permissible source edits in one consolidated non-force commit; inspect complete diff, rerun cheap gates; immediately before push check command success and exact remote EXEC with git ls-remote --refs origin refs/heads/issue/83; require direct parent and allowed staged names. git push origin HEAD:refs/heads/issue/83; fetch exact ref and prove FETCH_HEAD equals new commit. Re-admit new source and rerun affected/full required evidence (Central Actions if applicable), do not relabel pre-edit run. Second source-changing defect after publication escalates. Record every deviation/diff/reason. No force/rebase/reset.

## T3 — Frozen comparison, zero inference

DONE: every admitted arm executed once (producer renders twice for deterministic replay), frozen inputs unchanged, actual physical and owner comparisons recorded, explicit missingness. Candidate preserves exact selected English; no changed-English or upstream calls. Hypothesis and causal boundary in docs/ISSUE_83_READABILITY_QUALIFICATION.md. Compare accepted base vs candidate using same candidate diagnostic producer, no ablation flags. Authored contract tests/fixtures/issue83-pressure.json, configs issue83-display-config.json (ordinary) and issue83-display-narrow-config.json (controlled narrow phrase width), no observations; compare both configurations separately. Freeze all inputs/cohort before any candidate/control output. Retained paired audit archive SHA-256 de5742707f60e728b89739dc918b79bde0a3b6807f7f339c2595f96145202a62, manifest b82a0c8336a533950981045c804469ed001ad44e566db1db98838b423741c9e9: exposed provenance, authenticate original selected contract and matching config/observations; do not treat prior aggregate as current measurement. Include one complete compatible paired-audit job; select in original record order up to two complete compatible retained #81/#82 jobs containing a positive and adverse M2/M4 witness. Preserve recovered lexical/proposition meaning, adverse contradictory evidence and unresolved conditions; do not equate caption dwell with speech. Prior private archives/job roots are host-bound, discover from retained previous handback records; do not regenerate. Admit at most three additional distinct independently natural retained jobs never used in #80/#81/#82 or development tests; choose stable sorted eligible job identifier before rendering, require actual independent source-relative evidence or mark assessment pending Central. No selection after seeing outcomes, no crop or partial allocation truncation, no contract repair/rewriting to get through current validators, no new acquisition. Max six natural jobs plus two authored configurations, <=2000 occurrences/job. If independent natural unavailable mark BLOCKED_NATURAL, continue authored/exposed. Freeze manifest privately with case/cohort class, exact source/contract/config/observations digests, original provenance and source-relative references, candidate/control/producer/interpreter/font identities. Do not provide source-reference answers to renderer. Use read-only retained files or private copies with before/after digests. Retain every negative or missing outcome. Max 180 seconds per arm, 30 minutes comparison wall; no favorable rerun; timeouts and failed scored arms retained. Zero source/MT/review/native calls, zero model resources acquired, no network/model substitute.

For each frozen job, bind absolute CONTRACT, CONFIG, OBS (empty if absent), STEM (same both arms), safe unique JOB_KEY. For authored ordinary: CONTRACT="$WT/tests/fixtures/issue83-pressure.json", CONFIG="$WT/tests/fixtures/issue83-display-config.json", OBS="", STEM=issue83-pressure, JOB_KEY=authored-default. For authored narrow change CONFIG to "$WT/tests/fixtures/issue83-display-narrow-config.json", JOB_KEY=authored-narrow. For each:

    mkdir "$SCRATCH/private/renders/$JOB_KEY"
    render_arm() (
        ROOT="$1"; ARM="$2"
        cd "$ROOT" || exit 1
        if test -n "$OBS"; then set -- --observations "$OBS"; else set --; fi
        PYTHONPATH="$ROOT/src:$ROOT" timeout 180 "$PY" "$WT/scripts/evaluate_display_schedule.py" --repo "$ROOT" --contract "$CONTRACT" --config "$CONFIG" "$@" --episode-stem "$STEM" --output "$SCRATCH/private/renders/$JOB_KEY/$ARM"
    )
    render_arm "$CONTROL" control
    render_arm "$WT" candidate

Producer owns output leaf creation; do not precreate leaves. Record shell wall and exit of each arm separately. Keep both actual physical files, private-lineage.json, private-composition.json and metrics.json. Producer reconciles SRT/ASS owner/token lineage with current unchanged delivery validator, renders twice, reports per-cue and attributed owner CPS, overlap class and actual line-break metrics. Grouped dwell is shared, not independent owner reading time. Inspect actual physical text and per-owner differences, measured libass boxes/positions/collisions, caption availability/unknown and overflow, not just zero lane conflicts. No invented placement measurement or inference. Actual physical emitted owner coverage, not just explicit overflow accounting, is required. Local collects actual input evidence and matched outputs; Central owns independent source-relative review, no self-grading.

Frozen criteria: A. Deterministic tests, current-version offline/receipt/public consumer validity, exact selected tokens and order including owner segmentation, zero newly omitted or duplicated physical dialogue, no new unrenderable/overflowed owners, immutable source and selected contract, no material chronology, onset, concurrency, caption clearance or spatial regression. No source-correctness claim from unchanged text alone; preserve M2/M4 established propositions including explicit uncertainty. B. Per comparable job and format: actual CPS above configured target/warning, median/p95/max, attributed owner peak/exposure, actual wall overlap/occupancy, sequential vs real overlap pair metrics, physical phrase integrity. No increased warning count, p95 increase >1 CPS, or newly severe owner pressure (peak crosses warning or increases >=4 CPS while above warning), no material continuity/placement regression. At least one meaningful independent-natural gain (warning count falls, above-warning owner peak decreases >=4 CPS, or independently confirmed phrase-break improvement with protected pressure), plus positive controlled/exposed benefit. Line-break vocabulary is proxy, Central reviews actual phrase integrity. Missing natural or independent reference blocks promotion; no retrospective criteria. C. Each complete pair cost <= max(2*control two-render wall, control+5s), zero inference/acquisition; actual stage and wall cost, no throughput claim from one execution order. No candidate tuning or semantic changes. If benefit unsupported retain baseline, return negative/inconclusive. No automatic new experiment.

## T4 — Evidence and stop

DONE: independently reviewable packet delivered and read back or typed blocker. Required (R) vs supporting (S) matrix:
- R identity -> exact remote/source/base/tree/imports, clean status and complete delta -> T1/T2 native Git and interpreter -> execution and carrier parent -> screened public, private host details.
- R deterministic/consumers -> all required T2 command/exit/test/compile receipts and affected actual offline/Studio cases -> exact source/runtime -> public checks counts/status, private bounded logs.
- R frozen input -> immutable pre-execution manifest, selected contract/config/observations and source-reference provenance -> T3 before rendering -> exact digests and cohort -> private.
- R delivery -> both physical outputs/lineages, owner diagnostics, measured placement/caption/chronology, paired differences, actual positive/adverse reference observations -> T3 matched arm/source/producer hash -> private; public only screened aggregates without dialogue or keys.
- R cost -> command exit, actual wall and zero inference path, unchanged input, deterministic repeats -> T3 exact arm -> public aggregate/private receipts.
- R mutation/integrity -> deviations, full patch/reasons, exact parent/push/readback, manifest hashes, canonical friction -> T4 exact tested and carrier identity -> screened public/private as appropriate.
- S host runtime -> ffmpeg/libass/font/interpreter versions -> T1/T3 actual host -> host-attested screened.

Use one private archive of required non-public material under SCRATCH, mode 0600. Include original selected contract/config/observations for each admitted job, immutable freeze manifest, test receipts, actual output and paired comparison, per-owner metrics and bounded reference evidence necessary for Central assessment. No full media, weights, secrets, home/env dumps, unrelated logs, symlinks or raw provider logs. If necessary input unsafe to deliver, report missing and BLOCKED, not digest-only substitute. Explicit allowlist; manifest with normalized unique regular relative paths, byte count/SHA256, criterion/executing identity; manifest excludes itself. tar.gz outside payload tree, verify readable, exact member/manifest equality and every member byte/hash; report archive SHA256/bytes, manifest hash/count. Retain on host; required operator action attach verified private archive to next Central chat.

Publish exactly .handoff/issue-83/evidence/slice-1/{summary.json,checks.json,friction.yaml,manifest.json}. Screened summary contains original execution SHA, private archive digest, aggregate differences/limitations, no case keys or dialogue; checks actual statuses/counts; friction canonical sanitized; manifest hashes/size of three payload files, excludes itself. No raw paths, transcripts, source observations, env/logs. Inspect four files, git add exact names only, inspect staged delta, before push check successful git ls-remote --refs origin refs/heads/issue/83 equals tested source SHA. One evidence-only commit from detached candidate and non-force git push origin HEAD:refs/heads/issue/83. Fetch remote exact ref and verify FETCH_HEAD, direct parent, four-path delta and each blob/hash. If moved STALE; ambiguous write read durable ref first, no blind retry. If publication blocked return private archive plus typed blocker; no repeat experiment. Preserve control and owner checkout; record cleanliness and scratch retention.

Terminal PASS_DIAGNOSTIC only if deterministic and frozen comparison/integrity complete and no required evidence missing (Central review still pending); PARTIAL_BLOCKED_NATURAL for completed diagnostics with independent natural absent, FAIL on actual criterion violation, BLOCKED/STALE for admission/delivery failure. Stop; no extra experiment. Return actual harness, role, launch/worktree/source/base/tree/producer IDs, per-criterion PASS/FAIL/BLOCKED, source deviations/diffs and reasons, commit/parent/push/readback, test gates, observed runtime/cost, residuals, mutation flags, original source vs carrier, GITHUB_EVIDENCE_ROOT, GITHUB_EVIDENCE_COMMIT, TESTED_SOURCE_SHA, EVIDENCE_REQUIRED_ARTIFACTS, EVIDENCE_INCLUDED_ARTIFACTS, EVIDENCE_MISSING_ARTIFACTS, EVIDENCE_PRIVACY_CHECK, EVIDENCE_INTEGRITY_CHECK, EVIDENCE_ARCHIVE_REQUIRED, PRIVATE_ARCHIVE_ADDS_REQUIRED_EVIDENCE, PRIVATE_ARCHIVE_UPLOAD_REQUIRED, CENTRAL_REVIEW_ATTACHMENT_REQUIRED, EVIDENCE_ARCHIVE_STATUS, EVIDENCE_ARCHIVE_PATH, EVIDENCE_ARCHIVE_SHA256, EVIDENCE_ARCHIVE_BYTES, EVIDENCE_MANIFEST, manifest SHA256/count and canonical friction. Escalate semantic/design/API/schema/expected-result changes, weakened tests/evidence, authority conflict/head movement, out-of-surface/irreversible action, new scope or secret exposure. Continue independent safe work; routine shell/path/config issues resolve within scratch.

Canonical friction:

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

Empty form:

    COMMAND_SHAPE_FRICTION:
      encountered: "no"
      events: []
      omitted_sensitive_values: "no"
    COMMANDS_MATCH_HANDOFF: "yes"

Return COMMANDS_MATCH_HANDOFF for nonempty ledgers too. Retain actual requested/effective divergence and corrected commands even on PASS.

# Issue #83 — slice 2 final controlled campaign

Repository fvanevski/nemovox, branch issue/83, #80/#83 and current AGENTS.md govern. Follow docs/ISSUE_83_FINAL_CAMPAIGN.md (the frozen experiment design/criteria) and this contract. Prior accepted slice-1 diagnostic source 4295845360f7806a6745ab4ca3d7992a7e9d9de7, evidence carrier e79e6c35a14bbd25411214f9ac13157ab251f87b, Central adjudication 360e5c5bcf914686e9471033a3ae57aff2230628. Base 70e8387c740d637087a8520e2104c2af38210986, tree 658e2397d9a61be8e60013967402288d30fcbd41. EXEC, TREE and INSTR_BLOB supplied by authenticated kickoff. The user handing this contract to the agent authorizes declared reversible steps including one bounded owned native session and evidence publication. No substantive architecture/implementation/scoring development delegated: all algorithms, fixtures, protocol, native request machinery, physical score producer, tests and packaging are staged. Do not create new PR, merge, deploy, close, promote/activate, change accepted main/default or #78 opt-in, source media, owner checkout, service/config, dependency, model registry/checkpoint, pyannote or unrelated repository. No new ASR/acquisition/model installation/endpoint; no extra model calls outside frozen diagnostic.

Primary Build (Codex CLI using remote inference; Antigravity interchangeable under actual permission; not strict Evidence). From first shell invocation use known Codex hook-admitted raw route: **rtk proxy bash -ec '<literal command block>'**, or native equivalent only if actual harness does not require prefix; do not disable hook or use bypass. Preserve producer exit and output, no nested quoting tricks: use literal Bash script/heredoc through admitted route, quote paths and shell args. Native Git/source first; use semantic navigation only for concrete remaining dependency question. Existing harness/service constraints apply; do not stop unrelated GPU processes or substitute model.

SEMANTIC_REMEDIATION=forbidden
MECHANICAL_REMEDIATION=allowed_bounded
REMOTE_UPDATE=allowed
SOURCE_REMOTE_UPDATE=allowed_bounded
EVIDENCE_REMOTE_UPDATE=allowed
EVIDENCE_ROOT=.handoff/issue-83/evidence/slice-2
EVIDENCE_PACKET_REQUIRED=yes
EVIDENCE_ARCHIVE_REQUIRED=yes
PRIVATE_ARCHIVE_UPLOAD_REQUIRED=yes
CENTRAL_SEMANTIC_ADJUDICATION=required
NATURAL_PROMOTION_GATE=unchanged

## T1 — exact source admission, isolated host identity

Verify the launch workdir /workspace/nvidia-transcribe, origin repository identity without revealing credentials. Verify exact remote issue/83 and main, not arbitrary latest target; on mismatch return STALE and retain independent evidence. Use variables from kickoff, not guessed digests. Commands below are agent-executable Bash after startup; in each separate invocation rebind private paths or reuse a verified private environment file, never assume shell state survives.

    set -euo pipefail
    umask 077
    OWNER=/workspace/nvidia-transcribe
    BASE=70e8387c740d637087a8520e2104c2af38210986
    BASE_TREE=658e2397d9a61be8e60013967402288d30fcbd41
    PRIOR=360e5c5bcf914686e9471033a3ae57aff2230628
    PY="$OWNER/.venv/bin/python"
    STUDIO_PY="$OWNER/.venv-studio/bin/python"
    test "$(git -C "$OWNER" rev-parse --show-toplevel)" = "$OWNER"
    git -C "$OWNER" fetch origin refs/heads/issue/83
    test "$(git -C "$OWNER" rev-parse FETCH_HEAD)" = "$EXEC"
    test "$(git -C "$OWNER" rev-parse "$EXEC^{tree}")" = "$TREE"
    test "$(git -C "$OWNER" rev-parse "$EXEC:.handoff/issue-83/slice-2.md")" = "$INSTR_BLOB"
    git -C "$OWNER" show "$EXEC:.handoff/issue-83/slice-2.md"
    git -C "$OWNER" fetch origin refs/heads/main
    test "$(git -C "$OWNER" rev-parse FETCH_HEAD)" = "$BASE"
    test "$(git -C "$OWNER" rev-parse "$BASE^{tree}")" = "$BASE_TREE"
    SCRATCH=$(mktemp -d /tmp/nemovox-issue83-s2-XXXXXXXX)
    WT="$SCRATCH/candidate"
    CONTROL="$SCRATCH/control"
    PRIVATE="$SCRATCH/private"
    PUBLIC="$SCRATCH/public"
    mkdir "$PRIVATE" "$PUBLIC" "$PRIVATE/identity" "$PRIVATE/checks"
    git -C "$OWNER" status --porcelain=v1 --untracked-files=all > "$PRIVATE/identity/owner-before.status"
    git -C "$OWNER" rev-parse HEAD > "$PRIVATE/identity/owner-before.head"
    git -C "$OWNER" worktree add --detach "$WT" "$EXEC"
    git -C "$OWNER" worktree add --detach "$CONTROL" "$BASE"
    test "$(git -C "$WT" rev-parse HEAD)" = "$EXEC"
    test "$(git -C "$CONTROL" rev-parse HEAD)" = "$BASE"
    test -z "$(git -C "$WT" status --porcelain=v1 --untracked-files=all)"
    test -z "$(git -C "$CONTROL" status --porcelain=v1 --untracked-files=all)"
    test -x "$PY" && test -x "$STUDIO_PY"
    git -C "$WT" diff --name-status "$PRIOR" "$EXEC" > "$PRIVATE/identity/slice2-paths.txt"
    git -C "$WT" diff --binary "$PRIOR" "$EXEC" > "$PRIVATE/identity/slice2.patch"
    git -C "$WT" diff --name-status "$BASE" "$EXEC" > "$PRIVATE/identity/full-paths.txt"
    git -C "$WT" rev-parse HEAD HEAD^{tree} > "$PRIVATE/identity/candidate.git"
    git -C "$CONTROL" rev-parse HEAD HEAD^{tree} > "$PRIVATE/identity/control.git"
    cd "$WT"
    export PYTHONPATH="$WT/src:$WT"
    export PYTHONDONTWRITEBYTECODE=1

Record resolved interpreter paths, versions and binary SHA256, FFmpeg/libass native versions and library identity, DejaVu Sans actual font file/hash, actual harness/backend and workdir. No raw credential/config dumps. Unavailable measurement metadata is explicit. Do not source arbitrary .env for CPU work. Record clean status and tree. Source path delta from PRIOR is exactly the files Central staged plus handoff; inspect complete patch and exact readback. Compare unchanged web tree, package/lock and workflow identity to BASE (and accepted job); Central owns frontend reuse. No dependency/env replacement.

## T2 — deterministic repository qualification and frozen native plan

Use exact interpreter commands; no test-count target, no suppression or changed expectations. Capture real exit status and log, not outer shell/rtk output. Define this helper in the actual Bash invocation:

    runcheck() {
        local name="$1" rc
        shift
        printf '%q ' "$@" > "$PRIVATE/checks/$name.command"
        printf '\n' >> "$PRIVATE/checks/$name.command"
        if { time -p "$@"; } > "$PRIVATE/checks/$name.log" 2>&1; then rc=0; else rc=$?; fi
        printf '%s\n' "$rc" > "$PRIVATE/checks/$name.exit"
        return "$rc"
    }

    cd "$WT"
    export PYTHONPATH="$WT/src:$WT" PYTHONDONTWRITEBYTECODE=1
    runcheck primary-version "$PY" --version || :
    runcheck studio-version "$STUDIO_PY" --version || :
    runcheck primary-import "$PY" -c 'from pathlib import Path; import nvidia_transcribe.subtitles as s; import scripts.qualify_issue83_slice2 as q; import scripts.qualify_issue83_budget as b; root=Path.cwd(); assert Path(s.__file__).resolve().is_relative_to(root/"src"); assert Path(q.__file__).resolve().is_relative_to(root/"scripts"); assert Path(b.__file__).resolve().is_relative_to(root/"scripts")' || :
    runcheck studio-import "$STUDIO_PY" -c 'from pathlib import Path; import nvidia_transcribe.subtitles as s; import scripts.qualify_issue83_slice2 as q; import scripts.qualify_issue83_budget as b; root=Path.cwd(); assert Path(s.__file__).resolve().is_relative_to(root/"src"); assert Path(q.__file__).resolve().is_relative_to(root/"scripts"); assert Path(b.__file__).resolve().is_relative_to(root/"scripts")' || :
    runcheck whitespace git diff --check "$BASE"...HEAD || :
    runcheck compile "$PY" -m compileall -q src scripts tests || :
    runcheck focused-primary "$PY" -m pytest -q tests/test_issue83_slice2.py tests/test_issue83_readability.py tests/test_subtitles.py tests/test_adaptive_presentation.py tests/test_connected_units.py tests/test_offline_rerender.py tests/test_viewing_quality_regressions.py tests/test_viewing_validation_regressions.py tests/test_translation_review.py || :
    runcheck focused-studio "$STUDIO_PY" -m pytest -q tests/test_studio_api.py tests/test_studio_export_api.py tests/test_studio_exports.py || :
    runcheck native-plan "$PY" -m scripts.qualify_issue83_budget check --root "$WT" --commit "$EXEC" --output "$PRIVATE/native-plan.json" || :

Trusted Actions Central-owned; if kickoff indicates policy-blocked/no valid equivalent exact-head backend receipt, use admitted local full fallback (unchanged base workflow); if Central supplies equivalent successful exact-head run, reuse rather than duplicate full CPU suite. Always run focused host evidence.

    runcheck primary-full "$PY" -m pytest -m "not gpu" -ra || :
    runcheck studio-full "$STUDIO_PY" -m pytest -m "not gpu" -ra || :

Inspect real exits and logs before native dispatch; fresh imports correct, compile/diff, focused/required full pass. No skipped/deselected required behavior or hidden failures. If deterministic failures reveal a direct integration/representation, import, path or static error in Central-authored new code, local may fix the smallest unambiguous mechanical root cause (not algorithms, schema semantics, stimulus/rubric, acceptance, tests except new regression that demonstrates the actual defect, no weakening). Prefer before scored execution. One consolidated authorized source repair commit on exact source (complete patch/reasons/RED-GREEN, git diff --check, tests and scope readback); re-admit new EXEC/TREE, preserve original plan/check receipts under separate private directories, regenerate actual plan with new source identity before score. Non-force publish from detached WT only if live issue/83 still exact prior EXEC; fetch and verify direct parent and new head/tree. Rerun affected/full gates as required. After any scored output, preserve it; only bounded exact-input deterministic integration requalification of affected arms within frozen ceiling is admitted, not another full campaign or outcome resampling. A code defect after live dispatch never authorizes another model request for that case, or replay of an unknown attempt. If semantic, uncertain or second source-changing defect, stop the affected class and escalate with repro, continue independent admissible work. Do not rewrite source identity of old evidence. Keep accepted main/owner unaffected.

## T3 — freeze retained admissions and run the deterministic campaign

Required prior archive from slice1:
    PRIOR_ARCHIVE=/tmp/nemovox-issue83-s1-0uGjHyQx/nemovox-issue83-slice1-private.tar.gz
    expected bytes 2379732; SHA256 dd51a65f067e665e9b8cc5cb9bacd4181a492b6fa35b57c4edbf9347d59f5f28
    manifest SHA256 ac93d8d91d259b43808ac4f87b39dae941732b23f5a545a64817b507bfd04756, 312 payloads.

Check exact path first; if moved, bounded lookup in identified retained campaign roots (no broad /tmp find or protected service trees), verify archive identity. Producer authenticates every payload. Missing archive -> omit argument, explicit exposed evidence blocker; run synthetic anyway. A3 refresh of the three exposed cases is the single narrow matched comparator for new arms, compare its physical bytes to prior archive. Do not rerun the prior full campaign.

Natural gate: do NOT rediscover the same known missing cases. Before any scores or model output, check only genuinely new retained selected jobs created since slice1, in known repo-owned output/handback roots or operator-supplied already available artifacts. No new media acquisition, inference, or broad filesystem search. At most two independent original recording identities, stable sorted source hash, <=2000 occurrences, original selected contract/config and optional recording-bound observations, sufficient independent source-relative references and exposure-exclusion provenance covering #81/#82/#83; distinct recording, no prior revealed cases/windows/derived media. Authenticated file contents and current lineage, not mtime or filenames, are admission evidence. If none, record BLOCKED_NATURAL with bounded search/missingness and omit --natural-inventory. If plausible eligible records exist, create PRIVATE/identity/natural-inventory.json before scores with schema:
    {"schema":"nemovox-83-natural-inventory/v1","exposure_inventory_complete":true,
     "exposed_source_hashes":["<actual prior recording content SHA256s>"],
     "cases":[{"source_sha256":"<actual original recording content SHA256>",
       "independence_evidence":true,"source_relative_evidence":true,
       "files":{"contract":"<retained path>","config":"<retained path>","observations":"<optional>",
                "source_relative_evidence":"<retained evidence JSON>","independence_evidence":"<retained provenance JSON>"},
       "sha256":{"contract":"<actual>","config":"<actual>","observations":"<optional actual>",
                 "source_relative_evidence":"<actual>","independence_evidence":"<actual>"}}]}
Omit optional observations consistently; booleans are claims subject to actual evidence, never fabricated. File contents and full exposure inventory retained privately. Central independently adjudicates. Any incomplete exposure inventory or missing reference excludes admission; do not tune source selection based on results. Record missingness separately even if other diagnostics succeed.

Use staged driver, not a local implementation. Ensure fresh leaves; do not precreate display, native or replay-render roots. If T1/T2 safe, run once, even if an arm later fails (driver retains and continues). Set arrays from actual admitted paths:

    cd "$WT"
    export PYTHONPATH="$WT/src:$WT" PYTHONDONTWRITEBYTECODE=1
    args=()
    if test -f "$PRIOR_ARCHIVE"; then args+=(--prior-archive "$PRIOR_ARCHIVE"); fi
    if test -f "$PRIVATE/identity/natural-inventory.json"; then args+=(--natural-inventory "$PRIVATE/identity/natural-inventory.json"); fi
    runcheck display "$PY" -m scripts.qualify_issue83_slice2 run --root "$WT" --control "$CONTROL" --commit "$EXEC" --output "$PRIVATE/display" "${args[@]}" || :
    if test -f "$PRIVATE/display/campaign.json"; then
        runcheck physical-score "$PY" -m scripts.score_issue83_slice2 --root "$WT" --campaign "$PRIVATE/display" --output "$PRIVATE/physical-score.json" || :
    fi

Producer freezes actual input files and source/producer/score-key digests before outcomes, invokes common evaluator under exact roots, canonical delivery, two repeat renders, no model calls; 156 synthetic arms, 12 exposed when admitted, up to 10 natural, max 180; max 60s/arm and 1800s campaign. Do not alter frozen stimuli, labels, arm order or thresholds. Retain all raw outputs, failures, proposals, reason for ineligibility, actual score and synthetic raw gray frames. Verify actual native libass measurement (not fallback claimed as measurement), pixel frames and zero-call path. Read physical-score actual contrasts, not only proxy or return code; preserve any new omissions/collision/pressure or protected boundary regressions, no local grading of material semantics. Do not treat failed experiment as permission for another tuning pass. If score step fails on structural bug, retain original results and report bounded failure; no forced rerender. H3/H4/H6 negative does not block independent native experiment if deterministic implementation/authority gates passed.

## T4 — bounded native generation and zero-call replay/render

Only after exact source and required T2 gates pass. Reuse existing owner registry, no config/env/service mutations. Resolve relative configured path against OWNER before entering WT. If actual resource unavailable, drift from prior approved native runtime or GPU admission cannot be established, BLOCKED_NATIVE and run offline baseline/reference rendering; no replacement model. Remote harness should not compete for local GPU. Capture before/after read-only nvidia-smi query and manager owned resource lifecycle. No external service intervention. Model requests exactly frozen 24 maximum; no additional semantic judge, model retry or source acquisition. Source-first ordinary comparator is isolated canonical policy/schema/decoder, not full ordinary selection; record actual request semantics difference. Separate concise references are loaded by offline replay only; do not inspect them for local scoring or give them to inference. Central-only source-relative rubric not delivered to agent. No hidden truth in generation.

    cd "$WT"
    export PYTHONPATH="$WT/src:$WT" PYTHONDONTWRITEBYTECODE=1
    REGISTRY="${NEMOVOX_MODEL_RESOURCES:-$OWNER/configs/model-resources.local.json}"
    case "$REGISTRY" in /*) ;; *) REGISTRY="$OWNER/$REGISTRY";; esac
    runcheck gpu-before nvidia-smi --query-gpu=index,memory.free,memory.used --format=csv,noheader,nounits || :
    if test -f "$REGISTRY"; then
        REGISTRY=$(realpath -e -- "$REGISTRY")
        runcheck native "$PY" -m scripts.qualify_issue83_budget run --root "$WT" --commit "$EXEC" --registry "$REGISTRY" --output "$PRIVATE/native" --confirm-live || :
    fi
    runcheck gpu-after nvidia-smi --query-gpu=index,memory.free,memory.used --format=csv,noheader,nounits || :

Producer owns runtime admission, one owned session, durable native intent/terminal/result and journal, conservative ceilings, exact runtime and ownership/release. No external timeout killing live owned session; let native request settle, preserve unknown journal if interrupted; never retry. 24 ceiling, no retry cap, timeout 180, output 4096, thinking 2048, work <=240000, native <=1200s, elapsed <=1500 including release. Missing registry/runtime/known failed or incomplete terminal is explicit. If unknown attempted, no further dispatch. Verify manager release/gpu restoration actual, not simply no local process. Preserve actual no-call/missingness when native blocked. The check plan must equal native freeze byte for byte for same execution identity; compare exact hash and bytes. Before replay capture original native tree file inventory and hashes including hidden native journal with NUL-safe find only within this scratch root; no secrets, no unrelated provider logs. For example:

    if test -d "$PRIVATE/native"; then
        (cd "$PRIVATE/native" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$PRIVATE/identity/native-before-replay.sha256"
    fi
    replay_args=()
    if test -d "$PRIVATE/native"; then replay_args+=(--run "$PRIVATE/native"); fi
    runcheck replay-render "$PY" -m scripts.qualify_issue83_budget replay-render --root "$WT" --commit "$EXEC" --output "$PRIVATE/semantic-delivery" "${replay_args[@]}" || :
    if test -d "$PRIVATE/native"; then
        (cd "$PRIVATE/native" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$PRIVATE/identity/native-after-replay.sha256"
        cmp "$PRIVATE/identity/native-before-replay.sha256" "$PRIVATE/identity/native-after-replay.sha256"
    fi

Run replay-render even after partial known native receipts or blocked runtime if source admission permits; no new inference, no changes to original native receipt tree. Baseline and authored references, actual valid proposal strings and physical formats/lineages preserved; missing/invalid/unresolved remain explicit. Replay receipts and matched costs, zero additional resource acquisition, request/terminal consistency and native physical attempts inspected. Independent Central evaluates actual English before rationale; no local semantic PASS or production acceptance. Do not launch another model campaign.

## T5 — evidence matrix, seal, publication, handback

Required evidence classes (retain actual paths, hashes, identities and criteria):
- T1 identity/integrity: exact branch/base/control/target/tree/instruction, prior and actual runtime, full paths/patch, source/import, owner before/after status, source repair/authority. Public-safe identity/aggregate; private paths/commands/logs.
- T2 deterministic: all real command logs/exits and counts, both interpreters or authenticated equivalent, affected current offline/Studio tests, compile/whitespace, frontend unchanged identity, native frozen check plan. Private receipts/public screened checks.
- H1–H4/H6: display freeze and all frozen inputs, arm request/source/producer identity, raw outcomes (including repeat SRT/ASS), physical reconciliation, actual lineage/metrics, proposed/actual allocation and rejected reasons, pixel raw frames and mask evidence, physical score per format, factorial contrasts, retained old A3 comparison, all explicit invalids/overflows/residuals. Private; public aggregate counts/limitations only.
- H5: pre-frozen plan, request and native attempt journals including partial/invalid/missing, actual terminal text/reason/schema/native identities and cost, resource admission/release, zero-call replay and source-relative assessment inputs, actual rendered baseline/reference/ordinary/budget strings and physical outputs. Private; public aggregate completion/cost only. Central rubric never shipped. Model rationale not independent truth.
- Natural gate: bounded inventory/missingness, exact source/provenance/independence and references where admitted, original selected contracts and actual matches; absence = BLOCKED_NATURAL. Do not infer from authored controls.
- Cost: per-arm actual elapsed/producer cost, two-pass cost explicitly, actual native token/attempt/wall, GPU/lifecycle, complete pairs, no new ASR/acquisition. Private receipts/public screened aggregates.
- Mutation, integrity and friction: tested source vs evidence carrier, allowed repair patch/RED-GREEN, exact parent and branch CAS check, postpush readback, archive and manifest sizes/digests, privacy screen; original failures retained. Supporting host versions/libass/font. Central owns semantic/research disposition.

Before seal, record actual owner before/after HEAD/status, candidate/control HEAD/status, unchanged refs, exact executable source/tree and checks, all deviations and explicit missing evidence. Compare owner state to initial; do not alter owner checkout. No recursive cleanup. Inspect private payload allowlist; exclude original media/weights, secrets, keys, registry contents, full home/env dumps, unrelated logs, raw provider logs, private source rubric, symlinks/special files/venvs/cache. Authored raw pixel frames and bounded actual native request/terminal evidence are allowed private. If needed evidence unsafe to share, report precise missingness, do not substitute hash-only. Preserve canonical friction ledger privately and screened version publicly. Stage only evidence listed. Use staged sealer (max private payload 512 MiB, regular unique members, no symlink traversal):

    cd "$WT"
    export PYTHONPATH="$WT/src:$WT" PYTHONDONTWRITEBYTECODE=1
    ARCHIVE="$SCRATCH/nemovox-issue83-slice2-private.tar.gz"
    "$PY" -m scripts.seal_issue83_slice2 seal --root "$PRIVATE" --commit "$EXEC" --tree "$TREE" --archive "$ARCHIVE" --receipt "$SCRATCH/archive-receipt.json"

Read actual archive receipt, verify complete member/hash/size manifest and mode 0600; receipt outside sealed tree. Retain private archive for operator attachment in next Central chat. Public summary.json must contain tested/base/tree, frozen diagnostic counts and status, H1–H6 screens (not semantic adjudication), independent natural count/state, actual native settled/unknown/invalid/cost/lifecycle, private archive SHA/size/manifest/count, limitations. checks.json contains actual statuses/test counts and safe hashes/identities. friction.yaml screened canonical block. No private dialogue, case IDs, paths, reasons/raw requests, references, host config or raw logs in public. Produce exact four files using staged sealer:

    "$PY" -m scripts.seal_issue83_slice2 public --root "$PUBLIC" --commit "$EXEC"
    DEST="$WT/.handoff/issue-83/evidence/slice-2"
    test ! -e "$DEST"
    mkdir -p "$DEST"
    cp -- "$PUBLIC/summary.json" "$PUBLIC/checks.json" "$PUBLIC/friction.yaml" "$PUBLIC/manifest.json" "$DEST/"
    cd "$WT"
    git add -- .handoff/issue-83/evidence/slice-2/summary.json .handoff/issue-83/evidence/slice-2/checks.json .handoff/issue-83/evidence/slice-2/friction.yaml .handoff/issue-83/evidence/slice-2/manifest.json
    git diff --cached --name-status
    git diff --cached --check

Review exact four permitted paths and contents, validate manifest hashes and expected parent EXEC. Immediately before non-force publication check successful git ls-remote --refs origin refs/heads/issue/83 equals EXEC (separately capture command exit). Commit one evidence-only carrier from detached WT, direct parent EXEC. git push origin HEAD:refs/heads/issue/83; then git fetch origin refs/heads/issue/83 and verify FETCH_HEAD equals carrier, direct parent EXEC, tree, exactly four-path delta and blob/hash readback. If moved stop STALE, preserve archive. Ambiguous write: inspect durable remote before any retry, no force, rebase, reset. Do not mutate sealed archive for postseal publication; return separate publication receipt with archive hash/identity. If publication blocked, still return verified archive and precise blocker.

Terminal states: PASS_DIAGNOSTIC if required diagnostic/Verify/integrity complete and eligible natural material supplied for Central review (not promotion); PARTIAL_BLOCKED_NATURAL when diagnostic campaign complete with natural unavailable; PARTIAL_BLOCKED_NATIVE if native class unavailable/incomplete and other work complete (add independent natural blocker if applicable); FAIL for actual required criterion/engineering violation; BLOCKED or STALE for admission/publication blocker. Report negative/mixed hypothesis outcomes distinctly from failed execution and missing evidence. No new research campaign/semantic tuning after scoring. Stop after handback. Return actual harness/role/workdir, source/base/target/producer identities, test and arm states, per-criterion evidence map, counts, actual budgets/cost, lifecycle and zero-call replay, native request state including unknown, missing independent natural, mutation flags, source vs carrier; GITHUB_EVIDENCE_ROOT, GITHUB_EVIDENCE_COMMIT, TESTED_SOURCE_SHA, EVIDENCE_REQUIRED_ARTIFACTS, EVIDENCE_INCLUDED_ARTIFACTS, EVIDENCE_MISSING_ARTIFACTS, EVIDENCE_PRIVACY_CHECK, EVIDENCE_INTEGRITY_CHECK, EVIDENCE_ARCHIVE_REQUIRED, PRIVATE_ARCHIVE_ADDS_REQUIRED_EVIDENCE, PRIVATE_ARCHIVE_UPLOAD_REQUIRED, CENTRAL_REVIEW_ATTACHMENT_REQUIRED, EVIDENCE_ARCHIVE_STATUS, EVIDENCE_ARCHIVE_PATH, EVIDENCE_ARCHIVE_SHA256, EVIDENCE_ARCHIVE_BYTES, EVIDENCE_MANIFEST, manifest SHA/count; canonical friction. User attaches private archive to Central, not public GitHub. Do not recommend merge or close; Central decides implementation/mechanism/research direction separately.

Canonical friction template (record actual, sanitized requested/effective values, recovered events and guard annotations; retain postseal events in handback):

    COMMAND_SHAPE_FRICTION:
      encountered=<yes|no>
      events:
        - scenario=<short repository/task scenario key>
          requested_shape=<bounded submitted command/invocation shape>
          effective_shape=<bounded actual post-hook command/rejection|same-as-requested|unknown>
          rewrite_provenance=<none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown>
          event_kind=<pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other>
          execution_effect=<not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown>
          correction_or_annotation=<bounded correction code, decisive error or guard>
          replacement_shape=<successful corrected shape|none>
          recipe_reference=<GHDEV-10 recipe key|none>
          resource_reference=<plugin/repository resource used|none>
          contract_conflict=<yes|no|uncertain>
          durable_gap_candidate=<yes|no|uncertain>
      omitted_sensitive_values=<yes|no>
    COMMANDS_MATCH_HANDOFF=<yes|no>

Empty form:

    COMMAND_SHAPE_FRICTION:
      encountered: "no"
      events: []
      omitted_sensitive_values: "no"
    COMMANDS_MATCH_HANDOFF: "yes"
